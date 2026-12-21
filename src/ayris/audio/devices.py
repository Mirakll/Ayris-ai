"""Audio device enumeration with identifiers that survive a hot-plug.

PortAudio addresses devices by index, and those indices are not stable: unplug
a USB microphone and every device after it shifts down one slot.  A settings
file that stored index 3 would silently start recording from the wrong device.
So Ayris derives its own identifier from the host API plus a normalised device
name and only uses the index for the moment it takes to open a stream.

The name is normalised because Windows renumbers duplicate devices by editing
their name: the same headset appears as ``Микрофон (USB Audio Device)`` in one
port and ``Микрофон (2- USB Audio Device)`` in the next.  Stripping that
counter makes the identifier survive replugging.

The rest of the module is the seam between Ayris and PortAudio.  Everything the
capture pipeline needs is expressed by :class:`AudioBackend`, implemented for
real by :class:`SoundDeviceBackend` and replaced by a fake in the tests - which
is what lets device loss, resampling and the buffer be tested on machines with
no sound card at all.
"""

from __future__ import annotations

import ctypes
import logging
import re
import struct
import sys
import threading
import uuid
import weakref
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager, ExitStack, suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, ClassVar, Final, Protocol

from ayris.audio.clock import CaptureClock, LegacyWasapiCaptureClock
from ayris.core.errors import AudioError

__all__ = [
    "UNSCANNED_DEVICE_INDEX",
    "AudioBackend",
    "AudioDevice",
    "AudioStream",
    "DeviceChange",
    "DeviceDirection",
    "DeviceEnumerator",
    "OutputStream",
    "PlaybackBackend",
    "PlaybackRequest",
    "RawDevice",
    "SoundDeviceBackend",
    "StreamCallback",
    "StreamRequest",
    "clean_device_name",
    "default_device",
    "describe_devices",
    "device_id",
    "diff_devices",
    "find_device",
    "list_devices",
    "list_live_devices",
    "merge_live_wasapi_devices",
    "register_portaudio_owner",
    "rescan_portaudio",
    "resolve_device",
    "resolve_live_device",
    "resolve_playback_device",
]

_log = logging.getLogger(__name__)

#: Windows numbers duplicate devices inside the parenthesised part of the name:
#: ``Микрофон (2- USB Audio Device)``.  The counter is positional, not a
#: property of the hardware, so it must not reach the identifier.
_ENUMERATION_PREFIX: Final = re.compile(r"\(\s*\d+\s*-\s*")

_WHITESPACE: Final = re.compile(r"\s+")

#: Host APIs Ayris cannot actually open, filtered out of the device list.
#:
#: PortAudio exposes every physical device once per host API. WDM-KS is the raw
#: kernel-streaming layer: it has no blocking API and refuses the callback path
#: Ayris opens streams through — ``check_input_settings`` rejects 16 kHz with
#: "Invalid sample rate" (-9997) and an actual open fails with "Invalid device"
#: (-9996) / "Blocking API not supported yet" (-9999). Every device it lists is
#: also reachable through MME, DirectSound or WASAPI, which do open, so dropping
#: WDM-KS removes only duplicate entries that could never be captured from.
#:
#: Leaving them in is what let a microphone "stop being caught": once a WDM-KS
#: variant was stored in the settings, capture could never open it and the
#: device monitor retried it forever, so no level events were emitted and the
#: signal meter stayed empty though the microphone was fine on MME.
_UNUSABLE_HOST_APIS: Final = ("wdm-ks",)


def _is_unusable_host_api(host_api: str) -> bool:
    """Whether Ayris's stream path cannot open devices on this host API."""
    api = host_api.casefold()
    return any(marker in api for marker in _UNUSABLE_HOST_APIS)


class DeviceDirection(StrEnum):
    """Which side of the sound card a device sits on."""

    INPUT = "input"
    OUTPUT = "output"

    @property
    def role(self) -> str:
        """Russian genitive for log and error messages.

        Not ``title``: :class:`~enum.StrEnum` inherits :meth:`str.title`, and
        shadowing it with a property of a different shape is a type error.
        """
        return "записи" if self is DeviceDirection.INPUT else "воспроизведения"

    @property
    def missing_hint(self) -> str:
        """What to check when there is no device of this kind at all."""
        if self is DeviceDirection.INPUT:
            return "Проверьте, подключён ли микрофон."
        return "Проверьте, подключены ли наушники или колонки."


@dataclass(frozen=True, slots=True)
class RawDevice:
    """One device exactly as the backend reports it.

    This is the narrow shape :class:`AudioBackend` implementations produce;
    :func:`list_devices` turns it into :class:`AudioDevice`.
    """

    index: int
    name: str
    host_api: str = ""
    max_input_channels: int = 0
    max_output_channels: int = 0
    default_sample_rate: float = 44100.0
    default_input: bool = False
    default_output: bool = False
    host_default_input: bool = False
    host_default_output: bool = False

    def channels(self, direction: DeviceDirection) -> int:
        """Channel count for ``direction``."""
        if direction is DeviceDirection.INPUT:
            return self.max_input_channels
        return self.max_output_channels

    def is_default(self, direction: DeviceDirection) -> bool:
        """Whether the system picked this device as the default one."""
        if direction is DeviceDirection.INPUT:
            return self.default_input
        return self.default_output

    def is_host_default(self, direction: DeviceDirection) -> bool:
        """Whether this is the default endpoint for its host API."""
        if direction is DeviceDirection.INPUT:
            return self.host_default_input
        return self.host_default_output


@dataclass(frozen=True, slots=True)
class AudioDevice:
    """A device as the rest of Ayris sees it.

    Attributes:
        id: Stable identifier, safe to store in the config.  Survives a
            hot-plug and a reboot; changes only if the driver renames the
            device.
        name: Cleaned device name, shown in the settings.
        direction: Capture or playback.
        index: PortAudio index.  Valid only until the next enumeration - pass
            it to the backend right away, never store it.
        host_api: Windows audio API behind the device (``MME``, ``WASAPI``, ...).
        channels: Channel count in :attr:`direction`.
        default_sample_rate: Rate the driver prefers.  Opening a stream at
            16 kHz can fail on WASAPI, so capture falls back to this one and
            resamples.
        is_default: Whether this is the system default device.
    """

    id: str
    name: str
    direction: DeviceDirection
    index: int
    host_api: str = ""
    channels: int = 1
    default_sample_rate: float = 44100.0
    is_default: bool = False

    @property
    def label(self) -> str:
        """Text for the settings combo box."""
        if self.host_api:
            return f"{self.name} ({self.host_api})"
        return self.name

    def matches(self, spec: str) -> bool:
        """Whether ``spec`` refers to this device.

        Accepts the identifier, the cleaned name, the label or the raw name the
        driver reported - config files written by hand or by older versions
        keep working.
        """
        if not spec:
            return False
        # The identifier is compared as-is: it is already normalised, and
        # ``_normalise`` would eat the ``:`` separators it is built from.
        if spec.strip().casefold() == self.id:
            return True
        return _normalise(spec) in {_normalise(self.name), _normalise(self.label)}


@dataclass(frozen=True, slots=True)
class DeviceChange:
    """Difference between two enumerations."""

    added: tuple[AudioDevice, ...] = ()
    removed: tuple[AudioDevice, ...] = ()
    default_changed: bool = False

    def __bool__(self) -> bool:
        """True when anything actually changed."""
        return bool(self.added or self.removed or self.default_changed)


@dataclass(frozen=True, slots=True)
class StreamRequest:
    """Parameters for opening a capture stream.

    ``sample_rate`` and ``channels`` describe the *device* side.  When the
    device cannot deliver 16 kHz mono, capture opens the stream at whatever the
    driver accepts and converts afterwards.
    """

    device_index: int
    sample_rate: int
    channels: int
    block_frames: int
    raw: bool = False


#: Called by the backend once per captured block, on the real-time audio
#: thread: ``(pcm, overflowed)``.  Implementations must copy the bytes and
#: return - see :mod:`ayris.audio.capture` for what is allowed in there.
StreamCallback = Callable[[bytes, bool], None]


class AudioStream(Protocol):
    """An open capture stream."""

    @property
    def sample_rate(self) -> int:
        """Rate the device actually delivers."""

    @property
    def channels(self) -> int:
        """Channel count the device actually delivers."""

    @property
    def active(self) -> bool:
        """Whether the device is still feeding the callback."""

    def start(self) -> None:
        """Begin delivering blocks to the callback."""

    def stop(self) -> None:
        """Stop delivering blocks; the stream stays open."""

    def close(self) -> None:
        """Release the device.  Must tolerate being called twice."""


@dataclass(frozen=True, slots=True)
class PlaybackRequest:
    """Parameters for opening a playback stream.

    Unlike capture, playback is pull-based: PortAudio asks for the next block
    and the player fills it.  ``block_frames`` therefore sets the latency floor -
    a stop cannot take effect faster than the block already handed to the driver,
    which is why the player keeps it small.
    """

    device_index: int
    sample_rate: int
    channels: int
    block_frames: int
    raw: bool = False


class DeviceEnumerator(Protocol):
    """The part of a backend that only lists hardware.

    Split out from :class:`AudioBackend` so that :func:`list_devices` and
    :func:`resolve_device` work for playback too: the TTS player needs the same
    stable identifiers and the same "device vanished" handling, but has no use
    for a capture stream.
    """

    def raw_devices(self) -> Sequence[RawDevice]:
        """Enumerate devices.

        Returns an empty sequence on a machine with no sound card instead of
        raising.

        Raises:
            AudioError: If the audio library itself is unusable.
        """

    def refresh(self) -> None:
        """Re-scan the hardware.

        PortAudio caches the device list at initialisation, so newly plugged
        devices can stay invisible until this is called. Reinitialisation
        invalidates all open PortAudio streams in the process, including streams
        from other backend instances.
        """


class AudioBackend(DeviceEnumerator, Protocol):
    """Everything the capture pipeline needs from PortAudio."""

    def open_input_stream(self, request: StreamRequest, callback: StreamCallback) -> AudioStream:
        """Open a capture stream.

        Raises:
            AudioError: If the device rejects the requested format or vanished
                between enumeration and this call.
        """

    def supports_rate(self, request: StreamRequest) -> bool:
        """Whether the device accepts this exact format without conversion."""


class OutputStream(Protocol):
    """An open playback stream.

    Deliberately not :class:`AudioStream`: playback has no callback of its own
    and needs :meth:`write`, while capture needs neither.  Sharing one Protocol
    would leave both sides with methods that raise.
    """

    @property
    def sample_rate(self) -> int:
        """Rate the device accepted."""

    @property
    def channels(self) -> int:
        """Channel count the device accepted."""

    @property
    def active(self) -> bool:
        """Whether the device is still consuming samples."""

    def start(self) -> None:
        """Begin consuming written samples."""

    def write(self, pcm: bytes) -> bool | None:
        """Queue ``int16`` samples, blocking while the buffer is full.

        Raises:
            AudioError: The device was lost mid-playback.
        """

    def drain(self) -> bool:
        """Дождаться потребления записанных samples и остановить stream.

        Только True подтверждает полный вывод; write и latency его не доказывают.
        Вызов допустим только на writer thread, отмена через stop должна его прерывать.
        Abort до завершения drain возвращает False; поздняя отмена не отзывает True.
        """

    def stop(self) -> bool | None:
        """Stop now, discarding anything already queued.

        Discarding is the point: «Айрис, стоп» must not be followed by half a
        second of buffered speech.  Implementations use PortAudio's ``abort``
        rather than ``stop``, which drains. False means that stopping failed;
        legacy backends may return None on success.
        """

    def close(self) -> bool | None:
        """Release the device; False means failure. Must tolerate a second call."""


class PlaybackBackend(DeviceEnumerator, Protocol):
    """What the TTS player needs from PortAudio."""

    def open_output_stream(self, request: PlaybackRequest) -> OutputStream:
        """Open a playback stream in blocking-write mode.

        Raises:
            AudioError: If the device rejects the format or vanished between
                enumeration and this call.
        """


# --------------------------------------------------------------------- naming


def clean_device_name(name: str) -> str:
    """Strip the positional duplicate counter and collapse whitespace."""
    cleaned = _ENUMERATION_PREFIX.sub("(", name)
    return _WHITESPACE.sub(" ", cleaned).strip()


def device_id(name: str, host_api: str, direction: DeviceDirection) -> str:
    """Build the stable identifier for a device.

    Readable on purpose - it ends up in ``config.toml``, and a user who edits it
    by hand should be able to tell which microphone a line refers to.
    """
    return f"{direction.value}:{_normalise(host_api)}:{_normalise(clean_device_name(name))}"


def _normalise(text: str) -> str:
    """Casefold, collapse whitespace and free the identifier separator."""
    return _WHITESPACE.sub(" ", text).strip().casefold().replace(":", "_")


# ---------------------------------------------------------------- enumeration


#: Sentinel PortAudio index for a live Windows endpoint discovered via Core Audio
#: that is not yet in PortAudio's cached device table. Opening it triggers a
#: coordinated PortAudio rescan to obtain a real index.
UNSCANNED_DEVICE_INDEX: Final = -1

_WINDOWS_WASAPI_HOST_API: Final = "Windows WASAPI"

_RESCAN_LOCK: Final = threading.Lock()
_OWNERS_LOCK: Final = threading.Lock()
_PORTAUDIO_OWNERS: dict[
    int, tuple[weakref.ref[Any], Callable[[], AbstractContextManager[bool]]]
] = {}
_NEXT_OWNER_ID = 0


def _build_device_list(
    raw_entries: Sequence[RawDevice],
    direction: DeviceDirection,
    *,
    raw: bool = False,
) -> tuple[AudioDevice, ...]:
    devices: list[AudioDevice] = []
    seen: dict[str, int] = {}
    for entry in raw_entries:
        channels = entry.channels(direction)
        if channels <= 0 or (raw and "wasapi" not in entry.host_api.casefold()):
            continue
        base = device_id(entry.name, entry.host_api, direction)
        count = seen.get(base, 0) + 1
        seen[base] = count
        is_default = entry.is_host_default(direction) if raw else entry.is_default(direction)
        devices.append(
            AudioDevice(
                id=base if count == 1 else f"{base}#{count}",
                name=clean_device_name(entry.name),
                direction=direction,
                index=entry.index,
                host_api=entry.host_api,
                channels=channels,
                default_sample_rate=entry.default_sample_rate,
                is_default=is_default,
            )
        )
    return tuple(devices)


def _is_wasapi_host(host_api: str) -> bool:
    return "wasapi" in host_api.casefold()


def merge_live_wasapi_devices(
    portaudio_devices: Sequence[RawDevice],
    live_endpoints: Sequence[RawDevice],
) -> tuple[RawDevice, ...]:
    """Reconcile PortAudio's cached device list with live active Windows WASAPI endpoints.

    Newly connected Bluetooth / USB devices appear immediately (with
    :data:`UNSCANNED_DEVICE_INDEX`), disconnected WASAPI entries disappear, and
    already-known WASAPI devices retain their real PortAudio index while
    picking up fresh default-endpoint flags. Non-WASAPI host APIs are left
    intact so existing callers outside WASAPI RAW mode keep working.
    """
    existing_in: dict[str, deque[RawDevice]] = defaultdict(deque)
    existing_out: dict[str, deque[RawDevice]] = defaultdict(deque)
    non_wasapi: list[RawDevice] = []

    for entry in portaudio_devices:
        if not _is_wasapi_host(entry.host_api):
            non_wasapi.append(entry)
            continue
        if entry.max_input_channels > 0:
            key = device_id(entry.name, entry.host_api, DeviceDirection.INPUT)
            existing_in[key].append(entry)
        if entry.max_output_channels > 0:
            key = device_id(entry.name, entry.host_api, DeviceDirection.OUTPUT)
            existing_out[key].append(entry)

    live_default_in = next(
        (
            device_id(ep.name, ep.host_api, DeviceDirection.INPUT)
            for ep in live_endpoints
            if ep.max_input_channels > 0 and (ep.host_default_input or ep.default_input)
        ),
        None,
    )
    live_default_out = next(
        (
            device_id(ep.name, ep.host_api, DeviceDirection.OUTPUT)
            for ep in live_endpoints
            if ep.max_output_channels > 0 and (ep.host_default_output or ep.default_output)
        ),
        None,
    )
    has_non_wasapi_default_in = any(
        entry.default_input and entry.max_input_channels > 0 for entry in non_wasapi
    )
    has_non_wasapi_default_out = any(
        entry.default_output and entry.max_output_channels > 0 for entry in non_wasapi
    )
    live_default_in_in_pa = live_default_in in existing_in if live_default_in else True
    live_default_out_in_pa = live_default_out in existing_out if live_default_out else True

    merged: list[RawDevice] = []
    for entry in non_wasapi:
        clear_in = entry.default_input and not live_default_in_in_pa
        clear_out = entry.default_output and not live_default_out_in_pa
        if clear_in or clear_out:
            merged.append(
                replace(
                    entry,
                    default_input=False if clear_in else entry.default_input,
                    default_output=False if clear_out else entry.default_output,
                )
            )
        else:
            merged.append(entry)

    for endpoint in live_endpoints:
        if endpoint.max_output_channels > 0:
            key = device_id(endpoint.name, endpoint.host_api, DeviceDirection.OUTPUT)
            is_def = bool(endpoint.host_default_output or endpoint.default_output)
            mark_global_def = is_def and (
                not has_non_wasapi_default_out or not live_default_out_in_pa
            )
            if existing_out[key]:
                cached = existing_out[key].popleft()
                merged.append(
                    replace(
                        cached,
                        default_output=mark_global_def or cached.default_output,
                        host_default_output=is_def,
                    )
                )
            else:
                merged.append(
                    replace(
                        endpoint,
                        index=UNSCANNED_DEVICE_INDEX,
                        default_output=mark_global_def,
                        host_default_output=is_def,
                    )
                )
        if endpoint.max_input_channels > 0:
            key = device_id(endpoint.name, endpoint.host_api, DeviceDirection.INPUT)
            is_def = bool(endpoint.host_default_input or endpoint.default_input)
            mark_global_def = is_def and (
                not has_non_wasapi_default_in or not live_default_in_in_pa
            )
            if existing_in[key]:
                cached = existing_in[key].popleft()
                merged.append(
                    replace(
                        cached,
                        default_input=mark_global_def or cached.default_input,
                        host_default_input=is_def,
                    )
                )
            else:
                merged.append(
                    replace(
                        endpoint,
                        index=UNSCANNED_DEVICE_INDEX,
                        default_input=mark_global_def,
                        host_default_input=is_def,
                    )
                )
    return tuple(merged)


def list_devices(
    backend: DeviceEnumerator,
    direction: DeviceDirection = DeviceDirection.INPUT,
    *,
    raw: bool = False,
) -> tuple[AudioDevice, ...]:
    """Enumerate usable devices in one direction.

    Devices with no channels in ``direction`` are dropped: PortAudio lists
    every endpoint twice, once per direction, with a zero channel count on the
    side it cannot serve.

    Identifiers are made unique within the returned tuple.  Two physically
    identical devices normalise to the same name, so the second and later ones
    get a ``#N`` suffix; their order follows PortAudio's, which is stable as
    long as neither device is unplugged.

    Raises:
        AudioError: If the backend cannot enumerate at all.  A machine with no
            devices is not an error - it returns an empty tuple.
    """
    return _build_device_list(backend.raw_devices(), direction, raw=raw)


def list_live_devices(
    backend: DeviceEnumerator,
    direction: DeviceDirection = DeviceDirection.INPUT,
    *,
    raw: bool = False,
) -> tuple[AudioDevice, ...]:
    """Enumerate live active devices without reinitialising PortAudio.

    On Windows with :class:`SoundDeviceBackend`, queries Core Audio
    (``IMMDeviceEnumerator``) so Bluetooth and USB devices plugged in after
    startup appear immediately while open playback streams stay untouched.
    """
    live_fn = getattr(backend, "live_raw_devices", None)
    entries = live_fn() if callable(live_fn) else backend.raw_devices()
    return _build_device_list(entries, direction, raw=raw)


def resolve_live_device(
    backend: DeviceEnumerator,
    spec: str = "",
    *,
    direction: DeviceDirection = DeviceDirection.INPUT,
    fallback: bool = False,
    raw: bool = False,
) -> AudioDevice:
    """Resolve ``spec`` against :func:`list_live_devices` without touching PortAudio streams."""
    devices = list_live_devices(backend, direction, raw=raw)
    if not devices:
        if raw:
            raise AudioError(
                f"no WASAPI {direction.value} devices available",
                user_message=f"Для эхокомпенсации нужно устройство {direction.role} WASAPI.",
            )
        raise AudioError(
            f"no {direction.value} devices available",
            user_message=(
                f"Не найдено ни одного устройства {direction.role}. {direction.missing_hint}"
            ),
        )
    if not spec:
        return next((device for device in devices if device.is_default), devices[0])
    found = find_device(devices, spec)
    if found is None and raw:
        legacy = find_device(list_live_devices(backend, direction, raw=False), spec)
        if legacy is not None:
            found = find_device(devices, legacy.name)
    if found is not None:
        return found
    if not fallback:
        hint = (
            "Выберите устройство WASAPI в настройках." if raw else "Выберите другое в настройках."
        )
        raise AudioError(
            f"{direction.value} device {spec!r} not found",
            user_message=f"Устройство {direction.role} «{spec}» не найдено. {hint}",
        )
    return next((device for device in devices if device.is_default), devices[0])


def register_portaudio_owner(
    owner: Any,
    suspend: Callable[[], AbstractContextManager[bool]],
) -> Callable[[], None]:
    """Register a process-local PortAudio stream owner so rescans can pause it safely.

    ``suspend`` must return a context manager that closes any open PortAudio
    stream owned by ``owner`` and prevents new ones from opening until exit,
    yielding ``True`` when the stream is released or ``False`` if it could not
    be paused in time.
    """
    global _NEXT_OWNER_ID
    ref = weakref.ref(owner)
    with _OWNERS_LOCK:
        _NEXT_OWNER_ID += 1
        token = _NEXT_OWNER_ID
        _PORTAUDIO_OWNERS[token] = (ref, suspend)

    def unregister() -> None:
        with _OWNERS_LOCK:
            _PORTAUDIO_OWNERS.pop(token, None)

    return unregister


def rescan_portaudio(backend: DeviceEnumerator, *, exclude: Any = None) -> bool:
    """Re-initialise PortAudio only after every other live stream owner in the process pauses.

    Returns ``True`` if ``backend.refresh()`` ran, or ``False`` if an owner
    could not release its stream in time (preserving active playback) or the
    backend does not support rescanning.
    """
    refresh = getattr(backend, "refresh", None)
    if not callable(refresh):
        return False
    with _RESCAN_LOCK:
        with _OWNERS_LOCK:
            dead: list[int] = []
            suspends: list[Callable[[], AbstractContextManager[bool]]] = []
            for token, (ref, suspend) in _PORTAUDIO_OWNERS.items():
                target = ref()
                if target is None:
                    dead.append(token)
                elif target is not exclude:
                    suspends.append(suspend)
            for token in dead:
                _PORTAUDIO_OWNERS.pop(token, None)

        with ExitStack() as stack:
            for suspend in suspends:
                try:
                    paused = stack.enter_context(suspend())
                except Exception as exc:
                    _log.debug("portaudio rescan: не удалось приостановить поток: %s", str(exc))
                    return False
                if not paused:
                    _log.debug("portaudio rescan: отложен, поток вывода занят")
                    return False
            refresh()
            return True


def _spec_device_name(spec: str) -> str:
    """Extract the normalised device name part from an id or raw device spec."""
    text = spec.strip()
    if ":" in text:
        parts = text.split(":", 2)
        if len(parts) == 3 and parts[0].casefold() in ("input", "output"):
            name = parts[2]
            if "#" in name:
                head, _, tail = name.rpartition("#")
                if tail.isdigit():
                    name = head
            return _normalise(clean_device_name(name))
    return _normalise(clean_device_name(text))


def _find_cross_api_output(backend: DeviceEnumerator, spec: str) -> AudioDevice | None:
    """Find a non-WASAPI PortAudio output matching ``spec`` (e.g. Bluetooth skipped by WASAPI)."""
    target = _spec_device_name(spec)
    if not target:
        return None
    candidates = [
        device
        for device in list_devices(backend, DeviceDirection.OUTPUT, raw=False)
        if device.index >= 0
    ]
    # Exact normalised name match first, preferring DirectSound over MME.
    exact = [device for device in candidates if _normalise(device.name) == target]
    if exact:
        exact.sort(key=lambda dev: (0 if "directsound" in dev.host_api.casefold() else 1))
        return exact[0]
    # MME truncates long device names (common on Bluetooth headsets) at 31 characters.
    prefix = [
        device
        for device in candidates
        if len(device.name) >= 28 and target.startswith(_normalise(device.name))
    ]
    if prefix:
        return prefix[0]
    return None


def _default_output_stale(backend: DeviceEnumerator, *, raw: bool) -> bool:
    """Whether the live Windows default output differs from PortAudio's cached default."""
    live_fn = getattr(backend, "live_raw_devices", None)
    if not callable(live_fn):
        return False
    try:
        live_outputs = _build_device_list(live_fn(), DeviceDirection.OUTPUT, raw=raw)
        cached_outputs = list_devices(backend, DeviceDirection.OUTPUT, raw=raw)
    except AudioError:
        return False
    live_default = next((device for device in live_outputs if device.is_default), None)
    if live_default is None:
        return False
    if live_default.index < 0:
        return True
    cached_default = next((device for device in cached_outputs if device.is_default), None)
    return cached_default is not None and cached_default.id != live_default.id


def resolve_playback_device(
    backend: DeviceEnumerator,
    spec: str = "",
    *,
    fallback: bool = False,
    raw: bool = False,
    owner: Any = None,
) -> tuple[AudioDevice, bool]:
    """Resolve an output device for playback, safely rescanning PortAudio on hot-plug.

    Returns ``(device, effective_raw)``. If a newly connected Bluetooth / USB
    device is missing from PortAudio's startup cache — or if the system default
    moved to a newly plugged device — PortAudio is rescanned once after pausing
    other stream owners. If ``raw=True`` cannot locate an explicitly selected
    device in PortAudio's WASAPI list even after rescan, falls back to a
    matching DirectSound/MME device with ``effective_raw=False`` so audio still
    plays while AEC stays honestly unverified.
    """
    if not spec and _default_output_stale(backend, raw=raw):
        rescan_portaudio(backend, exclude=owner)
    try:
        return (
            resolve_device(
                backend,
                spec,
                direction=DeviceDirection.OUTPUT,
                fallback=False,
                raw=raw,
            ),
            raw,
        )
    except AudioError:
        pass

    rescan_portaudio(backend, exclude=owner)
    try:
        return (
            resolve_device(
                backend,
                spec,
                direction=DeviceDirection.OUTPUT,
                fallback=False,
                raw=raw,
            ),
            raw,
        )
    except AudioError:
        if spec and raw:
            cross_api = _find_cross_api_output(backend, spec)
            if cross_api is not None:
                _log.info(
                    "устройство вывода %r не найдено в WASAPI, использую %s без RAW",
                    spec,
                    cross_api.label,
                )
                return cross_api, False
        if not fallback:
            raise
    return (
        resolve_device(
            backend,
            spec,
            direction=DeviceDirection.OUTPUT,
            fallback=True,
            raw=raw,
        ),
        raw,
    )


def default_device(
    backend: DeviceEnumerator,
    direction: DeviceDirection = DeviceDirection.INPUT,
) -> AudioDevice | None:
    """Return the system default device, or the first one, or ``None``."""
    devices = list_devices(backend, direction)
    for device in devices:
        if device.is_default:
            return device
    return devices[0] if devices else None


def find_device(devices: Iterable[AudioDevice], spec: str) -> AudioDevice | None:
    """Find the device ``spec`` refers to, or ``None``."""
    if not spec:
        return None
    return next((device for device in devices if device.matches(spec)), None)


def resolve_device(
    backend: DeviceEnumerator,
    spec: str = "",
    *,
    direction: DeviceDirection = DeviceDirection.INPUT,
    fallback: bool = False,
    raw: bool = False,
) -> AudioDevice:
    """Pick the device to open.

    Args:
        backend: Source of the device list.
        spec: Identifier or name from the settings.  Empty means "system
            default".
        direction: Capture or playback.
        fallback: When the requested device is missing, use the default instead
            of failing.  Capture sets this on the first start so a stale entry
            in the settings cannot leave the user without a microphone; hot-plug
            handling leaves it off, because there the point is to notice that
            the device is gone.
        raw: Resolve to a WASAPI endpoint when the stream needs RAW mode.

    Raises:
        AudioError: If there are no devices at all, or ``spec`` does not match
            any of them and ``fallback`` is off.
    """
    devices = list_devices(backend, direction, raw=raw)
    if not devices:
        if raw:
            raise AudioError(
                f"no WASAPI {direction.value} devices available",
                user_message=f"Для эхокомпенсации нужно устройство {direction.role} WASAPI.",
            )
        raise AudioError(
            f"no {direction.value} devices available",
            user_message=(
                f"Не найдено ни одного устройства {direction.role}. {direction.missing_hint}"
            ),
        )
    if not spec:
        return next((device for device in devices if device.is_default), devices[0])
    found = find_device(devices, spec)
    if found is None and raw:
        legacy = find_device(list_devices(backend, direction), spec)
        if legacy is not None:
            found = find_device(devices, legacy.name)
    if found is not None:
        return found
    if not fallback:
        hint = (
            "Выберите устройство WASAPI в настройках." if raw else "Выберите другое в настройках."
        )
        raise AudioError(
            f"{direction.value} device {spec!r} not found",
            user_message=f"Устройство {direction.role} «{spec}» не найдено. {hint}",
        )
    chosen = next((device for device in devices if device.is_default), devices[0])
    _log.warning(
        "device %r is gone, falling back to %r", spec, chosen.id, extra={"device": chosen.id}
    )
    return chosen


def diff_devices(
    before: Sequence[AudioDevice],
    after: Sequence[AudioDevice],
) -> DeviceChange:
    """Compare two enumerations by identifier."""
    old = {device.id for device in before}
    new = {device.id for device in after}
    added = tuple(device for device in after if device.id not in old)
    removed = tuple(device for device in before if device.id not in new)
    old_default = next((device.id for device in before if device.is_default), None)
    new_default = next((device.id for device in after if device.is_default), None)
    return DeviceChange(
        added=added,
        removed=removed,
        default_changed=bool(before) and old_default != new_default,
    )


def describe_devices(devices: Sequence[AudioDevice]) -> str:
    """One-line summary for the log."""
    if not devices:
        return "<none>"
    return ", ".join(f"{device.label}{'*' if device.is_default else ''}" for device in devices)


# ------------------------------------------------------------------- backends


class _SoundDeviceStream:
    """:class:`AudioStream` over ``sounddevice.RawInputStream``."""

    __slots__ = ("_channels", "_closed", "_route", "_sample_rate", "_stream")

    def __init__(self, stream: Any, sample_rate: int, channels: int, route: Any = None) -> None:
        self._stream = stream
        self._sample_rate = sample_rate
        self._channels = channels
        self._closed = False
        self._route = route

    def route_snapshot(self) -> Any:
        """Свежий снимок фактического stream; callback не вызывает COM."""
        return self._route.snapshot() if self._route is not None else None

    @property
    def sample_rate(self) -> int:
        """Rate the device delivers."""
        return self._sample_rate

    @property
    def channels(self) -> int:
        """Channel count the device delivers."""
        return self._channels

    @property
    def active(self) -> bool:
        """Whether PortAudio still considers the stream alive."""
        if self._closed:
            return False
        try:
            return bool(self._stream.active)
        except Exception:  # a dead device raises PortAudioError here
            return False

    def start(self) -> None:
        """Start the device."""
        try:
            self._stream.start()
        except Exception as exc:  # PortAudioError et al.
            raise AudioError(f"cannot start audio stream: {exc}") from exc

    def stop(self) -> None:
        """Stop the device, keeping it open."""
        if self._closed:
            return
        try:
            self._stream.stop()
        except Exception as exc:  # unplugged devices fail to stop
            _log.debug("ignoring error while stopping audio stream: %s", exc)

    def close(self) -> None:
        """Release the device."""
        if self._closed:
            return
        self._closed = True
        if self._route is not None:
            self._route.close()
        try:
            self._stream.close(ignore_errors=True)
        except Exception as exc:  # see above
            _log.debug("ignoring error while closing audio stream: %s", exc)


class _SoundDeviceOutput:
    """:class:`OutputStream` over ``sounddevice.RawOutputStream``."""

    __slots__ = (
        "_abort_revision",
        "_aborted",
        "_channels",
        "_close_ok",
        "_closed",
        "_route",
        "_sample_rate",
        "_state_lock",
        "_stream",
    )

    def __init__(self, stream: Any, sample_rate: int, channels: int, route: Any = None) -> None:
        self._stream = stream
        self._sample_rate = sample_rate
        self._channels = channels
        self._closed = False
        self._close_ok = False
        self._state_lock = threading.Lock()
        self._abort_revision = 0
        self._aborted = False
        self._route = route

    def route_snapshot(self) -> Any:
        """Снимок выхода, включая реальные endpoint, уровни и reported DSP."""
        return self._route.snapshot() if self._route is not None else None

    @property
    def sample_rate(self) -> int:
        """Rate the device accepted."""
        return self._sample_rate

    @property
    def channels(self) -> int:
        """Channel count the device accepted."""
        return self._channels

    @property
    def latency(self) -> float:
        """Оценка output latency PortAudio для render-reference."""
        return float(self._stream.latency)

    def _is_closed(self) -> bool:
        """Whether :meth:`close` has run.

        A method rather than a bare attribute read because ``close()`` is called
        from the thread that cancels playback while :meth:`write` is blocked
        inside PortAudio.  Reading ``self._closed`` twice around that call looks
        redundant to a type checker - it narrows the second read to ``False`` and
        calls the branch unreachable - but the value genuinely changes in between.
        """
        return self._closed

    @property
    def active(self) -> bool:
        """Whether PortAudio still considers the stream alive."""
        if self._closed:
            return False
        try:
            return bool(self._stream.active)
        except Exception:  # a dead device raises PortAudioError here
            return False

    def start(self) -> None:
        """Start the device."""
        with self._state_lock:
            revision = self._abort_revision
        try:
            self._stream.start()
        except Exception as exc:  # PortAudioError et al.
            raise AudioError(
                f"cannot start output stream: {exc}",
                user_message="Не удалось начать воспроизведение.",
            ) from exc
        with self._state_lock:
            if not self._closed and revision == self._abort_revision:
                self._aborted = False

    def write(self, pcm: bytes) -> bool | None:
        """Hand samples to PortAudio, blocking while its buffer is full.

        Raises:
            AudioError: The device was lost.  Writing to a closed stream is not
                an error - a cancel racing the writer is the normal path, and
                the player checks its own flag right after.
        """
        if self._closed or not pcm:
            return None
        try:
            return bool(self._stream.write(pcm))
        except Exception as exc:  # PortAudioError on unplug, ValueError on size
            if self._is_closed():
                return None
            raise AudioError(
                f"cannot write to output stream: {exc}",
                user_message="Воспроизведение прервалось: устройство недоступно.",
            ) from exc

    def stop(self) -> bool:
        """Abort playback, discarding what PortAudio still holds."""
        with self._state_lock:
            if self._closed:
                return self._close_ok
            self._aborted = True
            self._abort_revision += 1
        try:
            # abort() drops the buffered tail; stop() would play it out.
            self._stream.abort(ignore_errors=False)
        except Exception as exc:  # unplugged devices fail to abort
            _log.debug("ignoring error while aborting output stream: %s", exc)
            return False
        return True

    def drain(self) -> bool:
        """PortAudio stop ждёт воспроизведения буфера, в отличие от abort."""
        with self._state_lock:
            if self._closed or self._aborted:
                return False
            revision = self._abort_revision
        try:
            self._stream.stop(ignore_errors=False)
        except Exception as exc:
            _log.debug("не удалось дождаться вывода аудио: %s", exc)
            return False
        # Не держать lock во время PortAudio stop: abort должен отпустить writer.
        with self._state_lock:
            return not self._closed and not self._aborted and revision == self._abort_revision

    def close(self) -> bool:
        """Release the device."""
        with self._state_lock:
            if self._closed:
                return self._close_ok
            self._closed = True
            self._abort_revision += 1
        if self._route is not None:
            self._route.close()
        try:
            self._stream.close(ignore_errors=False)
        except Exception as exc:  # see above
            _log.debug("ignoring error while closing output stream: %s", exc)
            return False
        self._close_ok = True
        return True


class SoundDeviceBackend:
    """PortAudio through :mod:`sounddevice`.

    The import is deferred into the methods on purpose.  ``import sounddevice``
    loads the PortAudio shared library at import time, which fails on machines
    and CI runners without one; a module-level import would then break
    collection of every test that merely mentions audio.  Deferring it turns
    that into an :class:`~ayris.core.errors.AudioError` from the one call that
    needs the library.
    """

    __slots__ = ("_module",)

    def __init__(self) -> None:
        self._module: Any | None = None

    def _sd(self) -> Any:
        """Import :mod:`sounddevice` once.

        Raises:
            AudioError: If the module or PortAudio itself is missing.
        """
        if self._module is None:
            try:
                import sounddevice  # deferred on purpose, see the class docstring
            except (ImportError, OSError) as exc:
                raise AudioError(
                    f"sounddevice/PortAudio is unavailable: {exc}",
                    user_message="Звуковая подсистема недоступна: не удалось загрузить PortAudio.",
                ) from exc
            self._module = sounddevice
        return self._module

    def raw_devices(self) -> Sequence[RawDevice]:
        """Enumerate PortAudio devices."""
        sd = self._sd()
        try:
            entries = list(sd.query_devices())
            host_apis = list(sd.query_hostapis())
            default_in, default_out = self._defaults(sd)
        except Exception as exc:  # PortAudio raises library-specific types
            raise AudioError(
                f"cannot enumerate audio devices: {exc}",
                user_message="Не удалось получить список аудиоустройств.",
            ) from exc

        devices: list[RawDevice] = []
        for index, entry in enumerate(entries):
            api_index = int(entry.get("hostapi", -1))
            api_name = ""
            if 0 <= api_index < len(host_apis):
                api_name = str(host_apis[api_index].get("name", ""))
            host = host_apis[api_index] if api_name else {}
            if _is_unusable_host_api(api_name):
                # WDM-KS variants cannot be opened the way Ayris captures; skip
                # them so a stale one cannot be picked and wedge capture.
                continue
            devices.append(
                RawDevice(
                    index=index,
                    name=str(entry.get("name", f"device {index}")),
                    host_api=api_name,
                    max_input_channels=int(entry.get("max_input_channels", 0)),
                    max_output_channels=int(entry.get("max_output_channels", 0)),
                    default_sample_rate=float(entry.get("default_samplerate", 44100.0)),
                    default_input=index == default_in,
                    default_output=index == default_out,
                    host_default_input=index == host.get("default_input_device"),
                    host_default_output=index == host.get("default_output_device"),
                )
            )
        return tuple(devices)

    def live_raw_devices(self) -> Sequence[RawDevice]:
        """Enumerate devices merged with live Windows Core Audio endpoints.

        Never calls :meth:`refresh`, so active PortAudio streams stay intact.
        Falls back to :meth:`raw_devices` on non-Windows platforms, when
        ``raw_devices`` or ``sounddevice`` is mocked in tests, or if Core Audio
        cannot be reached.
        """
        cached = self.raw_devices()
        if sys.platform != "win32":
            return cached
        if type(self).raw_devices is not SoundDeviceBackend.raw_devices:
            return cached
        if self._module is None or not hasattr(self._module, "__file__"):
            return cached
        live = _query_windows_wasapi_endpoints()
        if live is None:
            return cached
        return merge_live_wasapi_devices(cached, live)

    def refresh(self) -> None:
        """Re-initialise PortAudio so hot-plugged devices become visible."""
        sd = self._sd()
        try:
            sd._terminate()  # the documented way to re-scan devices
            sd._initialize()
        except Exception as exc:  # never let a rescan kill the worker
            _log.debug("PortAudio rescan failed: %s", exc)

    def open_input_stream(self, request: StreamRequest, callback: StreamCallback) -> AudioStream:
        """Open a raw ``int16`` capture stream."""
        sd = self._sd()

        timed = getattr(callback, "timed", None)
        legacy = timed is not None and self._legacy_wasapi_timing(sd, request.device_index)
        clock = LegacyWasapiCaptureClock() if legacy else CaptureClock()

        def _shim(indata: Any, _frames: int, _time: Any, status: Any) -> None:
            """Adapt PortAudio's callback to :data:`StreamCallback`.

            Runs on the audio thread: copy the driver's buffer (it is reused
            for the next block) and hand it over.  Nothing else belongs here.
            """
            if timed is None:
                callback(bytes(indata), bool(status))
                return
            # QPC и непрерывная sample clock: GetTickCount64 слишком груб для AEC.
            timestamp = float("nan")
            try:
                adc, current = float(_time.inputBufferAdcTime), float(_time.currentTime)
                timestamp = clock.timestamp(
                    adc, current, _frames, request.sample_rate, bool(status)
                )
            except (AttributeError, TypeError, ValueError):
                pass
            timed(bytes(indata), bool(status), timestamp)

        try:
            options = self._raw_options(sd, request.device_index, request.raw)
            stream = sd.RawInputStream(
                device=request.device_index,
                samplerate=request.sample_rate,
                channels=request.channels,
                dtype="int16",
                blocksize=0 if legacy else request.block_frames,
                callback=_shim,
                **options,
            )
        except Exception as exc:  # PortAudioError, ValueError, OSError
            raise AudioError(
                f"cannot open device {request.device_index} at "
                f"{request.sample_rate} Hz / {request.channels}ch: {exc}",
                user_message="Не удалось открыть микрофон. "
                "Возможно, он занят другой программой.",
            ) from exc
        if isinstance(clock, LegacyWasapiCaptureClock):
            clock.synchronize(lambda: float(stream.time))
        route = self._observe_route(sd, stream, output=False, raw=request.raw)
        return _SoundDeviceStream(stream, request.sample_rate, request.channels, route)

    @staticmethod
    def _legacy_wasapi_timing(sd: Any, index: int) -> bool:
        """Только подтверждённая сборка с ошибкой знака input padding."""
        if sys.platform != "win32":
            return False
        try:
            version, description = sd.get_portaudio_version()
            device = sd.query_devices(index)
            host = sd.query_hostapis(device["hostapi"])
            return bool(
                version == 0x130700
                and description == "PortAudio V19.7.0-devel, revision unknown"
                and host["name"] == "Windows WASAPI"
            )
        except Exception:
            return False

    def supports_rate(self, request: StreamRequest) -> bool:
        """Ask PortAudio whether the device accepts this format."""
        sd = self._sd()
        try:
            sd.check_input_settings(
                device=request.device_index,
                samplerate=request.sample_rate,
                channels=request.channels,
                dtype="int16",
                **self._raw_options(sd, request.device_index, request.raw, checking=True),
            )
        except Exception:  # "unsupported" is reported as an exception
            return False
        return True

    def open_output_stream(self, request: PlaybackRequest) -> OutputStream:
        """Open a raw ``int16`` playback stream in blocking-write mode.

        No callback: the player already owns a thread and writing from it is
        both simpler and safer than filling a driver buffer from a real-time
        callback that may not allocate.  PortAudio blocks the write when its
        buffer is full, which is exactly the pacing the player wants.
        """
        sd = self._sd()
        try:
            options = self._raw_options(sd, request.device_index, request.raw)
            stream = sd.RawOutputStream(
                device=request.device_index,
                samplerate=request.sample_rate,
                channels=request.channels,
                dtype="int16",
                blocksize=request.block_frames,
                **options,
            )
        except Exception as exc:  # PortAudioError, ValueError, OSError
            raise AudioError(
                f"cannot open output device {request.device_index} at "
                f"{request.sample_rate} Hz / {request.channels}ch: {exc}",
                user_message="Не удалось открыть устройство воспроизведения. "
                "Возможно, оно занято другой программой.",
            ) from exc
        route = self._observe_route(sd, stream, output=True, raw=request.raw)
        return _SoundDeviceOutput(stream, request.sample_rate, request.channels, route)

    @staticmethod
    def _raw_options(sd: Any, index: int, raw: bool, *, checking: bool = False) -> dict[str, Any]:
        if not raw:
            return {}
        from ayris.audio.aec_route import raw_settings

        result: dict[str, Any] = {"extra_settings": raw_settings(sd, index)}
        if not checking:
            result["latency"] = "high"
        return result

    @staticmethod
    def _observe_route(sd: Any, stream: Any, *, output: bool, raw: bool) -> Any:
        if not raw:
            return None
        from ayris.audio.wasapi_route import WasapiRoute

        try:
            return WasapiRoute(sd, stream, output=output, raw=True)
        except Exception:
            # Отказ наблюдателя не оставляет открытый native stream без владельца.
            stream.close()
            raise

    @staticmethod
    def _defaults(sd: Any) -> tuple[int, int]:
        """Read the default device indices, tolerating a deviceless machine."""
        try:
            default = sd.default.device
            return int(default[0]), int(default[1])
        except Exception as exc:  # raises when no device exists at all
            _log.debug("no default audio device: %s", exc)
            return -1, -1


# ------------------------------------------------ live Windows WASAPI queries


class _ComGuid(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def parse(cls, value: str) -> _ComGuid:
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class _PropertyKey(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("fmtid", _ComGuid),
        ("pid", ctypes.c_uint32),
    ]


class _PropBlob(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("cbSize", ctypes.c_uint32),
        ("pBlobData", ctypes.c_void_p),
    ]


class _PropVariantUnion(ctypes.Union):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("pwszVal", ctypes.c_void_p),
        ("blob", _PropBlob),
        ("pad", ctypes.c_ubyte * 16),
    ]


class _PropVariant(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("vt", ctypes.c_uint16),
        ("r1", ctypes.c_uint16),
        ("r2", ctypes.c_uint16),
        ("r3", ctypes.c_uint16),
        ("val", _PropVariantUnion),
    ]


_CLSID_MM_DEVICE_ENUMERATOR: Final = _ComGuid.parse("bcde0395-e52f-467c-8e3d-c4579291692e")
_IID_IMM_DEVICE_ENUMERATOR: Final = _ComGuid.parse("a95664d2-9614-4f35-a746-de8db63617e6")
_PKEY_DEVICE_FRIENDLY_NAME: Final = _PropertyKey(
    _ComGuid.parse("a45c254e-df1c-4efd-8020-67d146a850e0"), 14
)
_PKEY_AUDIO_ENGINE_DEVICE_FORMAT: Final = _PropertyKey(
    _ComGuid.parse("f19f064d-082c-4e27-bc73-6882a1bb8e4c"), 0
)
_DEVICE_STATE_ACTIVE: Final = 1
_CLSCTX_ALL: Final = 23
_RPC_E_CHANGED_MODE: Final = 0x80010106
_VT_LPWSTR: Final = 31
_VT_BLOB: Final = 65


def _com_call(pointer: ctypes.c_void_p, slot: int, *argtypes: Any) -> Any:
    if not pointer.value:
        raise RuntimeError("COM interface missing")
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, *argtypes)
    return prototype(table[slot])


def _com_release(pointer: ctypes.c_void_p) -> None:
    if pointer.value:
        _com_call(pointer, 2)(pointer)
        pointer.value = None


def _ole32() -> Any:
    library = ctypes.WinDLL("ole32")
    library.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.CoInitializeEx.restype = ctypes.c_int32
    library.CoUninitialize.argtypes = []
    library.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    library.CoTaskMemFree.restype = None
    library.CoCreateInstance.argtypes = [
        ctypes.POINTER(_ComGuid),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_ComGuid),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.CoCreateInstance.restype = ctypes.c_int32
    library.PropVariantClear.argtypes = [ctypes.POINTER(_PropVariant)]
    library.PropVariantClear.restype = ctypes.c_int32
    return library


def _com_endpoint_id(device: ctypes.c_void_p, ole: Any) -> str:
    raw_id = ctypes.c_void_p()
    hr = _com_call(device, 5, ctypes.POINTER(ctypes.c_void_p))(device, ctypes.byref(raw_id))
    if hr < 0 or not raw_id.value:
        return ""
    try:
        return ctypes.wstring_at(raw_id.value)
    finally:
        ole.CoTaskMemFree(raw_id)


def _com_default_endpoint_id(enumerator: ctypes.c_void_p, ole: Any, flow: int) -> str:
    # PortAudio WASAPI uses eConsole (0); fall back to eMultimedia (1).
    for role in (0, 1):
        endpoint = ctypes.c_void_p()
        hr = _com_call(
            enumerator,
            4,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        )(enumerator, flow, role, ctypes.byref(endpoint))
        if hr >= 0 and endpoint.value:
            try:
                endpoint_id = _com_endpoint_id(endpoint, ole)
                if endpoint_id:
                    return endpoint_id
            finally:
                _com_release(endpoint)
    return ""


def _com_read_endpoint_props(
    device: ctypes.c_void_p, ole: Any, *, is_output: bool
) -> tuple[str, int, float]:
    name = ""
    channels = 2 if is_output else 1
    sample_rate = 48000.0
    store = ctypes.c_void_p()
    hr = _com_call(device, 4, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p))(
        device, 0, ctypes.byref(store)
    )
    if hr < 0 or not store.value:
        return name, channels, sample_rate
    try:
        name_pv = _PropVariant()
        hr_name = _com_call(store, 5, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_PropVariant))(
            store, ctypes.byref(_PKEY_DEVICE_FRIENDLY_NAME), ctypes.byref(name_pv)
        )
        if hr_name >= 0:
            try:
                if name_pv.vt == _VT_LPWSTR and name_pv.val.pwszVal:
                    name = ctypes.wstring_at(name_pv.val.pwszVal)
            finally:
                ole.PropVariantClear(ctypes.byref(name_pv))

        fmt_pv = _PropVariant()
        hr_fmt = _com_call(store, 5, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_PropVariant))(
            store, ctypes.byref(_PKEY_AUDIO_ENGINE_DEVICE_FORMAT), ctypes.byref(fmt_pv)
        )
        if hr_fmt >= 0:
            try:
                if (
                    fmt_pv.vt == _VT_BLOB
                    and fmt_pv.val.blob.cbSize >= 8
                    and fmt_pv.val.blob.pBlobData
                ):
                    raw_fmt = ctypes.string_at(fmt_pv.val.blob.pBlobData, 8)
                    _tag, n_channels, n_rate = struct.unpack("<HHI", raw_fmt)
                    if n_channels > 0:
                        channels = int(n_channels)
                    if n_rate > 0:
                        sample_rate = float(n_rate)
            finally:
                ole.PropVariantClear(ctypes.byref(fmt_pv))
    finally:
        _com_release(store)
    return name, channels, sample_rate


def _query_windows_wasapi_endpoints() -> tuple[RawDevice, ...] | None:
    """Query active Windows Core Audio endpoints directly without touching PortAudio.

    Every COM pointer and ``PROPVARIANT`` is released on the calling thread
    before ``CoUninitialize``. Returns ``None`` outside Windows or if COM fails.
    """
    if sys.platform != "win32":
        return None
    ole = None
    initialized = False
    enumerator = ctypes.c_void_p()
    try:
        ole = _ole32()
        hr_init = int(ole.CoInitializeEx(None, 0))
        if (hr_init & 0xFFFFFFFF) != _RPC_E_CHANGED_MODE:
            if hr_init < 0:
                return None
            initialized = True
        hr_create = int(
            ole.CoCreateInstance(
                ctypes.byref(_CLSID_MM_DEVICE_ENUMERATOR),
                None,
                _CLSCTX_ALL,
                ctypes.byref(_IID_IMM_DEVICE_ENUMERATOR),
                ctypes.byref(enumerator),
            )
        )
        if hr_create < 0 or not enumerator.value:
            return None

        results: list[RawDevice] = []
        for flow, is_output in ((0, True), (1, False)):
            default_id = _com_default_endpoint_id(enumerator, ole, flow)
            collection = ctypes.c_void_p()
            hr_enum = _com_call(
                enumerator,
                3,
                ctypes.c_int,
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_void_p),
            )(enumerator, flow, _DEVICE_STATE_ACTIVE, ctypes.byref(collection))
            if hr_enum < 0 or not collection.value:
                continue
            try:
                count = ctypes.c_uint32()
                hr_count = _com_call(collection, 3, ctypes.POINTER(ctypes.c_uint32))(
                    collection, ctypes.byref(count)
                )
                if hr_count < 0:
                    continue
                for idx in range(count.value):
                    endpoint = ctypes.c_void_p()
                    hr_item = _com_call(
                        collection, 4, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
                    )(collection, idx, ctypes.byref(endpoint))
                    if hr_item < 0 or not endpoint.value:
                        continue
                    try:
                        endpoint_id = _com_endpoint_id(endpoint, ole)
                        name, channels, sample_rate = _com_read_endpoint_props(
                            endpoint, ole, is_output=is_output
                        )
                        if not name:
                            continue
                        is_default = bool(endpoint_id and endpoint_id == default_id)
                        results.append(
                            RawDevice(
                                index=UNSCANNED_DEVICE_INDEX,
                                name=name,
                                host_api=_WINDOWS_WASAPI_HOST_API,
                                max_input_channels=0 if is_output else channels,
                                max_output_channels=channels if is_output else 0,
                                default_sample_rate=sample_rate,
                                default_input=False if is_output else is_default,
                                default_output=is_default if is_output else False,
                                host_default_input=False if is_output else is_default,
                                host_default_output=is_default if is_output else False,
                            )
                        )
                    finally:
                        _com_release(endpoint)
            finally:
                _com_release(collection)
        return tuple(results)
    except Exception as exc:
        # Never pass exc object itself to logger: traceback locals may hold COM refs.
        _log.debug("live WASAPI enumeration unavailable: %s", str(exc))
        return None
    finally:
        with suppress(Exception):
            _com_release(enumerator)
        if initialized and ole is not None:
            with suppress(Exception):
                ole.CoUninitialize()
