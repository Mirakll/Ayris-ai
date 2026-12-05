"""Наблюдение фактического WASAPI stream, DSP и уровней, без записи/вывода.

PortAudio возвращает borrowed COM pointers: они используются только в потоке
открытия. Собственные service interfaces передаются наблюдателю через COM
marshaling и освобождаются до закрытия PortAudio stream. Неизвестный API/DSP
не считается выключенной обработкой. Firmware DSP этот API не измеряет.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import sys
import threading
import time
import uuid
from contextlib import suppress
from typing import Any, ClassVar

from ayris.audio.aec_route import StreamRoute


class _Guid(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def parse(cls, value: str) -> _Guid:
        return cls.from_buffer_copy(uuid.UUID(value).bytes_le)


class _Effect(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("id", _Guid),
        ("can_set", ctypes.c_int32),
        ("state", ctypes.c_int32),
    ]


_EFFECTS = _Guid.parse("4460b3ae-4b44-4527-8676-7548a8acd260")
_ENDPOINT_VOLUME = _Guid.parse("5cdf2c82-841e-4546-9722-0cf74078229a")
_SESSION_VOLUME = _Guid.parse("87ce5498-68d6-44e5-9215-6da47ef883d8")
_ENUMERATOR = _Guid.parse("a95664d2-9614-4f35-a746-de8db63617e6")
_ENUMERATOR_CLASS = _Guid.parse("bcde0395-e52f-467c-8e3d-c4579291692e")


def _call(pointer: ctypes.c_void_p, slot: int, *types: Any) -> Any:
    if not pointer.value:
        raise RuntimeError("COM interface missing")
    table = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, *types)
    return prototype(table[slot])


def _ok(result: int) -> None:
    if result < 0:
        raise RuntimeError(f"WASAPI HRESULT 0x{result & 0xffffffff:08x}")


def _release(pointer: ctypes.c_void_p) -> None:
    if pointer.value:
        _call(pointer, 2)(pointer)
        pointer.value = None


def _ole() -> Any:
    # HRESULT обрабатывается здесь, а не автоматическим OleDLL errcheck.
    library = ctypes.WinDLL("ole32")
    library.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    library.CoInitializeEx.restype = ctypes.c_int32
    library.CoUninitialize.argtypes = []
    library.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    library.CoTaskMemFree.restype = None
    library.CoMarshalInterThreadInterfaceInStream.argtypes = [
        ctypes.POINTER(_Guid),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.CoMarshalInterThreadInterfaceInStream.restype = ctypes.c_int32
    library.CoGetInterfaceAndReleaseStream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_Guid),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.CoGetInterfaceAndReleaseStream.restype = ctypes.c_int32
    library.CoCreateInstance.argtypes = [
        ctypes.POINTER(_Guid),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(_Guid),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    library.CoCreateInstance.restype = ctypes.c_int32
    library.CoReleaseMarshalData.argtypes = [ctypes.c_void_p]
    library.CoReleaseMarshalData.restype = ctypes.c_int32
    return library


def _init(ole: Any) -> bool:
    # S_OK/S_FALSE требуют парного CoUninitialize; уже выбранный STA не менять.
    try:
        result = int(ole.CoInitializeEx(None, 0))
    except OSError as exc:
        if getattr(exc, "winerror", 0) & 0xFFFFFFFF == 0x80010106:
            return False
        raise
    if result & 0xFFFFFFFF == 0x80010106:
        return False
    _ok(result)
    return True


def _get_id(device: ctypes.c_void_p, ole: Any) -> str:
    value = ctypes.c_void_p()
    _ok(_call(device, 5, ctypes.POINTER(ctypes.c_void_p))(device, ctypes.byref(value)))
    try:
        if value.value is None:
            raise RuntimeError("endpoint_id_missing")
        return ctypes.wstring_at(value.value)
    finally:
        ole.CoTaskMemFree(value)


def _service(client: ctypes.c_void_p, iid: _Guid) -> ctypes.c_void_p:
    pointer = ctypes.c_void_p()
    _ok(
        _call(client, 14, ctypes.POINTER(_Guid), ctypes.POINTER(ctypes.c_void_p))(
            client, ctypes.byref(iid), ctypes.byref(pointer)
        )
    )
    return pointer


def _marshal(ole: Any, client: ctypes.c_void_p, iid: _Guid) -> ctypes.c_void_p:
    service = _service(client, iid)
    stream = ctypes.c_void_p()
    try:
        _ok(
            ole.CoMarshalInterThreadInterfaceInStream(
                ctypes.byref(iid), service, ctypes.byref(stream)
            )
        )
        return stream
    finally:
        _release(service)


def _unmarshal(ole: Any, stream: ctypes.c_void_p, iid: _Guid) -> ctypes.c_void_p:
    result = ctypes.c_void_p()
    pointer, stream.value = ctypes.c_void_p(stream.value), None
    try:
        _ok(ole.CoGetInterfaceAndReleaseStream(pointer, ctypes.byref(iid), ctypes.byref(result)))
    except Exception:
        _release(result)
        raise
    return result


def _discard_marshaled(ole: Any, stream: ctypes.c_void_p) -> None:
    """Освободить marshal data, если consumer не получил этот IStream."""
    if not stream.value:
        return
    try:
        _ok(_call(stream, 5, ctypes.c_int64, ctypes.c_uint32, ctypes.c_void_p)(stream, 0, 0, None))
        _ok(ole.CoReleaseMarshalData(stream))
    finally:
        _release(stream)


class WasapiRoute:
    """Срок snapshot ограничен; любое наблюдённое изменение закрывает допуск.

    Только Windows 11 + WASAPI с IAudioEffectsManager, все reported effects OFF.
    Уникальный stream ID не заменяет endpoint ID и уровни; входят оба. Опрос
    ведётся в собственном apartment, вне callback/capture/detection locks.
    """

    def __init__(
        self, sd: Any, stream: Any, *, output: bool, raw: bool, sample_format: str = "int16"
    ) -> None:
        self.stream_id = uuid.uuid4().hex
        self._raw = raw
        self._rate = int(stream.samplerate)
        self._channels = int(stream.channels)
        self._format = sample_format
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._value = ""
        self._reason = "host_path_unverified"
        self._observed = 0.0
        self._revision = 0
        if sys.platform != "win32" or not raw:
            return
        effects, volume = ctypes.c_void_p(), ctypes.c_void_p()
        ole = None
        initialized = False
        try:
            version = sys.getwindowsversion()
            if version.build < 22000:
                return
            index = int(stream.device)
            device_info = sd.query_devices()[index]
            host = sd.query_hostapis()[device_info["hostapi"]]
            if "wasapi" not in str(host["name"]).casefold():
                return
            ole = _ole()
            initialized = _init(ole)
            library = ctypes.CDLL(sd._libname)
            get_device = library.PaWasapi_GetIMMDevice
            get_device.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
            get_device.restype = ctypes.c_int
            get_client = library.PaWasapi_GetAudioClient
            get_client.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
            get_client.restype = ctypes.c_int
            device, client = ctypes.c_void_p(), ctypes.c_void_p()
            _ok(get_device(index, ctypes.byref(device)))
            native = int(sd._ffi.cast("uintptr_t", stream._ptr))
            _ok(get_client(native, ctypes.byref(client), int(output)))
            endpoint_id = _get_id(device, ole)
            effects = _marshal(ole, client, _EFFECTS)
            volume = _marshal(ole, client, _SESSION_VOLUME)
            self._thread = threading.Thread(
                target=self._monitor,
                args=(effects, volume, endpoint_id, output),
                name="ayris-wasapi-route",
                daemon=True,
            )
            self._thread.start()
            self._ready.wait(1.0)
        except Exception:
            self._reason = "host_dsp_unverified"
            if self._thread is None or self._thread.ident is None:
                for pointer in (effects, volume):
                    with suppress(Exception):
                        _discard_marshaled(ole, pointer)
        finally:
            if initialized and ole is not None:
                ole.CoUninitialize()

    def snapshot(self) -> StreamRoute:
        with self._lock:
            fresh = not self._stop.is_set() and time.perf_counter() - self._observed <= 0.5
            return StreamRoute(
                self.stream_id,
                self._value if fresh else "",
                self._revision,
                self._observed,
                self._rate,
                self._channels,
                self._format,
                self._raw,
                self._reason if fresh else "host_snapshot_stale",
            )

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            # Собственные service refs живут до выхода monitor; закрытие GUI
            # не должно ждать зависший драйвер. Borrowed refs там не используются.
            thread.join(timeout=0.5)

    def _monitor(
        self,
        effects_stream: ctypes.c_void_p,
        volume_stream: ctypes.c_void_p,
        endpoint_id: str,
        output: bool,
    ) -> None:
        owned: list[ctypes.c_void_p] = []
        ole = None
        initialized = False
        previous = ""
        try:
            ole = _ole()
            initialized = _init(ole)
            effects = _unmarshal(ole, effects_stream, _EFFECTS)
            owned.append(effects)
            volume = _unmarshal(ole, volume_stream, _SESSION_VOLUME)
            owned.append(volume)
            enumerator = ctypes.c_void_p()
            _ok(
                ole.CoCreateInstance(
                    ctypes.byref(_ENUMERATOR_CLASS),
                    None,
                    1,
                    ctypes.byref(_ENUMERATOR),
                    ctypes.byref(enumerator),
                )
            )
            owned.append(enumerator)
            device = ctypes.c_void_p()
            _ok(
                _call(enumerator, 5, ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_void_p))(
                    enumerator, endpoint_id, ctypes.byref(device)
                )
            )
            owned.append(device)
            endpoint_volume = ctypes.c_void_p()
            _ok(
                _call(
                    device,
                    3,
                    ctypes.POINTER(_Guid),
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                )(device, ctypes.byref(_ENDPOINT_VOLUME), 23, None, ctypes.byref(endpoint_volume))
            )
            owned.append(endpoint_volume)
            while not self._stop.is_set():
                state = ctypes.c_uint32()
                _ok(_call(device, 6, ctypes.POINTER(ctypes.c_uint32))(device, ctypes.byref(state)))
                if state.value != 1:
                    raise RuntimeError("endpoint_inactive")
                listed, count = ctypes.c_void_p(), ctypes.c_uint32()
                _ok(
                    _call(
                        effects, 5, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32)
                    )(effects, ctypes.byref(listed), ctypes.byref(count))
                )
                try:
                    if count.value > 128 or (count.value and not listed.value):
                        raise RuntimeError("invalid_effect_list")
                    values = ctypes.cast(listed, ctypes.POINTER(_Effect))
                    effect_values = []
                    for index in range(count.value):
                        value = values[index]
                        if value.state != 0:
                            raise RuntimeError("host_effect_enabled")
                        effect_values.append(bytes(value.id).hex())
                finally:
                    if listed.value:
                        ole.CoTaskMemFree(listed)
                levels = self._levels(endpoint_volume, volume)
                defaults = []
                for role in (0, 1, 2):
                    default = ctypes.c_void_p()
                    _ok(
                        _call(
                            enumerator,
                            4,
                            ctypes.c_int,
                            ctypes.c_int,
                            ctypes.POINTER(ctypes.c_void_p),
                        )(enumerator, 0 if output else 1, role, ctypes.byref(default))
                    )
                    try:
                        defaults.append(_get_id(default, ole))
                    finally:
                        _release(default)
                encoded = json.dumps(
                    [endpoint_id, sorted(effect_values), levels, defaults], sort_keys=True
                )
                value = hashlib.sha256(encoded.encode()).hexdigest()
                with self._lock:
                    if previous and value != previous:
                        self._revision += 1
                    self._value = value
                    self._observed = time.perf_counter()
                    self._reason = "reported_effects_off"
                previous = value
                self._ready.set()
                self._stop.wait(0.1)
        except Exception:
            with self._lock:
                self._value = ""
                self._reason = "host_dsp_unverified"
                self._revision += 1
                self._observed = time.perf_counter()
            self._ready.set()
        finally:
            for pointer in reversed(owned):
                with suppress(Exception):
                    _release(pointer)
            for pointer in (effects_stream, volume_stream):
                with suppress(Exception):
                    _discard_marshaled(ole, pointer)
            if initialized and ole is not None:
                ole.CoUninitialize()

    @staticmethod
    def _levels(endpoint: ctypes.c_void_p, session: ctypes.c_void_p) -> list[float | int]:
        level, muted, channels = ctypes.c_float(), ctypes.c_int32(), ctypes.c_uint32()
        _ok(_call(endpoint, 5, ctypes.POINTER(ctypes.c_uint32))(endpoint, ctypes.byref(channels)))
        if not 1 <= channels.value <= 128:
            raise RuntimeError("invalid_channel_count")
        _ok(_call(endpoint, 9, ctypes.POINTER(ctypes.c_float))(endpoint, ctypes.byref(level)))
        _ok(_call(endpoint, 15, ctypes.POINTER(ctypes.c_int32))(endpoint, ctypes.byref(muted)))
        values: list[float | int] = [float(level.value), int(muted.value)]
        for index in range(channels.value):
            _ok(
                _call(endpoint, 13, ctypes.c_uint32, ctypes.POINTER(ctypes.c_float))(
                    endpoint, index, ctypes.byref(level)
                )
            )
            values.append(float(level.value))
        _ok(_call(session, 4, ctypes.POINTER(ctypes.c_float))(session, ctypes.byref(level)))
        _ok(_call(session, 6, ctypes.POINTER(ctypes.c_int32))(session, ctypes.byref(muted)))
        values.extend([float(level.value), int(muted.value)])
        return values
