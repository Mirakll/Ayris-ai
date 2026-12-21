"""Silero: the fallback voice, and the one that handles stress marks.

Silero v4 ships five Russian speakers in a single 60 MB TorchScript package and
runs on the CPU at several times real time. It is here for two reasons Piper does
not cover: it accepts SSML-ish stress marks, which matters for the Russian
homographs an assistant runs into constantly («за́мок» / «замо́к»), and it needs no
espeak-ng, so it works when ``piper-phonemize`` will not install.

**The model is one file.** ``v4_ru.pt`` or ``v5_ru.pt``, holding the speakers - so switching
voices is a speaker-name change with no reload, which :meth:`SileroTtsEngine.load`
takes advantage of: it only rebuilds the TorchScript object when the *file*
changed.

**Where the model comes from.** ``models/tts/v4_ru.pt`` or ``v5_ru.pt`` in the profile, loaded
with :func:`torch.package`. This engine never downloads: the model manager in
section 14 owns fetching files, and a synthesis engine that reached for the
network mid-sentence would turn a missing file into a thirty-second stall instead
of a sentence telling the user what to download.

**Rate and pitch.** Silero returns a float32 tensor at 8, 24 or 48 kHz, converted
to ``int16`` here because that is what the rest of Ayris carries. Speed and pitch
have no model parameters, so both are done on the samples: resampling by
``1/speed`` and replaying at the original rate stretches time, and resampling
without changing the playback rate shifts pitch. Whole sentences are processed
in native array operations so synthesis can run alongside the playback thread.

``torch`` is imported inside :meth:`load` and nowhere else. It is 200 MB of wheel
that a Piper user has no reason to have, and it is not on the CI runner.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from contextlib import suppress
from pathlib import Path
from typing import Any, BinaryIO, ClassVar, Final

from ayris.audio.capture import Resampler
from ayris.audio.tts.base import AudioChunk, TtsEngine, TtsOptions, VoiceSpec
from ayris.core.errors import TtsError
from ayris.core.paths import get_paths, native_path

__all__ = [
    "DEFAULT_MODEL_FILE",
    "MODEL_FILES",
    "SILERO_RATES",
    "SILERO_SAMPLE_RATE",
    "SILERO_VOICES",
    "SileroTtsEngine",
    "model_path",
]

_log = logging.getLogger(__name__)

# Silero Russian drops Latin words. Piper already supplies an English
# phonemizer, whose output can be approximated with Russian spelling.
_LATIN_LETTERS: Final = r"A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ"
_LATIN_WORD: Final = rf"[{_LATIN_LETTERS}]+(?:['’][{_LATIN_LETTERS}]+)*"
_LATIN_TEXT: Final = re.compile(rf"{_LATIN_WORD}(?:[ \t]+{_LATIN_WORD})*")
_EN_PHONES: Final = {
    "aɪ": "ай",
    "aʊ": "ау",
    "eɪ": "эй",
    "ɔɪ": "ой",
    "oʊ": "оу",
    "tʃ": "ч",
    "dʒ": "дж",
    "ɪɹ": "ир",
    "ʊɹ": "ор",
    "ɑɹ": "ар",
    "æ": "э",
    "ə": "э",
    "ɐ": "а",
    "ɚ": "эр",
    "ɝ": "ёр",
    "ɛ": "э",
    "ɪ": "и",
    "ɨ": "ы",
    "ʊ": "у",
    "ɑ": "а",
    "ɒ": "о",
    "ɔ": "о",
    "ʌ": "а",
    "ɜ": "э",
    "ʃ": "ш",
    "ʒ": "ж",
    "θ": "с",
    "ð": "з",
    "ŋ": "нг",
    "ɡ": "г",
    "ɹ": "р",
    "ɾ": "д",
    "j": "й",
    "w": "у",
    "ʔ": "",
    "ˈ": "",
    "ˌ": "",
    "ˑ": "",
}
_EN_PHONE_RE: Final = re.compile("|".join(map(re.escape, _EN_PHONES)))
_PHONE_LETTERS: Final = str.maketrans("abcdefghijklmnopqrstuvwxyz", "абкдэфгхийклмнопкрстувукыз")


_ONES_M: Final = (
    "",
    "один",
    "два",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_ONES_F: Final = (
    "",
    "одна",
    "две",
    "три",
    "четыре",
    "пять",
    "шесть",
    "семь",
    "восемь",
    "девять",
)
_TEENS: Final = (
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
)
_TENS: Final = (
    "",
    "",
    "двадцать",
    "тридцать",
    "сорок",
    "пятьдесят",
    "шестьдесят",
    "семьдесят",
    "восемьдесят",
    "девяносто",
)
_HUNDREDS: Final = (
    "",
    "сто",
    "двести",
    "триста",
    "четыреста",
    "пятьсот",
    "шестьсот",
    "семьсот",
    "восемьсот",
    "девятьсот",
)
_NUMBER_RE: Final = re.compile(
    r"(?<![A-Za-zА-Яа-яЁё0-9])([+-]?)(\d+)(?:[.,](\d+))?(?![A-Za-zА-Яа-яЁё0-9])"
)


def _plural_ru(n: int, forms: tuple[str, str, str]) -> str:
    rem100 = n % 100
    rem10 = n % 10
    if 11 <= rem100 <= 19:
        return forms[2]
    if rem10 == 1:
        return forms[0]
    if 2 <= rem10 <= 4:
        return forms[1]
    return forms[2]


def _triad_ru(n: int, *, feminine: bool = False) -> str:
    parts: list[str] = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if 10 <= rest <= 19:
        parts.append(_TEENS[rest - 10])
    else:
        tens, ones = divmod(rest, 10)
        if tens:
            parts.append(_TENS[tens])
        if ones:
            parts.append((_ONES_F if feminine else _ONES_M)[ones])
    return " ".join(parts)


def _int_to_russian(n: int) -> str:
    if n == 0:
        return "ноль"
    if n >= 1_000_000_000:
        return " ".join(_int_to_russian(int(ch)) for ch in str(n))
    parts: list[str] = []
    millions, rem = divmod(n, 1_000_000)
    thousands, units = divmod(rem, 1_000)
    if millions:
        parts.append(_triad_ru(millions))
        parts.append(_plural_ru(millions, ("миллион", "миллиона", "миллионов")))
    if thousands:
        parts.append(_triad_ru(thousands, feminine=True))
        parts.append(_plural_ru(thousands, ("тысяча", "тысячи", "тысяч")))
    if units:
        parts.append(_triad_ru(units))
    return " ".join(parts)


def _numbers_to_russian(text: str) -> str:
    """Преобразовать цифры в русские слова: Silero пропускает ASCII-цифры."""
    if not any(ch.isdigit() for ch in text):
        return text

    def replace(match: re.Match[str]) -> str:
        sign, whole_s, frac_s = match.group(1), match.group(2), match.group(3)
        parts: list[str] = []
        if sign == "-":
            parts.append("минус")
        elif sign == "+":
            parts.append("плюс")
        if len(whole_s) > 1 and whole_s.startswith("0"):
            parts.extend(_int_to_russian(int(ch)) for ch in whole_s)
        else:
            parts.append(_int_to_russian(int(whole_s)))
        if frac_s is not None:
            parts.append("целых")
            parts.append(_int_to_russian(int(frac_s)))
        return " ".join(parts)

    return _NUMBER_RE.sub(replace, text)


def _prepare_russian_text(text: str) -> str:
    text = _numbers_to_russian(text)
    if _LATIN_TEXT.search(text) is None:
        return text

    from ayris.nlu.apps import lat_to_cyr

    def fallback(spelling: str) -> str:
        plain = unicodedata.normalize("NFKD", spelling)
        return lat_to_cyr("".join(char for char in plain if not unicodedata.combining(char)))

    try:
        from piper import voice
        from piper.phonemize_espeak import ESPEAK_DATA_DIR, EspeakPhonemizer

        from ayris.audio.tts.piper_engine import espeak_data_path

        # The native eSpeak voice is process-global and Piper may use it too.
        with voice._ESPEAK_PHONEMIZER_LOCK:
            if voice._ESPEAK_PHONEMIZER is None:
                directory = espeak_data_path(ESPEAK_DATA_DIR, create=True)
                if directory is None:
                    return _LATIN_TEXT.sub(lambda match: fallback(match[0]), text)
                voice._ESPEAK_PHONEMIZER = EspeakPhonemizer(directory)
            phonemizer: EspeakPhonemizer = voice._ESPEAK_PHONEMIZER

            def pronounce(match: re.Match[str]) -> str:
                sentences = phonemizer.phonemize("en-us", match[0])
                phones = " ".join("".join(phrase) for phrase in sentences)
                # Drop length marks before matching multi-symbol phonemes.
                phones = phones.replace("ː", "")
                cyrillic = _EN_PHONE_RE.sub(lambda phone: _EN_PHONES[phone[0]], phones)
                return cyrillic.translate(_PHONE_LETTERS) if phones else fallback(match[0])

            return _LATIN_TEXT.sub(pronounce, text)
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        _log.debug("silero: английский фонемизатор недоступен: %s", exc)
        return _LATIN_TEXT.sub(lambda match: fallback(match[0]), text)


#: Rate Silero v4 is asked for. 48 kHz is its best quality and the one every
#: speaker supports; the player resamples down if the device wants less.
SILERO_SAMPLE_RATE: Final = 48000

#: Rates the model accepts. Anything else has to be resampled after the fact.
SILERO_RATES: Final = (8000, 24000, 48000)

#: Model file the engine looks for in ``models/tts``.
DEFAULT_MODEL_FILE: Final = "v4_ru.pt"
MODEL_FILES: Final = (DEFAULT_MODEL_FILE, "v5_ru.pt")


def model_path(directory: Path) -> Path:
    """Prefer the installed v4; use the official v5 package when v4 is absent."""
    return next(
        (directory / name for name in MODEL_FILES if (directory / name).is_file()),
        directory / DEFAULT_MODEL_FILE,
    )


#: Speakers in the Russian package, with the names the settings show. ``random``
#: is deliberately left out: an assistant whose voice changes between sentences
#: reads as a bug.
SILERO_VOICES: Final[tuple[tuple[str, str], ...]] = (
    ("aidar", "Айдар (мужской)"),
    ("baya", "Бая (женский)"),
    ("kseniya", "Ксения (женский)"),
    ("xenia", "Ксения v4 (женский)"),
    ("eugene", "Евгений (мужской)"),
)

#: Full scale for ``int16``, for the float conversion.
_INT16_SCALE: Final = 32767.0
_INT16_MAX: Final = 32767
_INT16_MIN: Final = -32768

#: Speed and pitch closer to neutral than this are treated as neutral: the
#: resampling pass costs real time on a long phrase and 1% is inaudible.
_NEUTRAL_EPSILON: Final = 0.02


class SileroTtsEngine(TtsEngine):
    """Silero Russian synthesis on the CPU."""

    name: ClassVar[str] = "silero"
    package: ClassVar[str] = "torch"
    module: ClassVar[str] = "torch"
    optional: ClassVar[bool] = False
    #: TorchScript keeps the weights plus its own intermediate buffers; measured
    #: near 4x the 60 MB package during the first synthesis.
    memory_factor: ClassVar[float] = 4.0
    native_sample_rate: ClassVar[int] = SILERO_SAMPLE_RATE

    __slots__ = ("_model", "_model_file", "_model_path", "_speaker", "_threads", "_torch")

    def __init__(self) -> None:
        super().__init__()
        self._model: Any | None = None
        self._model_file: BinaryIO | None = None
        self._torch: Any | None = None
        self._model_path = ""
        self._speaker = ""
        self._threads = 0

    @property
    def supported_languages(self) -> tuple[str, ...]:
        """Russian only: this is the ``v4_ru`` package."""
        return ("ru",)

    # ----------------------------------------------------------- enumeration

    @classmethod
    def voices(cls, directory: Path | None = None) -> tuple[VoiceSpec, ...]:
        """The five built-in speakers, pointed at the model file.

        Returns them even when the file is absent: the settings should show what
        this engine offers, and the download prompt belongs to the model manager,
        not to an empty combo box.
        """
        root = directory if directory is not None else get_paths().tts_models_dir
        model = model_path(root)
        return tuple(
            VoiceSpec(
                engine=cls.name,
                voice_id=speaker,
                path=str(model),
                language="ru",
                display_name=label,
                sample_rate=SILERO_SAMPLE_RATE,
            )
            for speaker, label in SILERO_VOICES
        )

    # ------------------------------------------------------------- lifecycle

    def load(self, voice: VoiceSpec, options: TtsOptions) -> None:
        """Load the TorchScript package, or just switch speaker.

        Raises:
            TtsError: ``torch`` is missing, the model file is absent, the
                speaker is unknown, or TorchScript refused the file.
        """
        speaker = voice.voice_id or SILERO_VOICES[0][0]
        known = {name for name, _ in SILERO_VOICES}
        if speaker not in known:
            raise TtsError(
                f"silero: unknown speaker {speaker!r}",
                user_message=(
                    f"Голос «{speaker}» не входит в набор Silero. "
                    f"Доступны: {', '.join(sorted(known))}."
                ),
            )

        model_path = _resolve_model_path(voice)
        if not model_path.is_file():
            raise TtsError(
                f"silero: model {model_path} not found",
                user_message=(
                    f"Модель Silero не найдена:\n{model_path}\n"
                    "Скачайте её в настройках, раздел «Модели»."
                ),
            )

        threads = max(1, options.threads)
        if self._model is not None and self._model_path == str(model_path):
            # Same file, different speaker: nothing to reload.
            self._apply_threads(threads)
            self._speaker = speaker
            self._voice = _spec_for(speaker, model_path)
            self._options = options
            return

        torch = self._import()
        self.unload()
        try:
            torch.set_num_threads(threads)
            source: str | BinaryIO | None = native_path(model_path)
            if source is None:
                # Python can open Unicode paths even when the native reader cannot.
                # Keep the stream open for modules the package may import lazily.
                self._model_file = source = model_path.open("rb")
            model = torch.package.PackageImporter(source).load_pickle("tts_models", "model")
            model.to(torch.device("cpu"))
        except Exception as exc:  # torch raises many unrelated types
            self.unload()
            raise TtsError(
                f"silero: cannot load {model_path.name}: {exc}",
                user_message=(
                    f"Не удалось загрузить модель Silero «{model_path.name}». "
                    "Возможно, файл повреждён — скачайте его заново."
                ),
            ) from exc

        self._torch = torch
        self._model = model
        self._model_path = str(model_path)
        self._threads = threads
        self._speaker = speaker
        self._voice = _spec_for(speaker, model_path)
        self._options = options
        _log.info("silero: модель загружена, голос %s, %d Гц", speaker, SILERO_SAMPLE_RATE)

    def unload(self) -> None:
        """Drop the model. Safe to call twice; never raises."""
        self._model = None
        model_file, self._model_file = self._model_file, None
        if model_file is not None:
            with suppress(OSError):
                model_file.close()
        self._torch = None
        self._model_path = ""
        self._speaker = ""
        self._threads = 0
        self._voice = None

    # ------------------------------------------------------------- synthesis

    def _synthesize(self, text: str, speed: float, pitch: float) -> AudioChunk:
        """Run one phrase through the model and shape it.

        Raises:
            TtsError: No model loaded, or TorchScript failed. A phrase Silero
                cannot phonemize at all - punctuation only - comes back empty
                rather than as an error.
        """
        model = self._model
        if model is None:
            self._require_loaded()  # raises with the right message
            return AudioChunk(b"", SILERO_SAMPLE_RATE)

        try:
            tensor = model.apply_tts(
                text=_prepare_russian_text(text),
                speaker=self._speaker,
                sample_rate=SILERO_SAMPLE_RATE,
            )
        except ValueError:
            # Raised for input with no pronounceable content. Not an error: the
            # caller gets silence and moves to the next sentence.
            _log.debug("silero: нечего произносить в %r", text[:40])
            return AudioChunk(b"", SILERO_SAMPLE_RATE)
        except Exception as exc:
            raise TtsError(
                f"silero: synthesis failed: {exc}",
                user_message="Не удалось озвучить ответ: движок Silero вернул ошибку.",
            ) from exc

        pcm = _tensor_to_pcm(tensor)
        return _shape(AudioChunk(pcm, SILERO_SAMPLE_RATE, 1), speed, pitch)

    def _apply_threads(self, threads: int) -> None:
        """Re-apply the thread count when only the speaker changed."""
        torch = self._torch
        if torch is None or threads == self._threads:
            return
        try:
            torch.set_num_threads(threads)
        except Exception as exc:  # a thread-count change must never fail speech
            _log.debug("silero: не удалось сменить число потоков: %s", exc)
            return
        self._threads = threads


# ----------------------------------------------------------------- shaping


def _shape(chunk: AudioChunk, speed: float, pitch: float) -> AudioChunk:
    """Apply speed and pitch to finished samples.

    Order matters. Pitch first: resample by ``pitch`` and keep the declared rate,
    which shifts frequency and duration together. Then speed, which corrects the
    duration back by resampling by ``1/speed`` - so a pitch change alone does not
    also change how long the phrase takes, and a speed change alone does not
    detune it.
    """
    if chunk.empty:
        return chunk
    shaped = chunk
    if abs(pitch - 1.0) > _NEUTRAL_EPSILON:
        shaped = shaped.with_pcm(_resample(shaped.pcm, shaped.sample_rate, pitch))
    if abs(speed - 1.0) > _NEUTRAL_EPSILON:
        shaped = shaped.with_pcm(_resample(shaped.pcm, shaped.sample_rate, 1.0 / speed))
    return shaped


def _resample(pcm: bytes, rate: int, factor: float) -> bytes:
    """Resample by ``factor`` while claiming the same rate.

    ``factor`` above 1.0 produces fewer samples - shorter and higher when played
    at ``rate``. Silero supplies a whole sentence on each call.
    """
    source = max(1, int(round(rate * factor)))
    if source == rate:
        return pcm
    if source % rate == 0:
        return Resampler(source, rate).process(pcm)
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2")
    if samples.size < 2:
        return b""
    # Keep the streaming resampler's phase additions and last-sample boundary.
    step = source / rate
    phases = np.full(int(np.ceil((samples.size - 1) / step)) + 1, step)
    phases[0] = 0
    np.cumsum(phases, out=phases)
    phases = phases[phases + 1 < samples.size]
    left = phases.astype(np.intp)
    first = samples[left].astype(np.float64)
    values = first + (samples[left + 1] - first) * (phases - left)
    return bytes(values.astype("<i2"))


def _tensor_to_pcm(tensor: Any) -> bytes:
    """Convert a CPU waveform in native code, preserving int16 truncation."""
    import numpy as np

    try:
        values = tensor.detach().numpy().squeeze()
        if values.ndim > 1 or not np.isfinite(values).all():
            raise ValueError("expected a finite mono waveform")
        scaled = np.multiply(values, _INT16_SCALE, dtype=np.float64)
        return bytes(np.clip(scaled, _INT16_MIN, _INT16_MAX).astype("<i2").reshape(-1))
    except Exception as exc:  # not a tensor: a bug, but not one worth a crash
        raise TtsError(
            f"silero: unexpected model output {type(tensor).__name__}: {exc}",
            user_message="Не удалось озвучить ответ: движок Silero вернул неожиданный формат.",
        ) from exc


def _resolve_model_path(voice: VoiceSpec) -> Path:
    """Where the ``.pt`` package should be.

    The spec's ``path`` may point at the model file or at the directory holding
    it - a config written by hand does both - and an empty path means the
    profile's default location.
    """
    if not voice.path:
        return model_path(get_paths().tts_models_dir)
    candidate = Path(voice.path)
    if candidate.is_dir():
        return model_path(candidate)
    return candidate


def _spec_for(speaker: str, model_path: Path) -> VoiceSpec:
    """Canonical spec for a loaded speaker, with its display name filled in."""
    label = next((name for key, name in SILERO_VOICES if key == speaker), speaker)
    return VoiceSpec(
        engine=SileroTtsEngine.name,
        voice_id=speaker,
        path=str(model_path),
        language="ru",
        display_name=label,
        sample_rate=SILERO_SAMPLE_RATE,
    )
