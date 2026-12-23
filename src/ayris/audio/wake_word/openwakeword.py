"""openWakeWord: the engine Ayris uses out of the box.

Chosen as the default for one reason - it is the only one of the three that
costs nothing, needs no registration, and can be trained on a new phrase by the
user.  A model is a small ONNX file that scores one 80 ms block at a time
against a phrase it was trained on; running four of them at once is a few
percent of a core.

Two things about the library shape the code below.

It insists on 1280-sample blocks.  Not "at least" and not "about": the
melspectrogram front-end and the shared embedding model have that length baked
into their graphs.  The manager already owns a :class:`~ayris.audio.vad.FrameSplitter`
for exactly this, so the engine only declares the number and checks it.

It carries state across blocks.  A wake word is longer than 80 ms, so the model
keeps a rolling buffer of embeddings; the score for a block depends on the ones
before it.  That is why :meth:`OpenWakeWordEngine.process` must be fed every
block in order, and why the model is reset when the stream restarts rather than
rebuilt.

**Weights are not in the repository.**  They are tens of megabytes of binary and
they belong to the profile, not to the source tree - so this engine can raise at
load time on a perfectly healthy install, and the message has to be the one that
tells the user to download the model rather than a stack trace about a missing
file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final

from ayris.audio.wake_word.base import (
    MIN_THRESHOLD,
    ModelSpec,
    WakeDetection,
    WakePhrase,
    WakeWordEngine,
)
from ayris.core.errors import WakeWordError
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["FRAME_SAMPLES", "OpenWakeWordEngine"]

_log: Final = get_logger(__name__)

# NumPy 1.26 compatibility shim for SciPy 1.18+ (referenced in openwakeword's
# custom_verifier_model which imports scipy.sparse._sputils expecting np.long and np.ulong).
try:
    import warnings

    import numpy as _np

    warnings.filterwarnings("ignore", message=r".*NumPy version.*", category=UserWarning)
    warnings.filterwarnings("ignore", message=r".*np\.long.*", category=FutureWarning)
    warnings.filterwarnings("ignore", message=r".*np\.ulong.*", category=FutureWarning)
    if not hasattr(_np, "long"):
        _np.long = int  # type: ignore[attr-defined]
    if not hasattr(_np, "ulong"):
        _np.ulong = int  # type: ignore[attr-defined]
except ImportError:
    pass

#: 80 ms at 16 kHz.  Fixed by the model graph, not a tuning choice.
FRAME_SAMPLES: Final = 1280

#: Extensions a model file can have, in the order they are looked for.  ONNX
#: first: on Windows the ONNX runtime ships a wheel for every supported Python,
#: while ``tflite-runtime`` has not been published for Windows in years.
_MODEL_SUFFIXES: Final = (".onnx", ".tflite")

#: Runtime used when the profile does not ask for another one.
_DEFAULT_FRAMEWORK: Final = "onnx"


class OpenWakeWordEngine(WakeWordEngine):
    """Keyword spotter backed by ``openwakeword``.

    One model per phrase variant, all scored on every block.  Scores are raw:
    the thresholds live in :class:`~ayris.audio.wake_word.manager.WakeWordDetector`,
    which is what lets a user change a variant's sensitivity without the model
    being reloaded.
    """

    name: ClassVar[str] = "openwakeword"
    package: ClassVar[str] = "openwakeword"
    module: ClassVar[str] = "openwakeword"

    __slots__ = ("_keys", "_model", "_numpy")

    def __init__(self) -> None:
        super().__init__()
        self._model: Any = None
        self._numpy: Any = None
        # Model key as the library reports it -> the phrase the user typed.
        self._keys: dict[str, str] = {}

    @property
    def frame_samples(self) -> int:
        """1280, and no other value works."""
        return FRAME_SAMPLES

    def load(self, spec: ModelSpec) -> None:
        """Build one model per enabled phrase.

        Raises:
            WakeWordError: If the library is missing, no model file matches a
                phrase, or the shared feature extractors have not been
                downloaded.  Each case gets its own Russian message: they need
                different things from the user.
        """
        phrases = self._require_phrases(spec)
        try:
            import warnings

            import numpy as _np

            warnings.filterwarnings("ignore", message=r".*NumPy version.*", category=UserWarning)
            warnings.filterwarnings("ignore", message=r".*np\.long.*", category=FutureWarning)
            warnings.filterwarnings("ignore", message=r".*np\.ulong.*", category=FutureWarning)
            if not hasattr(_np, "long"):
                _np.long = int  # type: ignore[attr-defined]
            if not hasattr(_np, "ulong"):
                _np.ulong = int  # type: ignore[attr-defined]
        except ImportError:
            pass
        import importlib.util
        import sys
        import types

        # openwakeword/__init__.py eagerly imports custom_verifier_model (which
        # drags in 140 MB of scipy + sklearn only for offline verifier training).
        # Stub that unused submodule when scipy/sklearn are absent or unbundled.
        if "openwakeword.custom_verifier_model" not in sys.modules and (
            importlib.util.find_spec("scipy") is None or importlib.util.find_spec("sklearn") is None
        ):
            stub = types.ModuleType("openwakeword.custom_verifier_model")
            stub.train_custom_verifier = None  # type: ignore[attr-defined]
            sys.modules["openwakeword.custom_verifier_model"] = stub
        module = self._import("openwakeword.model")
        self._numpy = self._import("numpy")

        paths = self._resolve_all(phrases, spec.models_dir)
        framework = spec.option("inference_framework", _DEFAULT_FRAMEWORK)
        try:
            self._model = module.Model(
                wakeword_models=list(dict.fromkeys(paths.values())),
                inference_framework=framework,
                **self._feature_models(spec.models_dir, framework),
            )
        except Exception as exc:
            # The library raises whatever its runtime raises - a bare OSError
            # from onnxruntime, a ValueError from its own path handling.  All of
            # them mean the same thing to the user.
            self._model = None
            raise WakeWordError(
                f"openwakeword: cannot build the model set {list(paths.values())}: {exc}",
                user_message=(
                    "Не удалось загрузить модель слова активации. "
                    "Проверьте, что файлы модели скачаны в папку профиля, "
                    "или выберите другой движок в настройках."
                ),
            ) from exc

        self._keys = self._map_keys(paths)
        self._spec = spec
        for model_key, selected in self._keys.items():
            aliases = [name for name, path in paths.items() if Path(path).stem == model_key]
            phrase = next(item for item in phrases if item.text == selected)
            _log.info(
                "wake model=%r alias=%r threshold=%.4f",
                model_key,
                selected,
                phrase.threshold,
            )
            if len(aliases) > 1:
                # Preserve the existing effective threshold until the shared
                # model is calibrated. Expanding its score to every alias would
                # silently enable the loosest threshold and add false wakes.
                _log.warning(
                    "wake: варианты %r используют одну модель %r; активный порог "
                    "варианта %r. Метка варианта не является распознанным словом",
                    aliases,
                    model_key,
                    selected,
                )
        _log.info(
            "openwakeword loaded %d phrase model(s) via %s",
            len(self._keys),
            framework,
        )

    def process(self, frame: bytes) -> WakeDetection | None:
        """Score one 1280-sample block against every loaded phrase.

        Raises:
            WakeWordError: If no model is loaded or the block is the wrong size.
        """
        self._require_loaded()
        self._check_frame(frame)
        samples = self._numpy.frombuffer(frame, dtype=self._numpy.int16)
        raw: Mapping[str, float] = self._model.predict(samples)

        scores: dict[str, float] = {}
        best_phrase = ""
        best_score = 0.0
        for key, value in raw.items():
            phrase = self._keys.get(key)
            if phrase is None:
                # A model the user added to the directory by hand, or one of the
                # library's bundled extras.  Scoring it costs nothing, acting on
                # it would fire on a word nobody configured.
                continue
            score = float(value)
            scores[phrase] = score
            if score > best_score:
                best_phrase, best_score = phrase, score

        if not best_phrase or best_score < MIN_THRESHOLD:
            return None
        return WakeDetection(
            phrase=best_phrase,
            score=best_score,
            engine=self.name,
            scores=scores,
        )

    def unload(self) -> None:
        """Drop the models.  Safe to call on an engine that never loaded."""
        self._model = None
        self._keys = {}
        self._spec = None

    def reset(self) -> None:
        """Forget the rolling embedding buffer.

        Called when capture restarts.  Without it the first blocks of the new
        stream are scored against the tail of the old one, which is how a
        wake word "fires" the moment the microphone is switched.
        """
        model = self._model
        if model is None:
            return
        reset = getattr(model, "reset", None)
        if callable(reset):
            reset()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _feature_models(models_dir: Path | None, framework: str) -> dict[str, str]:
        """Point the library at the shared feature extractors we ship.

        Every phrase model runs on top of two models the library shares between
        them: a melspectrogram and Google's speech embedding.  By default it
        looks for them inside its own package, where they appear only after
        ``openwakeword.utils.download_models()`` has been run - which never
        happens in a frozen build, and does not happen in the profile layout
        either, since Ayris downloads wake models into ``models/wake``.  So when
        they are next to the phrase models, say so explicitly; when they are not,
        stay quiet and let the library look in its own package.
        """
        if models_dir is None:
            return {}
        suffix = ".tflite" if framework == "tflite" else ".onnx"
        found: dict[str, str] = {}
        for keyword, stem in (
            ("melspec_model_path", "melspectrogram"),
            ("embedding_model_path", "embedding_model"),
        ):
            candidate = models_dir / f"{stem}{suffix}"
            if candidate.is_file():
                found[keyword] = str(candidate)
        return found

    def _resolve_all(
        self, phrases: tuple[WakePhrase, ...], models_dir: Path | None
    ) -> dict[str, str]:
        """Model file per phrase, skipping variants that have none.

        A user adds pronunciation variants in the settings window
        (``айрис``/``аирис``/``ирис``) faster than a model can be trained for
        each, and openWakeWord keys on a model file per variant rather than on
        the text.  Letting one unmatched variant abort :meth:`load` used to take
        the whole detector down - the microphone went deaf and the wake test
        stuck on zero hits - even when the main phrase had a perfectly good
        model.  So a variant without a model is logged and dropped; only an empty
        result is fatal, and then the last phrase's own message - it names the
        folder a model belongs in - is what the user sees.
        """
        paths: dict[str, str] = {}
        last_error: WakeWordError | None = None
        for phrase in phrases:
            try:
                paths[phrase.text] = self.resolve_model(phrase, models_dir)
            except WakeWordError as exc:
                _log.warning(
                    "openwakeword: у варианта %r нет модели, пропущен: %s", phrase.text, exc
                )
                last_error = exc
        if not paths:
            # Not one variant resolved: the genuine "download a model" case.
            # _require_phrases guaranteed a non-empty list, so a total failure
            # always left an error to re-raise.
            if last_error is not None:
                raise last_error
            raise WakeWordError(  # pragma: no cover - defensive; list is non-empty
                "openwakeword: no phrase resolved to a model",
                user_message=(
                    "Не найдена ни одна модель слова активации. "
                    "Скачайте или обучите модель и положите её в папку профиля."
                ),
            )
        return paths

    @classmethod
    def resolve_model(cls, phrase: WakePhrase, models_dir: Path | None) -> str:
        """Find the model file for one phrase.

        Three ways, in order: an explicit :attr:`WakePhrase.engine_model` that
        is a path; a bare name, handed to the library so its bundled models
        (``alexa``, ``hey_jarvis``) keep working; or a file next to the other
        wake models named after the phrase.

        Raises:
            WakeWordError: If nothing matches, naming the phrase and the folder
                that was searched - a user who trained a model has to be told
                where to put it.
        """
        explicit = phrase.engine_model.strip()
        if explicit:
            candidate = cls._as_path(explicit, models_dir)
            if candidate is not None:
                return str(candidate)
            if not explicit.endswith(_MODEL_SUFFIXES) and "/" not in explicit:
                # A bundled model name.  The library resolves it itself and
                # raises a clear error of its own if it is unknown.
                return explicit
            raise WakeWordError(
                f"openwakeword: model {explicit!r} for phrase {phrase.text!r} not found",
                user_message=(
                    f"Файл модели «{explicit}» для слова «{phrase.text}» не найден. "
                    f"Укажите правильный путь в настройках слова активации."
                ),
            )

        if models_dir is not None:
            stem = phrase.text.replace(" ", "_")
            for suffix in _MODEL_SUFFIXES:
                candidate = models_dir / f"{stem}{suffix}"
                if candidate.is_file():
                    return str(candidate)
        where = str(models_dir) if models_dir is not None else "папке моделей"
        raise WakeWordError(
            f"openwakeword: no model for phrase {phrase.text!r} in {where}",
            user_message=(
                f"Не найдена модель для слова «{phrase.text}». "
                f"Скачайте или обучите модель и положите её в {where}."
            ),
        )

    @staticmethod
    def _as_path(value: str, models_dir: Path | None) -> Path | None:
        """Interpret ``value`` as a file, absolute or relative to the profile."""
        direct = Path(value)
        if direct.is_file():
            return direct
        if models_dir is not None:
            relative = models_dir / value
            if relative.is_file():
                return relative
        return None

    @staticmethod
    def _map_keys(paths: Mapping[str, str]) -> dict[str, str]:
        """Map the library's model keys back to the phrases they came from.

        openWakeWord keys its predictions by the file stem, or by the name in
        the model's own metadata.  The stem is what it uses for a model loaded
        from a path, which is every model Ayris loads.
        """
        return {Path(path).stem: phrase for phrase, path in paths.items()}
