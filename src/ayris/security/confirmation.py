"""The confirmation callable installed into the action registry."""

from __future__ import annotations

import re
import sys
import threading
import time
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from contextvars import copy_context
from difflib import SequenceMatcher
from typing import Protocol, TypeVar

from ayris.actions.base import Action
from ayris.actions.registry import ConfirmationRequest, ConfirmationVerdict
from ayris.core.config import FilesActionsConfig, PrivacyConfig
from ayris.security.hello import WindowsHello
from ayris.security.pin import PinManager
from ayris.security.policy import ConfirmationMethod, ConfirmationPolicy

__all__ = ["ConfirmationManager", "VoicePrompt", "windows_dialog_prompt"]

_YES = ("да", "подтверждаю", "подтвердить", "выполняй", "согласен")
_NO = ("нет", "не надо", "отмена", "отменить", "стоп")
_T = TypeVar("_T")


class VoicePrompt(Protocol):
    def __call__(self, question: str, timeout: float) -> str | None: ...


class ConfirmationManager:
    """Resolve policy and return a verdict; never execute or audit an action."""

    def __init__(
        self,
        privacy: PrivacyConfig | Callable[[], PrivacyConfig],
        *,
        action: Callable[[str], Action | None] | None = None,
        files: FilesActionsConfig | Callable[[], FilesActionsConfig] | None = None,
        voice: VoicePrompt | None = None,
        pause_pipeline: Callable[[], AbstractContextManager[None]] | None = None,
        pin: PinManager | None = None,
        ask_pin: Callable[[int], str | None] | None = None,
        dialog: Callable[[ConfirmationRequest, float], bool | None] | None = None,
        hello: WindowsHello | None = None,
    ) -> None:
        self._privacy = privacy
        self._action = action
        self._files = files
        self._voice = voice
        self._pause = pause_pipeline
        self._pin = pin
        self._ask_pin = ask_pin
        self._dialog = dialog
        self._hello = hello or WindowsHello()

    def __call__(self, request: ConfirmationRequest) -> ConfirmationVerdict:
        if request.cancel is not None and request.cancel():
            return ConfirmationVerdict.no("cancelled", user_message="Действие отменено.")
        settings = self._settings()
        if not settings.require_confirmation:
            return ConfirmationVerdict.yes()
        if (
            request.action == "CloseApp"
            and request.params.get("force") is False
            and request.action not in settings.confirmation_actions
        ):
            return ConfirmationVerdict.yes()
        if self._has_file_consent(request, settings):
            return ConfirmationVerdict.yes()
        subject = self._action(request.action) if self._action is not None else None
        method = ConfirmationPolicy(settings).method_for(subject)
        return self._confirm(method, request, settings)

    def requires_confirmation(self, action: Action) -> bool:
        """Let the registry extend its existing barrier with user-picked actions."""
        return action.meta.name in self._settings().confirmation_actions

    def _settings(self) -> PrivacyConfig:
        if callable(self._privacy):
            return self._privacy()
        return self._privacy

    def _has_file_consent(self, request: ConfirmationRequest, privacy: PrivacyConfig) -> bool:
        """Reuse an explicit, revocable grant for recoverable file operations."""
        if request.action in privacy.confirmation_actions:
            return False
        source = self._files
        settings = source() if callable(source) else source
        if settings is None or not settings.allow_safe_without_confirmation:
            return False
        # Params are validated by the registry. Missing or unexpected values
        # fail closed; allowlist/symlink checks still run inside the action.
        if request.action == "DeleteFile":
            return settings.delete_to_trash and request.params.get("permanent") is False
        if request.action == "MoveFile":
            return request.params.get("overwrite") is False
        return False

    def _confirm(
        self, method: ConfirmationMethod, request: ConfirmationRequest, settings: PrivacyConfig
    ) -> ConfirmationVerdict:
        if method is ConfirmationMethod.VOICE:
            return self._voice_verdict(request, settings)
        if method is ConfirmationMethod.PIN:
            return self._pin_verdict(request, settings)
        if method is ConfirmationMethod.DIALOG:
            return self._dialog_verdict(request, settings.confirmation_timeout_sec)
        if method is ConfirmationMethod.BOTH:
            first = self._voice_verdict(request, settings)
            if first.confirmed or first.reason not in {"unavailable", "timeout"}:
                return first
            return self._dialog_verdict(request, settings.confirmation_timeout_sec)
        completed, hello = _bounded(
            lambda: self._hello.verify(
                request.question_ru, timeout=settings.confirmation_timeout_sec
            ),
            settings.confirmation_timeout_sec,
            cancel=request.cancel,
        )
        if not completed or hello is None:
            return _interrupted(request)
        if hello.confirmed:
            return ConfirmationVerdict.yes()
        if hello.available:
            message = "Подтверждение Windows Hello отклонено."
            if "timeout" in hello.reason:
                message = "Время ожидания Windows Hello истекло."
            return ConfirmationVerdict.no(hello.reason, user_message=message)
        fallback = ConfirmationMethod(settings.confirmation_fallback)
        result = self._confirm(fallback, request, settings)
        if not result.confirmed and result.reason == "unavailable":
            return ConfirmationVerdict.no(
                "hello and fallback unavailable",
                user_message="Windows Hello и резервный способ подтверждения недоступны.",
            )
        return result

    def _voice_verdict(
        self, request: ConfirmationRequest, settings: PrivacyConfig
    ) -> ConfirmationVerdict:
        if self._voice is None:
            return ConfirmationVerdict.no(
                "unavailable", user_message="Голосовое подтверждение сейчас недоступно."
            )
        voice = self._voice
        guard = self._pause() if self._pause is not None else nullcontext()
        with guard:
            completed, answer = _bounded(
                lambda: voice(
                    f"{request.question_ru} Вы уверены? Скажите да или нет.",
                    settings.confirmation_timeout_sec,
                ),
                settings.confirmation_timeout_sec,
                cancel=request.cancel,
            )
        if not completed or answer is None:
            return _interrupted(request)
        decision = _voice_decision(answer, settings.confirmation_fuzzy_threshold)
        if decision is True:
            return ConfirmationVerdict.yes()
        if decision is False:
            return ConfirmationVerdict.no("rejected", user_message="Действие отменено.")
        return ConfirmationVerdict.no(
            "unclear", user_message="Подтверждение не распознано, действие отменено."
        )

    def _pin_verdict(
        self, request: ConfirmationRequest, settings: PrivacyConfig
    ) -> ConfirmationVerdict:
        if self._pin is None or self._ask_pin is None or not self._pin.configured():
            return ConfirmationVerdict.no("unavailable", user_message="ПИН-код не настроен.")
        pin = self._pin
        ask_pin = self._ask_pin
        completed, accepted = _bounded(
            lambda: pin.prompt(
                ask_pin,
                attempts=settings.confirmation_pin_attempts,
                delay_sec=settings.confirmation_pin_delay_sec,
            ),
            settings.confirmation_timeout_sec,
            cancel=request.cancel,
        )
        if not completed:
            return _interrupted(request)
        if accepted:
            return ConfirmationVerdict.yes()
        return ConfirmationVerdict.no(
            "pin rejected", user_message="Неверный ПИН-код. Действие отменено."
        )

    def _dialog_verdict(self, request: ConfirmationRequest, timeout: float) -> ConfirmationVerdict:
        if self._dialog is None:
            return ConfirmationVerdict.no(
                "unavailable", user_message="Окно подтверждения недоступно."
            )
        dialog = self._dialog
        completed, answer = _bounded(
            lambda: dialog(request, timeout), timeout, cancel=request.cancel
        )
        if not completed:
            return _interrupted(request)
        if answer is True:
            return ConfirmationVerdict.yes()
        reason = "timeout" if answer is None else "rejected"
        message = (
            "Время ожидания подтверждения истекло." if answer is None else "Действие отменено."
        )
        return ConfirmationVerdict.no(reason, user_message=message)


def _voice_decision(text: str, threshold: float) -> bool | None:
    normalized = " ".join(re.findall(r"[а-яё]+", text.casefold()))
    if not normalized:
        return None
    scored: list[tuple[float, bool]] = []
    for phrase in _YES:
        scored.append((SequenceMatcher(None, normalized, phrase).ratio(), True))
    for phrase in _NO:
        scored.append((SequenceMatcher(None, normalized, phrase).ratio(), False))
    score, decision = max(scored, key=lambda item: item[0])
    return decision if score >= threshold else None


def windows_dialog_prompt(request: ConfirmationRequest, timeout: float) -> bool | None:
    """Show a bounded native Yes/No dialog without importing the GUI package."""
    if sys.platform != "win32":
        return None
    from ctypes import WINFUNCTYPE, WinDLL, c_int, c_uint, c_void_p, wintypes

    user32 = WinDLL("user32", use_last_error=True)
    prototype = WINFUNCTYPE(
        c_int,
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        c_uint,
        wintypes.WORD,
        c_uint,
    )
    try:
        message_box_timeout = prototype(("MessageBoxTimeoutW", user32))
    except AttributeError:
        return None
    if request.cancel is not None and request.cancel():
        return None
    done = threading.Event()
    owner_thread = threading.get_native_id()

    def watch_cancel() -> None:
        while not done.wait(0.02):
            if request.cancel is not None and request.cancel():
                # Диалог создаётся в отдельном потоке _bounded. Адресуем только
                # его HWND, никогда не ищем окно по общему заголовку.
                _dismiss_confirmation_dialog(owner_thread, request.question_ru)

    watcher = None
    if request.cancel is not None:
        watcher = threading.Thread(
            target=watch_cancel, name="ayris-confirmation-close", daemon=True
        )
        watcher.start()
    try:
        result = message_box_timeout(
            c_void_p(),
            request.question_ru,
            "Подтверждение Ayris",
            0x00000004 | 0x00000020 | 0x00000100,
            0,
            max(1, round(timeout * 1000)),
        )
    finally:
        done.set()
        if watcher is not None:
            watcher.join()
    if request.cancel is not None and request.cancel():
        return None
    if result == 6:
        return True
    if result == 7:
        return False
    return None


def _dismiss_confirmation_dialog(owner_thread: int, question: str) -> None:
    """Закрыть лишь окно подтверждения своего потока, как нажатие «Нет»."""
    from ctypes import WINFUNCTYPE, WinDLL, create_unicode_buffer, wintypes

    user32 = WinDLL("user32", use_last_error=True)
    callback_type = WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    enum_windows = user32.EnumThreadWindows
    enum_windows.argtypes = [wintypes.DWORD, callback_type, wintypes.LPARAM]
    enum_windows.restype = wintypes.BOOL
    get_text = user32.GetWindowTextW
    get_text.argtypes = [wintypes.HWND, wintypes.LPWSTR, wintypes.INT]
    get_text.restype = wintypes.INT
    get_class = user32.GetClassNameW
    get_class.argtypes = [wintypes.HWND, wintypes.LPWSTR, wintypes.INT]
    get_class.restype = wintypes.INT
    get_item = user32.GetDlgItem
    get_item.argtypes = [wintypes.HWND, wintypes.INT]
    get_item.restype = wintypes.HWND
    post = user32.PostMessageW
    post.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    post.restype = wintypes.BOOL

    def close_owned(hwnd: int, _param: int) -> bool:
        buffer = create_unicode_buffer(max(256, len(question) + 1))
        get_class(hwnd, buffer, len(buffer))
        if buffer.value != "#32770":
            return True
        get_text(hwnd, buffer, len(buffer))
        if buffer.value != "Подтверждение Ayris":
            return True
        # 0xffff — статический текст стандартного MessageBox; фильтр защищает
        # от другого диалога, даже если id завершённого потока переиспользован.
        label = get_item(hwnd, 0xFFFF)
        if label:
            get_text(label, buffer, len(buffer))
            if buffer.value == question:
                post(hwnd, 0x0111, 7, 0)  # WM_COMMAND / IDNO
        return True

    enum_windows(owner_thread, callback_type(close_owned), 0)


def _interrupted(request: ConfirmationRequest) -> ConfirmationVerdict:
    if request.cancel is not None and request.cancel():
        return ConfirmationVerdict.no("cancelled", user_message="Действие отменено.")
    return ConfirmationVerdict.no("timeout", user_message="Время ожидания подтверждения истекло.")


def _bounded(
    call: Callable[[], _T], timeout: float, *, cancel: Callable[[], bool] | None = None
) -> tuple[bool, _T | None]:
    """Bound an integration callback even when its implementation wedges."""
    values: list[_T] = []
    failed: list[Exception] = []
    done = threading.Event()
    context = copy_context()

    def run() -> None:
        try:
            values.append(call())
        except Exception as exc:
            failed.append(exc)
        finally:
            done.set()

    if cancel is not None and cancel():
        return False, None
    worker = threading.Thread(
        target=context.run, args=(run,), name="ayris-confirmation", daemon=True
    )
    worker.start()
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        if cancel is not None and cancel():
            return False, None
        if done.is_set():
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False, None
        done.wait(min(0.05, remaining))
    if failed:
        return True, None
    return True, values[0] if values else None
