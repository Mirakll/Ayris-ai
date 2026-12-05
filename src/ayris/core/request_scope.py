"""Корреляция реплики и кооперативная отмена, независимо от измерений и Qt."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RequestScope:
    """Идентификатор реплики. generation не является версией воркера/аудиогейта."""

    session_id: str = ""
    generation: int = 0

    @property
    def active(self) -> bool:
        return bool(self.session_id)


class RequestLifetime:
    """Локальная остановка: callbacks адресно просят завершиться, но не доказывают это."""

    def __init__(self, scope: RequestScope = RequestScope()) -> None:
        self.scope = scope
        self._lock = threading.RLock()
        self._cancelled = False
        self._callbacks: set[Callable[[], object]] = set()

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def on_cancel(self, callback: Callable[[], object]) -> Callable[[], None]:
        with self._lock:
            cancelled = self._cancelled
            if not cancelled:
                self._callbacks.add(callback)
        if cancelled:
            callback()

        def remove() -> None:
            with self._lock:
                self._callbacks.discard(callback)

        return remove

    def cancel(self) -> bool:
        with self._lock:
            if self._cancelled:
                return False
            self._cancelled = True
            callbacks = tuple(self._callbacks)
            self._callbacks.clear()
        for callback in callbacks:
            try:
                callback()
            except Exception:
                _log.exception("не удалось доставить адресную отмену")
        return True


_CURRENT: ContextVar[RequestLifetime | None] = ContextVar("ayris_request", default=None)


def current_lifetime() -> RequestLifetime | None:
    return _CURRENT.get()


def current_scope() -> RequestScope:
    lifetime = current_lifetime()
    return lifetime.scope if lifetime is not None else RequestScope()


@contextmanager
def bind_lifetime(lifetime: RequestLifetime | None) -> Iterator[None]:
    token = _CURRENT.set(lifetime)
    try:
        yield
    finally:
        _CURRENT.reset(token)
