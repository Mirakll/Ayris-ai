"""The one way to run an action, and the only place that knows they all exist.

Invariant 5 of the architecture: NLU and macros call actions *through*
this module, never by importing an action class. That buys three things at once.
A macro exported on one machine runs on another, because it names actions by
string. The editor can list and describe every block without importing WinAPI.
And the crosscutting work — validating parameters, checking rights, enforcing a
timeout, publishing events, writing the audit row, masking secrets — is written
once here instead of seventy times in the actions.

**Registration is a mark, not a side effect.** ``@register`` records the class in
a module-level table; a registry picks classes up from that table when it is
built. So a test gets a fresh :class:`ActionRegistry` over the *real* actions
without a global to reset, and two registries in one process — the app's and a
test's — do not fight over one dictionary.

**Autodiscovery imports, it does not scan.** :meth:`ActionRegistry.discover`
walks ``ayris.actions.system`` with ``pkgutil`` and imports each module; the
decorators inside do the rest. A new action file is therefore picked up with no
edit anywhere else. Modules from tasks 20-29 import WinAPI, pycaw and WinRT, so
discovery tolerates an :exc:`ImportError` from one module — on Linux, or on a
machine without ``pycaw`` — logs it, and keeps the rest of the library usable
instead of taking the whole registry down with it.

**Nothing bare escapes.** :meth:`ActionRegistry.execute` converts every failure
into a subclass of :class:`~ayris.core.errors.ActionError`: a missing name, a
rejected parameter, a refused elevation, a confirmation that never came, an
expired timeout, or whatever the action itself raised. The pipeline already relies
on that (task 18) and catches nothing else.

**A dangerous action is confirmed before the backend, never after.** Actions
marked ``is_dangerous`` go through :class:`ConfirmationRequest` first, and a
refusal raises :class:`~ayris.core.errors.ActionNotConfirmed` with the action
untouched. The order is the whole point: asking afterwards would mean the machine
is already rebooting while the question is still on screen.

**A timed-out synchronous action is not forgotten.** ``asyncio.wait_for`` and
``Future.result(timeout=...)`` both give up waiting without stopping the work: a
``SetForegroundWindow`` that wedged holds its thread forever. The registry counts
those threads (:attr:`ActionRegistry.stuck_workers`), keeps them out of the pool's
capacity, and refuses new synchronous calls with
:class:`~ayris.core.errors.ActionUnavailable` once none are left — a loud failure
instead of an ``execute`` that blocks behind a dead thread and looks like a hung
assistant.
"""

from __future__ import annotations

import importlib
import pkgutil
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from threading import Event, Lock, RLock
from typing import TYPE_CHECKING, Any, Final, TypeVar

from pydantic import ValidationError

from ayris.actions.base import (
    Action,
    ActionCategory,
    ActionSchema,
    build_schema,
    mask_params,
)
from ayris.actions.result import ActionResult
from ayris.core.errors import (
    ActionError,
    ActionNotConfirmed,
    ActionNotFound,
    ActionParamsInvalid,
    ActionRequiresAdmin,
    ActionTimeout,
    ActionUnavailable,
    AyrisError,
    ParamProblem,
)
from ayris.core.events import ActionFailed, ActionFinished, ActionStarted, ConfirmationWaiting
from ayris.core.models import AuditEntry, ExecutionResult
from ayris.core.pipeline_trace import current_trace, find_trace
from ayris.core.request_scope import (
    RequestLifetime,
    RequestScope,
    bind_lifetime,
    current_lifetime,
    current_scope,
)
from ayris.utils.logger import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    from ayris.actions.base import ActionParams
    from ayris.core.events import EventBus
    from ayris.core.repositories import AuditRepository

__all__ = [
    "ACTION_PACKAGES",
    "INPUT_PACKAGE",
    "MEDIA_PACKAGE",
    "SYSTEM_PACKAGE",
    "ActionRegistry",
    "AuditSink",
    "ConfirmationRequest",
    "ConfirmationVerdict",
    "RegisteredAction",
    "register",
    "registered_actions",
    "require_admin_rights",
]

_log = get_logger(__name__)


def require_admin_rights(
    required: bool,
    what: str,
    *,
    is_elevated: Callable[[], bool] | None = None,
    status: Callable[[], Any] | None = None,
) -> None:
    """The shared rights gate for action metadata and whole commands."""
    if not required:
        return
    check = _process_is_elevated if is_elevated is None else is_elevated
    try:
        elevated = bool(check())
    except OSError:
        _log.exception("elevation check failed; assuming no rights")
        elevated = False
    if elevated:
        return
    from ayris.utils.admin import AdminCapability, admin_status

    answer = admin_status() if status is None else status()
    if answer.state is AdminCapability.ELEVATED:
        # An injected registry seam said "not elevated".  Keep the refusal
        # internally consistent instead of claiming this process already has rights.
        message = "Повышение возможно: Windows покажет диалог UAC."
    else:
        message = answer.message_ru
    raise ActionRequiresAdmin(
        f"{what} requires elevation ({answer.state})",
        user_message=f"«{what}» требует прав администратора. {message}",
    )


#: Package autodiscovery walks. Every module under it is imported for its side
#: effect of declaring actions.
SYSTEM_PACKAGE: Final = "ayris.actions.system"

#: Keyboard and mouse, in a package of their own: they share a backend seam and a
#: pile of coordinate arithmetic that nothing in ``system`` needs.
INPUT_PACKAGE: Final = "ayris.actions.input"

#: The player: Windows' media transport, and Яндекс Музыка over its debug port. Kept
#: apart from ``system`` because half of it talks WinRT and the other half speaks a
#: web protocol, and neither belongs next to window management.
MEDIA_PACKAGE: Final = "ayris.actions.media"

#: Timers, reminders and alarms: the scheduler and the actions that feed it.
TIMERS_PACKAGE: Final = "ayris.actions.timers"

#: Everything :meth:`ActionRegistry.discover` walks when asked for no package in
#: particular. Order is the order actions appear in a fresh registry.
ACTION_PACKAGES: Final = (SYSTEM_PACKAGE, INPUT_PACKAGE, MEDIA_PACKAGE, TIMERS_PACKAGE)

#: How many synchronous actions may run at once. Section 12 lets the user size the
#: macro thread pool; this is the floor the registry keeps for itself.
DEFAULT_MAX_WORKERS: Final = 4

ActionT = TypeVar("ActionT", bound=Action)


class AuditSink:
    """What the registry needs from the audit trail.

    A protocol in all but name, satisfied by
    :class:`ayris.core.repositories.AuditRepository`. Declared as a class so the
    dependency points at storage, not at SQLite.
    """

    def add(self, entry: AuditEntry) -> AuditEntry:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class RegisteredAction:
    """One action class as the module-level table holds it."""

    action_class: type[Action]

    @property
    def name(self) -> str:
        """Registered name."""
        return self.action_class.meta.name


# --------------------------------------------------------------------------- #
# Confirming a dangerous action
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class ConfirmationRequest:
    """The question a dangerous action needs answered before it runs.

    ``params`` arrives already masked, because whoever answers this will show it
    to the user or read it aloud, and a Wi-Fi password does not belong in either.
    """

    action: str
    title_ru: str
    params: Mapping[str, Any] = field(default_factory=dict)
    request_id: str = ""
    scope: RequestScope = field(default_factory=current_scope)
    cancel: Callable[[], bool] | None = field(default=None, repr=False, compare=False)

    @property
    def question_ru(self) -> str:
        """The question as a person would hear it."""
        return f"Подтвердите: «{self.title_ru}»."


@dataclass(frozen=True, slots=True)
class ConfirmationVerdict:
    """The answer. ``confirmed`` decides; ``reason`` explains a refusal.

    A dataclass and not a bool because «пользователь сказал нет», «никто не
    ответил» and «спросить было нечем» need different words from the assistant,
    and the registry has no business inventing them. Task 40 returns richer
    values; this is the part the registry acts on.
    """

    confirmed: bool
    reason: str = ""
    user_message: str = ""

    @classmethod
    def yes(cls) -> ConfirmationVerdict:
        """Go ahead."""
        return cls(confirmed=True)

    @classmethod
    def no(cls, reason: str = "rejected", *, user_message: str = "") -> ConfirmationVerdict:
        """Do not run it."""
        return cls(confirmed=False, reason=reason, user_message=user_message)


#: What the registry asks before a dangerous action. Task 40 installs the real
#: one (voice, PIN, Windows Hello); a test installs a lambda.
ConfirmationCheck = Callable[[ConfirmationRequest], "ConfirmationVerdict | bool"]


_MARKED: dict[str, RegisteredAction] = {}
_MARKED_LOCK: Final = Lock()


def register(action_class: type[ActionT]) -> type[ActionT]:
    """Mark ``action_class`` as an action of the built-in library.

    Validates the declaration at import time — metadata present, name unique, one
    of ``run``/``arun`` implemented, ``Params`` a model — because the alternative
    is discovering a typo the first time a user says the phrase.

    Raises:
        TypeError: The class is not a usable action.
        ValueError: Another action already claims that name.
    """
    _validate_class(action_class)
    entry = RegisteredAction(action_class=action_class)
    with _MARKED_LOCK:
        existing = _MARKED.get(entry.name)
        if existing is not None and existing.action_class is not action_class:
            raise ValueError(
                f"action name {entry.name!r} is already used by "
                f"{existing.action_class.__module__}.{existing.action_class.__qualname__}"
            )
        _MARKED[entry.name] = entry
    return action_class


def registered_actions() -> tuple[RegisteredAction, ...]:
    """Every class marked with :func:`register`, in declaration order."""
    with _MARKED_LOCK:
        return tuple(_MARKED.values())


def _validate_class(action_class: type[Action]) -> None:
    if not isinstance(action_class, type) or not issubclass(action_class, Action):
        raise TypeError(f"{action_class!r} is not a subclass of Action")
    meta = getattr(action_class, "meta", None)
    if meta is None or not isinstance(getattr(meta, "name", None), str):
        raise TypeError(f"{action_class.__qualname__} has no ActionMeta in 'meta'")
    if not (action_class.implements_sync() or action_class.implements_async()):
        raise TypeError(f"{action_class.__qualname__} implements neither run() nor arun()")
    if meta.supports_undo and action_class.undo is Action.undo:
        raise TypeError(
            f"{action_class.__qualname__} declares supports_undo but does not override undo()"
        )


# --------------------------------------------------------------------------- #
# Thread pool that remembers what wedged
# --------------------------------------------------------------------------- #


def _init_action_thread() -> None:
    """Attach worker thread to user's interactive desktop before any action or COM initializes."""
    try:
        from ayris.utils.winapi import ensure_input_desktop

        ensure_input_desktop()
    except Exception:
        pass


_ACTION_DEADLINE: ContextVar[tuple[float | None, Event, Callable[[], bool] | None] | None] = (
    ContextVar("action_deadline", default=None)
)


class _ActionCancelledError(ActionError):
    """Исполнитель подтвердил остановку до следующего побочного эффекта."""


def _with_request_cancel(
    cancel: Callable[[], bool] | None, request_id: str = ""
) -> Callable[[], bool] | None:
    trace = find_trace(request_id) if request_id else current_trace()
    lifetime = current_lifetime() or (trace.lifetime if trace is not None else None)
    if lifetime is None:
        return cancel
    return lambda: lifetime.cancelled or (cancel is not None and cancel())


def check_action_active() -> None:
    """Запретить поздний ввод, если реестр уже перестал ждать это действие."""
    state = _ACTION_DEADLINE.get()
    if state is not None:
        deadline, expired, cancel = state
        if cancel is not None and cancel():
            raise _ActionCancelledError(
                "action cancelled before changing the desktop", user_message="Действие отменено."
            )
        if expired.is_set() or (deadline is not None and time.monotonic() >= deadline):
            raise ActionTimeout("action exceeded its timeout before changing the desktop")


class _WorkerPool:
    """Thread pool for synchronous actions, with the stuck ones subtracted.

    ``Future.result(timeout=...)`` returning control does not mean the work
    stopped. Every future the registry gives up on is counted here until it
    actually finishes, so capacity reflects the threads that are really free.
    """

    def __init__(self, max_workers: int) -> None:
        self._max = max(1, max_workers)
        self._pool = ThreadPoolExecutor(
            max_workers=self._max,
            thread_name_prefix="ayris-action",
            initializer=_init_action_thread,
        )
        self._lock = Lock()
        self._stuck = 0

    @property
    def stuck(self) -> int:
        """Threads still inside an action the registry stopped waiting for."""
        with self._lock:
            return self._stuck

    @property
    def capacity(self) -> int:
        """Threads that can still take work."""
        with self._lock:
            return self._max - self._stuck

    def run(
        self,
        work: Callable[[], ActionResult[Any]],
        timeout_s: float | None,
        *,
        cancel: Callable[[], bool] | None = None,
        on_submit: Callable[[Future[ActionResult[Any]]], None] | None = None,
    ) -> ActionResult[Any]:
        """Run ``work`` on a worker thread, waiting at most ``timeout_s``.

        Raises:
            ActionTimeout: The wait expired.
            ActionUnavailable: Every worker thread is wedged in an earlier action.
        """
        if self.capacity <= 0:
            raise ActionUnavailable(
                f"all {self._max} action workers are stuck in earlier calls",
                user_message="Предыдущее действие не отвечает. Перезапустите Ayris.",
            )
        expired = Event()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s

        def guarded() -> ActionResult[Any]:
            token = _ACTION_DEADLINE.set((deadline, expired, cancel))
            try:
                check_action_active()
                return work()
            finally:
                _ACTION_DEADLINE.reset(token)

        context = copy_context()
        future = self._pool.submit(context.run, guarded)
        if on_submit is not None:
            on_submit(future)
        try:
            if cancel is not None:
                while True:
                    if future.done():
                        return future.result()
                    if cancel():
                        if future.done():
                            return future.result()
                        expired.set()
                        if not future.cancel() and not future.done():
                            self._mark_stuck(future)
                        raise _ActionCancelledError(
                            "action cancelled", user_message="Действие отменено."
                        )
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise FutureTimeout()
                    try:
                        return future.result(
                            timeout=min(0.05, remaining) if remaining is not None else 0.05
                        )
                    except FutureTimeout:
                        if future.done():
                            return future.result()
            return future.result(timeout=timeout_s)
        except FutureTimeout as exc:
            if future.done():
                return future.result()
            expired.set()
            if not future.cancel() and not future.done():
                self._mark_stuck(future)
            raise ActionTimeout("action exceeded its timeout") from exc

    def _mark_stuck(self, future: Future[ActionResult[Any]]) -> None:
        with self._lock:
            self._stuck += 1
            stuck = self._stuck
        _log.warning(
            "action worker still running after timeout; %d of %d workers stuck",
            stuck,
            self._max,
        )
        future.add_done_callback(self._release)

    def _release(self, _future: Future[ActionResult[Any]]) -> None:
        with self._lock:
            self._stuck = max(0, self._stuck - 1)

    def shutdown(self) -> None:
        """Stop accepting work. Stuck threads are left to finish on their own."""
        self._pool.shutdown(wait=False)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


class _ActionAttempt:
    """Один фактический итог, в том числе после прекращения ожидания."""

    def __init__(
        self,
        registry: ActionRegistry,
        action: Action,
        params: ActionParams,
        started: float,
        request_id: str,
        confirmed: bool,
    ) -> None:
        self.registry = registry
        self.action = action
        self.params = params
        self.started = started
        self.request_id = request_id
        self.confirmed = confirmed
        trace = find_trace(request_id) if request_id else current_trace()
        self.lifetime = current_lifetime() or (
            trace.lifetime if trace else RequestLifetime(RequestScope(request_id))
        )
        self.lock = RLock()
        self.future: Any = None
        self.finished = False
        self.value: ActionResult[Any] | None = None
        self.error: ActionError | None = None

    def attach(self, future: Any) -> None:
        self.future = future
        future.add_done_callback(self.finish)

    def finish(self, future: Any) -> None:
        with self.lock:
            if self.finished or not future.done():
                return
            self.finished = True
            with bind_lifetime(self.lifetime):
                try:
                    result = future.result()
                except BaseException as exc:
                    error = (
                        _ActionCancelledError("action stopped", user_message="Действие отменено.")
                        if future.cancelled()
                        else exc
                    )
                    self.error = self.registry._fail(
                        self.action,
                        self.params,
                        error,
                        request_id=self.request_id,
                        confirmed=self.confirmed,
                    )
                else:
                    self.value = self.registry._settle(
                        self.action,
                        self.params,
                        result,
                        self.started,
                        request_id=self.request_id,
                        confirmed=self.confirmed,
                    )

    def result(self) -> ActionResult[Any]:
        self.finish(self.future)
        if self.error is not None:
            raise self.error
        assert self.value is not None
        return self.value


class ActionRegistry:
    """Holds the action library and runs one action at a time on request.

    Args:
        bus: Event bus for ``ActionStarted``/``Finished``/``Failed``. Optional so
            the editor and the tests can build a registry with no application
            around it.
        audit: Where privileged execution is journalled (section 11).
        audit_enabled: Whether to write audit rows at all. Defaults to the
            ``privacy.audit_commands`` setting, read per call because the user can
            switch it off while Ayris is running.
        is_elevated: Whether the process holds administrator rights. Defaults to
            the real token check in :mod:`ayris.utils.admin`.
        confirm: Asked before every ``is_dangerous`` action, and only those.
            Defaults to refusing while ``privacy.require_confirmation`` is on and
            nothing has been installed — a machine must not reboot because the
            component that would have asked is not wired up yet. Task 40 installs
            the real voice/PIN/Hello mechanism here.
        max_workers: Synchronous actions running at once.
        clock: Monotonic clock, replaceable in tests.
    """

    def __init__(
        self,
        *,
        bus: EventBus | None = None,
        audit: AuditSink | AuditRepository | None = None,
        audit_enabled: Callable[[], bool] | None = None,
        is_elevated: Callable[[], bool] | None = None,
        confirm: ConfirmationCheck | None = None,
        max_workers: int = DEFAULT_MAX_WORKERS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._actions: dict[str, Action] = {}
        self._bus = bus
        self._audit = audit
        self._audit_enabled = audit_enabled if audit_enabled is not None else _audit_from_settings
        self._is_elevated = is_elevated if is_elevated is not None else _process_is_elevated
        self._confirm = confirm
        self._pool = _WorkerPool(max_workers)
        self._clock = clock
        self._discovered: set[str] = set()
        self._lock = Lock()

    def set_confirmation(self, confirm: ConfirmationCheck | None) -> None:
        """Install the mechanism that confirms dangerous actions, or remove it.

        A setter and not just a constructor argument because the application
        builds the registry before it builds the confirmation UI, and the settings
        dialog can switch the method while Ayris runs.
        """
        self._confirm = confirm

    # -- population -------------------------------------------------------- #

    def add(self, action_class: type[Action], *, replace: bool = False) -> str:
        """Put one action class into this registry and return its name.

        Args:
            action_class: The class to instantiate. Validated the same way
                :func:`register` validates it.
            replace: Allow shadowing an existing name. Off by default: two blocks
                answering to one name would make a macro's meaning depend on
                import order.

        Raises:
            ValueError: The name is taken and ``replace`` is not set.
        """
        _validate_class(action_class)
        action = action_class()
        name = action_class.meta.name
        with self._lock:
            if name in self._actions and not replace:
                raise ValueError(f"action {name!r} is already registered")
            self._actions[name] = action
        return name

    def add_all(self, entries: Iterable[RegisteredAction], *, replace: bool = False) -> int:
        """Add every entry that is not in this registry yet. Returns how many."""
        added = 0
        for entry in entries:
            if not replace and entry.name in self._actions:
                continue
            self.add(entry.action_class, replace=replace)
            added += 1
        return added

    def discover(self, package: str | None = None, *, reload: bool = False) -> int:
        """Import every module under ``package`` and adopt what it declared.

        ``None`` means all of :data:`ACTION_PACKAGES`, which is what the
        application wants; a single package is for tests.

        A module that cannot be imported here — WinAPI on Linux, a missing
        optional dependency — is logged and skipped. Returns the number of actions
        the registry gained; a package that could not be imported at all gains
        nothing, even though other tests in the same process may have filled the
        module-level table by importing actions directly.
        """
        packages = ACTION_PACKAGES if package is None else (package,)
        found = False
        for name in packages:
            if name in self._discovered and not reload:
                found = True
                continue
            self._discovered.add(name)
            found = self._import_package(name) or found
        return self.add_all(registered_actions()) if found else 0

    def _import_package(self, package: str) -> bool:
        """Import a package and every module under it. ``False`` if there is no such
        package; a single module failing to import is tolerated and logged."""
        try:
            root = importlib.import_module(package)
        except ImportError:
            _log.exception("action package %s is not importable", package)
            return False
        for module in _walk_modules(root):
            try:
                importlib.import_module(module)
            except ImportError as exc:
                # Expected in the sandbox and in CI's Linux job: pycaw, comtypes
                # and WinRT are Windows-only. Not expected on Windows, so it is a
                # warning with the reason attached, not a debug line.
                _log.warning("skipped action module %s: %s", module, exc)
            except Exception:
                _log.exception("action module %s failed to import", module)
        return True

    # -- lookup ------------------------------------------------------------ #

    def get(self, name: str) -> Action:
        """One action by name.

        Raises:
            ActionNotFound: Nothing is registered under that name.
        """
        action = self._actions.get(name)
        if action is None:
            raise ActionNotFound(
                f"no action named {name!r}",
                user_message=f"Не знаю действия «{name}».",
            )
        return action

    def has(self, name: str) -> bool:
        """Whether ``name`` is registered."""
        return name in self._actions

    @property
    def names(self) -> tuple[str, ...]:
        """Every registered name, sorted."""
        return tuple(sorted(self._actions))

    def __len__(self) -> int:
        return len(self._actions)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._actions

    def __iter__(self) -> Iterator[Action]:
        return iter(list(self._actions.values()))

    def find(
        self,
        *,
        category: ActionCategory | None = None,
        query: str = "",
    ) -> list[Action]:
        """Actions matching a category, a substring, or both.

        ``query`` is matched case-insensitively against the name, the Russian
        title and the Russian description — the editor's search box, where a user
        types «громк» and expects ``SetVolume``.
        """
        needle = query.strip().casefold()
        found = [
            action
            for action in self._actions.values()
            if (category is None or action.meta.category is category)
            and (not needle or _matches(action, needle))
        ]
        return sorted(found, key=lambda item: (item.meta.category.value, item.meta.name))

    def list_categories(self) -> list[ActionCategory]:
        """Categories that actually have actions, in editor order."""
        present = {action.meta.category for action in self._actions.values()}
        return [category for category in ActionCategory if category in present]

    # -- introspection ----------------------------------------------------- #

    def describe(self, name: str) -> ActionSchema:
        """Schema of one action, for the editor's parameter form."""
        return build_schema(self.get(name))

    def describe_all(self) -> list[ActionSchema]:
        """Schemas of every action, grouped the way the block tree shows them."""
        return [build_schema(action) for action in self.find()]

    # -- execution --------------------------------------------------------- #

    def execute(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        request_id: str = "",
        command_id: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> ActionResult[Any]:
        """Run one action and return its result.

        Args:
            name: Registered action name.
            params: Raw values, as they come out of a macro or of slot extraction.
            request_id: Session this call belongs to, for the trace and the events.
            command_id: Command that asked, when a macro is driving.

        Raises:
            ActionNotFound: No such action.
            ActionParamsInvalid: ``params`` do not fit the schema.
            ActionRequiresAdmin: Needs elevation Ayris does not have.
            ActionNotConfirmed: Dangerous, and the confirmation did not arrive.
            ActionTimeout: Ran past ``meta.timeout_ms``.
            ActionError: Anything the action itself raised, wrapped.
        """
        trace = find_trace(request_id) if request_id else current_trace()
        if current_lifetime() is None and trace is not None:
            with bind_lifetime(trace.lifetime):
                return self.execute(
                    name, params, request_id=request_id, command_id=command_id, cancel=cancel
                )
        cancel = _with_request_cancel(cancel, request_id)
        if cancel is not None and cancel():
            raise ActionError("action cancelled", user_message="Действие отменено.")
        action, validated, confirmed = self._prepare(
            name, params, request_id=request_id, cancel=cancel
        )
        if cancel is not None and cancel():
            raise self._fail(
                action,
                validated,
                _ActionCancelledError("action cancelled", user_message="Действие отменено."),
                request_id=request_id,
                confirmed=confirmed,
            )
        meta = action.meta
        started = self._clock()
        self._announce(action, validated, request_id=request_id, command_id=command_id)
        trace = find_trace(request_id) if request_id else current_trace()
        attempt = trace.next_attempt("action") if trace is not None else 0
        if trace is not None:
            trace.mark("action_enqueued", attempt=attempt, lane="action")
        completion = _ActionAttempt(self, action, validated, started, request_id, confirmed)

        def invoke() -> ActionResult[Any]:
            if trace is None:
                return action.run(validated)
            with (
                trace.bound(),
                bind_lifetime(completion.lifetime),
                trace.span("action", attempt=attempt, lane="action"),
            ):
                trace.mark("action_dequeued", attempt=attempt, lane="action")
                result = action.run(validated)
                trace.mark("action_result", attempt=attempt, lane="action", ok=result.ok)
                return result

        try:
            self._pool.run(invoke, meta.timeout_s, cancel=cancel, on_submit=completion.attach)
        except BaseException as exc:
            if completion.future is not None:
                # Future пробуждает ожидание раньше done callback. Завершённая
                # ошибка должна попасть в audit до возврата управления;
                # ещё выполняющееся действие позже сохранит свой callback.
                completion.finish(completion.future)
                raise _as_action_error(action, exc) from exc
            raise self._fail(
                action, validated, exc, request_id=request_id, confirmed=confirmed
            ) from exc
        return completion.result()

    async def aexecute(
        self,
        name: str,
        params: Mapping[str, Any] | None = None,
        *,
        request_id: str = "",
        command_id: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> ActionResult[Any]:
        """Await one action. Same contract as :meth:`execute`."""
        import asyncio

        trace = find_trace(request_id) if request_id else current_trace()
        if current_lifetime() is None and trace is not None:
            with bind_lifetime(trace.lifetime):
                return await self.aexecute(
                    name, params, request_id=request_id, command_id=command_id, cancel=cancel
                )
        # Action.arun по умолчанию оборачивает run в to_thread. Отмена asyncio
        # Task не останавливает этот поток: его фактический итог ведёт execute.
        if type(self.get(name)).arun is Action.arun:
            stopped = Event()
            original_cancel = cancel

            def is_cancelled() -> bool:
                return stopped.is_set() or (original_cancel is not None and original_cancel())

            pending = asyncio.create_task(
                asyncio.to_thread(
                    self.execute,
                    name,
                    params,
                    request_id=request_id,
                    command_id=command_id,
                    cancel=is_cancelled,
                )
            )
            try:
                return await asyncio.shield(pending)
            except asyncio.CancelledError:
                stopped.set()
                pending.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                raise

        cancel = _with_request_cancel(cancel, request_id)
        if cancel is not None and cancel():
            raise ActionError("action cancelled", user_message="Действие отменено.")
        action, validated, confirmed = await asyncio.to_thread(
            self._prepare, name, params, request_id=request_id, cancel=cancel
        )
        if cancel is not None and cancel():
            raise self._fail(
                action,
                validated,
                _ActionCancelledError("action cancelled", user_message="Действие отменено."),
                request_id=request_id,
                confirmed=confirmed,
            )
        meta = action.meta
        started = self._clock()
        self._announce(action, validated, request_id=request_id, command_id=command_id)
        expired = Event()
        deadline = None if meta.timeout_s is None else time.monotonic() + meta.timeout_s
        token = _ACTION_DEADLINE.set((deadline, expired, cancel))
        trace = find_trace(request_id) if request_id else current_trace()
        attempt = trace.next_attempt("action") if trace is not None else 0
        if trace is not None:
            trace.mark("action_enqueued", attempt=attempt, lane="action")
        completion = _ActionAttempt(self, action, validated, started, request_id, confirmed)

        async def invoke() -> ActionResult[Any]:
            check_action_active()
            if trace is None:
                return await action.arun(validated)
            with (
                trace.bound(),
                bind_lifetime(completion.lifetime),
                trace.span("action", attempt=attempt, lane="action"),
            ):
                trace.mark("action_dequeued", attempt=attempt, lane="action")
                result = await action.arun(validated)
                trace.mark("action_result", attempt=attempt, lane="action", ok=result.ok)
                return result

        task = asyncio.create_task(invoke())
        completion.attach(task)

        try:
            while not task.done():
                check_action_active()
                remaining = None if deadline is None else deadline - time.monotonic()
                await asyncio.wait(
                    {task}, timeout=0.05 if remaining is None else max(0, min(0.05, remaining))
                )
            task.result()
        except TimeoutError as exc:
            error = ActionTimeout("action exceeded its timeout")
            raise error from exc
        except BaseException as exc:
            raise _as_action_error(action, exc) from exc
        finally:
            expired.set()
            try:
                if not task.done():
                    task.cancel()
                    # Cooperative cleanup completes before returning. A coroutine
                    # suppressing cancellation must not defeat the action deadline.
                    await asyncio.wait({task}, timeout=0.1)
            finally:
                if task.done():
                    completion.finish(task)
                _ACTION_DEADLINE.reset(token)
        return completion.result()

    def undo(self, name: str, token: str, *, request_id: str = "") -> ActionResult[Any]:
        """Reverse an earlier call of ``name`` using the token it returned.

        Raises:
            ActionUnavailable: The action does not support undo.
        """
        action = self.get(name)
        if not action.meta.supports_undo:
            raise ActionUnavailable(
                f"{name} does not support undo",
                user_message=f"«{action.meta.title_ru}» нельзя отменить.",
            )
        started = self._clock()
        try:
            result = action.undo(token)
        except BaseException as exc:
            raise self._fail(action, None, exc, request_id=request_id, undo=True) from exc
        return self._settle(action, None, result, started, request_id=request_id, undo=True)

    @property
    def stuck_workers(self) -> int:
        """Threads wedged inside actions the registry gave up waiting for."""
        return self._pool.stuck

    @property
    def free_workers(self) -> int:
        """Worker threads still able to take a synchronous action."""
        return self._pool.capacity

    def shutdown(self) -> None:
        """Release the worker pool. Called from the application's teardown."""
        self._pool.shutdown()

    # -- internals --------------------------------------------------------- #

    def _prepare(
        self,
        name: str,
        params: Mapping[str, Any] | None,
        *,
        request_id: str,
        cancel: Callable[[], bool] | None = None,
    ) -> tuple[Action, ActionParams, bool]:
        """Resolve the action, validate parameters, check rights, ask permission.

        Returns the action, its validated parameters, and whether a confirmation
        was actually given — which the audit row records.
        """
        action = self.get(name)
        validated = self._validate(action, params or {})
        try:
            require_admin_rights(
                action.meta.require_admin, action.meta.title_ru, is_elevated=self._is_elevated
            )
        except ActionRequiresAdmin as error:
            raise self._refuse(
                action,
                validated,
                error,
                request_id=request_id,
                log="action %s denied: not elevated",
            ) from error
        confirmed = False
        if action.meta.is_dangerous or self._confirmation_required(action):
            verdict = self._ask(action, validated, request_id=request_id, cancel=cancel)
            if not verdict.confirmed:
                raise self._refuse(
                    action,
                    validated,
                    ActionNotConfirmed(
                        f"{name} was not confirmed ({verdict.reason or 'rejected'})",
                        user_message=(
                            verdict.user_message
                            or f"Не выполняю «{action.meta.title_ru}» без подтверждения."
                        ),
                    ),
                    request_id=request_id,
                    outcome=ExecutionResult.CANCELLED,
                    log="action %s not confirmed",
                )
            confirmed = True
        return action, validated, confirmed

    def _confirmation_required(self, action: Action) -> bool:
        """Apply the manager's editable action list through the same barrier."""
        check = getattr(self._confirm, "requires_confirmation", None)
        if not callable(check):
            return False
        try:
            return bool(check(action))
        except AyrisError:
            _log.exception("could not resolve confirmation policy for %s", action.meta.name)
            return True

    def _refuse(
        self,
        action: Action,
        params: ActionParams,
        error: ActionError,
        *,
        request_id: str,
        outcome: ExecutionResult = ExecutionResult.DENIED,
        log: str,
    ) -> ActionError:
        """Journal, publish and log a refusal made before the action ran."""
        self._record(action, params, outcome, request_id=request_id)
        self._publish(
            ActionFailed(
                action=action.meta.name,
                error=error.technical,
                user_message=error.user_message,
                request_id=request_id,
                reason=outcome.value,
            )
        )
        _log.warning(log, action.meta.name)
        return error

    def _ask(
        self,
        action: Action,
        params: ActionParams,
        *,
        request_id: str,
        cancel: Callable[[], bool] | None = None,
    ) -> ConfirmationVerdict:
        """Put the question to whoever is answering it, and never trust the answer.

        A confirmation mechanism that raises is a refusal, not a pass: an
        exception on the way to asking means nobody was asked, and «сомневаюсь —
        выключаю компьютер» is not a defensible default.
        """
        request = ConfirmationRequest(
            action=action.meta.name,
            title_ru=action.meta.title_ru,
            params=mask_params(params),
            request_id=request_id,
            cancel=cancel,
        )
        confirm = self._confirm
        if confirm is None:
            return _confirmation_from_settings(request)
        from uuid import uuid4

        from ayris.core.config import get_settings
        from ayris.security.confirmation import _bounded

        timeout = get_settings().privacy.confirmation_timeout_sec
        confirmation_id = uuid4().hex
        self._publish(
            ConfirmationWaiting(
                request_id=request_id, timeout_sec=timeout, confirmation_id=confirmation_id
            )
        )
        try:
            completed, answer = _bounded(lambda: confirm(request), timeout, cancel=cancel)
            if cancel is not None and cancel():
                return ConfirmationVerdict.no("cancelled", user_message="Действие отменено.")
            if not completed:
                return ConfirmationVerdict.no(
                    "timeout", user_message="Время ожидания подтверждения истекло."
                )
        except AyrisError as exc:
            _log.exception("confirmation for %s failed", action.meta.name)
            return ConfirmationVerdict.no(
                f"confirmation raised: {exc.technical}",
                user_message=exc.user_message,
            )
        finally:
            self._publish(
                ConfirmationWaiting(
                    active=False,
                    request_id=request_id,
                    timeout_sec=timeout,
                    confirmation_id=confirmation_id,
                )
            )
        if isinstance(answer, ConfirmationVerdict):
            return answer
        return ConfirmationVerdict(confirmed=bool(answer))

    def _validate(self, action: Action, params: Mapping[str, Any]) -> ActionParams:
        model = type(action).params_model()
        try:
            return model.model_validate(dict(params))
        except ValidationError as exc:
            problems = _problems_of(exc)
            listed = "; ".join(str(problem) for problem in problems)
            raise ActionParamsInvalid(
                f"{action.meta.name}: invalid parameters ({exc.error_count()})",
                problems=problems,
                user_message=(
                    f"«{action.meta.title_ru}»: не поняла параметры — {listed}."
                    if listed
                    else f"«{action.meta.title_ru}»: параметры не подходят."
                ),
            ) from exc

    def _elevated(self) -> bool:
        try:
            return bool(self._is_elevated())
        except OSError:
            _log.exception("elevation check failed; assuming no rights")
            return False

    def _announce(
        self,
        action: Action,
        params: ActionParams,
        *,
        request_id: str,
        command_id: int | None,
    ) -> None:
        masked = mask_params(params)
        _log.debug("action %s started %s", action.meta.name, masked)
        self._publish(
            ActionStarted(
                action=action.meta.name,
                command_id=command_id,
                request_id=request_id,
                params=masked,
            )
        )

    def _settle(
        self,
        action: Action,
        params: ActionParams | None,
        result: ActionResult[Any],
        started: float,
        *,
        request_id: str,
        undo: bool = False,
        confirmed: bool = False,
    ) -> ActionResult[Any]:
        """Stamp the duration, publish, journal, log. One exit for every success."""
        stamped = result.with_duration(int((self._clock() - started) * 1000))
        self._record(action, params, stamped.execution, request_id=request_id, confirmed=confirmed)
        self._publish(
            ActionFinished(
                action=action.meta.name,
                result=stamped.message_ru or stamped.detail,
                duration_ms=stamped.duration_ms,
                request_id=request_id,
                ok=stamped.ok,
            )
        )
        _log.info(
            "action %s%s finished in %d ms: %s",
            action.meta.name,
            " (undo)" if undo else "",
            stamped.duration_ms,
            "ok" if stamped.ok else stamped.detail or "failed",
        )
        return stamped

    def _fail(
        self,
        action: Action,
        params: ActionParams | None,
        exc: BaseException,
        *,
        request_id: str,
        undo: bool = False,
        confirmed: bool = False,
    ) -> ActionError:
        """Turn whatever went wrong into one typed error. One exit for failure."""
        error = _as_action_error(action, exc, undo=undo)
        outcome = (
            ExecutionResult.TIMEOUT
            if isinstance(error, ActionTimeout)
            else (
                ExecutionResult.DENIED
                if isinstance(error, ActionRequiresAdmin)
                else (
                    ExecutionResult.CANCELLED
                    if isinstance(error, ActionNotConfirmed | _ActionCancelledError)
                    else ExecutionResult.ERROR
                )
            )
        )
        self._record(action, params, outcome, request_id=request_id, confirmed=confirmed)
        self._publish(
            ActionFailed(
                action=action.meta.name,
                error=error.technical,
                user_message=error.user_message,
                request_id=request_id,
                reason=outcome.value,
            )
        )
        if isinstance(exc, ActionError):
            _log.error("action %s failed: %s", action.meta.name, error.technical)
        else:
            _log.exception("action %s raised", action.meta.name)
        return error

    def _record(
        self,
        action: Action,
        params: ActionParams | None,
        outcome: ExecutionResult,
        *,
        request_id: str = "",
        confirmed: bool = False,
    ) -> None:
        """Write one row to the audit trail, secrets masked, failures swallowed."""
        if self._audit is None or not self._audit_allowed():
            return
        entry = AuditEntry(
            command_name=action.meta.name,
            params=(
                mask_params(params) if params is not None and _audit_params_from_settings() else {}
            ),
            result=outcome,
            require_admin=action.meta.require_admin,
            elevated=self._elevated(),
            confirmed=confirmed,
            request_id=request_id,
            session_id=current_scope().session_id,
            request_generation=current_scope().generation,
        )
        try:
            self._audit.add(entry)
        except AyrisError:
            # A broken journal must not turn a working action into a failed one.
            _log.exception("audit write failed for %s", action.meta.name)

    def _audit_allowed(self) -> bool:
        try:
            return bool(self._audit_enabled())
        except AyrisError:
            _log.exception("could not read the audit setting; journalling anyway")
            return True

    def _publish(
        self, event: ActionStarted | ActionFinished | ActionFailed | ConfirmationWaiting
    ) -> None:
        if self._bus is None:
            return
        try:
            self._bus.publish(event)
        except AyrisError:
            _log.exception("could not publish %s", event.name)


def _matches(action: Action, needle: str) -> bool:
    meta = action.meta
    haystack = (meta.name, meta.title_ru, meta.description_ru)
    return any(needle in text.casefold() for text in haystack)


def _walk_modules(root: Any) -> Iterator[str]:
    """Names of every module under ``root``, packages included."""
    paths: Sequence[str] = getattr(root, "__path__", ())
    for info in pkgutil.walk_packages(paths, prefix=f"{root.__name__}."):
        yield info.name


def _as_action_error(action: Action, exc: BaseException, *, undo: bool = False) -> ActionError:
    """Wrap an arbitrary failure in the typed error the callers expect."""
    if isinstance(exc, ActionError):
        return exc
    what = f"{action.meta.title_ru}: отмена не удалась" if undo else action.meta.title_ru
    if isinstance(exc, TimeoutError):
        return ActionTimeout(f"{action.meta.name} timed out: {exc}")
    if isinstance(exc, NotImplementedError):
        return ActionUnavailable(
            f"{action.meta.name} is not implemented on this platform: {exc}",
            user_message=f"«{what}» здесь недоступно.",
        )
    from ayris.utils.admin import ElevationDeclined

    if isinstance(exc, ElevationDeclined):
        return ActionNotConfirmed(
            f"{action.meta.name}: UAC was declined",
            user_message=f"Не выполняю «{what}»: вы отменили запрос UAC.",
        )
    if isinstance(exc, PermissionError):
        return ActionRequiresAdmin(f"{action.meta.name} was denied: {exc}")
    if isinstance(exc, AyrisError):
        return ActionError(
            f"{action.meta.name} failed: {exc.technical}",
            user_message=exc.user_message,
        )
    if isinstance(exc, Exception):
        return ActionError(
            f"{action.meta.name} raised {type(exc).__name__}: {exc}",
            user_message=f"Не удалось выполнить «{what}».",
        )
    # KeyboardInterrupt and SystemExit are not ours to convert into a message.
    raise exc


_PROBLEM_MESSAGES: Final[Mapping[str, str]] = {
    "missing": "не заполнено",
    "extra_forbidden": "лишний параметр",
    "int_parsing": "нужно целое число",
    "int_type": "нужно целое число",
    "float_parsing": "нужно число",
    "float_type": "нужно число",
    "bool_parsing": "нужно да или нет",
    "bool_type": "нужно да или нет",
    "string_type": "нужен текст",
    "string_too_short": "слишком короткое значение",
    "string_too_long": "слишком длинное значение",
    "string_pattern_mismatch": "значение не того вида",
    "enum": "недопустимое значение",
    "literal_error": "недопустимое значение",
    "greater_than": "значение слишком мало",
    "greater_than_equal": "значение слишком мало",
    "less_than": "значение слишком велико",
    "less_than_equal": "значение слишком велико",
    "too_short": "слишком мало элементов",
    "too_long": "слишком много элементов",
    "list_type": "нужен список",
    "dict_type": "нужен словарь",
}


def _problems_of(exc: ValidationError) -> tuple[ParamProblem, ...]:
    """Translate pydantic's report into per-field Russian complaints."""
    problems = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        text = _PROBLEM_MESSAGES.get(error["type"], "значение не подходит")
        limit = _limit_of(error)
        if limit is not None:
            text = f"{text} ({limit})"
        problems.append(ParamProblem(field=location, message=text))
    return tuple(problems)


def _limit_of(error: Mapping[str, Any]) -> str | None:
    """The bound pydantic rejected against, when it named one."""
    context = error.get("ctx")
    if not isinstance(context, dict):
        return None
    for key in ("ge", "le", "gt", "lt", "min_length", "max_length"):
        if key in context:
            return f"{key} {context[key]}"
    expected = context.get("expected")
    return f"допустимо: {expected}" if isinstance(expected, str) else None


def _audit_from_settings() -> bool:
    """Read ``privacy.audit_commands``, defaulting to on when unreadable."""
    from ayris.core.config import get_settings

    try:
        return bool(get_settings().privacy.audit_commands)
    except AyrisError:
        return True


def _audit_params_from_settings() -> bool:
    """Read ``privacy.audit_params``, defaulting to on when unreadable.

    Off keeps the audit row — command, result, admin flags — but blanks the
    parameters, so the journal still proves what ran without storing the values.
    """
    from ayris.core.config import get_settings

    try:
        return bool(get_settings().privacy.audit_params)
    except AyrisError:
        return True


def _confirmation_from_settings(request: ConfirmationRequest) -> ConfirmationVerdict:
    """What to do about a dangerous action when nothing was installed to ask.

    With ``privacy.require_confirmation`` off, the user has said in the settings
    that they do not want to be asked, and that answer is as good as any prompt.
    With it on there is nobody to ask, and the only safe reading of «спросить не
    получилось» is «не делать» — the alternative is a reboot no human agreed to
    because a UI component was not wired up.
    """
    from ayris.core.config import get_settings

    try:
        required = bool(get_settings().privacy.require_confirmation)
    except AyrisError:
        _log.exception("could not read the confirmation setting; requiring confirmation")
        required = True
    if not required:
        return ConfirmationVerdict(confirmed=True, reason="confirmation disabled in settings")
    _log.warning("no confirmation mechanism installed; refusing %s", request.action)
    return ConfirmationVerdict.no(
        "no confirmation mechanism is installed",
        user_message=f"Не могу спросить подтверждение, поэтому не выполняю «{request.title_ru}».",
    )


def _process_is_elevated() -> bool:
    """Whether this process runs with administrator rights.

    Delegates to :mod:`ayris.utils.admin`, which reads the process token once and
    remembers the answer: the elevation flag cannot change while a process lives,
    and this is called on every audit row.
    """
    from ayris.utils.admin import is_elevated

    return is_elevated()
