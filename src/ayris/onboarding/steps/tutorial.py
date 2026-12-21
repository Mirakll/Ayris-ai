"""Шаг «Проба»: интерактивная тренировка на трёх настоящих командах.

Мастер проверяет нормализованную фразу, команду и результат её исполнения
в одном запросе пайплайна. Пробу можно запустить голосом или текстом.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ayris.core.events import EventBus, PipelineRequestFinished, TranscriptReady
from ayris.core.models import ExecutionResult, utc_now
from ayris.gui.theme import ThemeManager
from ayris.nlu.normalize import normalize_text
from ayris.onboarding.steps._common import caption, heading
from ayris.onboarding.wizard import WizardStep
from ayris.utils.logger import get_logger

__all__ = ["TutorialStep", "TutorialTask"]

_log = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class TutorialTask:
    """Одна проба: что сказать и что при этом произойдёт."""

    phrase: str
    hint: str
    action: str = ""
    command: str = ""


#: Три пробы поверх команд из ``resources/examples``. Формулировки совпадают с
#: голосовыми триггерами примеров, чтобы проба реально запускала команду.
DEFAULT_TASKS: tuple[TutorialTask, ...] = (
    TutorialTask(
        "Айрис, открой браузер",
        "Откроется браузер на стартовой странице.",
        "OpenURL",
        "Открой браузер",
    ),
    TutorialTask("Айрис, громкость 50", "Громкость системы станет 50 %.", "SetVolume", "Громкость"),
    TutorialTask(
        "Айрис, поставь таймер 5 минут",
        "Запустится таймер на пять минут.",
        "SetTimer",
        "Таймер на 5 минут",
    ),
)


class _PipelineRelay(QObject):
    """Переносит события пайплайна с рабочего потока на поток GUI."""

    finished = Signal(object)
    transcript = Signal(object)


class TutorialStep(WizardStep):
    """Интерактивная проба: произнести три команды и увидеть, что они работают."""

    def __init__(
        self,
        theme: ThemeManager,
        bus: EventBus | None,
        submit_text: Callable[[str], None] | None,
        *,
        submit_probe: Callable[[str, str], None] | None = None,
        command_name: Callable[[int], str] | None = None,
        tasks: tuple[TutorialTask, ...] = DEFAULT_TASKS,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key = "tutorial"
        self.title = "Проба"
        self._bus = bus
        self._submit_text = submit_text
        self._submit_probe = submit_probe
        self._command_name = command_name
        self._text_request: str | None = None
        self._voice_request = ""
        self._since = utc_now()
        self._tasks = tasks
        self._index = 0
        self._done = [False] * len(tasks)
        self._unsubs: list[Callable[[], None]] = []

        layout = QVBoxLayout(self)
        layout.setSpacing(theme.metric("spacing_lg"))
        layout.addWidget(heading("Проба"))
        layout.addWidget(
            caption(
                "Произнесите фразу вслух после слова активации. Проба засчитается, "
                "когда команда действительно сработает."
            )
        )

        self._progress = QLabel("")
        self._progress.setProperty("role", "muted")
        layout.addWidget(self._progress)

        self._phrase = QLabel("")
        self._phrase.setProperty("role", "h2")
        self._phrase.setWordWrap(True)
        layout.addWidget(self._phrase)

        self._hint = QLabel("")
        self._hint.setProperty("role", "secondary")
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)

        self._recognised = QLabel("")
        self._recognised.setProperty("role", "muted")
        self._recognised.setWordWrap(True)
        layout.addWidget(self._recognised)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        layout.addWidget(self._status)

        row = QHBoxLayout()
        self._check_button = QPushButton("Проверить текстом")
        self._check_button.clicked.connect(self._check_by_text)
        self._check_button.setVisible(submit_text is not None or submit_probe is not None)
        row.addWidget(self._check_button)
        row.addStretch(1)
        self._repeat_button = QPushButton("Повторить")
        self._repeat_button.clicked.connect(self._repeat)
        row.addWidget(self._repeat_button)
        self._skip_button = QPushButton("Пропустить пробу")
        self._skip_button.clicked.connect(self._skip_task)
        row.addWidget(self._skip_button)
        layout.addLayout(row)
        layout.addStretch(1)

        self._relay = _PipelineRelay(self)
        self._relay.finished.connect(self._on_finished)
        self._relay.transcript.connect(self._on_transcript)

        self._show_task()

    # -- показ пробы -------------------------------------------------------

    def _show_task(self) -> None:
        self._reset_attempt()
        total = len(self._tasks)
        if self._index >= total:
            self._progress.setText(f"Выполнено проб: {sum(self._done)} из {total}")
            self._phrase.setText("Пробы завершены")
            self._hint.setText("")
            self._recognised.setText("")
            self._status.setText("")
            self._repeat_button.setEnabled(False)
            self._skip_button.setEnabled(False)
            self._check_button.setEnabled(False)
            self.completion_changed.emit()
            return
        task = self._tasks[self._index]
        self._progress.setText(f"Проба {self._index + 1} из {total}")
        self._phrase.setText(f"«{task.phrase}»")
        self._hint.setText(task.hint)
        self._recognised.setText("")
        self._status.setText("Слушаю…" if self._bus is not None else "Скажите фразу вслух.")
        self._repeat_button.setEnabled(True)
        self._skip_button.setEnabled(True)
        self._check_button.setEnabled(
            self._submit_text is not None or self._submit_probe is not None
        )

    def _reset_attempt(self) -> None:
        self._since = utc_now()
        self._text_request = None
        self._voice_request = ""

    def _advance(self) -> None:
        self._index += 1
        self._show_task()

    def _repeat(self) -> None:
        self._reset_attempt()
        self._recognised.setText("")
        self._status.setText("Слушаю…" if self._bus is not None else "Скажите фразу вслух.")

    def _skip_task(self) -> None:
        self._advance()

    def _check_by_text(self) -> None:
        if self._index >= len(self._tasks):
            return
        self._reset_attempt()
        phrase = self._tasks[self._index].phrase
        self._status.setText("Проверяю…")
        try:
            if self._submit_probe is not None:
                self._text_request = str(uuid4())
                self._submit_probe(phrase, self._text_request)
            elif self._submit_text is not None:
                self._submit_text(phrase)
        except Exception as exc:
            self._reset_attempt()
            _log.exception("не удалось прогнать пробу текстом")
            self._status.setText(f"Не удалось проверить: {exc}")

    # -- события пайплайна -------------------------------------------------

    def _on_finished(self, event: PipelineRequestFinished) -> None:
        request = event.scope.session_id
        expected = (
            self._text_request == request if event.from_text else self._voice_request == request
        )
        if not self._unsubs or not request or not expected or self._index >= len(self._tasks):
            return
        task = self._tasks[self._index]
        if normalize_text(event.text) != normalize_text(task.phrase):
            return
        action_matches = not task.action or event.action == task.action
        if event.command_id is not None:
            action_matches = (
                self._command_name is not None
                and self._command_name(event.command_id) == task.command
                and task.action in event.executed_actions
            )
        if (
            event.result is not ExecutionResult.OK
            or event.action_result is not ExecutionResult.OK
            or not action_matches
        ):
            self._status.setText("Команда не выполнена. Повторите пробу.")
            return
        self._done[self._index] = True
        self._advance()
        self._status.setText("Предыдущая команда выполнена.")

    def _on_transcript(self, event: TranscriptReady) -> None:
        if self._unsubs and event.is_final and event.text and event.at >= self._since:
            self._voice_request = event.scope.session_id
            self._recognised.setText(f"Распознано: {event.text}")

    # -- контракт шага -----------------------------------------------------

    def is_complete(self) -> bool:
        return all(self._done)

    def activate(self) -> None:
        if self._bus is not None and not self._unsubs:
            self._reset_attempt()
            self._unsubs = [
                self._bus.subscribe(PipelineRequestFinished, self._relay.finished.emit),
                self._bus.subscribe(TranscriptReady, self._relay.transcript.emit),
            ]

    def deactivate(self) -> None:
        self._unsubscribe()

    def teardown(self) -> None:
        self._unsubscribe()

    def _unsubscribe(self) -> None:
        for unsub in self._unsubs:
            try:
                unsub()
            except Exception:
                _log.exception("не удалось отписаться от событий пайплайна")
        self._unsubs = []
