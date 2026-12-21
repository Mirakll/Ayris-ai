"""Каркас мастера первого запуска в стиле Obsidian (frameless-окно).

Мастер — модальный :class:`QDialog` без системной рамки Windows (с собственной
перетаскиваемой шапкой и кнопкой закрытия), компактным индикатором прогресса
вместо переполненной ленты шагов, областью текущего шага и панелью навигации.
Состояние живёт в конфиге (``general.onboarding_last_step`` и
``general.onboarding_completed``).
"""

from __future__ import annotations

import contextlib

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ayris.core.config import ConfigManager
from ayris.gui.theme import ThemeManager
from ayris.utils.logger import get_logger

__all__ = ["OnboardingWizard", "WizardStep"]

_log = get_logger(__name__)


class WizardStep(QWidget):
    """Общий интерфейс шага мастера."""

    completion_changed = Signal()

    key: str = ""
    title: str = ""

    def is_complete(self) -> bool:
        return True

    def validate(self) -> str | None:
        return None

    def apply(self) -> None:
        pass

    def can_skip(self) -> bool:
        return True

    def activate(self) -> None:
        pass

    def deactivate(self) -> None:
        pass

    def teardown(self) -> None:
        pass


class _WizardHeader(QFrame):
    """Перетаскиваемая шапка мастера в стиле Ayris Obsidian."""

    close_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("wizardHeader")
        self._drag_origin: QPoint | None = None

        row = QHBoxLayout(self)
        row.setContentsMargins(20, 14, 14, 12)
        row.setSpacing(10)

        self._brand = QLabel("AYRIS")
        self._brand.setObjectName("wizardBrand")
        self._brand.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        row.addWidget(self._brand)

        dot = QLabel("·")
        dot.setObjectName("wizardHeaderDot")
        dot.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        row.addWidget(dot)

        self._subtitle = QLabel("Быстрая настройка")
        self._subtitle.setObjectName("wizardHeaderSub")
        self._subtitle.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        row.addWidget(self._subtitle)

        row.addStretch(1)

        self._close_btn = QPushButton("✕")
        self._close_btn.setObjectName("wizardCloseBtn")
        self._close_btn.setFixedSize(30, 30)
        self._close_btn.setToolTip("Завершить позже (прогресс сохранится)")
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self.close_clicked.emit)
        row.addWidget(self._close_btn)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            win = self.window()
            handle = win.windowHandle() if win is not None else None
            if handle is not None and handle.startSystemMove():
                event.accept()
                return
            if win is not None:
                self._drag_origin = event.globalPosition().toPoint() - win.frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_origin is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            win = self.window()
            if win is not None:
                win.move(event.globalPosition().toPoint() - self._drag_origin)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_origin = None
        super().mouseReleaseEvent(event)


class _StepRibbon(QFrame):
    """Компактный индикатор прогресса: «Шаг X из N · Название» + полоска."""

    def __init__(self, _theme: ThemeManager, titles: list[str]) -> None:
        super().__init__()
        self.setObjectName("wizardRibbon")
        self._titles = titles
        self._total = max(1, len(titles))

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self._step_counter = QLabel()
        self._step_counter.setObjectName("wizardStepCounter")
        self._step_counter.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self._step_name = QLabel()
        self._step_name.setObjectName("wizardStepName")
        self._step_name.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        top.addWidget(self._step_counter)
        top.addSpacing(8)
        top.addWidget(self._step_name)
        top.addStretch(1)
        col.addLayout(top)

        self._bar = QProgressBar()
        self._bar.setObjectName("wizardProgress")
        self._bar.setTextVisible(False)
        self._bar.setRange(0, self._total)
        self._bar.setFixedHeight(4)
        col.addWidget(self._bar)

    def set_current(self, index: int) -> None:
        clamped = max(0, min(index, len(self._titles) - 1))
        self._step_counter.setText(f"Шаг {clamped + 1} из {self._total}")
        self._step_name.setText(f"· {self._titles[clamped]}")
        self._bar.setValue(clamped + 1)


class OnboardingWizard(QDialog):
    """Модальный мастер первого запуска в стиле Ayris Obsidian."""

    completed = Signal()

    def __init__(
        self,
        theme: ThemeManager,
        config: ConfigManager,
        steps: list[WizardStep],
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if not steps:
            raise ValueError("мастеру нужен хотя бы один шаг")
        self._theme = theme
        self._config = config
        self._steps = steps
        self._index = 0
        self._torn_down = False

        self.setWindowTitle("Первый запуск — Айрис")
        self.setModal(True)
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(780, 560)
        self.resize(820, 600)

        self._build_ui()
        self._connect_steps()
        self._theme.theme_changed.connect(self._apply_chrome_theme)
        self._apply_chrome_theme()
        self.finished.connect(self._on_finished)

        self._navigate(self._resume_index())

    # -- построение интерфейса --------------------------------------------

    def _build_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self._shell = QFrame(self)
        self._shell.setObjectName("wizardShell")
        outer_layout.addWidget(self._shell)

        shell_layout = QVBoxLayout(self._shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)

        self._header = _WizardHeader(self._shell)
        self._header.close_clicked.connect(self._on_finish_later)
        shell_layout.addWidget(self._header)

        body = QVBoxLayout()
        body.setContentsMargins(28, 16, 28, 22)
        body.setSpacing(14)
        shell_layout.addLayout(body, 1)

        self._ribbon = _StepRibbon(self._theme, [step.title for step in self._steps])
        body.addWidget(self._ribbon)

        self._stack = QStackedWidget()
        self._stack.setObjectName("wizardStack")
        for step in self._steps:
            self._stack.addWidget(step)
        body.addWidget(self._stack, 1)

        self._error = QLabel()
        self._error.setObjectName("wizardError")
        self._error.setWordWrap(True)
        self._error.hide()
        body.addWidget(self._error)

        sep = QFrame()
        sep.setObjectName("wizardFooterLine")
        sep.setFixedHeight(1)
        body.addWidget(sep)

        body.addLayout(self._build_nav())

    def _build_nav(self) -> QHBoxLayout:
        nav = QHBoxLayout()
        nav.setContentsMargins(0, 4, 0, 0)
        nav.setSpacing(10)

        self._back_btn = QPushButton("Назад")
        self._back_btn.setObjectName("wizardBtn")
        self._back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._back_btn.clicked.connect(self._on_back)

        self._skip_btn = QPushButton("Пропустить")
        self._skip_btn.setObjectName("wizardBtnGhost")
        self._skip_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._skip_btn.clicked.connect(self._on_skip)

        self._later_btn = QPushButton("Завершить позже")
        self._later_btn.setObjectName("wizardBtn")
        self._later_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._later_btn.clicked.connect(self._on_finish_later)

        self._next_btn = QPushButton("Далее")
        self._next_btn.setObjectName("wizardBtnPrimary")
        self._next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._next_btn.setDefault(True)
        self._next_btn.clicked.connect(self._on_next)

        nav.addWidget(self._back_btn)
        nav.addStretch(1)
        nav.addWidget(self._skip_btn)
        nav.addWidget(self._later_btn)
        nav.addWidget(self._next_btn)
        return nav

    def _apply_chrome_theme(self, _theme: object | None = None) -> None:
        c = self._theme.theme.color
        accent = c("accent")
        on_accent = c("on_accent")
        bg = c("background")
        surface = c("surface")
        border = c("border")
        t1 = c("text_primary")
        t2 = c("text_secondary")
        t3 = c("text_muted")
        err = c("error")
        self._shell.setStyleSheet(
            f"""
            QFrame#wizardShell {{
                background: {bg};
                border: 1px solid {border};
                border-radius: 16px;
            }}
            QFrame#wizardHeader {{
                background: {surface};
                border-top-left-radius: 15px;
                border-top-right-radius: 15px;
                border-bottom: 1px solid {border};
            }}
            QLabel#wizardBrand {{
                color: {t1};
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 2px;
                background: transparent;
            }}
            QLabel#wizardHeaderDot, QLabel#wizardHeaderSub {{
                color: {t3};
                font-size: 12px;
                background: transparent;
            }}
            QPushButton#wizardCloseBtn {{
                background: transparent;
                border: none;
                border-radius: 8px;
                color: {t2};
                font-size: 14px;
            }}
            QPushButton#wizardCloseBtn:hover {{
                background: {err};
                color: #FFFFFF;
            }}
            QLabel#wizardStepCounter {{
                color: {t1};
                font-size: 12px;
                font-weight: 600;
                background: transparent;
            }}
            QLabel#wizardStepName {{
                color: {t2};
                font-size: 12px;
                background: transparent;
            }}
            QProgressBar#wizardProgress {{
                background: {surface};
                border: none;
                border-radius: 2px;
            }}
            QProgressBar#wizardProgress::chunk {{
                background: {accent};
                border-radius: 2px;
            }}
            QFrame#wizardFooterLine {{
                background: {border};
                border: none;
            }}
            QLabel#wizardError {{
                color: {err};
                font-size: 13px;
                background: transparent;
            }}
            QPushButton#wizardBtn {{
                background: {surface};
                color: {t1};
                border: 1px solid {border};
                border-radius: 10px;
                padding: 8px 16px;
                font-size: 13px;
                font-weight: 500;
            }}
            QPushButton#wizardBtn:hover:enabled {{
                border-color: {t2};
            }}
            QPushButton#wizardBtn:disabled {{
                color: {t3};
                border-color: {border};
            }}
            QPushButton#wizardBtnGhost {{
                background: transparent;
                color: {t2};
                border: none;
                border-radius: 10px;
                padding: 8px 12px;
                font-size: 13px;
            }}
            QPushButton#wizardBtnGhost:hover {{
                color: {t1};
            }}
            QPushButton#wizardBtnPrimary {{
                background: {accent};
                color: {on_accent};
                border: 1px solid {accent};
                border-radius: 10px;
                padding: 8px 22px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton#wizardBtnPrimary:hover {{
                background: {c("accent_hover")};
                border-color: {c("accent_hover")};
            }}
            """
        )

    def _connect_steps(self) -> None:
        for step in self._steps:
            step.completion_changed.connect(self._refresh_nav)

    # -- навигация ---------------------------------------------------------

    def _resume_index(self) -> int:
        raw = self._config.settings.general.onboarding_last_step
        return max(0, min(raw, len(self._steps) - 1))

    def _navigate(self, index: int) -> None:
        if not 0 <= index < len(self._steps):
            return
        if index != self._index:
            self._steps[self._index].deactivate()
        self._index = index
        self._stack.setCurrentIndex(index)
        self._ribbon.set_current(index)
        self._error.hide()
        self._steps[index].activate()
        self._refresh_nav()

    def _on_next(self) -> None:
        step = self._steps[self._index]
        problem = step.validate()
        if problem:
            self._show_error(problem)
            return
        try:
            step.apply()
        except Exception:
            _log.exception("шаг %s: apply() упал", step.key)
            self._show_error(
                "Не удалось применить настройки шага. Можно пропустить его и продолжить."
            )
            return
        self._advance()

    def _on_skip(self) -> None:
        self._advance()

    def _advance(self) -> None:
        if self._index >= len(self._steps) - 1:
            self._finish()
            return
        self._persist_step(self._index + 1)
        self._navigate(self._index + 1)

    def _on_back(self) -> None:
        if self._index > 0:
            self._navigate(self._index - 1)

    def _on_finish_later(self) -> None:
        self._persist_step(self._index)
        self.reject()

    def _finish(self) -> None:
        self._config.apply(
            {
                "general.onboarding_completed": True,
                "general.show_onboarding": False,
                "general.onboarding_last_step": len(self._steps),
            }
        )
        self.completed.emit()
        self.accept()

    # -- служебное ---------------------------------------------------------

    def _persist_step(self, index: int) -> None:
        try:
            self._config.apply({"general.onboarding_last_step": index})
        except Exception:
            _log.exception("не удалось сохранить прогресс мастера")

    def _refresh_nav(self) -> None:
        last = self._index >= len(self._steps) - 1
        step = self._steps[self._index]
        self._back_btn.setEnabled(self._index > 0)
        self._skip_btn.setVisible(step.can_skip())
        self._next_btn.setText("Завершить" if last else "Далее")

    def _show_error(self, text: str) -> None:
        self._error.setText(text)
        self._error.show()

    def _on_finished(self, _result: int) -> None:
        self._teardown_all()

    def _teardown_all(self) -> None:
        if self._torn_down:
            return
        self._torn_down = True
        with contextlib.suppress(RuntimeError, TypeError):
            self._theme.theme_changed.disconnect(self._apply_chrome_theme)
        for step in self._steps:
            try:
                step.teardown()
            except Exception:
                _log.exception("шаг %s: teardown() упал", step.key)
