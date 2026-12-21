"""Шаг «Тема»: кликабельные карточки с превью палитры и мгновенным применением."""

from __future__ import annotations

import contextlib

from PySide6.QtCore import Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from ayris.core.config import ConfigManager
from ayris.gui.theme import ThemeManager
from ayris.onboarding.wizard import WizardStep

__all__ = ["ThemeStep"]


class _ThemeCard(QFrame):
    """Кликабельная карточка выбора темы с цветными образцами палитры."""

    def __init__(
        self,
        radio: QRadioButton,
        swatches: tuple[str, str, str],
        title: str,
        desc: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("themeCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._radio = radio

        col = QVBoxLayout(self)
        col.setContentsMargins(16, 14, 16, 14)
        col.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(radio)
        title_lbl = QLabel(title)
        title_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        top.addWidget(title_lbl, 1)
        self.title_label = title_lbl
        col.addLayout(top)

        swatch_row = QHBoxLayout()
        swatch_row.setSpacing(6)
        for hex_color in swatches:
            box = QFrame()
            box.setFixedHeight(22)
            box.setStyleSheet(
                f"background: {hex_color}; border-radius: 6px; "
                "border: 1px solid rgba(128,128,128,0.28);"
            )
            swatch_row.addWidget(box, 1)
        col.addLayout(swatch_row)

        desc_lbl = QLabel(desc)
        desc_lbl.setWordWrap(True)
        desc_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        self.desc_label = desc_lbl
        col.addWidget(desc_lbl)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._radio.setChecked(True)
            event.accept()
            return
        super().mousePressEvent(event)


class ThemeStep(WizardStep):
    """Выбор темы оформления с наглядными карточками и живым предпросмотром."""

    _OPTIONS: tuple[tuple[str, str, str, tuple[str, str, str]], ...] = (
        (
            "dark_purple",
            "Тёмная (фиолетовая)",
            "Глубокий фиолетовый фон с мягким неоновым акцентом.",
            ("#16131F", "#29223C", "#9B6DFF"),
        ),
        (
            "dark",
            "Тёмная (чёрно-белая)",
            "Строгий графитово-чёрный монохром и чистый белый контраст.",
            ("#0A0A0C", "#1E1E22", "#FFFFFF"),
        ),
        (
            "light",
            "Светлая",
            "Светлое оформление для дневной работы.",
            ("#F5F6FA", "#E4E6EE", "#5B4CE6"),
        ),
        (
            "system",
            "Как в системе",
            "Автоматически подстраивается под тему Windows.",
            ("#0E0E11", "#71717A", "#FAFAFA"),
        ),
    )

    def __init__(
        self,
        theme: ThemeManager,
        config: ConfigManager,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key = "theme"
        self.title = "Тема"
        self._theme = theme
        self._config = config
        self._applied = False
        self._buttons: dict[str, QRadioButton] = {}
        self._cards: dict[str, _ThemeCard] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(14)

        self._heading = QLabel("Выберите оформление")
        self._heading.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(self._heading)

        self._sub = QLabel(
            "Результат виден сразу — и в мастере, и в главном окне. "
            "Поменять можно в любой момент в настройках."
        )
        self._sub.setWordWrap(True)
        self._sub.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(self._sub)

        grid = QGridLayout()
        grid.setSpacing(12)
        group = QButtonGroup(self)
        current = self._config.settings.general.theme

        for idx, (value, title, desc, swatches) in enumerate(self._OPTIONS):
            radio = QRadioButton()
            radio.setCursor(Qt.CursorShape.PointingHandCursor)
            radio.setChecked(value == current)
            group.addButton(radio)
            self._buttons[value] = radio

            card = _ThemeCard(radio, swatches, title, desc, parent=self)
            self._cards[value] = card
            grid.addWidget(card, idx // 2, idx % 2)

        layout.addLayout(grid)
        layout.addStretch(1)

        for value, button in self._buttons.items():
            button.toggled.connect(
                lambda checked, v=value: self._on_toggled(v) if checked else None
            )

        self._theme.theme_changed.connect(self._apply_card_styles)
        self._apply_card_styles()

    def _on_toggled(self, value: str) -> None:
        self._set_live_mode(value)
        self._apply_card_styles()

    def _selected(self) -> str:
        for value, button in self._buttons.items():
            if button.isChecked():
                return value
        return "dark_purple"

    def _set_live_mode(self, value: str) -> None:
        if value in ("dark", "light", "system", "dark_purple"):
            self._theme.set_mode(value)
        else:
            self._theme.set_mode("dark_purple")

    def _apply_card_styles(self, _theme: object | None = None) -> None:
        c = self._theme.theme.color
        self._heading.setStyleSheet(
            f"color: {c('text_primary')}; font-size: 20px; font-weight: 700; "
            "background: transparent;"
        )
        self._sub.setStyleSheet(
            f"color: {c('text_secondary')}; font-size: 13px; background: transparent;"
        )
        for value, card in self._cards.items():
            selected = self._buttons[value].isChecked()
            border_color = c("accent") if selected else c("border")
            bg = c("surface_highlight") if selected else c("surface")
            width = 2 if selected else 1
            card.setStyleSheet(
                f"QFrame#themeCard {{ background: {bg};"
                f" border: {width}px solid {border_color}; border-radius: 12px; }}"
            )
            card.title_label.setStyleSheet(
                f"color: {c('text_primary')}; font-size: 13px; font-weight: 600; "
                "background: transparent;"
            )
            card.desc_label.setStyleSheet(
                f"color: {c('text_secondary')}; font-size: 12px; background: transparent;"
            )

    def activate(self) -> None:
        self._applied = False
        self._apply_card_styles()

    def apply(self) -> None:
        self._applied = True
        self._config.apply({"general.theme": self._selected()})

    def deactivate(self) -> None:
        if not self._applied:
            self._set_live_mode(self._config.settings.general.theme)

    def teardown(self) -> None:
        with contextlib.suppress(RuntimeError, TypeError):
            self._theme.theme_changed.disconnect(self._apply_card_styles)
