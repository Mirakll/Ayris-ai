"""Шаг «Приветствие»: чистая сфера, понятный обзор настройки без воды."""

from __future__ import annotations

import contextlib

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ayris.gui.theme import ThemeManager
from ayris.gui.widgets.sphere import PainterSphereWidget, SphereState
from ayris.onboarding.wizard import WizardStep

__all__ = ["WelcomeStep"]


class WelcomeStep(WizardStep):
    """Первый экран мастера: приветствие и короткий план настройки."""

    def __init__(self, theme: ThemeManager, *, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.key = "welcome"
        self.title = "Приветствие"
        self._theme = theme
        self._cards: list[QFrame] = []
        self._card_titles: list[QLabel] = []
        self._card_descs: list[QLabel] = []

        self._sphere = PainterSphereWidget(theme, point_count=520, parent=self)
        self._sphere.setFixedSize(190, 190)
        self._sphere.setStyleSheet("background: transparent;")
        self._sphere.set_animations_enabled(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(12)
        layout.addStretch(1)
        layout.addWidget(self._sphere, 0, Qt.AlignmentFlag.AlignHCenter)

        self._wordmark = QLabel("Добро пожаловать в Айрис")
        self._wordmark.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._wordmark.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(self._wordmark)

        self._intro = QLabel(
            "Голосовой помощник на вашем ПК. За минуту настроим главное — "
            "любой шаг можно пропустить."
        )
        self._intro.setWordWrap(True)
        self._intro.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self._intro.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(self._intro)

        layout.addSpacing(8)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(12)
        items = (
            ("Оформление и режим", "Фиолетовая или строгая чёрно-белая тема, офлайн или облако."),
            ("Микрофон и звук", "Выбор микрофона и быстрая проверка уровня речи."),
            ("Модели и ИИ", "Готовые офлайн-модели или своя нейросеть (локальная — без ключа)."),
        )
        for title_text, desc_text in items:
            card = QFrame(self)
            card.setObjectName("welcomeCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(14, 12, 14, 12)
            c_lay.setSpacing(4)
            lbl_t = QLabel(title_text)
            lbl_t.setWordWrap(True)
            lbl_t.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
            lbl_d = QLabel(desc_text)
            lbl_d.setWordWrap(True)
            lbl_d.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
            c_lay.addWidget(lbl_t)
            c_lay.addWidget(lbl_d)
            cards_row.addWidget(card, 1)
            self._cards.append(card)
            self._card_titles.append(lbl_t)
            self._card_descs.append(lbl_d)

        layout.addLayout(cards_row)
        layout.addStretch(1)

        self._theme.theme_changed.connect(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self, _theme: object | None = None) -> None:
        c = self._theme.theme.color
        self._wordmark.setStyleSheet(
            f"color: {c('text_primary')}; font-size: 24px; font-weight: 700; "
            "background: transparent;"
        )
        self._intro.setStyleSheet(
            f"color: {c('text_secondary')}; font-size: 13px; background: transparent;"
        )
        for card in self._cards:
            card.setStyleSheet(
                f"QFrame#welcomeCard {{ background: {c('surface')};"
                f" border: 1px solid {c('border')}; border-radius: 12px; }}"
            )
        for lbl_t in self._card_titles:
            lbl_t.setStyleSheet(
                f"color: {c('text_primary')}; font-size: 13px; font-weight: 600; "
                "background: transparent;"
            )
        for lbl_d in self._card_descs:
            lbl_d.setStyleSheet(
                f"color: {c('text_secondary')}; font-size: 12px; background: transparent;"
            )

    def can_skip(self) -> bool:
        return False

    def activate(self) -> None:
        self._sphere.set_animations_enabled(True)
        self._sphere.set_state(SphereState.LISTENING)

    def deactivate(self) -> None:
        self._sphere.set_animations_enabled(False)

    def teardown(self) -> None:
        self._sphere.set_animations_enabled(False)
        with contextlib.suppress(RuntimeError, TypeError):
            self._theme.theme_changed.disconnect(self._apply_theme)
