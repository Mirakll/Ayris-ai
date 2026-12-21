"""An explicit, persistent grant for recoverable file operations."""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QVBoxLayout, QWidget

from ayris.core.config import ConfigManager
from ayris.gui.theme import ThemeManager
from ayris.onboarding.steps._common import caption, heading
from ayris.onboarding.wizard import WizardStep

__all__ = ["PermissionsStep"]


class PermissionsStep(WizardStep):
    """Let the user grant and later revoke consent without weakening the sandbox."""

    def __init__(
        self, theme: ThemeManager, config: ConfigManager, *, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.key = "permissions"
        self.title = "Доступ"
        self._config = config
        layout = QVBoxLayout(self)
        layout.setSpacing(theme.metric("spacing_lg"))
        layout.addWidget(heading("Разрешение для файлов"))
        layout.addWidget(
            caption("Выберите, какие действия Айрис сможет выполнять без повторного вопроса.")
        )
        self._consent = QCheckBox("Перемещать файлы и отправлять в корзину без подтверждения")
        self._consent.setObjectName("safeFileConsent")
        self._consent.setChecked(config.settings.actions.files.allow_safe_without_confirmation)
        layout.addWidget(self._consent)
        layout.addWidget(
            caption(
                "Разрешение действует только внутри выбранных папок. Замена существующего "
                "файла и удаление навсегда по-прежнему требуют подтверждения."
            )
        )
        folders = config.settings.actions.files.allowed_dirs
        layout.addWidget(
            caption("Доступные папки: " + (", ".join(folders) if folders else "не выбраны"))
        )
        layout.addWidget(
            caption(
                "Изменить папки или отозвать разрешение можно в «ИИ → Папки для файловых действий»."
            )
        )
        layout.addStretch(1)

    def apply(self) -> None:
        self._config.apply(
            {"actions.files.allow_safe_without_confirmation": self._consent.isChecked()}
        )
