"""Fluent UI widgets for live Ollama status display and manual start/stop switch."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFrame, QHBoxLayout, QLabel
from qfluentwidgets import BodyLabel, SettingCard, SwitchButton, isDarkTheme
from qfluentwidgets import FluentIcon as FIF

from videocaptioner.ui.common.ollama_controller import ollama_controller


def _dot_stylesheet(running: bool, busy: bool) -> str:
    if busy:
        color = "#F5A623"  # amber: starting / stopping
    elif running:
        color = "#28F08B"  # green: running
    else:
        color = "#7A7A7A"  # gray: stopped
    return (
        f"background-color: {color};"
        "border-radius: 5px;"
        "min-width: 10px; max-width: 10px;"
        "min-height: 10px; max-height: 10px;"
    )


class OllamaStatusBarWidget(QFrame):
    """Compact pill widget showing live Ollama status + manual toggle switch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("OllamaStatusBarWidget")
        self.setFixedHeight(34)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 2, 10, 2)
        layout.setSpacing(8)

        self.dot = QLabel(self)
        self.dot.setFixedSize(10, 10)

        self.label = BodyLabel("Ollama · 检测中...", self)

        self.switch = SwitchButton(self)
        self.switch.setOnText("")
        self.switch.setOffText("")
        self.switch.checkedChanged.connect(self._on_switch_toggled)

        layout.addWidget(self.dot, 0, Qt.AlignVCenter)
        layout.addWidget(self.label, 0, Qt.AlignVCenter)
        layout.addWidget(self.switch, 0, Qt.AlignVCenter)

        self._apply_theme_style()
        ollama_controller.statusChanged.connect(self._apply_status)
        self._apply_status(
            ollama_controller.is_running,
            ollama_controller.is_busy,
            ollama_controller.status_text,
            ollama_controller.tooltip_text,
        )

    def _apply_theme_style(self) -> None:
        if isDarkTheme():
            self.setStyleSheet(
                """
                QFrame#OllamaStatusBarWidget {
                    background-color: rgba(255, 255, 255, 0.06);
                    border: 1px solid rgba(255, 255, 255, 0.12);
                    border-radius: 17px;
                }
                """
            )
            self.label.setStyleSheet(
                "font-size: 12px; color: rgba(255, 255, 255, 0.92); background: transparent; border: none;"
            )
        else:
            self.setStyleSheet(
                """
                QFrame#OllamaStatusBarWidget {
                    background-color: rgba(0, 0, 0, 0.04);
                    border: 1px solid rgba(0, 0, 0, 0.10);
                    border-radius: 17px;
                }
                """
            )
            self.label.setStyleSheet(
                "font-size: 12px; color: rgba(0, 0, 0, 0.88); background: transparent; border: none;"
            )

    def _apply_status(
        self, running: bool, busy: bool, status_text: str, tooltip_text: str
    ) -> None:
        self._apply_theme_style()
        self.dot.setStyleSheet(_dot_stylesheet(running, busy))
        self.label.setText(f"Ollama · {status_text}")
        self.setToolTip(tooltip_text)

        self.switch.blockSignals(True)
        self.switch.setChecked(running)
        self.switch.setEnabled(not busy)
        self.switch.blockSignals(False)

    def _on_switch_toggled(self, checked: bool) -> None:
        ollama_controller.set_enabled(checked, notify=True)


class OllamaServiceSettingCard(SettingCard):
    """Settings card for Ollama service status + manual start/stop switch."""

    def __init__(self, parent=None):
        super().__init__(
            FIF.POWER_BUTTON,
            "本地 Ollama 服务",
            "检测中...",
            parent,
        )
        self.switchButton = SwitchButton(self)
        self.switchButton.setOnText("运行中")
        self.switchButton.setOffText("已停止")
        self.switchButton.checkedChanged.connect(self._on_switch_toggled)

        self.hBoxLayout.addWidget(self.switchButton, 0, Qt.AlignRight)
        self.hBoxLayout.addSpacing(16)

        ollama_controller.statusChanged.connect(self._apply_status)
        self._apply_status(
            ollama_controller.is_running,
            ollama_controller.is_busy,
            ollama_controller.status_text,
            ollama_controller.tooltip_text,
        )

    def _apply_status(
        self, running: bool, busy: bool, status_text: str, tooltip_text: str
    ) -> None:
        self.setContent(f"状态：{status_text}（应用启动自动拉起，退出自动释放显存并关闭）")
        self.setToolTip(tooltip_text)

        self.switchButton.blockSignals(True)
        self.switchButton.setChecked(running)
        self.switchButton.setEnabled(not busy)
        self.switchButton.blockSignals(False)

    def _on_switch_toggled(self, checked: bool) -> None:
        ollama_controller.set_enabled(checked, notify=True)
