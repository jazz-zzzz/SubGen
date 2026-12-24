"""App-internal Qt controller for local Ollama lifecycle, live status, and manual toggle."""

from __future__ import annotations

import threading
from typing import Optional
from urllib.parse import urlparse

from PyQt5.QtCore import QObject, QThread, QTimer, pyqtSignal

from videocaptioner.core.utils.ollama_manager import (
    DEFAULT_OLLAMA_HOST,
    ensure_ollama_started,
    get_ollama_status,
    stop_ollama,
)
from videocaptioner.ui.common.config import cfg


def _get_configured_ollama_host() -> str:
    raw = (cfg.ollama_api_base.value or "").strip()
    if not raw:
        return DEFAULT_OLLAMA_HOST
    parsed = urlparse(raw)
    if parsed.scheme and parsed.netloc:
        host = parsed.hostname or "127.0.0.1"
        if host == "localhost":
            host = "127.0.0.1"
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{host}{port}"
    return DEFAULT_OLLAMA_HOST


class _OllamaActionWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, action: str, host: str, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.action = action
        self.host = host

    def run(self):
        if self.action == "start":
            ok = ensure_ollama_started(host=self.host)
            self.completed.emit(ok, "Ollama 已启动" if ok else "Ollama 启动失败，请检查本机是否已安装 Ollama")
        else:
            ok = stop_ollama(host=self.host)
            self.completed.emit(ok, "Ollama 已关闭并释放显存" if ok else "Ollama 关闭超时")


class _OllamaProbeWorker(QThread):
    probed = pyqtSignal(dict)

    def __init__(self, host: str, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.host = host

    def run(self):
        self.probed.emit(get_ollama_status(host=self.host))


class OllamaController(QObject):
    """Singleton controller managing Ollama inside SubGen."""

    # (running, busy, status_text, tooltip_text)
    statusChanged = pyqtSignal(bool, bool, str, str)
    # (ok, message) emitted on manual start/stop completion
    actionCompleted = pyqtSignal(bool, str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._running = False
        self._busy = False
        self._status_text = "未启动"
        self._tooltip_text = "本地 Ollama 服务"
        self._action_worker: Optional[_OllamaActionWorker] = None
        self._probe_worker: Optional[_OllamaProbeWorker] = None
        self._shutdown_lock = threading.Lock()
        self._is_shutting_down = False

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(3000)
        self._poll_timer.timeout.connect(self.refresh_status)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_busy(self) -> bool:
        return self._busy

    @property
    def status_text(self) -> str:
        return self._status_text

    @property
    def tooltip_text(self) -> str:
        return self._tooltip_text

    def start_monitoring(self) -> None:
        if not self._poll_timer.isActive():
            self._poll_timer.start()
        self.refresh_status()

    def stop_monitoring(self) -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()

    def _emit_status(
        self, running: bool, busy: bool, status_text: str, tooltip_text: str
    ) -> None:
        self._running = running
        self._busy = busy
        self._status_text = status_text
        self._tooltip_text = tooltip_text
        self.statusChanged.emit(running, busy, status_text, tooltip_text)

    @staticmethod
    def _is_thread_running(worker: Optional[QThread]) -> bool:
        if worker is None:
            return False
        try:
            return worker.isRunning()
        except RuntimeError:
            return False

    @staticmethod
    def _wait_thread(worker: Optional[QThread], timeout_ms: int) -> None:
        if worker is None:
            return
        try:
            if worker.isRunning():
                worker.wait(timeout_ms)
        except RuntimeError:
            pass

    def refresh_status(self) -> None:
        if self._busy or self._is_shutting_down:
            return
        if self._is_thread_running(self._probe_worker):
            return

        worker = _OllamaProbeWorker(_get_configured_ollama_host(), self)

        def _cleanup():
            if self._probe_worker is worker:
                self._probe_worker = None
            worker.deleteLater()

        worker.probed.connect(self._on_probed)
        worker.finished.connect(_cleanup)
        self._probe_worker = worker
        worker.start()

    def _on_probed(self, info: dict) -> None:
        if self._busy or self._is_shutting_down:
            return
        running = bool(info.get("running"))
        models = info.get("models_loaded") or []
        vram_mb = int(info.get("vram_mb") or 0)
        host = _get_configured_ollama_host()

        if running:
            if vram_mb >= 1024:
                text = f"运行中 · {vram_mb / 1024:.1f} GB"
            elif vram_mb > 0:
                text = f"运行中 · {vram_mb} MB"
            else:
                text = "运行中 · 待命"
            model_desc = ", ".join(models) if models else "未加载模型到显存"
            tooltip = f"Ollama 服务运行中 ({host})\n显存模型：{model_desc}"
        else:
            text = "已停止"
            tooltip = f"Ollama 服务未运行 ({host})\n打开开关即可手动启动"

        self._emit_status(running, False, text, tooltip)

    def set_enabled(self, enable: bool, notify: bool = True) -> None:
        """Start or stop Ollama asynchronously without freezing UI."""
        if self._busy or self._is_shutting_down:
            return

        host = _get_configured_ollama_host()
        action = "start" if enable else "stop"
        busy_text = "启动中..." if enable else "关闭中..."
        self._emit_status(self._running, True, busy_text, f"正在{busy_text}")

        worker = _OllamaActionWorker(action, host, self)

        def _done(ok: bool, msg: str):
            self._busy = False
            if self._action_worker is worker:
                self._action_worker = None
            if notify:
                self.actionCompleted.emit(ok, msg)
            self.refresh_status()

        def _cleanup():
            if self._action_worker is worker:
                self._action_worker = None
            worker.deleteLater()

        worker.completed.connect(_done)
        worker.finished.connect(_cleanup)
        self._action_worker = worker
        worker.start()

    def shutdown_sync(self) -> None:
        """Synchronously unload VRAM and stop Ollama on app exit."""
        with self._shutdown_lock:
            if self._is_shutting_down:
                return
            self._is_shutting_down = True

        self.stop_monitoring()
        self._wait_thread(self._action_worker, 4000)
        self._wait_thread(self._probe_worker, 1500)

        stop_ollama(host=_get_configured_ollama_host())


ollama_controller = OllamaController()
