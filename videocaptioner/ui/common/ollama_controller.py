"""App-internal Qt controller for local Ollama lifecycle, live status, and manual toggle.

Uses a single persistent daemon Python thread (never creating/destroying QThreads
on a timer) to avoid PyQt5 5.15 / Python 3.12 QThread C++ destruction races.
"""

from __future__ import annotations

import threading
from typing import Optional
from urllib.parse import urlparse

from PyQt5.QtCore import QObject, Qt, pyqtSignal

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


class OllamaController(QObject):
    """Singleton controller managing local Ollama inside SubGen safely."""

    # (running, busy, status_text, tooltip_text)
    statusChanged = pyqtSignal(bool, bool, str, str)
    # (ok, message) emitted on manual start/stop completion
    actionCompleted = pyqtSignal(bool, str)

    # Internal cross-thread marshaling signals (always delivered on main thread)
    _probeReady = pyqtSignal(dict)
    _actionReady = pyqtSignal(bool, str, bool)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._running = False
        self._busy = False
        self._status_text = "未启动"
        self._tooltip_text = "本地 Ollama 服务"

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._is_shutting_down = False

        self._probeReady.connect(self._on_probed, Qt.QueuedConnection)
        self._actionReady.connect(self._on_action_done, Qt.QueuedConnection)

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
        with self._lock:
            if self._is_shutting_down:
                return
            if self._poll_thread is not None and self._poll_thread.is_alive():
                self._wake_event.set()
                return
            self._stop_event.clear()
            self._wake_event.set()
            self._poll_thread = threading.Thread(
                target=self._poll_loop, name="ollama-status-poller", daemon=True
            )
            self._poll_thread.start()

    def stop_monitoring(self) -> None:
        self._stop_event.set()
        self._wake_event.set()

    def refresh_status(self) -> None:
        self._wake_event.set()

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self._wake_event.wait(timeout=3.0)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            if self._busy or self._is_shutting_down:
                continue
            try:
                info = get_ollama_status(host=_get_configured_ollama_host())
                if not self._stop_event.is_set():
                    self._probeReady.emit(info)
            except Exception:
                pass

    def _emit_status(
        self, running: bool, busy: bool, status_text: str, tooltip_text: str
    ) -> None:
        self._running = running
        self._busy = busy
        self._status_text = status_text
        self._tooltip_text = tooltip_text
        self.statusChanged.emit(running, busy, status_text, tooltip_text)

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
        """Start or stop Ollama asynchronously in a lightweight daemon thread."""
        with self._lock:
            if self._busy or self._is_shutting_down:
                return
            self._busy = True

        host = _get_configured_ollama_host()
        busy_text = "启动中..." if enable else "关闭中..."
        self._emit_status(self._running, True, busy_text, f"正在{busy_text}")

        def _worker():
            if enable:
                ok = ensure_ollama_started(host=host)
                msg = (
                    "Ollama 已启动"
                    if ok
                    else "Ollama 启动失败，请检查本机是否已安装 Ollama"
                )
            else:
                ok = stop_ollama(host=host)
                msg = "Ollama 已关闭并释放显存" if ok else "Ollama 关闭超时"
            if not self._is_shutting_down:
                self._actionReady.emit(ok, msg, notify)

        threading.Thread(
            target=_worker, name="ollama-action", daemon=True
        ).start()

    def _on_action_done(self, ok: bool, msg: str, notify: bool) -> None:
        self._busy = False
        if notify and not self._is_shutting_down:
            self.actionCompleted.emit(ok, msg)
        self.refresh_status()

    def shutdown_sync(self) -> None:
        """Synchronously unload VRAM and stop Ollama on app exit."""
        with self._lock:
            if self._is_shutting_down:
                return
            self._is_shutting_down = True

        self.stop_monitoring()
        stop_ollama(host=_get_configured_ollama_host())


ollama_controller = OllamaController()
