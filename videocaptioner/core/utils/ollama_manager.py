"""Local Ollama server lifecycle helper for VideoCaptioner."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Optional

import psutil

from videocaptioner.core.utils.logger import setup_logger

logger = setup_logger("ollama_manager")

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def find_ollama_exe() -> Optional[str]:
    """Locate ollama.exe on Windows or PATH."""
    found = shutil.which("ollama")
    if found:
        return found

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        candidate = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)

    user_profile = os.environ.get("USERPROFILE", "")
    if user_profile:
        candidate = Path(user_profile) / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"
        if candidate.is_file():
            return str(candidate)

    return None


def is_ollama_running(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 1.5) -> bool:
    """Return True if Ollama HTTP API is reachable (bypassing system proxy)."""
    try:
        req = urllib.request.Request(f"{host.rstrip('/')}/api/tags")
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_ollama_status(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 1.2) -> dict:
    """Return live status dict: running, loaded model names, and total VRAM in MB."""
    if not is_ollama_running(host, timeout=timeout):
        return {"running": False, "models_loaded": [], "vram_mb": 0}

    models_loaded: list[str] = []
    vram_bytes = 0
    try:
        with _NO_PROXY_OPENER.open(f"{host.rstrip('/')}/api/ps", timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for item in payload.get("models") or []:
            name = item.get("name") or item.get("model")
            if name:
                models_loaded.append(name)
            vram_bytes += int(item.get("size_vram") or 0)
    except Exception:
        pass

    return {
        "running": True,
        "models_loaded": models_loaded,
        "vram_mb": int(round(vram_bytes / (1024 * 1024))) if vram_bytes else 0,
    }


def ensure_ollama_started(
    host: str = DEFAULT_OLLAMA_HOST,
    wait_seconds: float = 20.0,
) -> bool:
    """Ensure local `ollama serve` is running and ready."""
    if is_ollama_running(host):
        return True

    ollama_exe = find_ollama_exe()
    if not ollama_exe:
        logger.warning("ollama.exe not found; skipping auto-start")
        return False

    env = os.environ.copy()
    env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
    env.setdefault("OLLAMA_KEEP_ALIVE", "5m")
    if os.name == "nt" and not env.get("OLLAMA_MODELS"):
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                val, _ = winreg.QueryValueEx(key, "OLLAMA_MODELS")
                if val:
                    env["OLLAMA_MODELS"] = str(val)
        except Exception:
            pass
    env["NO_PROXY"] = "127.0.0.1,localhost,::1"
    env["no_proxy"] = "127.0.0.1,localhost,::1"

    creationflags = 0
    if os.name == "nt":
        creationflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )

    try:
        logger.info("Starting local Ollama server: %s serve", ollama_exe)
        subprocess.Popen(
            [ollama_exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            env=env,
            creationflags=creationflags,
        )
    except Exception as exc:
        logger.error("Failed to launch ollama serve: %s", exc)
        return False

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if is_ollama_running(host, timeout=1.0):
            logger.info("Local Ollama server is ready at %s", host)
            return True
        time.sleep(0.35)

    logger.warning("Timed out waiting for Ollama server at %s", host)
    return False


def unload_all_models(host: str = DEFAULT_OLLAMA_HOST) -> None:
    """Ask Ollama to unload every loaded model from GPU VRAM immediately."""
    try:
        with _NO_PROXY_OPENER.open(f"{host.rstrip('/')}/api/ps", timeout=2.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models") or []
    except Exception:
        return

    for item in models:
        model_name = item.get("name") or item.get("model")
        if not model_name:
            continue
        try:
            body = json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(
                f"{host.rstrip('/')}/api/generate",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _NO_PROXY_OPENER.open(req, timeout=5.0):
                pass
            logger.info("Unloaded Ollama model from VRAM: %s", model_name)
        except Exception as exc:
            logger.debug("Ignoring unload error for %s: %s", model_name, exc)


def stop_ollama(host: str = DEFAULT_OLLAMA_HOST, timeout: float = 5.0) -> bool:
    """Unload models and cleanly terminate all local Ollama server/runner processes."""
    if is_ollama_running(host, timeout=1.0):
        unload_all_models(host)

    target_procs: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = (proc.info.get("name") or "").lower()
            if name in {"ollama.exe", "ollama", "ollama app.exe"} or name.startswith(
                "ollama_llama_server"
            ):
                target_procs.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not target_procs:
        return True

    for proc in target_procs:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(target_procs, timeout=timeout)
    for proc in alive:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if alive:
        psutil.wait_procs(alive, timeout=2.0)

    stopped = not is_ollama_running(host, timeout=0.8)
    logger.info("Ollama shutdown complete (stopped=%s)", stopped)
    return stopped
