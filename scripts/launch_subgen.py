"""Windowless entry point for SubGen (all Ollama lifecycle is managed inside the app)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Ensure stdout/stderr are valid under pythonw.exe
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

from videocaptioner.ui.main import main  # noqa: E402

if __name__ == "__main__":
    main()
