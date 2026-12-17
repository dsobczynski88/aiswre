"""The active run folder.

Held in a ContextVar so two asyncio tasks each see their own folder. Cache
filenames embed that folder's name, which is how a purge tells one run from
another. Nothing is bound until ``start_new_run``.
"""
import uuid
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Optional

from aiswre.core.paths import PROJECT_ROOT

_current_run_dir: ContextVar[Optional[Path]] = ContextVar("current_run_dir", default=None)


def get_current_run_dir() -> Optional[Path]:
    return _current_run_dir.get()


def clear_current_run() -> None:
    """Unbind the run folder. A unit test or a one-off script starts here."""
    _current_run_dir.set(None)


def start_new_run(base_dir: Optional[Path] = None) -> Path:
    """Create ``logs/run-<timestamp>-<id>/`` and bind it to this async context."""
    base = base_dir or (PROJECT_ROOT / "logs")
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = base / f"run-{stamp}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    _current_run_dir.set(run_dir)
    return run_dir
