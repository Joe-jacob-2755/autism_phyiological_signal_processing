"""Auto-numbered run folder management."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from threading import Lock

_counter_lock = Lock()
_last_timestamp: str | None = None
_last_counter = 0


def new_run_id() -> str:
    """Return a new run id formatted as RUN-YYYYMMDD-HHMMSS-NNNN.

    If multiple runs are minted in the same second, the suffix increments so
    ids remain unique within the process.
    """
    global _last_timestamp, _last_counter
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    with _counter_lock:
        if ts == _last_timestamp:
            _last_counter += 1
        else:
            _last_timestamp = ts
            _last_counter = 1
        suffix = _last_counter
    return f"RUN-{ts}-{suffix:04d}"


def run_folder(root: Path, run_id: str) -> Path:
    folder = Path(root) / run_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder
