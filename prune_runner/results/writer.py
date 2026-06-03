from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def unique_path(directory: Path, stem: str, suffix: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate
    index = 1
    while True:
        candidate = directory / f"{stem}_{index:03d}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def resolve_results_path(
    results_dir: Path,
    stem: str,
    *,
    explicit: str | Path | None = None,
    overwrite: bool = True,
) -> Path:
    """Fixed path for live incremental writes (default ``results/{stem}.json``)."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = results_dir.parent / path
        return path.resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{stem}.json"
    if path.exists() and not overwrite:
        return unique_path(results_dir, stem, ".json")
    return path


def flush_results(
    path: Path,
    payload: dict[str, Any],
    *,
    status: str = "running",
    checkpoint: str | None = None,
) -> Path:
    """Atomically write results JSON (safe for tail/watch while training)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload.setdefault("metadata", {})
    payload["metadata"]["results_path"] = str(path)
    payload["metadata"]["saved_at"] = datetime.now(timezone.utc).isoformat()
    payload["metadata"]["status"] = status
    if checkpoint is not None:
        payload["metadata"]["last_checkpoint"] = checkpoint

    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return path


def save_results(
    results_dir: Path,
    stem: str,
    payload: dict[str, Any],
    *,
    path: Path | None = None,
    status: str = "complete",
) -> Path:
    """Final save: use ``path`` if provided, else legacy unique filename."""
    if path is not None:
        return flush_results(path, payload, status=status, checkpoint="complete")
    out = unique_path(results_dir, stem, ".json")
    return flush_results(out, payload, status=status, checkpoint="complete")
