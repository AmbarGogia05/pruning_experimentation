from __future__ import annotations

import json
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


def save_results(results_dir: Path, stem: str, payload: dict[str, Any]) -> Path:
    path = unique_path(results_dir, stem, ".json")
    payload.setdefault("metadata", {})
    payload["metadata"]["results_path"] = str(path)
    payload["metadata"]["saved_at"] = datetime.now(timezone.utc).isoformat()
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path


def save_checkpoint(checkpoints_dir: Path, stage: str, stem: str, state: dict[str, Any]) -> Path:
    stage_dir = checkpoints_dir / stage
    return unique_path(stage_dir, stem, ".pt")
