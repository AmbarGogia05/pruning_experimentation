from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_results(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def stem_from_results(data: dict[str, Any], path: Path) -> str:
    return str(data.get("metadata", {}).get("stem") or path.stem)
