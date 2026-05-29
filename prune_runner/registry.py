from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def ensure_project_on_path() -> Path:
    root = project_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def load_plugin(dotted_path: str) -> ModuleType:
    """Import a plugin module, e.g. importance.builtin_l1 or data_plugins.imagefolder."""
    ensure_project_on_path()
    return importlib.import_module(dotted_path)


def call_plugin(dotted_path: str, attr: str, *args: Any, **kwargs: Any) -> Any:
    module = load_plugin(dotted_path)
    fn = getattr(module, attr)
    return fn(*args, **kwargs)
