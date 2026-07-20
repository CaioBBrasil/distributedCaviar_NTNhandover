from __future__ import annotations

import json
import os
from typing import Any


def load_json(path: str) -> dict[str, Any]:
    """Load a JSON file using an absolute path (safer for cwd changes)."""
    path_abs = os.path.abspath(path)
    with open(path_abs, "r") as f:
        return json.load(f)
