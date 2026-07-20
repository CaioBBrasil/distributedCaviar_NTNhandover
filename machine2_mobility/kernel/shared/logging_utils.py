from __future__ import annotations

import logging
import os
import sys


def setup_logger(name: str) -> logging.Logger:
    """Single, consistent logging setup used across scripts.

    - level comes from LOG_LEVEL env (default INFO)
    - avoids duplicate handlers when modules are reloaded
    """
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)

    if not root.handlers:
        root.addHandler(handler)

    return logging.getLogger(name)
