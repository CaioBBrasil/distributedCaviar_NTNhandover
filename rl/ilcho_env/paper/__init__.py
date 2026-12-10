"""Paper-replication environment and EPyMARL entry points."""

from .config import PAPER_PROFILE, default_env_config, make_core_env
from .env import PaperCHOEnvironment

__all__ = [
    "PAPER_PROFILE",
    "PaperCHOEnvironment",
    "default_env_config",
    "make_core_env",
]
