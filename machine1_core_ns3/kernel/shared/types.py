from __future__ import annotations

from enum import Enum
from typing import Protocol


class AgentState(str, Enum):
    INITIAL = "initial"
    STARTING = "starting"
    STARTED = "started"
    STEPPING = "stepping"
    ERROR = "error"


class AgentCommand(str, Enum):
    START = "start"
    STEP = "step"
    STOP = "stop"


class ExecutionMode(str, Enum):
    STEP_DRIVEN = "step_driven"
    EVENT_DRIVEN = "event_driven"


class CoreState(str, Enum):
    INITIAL = "initial"
    STARTING = "starting"
    STEPPING = "stepping"
    ERROR = "error"
