from __future__ import annotations

import time
from dataclasses import dataclass


@dataclass
class SimClock:
    """Simple simulated clock: sim_time = base_date + (wall_now - wall_start)."""

    base_date: float
    wall_start: float | None = None

    def start(self) -> None:
        self.wall_start = time.time()

    def now(self) -> float:
        if self.wall_start is None:
            self.start()
        return float(self.base_date + (time.time() - float(self.wall_start)))


def sim_time_or_fallback(latest_sim_time: float | None, wall_start: float | None, scale_factor: float) -> float:
    """If Core-provided sim_time exists, use it.

    Otherwise, fallback to a local accelerated clock.
    """
    if latest_sim_time is not None:
        return float(latest_sim_time)

    # fallback: "now" with acceleration
    w0 = wall_start if wall_start is not None else time.time()
    dif = time.time() - w0
    return float(time.time() + dif * (float(scale_factor) - 1.0))
