from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable


async def watchdog_loop(
    *,
    should_check: Callable[[], bool],
    last_seen_getter: Callable[[], float],
    timeout_s: float,
    on_timeout: Callable[[], Awaitable[None]],
    period_s: float = 1.0,
):
    """Generic watchdog loop used by Agent and Core."""
    while True:
        await asyncio.sleep(period_s)
        if not should_check():
            continue

        silence = time.time() - float(last_seen_getter())
        if silence >= float(timeout_s):
            await on_timeout()
