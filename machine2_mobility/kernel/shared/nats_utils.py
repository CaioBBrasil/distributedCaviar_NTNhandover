from __future__ import annotations

import json
from typing import Any, Optional

from nats.aio.client import Client as NATS


async def nats_connect(nats_url: str) -> NATS:
    nc = NATS()
    await nc.connect(nats_url)
    return nc


def decode_json(data: bytes) -> Optional[dict[str, Any]]:
    try:
        return json.loads(data.decode())
    except Exception:
        return None


def encode_json(obj: Any) -> bytes:
    return json.dumps(obj).encode()


async def publish_json(nc: NATS, topic: str, obj: Any, *, flush_timeout: float | None = None) -> None:
    await nc.publish(topic, encode_json(obj))
    if flush_timeout is not None:
        await nc.flush(timeout=flush_timeout)
