import asyncio
import json
import time

from nats.aio.client import Client as NATS
from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from shared.config_utils import load_json

console = Console()


def render(snapshot):
    core = snapshot.get("core", {})
    agents = snapshot.get("agents", [])

    # CORE PANEL
    state = core.get("state", "—")
    state_style = {
        "initial": "cyan",
        "starting": "yellow",
        "stepping": "green",
        "running": "green",
        "error": "red",
    }.get(state, "white")

    core_lines = []
    for k in [
        "state",
        "sim_time",
        "uptime_s",
        "last_any_agent_seen_s",
        "silence_timeout_s",
        "nats_connected",
    ]:
        v = core.get(k)
        if isinstance(v, float):
            v = f"{v:.2f}"
        core_lines.append(Text(f"{k:<24}: ", style="dim") + Text(str(v), style=state_style if k == "state" else "white"))

    core_panel = Panel(Text("\n").join(core_lines), title="Core", border_style=state_style)

    # AGENTS TABLE
    table = Table(title="Agents", expand=True)
    table.add_column("component", style="bold")
    table.add_column("state")
    table.add_column("last_seen(s)", justify="right")
    table.add_column("mode")

    for a in agents:
        st = a.get("state", "—")
        style = {
            "initial": "cyan",
            "starting": "yellow",
            "started": "green",
            "stepping": "green",
            "error": "red",
        }.get(st, "white")

        last_seen = a.get("last_seen_s")
        last_seen_str = "—" if last_seen is None else f"{last_seen:.1f}"

        table.add_row(
            str(a.get("component", "—")),
            Text(st, style=style),
            last_seen_str,
            str(a.get("mode", "—")),
        )

    return Columns([core_panel, table], expand=True)


async def main():
    
    config_path = "use_case/handover/configs/general_config.json"
    config = load_json(config_path)
    config = config
    nats_url = config["nats"]["link"]
    
    nc = NATS()
    await nc.connect(nats_url)  # ajuste se necessário

    snapshot = {"core": {}, "agents": []}

    async def cb(msg):
        nonlocal snapshot
        try:
            snapshot = json.loads(msg.data.decode())
        except Exception:
            pass

    await nc.subscribe("core.status", cb=cb)

    with Live(render(snapshot), console=console, refresh_per_second=4) as live:
        while True:
            live.update(render(snapshot))
            await asyncio.sleep(0.25)


if __name__ == "__main__":
    
    asyncio.run(main())
