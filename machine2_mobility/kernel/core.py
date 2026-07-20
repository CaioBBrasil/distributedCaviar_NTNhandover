"""
Core Orchestrator Module

This module implements the central orchestration component of the simulation
framework. The Core is responsible for:

- Managing the lifecycle of all agents/modules
- Broadcasting control commands (start, step, stop)
- Tracking agent states
- Synchronizing messages (optional feature)
- Monitoring system health via a watchdog
- Publishing system status snapshots

Communication is performed via NATS messaging.

Author: Simulation Framework
"""

import asyncio
import sys
import time
from typing import Dict, Optional

import numpy as np
from nats.aio.client import Client as NATS

from kernel.message_syncronizator import MessageSynchronizer, SyncConfig
from kernel.shared.config_utils import load_json
from kernel.shared.logging_utils import setup_logger
from kernel.shared.nats_utils import encode_json, publish_json
from kernel.shared.time_utils import SimClock
from kernel.shared.types import AgentState, CoreState
from kernel.shared.watchdog import watchdog_loop


logger = setup_logger("core")


class CoreController:
    """
    Central controller responsible for coordinating all simulation agents.

    Responsibilities
    ----------------
    - Discover active agents
    - Manage the global execution state machine
    - Broadcast control commands to agents
    - Monitor agent activity and failures
    - Maintain simulation time
    - Publish system health and status information

    The controller interacts with agents through NATS topics.
    """

    def __init__(self, configs_path:str) -> None:
        """
        Initialize the Core controller and load configuration.
        """

        # -----------------------------------------------------
        # Configuration
        # -----------------------------------------------------
        config = load_json(configs_path)
        self.config = config

        self.nats_client = NATS()
        self.nats_url = config["nats"]["link"]

        self.module_registry = config["modules"]

        # -----------------------------------------------------
        # Optional message synchronization feature
        # -----------------------------------------------------
        msg_cfg_raw = config.get("msgSynchron", {})

        self.msgsync_config = SyncConfig(
            enabled=msg_cfg_raw.get("enabled", False),
            output_topic=msg_cfg_raw.get("output_topic", "synchronizator.message"),
            buffer_size=msg_cfg_raw.get("buffer_size", 10000),
            epsilon=msg_cfg_raw.get("epsilon", 1e-4),
            topics=msg_cfg_raw.get("topics", {}),
        )

        self.message_synchronizer = MessageSynchronizer(
            self.nats_client,
            self.msgsync_config,
            setup_logger("core.msgsync"),
        )

        # -----------------------------------------------------
        # Expected agents
        # -----------------------------------------------------
        self.expected_agents = np.concatenate(
            [np.array(v, dtype=object) for v in self.module_registry.values()]
        ).tolist()
        
        
        self.agent_states: Dict[str, Optional[AgentState]] = {
            name: None for name in self.expected_agents
        }

        self.agent_last_seen: Dict[str, Optional[float]] = {
            name: None for name in self.expected_agents
        }

        # -----------------------------------------------------
        # Core state
        # -----------------------------------------------------
        self.state: CoreState = CoreState.INITIAL

        # -----------------------------------------------------
        # Simulation clock
        # -----------------------------------------------------
        self.base_date = float(config["timeinf"]["DATE"])
        self.simulation_time = self.base_date
        self.wall_start_time = time.time()

        self.sim_clock = SimClock(
            base_date=self.base_date,
            wall_start=self.wall_start_time
        )

        # -----------------------------------------------------
        # Stop control
        # -----------------------------------------------------
        self.stop_requested = False

        # -----------------------------------------------------
        # Watchdog configuration
        # -----------------------------------------------------
        self.agent_silence_timeout = float(
            config.get("core", {}).get("agents_silence_timeout", 100)
        )

        self.last_agent_activity = time.time()
        self.reset_in_progress = False

        # -----------------------------------------------------
        # Async tasks
        # -----------------------------------------------------
        self.discovery_task: Optional[asyncio.Task] = None
        self.watchdog_task: Optional[asyncio.Task] = None
        self.keyboard_task: Optional[asyncio.Task] = None
        self.status_task: Optional[asyncio.Task] = None

        # Logging control
        self.last_step_log = 0.0
        self.step_log_interval = float(
            config.get("core", {}).get("step_log_every_s", 5.0)
        )

    # ------------------------------------------------------------------
    # Time Management
    # ------------------------------------------------------------------

    def update_simulation_time(self) -> float:
        """
        Update and return the current simulation time.

        Returns
        -------
        float
            Current simulation timestamp.
        """
        self.simulation_time = self.sim_clock.now()
        return self.simulation_time

    def build_command_payload(self, command: str) -> dict:
        """
        Construct a command payload for agents.

        Parameters
        ----------
        command : str
            Control command (start, step, stop).

        Returns
        -------
        dict
            Command payload including simulation timestamp.
        """
        return {
            "command": command,
            "sim_time": self.update_simulation_time(),
        }

    # ------------------------------------------------------------------
    # NATS Connection
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Establish connection with the NATS message broker."""
        await self.nats_client.connect(self.nats_url)
        logger.info("Connected to NATS")

    # ------------------------------------------------------------------
    # Agent Discovery
    # ------------------------------------------------------------------

    async def discovery_loop(self) -> None:
        """
        Periodically broadcast discovery messages while the system
        is in INITIAL state.
        """
        logger.debug("Discovery loop started")

        while self.state == CoreState.INITIAL and not self.stop_requested:
            try:
                await self.send_discovery()
            except Exception:
                logger.exception("Discovery broadcast failed")

            await asyncio.sleep(2)

    async def send_discovery(self) -> None:
        """Broadcast a discovery request to all agents."""
        await self.nats_client.publish("core.system.discover", b"who_is_alive")
        logger.debug("Discovery broadcast sent")

    # ------------------------------------------------------------------
    # Control Commands
    # ------------------------------------------------------------------

    async def send_control_command(self, payload: dict, agent_name: str) -> None:
        """
        Send a control command to a specific agent.

        Parameters
        ----------
        payload : dict
            Command payload
        agent_name : str
            Target agent identifier
        """

        topic = f"{agent_name}.agent.control"

        try:
            await self.nats_client.publish(topic, encode_json(payload))
            await self.nats_client.flush(timeout=1)
            
            logger.debug(
                "Control command sent | agent=%s topic=%s payload=%s",
                agent_name,
                topic,
                payload,
            )

        except Exception:
            logger.exception(
                "Failed to publish control command | agent=%s topic=%s",
                agent_name,
                topic,
            )
            raise

    async def broadcast_command(self, command: str) -> None:
        """
        Broadcast a command to all agents.

        Parameters
        ----------
        command : str
            Command name
        """

        payload = self.build_command_payload(command)

        logger.warning(
            "Broadcast command=%s to %d agents",
            command,
            len(self.expected_agents),
        )

        for agent in self.expected_agents:
            await self.send_control_command(payload, agent)

        logger.info("Broadcast complete | command=%s", command)

    # ------------------------------------------------------------------
    # Keyboard Control
    # ------------------------------------------------------------------

    async def keyboard_listener(self) -> None:
        """
        Monitor keyboard input for emergency stop commands.
        """

        logger.info("Keyboard listener active (type 'stop' or 'q')")

        while not self.stop_requested:

            line = await asyncio.to_thread(sys.stdin.readline)

            if not line:
                continue

            command = line.strip().lower()

            if command in ("stop", "q", "quit", "exit"):

                self.stop_requested = True
                logger.warning("Stop requested via keyboard")

                try:
                    await self.broadcast_command("stop")

                finally:
                    try:
                        await self.nats_client.drain()
                    except Exception:
                        pass

                return

    # ------------------------------------------------------------------
    # Agent State Handling
    # ------------------------------------------------------------------

    async def handle_agent_state(self, msg) -> None:
        """
        Process incoming agent state updates.

        Parameters
        ----------
        msg
            NATS message containing agent state.
        """

        subject = msg.subject
        payload = msg.data.decode(errors="replace")

        agent_name = subject.split(".")[0]

        if agent_name not in self.agent_states:
            logger.warning("Unknown agent state | agent=%s", agent_name)
            return

        try:
            state = AgentState(payload)

        except ValueError:
            logger.warning("Invalid agent state | agent=%s data=%s", agent_name, payload)
            return

        previous_state = self.agent_states.get(agent_name)

        self.agent_states[agent_name] = state
        self.agent_last_seen[agent_name] = time.time()

        self.last_agent_activity = time.time()

        if previous_state != state:
            logger.debug(
                "Agent state changed | agent=%s %s -> %s",
                agent_name,
                previous_state,
                state,
            )

        await self.evaluate_state_transition()
        
        # ----------------------------------
    # Reset
    # ----------------------------------
    async def graceful_reset_to_initial(self):
        if self._resetting:
            return
        self._resetting = True
        try:
            await self.broadcast_command("stop")

            self.set_core_state(CoreState.INITIAL)

            for a in self.expected_agents:
                self.agent_states[a] = None
                self.agent_last_seen[a] = None

            self._last_any_agent_seen = time.time()

            logger.info("reset complete; discovery will run while state=INITIAL")

            if self.discovery_task and self.discovery_task.done():
                self.discovery_task = asyncio.create_task(self.discovery_loop())

        finally:
            self._resetting = False

    # ------------------------------------------------------------------
    # State Machine
    # ------------------------------------------------------------------

    def set_core_state(self, new_state: CoreState) -> None:
        """
        Update the internal state of the Core.

        Parameters
        ----------
        new_state : CoreState
        """

        if self.state != new_state:
            logger.info("Core state transition | %s -> %s",
                        self.state.value, new_state.value)

            self.state = new_state

    async def evaluate_state_transition(self) -> None:
        """
        Evaluate and execute state transitions of the core controller.
        """

        if self.stop_requested:
            return

        # INITIAL → STARTING
        if self.state == CoreState.INITIAL:

            if (
                all(state == AgentState.INITIAL for state in self.agent_states.values() if state is not None)
                and all(self.agent_states[a] is not None for a in self.expected_agents)
            ):

                self.set_core_state(CoreState.STARTING)

                payload = self.build_command_payload("start")

                logger.info("All agents ready → sending START")

                for agent in self.expected_agents:
                    await self.send_control_command(payload, agent)

        # STARTING → STEPPING
        elif self.state == CoreState.STARTING:

            if all(
                self.agent_states.get(name) == AgentState.STARTED
                for name in self.module_registry.get("step_driven", [])
            ):

                self.set_core_state(CoreState.STEPPING)

                payload = self.build_command_payload("step")

                logger.info("All step agents started → sending STEP")

                for agent in self.module_registry.get("step_driven", []):
                    await self.send_control_command(payload, agent)

        # STEPPING loop
        elif self.state == CoreState.STEPPING:

            payload = self.build_command_payload("step")

            for agent in self.module_registry.get("step_driven", []):

                if self.agent_states.get(agent) == AgentState.STARTED:
                    await self.send_control_command(payload, agent)

            now = time.time()
            await asyncio.sleep(0.1)
            if now - self.last_step_log >= self.step_log_interval:
                self.last_step_log = now
                logger.debug("Stepping heartbeat sent")

    # ------------------------------------------------------------------
    # Status Monitoring
    # ------------------------------------------------------------------

    def build_status_snapshot(self) -> dict:
        """
        Build a status snapshot containing system health information.

        Returns
        -------
        dict
            Status snapshot.
        """

        now = time.time()

        core_info = {
            "state": self.state.value,
            "sim_time": self.simulation_time,
            "uptime_s": now - self.wall_start_time,
            "last_agent_activity_s": now - self.last_agent_activity,
            "silence_timeout_s": self.agent_silence_timeout,
            "nats_connected": bool(getattr(self.nats_client, "is_connected", False)),
        }

        agents_info = []

        for agent in self.expected_agents:

            state = self.agent_states.get(agent)
            last_seen = self.agent_last_seen.get(agent)

            agents_info.append(
                {
                    "component": agent,
                    "state": state.value if state else "—",
                    "last_seen_s": None if last_seen is None else (now - last_seen),
                }
            )

        return {"core": core_info, "agents": agents_info}

    async def publish_status_loop(self, period_s: float = 1.0) -> None:
        """
        Periodically publish system status.

        Parameters
        ----------
        period_s : float
            Publication period in seconds.
        """

        while not self.stop_requested:

            snapshot = self.build_status_snapshot()

            await publish_json(self.nats_client, "core.status", snapshot)

            await asyncio.sleep(period_s)

    # ------------------------------------------------------------------
    # Main Runtime
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """
        Start the Core controller.
        """

        await self.connect()

        await self.nats_client.subscribe("*.agent.state", cb=self.handle_agent_state)

        try:
            await self.message_synchronizer.start()

            logger.info(
                "Message synchronizer enabled=%s",
                self.msgsync_config.enabled
            )

        except Exception:
            logger.exception("Failed to start message synchronizer")

        logger.info("Core controller running")

        self.discovery_task = asyncio.create_task(self.discovery_loop())
        self.keyboard_task = asyncio.create_task(self.keyboard_listener())
        self.status_task = asyncio.create_task(self.publish_status_loop(period_s=0.5))

        self.watchdog_task = asyncio.create_task(
            watchdog_loop(
                should_check=lambda: self.state != CoreState.INITIAL,
                last_seen_getter=lambda: self.last_agent_activity,
                timeout_s=self.agent_silence_timeout,
                on_timeout=self.graceful_reset_to_initial,
                period_s=1.0,
            )
        )

        try:
            while not self.stop_requested:
                await asyncio.sleep(1)

        finally:
            logger.info("Shutting down core controller")

            for task in [
                self.discovery_task,
                self.keyboard_task,
                self.watchdog_task,
                self.status_task,
            ]:
                if task and not task.done():
                    task.cancel()

            try:
                await self.nats_client.drain()
            except Exception:
                pass


if __name__ == "__main__":
    asyncio.run(CoreController().run())