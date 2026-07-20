"""
Agent Runtime Module

This module defines the runtime wrapper responsible for managing the lifecycle
of an executable simulation module. The agent acts as the communication bridge
between the Core controller and the underlying module implementation.

Main responsibilities
---------------------
- Connect to the NATS message broker
- Receive control commands from the Core
- Execute module lifecycle operations
- Publish agent state transitions
- Monitor Core connectivity through a watchdog
- Perform graceful stop and reset procedures

The agent supports both step-driven and event-driven execution models.
"""

import asyncio
import time
from typing import Optional

from nats.aio.client import Client as NATS

from kernel.module import BaseModule
from kernel.shared.logging_utils import setup_logger
from kernel.shared.nats_utils import decode_json
from kernel.shared.types import AgentCommand, AgentState, ExecutionMode
from kernel.shared.watchdog import watchdog_loop


logger = setup_logger("agent")


class AgentController:
    """
    Runtime controller for a simulation module.

    This class encapsulates the communication, execution control, and lifecycle
    management of a single module instance. It receives commands from the Core,
    delegates execution to the wrapped module, and publishes state updates.

    Parameters
    ----------
    agent_name : str
        Unique identifier of the agent.
    module_instance : BaseModule
        Module implementation managed by this agent.
    nats_url : str
        NATS server connection URL.
    execution_mode : ExecutionMode
        Execution model of the module (step-driven or event-driven).
    """

    def __init__(
        self,
        agent_name: str,
        module_instance: BaseModule,
        nats_url: str,
        execution_mode: ExecutionMode,
    ) -> None:
        self.agent_name = agent_name
        self.module = module_instance
        self.module.set_error_reporter(self.handle_module_error)

        self.nats_url = nats_url
        self.execution_mode = execution_mode

        self.nats_client = NATS()
        self.state: AgentState = AgentState.INITIAL

        self.last_core_contact = time.time()
        self.core_timeout_seconds = 100.0

        self.watchdog_task: Optional[asyncio.Task] = None
        self.active_execution_task: Optional[asyncio.Task] = None

        self.is_executing = False
        self.is_stopping = False

        # Prevent concurrent STEP/STOP race conditions
        self.command_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Connection Management
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """
        Connect the agent to the NATS broker.
        """
        await self.nats_client.connect(self.nats_url)
        logger.info("[%s] Connected to NATS", self.agent_name)

    # ------------------------------------------------------------------
    # State Publication
    # ------------------------------------------------------------------

    async def publish_state(self) -> None:
        """
        Publish the current agent state to the state topic.
        """
        topic = f"{self.agent_name}.agent.state"
        await self.nats_client.publish(topic, self.state.value.encode())
        logger.debug("[%s] State published -> %s", self.agent_name, self.state.value)

    async def transition_to(self, new_state: AgentState) -> None:
        """
        Safely update the internal state and publish the transition.

        Parameters
        ----------
        new_state : AgentState
            New agent state.
        """
        self.state = new_state
        await self.publish_state()

    # ------------------------------------------------------------------
    # Command Handling
    # ------------------------------------------------------------------

    async def process_command(self, command: AgentCommand) -> None:
        """
        Process an incoming control command.

        Parameters
        ----------
        command : AgentCommand
            Command received from the Core.
        """

        # STOP precisa conseguir entrar mesmo se houver step em execução.
        # Por isso ele usa o lock só no trecho curto de controle.
        if command == AgentCommand.STOP:
            async with self.command_lock:
                await self._process_stop()
            return

        # START continua simples: valida e executa sob lock.
        if command == AgentCommand.START:
            async with self.command_lock:
                if self.is_stopping:
                    logger.warning(
                        "[%s] Ignoring command %s while stop/reset is in progress",
                        self.agent_name,
                        command,
                    )
                    return

                if self.state == AgentState.INITIAL:
                    await self._process_start()
                else:
                    logger.warning(
                        "[%s] Invalid command '%s' in state '%s'",
                        self.agent_name,
                        command,
                        self.state,
                    )
            return

        # STEP: usa o lock apenas para validar estado e criar a task.
        # O await da execução fica fora do lock, permitindo que STOP entre.
        if command == AgentCommand.STEP:
            step_task = None

            async with self.command_lock:
                if self.is_stopping:
                    logger.warning(
                        "[%s] Ignoring command %s while stop/reset is in progress",
                        self.agent_name,
                        command,
                    )
                    return

                if not (
                    self.state == AgentState.STARTED
                    and self.execution_mode == ExecutionMode.STEP_DRIVEN
                ):
                    logger.warning(
                        "[%s] Invalid command '%s' in state '%s'",
                        self.agent_name,
                        command,
                        self.state,
                    )
                    return

                await self.transition_to(AgentState.STEPPING)

                self.is_executing = True
                self.active_execution_task = asyncio.create_task(
                    self.module.safe_execute_step()
                )
                step_task = self.active_execution_task

            try:
                await step_task

                async with self.command_lock:
                    if self.active_execution_task is step_task:
                        self.is_executing = False
                        self.active_execution_task = None

                    if not self.is_stopping and self.state == AgentState.STEPPING:
                        await self.transition_to(AgentState.STARTED)

            except asyncio.CancelledError:
                logger.warning("[%s] Step execution cancelled", self.agent_name)

                async with self.command_lock:
                    if self.active_execution_task is step_task:
                        self.is_executing = False
                        self.active_execution_task = None

                raise

            except Exception:
                logger.exception("[%s] Error during STEP execution", self.agent_name)

                async with self.command_lock:
                    if self.active_execution_task is step_task:
                        self.is_executing = False
                        self.active_execution_task = None

                    if not self.is_stopping:
                        await self.transition_to(AgentState.ERROR)

            return

        async with self.command_lock:
            logger.warning(
                "[%s] Invalid command '%s' in state '%s'",
                self.agent_name,
                command,
                self.state,
            )

    # ------------------------------------------------------------------
    # START Flow
    # ------------------------------------------------------------------

    async def _process_start(self) -> None:
        """
        Execute the module startup sequence.
        """
        try:
            await self.transition_to(AgentState.STARTING)
         
            self.module.set_nats_client(self.nats_client)

            await self.module.safe_initialize()
            await self.transition_to(AgentState.STARTED)

        except Exception:
            logger.exception("[%s] Error during START sequence", self.agent_name)
            await self.transition_to(AgentState.ERROR)

    # ------------------------------------------------------------------
    # STEP Flow
    # ------------------------------------------------------------------

    async def _process_step(self) -> None:
        """
        Execute a single simulation step for step-driven modules.
        """
        try:
            await self.transition_to(AgentState.STEPPING)

            self.is_executing = True
            self.active_execution_task = asyncio.create_task(
                self.module.safe_execute_step()
            )

            await self.active_execution_task

            self.is_executing = False
            self.active_execution_task = None

            await self.transition_to(AgentState.STARTED)

        except asyncio.CancelledError:
            logger.warning("[%s] Step execution cancelled", self.agent_name)
            self.is_executing = False
            self.active_execution_task = None
            raise

        except Exception:
            logger.exception("[%s] Error during STEP execution", self.agent_name)
            self.is_executing = False
            self.active_execution_task = None
            await self.transition_to(AgentState.ERROR)

    # ------------------------------------------------------------------
    # Module Error Handling
    # ------------------------------------------------------------------

    async def handle_module_error(self, location: str, exception: BaseException) -> None:
        """
        Handle unexpected module-level failures.

        Parameters
        ----------
        location : str
            Context where the error occurred.
        exception : BaseException
            Original exception raised by the module.
        """
        logger.exception(
            "[%s] Module error reported at '%s': %s",
            self.agent_name,
            location,
            exception,
        )
        await self.transition_to(AgentState.ERROR)

    # ------------------------------------------------------------------
    # STOP Flow
    # ------------------------------------------------------------------

    async def _process_stop(self) -> None:
        """
        Stop current execution, shut down the module, and return to INITIAL state.
        """
        if self.is_stopping:
            return

        self.is_stopping = True
        logger.warning(
            "[%s] STOP received: starting shutdown and reset to INITIAL",
            self.agent_name,
        )
       

        try:
            if self.is_executing and self.active_execution_task:
                logger.info("[%s] Cancelling active execution task...", self.agent_name)
                self.active_execution_task.cancel()

                try:
                    await self.active_execution_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception(
                        "[%s] Error while finalizing execution task during STOP",
                        self.agent_name,
                    )

            self.is_executing = False
            self.active_execution_task = None

            try:
                await self.module.safe_shutdown()
            except Exception:
                logger.exception(
                    "[%s] Error during module shutdown",
                    self.agent_name,
                )

            await self.transition_to(AgentState.INITIAL)

        finally:
            self.is_stopping = False

    # ------------------------------------------------------------------
    # Graceful Reset
    # ------------------------------------------------------------------

    async def graceful_reset(self) -> None:
        """
        Reset the agent to INITIAL state without forcefully interrupting
        an ongoing operation, unless required by the module logic.
        """
        async with self.command_lock:
            if self.state == AgentState.INITIAL:
                return

            logger.info("[%s] Starting graceful reset", self.agent_name)

            if self.is_executing and self.active_execution_task:
                logger.info("[%s] Waiting for current step to complete...", self.agent_name)
                try:
                    await self.active_execution_task
                except Exception:
                    pass

            try:
                await self.module.safe_shutdown()
            except Exception:
                logger.exception(
                    "[%s] Error during module shutdown in graceful reset",
                    self.agent_name,
                )

            self.is_executing = False
            self.active_execution_task = None

            await self.transition_to(AgentState.INITIAL)

    # ------------------------------------------------------------------
    # NATS Message Handling
    # ------------------------------------------------------------------

    async def handle_control_message(self, msg) -> None:
        """
        Handle a control message received from the Core.

        Parameters
        ----------
        msg
            NATS message object.
        """
        self.last_core_contact = time.time()

        payload = decode_json(msg.data)
        
        if payload is None:
            logger.warning(
                "[%s] Invalid payload received (non-JSON): %r",
                self.agent_name,
                msg.data,
            )
            return

        logger.debug("[%s] Control payload received: %s", self.agent_name, payload)

        simulation_time = payload.get("sim_time")
        if simulation_time is not None and hasattr(self.module, "set_simulation_time"):
            try:
                self.module.set_simulation_time(simulation_time)
            except Exception:
                logger.exception(
                    "[%s] Failed to update module simulation time",
                    self.agent_name,
                )

        raw_command = payload.get("command")
        if not raw_command:
            logger.warning(
                "[%s] Payload missing required field 'command': %s",
                self.agent_name,
                payload,
            )
            return

        try:
            command = AgentCommand(raw_command)
        except ValueError:
            logger.warning(
                "[%s] Unknown command received: %s",
                self.agent_name,
                raw_command,
            )
            return
        
        await self.process_command(command)

    async def handle_discovery_request(self, _msg) -> None:
        """
        Respond to Core discovery messages by publishing the current state.
        """
        await self.publish_state()

    # ------------------------------------------------------------------
    # Main Runtime
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """
        Start the agent runtime loop.
        """
        await self.connect()

        await self.nats_client.subscribe(
            "core.system.discover",
            cb=self.handle_discovery_request,
        )

        control_topic = f"{self.agent_name}.agent.control"
        await self.nats_client.subscribe(
            control_topic,
            cb=self.handle_control_message,
        )

        self.watchdog_task = asyncio.create_task(
            watchdog_loop(
                should_check=lambda: self.state != AgentState.INITIAL,
                last_seen_getter=lambda: self.last_core_contact,
                timeout_s=self.core_timeout_seconds,
                on_timeout=self.graceful_reset,
                period_s=1.0,
            )
        )

        logger.info("[%s] Agent runtime started", self.agent_name)

        while True:
            await asyncio.sleep(1)