from __future__ import annotations

import asyncio
import inspect
import signal, os
import logging
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable, Optional

from kernel.shared.config_utils import load_json

try:
    from nats.aio.client import Client as NATS
except Exception:
    NATS = Any  # type: ignore


ModuleErrorReporter = Callable[[str, BaseException], Awaitable[None]]
SyncCleanup = Callable[[], Any]
AsyncCleanup = Callable[[], Awaitable[Any]]


class BaseModule(ABC):
    """
    Abstract base class for executable simulation modules.

    Common responsibilities:
    - configuration loading
    - logger creation
    - NATS client injection
    - simulation time propagation
    - centralized error reporting
    - safe lifecycle wrappers
    - optional resource management for:
        * asyncio tasks
        * subprocesses / external processes
        * NATS subscriptions
        * generic sync/async cleanup callbacks
    """

    def __init__(self, config_path: str = "mobsat.json") -> None:
        self.module_name = self.__class__.__name__
        self.logger = logging.getLogger(f"module.{self.module_name}")

        self.config_path = config_path
        self.config = load_json(self.config_path)

        module_config = self.config.get("module", {}) if isinstance(self.config, dict) else {}
        message_config = module_config.get("message", {}) if isinstance(module_config, dict) else {}

        self.publish_topics = message_config.get("publish", [])
        self.subscribe_topics = message_config.get("subscribe", [])

        self._nats_client: Optional[NATS] = None
        self._simulation_time: Optional[float] = None
        self._error_reporter: Optional[ModuleErrorReporter] = None

        self._initialized = False
        self._stopping = False

        self._managed_tasks: dict[str, asyncio.Task] = {}
        self._managed_processes: dict[str, Any] = {}
        self._managed_subscriptions: dict[str, int] = {}
        self._cleanup_callbacks: list[SyncCleanup] = []
        self._async_cleanup_callbacks: list[AsyncCleanup] = []

    # ------------------------------------------------------------------
    # Runtime Context Injection
    # ------------------------------------------------------------------

    def set_nats_client(self, nats_client: NATS) -> None:
        self._nats_client = nats_client

    def set_simulation_time(self, simulation_time: float) -> None:
        self._simulation_time = float(simulation_time)

    def get_simulation_time(self) -> Optional[float]:
        return self._simulation_time

    def set_error_reporter(self, reporter: ModuleErrorReporter) -> None:
        self._error_reporter = reporter

    @property
    def is_stopping(self) -> bool:
        return self._stopping

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    # ------------------------------------------------------------------
    # Resource Registration
    # ------------------------------------------------------------------

    def register_task(self, name: str, task: asyncio.Task) -> asyncio.Task:
        old_task = self._managed_tasks.get(name)
        if old_task is not None and old_task is not task and not old_task.done():
            self.logger.warning("Replacing running task '%s' in %s", name, self.module_name)

        self._managed_tasks[name] = task
        return task

    def get_task(self, name: str) -> Optional[asyncio.Task]:
        return self._managed_tasks.get(name)

    def pop_task(self, name: str) -> Optional[asyncio.Task]:
        return self._managed_tasks.pop(name, None)

    def register_process(self, name: str, process: Any) -> Any:
        self._managed_processes[name] = process
        return process

    def get_process(self, name: str) -> Any:
        return self._managed_processes.get(name)

    def pop_process(self, name: str) -> Any:
        return self._managed_processes.pop(name, None)

    def register_subscription(self, name: str, sid: int) -> None:
        self._managed_subscriptions[name] = sid

    def get_subscription_sid(self, name: str) -> Optional[int]:
        return self._managed_subscriptions.get(name)

    def pop_subscription_sid(self, name: str) -> Optional[int]:
        return self._managed_subscriptions.pop(name, None)

    def register_cleanup(self, callback: SyncCleanup) -> None:
        self._cleanup_callbacks.append(callback)

    def register_async_cleanup(self, callback: AsyncCleanup) -> None:
        self._async_cleanup_callbacks.append(callback)

    # ------------------------------------------------------------------
    # NATS Helpers
    # ------------------------------------------------------------------

    def require_nats(self) -> NATS:
        if self._nats_client is None:
            raise RuntimeError(f"NATS client was not injected into {self.module_name}.")
        return self._nats_client

    async def publish(self, topic: str, payload: Any) -> None:
        nc = self.require_nats()

        from kernel.shared.nats_utils import publish_json
        await publish_json(nc, topic, payload)

    async def subscribe_managed(
        self,
        name: str,
        topic: str,
        callback: Callable[[Any], Awaitable[None]],
    ) -> int:
        nc = self.require_nats()
    
        sub = await nc.subscribe(topic, cb=callback)

        self.register_subscription(name, sub)
        return sub

    async def unsubscribe(self, name: str) -> None:
        sub = self.pop_subscription_sid(name)
        if sub is None:
            return

        if self._nats_client is None:
            return

        try:
            await sub.unsubscribe()
        except Exception:
            self.logger.exception(
                "Failed to unsubscribe managed subscription '%s' (sid=%s)",
                name,
                sub,
            )

    async def unsubscribe_all(self) -> None:
        if self._nats_client is None:
            self._managed_subscriptions.clear()
            return

        for name, sub in list(self._managed_subscriptions.items()):
            try:
                await sub.unsubscribe()
            except Exception:
                self.logger.exception(
                    "Failed to unsubscribe managed subscription '%s' (sid=%s)",
                    name,
                    sub,
                )

        self._managed_subscriptions.clear()

    # ------------------------------------------------------------------
    # Task Management
    # ------------------------------------------------------------------

    async def cancel_task(self, name: str) -> None:
        task = self.pop_task(name)
        if task is None:
            return

        if task.done():
            return

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception:
            self.logger.exception("Error while cancelling task '%s'", name)

    async def cancel_all_tasks(self) -> None:
        for name, task in list(self._managed_tasks.items()):
            if task.done():
                continue

            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                self.logger.exception("Error while cancelling task '%s'", name)

        self._managed_tasks.clear()

    # ------------------------------------------------------------------
    # Process Management
    # ------------------------------------------------------------------

    async def terminate_process(self, name: str, timeout: float = 5.0) -> None:
        process = self.pop_process(name)
        if process is None:
            return

        try:
            poll = getattr(process, "poll", None)
            wait = getattr(process, "wait", None)
            pid = getattr(process, "pid", None)

            if not callable(poll):
                return

            if poll() is not None:
                return

            if pid is None:
                self.logger.warning(
                    "Process '%s' has no pid; falling back to direct termination.",
                    name,
                )

                terminate = getattr(process, "terminate", None)
                kill = getattr(process, "kill", None)

                if callable(terminate):
                    terminate()

                if callable(wait):
                    try:
                        await asyncio.to_thread(wait, timeout)
                        return
                    except TypeError:
                        await asyncio.to_thread(wait)
                        return
                    except Exception:
                        pass

                if callable(kill):
                    kill()
                    if callable(wait):
                        try:
                            await asyncio.to_thread(wait, timeout)
                        except TypeError:
                            await asyncio.to_thread(wait)
                        except Exception:
                            self.logger.exception(
                                "Error while waiting killed process '%s'",
                                name,
                            )
                return

            try:
                pgid = os.getpgid(pid)
            except ProcessLookupError:
                return

            # Primeiro tenta encerramento gracioso do grupo
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except Exception:
                self.logger.exception(
                    "Error while sending SIGTERM to process group '%s' (pgid=%s)",
                    name,
                    pgid,
                )

            if callable(wait):
                try:
                    await asyncio.to_thread(wait, timeout)
                    return
                except TypeError:
                    await asyncio.to_thread(wait)
                    return
                except Exception:
                    pass

            # Se não encerrou, força kill no grupo inteiro
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                return
            except Exception:
                self.logger.exception(
                    "Error while sending SIGKILL to process group '%s' (pgid=%s)",
                    name,
                    pgid,
                )

            if callable(wait):
                try:
                    await asyncio.to_thread(wait, timeout)
                except TypeError:
                    await asyncio.to_thread(wait)
                except Exception:
                    self.logger.exception(
                        "Error while waiting killed process '%s'",
                        name,
                    )

        except Exception:
            self.logger.exception("Error while terminating process '%s'", name)

    async def terminate_all_processes(self, timeout: float = 5.0) -> None:
        for name in list(self._managed_processes.keys()):
            await self.terminate_process(name, timeout=timeout)

        self._managed_processes.clear()

    # ------------------------------------------------------------------
    # Generic Cleanup
    # ------------------------------------------------------------------

    async def run_registered_cleanups(self) -> None:
        for callback in list(self._cleanup_callbacks):
            try:
                callback()
            except Exception:
                self.logger.exception("Error in sync cleanup callback")

        self._cleanup_callbacks.clear()

        for callback in list(self._async_cleanup_callbacks):
            try:
                await callback()
            except Exception:
                self.logger.exception("Error in async cleanup callback")

        self._async_cleanup_callbacks.clear()

    async def cleanup_resources(self) -> None:
        """
        Standard infrastructure cleanup order:
        1. unsubscribe NATS callbacks
        2. cancel managed tasks
        3. run generic cleanup callbacks
        4. terminate managed processes
        """
        await self.unsubscribe_all()
        await self.cancel_all_tasks()
        await self.run_registered_cleanups()
        await self.terminate_all_processes()

    # ------------------------------------------------------------------
    # Error Reporting
    # ------------------------------------------------------------------

    async def _report_runtime_error(self, operation: str, exception: BaseException) -> None:
        self.logger.exception(
            "[%s] Error during %s: %s",
            self.module_name,
            operation,
            exception,
        )

        if self._error_reporter is not None:
            await self._error_reporter(operation, exception)

    # ------------------------------------------------------------------
    # Required Lifecycle Interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def initialize(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def execute_step(self) -> None:
        raise NotImplementedError

    @abstractmethod
    async def shutdown(self) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Safe Lifecycle Wrappers
    # ------------------------------------------------------------------

    async def safe_initialize(self) -> None:
        try:
            self._stopping = False
            await self.initialize()
            self._initialized = True
        except Exception as exc:
            self._initialized = False
            await self._report_runtime_error("initialize", exc)
            raise

    async def safe_execute_step(self) -> None:
        try:
            await self.execute_step()
        except Exception as exc:
            await self._report_runtime_error("execute_step", exc)
            raise

    async def safe_shutdown(self) -> None:
        """
        Best-effort shutdown:
        - marks module as stopping
        - executes module-specific shutdown
        - always attempts infrastructure cleanup afterwards
        - reports failures without re-raising
        """
        self._stopping = True

        shutdown_exc: Optional[BaseException] = None
        cleanup_exc: Optional[BaseException] = None

        try:
            await self.shutdown()
        except Exception as exc:
            shutdown_exc = exc
            await self._report_runtime_error("shutdown", exc)

        try:
            await self.cleanup_resources()
        except Exception as exc:
            cleanup_exc = exc
            await self._report_runtime_error("cleanup_resources", exc)

        self._initialized = False
        self._simulation_time = None

        if shutdown_exc is not None or cleanup_exc is not None:
            return
        
        self.logger.info(f"{self.__class__.__name__} Shutdown Finished.")
        