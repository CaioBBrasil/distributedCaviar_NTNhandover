import os
import signal
import subprocess
from typing import Any, Dict, List, Optional


def _log_info(logger, msg: str, *args) -> None:
    if logger is not None:
        logger.info(msg, *args)


def _log_warning(logger, msg: str, *args) -> None:
    if logger is not None:
        logger.warning(msg, *args)


def _log_exception(logger, msg: str, *args) -> None:
    if logger is not None:
        logger.exception(msg, *args)


def run_checked(
    *cmd: str,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    text: bool = True,
    logger: Any = None,
) -> subprocess.CompletedProcess:
    """
    Executa um comando de forma bloqueante e lança erro se returncode != 0.
    """
    _log_info(logger, "Executando comando: %s", " ".join(cmd))

    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=text,
    )

    if proc.returncode != 0:
        raise RuntimeError(
            f"Comando falhou ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )

    return proc


def spawn_process(
    name: str,
    cmd: List[str],
    *,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    stdin=None,
    stdout=None,
    stderr=None,
    new_session: bool = True,
    managed_processes: Optional[Dict[str, Any]] = None,
    logger: Any = None,
) -> Any:
    """
    Inicia um processo e opcionalmente o registra em um dicionário.

    - Se houver process_manager, usa ele.
    - Caso contrário, usa subprocess.Popen.
    """
    _log_info(logger, "Iniciando processo '%s': %s", name, " ".join(cmd))

   
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        start_new_session=new_session,
    )

    if managed_processes is not None:
        managed_processes[name] = proc

    return proc


def get_process(name: str, managed_processes: Dict[str, Any]) -> Any:
    return managed_processes.get(name)


def is_process_alive(proc: Any) -> bool:
    if proc is None:
        return False

    try:
        return proc.poll() is None
    except Exception:
        return False


def terminate_process(
    name: str,
    proc: Any = None,
    *,
    timeout_s: float = 3.0,
    kill_group: bool = True,
    process_manager: Any = None,
    managed_processes: Optional[Dict[str, Any]] = None,
    logger: Any = None,
) -> None:
    """
    Encerra um processo de forma segura.

    - Tenta usar process_manager se existir.
    - Caso contrário, tenta terminate/kill.
    - Se start_new_session=True, pode matar o grupo inteiro.
    """
    if proc is None and managed_processes is not None:
        proc = managed_processes.get(name)

    if proc is None:
        return

    try:
        if process_manager is not None:
            try:
                process_manager.kill_process(name)
                if managed_processes is not None:
                    managed_processes.pop(name, None)
                return
            except Exception:
                _log_warning(
                    logger,
                    "Falha ao encerrar '%s' via process_manager; tentando fallback local.",
                    name,
                )

        if proc.poll() is not None:
            if managed_processes is not None:
                managed_processes.pop(name, None)
            return

        if kill_group:
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(pgid, signal.SIGKILL)
                proc.wait()
        else:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    except Exception:
        _log_exception(logger, "Falha ao encerrar processo '%s'", name)
    finally:
        if managed_processes is not None:
            managed_processes.pop(name, None)


def terminate_all_processes(
    managed_processes: Dict[str, Any],
    *,
    timeout_s: float = 3.0,
    process_manager: Any = None,
    logger: Any = None,
) -> None:
    """
    Encerra todos os processos registrados.
    """
    for name in list(managed_processes.keys()):
        terminate_process(
            name,
            timeout_s=timeout_s,
            process_manager=process_manager,
            managed_processes=managed_processes,
            logger=logger,
        )