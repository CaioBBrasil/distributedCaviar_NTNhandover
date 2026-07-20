import asyncio
import json
import logging
import os
import shutil
import math
from typing import Any, Dict, Optional, TextIO

from kernel.module import BaseModule
from kernel.shared.nats_utils import decode_json
from kernel.shared.process_utils import run_checked, spawn_process

logger = logging.getLogger("ns3")


class NS3Module(BaseModule):
    def __init__(self, config_path: str = "mobsat.json"):
        super().__init__(config_path=config_path)

        ns3_cfg = (self.config.get("ns3") or {}) if isinstance(self.config, dict) else {}

        self._latest_payload: Optional[Dict[str, Any]] = None
        self._new_data_event = asyncio.Event()
        self._lock = asyncio.Lock()

        self.ns3_path: Optional[str] = None
        self.output_fifos: list[str] = []

        self.num_instances = int(ns3_cfg.get("num_instances", 5))

        self._proc_ns3: Dict[int, Any] = {}
        self._fifo_fps_in: Dict[int, TextIO] = {}
        
        self._fifo_fps: Dict[str, TextIO] = {}

        self._output_file_path: Optional[str] = None
        self._output_fp: Optional[TextIO] = None
        self._output_offset_to_end = bool(ns3_cfg.get("tail_output_from_end", False))

        self._hb_period_s = float(ns3_cfg.get("heartbeat_s", 0))
        self._output_poll_interval_s = float(ns3_cfg.get("output_poll_interval_s", 0.05))
        self.ns3_time = 0

    # -----------------------
    # NATS callback
    # -----------------------
    async def publish_state(self, payload: Dict[str, Any]) -> None:
        async with self._lock:
            self._latest_payload = payload
            self._new_data_event.set()

    async def _on_sync_msg(self, msg) -> None:
        if self.is_stopping:
            return

        data = decode_json(msg.data)
        if data is None:
            logger.warning("Payload inválido em %s", getattr(msg, "subject", "?"))
            return

        payload = data.get("message", data)
        await self.publish_state(payload)

    # -----------------------
    # FIFO writing
    # -----------------------
    def _open_fifo_writer(self, fifo_path: str):
        return open(fifo_path, "w", buffering=1)

    def _write_fifo_blocking(self, payload: Dict[str, Any]) -> bool:
        if self.is_stopping:
            return False

        if self._fifo_fp is None:
            raise RuntimeError("FIFO writer não inicializado")
    
        data = json.dumps(payload) + "\n"
        self._fifo_fp.write(data)
        self._fifo_fp.flush()
        return True

    async def _flush_loop(self) -> None:
        
        
        if self.ns3_path is None:
            raise RuntimeError("ns3_path não inicializado")

        for i in range(self.num_instances):
            fifo_path = os.path.join(self.ns3_path, f"mobility_{i}.fifo")
            self._fifo_fps_in[i] = await asyncio.to_thread(self._open_fifo_writer, fifo_path)

        
        try:
            while not self.is_stopping:
                await self._new_data_event.wait()

                if self.is_stopping:
                    break

                async with self._lock:
                    payload = self._latest_payload
                    self._latest_payload = None
                    self._new_data_event.clear()

                if payload is None:
                    continue

                payloads = self._split_payload_by_ue(payload)

                for i, instance_payload in enumerate(payloads):
                    proc = self._proc_ns3.get(i)

                    if proc is not None and proc.returncode is not None:
                        raise RuntimeError(
                            f"ns-3 instance {i} terminated "
                            f"(returncode={proc.returncode})"
                        )

                    fp = self._fifo_fps_in.get(i)
                    if fp is None:
                        continue

                    data = json.dumps(instance_payload) + "\n"
                    await asyncio.to_thread(fp.write, data)
                    await asyncio.to_thread(fp.flush)

                await asyncio.sleep(0.1)

        finally:
            for fp in self._fifo_fps_in.values():
                try:
                    fp.close()
                except Exception:
                    pass

            self._fifo_fps_in.clear()

    def _split_payload_by_ue(self, payload: Dict[str, Any]) -> list[Dict[str, Any]]:
        """
        Divide a nova mensagem de entrada entre múltiplas instâncias ns-3.

        Formato esperado da nova mensagem:

        {
            "ue_candidates": {
                "tn0": {
                    "pose": [x, y, z],
                    "sat_pose": {
                        "SAT_A": [x, y, z],
                        "SAT_B": [x, y, z]
                    }
                },
                ...
            },
            "timestamp": <float>
        }

        Para cada instância, gera:

        {
            "instance_id": i,
            "timestamp": timestamp,
            "ue_candidates": {...},
            "ue_pose": {...},
            "satellite_pose": {...}
        }

        Os campos ue_pose e satellite_pose são mantidos para compatibilidade
        com leitores ns-3 que ainda usam o formato antigo.
        """

        timestamp = payload.get("timestamp")

        ue_candidates = payload.get("ue_candidates")

        if not isinstance(ue_candidates, dict):
            logger.warning(
                "Payload sem campo 'ue_candidates' válido. Chaves recebidas: %s",
                list(payload.keys()),
            )
            return [
                {
                    "instance_id": i,
                    "timestamp": timestamp,
                    "ue_candidates": {},
                    "ue_pose": {},
                    "satellite_pose": {},
                }
                for i in range(self.num_instances)
            ]

        ue_items = sorted(
            ue_candidates.items(),
            key=lambda item: (
                int(item[0].replace("tn", ""))
                if isinstance(item[0], str) and item[0].startswith("tn") and item[0].replace("tn", "").isdigit()
                else str(item[0])
            ),
        )

        if not ue_items:
            return [
                {
                    "instance_id": i,
                    "timestamp": timestamp,
                    "ue_candidates": {},
                    "ue_pose": {},
                    "satellite_pose": {},
                }
                for i in range(self.num_instances)
            ]

        chunk_size = math.ceil(len(ue_items) / self.num_instances)
        chunks: list[Dict[str, Any]] = []

        for i in range(self.num_instances):
            start = i * chunk_size
            end = start + chunk_size

            instance_ue_items = ue_items[start:end]
            instance_ue_candidates: Dict[str, Any] = {}
            instance_ue_pose: Dict[str, Any] = {}
            instance_satellite_pose: Dict[str, Any] = {}
            
            for ue_name, ue_data in instance_ue_items:
                if not isinstance(ue_data, dict):
                    logger.warning("Dados inválidos para UE %s: %s", ue_name, ue_data)
                    continue
                
                ue_pose = ue_data.get("pose")
                sat_pose = ue_data.get("sat_pose", {})
              
                if ue_pose is None:
                    logger.warning("UE %s sem campo 'pose'", ue_name)
                    continue

                if not isinstance(sat_pose, dict):
                    logger.warning("UE %s com campo 'sat_pose' inválido", ue_name)
                    sat_pose = {}

                # Mantem todos os metadados por UE, inclusive campos novos como
                # sat_rvt e sat_elevation. Isso permite que o ns-3 ou etapas
                # posteriores recebam o RVT sem quebrar o formato antigo.
                instance_ue_candidates[ue_name] = dict(ue_data)
                instance_ue_candidates[ue_name]["pose"] = ue_pose
                instance_ue_candidates[ue_name]["sat_pose"] = sat_pose

                instance_ue_pose[ue_name] = ue_pose

                # União dos satélites candidatos das UEs desta instância.
                # Se duas UEs compartilham o mesmo satélite, ele aparece uma vez só.
                for sat_name, sat_position in sat_pose.items():
                    instance_satellite_pose[sat_name] = sat_position

            
            chunks.append(
            {
                "instance_id": i,
                "timestamp": timestamp,
                "ue_candidates": instance_ue_candidates,
                "ue_pose": instance_ue_pose,
                "satellite_pose": instance_satellite_pose,
            }
        )
    
        return chunks
    # -----------------------
    # Lifecycle
    # -----------------------
    async def initialize(self) -> None:
        dir_path = os.path.dirname(os.path.realpath(__file__))
        self.ns3_path = os.path.join(dir_path, "ns-3-dev")
        self.output_fifos = [
            os.path.join(self.ns3_path, "kpisSat.fifo"),
            os.path.join(self.ns3_path, "kpisGround.fifo"),
        ]

        self._latest_payload = None
        self._new_data_event.clear()
        self._fifo_fps.clear()
        self._fifo_fp = None
        self._output_fp = None

        if not os.path.exists(self.ns3_path):
            raise FileNotFoundError("ns-3-dev não encontrado (submodule não inicializado).")


        for i in range(self.num_instances):
            fifo = os.path.join(self.ns3_path, f"mobility_{i}.fifo")

            if os.path.exists(fifo):
                os.remove(fifo)

            os.mkfifo(fifo)

        self._output_file_path = os.path.join(self.ns3_path, "output_inf.json")
        if os.path.exists(self._output_file_path):
            os.remove(self._output_file_path)

        if os.path.exists(os.path.join(dir_path, "nr")):
            shutil.move(os.path.join(dir_path, "nr"), os.path.join(self.ns3_path, "contrib"))
        elif os.path.exists(os.path.join(self.ns3_path, "contrib", "nr")):
            pass
        else:
            raise RuntimeError("Submodules nr/rt não encontrados.")

        flush_task = asyncio.create_task(self._flush_loop())
        self.register_task("flush_loop", flush_task)
        
        run_checked(
            "./ns3",
            "configure",
            "--enable-examples",
            "--build-profile=debug",
            "--enable-eigen",
            "--disable-werror",
            "--enable-sudo",
            cwd=self.ns3_path,
            logger=self.logger,
        )

        run_checked(
            "./ns3",
            "build",
            "-j8",
            "new_ntn_sim",
            cwd=self.ns3_path,
            logger=self.logger,
        )

        for i in range(self.num_instances):
            proc = spawn_process(
                f"ns3_{i}",
                [
                    "./ns3",
                    "run",
                    "--enable-sudo",
                    f"new_ntn_sim --instanceId={i} --mobilityFifo=mobility_{i}.fifo"
                ],
                cwd=self.ns3_path,
                managed_processes=self._managed_processes,
                logger=self.logger,
            )

            self._proc_ns3[i] = proc
            self.register_process(f"ns3_{i}", proc)

        for topic in self.subscribe_topics:
            await self.subscribe_managed(
                name=f"sub:{topic}",
                topic=topic,
                callback=self._on_sync_msg,
            )
            self.logger.info("Subscribed em %s", topic)

        

    async def execute_step(self) -> None:
        
        return

    async def shutdown(self) -> None:
        self.logger.info("Iniciando shutdown do NS3Module...")

        self._new_data_event.set()

        for fifo_path, fp in list(self._fifo_fps.items()):
            try:
                fp.close()
            except Exception:
                pass
        self._fifo_fps.clear()

        if self._fifo_fp is not None:
            try:
                self._fifo_fp.close()
            except Exception:
                pass
            self._fifo_fp = None

        if self._output_fp is not None:
            try:
                self._output_fp.close()
            except Exception:
                pass
            self._output_fp = None

        self._latest_payload = None
        self._output_file_path = None
        self.ns3_time = 0