import asyncio
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

try:
    from skyfield.api import load, wgs84
except ImportError:  # Skyfield é opcional se rvt_method != "skyfield".
    load = None
    wgs84 = None

from kernel.module import BaseModule
from kernel.shared.nats_utils import decode_json


class GroundMobilityModule(BaseModule):
    """
    Versão otimizada do GroundMobilityModule para muitos UEs e muitos candidatos.

    Principais mudanças de desempenho:
      1. Atualização das posições dos UEs em lote com NumPy.
      2. Conversão ENU->ECEF vetorizada usando matriz de rotação pré-computada.
      3. Seleção de candidatos com matriz de distância e np.argpartition.
      4. Elevação vetorizada para todos os candidatos de cada UE.
      5. Remoção, por padrão, do recálculo full-matrix de satellite_rvt/satellite_elevation.
      6. RVT linear vetorizado/opcional para simulações grandes.
      7. Cache opcional de RVT Skyfield por par UE-satélite.

    Esta variante mantém rvt_method='skyfield', mas reduz o custo usando:
      - pré-filtro vetorizado de elevação;
      - cache temporal de RVT por par UE-satélite;
      - criação do objeto ground apenas uma vez por UE/timestamp;
      - remoção do recálculo full-matrix por padrão.

    Para 100 UEs x 24 satélites, use Skyfield com rvt_cache_ttl_s > 0
    e publish_compat_full_matrix=false.
    """

    WGS84_A = 6378137.0
    WGS84_E2 = 6.69437999014e-3

    def __init__(self, config_path: str = "groundmob.json"):
        super().__init__(config_path)

        self.origin_lat_deg: float = 32.0
        self.origin_lon_deg: float = 80.0
        self.origin_alt_m: float = 25.0

        self.area_width_m: float = 10000.0
        self.area_height_m: float = 1000.0
        self.num_nodes: int = 1
        self.default_speed_mps: float = 1.0
        self.candidate_count: int = 20

        # Mantido para compatibilidade com código externo que acesse self.nodes.
        self.nodes: Dict[str, Dict[str, Any]] = {}

        # Representação rápida em arrays.
        self._node_names: list[str] = []
        self._node_enu: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._node_speed: np.ndarray = np.empty((0,), dtype=np.float64)

        self._last_sim_time: Optional[float] = None
        self._all_satellites_positions: Dict[str, Any] = {}
        self._selected_satellites_positions: Dict[str, Any] = {}
        self._previous_satellites_positions: Dict[str, np.ndarray] = {}
        self._previous_satellite_timestamp: Optional[float] = None

        self.min_elevation_deg: float = 30.0
        self.rvt_search_horizon_s: float = 1800.0
        self.rvt_time_step_s: float = 5.0

        # Para simulações grandes, o default rápido é linear.
        # Se precisar de RVT orbital exato, configure rvt_method='skyfield'.
        self.rvt_method: str = "skyfield"  # "none", "linear" ou "skyfield"
        self.tle_file: Optional[str] = None
        self.fallback_to_linear_rvt: bool = False

        # Cache de RVT Skyfield. Com 100 UEs x 24 candidatos, chamar
        # find_events() para todos os 2400 pares em todo timestamp fica caro.
        # O cache reutiliza o último RVT do par UE-satélite e subtrai o tempo
        # decorrido. Como os UEs terrestres se movem devagar frente à escala
        # orbital, TTLs de 10--60 s costumam preservar boa precisão e reduzem
        # muito o custo.
        self.rvt_cache_ttl_s: float = 30.0
        self.rvt_cache_store_none: bool = True
        self._rvt_cache: Dict[tuple[str, str], tuple[float, Optional[float]]] = {}

        # Evita chamadas Skyfield para pares claramente abaixo do limiar no
        # cálculo ECEF vetorizado. Pares dentro da margem ainda são verificados
        # com Skyfield para não cortar candidatos por pequenas diferenças entre
        # payload ECEF e TLE.
        self.rvt_skyfield_alt_check_margin_deg: float = 2.0
        self.rvt_skyfield_precise_current_check: bool = True

        self.publish_compat_matrices: bool = True
        self.publish_compat_full_matrix: bool = False

        self._skyfield_ts = None
        self._skyfield_satellites: Dict[str, Any] = {}

        self.time_stamp_used: float = 0.0
        self._message_to_pub: Dict[str, Any] = {}
        self.running = False

        self._callback_lock = asyncio.Lock()
        self._latest_sat_payload: Optional[Dict[str, Any]] = None
        self._new_sat_data: bool = False

        self._last_publish_wall_time = 0.0
        self._min_publish_interval_s = 0.15

        # Geometria da origem pré-computada.
        self._origin_ecef = np.zeros(3, dtype=np.float64)
        self._enu_to_ecef_rot = np.eye(3, dtype=np.float64)

    async def _on_receive_msg(self, msg) -> None:
        if self.is_stopping:
            return

        try:
            data = decode_json(msg.data)
            if data is None:
                self.logger.warning("Payload inválido em %s", getattr(msg, "subject", "?"))
                return

            payload = data.get("message", data)
            timestamp = payload.get("timestamp")
            position = payload.get("position")

            if timestamp is None or position is None:
                self.logger.warning(
                    "Mensagem recebida sem 'timestamp' ou 'position' em %s",
                    getattr(msg, "subject", "?"),
                )
                return

            async with self._callback_lock:
                if self.is_stopping:
                    return
                # Mantém apenas o payload mais recente. Isso evita fila acumulada quando
                # o processamento fica mais lento que a produção do MobSat.
                self._latest_sat_payload = payload
                self._new_sat_data = True

        except asyncio.CancelledError:
            raise
        except Exception:
            self.logger.exception("Erro em _on_receive_msg")

    async def initialize(self) -> None:
        cfg = self.config.get("ground_nodes", {})

        origin = cfg.get("origin", {})
        self.origin_lat_deg = float(origin.get("lat_deg", 32.0))
        self.origin_lon_deg = float(origin.get("lon_deg", 80.0))
        self.origin_alt_m = float(origin.get("alt_m", 25.0))
        self._precompute_origin_geometry()

        area = cfg.get("area", {})
        self.area_width_m = float(area.get("width_m", 1000.0))
        self.area_height_m = float(area.get("height_m", 20000.0))

        self.num_nodes = int(cfg.get("num_nodes", 1))
        self.default_speed_mps = float(cfg.get("speed_mps", 20.0))
        self.candidate_count = int(cfg.get("candidate_count", cfg.get("num_candidates", 20)))

        visibility_cfg = cfg.get("visibility", {})
        self.min_elevation_deg = float(visibility_cfg.get("min_elevation_deg", 30.0))
        self.rvt_search_horizon_s = float(visibility_cfg.get("rvt_search_horizon_s", 1800.0))
        self.rvt_time_step_s = float(visibility_cfg.get("rvt_time_step_s", 5.0))
        self.rvt_method = str(visibility_cfg.get("rvt_method", "skyfield")).lower()
        self.tle_file = visibility_cfg.get("tle_file", cfg.get("tle_file"))
        self.fallback_to_linear_rvt = bool(visibility_cfg.get("fallback_to_linear_rvt", False))
        self.rvt_cache_ttl_s = float(visibility_cfg.get("rvt_cache_ttl_s", 30.0))
        self.rvt_cache_store_none = bool(visibility_cfg.get("rvt_cache_store_none", True))
        self.rvt_skyfield_alt_check_margin_deg = float(
            visibility_cfg.get("rvt_skyfield_alt_check_margin_deg", 2.0)
        )
        self.rvt_skyfield_precise_current_check = bool(
            visibility_cfg.get("rvt_skyfield_precise_current_check", True)
        )

        # publish_compat_matrices mantém os campos satellite_rvt/satellite_elevation.
        # publish_compat_full_matrix=false publica somente os candidatos de cada UE,
        # sem recalcular a matriz UE x união_de_satélites.
        self.publish_compat_matrices = bool(visibility_cfg.get("publish_compat_matrices", True))
        self.publish_compat_full_matrix = bool(visibility_cfg.get("publish_compat_full_matrix", False))

        self.nodes.clear()
        self._node_names = []
        self._node_enu = np.empty((0, 3), dtype=np.float64)
        self._node_speed = np.empty((0,), dtype=np.float64)

        self._last_sim_time = None
        self._all_satellites_positions.clear()
        self._selected_satellites_positions.clear()
        self._previous_satellites_positions.clear()
        self._previous_satellite_timestamp = None
        self._message_to_pub = {}
        self._latest_sat_payload = None
        self._new_sat_data = False
        self.time_stamp_used = 0.0
        self.running = False
        self._last_publish_wall_time = 0.0
        self._rvt_cache.clear()

        self._skyfield_ts = None
        self._skyfield_satellites.clear()
        self._load_skyfield_tles()

        self._initialize_nodes(cfg)

        self.logger.info(
            "Initialized %d ground nodes around origin (lat=%.6f, lon=%.6f, alt=%.2f m, "
            "candidates_per_ue=%d, min_elevation=%.2f deg, rvt_method=%s, tle_loaded=%d, "
            "compat_full_matrix=%s).",
            len(self._node_names),
            self.origin_lat_deg,
            self.origin_lon_deg,
            self.origin_alt_m,
            self.candidate_count,
            self.min_elevation_deg,
            self.rvt_method,
            len(self._skyfield_satellites),
            self.publish_compat_full_matrix,
        )

        await self.subscribe_managed(
            "satellite_position",
            "mobsat.message.position",
            self._on_receive_msg,
        )

        self.logger.info("Subscribed em mobsat.message.position")

    def _initialize_nodes(self, cfg: Dict[str, Any]) -> None:
        node_names: list[str] = []
        enu_list: list[list[float]] = []
        speed_list: list[float] = []

        node_list = cfg.get("nodes", [])
        if node_list:
            for i, node_cfg in enumerate(node_list):
                name = str(node_cfg.get("name", f"ue{i}"))
                e0 = float(node_cfg.get("east_m", 0.0))
                n0 = float(node_cfg.get("north_m", 0.0))
                u0 = float(node_cfg.get("up_m", 0.0))
                speed = float(node_cfg.get("speed_mps", self.default_speed_mps))
                node_names.append(name)
                enu_list.append([e0, n0, u0])
                speed_list.append(speed)
        else:
            half_w = self.area_width_m / 2.0
            half_h = self.area_height_m / 2.0
            for i in range(self.num_nodes):
                name = f"tn{i}"
                e0 = random.uniform(-half_w, half_w)
                n0 = random.uniform(-half_h, half_h)
                node_names.append(name)
                enu_list.append([e0, n0, 0.0])
                speed_list.append(self.default_speed_mps)

        self._node_names = node_names
        self._node_enu = np.asarray(enu_list, dtype=np.float64)
        self._node_speed = np.asarray(speed_list, dtype=np.float64)

        self.nodes = {
            name: {"enu": self._node_enu[i], "speed_mps": float(self._node_speed[i])}
            for i, name in enumerate(self._node_names)
        }

    async def execute_step(self) -> None:
        if self.is_stopping:
            return

        now = time.monotonic()
        if now - self._last_publish_wall_time < self._min_publish_interval_s:
            return
        self._last_publish_wall_time = now

        payload = None
        async with self._callback_lock:
            if self._new_sat_data:
                payload = self._latest_sat_payload
                self._latest_sat_payload = None
                self._new_sat_data = False

        if payload is None:
            return

        await self._process_satellite_payload(payload)

        if self._message_to_pub:
            await self.publish("mobground.message.position", self._message_to_pub)

    async def _process_satellite_payload(self, payload: Dict[str, Any]) -> None:
        self.running = True
        try:
            self.time_stamp_used = float(payload["timestamp"])
            self._all_satellites_positions = payload["position"]

            sim_time = self.time_stamp_used
            dt = 0.0 if self._last_sim_time is None else max(0.0, sim_time - float(self._last_sim_time))

            sat_names, sat_xyz = self._satellite_payload_to_arrays(self._all_satellites_positions)
            if sat_xyz.size == 0 or len(self._node_names) == 0:
                self._message_to_pub = {}
                return

            satellite_velocities = self._estimate_satellite_velocities_from_arrays(sat_names, sat_xyz, sim_time)

            # Atualiza UEs e converte para ECEF em lote.
            self._advance_ground_nodes(dt)
            ground_xyz = self._ground_enu_to_ecef_batch(self._node_enu)

            # Seleciona candidatos em lote.
            k = min(max(1, int(self.candidate_count)), sat_xyz.shape[0])
            candidate_idx, _candidate_dist2 = self._select_candidate_indices_batch(ground_xyz, sat_xyz, k)

            # Tempos Skyfield compartilhados por todo o timestamp.
            skyfield_ctx = self._build_skyfield_context() if self.rvt_method == "skyfield" else None

            # Pré-calcula velocidades em array para RVT linear rápido.
            vel_xyz = None
            if self.rvt_method == "linear" or self.fallback_to_linear_rvt:
                vel_xyz = np.full_like(sat_xyz, np.nan, dtype=np.float64)
                for sat_i, name in enumerate(sat_names):
                    vel = satellite_velocities.get(name)
                    if vel is not None:
                        vel_xyz[sat_i] = vel

            message_pose: Dict[str, Any] = {}
            ue_candidates: Dict[str, Dict[str, Any]] = {}
            selected_idx_set: set[int] = set()
            satellite_rvt: Dict[str, Dict[str, Optional[float]]] = {}
            satellite_elevation: Dict[str, Dict[str, float]] = {}

            for ue_i, ue_name in enumerate(self._node_names):
                ue_ecef = ground_xyz[ue_i]
                cand_indices = candidate_idx[ue_i]
                cand_names = [sat_names[int(j)] for j in cand_indices]
                cand_xyz = sat_xyz[cand_indices]
                selected_idx_set.update(int(j) for j in cand_indices)

                elevations = self._calculate_elevation_angles_batch(ue_ecef, cand_xyz)
                rvts = self._calculate_rvt_for_candidates(
                    ue_name=ue_name,
                    ue_ecef=ue_ecef,
                    sat_names=cand_names,
                    sat_xyz=cand_xyz,
                    sat_indices=cand_indices,
                    elevations=elevations,
                    satellite_velocities=satellite_velocities,
                    vel_xyz=vel_xyz,
                    skyfield_ctx=skyfield_ctx,
                )
               

                sat_pose = {
                    sat_name: [float(x), float(y), float(z)]
                    for sat_name, (x, y, z) in zip(cand_names, cand_xyz)
                }
                sat_elevation = {
                    sat_name: float(elev)
                    for sat_name, elev in zip(cand_names, elevations)
                }
                sat_rvt = {
                    sat_name: rvt
                    for sat_name, rvt in zip(cand_names, rvts)
                }

                ue_pose_list = [float(x) for x in ue_ecef]
                message_pose[ue_name] = ue_pose_list
                ue_candidates[ue_name] = {
                    "pose": ue_pose_list,
                    "sat_pose": sat_pose,
                    "sat_rvt": sat_rvt,
                    "sat_elevation": sat_elevation,
                }

                if self.publish_compat_matrices and not self.publish_compat_full_matrix:
                    # Compatibilidade barata: repete apenas os próprios candidatos de cada UE.
                    satellite_rvt[ue_name] = dict(sat_rvt)
                    satellite_elevation[ue_name] = dict(sat_elevation)

            selected_satellites_position = {
                sat_names[i]: [float(x), float(y), float(z)]
                for i in sorted(selected_idx_set)
                for x, y, z in [sat_xyz[i]]
            }

            if self.publish_compat_matrices and self.publish_compat_full_matrix:
                satellite_elevation, satellite_rvt = self._build_full_compat_visibility_matrices(
                    ue_names=self._node_names,
                    ground_xyz=ground_xyz,
                    selected_satellites_position=selected_satellites_position,
                    satellite_velocities=satellite_velocities,
                    skyfield_ctx=skyfield_ctx,
                )

            self._selected_satellites_positions = selected_satellites_position
            self._message_to_pub = {
                "ue_candidates": ue_candidates,
                "satellite_pose": selected_satellites_position,
                "ue_pose": message_pose,
                "visibility_min_elevation_deg": self.min_elevation_deg,
                "timestamp": self.time_stamp_used,
            }

            if self.publish_compat_matrices:
                self._message_to_pub["satellite_rvt"] = satellite_rvt
                self._message_to_pub["satellite_elevation"] = satellite_elevation

            self._previous_satellites_positions = {
                sat_names[i]: sat_xyz[i].copy()
                for i in range(len(sat_names))
            }
            self._previous_satellite_timestamp = float(sim_time)
            self._last_sim_time = float(sim_time)

            self._prune_rvt_cache()

        except Exception:
            self.logger.exception("Erro ao processar payload de satélite")
            self._message_to_pub = {}
        finally:
            self.running = False

    async def shutdown(self) -> None:
        self.logger.info("Iniciando shutdown do GroundMobilityModule...")

        try:
            async with self._callback_lock:
                pass
        except Exception as exc:
            self.logger.warning("Erro aguardando callback finalizar: %s", exc)

        self._latest_sat_payload = None
        self._new_sat_data = False
        self._message_to_pub = {}
        self._all_satellites_positions.clear()
        self._selected_satellites_positions.clear()
        self._previous_satellites_positions.clear()
        self._previous_satellite_timestamp = None
        self._skyfield_satellites.clear()
        self._skyfield_ts = None
        self._rvt_cache.clear()
        self.nodes.clear()
        self._node_names = []
        self._node_enu = np.empty((0, 3), dtype=np.float64)
        self._node_speed = np.empty((0,), dtype=np.float64)

        self._last_sim_time = None
        self.time_stamp_used = 0.0
        self.running = False

        self.logger.info("Shutdown do GroundMobilityModule concluído.")

    # ------------------------------------------------------------------
    # Caminho rápido: arrays e candidatos
    # ------------------------------------------------------------------

    def _satellite_payload_to_arrays(self, sat_positions: Dict[str, Any]) -> tuple[list[str], np.ndarray]:
        sat_names = list(sat_positions.keys())
        if not sat_names:
            return [], np.empty((0, 3), dtype=np.float64)
        sat_xyz = np.asarray([sat_positions[name] for name in sat_names], dtype=np.float64)
        if sat_xyz.ndim != 2 or sat_xyz.shape[1] != 3:
            raise ValueError(f"Payload de satélites inválido: shape={sat_xyz.shape}")
        return sat_names, sat_xyz

    def _advance_ground_nodes(self, dt: float) -> None:
        if self._node_enu.size == 0:
            return
        if dt > 0.0:
            half_w = self.area_width_m / 2.0
            width = self.area_width_m
            self._node_enu[:, 0] += self._node_speed * dt
            # Wrap vetorizado para casos em que dt seja maior que um ciclo da área.
            self._node_enu[:, 0] = ((self._node_enu[:, 0] + half_w) % width) - half_w

    def _ground_enu_to_ecef_batch(self, enu_xyz: np.ndarray) -> np.ndarray:
        return self._origin_ecef[None, :] + enu_xyz @ self._enu_to_ecef_rot.T

    def _select_candidate_indices_batch(
        self,
        ground_xyz: np.ndarray,
        sat_xyz: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Distância quadrática: não usa sqrt porque a ordem é igual.
        diff = ground_xyz[:, None, :] - sat_xyz[None, :, :]
        dist2 = np.einsum("ijk,ijk->ij", diff, diff, optimize=True)

        if k >= sat_xyz.shape[0]:
            idx = np.tile(np.arange(sat_xyz.shape[0]), (ground_xyz.shape[0], 1))
        else:
            idx = np.argpartition(dist2, kth=k - 1, axis=1)[:, :k]

        # Ordena somente os k candidatos de cada UE.
        row = np.arange(ground_xyz.shape[0])[:, None]
        order = np.argsort(dist2[row, idx], axis=1)
        idx = idx[row, order]
        return idx, dist2[row, idx]

    # ------------------------------------------------------------------
    # RVT / elevação
    # ------------------------------------------------------------------

    def _calculate_rvt_for_candidates(
        self,
        ue_name: str,
        ue_ecef: np.ndarray,
        sat_names: list[str],
        sat_xyz: np.ndarray,
        sat_indices: np.ndarray,
        elevations: np.ndarray,
        satellite_velocities: Dict[str, np.ndarray],
        vel_xyz: Optional[np.ndarray],
        skyfield_ctx: Optional[Dict[str, Any]],
    ) -> list[Optional[float]]:
        method = self.rvt_method
        if method == "none":
            return [0.0 if elev < self.min_elevation_deg else None for elev in elevations]

        if method == "linear":
            return self._calculate_remaining_visible_time_linear_batch(
                ue_ecef=ue_ecef,
                sat_xyz=sat_xyz,
                sat_vel_xyz=None if vel_xyz is None else vel_xyz[sat_indices],
                elevations=elevations,
                min_elevation_deg=self.min_elevation_deg,
            )

        if method == "skyfield":
            rvts: list[Optional[float]] = []
            ground = None
            if skyfield_ctx is not None and wgs84 is not None:
                lat_deg, lon_deg, alt_m = self._ecef_to_geodetic(*ue_ecef)
                ground = wgs84.latlon(
                    latitude_degrees=lat_deg,
                    longitude_degrees=lon_deg,
                    elevation_m=alt_m,
                )

            cache_miss = self._rvt_cache_miss()
            skip_below = self.min_elevation_deg - max(0.0, self.rvt_skyfield_alt_check_margin_deg)

            for sat_name, sat_ecef, elev in zip(sat_names, sat_xyz, elevations):
                # Pré-filtro barato: se estiver claramente abaixo do limiar,
                # não chama Skyfield. Se estiver perto do limiar, deixa o
                # Skyfield decidir com altaz() para manter precisão.
                if elev < skip_below:
                    rvts.append(0.0)
                    continue

                cached = self._get_cached_rvt(ue_name, sat_name)
                if cached is not cache_miss:
                    rvts.append(cached)
                    continue

                rvt_s = None
                if ground is not None and skyfield_ctx is not None:
                    rvt_s = self._calculate_remaining_visible_time_skyfield_fast(
                        ground=ground,
                        sat_name=sat_name,
                        t_now=skyfield_ctx["t_now"],
                        t_end=skyfield_ctx["t_end"],
                        min_elevation_deg=self.min_elevation_deg,
                        current_elevation_payload=float(elev),
                    )

                if rvt_s is None and self.fallback_to_linear_rvt:
                    sat_velocity = satellite_velocities.get(sat_name)
                    rvt_s = self._calculate_remaining_visible_time_linear(
                        ground_ecef=ue_ecef,
                        sat_ecef=sat_ecef,
                        sat_velocity_ecef=sat_velocity,
                        min_elevation_deg=self.min_elevation_deg,
                        current_elevation=float(elev),
                    )
                
                self._set_cached_rvt(ue_name, sat_name, rvt_s)
                rvts.append(rvt_s)
            return rvts

        # Método desconhecido: comporta-se como sem RVT para não travar a simulação.
        return [None for _ in elevations]

    def _build_skyfield_context(self) -> Optional[Dict[str, Any]]:
        if self._skyfield_ts is None:
            return None
        try:
            t_now_dt = datetime.fromtimestamp(float(self.time_stamp_used), tz=timezone.utc)
            t_end_dt = datetime.fromtimestamp(
                float(self.time_stamp_used) + max(60.0, float(self.rvt_search_horizon_s)),
                tz=timezone.utc,
            )
            return {
                "t_now": self._skyfield_ts.from_datetime(t_now_dt),
                "t_end": self._skyfield_ts.from_datetime(t_end_dt),
            }
        except Exception:
            self.logger.exception("Erro criando contexto Skyfield")
            return None

    _RVT_CACHE_MISS = object()

    @classmethod
    def _rvt_cache_miss(cls):
        return cls._RVT_CACHE_MISS

    def _get_cached_rvt(self, ue_name: str, sat_name: str):
        if self.rvt_cache_ttl_s <= 0.0:
            return self._RVT_CACHE_MISS
        item = self._rvt_cache.get((ue_name, sat_name))
        if item is None:
            return self._RVT_CACHE_MISS
        cache_time, cached_rvt = item
        age = float(self.time_stamp_used) - float(cache_time)
        if age < 0.0 or age > self.rvt_cache_ttl_s:
            return self._RVT_CACHE_MISS
        if cached_rvt is None:
            # Cacheia também o caso "sem evento dentro do horizonte". Isso
            # evita repetir find_events() a cada timestamp para pares que
            # continuarão sem evento por alguns segundos.
            return None
        return max(0.0, float(cached_rvt) - age)

    def _set_cached_rvt(self, ue_name: str, sat_name: str, rvt_s: Optional[float]) -> None:
        if self.rvt_cache_ttl_s <= 0.0:
            return
        if rvt_s is None and not self.rvt_cache_store_none:
            return
        self._rvt_cache[(ue_name, sat_name)] = (float(self.time_stamp_used), rvt_s)

    def _prune_rvt_cache(self) -> None:
        if self.rvt_cache_ttl_s <= 0.0 or not self._rvt_cache:
            return
        now = float(self.time_stamp_used)
        ttl = float(self.rvt_cache_ttl_s)
        stale = [key for key, (ts, _) in self._rvt_cache.items() if now - ts > ttl]
        for key in stale:
            self._rvt_cache.pop(key, None)

    def _calculate_remaining_visible_time_skyfield_fast(
        self,
        ground: Any,
        sat_name: str,
        t_now: Any,
        t_end: Any,
        min_elevation_deg: float,
        current_elevation_payload: Optional[float] = None,
    ) -> Optional[float]:
        sat = self._find_skyfield_satellite(sat_name)
        if sat is None:
            return None

        try:
            # Checagem precisa no próprio Skyfield. Ela evita o caso em que
            # find_events() retornaria um set futuro para um satélite que ainda
            # nem subiu acima do limiar no tempo atual.
            if self.rvt_skyfield_precise_current_check:
                alt, _, _ = (sat - ground).at(t_now).altaz()
                if alt.degrees < float(min_elevation_deg):
                    return 0.0

            times, events = sat.find_events(
                ground,
                t_now,
                t_end,
                altitude_degrees=float(min_elevation_deg),
            )
            for event_time, event in zip(times, events):
                if int(event) == 2:
                    return float((event_time - t_now) * 24.0 * 3600.0)
            return None
        except Exception:
            self.logger.exception("Erro calculando RVT via Skyfield para %s", sat_name)
            return None

    def _calculate_remaining_visible_time_linear_batch(
        self,
        ue_ecef: np.ndarray,
        sat_xyz: np.ndarray,
        sat_vel_xyz: Optional[np.ndarray],
        elevations: np.ndarray,
        min_elevation_deg: float,
    ) -> list[Optional[float]]:
        n = sat_xyz.shape[0]
        rvts: list[Optional[float]] = [None] * n

        below_now = elevations < min_elevation_deg
        for i in np.where(below_now)[0]:
            rvts[int(i)] = 0.0

        if sat_vel_xyz is None or sat_vel_xyz.shape != sat_xyz.shape:
            return rvts

        valid = (
            (~below_now)
            & np.all(np.isfinite(sat_vel_xyz), axis=1)
            & (np.linalg.norm(sat_vel_xyz, axis=1) > 1e-9)
        )
        if not np.any(valid):
            return rvts

        valid_idx = np.where(valid)[0]
        pos0 = sat_xyz[valid_idx]
        vel = sat_vel_xyz[valid_idx]

        step = max(0.1, float(self.rvt_time_step_s))
        horizon = max(step, float(self.rvt_search_horizon_s))
        times = np.arange(step, horizon + 1e-9, step, dtype=np.float64)

        ground_norm = float(np.linalg.norm(ue_ecef))
        if ground_norm <= 0.0:
            return rvts
        up_hat = ue_ecef / ground_norm

        # Avalia todos os candidatos e todos os tempos de uma vez. Para 24
        # candidatos e horizonte de 1800 s com passo de 5 s, isso é só
        # 24*360 amostras por UE, bem mais rápido que loops Python.
        future = pos0[:, None, :] + vel[:, None, :] * times[None, :, None]
        los = future - ue_ecef[None, None, :]
        los_norm = np.linalg.norm(los, axis=2)
        dot = np.einsum("ijk,k->ij", los, up_hat, optimize=True)
        ratio = np.divide(dot, los_norm, out=np.full_like(dot, -1.0), where=los_norm > 0.0)
        elev = np.degrees(np.arcsin(np.clip(ratio, -1.0, 1.0)))
        below = elev < min_elevation_deg
        has_set = np.any(below, axis=1)
        if not np.any(has_set):
            return rvts

        first_col = np.argmax(below[has_set], axis=1)
        found_idx = valid_idx[has_set]
        found_pos0 = pos0[has_set]
        found_vel = vel[has_set]

        hi = times[first_col].astype(np.float64)
        lo = np.where(first_col > 0, times[first_col - 1], 0.0).astype(np.float64)

        # Bisseção vetorizada para refinar o cruzamento.
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            mid_sat = found_pos0 + found_vel * mid[:, None]
            mid_los = mid_sat - ue_ecef[None, :]
            mid_norm = np.linalg.norm(mid_los, axis=1)
            mid_dot = mid_los @ up_hat
            mid_ratio = np.divide(mid_dot, mid_norm, out=np.full_like(mid_dot, -1.0), where=mid_norm > 0.0)
            mid_elev = np.degrees(np.arcsin(np.clip(mid_ratio, -1.0, 1.0)))
            still_visible = mid_elev >= min_elevation_deg
            lo = np.where(still_visible, mid, lo)
            hi = np.where(still_visible, hi, mid)

        for out_i, value in zip(found_idx, hi):
            rvts[int(out_i)] = float(value)

        return rvts

    def _build_full_compat_visibility_matrices(
        self,
        ue_names: list[str],
        ground_xyz: np.ndarray,
        selected_satellites_position: Dict[str, Any],
        satellite_velocities: Dict[str, np.ndarray],
        skyfield_ctx: Optional[Dict[str, Any]],
    ) -> tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Optional[float]]]]:
        # Caminho propositalmente separado e desativado por padrão, pois é caro.
        sat_names = list(selected_satellites_position.keys())
        sat_xyz = np.asarray([selected_satellites_position[name] for name in sat_names], dtype=np.float64)
        satellite_elevation: Dict[str, Dict[str, float]] = {}
        satellite_rvt: Dict[str, Dict[str, Optional[float]]] = {}

        dummy_indices = np.arange(len(sat_names), dtype=np.int64)
        vel_xyz = np.full_like(sat_xyz, np.nan, dtype=np.float64)
        if self.rvt_method == "linear" or self.fallback_to_linear_rvt:
            for i, name in enumerate(sat_names):
                vel = satellite_velocities.get(name)
                if vel is not None:
                    vel_xyz[i] = vel

        for ue_i, ue_name in enumerate(ue_names):
            ue_ecef = ground_xyz[ue_i]
            elevations = self._calculate_elevation_angles_batch(ue_ecef, sat_xyz)
            rvts = self._calculate_rvt_for_candidates(
                ue_name=ue_name,
                ue_ecef=ue_ecef,
                sat_names=sat_names,
                sat_xyz=sat_xyz,
                sat_indices=dummy_indices,
                elevations=elevations,
                satellite_velocities=satellite_velocities,
                vel_xyz=vel_xyz,
                skyfield_ctx=skyfield_ctx,
            )
            satellite_elevation[ue_name] = {sat_name: float(e) for sat_name, e in zip(sat_names, elevations)}
            satellite_rvt[ue_name] = {sat_name: rvt for sat_name, rvt in zip(sat_names, rvts)}

        return satellite_elevation, satellite_rvt

    # ------------------------------------------------------------------
    # Métodos antigos mantidos para compatibilidade externa/testes
    # ------------------------------------------------------------------

    def _select_candidate_satellites(
        self,
        ground_ecef: np.ndarray,
        sat_positions: Dict[str, np.ndarray],
        k: int,
    ) -> list[tuple[str, np.ndarray]]:
        if not sat_positions:
            return []
        sat_names, sat_xyz = self._satellite_payload_to_arrays(sat_positions)
        idx, _ = self._select_candidate_indices_batch(ground_ecef[None, :], sat_xyz, min(k, len(sat_names)))
        return [(sat_names[int(i)], sat_xyz[int(i)]) for i in idx[0]]

    def _calculate_pair_elevation_and_rvt(
        self,
        ground_ecef: np.ndarray,
        sat_name: str,
        sat_ecef: np.ndarray,
        satellite_velocities: Dict[str, np.ndarray],
    ) -> tuple[float, Optional[float]]:
        elevation_deg = self._calculate_elevation_angle(ground_ecef, sat_ecef)
        rvts = self._calculate_rvt_for_candidates(
            ue_name="__single__",
            ue_ecef=ground_ecef,
            sat_names=[sat_name],
            sat_xyz=np.asarray([sat_ecef], dtype=np.float64),
            sat_indices=np.asarray([0], dtype=np.int64),
            elevations=np.asarray([elevation_deg], dtype=np.float64),
            satellite_velocities=satellite_velocities,
            vel_xyz=None,
            skyfield_ctx=self._build_skyfield_context() if self.rvt_method == "skyfield" else None,
        )
        return float(elevation_deg), rvts[0]

    # ------------------------------------------------------------------
    # Skyfield/TLE
    # ------------------------------------------------------------------

    def _load_skyfield_tles(self) -> None:
        if self.rvt_method != "skyfield":
            return

        if load is None or wgs84 is None:
            self.logger.warning(
                "Skyfield não está instalado. Instale com `pip install skyfield`. "
                "RVT via Skyfield ficará indisponível."
            )
            return

        if not self.tle_file:
            self.logger.warning("rvt_method='skyfield', mas visibility.tle_file não foi configurado.")
            return

        tle_path = Path(str(self.tle_file)).expanduser()
        if not tle_path.exists():
            self.logger.warning("Arquivo TLE não encontrado: %s", tle_path)
            return

        try:
            self._skyfield_ts = load.timescale()
            satellites = load.tle_file(str(tle_path))
            self._skyfield_satellites.clear()
            for sat in satellites:
                for key in self._sat_name_keys(sat.name):
                    self._skyfield_satellites[key] = sat
            self.logger.info("Carregados %d TLEs de %s para RVT via Skyfield.", len(satellites), tle_path)
        except Exception:
            self.logger.exception("Falha ao carregar TLEs de %s", tle_path)
            self._skyfield_ts = None
            self._skyfield_satellites.clear()

    def _sat_name_keys(self, sat_name: str) -> set[str]:
        raw = str(sat_name).strip()
        upper = raw.upper()
        compact = upper.replace(" ", "").replace("_", "").replace("-", "")
        keys = {raw, upper, compact}
        if "STARLINK" in upper:
            suffix = compact.replace("STARLINK", "")
            if suffix:
                keys.add(f"STARLINK-{suffix}")
                keys.add(f"STARLINK {suffix}")
                keys.add(f"STARLINK{suffix}")
        return keys

    def _find_skyfield_satellite(self, sat_name: str):
        if not self._skyfield_satellites:
            return None
        for key in self._sat_name_keys(sat_name):
            sat = self._skyfield_satellites.get(key)
            if sat is not None:
                return sat
        return None

    def _skyfield_time_from_timestamp(self):
        if self._skyfield_ts is None:
            return None
        dt = datetime.fromtimestamp(float(self.time_stamp_used), tz=timezone.utc)
        return self._skyfield_ts.from_datetime(dt)

    def _calculate_remaining_visible_time_skyfield(
        self,
        ground_ecef: np.ndarray,
        sat_name: str,
        sat_ecef_payload: np.ndarray,
        min_elevation_deg: float,
    ) -> Optional[float]:
        ctx = self._build_skyfield_context()
        if ctx is None or wgs84 is None:
            return None
        elevation = self._calculate_elevation_angle(ground_ecef, sat_ecef_payload)
        if elevation < min_elevation_deg:
            return 0.0
        lat_deg, lon_deg, alt_m = self._ecef_to_geodetic(*ground_ecef)
        ground = wgs84.latlon(latitude_degrees=lat_deg, longitude_degrees=lon_deg, elevation_m=alt_m)
        return self._calculate_remaining_visible_time_skyfield_fast(
            ground=ground,
            sat_name=sat_name,
            t_now=ctx["t_now"],
            t_end=ctx["t_end"],
            min_elevation_deg=min_elevation_deg,
        )

    # ------------------------------------------------------------------
    # Velocidade dos satélites e RVT linear
    # ------------------------------------------------------------------

    def _estimate_satellite_velocities_from_arrays(
        self,
        sat_names: list[str],
        sat_xyz: np.ndarray,
        sim_time: float,
    ) -> Dict[str, np.ndarray]:
        if self._previous_satellite_timestamp is None:
            return {}
        dt = float(sim_time) - float(self._previous_satellite_timestamp)
        if dt <= 0.0:
            return {}

        velocities: Dict[str, np.ndarray] = {}
        for i, sat_name in enumerate(sat_names):
            previous_pos = self._previous_satellites_positions.get(sat_name)
            if previous_pos is None:
                continue
            velocities[sat_name] = (sat_xyz[i] - previous_pos) / dt
        return velocities

    def _estimate_satellite_velocities(
        self,
        current_sat_positions: Dict[str, np.ndarray],
        sim_time: float,
    ) -> Dict[str, np.ndarray]:
        if self._previous_satellite_timestamp is None:
            return {}
        dt = float(sim_time) - float(self._previous_satellite_timestamp)
        if dt <= 0.0:
            return {}
        velocities: Dict[str, np.ndarray] = {}
        for sat_name, current_pos in current_sat_positions.items():
            previous_pos = self._previous_satellites_positions.get(sat_name)
            if previous_pos is not None:
                velocities[sat_name] = (current_pos - previous_pos) / dt
        return velocities

    def _calculate_remaining_visible_time_linear(
        self,
        ground_ecef: np.ndarray,
        sat_ecef: np.ndarray,
        sat_velocity_ecef: Optional[np.ndarray],
        min_elevation_deg: float,
        current_elevation: Optional[float] = None,
    ) -> Optional[float]:
        current_elevation = (
            self._calculate_elevation_angle_fast_radial(ground_ecef, sat_ecef)
            if current_elevation is None
            else float(current_elevation)
        )
        if current_elevation < min_elevation_deg:
            return 0.0
        if sat_velocity_ecef is None or np.linalg.norm(sat_velocity_ecef) <= 1e-9:
            return None

        step = max(0.1, float(self.rvt_time_step_s))
        horizon = max(step, float(self.rvt_search_horizon_s))
        t_low = 0.0
        t = step
        while t <= horizon + 1e-9:
            future_sat = sat_ecef + sat_velocity_ecef * t
            elev = self._calculate_elevation_angle_fast_radial(ground_ecef, future_sat)
            if elev < min_elevation_deg:
                lo = t_low
                hi = t
                for _ in range(20):
                    mid = 0.5 * (lo + hi)
                    mid_sat = sat_ecef + sat_velocity_ecef * mid
                    mid_elev = self._calculate_elevation_angle_fast_radial(ground_ecef, mid_sat)
                    if mid_elev >= min_elevation_deg:
                        lo = mid
                    else:
                        hi = mid
                return float(hi)
            t_low = t
            t += step
        return None

    # ------------------------------------------------------------------
    # Conversões geométricas
    # ------------------------------------------------------------------

    def _precompute_origin_geometry(self) -> None:
        self._origin_ecef = self._geodetic_to_ecef(
            self.origin_lat_deg,
            self.origin_lon_deg,
            self.origin_alt_m,
        )
        lat0 = math.radians(self.origin_lat_deg)
        lon0 = math.radians(self.origin_lon_deg)
        sin_lat = math.sin(lat0)
        cos_lat = math.cos(lat0)
        sin_lon = math.sin(lon0)
        cos_lon = math.cos(lon0)
        self._enu_to_ecef_rot = np.array(
            [
                [-sin_lon, -sin_lat * cos_lon, cos_lat * cos_lon],
                [cos_lon, -sin_lat * sin_lon, cos_lat * sin_lon],
                [0.0, cos_lat, sin_lat],
            ],
            dtype=np.float64,
        )

    def _geodetic_to_ecef(self, lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        sin_lat = math.sin(lat)
        cos_lat = math.cos(lat)
        sin_lon = math.sin(lon)
        cos_lon = math.cos(lon)
        n = self.WGS84_A / math.sqrt(1.0 - self.WGS84_E2 * sin_lat * sin_lat)
        x = (n + alt_m) * cos_lat * cos_lon
        y = (n + alt_m) * cos_lat * sin_lon
        z = (n * (1.0 - self.WGS84_E2) + alt_m) * sin_lat
        return np.array([x, y, z], dtype=np.float64)

    def _ecef_to_geodetic(self, x: float, y: float, z: float):
        lon = math.atan2(y, x)
        p = math.sqrt(x * x + y * y)
        lat = math.atan2(z, p * (1.0 - self.WGS84_E2))
        for _ in range(6):
            sin_lat = math.sin(lat)
            n = self.WGS84_A / math.sqrt(1.0 - self.WGS84_E2 * sin_lat * sin_lat)
            lat = math.atan2(z + self.WGS84_E2 * n * sin_lat, p)
        sin_lat = math.sin(lat)
        n = self.WGS84_A / math.sqrt(1.0 - self.WGS84_E2 * sin_lat * sin_lat)
        alt = p / math.cos(lat) - n
        return math.degrees(lat), math.degrees(lon), alt

    def _enu_to_ecef(
        self,
        east_m: float,
        north_m: float,
        up_m: float,
        lat0_deg: float,
        lon0_deg: float,
        alt0_m: float,
    ):
        # Mantém compatibilidade com chamadas externas. Se for a origem atual,
        # usa a matriz pré-computada; caso contrário, calcula localmente.
        if (
            lat0_deg == self.origin_lat_deg
            and lon0_deg == self.origin_lon_deg
            and alt0_m == self.origin_alt_m
        ):
            enu = np.array([east_m, north_m, up_m], dtype=np.float64)
            return self._origin_ecef + self._enu_to_ecef_rot @ enu

        origin_ecef = self._geodetic_to_ecef(lat0_deg, lon0_deg=lon0_deg, alt_m=alt0_m)
        lat0 = math.radians(lat0_deg)
        lon0 = math.radians(lon0_deg)
        sin_lat = math.sin(lat0)
        cos_lat = math.cos(lat0)
        sin_lon = math.sin(lon0)
        cos_lon = math.cos(lon0)
        rot = np.array(
            [
                [-sin_lon, -sin_lat * cos_lon, cos_lat * cos_lon],
                [cos_lon, -sin_lat * sin_lon, cos_lat * sin_lon],
                [0.0, cos_lat, sin_lat],
            ],
            dtype=np.float64,
        )
        enu = np.array([east_m, north_m, up_m], dtype=np.float64)
        return origin_ecef + rot @ enu

    def _calculate_elevation_angle(self, ground_ecef: np.ndarray, sat_ecef: np.ndarray) -> float:
        lat_deg, lon_deg, _ = self._ecef_to_geodetic(*ground_ecef)
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        sin_lat = math.sin(lat)
        cos_lat = math.cos(lat)
        sin_lon = math.sin(lon)
        cos_lon = math.cos(lon)
        los_ecef = sat_ecef - ground_ecef
        east = -sin_lon * los_ecef[0] + cos_lon * los_ecef[1]
        north = -sin_lat * cos_lon * los_ecef[0] - sin_lat * sin_lon * los_ecef[1] + cos_lat * los_ecef[2]
        up = cos_lat * cos_lon * los_ecef[0] + cos_lat * sin_lon * los_ecef[1] + sin_lat * los_ecef[2]
        horizontal_norm = math.hypot(float(east), float(north))
        return math.degrees(math.atan2(float(up), horizontal_norm))

    def _calculate_elevation_angles_batch(self, ground_ecef: np.ndarray, sat_ecef_batch: np.ndarray) -> np.ndarray:
        lat_deg, lon_deg, _ = self._ecef_to_geodetic(*ground_ecef)
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        sin_lat = math.sin(lat)
        cos_lat = math.cos(lat)
        sin_lon = math.sin(lon)
        cos_lon = math.cos(lon)

        los = sat_ecef_batch - ground_ecef[None, :]
        east = -sin_lon * los[:, 0] + cos_lon * los[:, 1]
        north = -sin_lat * cos_lon * los[:, 0] - sin_lat * sin_lon * los[:, 1] + cos_lat * los[:, 2]
        up = cos_lat * cos_lon * los[:, 0] + cos_lat * sin_lon * los[:, 1] + sin_lat * los[:, 2]
        horizontal = np.hypot(east, north)
        return np.degrees(np.arctan2(up, horizontal))

    def _calculate_elevation_angle_fast_radial(self, ground_ecef: np.ndarray, sat_ecef: np.ndarray) -> float:
        # Aproximação esférica usada somente dentro do fallback linear, onde o
        # objetivo é velocidade. A elevação publicada usa WGS84 batch acima.
        los = sat_ecef - ground_ecef
        los_norm = float(np.linalg.norm(los))
        if los_norm <= 0.0:
            return -90.0
        ground_norm = float(np.linalg.norm(ground_ecef))
        if ground_norm <= 0.0:
            return -90.0
        dot = float(np.dot(los, ground_ecef / ground_norm))
        value = max(-1.0, min(1.0, dot / los_norm))
        return math.degrees(math.asin(value))
