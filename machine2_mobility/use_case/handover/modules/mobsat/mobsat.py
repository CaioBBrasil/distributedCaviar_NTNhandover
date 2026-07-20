import math
import time
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
from skyfield.api import EarthSatellite, load
from skyfield.framelib import itrs
from kernel.module import BaseModule


class MobSatModule(BaseModule):
    def __init__(self, config_path: str = "mobsat.json"):
        super().__init__(config_path)

        self.ts = None
        self.satellites = {}  # name -> EarthSatellite

        # Plot
        self.show_plot = False
        self._plot_initialized = False
        self._fig = None
        self._ax = None
        self._sat_artists = {}
        self._earth_radius = 6371000.0  # metros
        self._max_sats_plot = 10
        self._plot_sat_names = []
        self._plot_every_n_steps = 1
        self._plot_step_counter = 0

        # Publicação NATS
        # Controla a frequência de envio para evitar que o GroundMobilityModule
        # vire slow consumer quando muitos satélites/UEs estão ativos.
        self._min_publish_interval_s = 1.0
        self._publish_every_n_steps = 1
        self._publish_step_counter = 0
        self._last_publish_wall_time = 0.0
        self._skipped_publish_count = 0
        self._publish_position = True
        self._publish_velocity = True
        self._publish_grafana = False

    async def initialize(self) -> None:
        self.ts = load.timescale()
        self.satellites.clear()

        publish_cfg = self.config.get("publish", {})
        self._min_publish_interval_s = max(
            0.0,
            float(
                publish_cfg.get(
                    "min_interval_s",
                    publish_cfg.get("min_publish_interval_s", self._min_publish_interval_s),
                )
            ),
        )
        self._publish_every_n_steps = max(
            1,
            int(publish_cfg.get("every_n_steps", self._publish_every_n_steps)),
        )
        self._publish_position = bool(publish_cfg.get("position", True))
        self._publish_velocity = bool(publish_cfg.get("velocity", True))
        self._publish_grafana = bool(publish_cfg.get("grafana", True))

        if not (self._publish_position or self._publish_velocity or self._publish_grafana):
            self.logger.warning(
                "Todos os tópicos de publicação do MobSat foram desativados. "
                "Reativando mobsat.message.position para manter o pipeline funcionando."
            )
            self._publish_position = True

        self._last_publish_wall_time = 0.0
        self._publish_step_counter = 0
        self._skipped_publish_count = 0

        sats_cfg = self.config.get("satellites", {})
        for key, sat_data in sats_cfg.items():
            self.satellites[key] = EarthSatellite(
                sat_data["line1"],
                sat_data["line2"],
                key,
                self.ts,
            )

        self._plot_step_counter = 0
        self._plot_initialized = False
        self._fig = None
        self._ax = None
        self._sat_artists = {}

        if self.show_plot:
            self._initialize_plot()

        self.logger.info(
            "MobSat publication control: min_interval_s=%.3f, every_n_steps=%d, "
            "position=%s, velocity=%s, grafana=%s",
            self._min_publish_interval_s,
            self._publish_every_n_steps,
            self._publish_position,
            self._publish_velocity,
            self._publish_grafana,
        )

    def _initialize_plot(self) -> None:
        if self._plot_initialized:
            return

        plt.ion()

        self._fig = plt.figure(figsize=(10, 8))
        self._ax = self._fig.add_subplot(111, projection="3d")

        self._plot_sat_names = list(self.satellites.keys())[: self._max_sats_plot]

        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 25)

        x_earth = self._earth_radius * np.outer(np.cos(u), np.sin(v))
        y_earth = self._earth_radius * np.outer(np.sin(u), np.sin(v))
        z_earth = self._earth_radius * np.outer(np.ones(np.size(u)), np.cos(v))

        self._ax.plot_surface(x_earth, y_earth, z_earth, alpha=0.3)

        self._sat_artists = {}
        for sat_name in self._plot_sat_names:
            artist, = self._ax.plot(
                [0.0],
                [0.0],
                [0.0],
                marker="o",
                linestyle="",
                label=sat_name,
            )
            self._sat_artists[sat_name] = artist

        max_range = self._earth_radius * 1.5
        self._ax.set_xlim(-max_range, max_range)
        self._ax.set_ylim(-max_range, max_range)
        self._ax.set_zlim(-max_range, max_range)
        self._ax.set_box_aspect([1, 1, 1])

        self._ax.set_xlabel("X (m)")
        self._ax.set_ylabel("Y (m)")
        self._ax.set_zlabel("Z (m)")
        self._ax.set_title("Satélites em 3D")
        self._ax.legend(loc="upper right", fontsize=8)

        self._fig.tight_layout()
        self._fig.canvas.draw()
        self._fig.canvas.flush_events()

        self._plot_initialized = True

    def _update_plot(self, message_pose: dict) -> None:
        if not self._plot_initialized:
            return

        all_x = []
        all_y = []
        all_z = []

        for sat_name in self._plot_sat_names:
            if sat_name not in message_pose:
                continue

            x, y, z = message_pose[sat_name]

            artist = self._sat_artists[sat_name]
            artist.set_data([x], [y])
            artist.set_3d_properties([z])

            all_x.append(x)
            all_y.append(y)
            all_z.append(z)

        if all_x:
            max_coord = max(
                max(abs(x) for x in all_x),
                max(abs(y) for y in all_y),
                max(abs(z) for z in all_z),
                self._earth_radius,
            )
            max_range = max_coord * 1.1

            self._ax.set_xlim(-max_range, max_range)
            self._ax.set_ylim(-max_range, max_range)
            self._ax.set_zlim(-max_range, max_range)

        self._fig.canvas.draw()
        self._fig.canvas.flush_events()
        plt.pause(0.001)

    async def execute_step(self) -> None:
        if self.is_stopping:
            return

        self._publish_step_counter += 1
        if self._publish_step_counter % self._publish_every_n_steps != 0:
            self._skipped_publish_count += 1
            return

        now = time.monotonic()
        if (
            self._last_publish_wall_time > 0.0
            and self._min_publish_interval_s > 0.0
            and now - self._last_publish_wall_time < self._min_publish_interval_s
        ):
            self._skipped_publish_count += 1
            return

        sim_time = self.get_simulation_time()
        if sim_time is None:
            raise RuntimeError("Simulation time not set for MobSatModule.")

        self._last_publish_wall_time = now
        t_sf = self._convert_time_scale(sim_time)

        message_grafana = {}
        message_pose = {}
        message_vel = {}

        need_velocity = self._publish_velocity
        need_grafana = self._publish_grafana

        for sat_name in self.satellites:
            pos_xyz, vel_xyz, msg_graf = self._get_position(
                sat_name,
                t_sf,
                need_velocity=need_velocity,
                need_grafana=need_grafana,
            )
            message_pose[sat_name] = pos_xyz.tolist()

            if need_velocity:
                message_vel[sat_name] = vel_xyz.tolist()

            if need_grafana:
                message_grafana[sat_name] = list(msg_graf)

        if self.show_plot:
            self._plot_step_counter += 1
            if self._plot_step_counter % self._plot_every_n_steps == 0:
                self._update_plot(message_pose)

        timestamp_payload = {"timestamp": float(sim_time)}

        if self._publish_position:
            await self.publish(
                "mobsat.message.position",
                {"position": message_pose, **timestamp_payload},
            )

        if self._publish_velocity:
            await self.publish(
                "mobsat.message.velocity",
                {"velocity": message_vel, **timestamp_payload},
            )

        if self._publish_grafana:
            await self.publish(
                "mobsat.message.grafana",
                {"grafana": message_grafana, **timestamp_payload},
            )

        if self._skipped_publish_count:
            self.logger.debug(
                "MobSat skipped %d publish steps before timestamp %.3f",
                self._skipped_publish_count,
                float(sim_time),
            )
            self._skipped_publish_count = 0

    async def shutdown(self) -> None:
        self.satellites.clear()
        self._plot_step_counter = 0
        self._publish_step_counter = 0
        self._last_publish_wall_time = 0.0
        self._skipped_publish_count = 0

        if self._fig is not None:
            plt.close(self._fig)

        self._fig = None
        self._ax = None
        self._sat_artists = {}
        self._plot_initialized = False
        self._plot_sat_names = []

    def _convert_time_scale(self, unix_time: float):
        return self.ts.utc(datetime.fromtimestamp(unix_time, tz=timezone.utc))

    def _get_position(
        self,
        name: str,
        t_sf,
        need_velocity: bool = True,
        need_grafana: bool = True,
    ):
        if name not in self.satellites:
            raise ValueError(f"Satellite '{name}' not found.")

        sat = self.satellites[name]
        aux = sat.at(t_sf)
        posixyz = aux.frame_xyz(itrs).m
        velo = aux.velocity.m_per_s if need_velocity else None
        msg_graf = self._ecef_xyz_to_latlonalt(posixyz) if need_grafana else None
        return posixyz, velo, msg_graf

    def _ecef_xyz_to_latlonalt(self, xyz_m):
        wgs84_a = 6378137.0
        wgs84_e2 = 6.69437999014e-3

        x, y, z = xyz_m
        lon = math.atan2(y, x)
        p = math.sqrt(x * x + y * y)
        lat = math.atan2(z, p * (1 - wgs84_e2))

        for _ in range(5):
            sin_lat = math.sin(lat)
            n = wgs84_a / math.sqrt(1 - wgs84_e2 * sin_lat * sin_lat)
            lat = math.atan2(z + wgs84_e2 * n * sin_lat, p)

        sin_lat = math.sin(lat)
        n = wgs84_a / math.sqrt(1 - wgs84_e2 * sin_lat * sin_lat)
        alt = p / math.cos(lat) - n

        return [math.degrees(lat), math.degrees(lon), alt]