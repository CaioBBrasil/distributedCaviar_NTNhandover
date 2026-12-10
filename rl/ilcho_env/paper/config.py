"""Configuration and construction for paper replication."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Mapping

from ..common import load_dataframe
from .env import PAPER_PROFILE, PaperCHOEnvironment


def get_case_profile(case: str = "paper"):
    if str(case).strip().lower() != "paper":
        raise ValueError("The paper package only accepts case='paper'")
    return SimpleNamespace(**PAPER_PROFILE)


def default_env_config(case: str = "paper") -> dict[str, Any]:
    get_case_profile(case)
    return {
        "case": "paper",
        "measurement_path": "Dataset/new_dataset_merged/output_Satpathloss.json",
        "sat_position_path": "Dataset/new_dataset_merged/output_sat_positions.json",
        "ue_position_path": "Dataset/new_dataset_merged/output_ue_positions.json",
        "use_position_logs": False,
        "n_candidates": 17,
        "max_channels_per_sat": 8,
        "load_ratio_invalid_threshold": 0.70,
        "distance_offset_m": 50_000.0,
        "min_elevation_deg": 30.0,
        "candidate_order": "gnb_name",
        "time_col": "timestamp",
        "normalize": True,
        "remove_times_with_invalid_values": True,
        "max_esbps": 10.0,
        "min_esbps": 0.0,
        "hof_penalty": -2.0,
        "ho_penalty": -0.2,
        "es_weight": 1.0,
        "rvt_weight": 0.3,
    }


def make_core_env(config: Mapping[str, Any]) -> PaperCHOEnvironment:
    merged = default_env_config("paper")
    merged.update(dict(config))
    if str(merged.get("case", "paper")) != "paper":
        raise ValueError("The paper package only accepts case='paper'")
    return PaperCHOEnvironment(load_dataframe(merged), merged)
