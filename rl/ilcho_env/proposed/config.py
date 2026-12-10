"""Profiles and construction for the proposed environment family."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..common import load_dataframe
from .env import ProposedCHOEnvironment


@dataclass(frozen=True)
class CaseProfile:
    name: str
    type_env: str
    use_action_mask: bool
    reward_mode: str = "es_smooth"
    reward_scope: str = "global"
    use_continuous_actions: bool = False


CASE_PROFILES = {
    "proposed": CaseProfile(
        "proposed", "compact_cho", True, reward_scope="individual"
    ),
    "proposed_full": CaseProfile(
        "proposed_full", "full", True, reward_scope="individual"
    ),
    "continuous": CaseProfile(
        "continuous", "compact_cho", False, use_continuous_actions=True
    ),
}


def get_case_profile(case: str) -> CaseProfile:
    key = str(case).strip().lower()
    if key not in CASE_PROFILES:
        raise ValueError(
            f"Unknown proposed case {case!r}. Use one of {sorted(CASE_PROFILES)}"
        )
    return CASE_PROFILES[key]


def default_env_config(case: str = "proposed") -> dict[str, Any]:
    profile = get_case_profile(case)
    return {
        "case": profile.name,
        "measurement_path": "Dataset/new_dataset_merged/output_Satpathloss.json",
        "sat_position_path": "Dataset/new_dataset_merged/output_sat_positions.json",
        "ue_position_path": "Dataset/new_dataset_merged/output_ue_positions.json",
        "use_position_logs": False,
        "n_candidates": 17,
        "max_channels_per_sat": 8,
        "load_ratio_invalid_threshold": 0.70,
        "using_lb_at_mask": True,
        "persistent_preparation": True,
        "distance_offset_m": 50_000.0,
        "min_elevation_deg": 30.0,
        "candidate_order": "distance",
        "time_col": "timestamp",
        "normalize": True,
        "remove_times_with_invalid_values": True,
        "max_esbps": 10.0,
        "min_esbps": 0.0,
        "es_reward_max": 7.0,
        "es_reward_weight": 0.20,
        "ho_gain_weight": 0.80,
        "min_ho_gain": 0.20,
        "ho_cost": 0.10,
        "rescue_bonus": 0.70,
        "hof_cost": 0.30,
        "outage_cost": 0.50,
        "invalid_action_cost": 0.20,
        "zero_es_on_hof": True,
    }


def make_core_env(config: Mapping[str, Any]) -> ProposedCHOEnvironment:
    case = str(config.get("case", "proposed"))
    merged = default_env_config(case)
    merged.update(dict(config))
    profile = get_case_profile(merged["case"])
    return ProposedCHOEnvironment(load_dataframe(merged), merged, profile)
