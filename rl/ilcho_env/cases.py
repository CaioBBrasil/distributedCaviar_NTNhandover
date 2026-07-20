"""Shared construction of ILCHO multi-agent training/evaluation cases.

This version is optimized for PPO/RLlib rollouts:
- caches the dataframe per worker process;
- avoids loading/merging position logs during training unless explicitly enabled;
- creates the environment without copying the dataframe when it is already prepared;
- disables expensive invariant validation by default.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping

import pandas as pd

try:
    # Recommended if your main environment file is ilcho_env/env.py
    from .env import ILCHOPettingZooEnv, build_ilcho_dataframe
except ModuleNotFoundError:  # pragma: no cover - compatibility with current layout
    # Use this if your file is still ilcho_env/ilcho_env.py
    from .ilcho_env import ILCHOPettingZooEnv, build_ilcho_dataframe


@dataclass(frozen=True)
class CaseProfile:
    name: str
    type_env: str
    use_action_mask: bool
    reward_mode: str
    reward_scope: str = "global"
    use_continuous_actions: bool = False


CASE_PROFILES: Dict[str, CaseProfile] = {
    "paper": CaseProfile(
        name="paper",
        type_env="paper",
        use_action_mask=False,
        reward_mode="sigmoid_ilcho",
        use_continuous_actions=False,
    ),
    "proposed": CaseProfile(
        name="proposed",
        type_env="compact_cho",
        use_action_mask=True,
        reward_mode="es_smooth",
        use_continuous_actions=False,
    ),
    "proposed_full": CaseProfile(
        name="proposed_full",
        type_env="full",
        use_action_mask=True,
        reward_mode="es_smooth",
        use_continuous_actions=False,
    ),
    "continuous": CaseProfile(
        name="continuous",
        type_env="compact_cho",
        use_action_mask=False,
        reward_mode="es_smooth",
        use_continuous_actions=True,
    ),
}

# Each Ray/RLlib worker has its own process. This cache prevents repeated JSONL
# parsing if more than one env is created inside the same worker process.
_DATAFRAME_CACHE: Dict[tuple, pd.DataFrame] = {}


def get_case_profile(case: str) -> CaseProfile:
    key = str(case).strip().lower()
    if key not in CASE_PROFILES:
        raise ValueError(f"Unknown case {case!r}. Use one of {sorted(CASE_PROFILES)}")
    return CASE_PROFILES[key]


def default_env_config(case: str = "proposed") -> Dict[str, Any]:
    """Return serialisable defaults suitable for RLlib workers."""
    profile = get_case_profile(case)
    return {
        "case": profile.name,
        "measurement_path": "Dataset/new_dataset_merged/output_Satpathloss.json",
        "sat_position_path": "Dataset/new_dataset_merged/output_sat_positions.json",
        "ue_position_path": "Dataset/new_dataset_merged/output_ue_positions.json",
        # The position logs are not used by the current reward/observation and
        # make environment construction slower. Enable only for debugging.
        "use_position_logs": False,
        "n_candidates": 15,
        "max_channels_per_sat": 8,
        "distance_offset_m": 50_000.0,
        "min_elevation_deg": 30.0,
        "candidate_order": "distance",
        "time_col": "timestamp",
        "normalize": True,
        "use_only_complete_ue_times": False,
        "remove_times_with_invalid_values": True,
        "max_esbps": 10.0,
        "min_esbps": 0.0,
        "invalid_action_penalty": -2.0,
        "outage_penalty": -3.0,
        "hof_penalty": -2.0,
        "attach_failure_penalty": -3.0,
        "forced_reconnect_failure_penalty": -3.0,
        "ho_penalty": -0.2,
        "preparation_change_penalty": 0.0,
        "es_weight": 1.0,
        "rvt_weight": 0.3,
        # es_smooth reward parameters. Values preserve the previous relative
        # weights, but keep reward scale smaller for PPO.
        "es_reward_max": 7.0,
        "es_reward_weight": 0.1887,
        "prep_reward_weight": 0.0377,
        "ho_gain_weight": 0.0943,
        "ho_cost": 0.0189,
        "hof_cost": 0.1887,
        "outage_cost": 0.3774,
        "invalid_action_cost": 0.0943,
        "prep_sigmoid_scale": 1.0,
        "debug_mode": False,
        "debug_print_every": 100,
        "keep_debug_events": False,
        "debug_raise_on_invariant_error": False,
        # New speed flags used by the optimized env.
        "validate_invariants": False,
        "copy_df": False,
    }


def _normalise_path(value: Any) -> str | None:
    if value in (None, "", "null"):
        return None
    return str(Path(value).expanduser().resolve())


def _load_dataframe(config: Mapping[str, Any]) -> pd.DataFrame:
    measurement_path = _normalise_path(config.get("measurement_path"))
    if measurement_path is None:
        raise ValueError("measurement_path is required")

    use_position_logs = bool(config.get("use_position_logs", False))
    sat_position_path = _normalise_path(config.get("sat_position_path")) if use_position_logs else None
    ue_position_path = _normalise_path(config.get("ue_position_path")) if use_position_logs else None

    key = (
        measurement_path,
        sat_position_path,
        ue_position_path,
        float(config.get("min_elevation_deg", 30.0)),
        bool(config.get("use_only_complete_ue_times", False)),
        bool(config.get("remove_times_with_invalid_values", True)),
        float(config.get("max_esbps", 10.0)),
        float(config.get("min_esbps", 0.0)),
        int(config.get("n_candidates", 15)),
        str(config.get("candidate_order", "distance")),
        str(config.get("time_col", "timestamp")),
        bool(config.get("cut_candidates_in_loader", False)),
        use_position_logs,
    )

    if key not in _DATAFRAME_CACHE:
        _DATAFRAME_CACHE[key] = build_ilcho_dataframe(
            measurement_path=measurement_path,
            sat_position_path=sat_position_path,
            ue_position_path=ue_position_path,
            min_elevation_deg=key[3],
            use_only_complete_ue_times=key[4],
            remove_times_with_invalid_values=key[5],
            max_esbps=key[6],
            min_esbps=key[7],
            invalid_value_columns=None,
            verbose_filter=bool(config.get("verbose_filter", False)),
            n_candidates=key[8],
            candidate_order=key[9],
            cut_candidates_in_loader=key[11],
            time_col=key[10],
        )

    return _DATAFRAME_CACHE[key]


def make_core_env(config: Mapping[str, Any]) -> ILCHOPettingZooEnv:
    """Construct the PettingZoo core environment for training/evaluation."""
    merged = default_env_config(str(config.get("case", "proposed")))
    merged.update(dict(config))
    profile = get_case_profile(merged["case"])
    df = _load_dataframe(merged)

    env = ILCHOPettingZooEnv(
        df=df,
        n_candidates=int(merged["n_candidates"]),
        max_channels_per_sat=int(merged["max_channels_per_sat"]),
        distance_offset_m=float(merged["distance_offset_m"]),
        reward_mode=profile.reward_mode,
        reward_scope=profile.reward_scope,
        flatten_obs=True,
        normalize=bool(merged["normalize"]),
        missing_obs_is_outage=True,
        invalid_action_penalty=float(merged["invalid_action_penalty"]),
        outage_penalty=float(merged["outage_penalty"]),
        hof_penalty=float(merged["hof_penalty"]),
        attach_failure_penalty=float(merged["attach_failure_penalty"]),
        forced_reconnect_failure_penalty=float(merged["forced_reconnect_failure_penalty"]),
        ho_penalty=float(merged["ho_penalty"]),
        preparation_change_penalty=float(merged["preparation_change_penalty"]),
        es_weight=float(merged["es_weight"]),
        rvt_weight=float(merged["rvt_weight"]),
        es_reward_max=float(merged.get("es_reward_max", 7.0)),
        es_reward_weight=float(merged.get("es_reward_weight", 1.0)),
        prep_reward_weight=float(merged.get("prep_reward_weight", 0.2)),
        ho_gain_weight=float(merged.get("ho_gain_weight", 0.5)),
        ho_cost=float(merged.get("ho_cost", 0.1)),
        hof_cost=float(merged.get("hof_cost", 1.0)),
        outage_cost=float(merged.get("outage_cost", 2.0)),
        invalid_action_cost=float(merged.get("invalid_action_cost", 0.5)),
        prep_sigmoid_scale=float(merged.get("prep_sigmoid_scale", 1.0)),
        time_col=str(merged["time_col"]),
        type_env=profile.type_env,
        use_continuous_actions=bool(
            merged.get("use_continuous_actions", profile.use_continuous_actions)
        ),
        debug_mode=bool(merged["debug_mode"]),
        debug_print_every=int(merged["debug_print_every"]),
        debug_log_path=merged.get("debug_log_path"),
        keep_debug_events=bool(merged.get("keep_debug_events", False)),
        debug_raise_on_invariant_error=bool(
            merged.get("debug_raise_on_invariant_error", False)
        ),
        validate_invariants=bool(merged.get("validate_invariants", False)),
        copy_df=bool(merged.get("copy_df", False)),
    )
    env.training_case = profile.name
    env.use_action_mask = profile.use_action_mask
    env.case_profile = asdict(profile)
    return env
