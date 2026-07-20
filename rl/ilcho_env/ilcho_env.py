"""
ILCHO-like multi-agent handover scenario using PettingZoo ParallelEnv.

This script builds a MARL environment from three JSONL logs:
1) UE-satellite measurement log
2) satellite position log
3) UE position log

The environment is designed so that:
    one environment step = one simulation timestamp
    one agent = one UE
    one action per agent = candidate satellite index
    optional action mode = continuous scalar in [-1, 1] quantized to a candidate index

The physical values such as distance, elevation, RVT and spectral efficiency
come from the measurement log. Satellite and UE position logs are loaded and
aligned by timestamp for optional debugging/extension.

Install:
    pip install numpy pandas gymnasium pettingzoo

Run:
    python ilcho_pettingzoo_scenario.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from gymnasium import spaces
from pettingzoo import ParallelEnv


# ---------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------
def diagnose_invalid_rows(
    df,
    time_col="timestamp",
    max_esbps=10.0,
    min_esbps=0.0,
    validity_columns=None,
    n_candidates=None,
):
    df = df.copy()

    if validity_columns is None:
        validity_columns = [
            "timestamp",
            "time",
            "distance_m",
            "elevation_deg",
            "rvt_s",
            "esbps",
        ]
        for c in ["snrdB", "pathloss", "fspl_db"]:
            if c in df.columns:
                validity_columns.append(c)

    print("\n[diagnose_invalid_rows]")
    print("rows:", len(df))
    print("times:", df[time_col].nunique())
    print("ues:", df["ue_name"].nunique())
    print("sats:", df["gnb_name"].nunique())

    if n_candidates is not None and "candidate_rank" in df.columns:
        df_eval = df[df["candidate_rank"] < n_candidates].copy()
        print(f"rows in top-{n_candidates}:", len(df_eval))
        print(f"times in top-{n_candidates}:", df_eval[time_col].nunique())
    else:
        df_eval = df

    invalid_masks = {}

    for col in validity_columns:
        values = pd.to_numeric(df_eval[col], errors="coerce")
        invalid_masks[f"{col}_nan"] = values.isna()
        invalid_masks[f"{col}_inf"] = ~np.isfinite(values.to_numpy(dtype=float))

    es = pd.to_numeric(df_eval["esbps"], errors="coerce")
    invalid_masks["esbps_gt_max"] = es > float(max_esbps)
    invalid_masks["esbps_lt_min"] = es < float(min_esbps)

    summary = []
    for name, mask in invalid_masks.items():
        mask = pd.Series(mask, index=df_eval.index)
        if mask.sum() == 0:
            continue
        summary.append({
            "reason": name,
            "invalid_rows": int(mask.sum()),
            "affected_times": int(df_eval.loc[mask, time_col].nunique()),
            "example_times": list(df_eval.loc[mask, time_col].drop_duplicates().head(5)),
            "example_values": list(df_eval.loc[mask, name.split("_")[0]].head(5))
                if name.split("_")[0] in df_eval.columns else [],
        })

    summary_df = pd.DataFrame(summary).sort_values(
        ["affected_times", "invalid_rows"],
        ascending=False
    )

    print(summary_df.to_string(index=False))

    invalid_any = pd.Series(False, index=df_eval.index)
    for mask in invalid_masks.values():
        invalid_any |= pd.Series(mask, index=df_eval.index)

    bad_times = df_eval.loc[invalid_any, time_col].unique()

    print("\nTotal invalid rows:", int(invalid_any.sum()))
    print("Affected times:", len(bad_times), "/", df_eval[time_col].nunique())

    print("\nTop bad satellites:")
    print(df_eval.loc[invalid_any, "gnb_name"].value_counts().head(20))

    print("\nTop bad UEs:")
    print(df_eval.loc[invalid_any, "ue_name"].value_counts().head(20))

    return summary_df, df_eval.loc[invalid_any].copy()

def filter_times_with_min_ues(
    df: pd.DataFrame,
    min_ues: int | None = None,
    require_all_ues: bool = True,
    require_accessible: bool = False,
    verbose: bool = True,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """
    Remove timestamps that do not contain enough UEs.

    If require_accessible=True, a UE only counts in a timestamp if it has
    at least one accessible candidate.
    """

    df = df.copy()

    all_ues = sorted(df["ue_name"].unique())

    if min_ues is None:
        min_ues = len(all_ues) if require_all_ues else 1

    valid_times = []

    for time_value, group in df.groupby(time_col):
        if require_accessible:
            ue_count = (
                group[group["is_accessible"] == 1]["ue_name"]
                .nunique()
            )
        else:
            ue_count = group["ue_name"].nunique()

        if ue_count >= min_ues:
            valid_times.append(time_value)

    before_times = df[time_col].nunique()
    before_rows = len(df)

    df = df[df[time_col].isin(valid_times)].copy()

    # Rebuild time_idx
    unique_times = sorted(df[time_col].unique())
    time_to_idx = {t: i for i, t in enumerate(unique_times)}
    df["time_idx"] = df[time_col].map(time_to_idx).astype(int)

    if verbose:
        print(
            "[filter_times_with_min_ues]",
            f"times_before={before_times}",
            f"times_after={df[time_col].nunique()}",
            f"rows_before={before_rows}",
            f"rows_after={len(df)}",
            f"min_ues={min_ues}",
            f"require_accessible={require_accessible}",
        )

    return df

def read_jsonl(path: str | Path) -> List[dict]:
    """Read a JSON-lines file."""
    rows: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def assign_candidate_rank(
    df: pd.DataFrame,
    candidate_order: str = "distance",
    n_candidates: int | None = None,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """
    Assign candidate_rank without using candidate_local_id.

    The rank is created independently for each (time, ue_name).

    Available order modes:
        distance: accessible first, smaller distance first
        max_es: accessible first, larger esbps first
        max_rvt: accessible first, larger rvt_s first
        paper_like: accessible first, combines distance, RVT and ES
        gnb_name: stable alphabetical order by satellite name
    """

    df = df.copy()

    ranked_groups = []

    for (time_value, ue_name), group in df.groupby([time_col, "ue_name"], sort=True):
        group = group.copy()

        if candidate_order == "distance":
            group = group.sort_values(
                ["is_accessible", "distance_m", "gnb_name"],
                ascending=[False, True, True],
            )

        elif candidate_order == "max_es":
            group = group.sort_values(
                ["is_accessible", "esbps", "gnb_name"],
                ascending=[False, False, True],
            )

        elif candidate_order == "max_rvt":
            group = group.sort_values(
                ["is_accessible", "rvt_s", "gnb_name"],
                ascending=[False, False, True],
            )

        elif candidate_order == "gnb_name":
            group = group.sort_values(
                ["is_accessible", "gnb_name"],
                ascending=[False, True],
            )

        elif candidate_order == "paper_like":
            # Score simples para pré-seleção:
            # menor distância, maior RVT e maior ES.
            # A normalização é feita dentro do grupo da UE naquele timestamp.
            d = group["distance_m"].astype(float)
            rvt = group["rvt_s"].astype(float)
            es = group["esbps"].astype(float)

            d_norm = (d - d.min()) / (d.max() - d.min() + 1e-9)
            rvt_norm = (rvt - rvt.min()) / (rvt.max() - rvt.min() + 1e-9)
            es_norm = (es - es.min()) / (es.max() - es.min() + 1e-9)

            group["candidate_score"] = (
                1.0 * es_norm
                + 0.5 * rvt_norm
                - 0.5 * d_norm
                + 10.0 * group["is_accessible"]
            )

            group = group.sort_values(
                ["candidate_score", "gnb_name"],
                ascending=[False, True],
            )

        else:
            raise ValueError(f"Unknown candidate_order: {candidate_order}")

        if n_candidates is not None:
            group = group.head(n_candidates)

        group["candidate_rank"] = np.arange(len(group), dtype=int)

        ranked_groups.append(group)

    ranked_df = pd.concat(ranked_groups, ignore_index=True)

    ranked_df = ranked_df.sort_values(
        ["time_idx", "ue_name", "candidate_rank"]
    ).reset_index(drop=True)

    return ranked_df

def load_measurements(
    path: str | Path,
    min_elevation_deg: float = 30.0,
    n_candidates: int | None = None,
    candidate_order: str = "distance",
    cut_candidates_in_loader: bool = False,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """
    Load UE-satellite measurement logs without depending on candidate_local_id.

    The candidate identity is based on:
        time, ue_name, gnb_name

    The action index is created internally as candidate_rank.
    """

    rows = read_jsonl(path)
    df = pd.DataFrame(rows)

    required = [
        "timestamp",
        "time",
        "ue_name",
        "gnb_name",
        "distance_m",
        "elevation_deg",
        "rvt_s",
        "esbps",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Measurement log is missing required columns: {missing}")

    df = df.copy()

    numeric_cols = [
        "timestamp",
        "time",
        "distance_m",
        "elevation_deg",
        "rvt_s",
        "esbps",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    max_esbps_clip = 7
    df["esbps"] = df["esbps"].clip(lower=0.0, upper=max_esbps_clip)
    df = df.dropna(subset=["timestamp", "time", "ue_name", "gnb_name"])

    df["is_accessible"] = (
        (df["elevation_deg"] >= float(min_elevation_deg))
        & (df["rvt_s"] > 0.0)
    ).astype(np.int8)

    unique_times = sorted(df[time_col].unique())
    time_to_idx = {t: i for i, t in enumerate(unique_times)}
    df["time_idx"] = df[time_col].map(time_to_idx).astype(int)

    # Remove duplicated UE-satellite measurements inside the same timestamp.
    # If duplicates exist, keep the best one by ES.
    df = (
        df.sort_values(
            [time_col, "ue_name", "gnb_name", "esbps"],
            ascending=[True, True, True, False],
        )
        .drop_duplicates(subset=[time_col, "ue_name", "gnb_name"], keep="first")
        .reset_index(drop=True)
    )

    # Create candidate_rank internally.
    df = assign_candidate_rank(
        df=df,
        candidate_order=candidate_order,
        n_candidates=n_candidates if cut_candidates_in_loader else None,
        time_col=time_col,
    )

    return df


def load_sat_positions(path: str | Path) -> pd.DataFrame:
    """
    Load satellite positions.

    Input format:
        {"nodes": [{"name": "...", "x": ..., "y": ..., "z": ...}, ...],
         "time": ..., "timestamp": ...}
    """
    rows = read_jsonl(path)
    flat = []

    for r in rows:
        for node in r.get("nodes", []):
            flat.append(
                {
                    "timestamp": r.get("timestamp"),
                    "time": r.get("time"),
                    "gnb_name": node.get("name"),
                    "sat_x": node.get("x"),
                    "sat_y": node.get("y"),
                    "sat_z": node.get("z"),
                }
            )

    return pd.DataFrame(flat)


def load_ue_positions(path: str | Path) -> pd.DataFrame:
    """
    Load UE positions.

    Input format:
        {"nodes": [{"id": ..., "name": "...",
                    "ecef": {"x": ..., "y": ..., "z": ...}}, ...],
         "time": ..., "timestamp": ...}
    """
    rows = read_jsonl(path)
    flat = []

    for r in rows:
        for node in r.get("nodes", []):
            ecef = node.get("ecef", {})
            flat.append(
                {
                    "timestamp": r.get("timestamp"),
                    "time": r.get("time"),
                    "ue_name": node.get("name"),
                    "ue_id": node.get("id"),
                    "ue_x": ecef.get("x"),
                    "ue_y": ecef.get("y"),
                    "ue_z": ecef.get("z"),
                }
            )

    return pd.DataFrame(flat)



def remove_invalid_times(
    df: pd.DataFrame,
    max_esbps: float = 10.0,
    min_esbps: float = 0.0,
    validity_columns: Optional[List[str]] = None,
    verbose: bool = True,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Remove complete decision timestamps containing invalid channel values."""
    if df.empty:
        return df.copy()

    df = df.copy()
    if time_col not in df.columns:
        raise ValueError(f"time_col={time_col!r} is not present in the dataframe")

    if validity_columns is None:
        validity_columns = [
            time_col,
            "distance_m",
            "elevation_deg",
            "rvt_s",
            "esbps",
        ]
        # Keep the secondary time representation under validation when available.
        if time_col != "time" and "time" in df.columns:
            validity_columns.insert(1, "time")
        for optional_col in ["snrdB", "pathloss", "fspl_db"]:
            if optional_col in df.columns:
                validity_columns.append(optional_col)

    # Avoid validating the same column twice.
    validity_columns = list(dict.fromkeys(validity_columns))
    missing_cols = [col for col in validity_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Cannot validate missing columns: {missing_cols}")

    invalid_row_mask = pd.Series(False, index=df.index)
    for col in validity_columns:
        values = pd.to_numeric(df[col], errors="coerce")
        invalid_row_mask |= values.isna()
        invalid_row_mask |= ~np.isfinite(values.to_numpy(dtype=float))

    es = pd.to_numeric(df["esbps"], errors="coerce")
    invalid_row_mask |= es.isna()
    invalid_row_mask |= ~np.isfinite(es.to_numpy(dtype=float))
    invalid_row_mask |= es > float(max_esbps)
    invalid_row_mask |= es < float(min_esbps)

    invalid_times = set(df.loc[invalid_row_mask, time_col].unique())
    n_rows_before = len(df)

    if verbose:
        print(
            "[remove_invalid_times] "
            f"invalid_rows={int(invalid_row_mask.sum())}, "
            f"removed_times={len(invalid_times)}/{df[time_col].nunique()}"
        )

    if invalid_times:
        df = df[~df[time_col].isin(invalid_times)].copy()

    if verbose:
        print(
            "[remove_invalid_times] "
            f"rows_before={n_rows_before}, rows_after={len(df)}"
        )

    if df.empty:
        return df.reset_index(drop=True)

    unique_times = sorted(df[time_col].unique())
    time_to_idx = {t: i for i, t in enumerate(unique_times)}
    df["time_idx"] = df[time_col].map(time_to_idx).astype(int)
    return df.reset_index(drop=True)


def build_ilcho_dataframe(
    measurement_path: str | Path,
    sat_position_path: Optional[str | Path] = None,
    ue_position_path: Optional[str | Path] = None,
    min_elevation_deg: float = 30.0,
    use_only_complete_ue_times: bool = False,
    remove_times_with_invalid_values: bool = True,
    max_esbps: float = 10.0,
    min_esbps: float = 0.0,
    invalid_value_columns: Optional[List[str]] = None,
    n_candidates: int | None = None,
    verbose_filter: bool = True,
    candidate_order: str = "distance",
    cut_candidates_in_loader: bool = False,
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """
    Build the dataframe used by the environment.

    Important:
    - The measurement log is the source of decision timestamps, because it contains
      the actual channel values used for RL.
    - Satellite and UE position logs may contain extra timestamps. They are merged
      with left joins, so missing/common timestamps do not break the environment.
    - If use_only_complete_ue_times=True, keep only times where all UEs have at
      least one measurement. For RL experiments, False is usually better because
      the env can handle missing UE observations as outage/no valid candidate.
    """
    df = load_measurements(
        measurement_path,
        min_elevation_deg=min_elevation_deg,
        n_candidates=n_candidates,
        candidate_order=candidate_order,
        cut_candidates_in_loader=cut_candidates_in_loader,
        time_col = time_col,
    )
    
    #diagnose_invalid_rows(df)

    
    if sat_position_path is not None:
        sat_df = load_sat_positions(sat_position_path)
        if not sat_df.empty:
            df = df.merge(
                sat_df,
                on=["timestamp", "gnb_name"],
                how="left",
                suffixes=("", "_satpos"),
            )

    if ue_position_path is not None:
        ue_df = load_ue_positions(ue_position_path)
        if not ue_df.empty:
            df = df.merge(
                ue_df,
                on=["timestamp", "ue_name"],
                how="left",
                suffixes=("", "_uepos"),
            )

    if remove_times_with_invalid_values:
        df = remove_invalid_times(
            df=df,
            max_esbps=max_esbps,
            min_esbps=min_esbps,
            validity_columns=invalid_value_columns,
            verbose=verbose_filter,
            time_col=time_col,
        )

    if df.empty:
        raise ValueError(
            "All timestamps were removed by the invalid-value filter. "
            "Relax max_esbps/min_esbps, adjust invalid_value_columns, or set "
            "remove_times_with_invalid_values=False for debugging."
        )

    if use_only_complete_ue_times:
        df = filter_times_with_min_ues(
            df,
            min_ues=None,
            require_all_ues=True,
            require_accessible=False,
            verbose=verbose_filter,
            time_col=time_col,
        )

        if df.empty:
            raise ValueError("All timestamps were removed by use_only_complete_ue_times=True.")
    else:
        # Preserve incomplete timestamps. The environment already returns a zero
        # observation/no-candidate event for a UE that is absent at a timestamp.
        unique_times = sorted(df[time_col].unique())
        time_to_idx = {t: i for i, t in enumerate(unique_times)}
        df["time_idx"] = df[time_col].map(time_to_idx).astype(int)

    return df.sort_values(
        ["time_idx", "ue_name", "candidate_rank"]
    ).reset_index(drop=True)


# ---------------------------------------------------------------------
# PettingZoo ParallelEnv
# ---------------------------------------------------------------------

class ILCHOPettingZooEnv(ParallelEnv):
    """
    ILCHO-like PettingZoo ParallelEnv with persistent-but-updatable CHO target.

    Design used here:
        agent = UE
        one environment step = one simulation timestamp
        action = select/update the prepared target satellite for this UE

    CHO logic:
        1) The action selects a valid accessible candidate and stores it as
           prepared_target[UE].
        2) If the distance-based execution condition is true,
              d_target < d_serving - distance_offset_m,
           the environment attempts to execute the HO to the prepared target.
        3) If the condition is false, the serving satellite is maintained and
           the prepared target persists for future timestamps.
        4) Reward is returned at every timestamp using the resulting serving
           link quality, plus penalties for HO, HOF, outage, invalid actions,
           and optional prepared-target reconfiguration.
    """

    metadata = {"name": "ilcho_compact_es_reward_v1", "render_modes": []}

    def __init__(
        self,
        df: pd.DataFrame,
        n_candidates: int = 5,
        max_channels_per_sat: int = 8,
        load_ratio_invalid_threshold: float = 0.70,
        distance_offset_m: float = 0.0,
        reward_mode: str = "sigmoid_ilcho",
        reward_scope: str = "global",
        flatten_obs: bool = True,
        normalize: bool = True,
        missing_obs_is_outage: bool = True,
        invalid_action_penalty: float = -2.0,
        outage_penalty: float = -3.0,
        hof_penalty: float = -2.0,
        attach_failure_penalty: float = -3.0,
        forced_reconnect_failure_penalty: float = -3.0,
        ho_penalty: float = -0.2,
        preparation_change_penalty: float = 0.0,
        # Parameters used by reward_mode="sigmoid_ilcho".
        es_sigmoid_center: Optional[float] = None,
        es_sigmoid_scale: float = 1.0,
        rvt_sigmoid_center: Optional[float] = None,
        rvt_sigmoid_scale: float = 1.0,
        es_weight: float = 1.0,
        rvt_weight: float = 0.3,
        # Parameters used by reward_mode="es_smooth".
        es_reward_max: float = 7.0,
        es_reward_weight: float = 0.5,
        prep_reward_weight: float = 0.2,
        ho_gain_weight: float = 0.5,
        ho_cost: float = 0.1,
        hof_cost: float = 0.6,
        outage_cost: float = 0.4,
        invalid_action_cost: float = 1.5,
        zero_es_on_hof: bool = True,
        prep_sigmoid_scale: float = 1.0,
        time_col: str = "timestamp",
        type_env: str = "compact_cho",
        # Optional experimental action representation. If enabled, each agent
        # receives a Box([-1, 1]) action and the scalar is quantized to a
        # candidate index before applying the usual CHO logic.
        use_continuous_actions: bool = False,
        # Debugging/logging options.
        debug_mode: bool = False,
        debug_print_every: int = 1,
        debug_log_path: Optional[str | Path] = None,
        debug_agent_filter: Optional[List[str]] = None,
        keep_debug_events: bool = True,
        debug_max_events: int = 200_000,
        debug_raise_on_invariant_error: bool = False,
        validate_invariants: bool = False,
        copy_df: bool = False,
    ):
        super().__init__()

        self.time_col = time_col
        # Avoid copying the cached dataframe in every RLlib worker/environment.
        # If delta_distance_m is missing, the environment must create it, so a
        # local copy is still required to avoid mutating the shared dataframe.
        self.df = df.copy() if (bool(copy_df) or "delta_distance_m" not in df.columns) else df
        self.copy_df = bool(copy_df)
        self.n_candidates = int(n_candidates)
        self.max_channels_per_sat = int(max_channels_per_sat)
        self.load_ratio_invalid_threshold = float(load_ratio_invalid_threshold)
        if not np.isfinite(self.load_ratio_invalid_threshold):
            raise ValueError("load_ratio_invalid_threshold must be finite")
        if self.load_ratio_invalid_threshold < 0.0 or self.load_ratio_invalid_threshold > 1.0:
            raise ValueError("load_ratio_invalid_threshold must be in [0, 1]")
        self.distance_offset_m = float(distance_offset_m)
        self.reward_mode = str(reward_mode)
        self.reward_scope = str(reward_scope)
        self.flatten_obs = bool(flatten_obs)
        self.normalize = bool(normalize)
        self.missing_obs_is_outage = bool(missing_obs_is_outage)

        self.invalid_action_penalty = float(invalid_action_penalty)
        self.outage_penalty = float(outage_penalty)
        self.hof_penalty = float(hof_penalty)
        self.attach_failure_penalty = float(attach_failure_penalty)
        self.forced_reconnect_failure_penalty = float(forced_reconnect_failure_penalty)
        self.ho_penalty = float(ho_penalty)
        self.preparation_change_penalty = float(preparation_change_penalty)

        self.es_sigmoid_center = es_sigmoid_center
        self.es_sigmoid_scale = float(es_sigmoid_scale)
        self.rvt_sigmoid_center = rvt_sigmoid_center
        self.rvt_sigmoid_scale = float(rvt_sigmoid_scale)
        self.es_weight = float(es_weight)
        self.rvt_weight = float(rvt_weight)

        # Smooth ES-based reward parameters. This reward can use ES as the QoS
        # objective even when ES is intentionally not exposed in the agent observation.
        self.es_reward_max = float(es_reward_max)
        self.es_reward_weight = float(es_reward_weight)
        self.prep_reward_weight = float(prep_reward_weight)
        self.ho_gain_weight = float(ho_gain_weight)
        self.ho_cost = float(ho_cost)
        self.hof_cost = float(hof_cost)
        self.outage_cost = float(outage_cost)
        self.invalid_action_cost = float(invalid_action_cost)
        self.zero_es_on_hof = bool(zero_es_on_hof)
        self.prep_sigmoid_scale = float(prep_sigmoid_scale)
        self.last_reward_components: Dict[str, Dict[str, float]] = {}
        # HOF penalty applied to the measured ES only for the transition timestamp.
        # The serving satellite remains unchanged, so the next timestamp naturally
        # goes back to using the old serving link quality.
        self.hof_es_zero_time_by_agent: Dict[str, float] = {}

        self.debug_mode = bool(debug_mode)
        self.debug_print_every = max(1, int(debug_print_every))
        self.debug_log_path = Path(debug_log_path) if debug_log_path is not None else None
        self.debug_agent_filter = set(debug_agent_filter) if debug_agent_filter else None
        self.keep_debug_events = bool(keep_debug_events)
        self.debug_max_events = int(debug_max_events)
        self.debug_raise_on_invariant_error = bool(debug_raise_on_invariant_error)
        self.validate_invariants = bool(validate_invariants)
        self.debug_events: List[Dict[str, Any]] = []
        self.last_step_events: List[Dict[str, Any]] = []
        self.last_invariant_errors: List[str] = []
        self.episode_debug_summary: Dict[str, int] = Counter()

        if self.debug_log_path is not None:
            self.debug_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.debug_log_path.write_text("", encoding="utf-8")

        self.ue_names = sorted(self.df["ue_name"].unique())
        self.possible_agents = list(self.ue_names)
        self.agents: List[str] = []

        self.timestamps = sorted(self.df[self.time_col].unique())
        self.time_to_idx = {t: i for i, t in enumerate(self.timestamps)}
        self.episode_limit = len(self.timestamps)
        self.type_env = str(type_env)
        self.use_continuous_actions = bool(use_continuous_actions)
        if self.type_env not in {"paper", "full", "compact_cho"}:
            raise ValueError("type_env must be 'paper', 'full', or 'compact_cho'")
        # Physical features from dataset + dynamic features from env.
        # compact_cho is the reduced observation proposed for CHO learning:
        #   [is_accessible, load_ratio, delta_distance_m, is_serving, is_prepared_target]
        # ES is intentionally omitted from this observation but may still be used by
        # reward_mode="es_smooth" as the QoS objective.
        if self.type_env == "paper":
            self.feature_columns = [
                "distance_m",
                "rvt_s",
                "load_ratio",
                "is_accessible",
            ]
        elif self.type_env == "compact_cho":
            self.feature_columns = [
                "is_accessible",
                "load_ratio",
                "delta_distance_m",
                "is_serving",
                "is_prepared_target",
            ]
        else:
            self.feature_columns = [
                "esbps",
                "distance_m",
                "delta_distance_m",
                "rvt_s",
                "elevation_deg",
                "load_ratio",
                "is_serving",
                "is_prepared_target",
                "is_accessible",
            ]
        self.n_features = len(self.feature_columns)

        obs_shape = (
            (self.n_candidates * self.n_features,)
            if self.flatten_obs
            else (self.n_candidates, self.n_features)
        )

        self.observation_spaces = {
            agent: spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=obs_shape,
                dtype=np.float32,
            )
            for agent in self.possible_agents
        }

        if self.use_continuous_actions:
            self.action_spaces = {
                agent: spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(1,),
                    dtype=np.float32,
                )
                for agent in self.possible_agents
            }
        else:
            self.action_spaces = {
                agent: spaces.Discrete(self.n_candidates)
                for agent in self.possible_agents
            }

        self.current_t_idx = 0
        self.current_serving: Dict[str, Optional[str]] = {}
        self.prepared_target: Dict[str, Optional[str]] = {}
        self.sat_load: Counter = Counter()

        self._add_delta_distance()
        self._build_indices()
        self._build_normalization_stats()
        self._init_reward_defaults()

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def candidate_index_to_continuous_action(self, action_idx: int) -> np.ndarray:
        """Return the center value in [-1, 1] that maps to a candidate index.

        This helper is useful for running discrete baseline policies while
        use_continuous_actions=True. For example, candidate 0 maps close to
        -1 and candidate n_candidates-1 maps close to +1.
        """
        idx = int(np.clip(int(action_idx), 0, self.n_candidates - 1))
        bin_width = 2.0 / max(self.n_candidates, 1)
        value = -1.0 + (idx + 0.5) * bin_width
        value = float(np.clip(value, -1.0, 1.0))
        return np.asarray([value], dtype=np.float32)

    def _continuous_action_to_discrete(self, raw_action: Any) -> Tuple[int, float]:
        """Quantize a scalar continuous action in [-1, 1] to a candidate index.

        The interval [-1, 1] is split into n_candidates uniform bins. The
        returned index is then used by the original discrete CHO logic.
        """
        arr = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        value = -1.0 if arr.size == 0 else float(arr[0])
        if not np.isfinite(value):
            value = -1.0
        value = float(np.clip(value, -1.0, 1.0))

        scaled = ((value + 1.0) / 2.0) * self.n_candidates
        action_idx = int(np.floor(scaled))
        action_idx = int(np.clip(action_idx, 0, self.n_candidates - 1))
        return action_idx, value

    def _discrete_action_to_discrete(self, raw_action: Any) -> Tuple[int, int]:
        """Parse a normal discrete action robustly."""
        arr = np.asarray(raw_action).reshape(-1)
        value = 0 if arr.size == 0 else int(arr[0])
        return value, value

    def _parse_agent_action(self, raw_action: Any) -> Tuple[int, Any]:
        """Return (candidate_index, logged_raw_action)."""
        if self.use_continuous_actions:
            return self._continuous_action_to_discrete(raw_action)
        return self._discrete_action_to_discrete(raw_action)

    def _init_reward_defaults(self) -> None:
        if self.es_sigmoid_center is None and "esbps" in self.df.columns:
            self.es_sigmoid_center = float(self.df["esbps"].median())
        if self.rvt_sigmoid_center is None and "rvt_s" in self.df.columns:
            self.rvt_sigmoid_center = float(self.df["rvt_s"].median())
        if self.es_sigmoid_scale <= 0:
            self.es_sigmoid_scale = 1.0
        if self.rvt_sigmoid_scale <= 0:
            self.rvt_sigmoid_scale = 1.0

    def _json_safe(self, value: Any) -> Any:
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.ndarray,)):
            return value.tolist()
        if isinstance(value, Counter):
            return dict(value)
        if isinstance(value, Path):
            return str(value)
        return value

    def _record_debug_event(self, event: Dict[str, Any]) -> None:
        if self.debug_agent_filter is not None and event.get("agent") not in self.debug_agent_filter:
            return

        safe_event = {k: self._json_safe(v) for k, v in event.items()}

        if self.keep_debug_events and len(self.debug_events) < self.debug_max_events:
            self.debug_events.append(safe_event)

        if self.debug_log_path is not None:
            with open(self.debug_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(safe_event, ensure_ascii=False) + "\n")

    def _print_step_summary(self, step_events: List[Dict[str, Any]]) -> None:
        if not self.debug_mode:
            return
        if self.current_t_idx % self.debug_print_every != 0:
            return

        def count_true(key: str) -> int:
            return sum(int(bool(e.get(key, False))) for e in step_events)

        idx = self.current_t_idx
        time_value = self.timestamps[idx]
        summary = {
            "time_idx": idx,
            "time": time_value,
            "agents": len(step_events),
            "prep_changed": count_true("preparation_changed"),
            "exec_true": count_true("execution_condition"),
            "accepted": count_true("accepted"),
            "cho_attempt": count_true("cho_execution_attempt"),
            "cho_success": count_true("cho_success"),
            "cho_failure": count_true("cho_failure"),
            "attach_attempt": count_true("attach_attempt"),
            "attach_failure": count_true("attach_failure"),
            "forced_attempt": count_true("forced_reconnect_attempt"),
            "forced_failure": count_true("forced_reconnect_failure"),
            "hof": count_true("hof"),
            "outage": count_true("outage"),
            "invalid": count_true("invalid_action"),
            "no_candidate": count_true("no_candidate"),
            "serving_none": sum(int(e.get("serving_after") is None) for e in step_events),
        }
        print("[ILCHO-DEBUG step] " + " ".join(f"{k}={v}" for k, v in summary.items()))

    def _validate_step_invariants(
        self,
        step_events: List[Dict[str, Any]],
        time_value: float,
    ) -> List[str]:
        """Check internal consistency after one environment transition."""
        errors: List[str] = []

        expected_load = Counter(
            sat for sat in self.current_serving.values() if sat is not None
        )
        if expected_load != self.sat_load:
            errors.append(
                f"sat_load mismatch: stored={dict(self.sat_load)} "
                f"expected={dict(expected_load)}"
            )

        max_allowed_load = self._max_load_allowed_by_ratio()
        overloaded = {
            sat: load for sat, load in self.sat_load.items()
            if load > max_allowed_load
        }
        if overloaded:
            errors.append(
                f"load-ratio threshold exceeded: {overloaded}, "
                f"load_limit={max_allowed_load}, "
                f"ratio_threshold={self.load_ratio_invalid_threshold}"
            )

        returned_rewards = [float(e["reward_returned"]) for e in step_events]
        if self.reward_scope == "global" and returned_rewards:
            if not np.allclose(returned_rewards, returned_rewards[0]):
                errors.append("global reward differs between agents")

        for e in step_events:
            agent = str(e["agent"])
            reason = e.get("execution_reason")
            accepted = bool(e.get("accepted"))
            failed = bool(e.get("failed_capacity_or_target"))
            success = any(bool(e.get(k)) for k in (
                "cho_success", "attach_success", "forced_reconnect_success"
            ))
            failure = any(bool(e.get(k)) for k in (
                "cho_failure", "attach_failure", "forced_reconnect_failure"
            ))

            if accepted != success:
                errors.append(
                    f"{agent}: accepted={accepted} but success_flags={success}"
                )
            if failed != failure:
                errors.append(
                    f"{agent}: failed={failed} but failure_flags={failure}"
                )
            if accepted and failed:
                errors.append(f"{agent}: execution accepted and failed simultaneously")

            if accepted:
                expected_target = e.get("prepared_after_action")
                if e.get("serving_after") != expected_target:
                    errors.append(
                        f"{agent}: accepted target={expected_target!r}, "
                        f"serving_after={e.get('serving_after')!r}"
                    )
                if e.get("prepared_after_step") is not None:
                    errors.append(f"{agent}: accepted target was not consumed")

            if failed and e.get("prepared_after_step") is not None:
                errors.append(f"{agent}: failed target was not cleared")

            d_target = e.get("d_target_m")
            d_serving = e.get("d_serving_m")
            if d_target is not None and d_serving is not None:
                condition = float(d_target) < (
                    float(d_serving) - float(self.distance_offset_m)
                )
                if reason == "distance_condition_true" and not condition:
                    errors.append(
                        f"{agent}: distance condition marked true but "
                        f"{d_target} !< {d_serving} - {self.distance_offset_m}"
                    )
                if reason == "distance_condition_false" and condition:
                    errors.append(
                        f"{agent}: distance condition marked false but it is true"
                    )

            serving_after = e.get("serving_after")
            outage = bool(e.get("outage"))
            if not outage:
                if serving_after is None:
                    errors.append(f"{agent}: no outage but serving_after is None")
                elif not self._is_sat_accessible(time_value, agent, serving_after):
                    errors.append(
                        f"{agent}: no outage but serving {serving_after!r} "
                        "is inaccessible at transition time"
                    )
            elif serving_after is not None and self._is_sat_accessible(
                time_value, agent, serving_after
            ):
                errors.append(
                    f"{agent}: outage=True while serving {serving_after!r} "
                    "is still accessible"
                )

        return errors

    def _max_load_allowed_by_ratio(self) -> int:
        """Maximum integer load allowed by the load-ratio validity rule.

        A satellite is considered selectable only while its current load ratio is
        <= load_ratio_invalid_threshold. During capacity arbitration, the final
        accepted load must also respect this integer limit. For example, with
        max_channels_per_sat=8 and threshold=0.70, the maximum accepted load is
        floor(8 * 0.70) = 5.
        """
        max_channels = max(int(self.max_channels_per_sat), 1)
        return int(min(max_channels, np.floor(max_channels * self.load_ratio_invalid_threshold + 1e-12)))

    def _sat_load_ratio(self, sat_name: str, load_counter: Optional[Counter] = None) -> float:
        """Return the current load ratio for a satellite."""
        loads = self.sat_load if load_counter is None else load_counter
        return float(loads[str(sat_name)] / max(self.max_channels_per_sat, 1))

    def _is_sat_load_valid(self, sat_name: str, load_counter: Optional[Counter] = None) -> bool:
        """True when the current satellite load ratio is not above the threshold."""
        return bool(self._sat_load_ratio(str(sat_name), load_counter) <= self.load_ratio_invalid_threshold + 1e-12)

    def _projected_load_for_action(
        self,
        sat_name: str,
        ue_name: str,
        load_counter: Optional[Counter] = None,
    ) -> int:
        """Load on sat_name if ue_name selects it as a new target.

        If the UE is already served by that satellite, the action is a no-op for
        the load and does not add one more channel. Otherwise, selecting the
        satellite as a target consumes one additional load unit.
        """
        loads = self.sat_load if load_counter is None else load_counter
        sat_name = str(sat_name)
        current_load = int(loads[sat_name])
        if self.current_serving.get(ue_name) == sat_name:
            return current_load
        return current_load + 1

    def _is_sat_load_valid_for_action(
        self,
        sat_name: str,
        ue_name: str,
        load_counter: Optional[Counter] = None,
    ) -> bool:
        """True when selecting sat_name would keep load_ratio <= threshold."""
        return bool(self._projected_load_for_action(sat_name, ue_name, load_counter) <= self._max_load_allowed_by_ratio())

    def _is_candidate_row_valid_for_action(
        self,
        time_value: float,
        ue_name: str,
        candidate: Optional[pd.Series],
    ) -> bool:
        """Action-level validity: physical accessibility and load ratio <= threshold."""
        if candidate is None:
            return False
        if int(candidate.get("is_accessible", 0)) != 1:
            return False
        sat_name = str(candidate.get("gnb_name"))
        return self._is_sat_load_valid_for_action(sat_name, ue_name)

    def _is_sat_selectable(
        self,
        time_value: float,
        ue_name: str,
        sat_name: str,
    ) -> bool:
        """True when a satellite can be selected as a target now.

        This is stricter than physical accessibility: a satellite must be present
        and accessible in the measurement table and selecting it must keep the
        projected load_ratio <= load_ratio_invalid_threshold. Existing serving links are still checked
        with _is_sat_accessible(), so this rule mainly affects preparation,
        action masks and new accepted targets.
        """
        if not self._is_sat_accessible(time_value, ue_name, sat_name):
            return False
        return self._is_sat_load_valid_for_action(str(sat_name), ue_name)

    def get_candidate_debug_table(
        self,
        agent: str,
        time_idx: Optional[int] = None,
    ) -> pd.DataFrame:
        """Return the action-visible candidate table for one UE and timestamp."""
        if time_idx is None:
            time_idx = min(self.current_t_idx, self.episode_limit - 1)
        if time_idx < 0 or time_idx >= self.episode_limit:
            raise IndexError(f"time_idx={time_idx} outside the episode")

        time_value = self.timestamps[time_idx]
        group = self.data_by_time_ue.get((time_value, agent))
        columns = [
            "candidate_rank", "gnb_name", "is_accessible", "load_valid",
            "is_valid_action", "is_serving", "is_prepared_target",
            "distance_m", "esbps", "rvt_s", "elevation_deg", "load",
            "load_ratio", "projected_load", "projected_load_ratio",
            "load_ratio_invalid_threshold",
        ]
        if group is None or group.empty:
            return pd.DataFrame(columns=columns)

        table = (
            group.sort_values("candidate_rank")
            .head(self.n_candidates)
            .copy()
        )
        table["is_serving"] = (
            table["gnb_name"].astype(str) == str(self.current_serving.get(agent))
        ).astype(int)
        table["is_prepared_target"] = (
            table["gnb_name"].astype(str) == str(self.prepared_target.get(agent))
        ).astype(int)
        table["load"] = table["gnb_name"].map(
            lambda sat: int(self.sat_load[str(sat)])
        )
        table["load_ratio"] = table["load"] / max(self.max_channels_per_sat, 1)
        table["load_valid"] = table["load_ratio"].le(self.load_ratio_invalid_threshold + 1e-12).astype(int)
        table["projected_load"] = table["gnb_name"].map(
            lambda sat: self._projected_load_for_action(str(sat), agent)
        )
        table["projected_load_ratio"] = table["projected_load"] / max(self.max_channels_per_sat, 1)
        table["is_valid_action"] = table.apply(
            lambda row: int(
                int(row["is_accessible"]) == 1
                and self._is_sat_load_valid_for_action(str(row["gnb_name"]), agent)
            ),
            axis=1,
        )
        table["load_ratio_invalid_threshold"] = self.load_ratio_invalid_threshold

        for col in columns:
            if col not in table.columns:
                table[col] = np.nan
        return table[columns].reset_index(drop=True)

    def get_debug_dataframe(self) -> pd.DataFrame:
        """Return accumulated per-agent transition logs as a DataFrame."""
        return pd.DataFrame(self.debug_events)

    def get_avail_actions(self) -> np.ndarray:
        """
        EPyMARL/QMIX-friendly action mask.

        Shape: [n_agents, n_actions]. The row order follows possible_agents.
        """
        if self.current_t_idx >= self.episode_limit:
            return np.ones((len(self.possible_agents), self.n_candidates), dtype=np.int8)
        time_value = self.timestamps[self.current_t_idx]
        return np.stack([
            self._get_action_mask(time_value, agent)
            for agent in self.possible_agents
        ]).astype(np.int8)

    def _build_indices(self) -> None:
        """Build fast lookup structures used during rollouts.

        The original implementation kept pandas groups and repeatedly called
        sort_values/head/iterrows inside step-time methods. During PPO rollout
        this becomes expensive because those methods are called for every UE at
        every timestamp. Here we cache both the full group and the action-visible
        top-N group once, and store link-level rows as plain dictionaries.
        """
        self.data_by_time_ue_all: Dict[Tuple[float, str], pd.DataFrame] = {}
        self.data_by_time_ue_topn: Dict[Tuple[float, str], pd.DataFrame] = {}
        self.data_by_time_ue_sat: Dict[Tuple[float, str, str], Dict[str, Any]] = {}

        for (time_value, ue_name), group in self.df.groupby(
            [self.time_col, "ue_name"],
            sort=False,
        ):
            group = group.sort_values("candidate_rank").reset_index(drop=True)
            key = (time_value, ue_name)
            self.data_by_time_ue_all[key] = group
            self.data_by_time_ue_topn[key] = group.head(self.n_candidates).reset_index(drop=True)

            # itertuples + dict is substantially lighter than storing pd.Series.
            for row in group.itertuples(index=False):
                sat_name = str(getattr(row, "gnb_name"))
                self.data_by_time_ue_sat[(time_value, ue_name, sat_name)] = {
                    "gnb_name": sat_name,
                    "distance_m": float(getattr(row, "distance_m", 0.0)),
                    "delta_distance_m": float(getattr(row, "delta_distance_m", 0.0)),
                    "esbps": float(getattr(row, "esbps", 0.0)),
                    "rvt_s": float(getattr(row, "rvt_s", 0.0)),
                    "elevation_deg": float(getattr(row, "elevation_deg", 0.0)),
                    "is_accessible": int(getattr(row, "is_accessible", 0)),
                }

        # Backward-compatible name used by baselines/debug utilities. It now
        # points to the action-visible top-N groups. Use data_by_time_ue_all
        # if a future method needs all candidates.
        self.data_by_time_ue = self.data_by_time_ue_topn

    def _add_delta_distance(self) -> None:
        if "delta_distance_m" in self.df.columns:
            return

        self.df = self.df.sort_values(["ue_name", "gnb_name", "time_idx"]).copy()
        self.df["delta_distance_m"] = (
            self.df.groupby(["ue_name", "gnb_name"])["distance_m"].diff().fillna(0.0)
        )
        self.df = self.df.sort_values(["time_idx", "ue_name", "candidate_rank"]).reset_index(drop=True)
        # Indices are rebuilt by the constructor immediately after this method.
        # If this method is called manually after construction, call _build_indices().

    def _build_normalization_stats(self) -> None:
        self.norm_stats: Dict[str, Tuple[float, float]] = {}

        for col in ["esbps", "distance_m", "delta_distance_m", "rvt_s", "elevation_deg"]:
            if col not in self.df.columns:
                continue
            mean = float(self.df[col].mean())
            std = float(self.df[col].std())
            if std == 0.0 or np.isnan(std):
                std = 1.0
            self.norm_stats[col] = (mean, std)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
        else:
            self.np_random = np.random.default_rng()

        self.agents = self.possible_agents[:]
        self.current_t_idx = 0

        self.current_serving = self._initialize_serving()
        self.prepared_target = {agent: None for agent in self.possible_agents}
        self.sat_load = Counter(
            sat for sat in self.current_serving.values()
            if sat is not None
        )
        self.episode_debug_summary = Counter()
        self.last_step_events = []
        self.last_invariant_errors = []
        self.last_reward_components = {}
        self.hof_es_zero_time_by_agent = {}
        self.debug_events = [] if self.keep_debug_events else self.debug_events

        observations = self._get_all_observations()
        infos = self._get_all_infos(extra={})

        if self.debug_mode:
            print(
                "[ILCHO-DEBUG reset] "
                f"agents={len(self.agents)} "
                f"episode_limit={self.episode_limit} "
                f"initial_no_serving={sum(v is None for v in self.current_serving.values())} "
                f"initial_load={dict(self.sat_load)}"
            )

        return observations, infos

    def step(self, actions: Dict[str, Any]):
        if not self.agents:
            return {}, {}, {}, {}, {}

        transition_time_idx = self.current_t_idx
        time_value = self.timestamps[transition_time_idx]
        serving_before = dict(self.current_serving)
        prepared_before = dict(self.prepared_target)
        load_before = Counter(self.sat_load)

        selected_targets: Dict[str, Optional[str]] = {}
        prepared_after_action: Dict[str, Optional[str]] = {}
        preparation_changed: Dict[str, bool] = {agent: False for agent in self.agents}
        prepared_target_expired: Dict[str, bool] = {agent: False for agent in self.agents}
        desired_handover: Dict[str, bool] = {agent: False for agent in self.agents}
        invalid_action: Dict[str, bool] = {agent: False for agent in self.agents}
        no_candidate: Dict[str, bool] = {agent: False for agent in self.agents}
        execution_condition: Dict[str, bool] = {agent: False for agent in self.agents}
        execution_reason: Dict[str, str] = {agent: "not_checked" for agent in self.agents}
        d_target_map: Dict[str, Optional[float]] = {agent: None for agent in self.agents}
        d_serving_map: Dict[str, Optional[float]] = {agent: None for agent in self.agents}
        raw_action_map: Dict[str, Any] = {}
        quantized_action_map: Dict[str, int] = {}

        # 1) Action = select/update prepared target.
        #    If use_continuous_actions=True, the raw scalar in [-1, 1] is first
        #    quantized to the candidate index used by the original CHO logic.
        default_action = np.asarray([-1.0], dtype=np.float32) if self.use_continuous_actions else 0
        for agent in self.agents:
            action, raw_action_value = self._parse_agent_action(actions.get(agent, default_action))
            raw_action_map[agent] = raw_action_value
            quantized_action_map[agent] = int(action)
            candidate = self._get_candidate(time_value, agent, action)
            has_candidate = self._has_accessible_candidate(time_value, agent)
            no_candidate[agent] = not has_candidate

            old_prepared = self.prepared_target.get(agent)
            selected_target = None
            candidate_is_valid = self._is_candidate_row_valid_for_action(
                time_value=time_value,
                ue_name=agent,
                candidate=candidate,
            )

            if not candidate_is_valid:
                if has_candidate:
                    invalid_action[agent] = True
                # Invalid action does not erase a previously prepared valid target.
                selected_targets[agent] = None
            else:
                selected_target = str(candidate["gnb_name"])
                selected_targets[agent] = selected_target
                if selected_target != old_prepared:
                    self.prepared_target[agent] = selected_target
                    preparation_changed[agent] = True

            prepared_after_action[agent] = self.prepared_target.get(agent)

        # 2) Validate persistent prepared target and check distance-based execution.
        for agent in self.agents:
            target_sat = self.prepared_target.get(agent)
            serving_sat = self.current_serving.get(agent)

            if target_sat is not None and not self._is_sat_selectable(time_value, agent, target_sat):
                # A previously prepared target can leave the candidate/accessibility set
                # or become invalid because its load_ratio is now above the threshold.
                self.prepared_target[agent] = None
                target_sat = None
                prepared_target_expired[agent] = True
                execution_reason[agent] = "prepared_target_expired_inaccessible_or_overloaded"

            if target_sat is None:
                execution_reason[agent] = execution_reason[agent] if prepared_target_expired[agent] else "no_prepared_target"
                continue

            if serving_sat is None:
                # Treat as an attach/recovery attempt rather than a normal HO.
                desired_handover[agent] = True
                execution_condition[agent] = True
                execution_reason[agent] = "no_serving_attach_to_prepared_target"
                d_target_map[agent] = self._get_distance_to_sat(time_value, agent, target_sat)
                continue

            if target_sat == serving_sat:
                execution_reason[agent] = "prepared_target_is_current_serving"
                continue

            d_target = self._get_distance_to_sat(time_value, agent, target_sat)
            d_serving = self._get_distance_to_sat(time_value, agent, serving_sat)
            d_target_map[agent] = d_target
            d_serving_map[agent] = d_serving

            if d_serving is None or not self._is_sat_accessible(time_value, agent, serving_sat):
                desired_handover[agent] = True
                execution_condition[agent] = True
                execution_reason[agent] = "serving_missing_or_inaccessible"
            elif d_target is None:
                execution_reason[agent] = "target_distance_missing"
            else:
                condition = d_target < d_serving - self.distance_offset_m
                execution_condition[agent] = bool(condition)
                desired_handover[agent] = bool(condition)
                execution_reason[agent] = "distance_condition_true" if condition else "distance_condition_false"

        # 3) Resolve simultaneous capacity conflicts for the UEs whose CHO execution fired.
        accepted, failed = self._resolve_capacity(
            time_value=time_value,
            execution_targets=dict(self.prepared_target),
            desired_handover=desired_handover,
        )

        # 4) Update serving satellites and separate execution/error types.
        #
        # Distinctions used in the logs/metrics:
        #   - CHO execution: normal CHO fired by the distance condition.
        #   - attach: UE had no serving satellite and tries to attach to prepared target.
        #   - forced reconnect: old serving exists but is missing/inaccessible, so the UE
        #     tries to recover using the prepared target.
        #
        # Only failed CHO executions are counted as HOF. Attach/reconnect failures are
        # kept as separate counters and may also produce outage.
        ho_success = {agent: False for agent in self.agents}  # backward-compatible alias for cho_success
        attach_success = {agent: False for agent in self.agents}
        forced_reconnect_success = {agent: False for agent in self.agents}

        cho_execution_attempt = {agent: False for agent in self.agents}
        cho_success = {agent: False for agent in self.agents}
        cho_failure = {agent: False for agent in self.agents}

        attach_attempt = {agent: False for agent in self.agents}
        attach_failure = {agent: False for agent in self.agents}

        forced_reconnect_attempt = {agent: False for agent in self.agents}
        forced_reconnect_failure = {agent: False for agent in self.agents}

        hof = {agent: False for agent in self.agents}
        outage = {agent: False for agent in self.agents}

        for agent in self.agents:
            reason = execution_reason.get(agent, "not_checked")

            if desired_handover.get(agent, False):
                if reason == "distance_condition_true":
                    cho_execution_attempt[agent] = True
                elif reason == "no_serving_attach_to_prepared_target":
                    attach_attempt[agent] = True
                elif reason == "serving_missing_or_inaccessible":
                    forced_reconnect_attempt[agent] = True

            if agent in accepted:
                new_sat = accepted[agent]

                if reason == "distance_condition_true":
                    cho_success[agent] = True
                    ho_success[agent] = True
                elif reason == "no_serving_attach_to_prepared_target":
                    attach_success[agent] = True
                elif reason == "serving_missing_or_inaccessible":
                    forced_reconnect_success[agent] = True
                else:
                    # Fallback for unexpected accepted execution reasons.
                    ho_success[agent] = serving_before.get(agent) is not None
                    attach_success[agent] = serving_before.get(agent) is None

                self.current_serving[agent] = new_sat
                # After HO/attach/reconnect completion, the prepared target has been consumed.
                self.prepared_target[agent] = None

            elif agent in failed:
                if reason == "distance_condition_true":
                    cho_failure[agent] = True
                    hof[agent] = True
                elif reason == "no_serving_attach_to_prepared_target":
                    attach_failure[agent] = True
                elif reason == "serving_missing_or_inaccessible":
                    forced_reconnect_failure[agent] = True
                else:
                    # Conservative fallback: only count as HOF if there was a valid serving before.
                    if serving_before.get(agent) is not None:
                        cho_failure[agent] = True
                        hof[agent] = True
                    else:
                        attach_failure[agent] = True

                # Failed execution consumes/invalidates the prepared target.
                self.prepared_target[agent] = None

            serving_sat = self.current_serving.get(agent)
            if serving_sat is None:
                outage[agent] = True
            elif not self._is_sat_accessible(time_value, agent, serving_sat):
                outage[agent] = True
                self.current_serving[agent] = None

            if invalid_action[agent] and self.current_serving.get(agent) is None:
                outage[agent] = True

        self.sat_load = Counter(
            sat for sat in self.current_serving.values()
            if sat is not None
        )

        # Apply a one-timestamp ES blackout after HOF. The serving satellite is
        # kept as before, but the effective ES seen by reward/metrics is zero
        # only for this transition timestamp.
        self.hof_es_zero_time_by_agent = {
            agent: time_value
            for agent in self.agents
            if self.zero_es_on_hof and bool(hof[agent])
        }

        # 5) Compute rewards from the resulting serving state at this timestamp.
        self.last_reward_components = {}
        individual_rewards = {
            agent: self._compute_individual_reward(
                time_value=time_value,
                agent=agent,
                serving_before=serving_before.get(agent),
                ho_success=ho_success[agent],
                attach_success=attach_success[agent],
                forced_reconnect_success=forced_reconnect_success[agent],
                hof=hof[agent],
                attach_failure=attach_failure[agent],
                forced_reconnect_failure=forced_reconnect_failure[agent],
                outage=outage[agent],
                invalid_action=invalid_action[agent],
                preparation_changed=preparation_changed[agent],
            )
            for agent in self.agents
        }

        global_reward = float(np.mean(list(individual_rewards.values())))
        rewards = (
            {agent: global_reward for agent in self.agents}
            if self.reward_scope == "global"
            else individual_rewards
        )

        # 6) Build debug events before advancing time.
        step_events: List[Dict[str, Any]] = []
        for agent in self.agents:
            event = {
                "time_idx": self.current_t_idx,
                "decision_time": time_value,
                "agent": agent,
                "action": int(quantized_action_map.get(agent, 0)),
                "quantized_action": int(quantized_action_map.get(agent, 0)),
                "raw_action": raw_action_map.get(agent),
                "action_mode": "continuous_quantized" if self.use_continuous_actions else "discrete",
                "mask": self._get_action_mask(time_value, agent),
                "mask_valid_count": int(self._get_action_mask(time_value, agent).sum()),
                "selected_target": selected_targets.get(agent),
                "serving_before": serving_before.get(agent),
                "prepared_before": prepared_before.get(agent),
                "prepared_after_action": prepared_after_action.get(agent),
                "prepared_after_step": self.prepared_target.get(agent),
                "preparation_changed": preparation_changed[agent],
                "prepared_target_expired": prepared_target_expired[agent],
                "desired_handover": desired_handover[agent],
                "execution_condition": execution_condition[agent],
                "execution_reason": execution_reason[agent],
                "d_target_m": d_target_map[agent],
                "d_serving_m": d_serving_map[agent],
                "distance_offset_m": self.distance_offset_m,
                "accepted": agent in accepted,
                "failed_capacity_or_target": agent in failed,
                "ho_success": ho_success[agent],
                "attach_success": attach_success[agent],
                "forced_reconnect_success": forced_reconnect_success[agent],
                "cho_execution_attempt": cho_execution_attempt[agent],
                "cho_success": cho_success[agent],
                "cho_failure": cho_failure[agent],
                "attach_attempt": attach_attempt[agent],
                "attach_failure": attach_failure[agent],
                "forced_reconnect_attempt": forced_reconnect_attempt[agent],
                "forced_reconnect_failure": forced_reconnect_failure[agent],
                "hof": hof[agent],
                "outage": outage[agent],
                "invalid_action": invalid_action[agent],
                "no_candidate": no_candidate[agent],
                "serving_after": self.current_serving.get(agent),
                "hof_es_zero_penalty": self._is_hof_es_zero_penalty_active(time_value, agent),
                "reward_individual": individual_rewards[agent],
                "reward_returned": rewards[agent],
                "reward_components": self.last_reward_components.get(agent, {}),
                "load_before": dict(load_before),
                "load_after": dict(self.sat_load),
            }
            step_events.append(event)

        if self.validate_invariants or self.debug_raise_on_invariant_error:
            self.last_invariant_errors = self._validate_step_invariants(
                step_events=step_events,
                time_value=time_value,
            )
        else:
            self.last_invariant_errors = []
        self.last_step_events = step_events

        for event in step_events:
            event["invariant_errors"] = list(self.last_invariant_errors)
            self._record_debug_event(event)

        if self.last_invariant_errors:
            print("[ILCHO-INVARIANT] " + " | ".join(self.last_invariant_errors))
            if self.debug_raise_on_invariant_error:
                raise AssertionError("; ".join(self.last_invariant_errors))

        for key in [
            "preparation_changed", "desired_handover", "accepted",
            "ho_success", "attach_success", "forced_reconnect_success",
            "cho_execution_attempt", "cho_success", "cho_failure",
            "attach_attempt", "attach_failure",
            "forced_reconnect_attempt", "forced_reconnect_failure",
            "hof", "outage", "invalid_action", "no_candidate",
            "prepared_target_expired",
        ]:
            self.episode_debug_summary[key] += sum(int(bool(e.get(key, False))) for e in step_events)
        self.episode_debug_summary["steps"] += 1

        self._print_step_summary(step_events)

        # 7) Advance time.
        self.current_t_idx += 1
        done = self.current_t_idx >= self.episode_limit

        terminations = {agent: done for agent in self.agents}
        truncations = {agent: False for agent in self.agents}

        if done:
            observations = {
                agent: np.zeros(self.observation_spaces[agent].shape, dtype=np.float32)
                for agent in self.agents
            }
        else:
            observations = self._get_all_observations()

        next_time_value = None if done else self.timestamps[self.current_t_idx]
        next_time_idx = None if done else self.current_t_idx

        infos = self._get_all_infos(
            extra={
                "selected_target": selected_targets,
                "raw_action": raw_action_map,
                "quantized_action": quantized_action_map,
                "action_mode": {
                    agent: "continuous_quantized" if self.use_continuous_actions else "discrete"
                    for agent in self.possible_agents
                },
                "prepared_before": prepared_before,
                "prepared_target": self.prepared_target,
                "preparation_changed": preparation_changed,
                "prepared_target_expired": prepared_target_expired,
                "desired_handover": desired_handover,
                "execution_condition": execution_condition,
                "execution_reason": execution_reason,
                "d_target_m": d_target_map,
                "d_serving_m": d_serving_map,
                "accepted": {agent: agent in accepted for agent in self.possible_agents},
                "ho_success": ho_success,
                "attach_success": attach_success,
                "forced_reconnect_success": forced_reconnect_success,
                "cho_execution_attempt": cho_execution_attempt,
                "cho_success": cho_success,
                "cho_failure": cho_failure,
                "attach_attempt": attach_attempt,
                "attach_failure": attach_failure,
                "forced_reconnect_attempt": forced_reconnect_attempt,
                "forced_reconnect_failure": forced_reconnect_failure,
                "hof": hof,
                "outage": outage,
                "invalid_action": invalid_action,
                "no_candidate": no_candidate,
                "individual_reward": individual_rewards,
                "global_reward": {agent: global_reward for agent in self.possible_agents},
                "reward_components": self.last_reward_components,
                "episode_debug_summary": dict(self.episode_debug_summary),
                "invariant_errors": {
                    agent: list(self.last_invariant_errors)
                    for agent in self.possible_agents
                },
            },
            transition_time_value=time_value,
            transition_time_idx=transition_time_idx,
            action_mask_time_value=next_time_value,
            action_mask_time_idx=next_time_idx,
        )

        if done:
            if self.debug_mode:
                print("[ILCHO-DEBUG done]", dict(self.episode_debug_summary))
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def _get_all_observations(self) -> Dict[str, np.ndarray]:
        time_value = self.timestamps[self.current_t_idx]
        return {
            agent: self._get_observation(time_value, agent)
            for agent in self.agents
        }

    def _get_observation(self, time_value: float, ue_name: str) -> np.ndarray:
        group = self.data_by_time_ue_topn.get((time_value, ue_name))
        obs = np.zeros((self.n_candidates, self.n_features), dtype=np.float32)

        if group is None or len(group) == 0:
            return obs.reshape(-1) if self.flatten_obs else obs

        serving_sat = self.current_serving.get(ue_name)
        prepared_sat = self.prepared_target.get(ue_name)
        max_channels = max(self.max_channels_per_sat, 1)

        for i, row in enumerate(group.itertuples(index=False)):
            if i >= self.n_candidates:
                break

            sat_name = str(getattr(row, "gnb_name"))
            load_ratio = float(self.sat_load[sat_name] / max_channels)
            physically_accessible = int(getattr(row, "is_accessible", 0)) == 1
            action_accessible = (
                physically_accessible
                and self._is_sat_load_valid_for_action(sat_name, ue_name)
            )

            values = {
                "esbps": float(getattr(row, "esbps", 0.0)),
                "distance_m": float(getattr(row, "distance_m", 0.0)),
                "delta_distance_m": float(getattr(row, "delta_distance_m", 0.0)),
                "rvt_s": float(getattr(row, "rvt_s", 0.0)),
                "elevation_deg": float(getattr(row, "elevation_deg", 0.0)),
                "load_ratio": load_ratio,
                "is_serving": float(serving_sat == sat_name),
                "is_prepared_target": float(prepared_sat == sat_name),
                # In the observation, is_accessible now means "valid selectable".
                # It combines physical accessibility with the dynamic load-ratio rule.
                "is_accessible": float(action_accessible),
            }

            for j, col in enumerate(self.feature_columns):
                value = values[col]
                obs[i, j] = (
                    self._normalize(col, value)
                    if col in self.norm_stats
                    else value
                )

        return obs.reshape(-1) if self.flatten_obs else obs

    def _normalize(self, col: str, value: float) -> float:
        if not self.normalize:
            return float(value)
        mean, std = self.norm_stats[col]
        return float((value - mean) / std)

    def _get_candidate(self, time_value: float, ue_name: str, action: int) -> Optional[pd.Series]:
        group = self.data_by_time_ue_topn.get((time_value, ue_name))
        if group is None or len(group) == 0:
            return None

        if action < 0 or action >= len(group):
            return None
        return group.iloc[action]

    def _get_distance_to_sat(self, time_value: float, ue_name: str, sat_name: str) -> Optional[float]:
        row = self.data_by_time_ue_sat.get((time_value, ue_name, str(sat_name)))
        if row is None:
            return None
        return float(row.get("distance_m", 0.0))

    def _is_sat_accessible(self, time_value: float, ue_name: str, sat_name: str) -> bool:
        row = self.data_by_time_ue_sat.get((time_value, ue_name, str(sat_name)))
        if row is None:
            return False
        return bool(int(row.get("is_accessible", 0)))

    def _has_accessible_candidate(self, time_value: float, ue_name: str) -> bool:
        """Return True if there is at least one action-valid candidate.

        Kept with the old name for backward compatibility. The validity now
        includes both physical accessibility and load_ratio <= threshold.
        """
        group = self.data_by_time_ue_topn.get((time_value, ue_name))
        if group is None or len(group) == 0:
            return False
        for _, candidate in group.head(self.n_candidates).iterrows():
            if self._is_candidate_row_valid_for_action(time_value, ue_name, candidate):
                return True
        return False

    def _resolve_capacity(
        self,
        time_value: float,
        execution_targets: Dict[str, Optional[str]],
        desired_handover: Dict[str, bool],
    ) -> Tuple[Dict[str, str], set]:
        """Resolve simultaneous moves without assuming failed UEs release capacity.

        All valid requests are tentatively accepted. Whenever a satellite would
        exceed its capacity, the lowest-ES incoming requests are rejected. A
        rejected move restores the UE to its old satellite, which can create a
        new overload there; the procedure repeats until the final assignment is
        feasible. This also permits feasible simultaneous swaps.
        """
        base_load = Counter(
            sat for sat in self.current_serving.values() if sat is not None
        )

        request_target: Dict[str, str] = {}
        failed: set = set()
        for agent, wants_ho in desired_handover.items():
            if not wants_ho:
                continue
            target_sat = execution_targets.get(agent)
            if target_sat is None:
                failed.add(agent)
                continue
            request_target[agent] = target_sat

        accepted_agents = set(request_target)

        while True:
            final_load = Counter(base_load)
            for agent in accepted_agents:
                old_sat = self.current_serving.get(agent)
                target_sat = request_target[agent]
                if old_sat is not None:
                    final_load[old_sat] -= 1
                final_load[target_sat] += 1

            max_allowed_load = self._max_load_allowed_by_ratio()
            overloaded = sorted(
                sat for sat, load in final_load.items()
                if load > max_allowed_load
                and any(request_target[agent] == sat for agent in accepted_agents)
            )
            if not overloaded:
                break

            changed = False
            for sat_name in overloaded:
                excess = final_load[sat_name] - max_allowed_load
                incoming = [
                    agent for agent in accepted_agents
                    if request_target[agent] == sat_name
                ]
                # Reject lowest-ES requests first; agent name makes ties stable.
                incoming.sort(
                    key=lambda ue: (
                        self._get_es_to_sat(time_value, ue, sat_name),
                        str(ue),
                    )
                )

                reject_now = incoming[:excess]
                if not reject_now:
                    raise RuntimeError(
                        f"Satellite {sat_name!r} is already above the load-ratio "
                        "threshold before processing the current requests."
                    )

                for agent in reject_now:
                    accepted_agents.remove(agent)
                    failed.add(agent)
                    changed = True

            if not changed:
                raise RuntimeError("Capacity arbitration did not converge")

        accepted = {agent: request_target[agent] for agent in accepted_agents}
        return accepted, failed

    def _get_es_to_sat(self, time_value: float, ue_name: str, sat_name: str) -> float:
        row = self.data_by_time_ue_sat.get((time_value, ue_name, str(sat_name)))
        if row is None:
            return -np.inf
        return float(row.get("esbps", 0.0))

    def _get_link_row(self, time_value: float, ue_name: str, sat_name: str):
        return self.data_by_time_ue_sat.get((time_value, ue_name, str(sat_name)))

    def _sigmoid01(self, x: float, center: float, scale: float) -> float:
        z = np.clip((x - center) / max(scale, 1e-9), -60.0, 60.0)
        return float(1.0 / (1.0 + np.exp(-z)))

    def _service_reward(self, es: float, rvt: float) -> float:
        if self.reward_mode == "raw_es":
            return float(es)

        if self.reward_mode == "linear":
            es_value = self._normalize("esbps", es) if "esbps" in self.norm_stats else es
            rvt_value = self._normalize("rvt_s", rvt) if "rvt_s" in self.norm_stats else rvt
            return float(self.es_weight * es_value + self.rvt_weight * rvt_value)

        if self.reward_mode == "sigmoid_ilcho":
            # Bounded reward: high ES is good; high RVT is good. Low RVT is therefore penalized
            # by receiving a small rvt_score. This is easier to debug than using negative c3.
            es_scale = self.es_sigmoid_scale
            rvt_scale = self.rvt_sigmoid_scale
            if es_scale == 1.0 and "esbps" in self.norm_stats:
                es_scale = self.norm_stats["esbps"][1]
            if rvt_scale == 1.0 and "rvt_s" in self.norm_stats:
                rvt_scale = self.norm_stats["rvt_s"][1]
            es_score = self._sigmoid01(es, float(self.es_sigmoid_center), es_scale)
            rvt_score = self._sigmoid01(rvt, float(self.rvt_sigmoid_center), rvt_scale)
            return float(self.es_weight * es_score + self.rvt_weight * rvt_score)

        raise ValueError(
            f"Unknown reward_mode={self.reward_mode!r}. "
            "Use 'linear', 'raw_es', or 'sigmoid_ilcho'."
        )

    def _is_hof_es_zero_penalty_active(self, time_value: float, agent: str) -> bool:
        """True when this UE must receive ES=0 because HOF occurred now."""
        if not self.zero_es_on_hof:
            return False
        penalty_time = self.hof_es_zero_time_by_agent.get(agent)
        if penalty_time is None:
            return False
        return bool(penalty_time == time_value)

    def _safe_es_to_sat(
        self,
        time_value: float,
        agent: str,
        sat_name: Optional[str],
    ) -> float:
        """Return a finite, clipped ES value for one UE-satellite link."""
        if sat_name is None:
            return 0.0

        row = self._get_link_row(time_value, agent, sat_name)
        if row is None:
            return 0.0

        es = float(row.get("esbps", 0.0))
        if not np.isfinite(es):
            return 0.0

        return float(np.clip(es, 0.0, max(self.es_reward_max, 1e-9)))

    def _normalized_es(self, es: float) -> float:
        """Normalize ES to [0, 1] using the configured ES upper bound."""
        if self.es_reward_max <= 0:
            return 0.0
        return float(np.clip(float(es), 0.0, self.es_reward_max) / self.es_reward_max)

    def _sigmoid_centered(self, x: float, scale: float = 1.0) -> float:
        """Smooth bounded mapping from a centered value to [0, 1]."""
        scale = max(float(scale), 1e-9)
        z = np.clip(float(x) / scale, -60.0, 60.0)
        return float(1.0 / (1.0 + np.exp(-z)))

    def _prepared_target_quality_reward(
        self,
        time_value: float,
        agent: str,
        serving_sat: Optional[str],
        prepared_sat: Optional[str],
    ) -> Tuple[float, float, float]:
        """Return (q_prepared, es_prepared, delta_es_prepared)."""
        if prepared_sat is None:
            return 0.0, 0.0, 0.0

        if not self._is_sat_accessible(time_value, agent, prepared_sat):
            return 0.0, 0.0, 0.0

        es_serving = self._safe_es_to_sat(time_value, agent, serving_sat)
        es_prepared = self._safe_es_to_sat(time_value, agent, prepared_sat)
        delta_es = es_prepared - es_serving
        q_prepared = self._sigmoid_centered(delta_es, self.prep_sigmoid_scale)
        return q_prepared, es_prepared, delta_es

    def _es_smooth_reward(
        self,
        time_value: float,
        agent: str,
        serving_before: Optional[str],
        ho_success: bool,
        hof: bool,
        outage: bool,
        invalid_action: bool,
    ) -> float:
        """
        ES-based shaped reward with compact observations.

        The agent does not need to observe ES directly. ES is used here as the
        QoS objective produced by the environment. The reward combines:
            1) normalized ES of the resulting serving link;
            2) smooth quality of a persistent prepared CHO target;
            3) positive bonus for HO only when ES improves;
            4) costs for HO, HOF, outage and invalid actions.
        """
        serving_after = self.current_serving.get(agent)
        prepared_sat = self.prepared_target.get(agent)

        raw_es_after = self._safe_es_to_sat(time_value, agent, serving_after)
        hof_es_zero_penalty = self._is_hof_es_zero_penalty_active(time_value, agent)
        es_after = 0.0 if hof_es_zero_penalty else raw_es_after
        q_serving = self._normalized_es(es_after)

        q_prepared, es_prepared, delta_es_prepared = self._prepared_target_quality_reward(
            time_value=time_value,
            agent=agent,
            serving_sat=serving_after,
            prepared_sat=prepared_sat,
        )

        es_before = self._safe_es_to_sat(time_value, agent, serving_before)
        q_before = self._normalized_es(es_before)
        q_after = self._normalized_es(es_after)

        # Evento de HO bem-sucedido.
        ho_event = float(bool(ho_success))

        # Variação de qualidade causada pela mudança de serving.
        delta_q = q_after - q_before

        # Ganhos positivos são abatidos quando houve HO.
        # Perdas negativas não são abatidas, para não "perdoar" HO ruim.
        positive_gain = max(0.0, delta_q)
        negative_gain = min(0.0, delta_q)

        service_term = self.es_reward_weight * q_serving
        prep_term = self.prep_reward_weight * q_prepared

        ho_gain_term = self.ho_gain_weight * (
            (positive_gain / (self.es_reward_max ** ho_event))
            + (negative_gain / self.es_reward_max)
        )

        hof_cost_term = self.hof_cost * float(bool(hof))
        outage_cost_term = self.outage_cost * float(bool(outage))
        invalid_cost_term = self.invalid_action_cost * float(bool(invalid_action))

        reward = (
            service_term
            # + prep_term
            + ho_gain_term
            - hof_cost_term
            - outage_cost_term
            - invalid_cost_term
        )

        self.last_reward_components[agent] = {
            "reward_total": float(reward),
            "q_serving": float(q_serving),
            "q_prepared": float(q_prepared),
            #"ho_gain": float(ho_gain),
            "es_before": float(es_before),
            "es_after": float(es_after),
            "raw_es_after": float(raw_es_after),
            "hof_es_zero_penalty": float(bool(hof_es_zero_penalty)),
            "es_prepared": float(es_prepared),
            "delta_es_prepared": float(delta_es_prepared),
            "service_term": float(service_term),
            "prep_term": float(prep_term),
            "ho_gain_term": float(ho_gain_term),
            #"ho_cost_term": float(ho_cost_term),
            "hof_cost_term": float(hof_cost_term),
            "outage_cost_term": float(outage_cost_term),
            "invalid_cost_term": float(invalid_cost_term),
        }

        return float(reward)

    def _compute_individual_reward(
        self,
        time_value: float,
        agent: str,
        serving_before: Optional[str],
        ho_success: bool,
        attach_success: bool,
        forced_reconnect_success: bool,
        hof: bool,
        attach_failure: bool,
        forced_reconnect_failure: bool,
        outage: bool,
        invalid_action: bool,
        preparation_changed: bool,
    ) -> float:
        if self.reward_mode == "es_smooth":
            return self._es_smooth_reward(
                time_value=time_value,
                agent=agent,
                serving_before=serving_before,
                ho_success=ho_success,
                hof=hof,
                outage=outage,
                invalid_action=invalid_action,
            )

        # Failure penalties are separated so the metrics and rewards reflect the
        # event that actually happened. Defaults keep attach/reconnect failures
        # as severe as outage, but you can tune them independently.
        if self.type_env == "paper":
            if hof:
                reward = self.hof_penalty
            elif ho_success:
                reward = self.ho_penalty
            else:
                serving_sat = self.current_serving.get(agent)
                if serving_sat is None:
                    reward = self.hof_penalty
                else:
                    row = self._get_link_row(time_value, agent, serving_sat)
                    if row is None:
                        reward = self.hof_penalty
                    else:
                        es = float(row.get("esbps", 0.0))
                        rvt = float(row.get("rvt_s", 0.0))
                        reward = self._service_reward(es, rvt)

                        
        else:
            if hof:
                reward = self.hof_penalty
            elif attach_failure:
                reward = self.attach_failure_penalty
            elif forced_reconnect_failure:
                reward = self.forced_reconnect_failure_penalty
            elif outage:
                reward = self.outage_penalty
            else:
                serving_sat = self.current_serving.get(agent)
                if serving_sat is None:
                    reward = self.outage_penalty
                else:
                    row = self._get_link_row(time_value, agent, serving_sat)
                    if row is None:
                        reward = self.outage_penalty
                    else:
                        es = float(row.get("esbps", 0.0))
                        rvt = float(row.get("rvt_s", 0.0))
                        reward = self._service_reward(es, rvt)

            if ho_success:
                reward += self.ho_penalty
            # Attach/reconnect from no-serving or invalid serving is not counted as a normal HO.
            if invalid_action:
                reward += self.invalid_action_penalty
            if preparation_changed:
                reward += self.preparation_change_penalty

        return float(reward)

    def _initialize_serving(self) -> Dict[str, Optional[str]]:
        first_time = self.timestamps[0]
        serving: Dict[str, Optional[str]] = {}
        load = Counter()

        for ue_name in self.ue_names:
            group = self.data_by_time_ue.get((first_time, ue_name))
            if group is None or len(group) == 0:
                serving[ue_name] = None
                continue

            group = group[group["is_accessible"].astype(int).eq(1)].sort_values(
                "esbps", ascending=False
            )

            chosen_sat = None
            for row in group.itertuples(index=False):
                sat_name = str(getattr(row, "gnb_name"))
                # Initial attachment also respects the load-ratio validity rule.
                if load[sat_name] + 1 <= self._max_load_allowed_by_ratio():
                    chosen_sat = sat_name
                    load[sat_name] += 1
                    break

            serving[ue_name] = chosen_sat

        return serving

    def _get_action_mask(self, time_value: float, ue_name: str) -> np.ndarray:
        mask = np.zeros(self.n_candidates, dtype=np.int8)
        group = self.data_by_time_ue_topn.get((time_value, ue_name))

        if group is not None and len(group) > 0:
            n = min(len(group), self.n_candidates)
            for action_idx, (_, candidate) in enumerate(group.head(n).iterrows()):
                mask[action_idx] = int(
                    self._is_candidate_row_valid_for_action(
                        time_value=time_value,
                        ue_name=ue_name,
                        candidate=candidate,
                    )
                )

        # Avoid all-zero masks. Action 0 becomes a safe fallback/no-op.
        # If there is no valid candidate, selecting action 0 is treated as
        # no_candidate rather than as an invalid action.
        if mask.sum() == 0:
            mask[0] = 1

        return mask


    def _get_serving_metrics(self, time_value: float, agent: str) -> Dict[str, Optional[float]]:
        """Return current serving-link metrics for logging/EPyMARL info."""
        serving_sat = self.current_serving.get(agent)
        hof_es_zero_penalty = self._is_hof_es_zero_penalty_active(time_value, agent)
        if serving_sat is None:
            return {
                "serving_esbps": 0.0,
                "serving_esbps_raw": 0.0,
                "hof_es_zero_penalty": bool(hof_es_zero_penalty),
                "serving_rvt_s": 0.0,
                "serving_elevation_deg": 0.0,
                "serving_distance_m": None,
                "serving_load_ratio": 0.0,
            }

        row = self._get_link_row(time_value, agent, serving_sat)
        load_ratio = float(self.sat_load[serving_sat] / max(self.max_channels_per_sat, 1))

        if row is None:
            return {
                "serving_esbps": 0.0,
                "serving_esbps_raw": 0.0,
                "hof_es_zero_penalty": bool(hof_es_zero_penalty),
                "serving_rvt_s": 0.0,
                "serving_elevation_deg": 0.0,
                "serving_distance_m": None,
                "serving_load_ratio": load_ratio,
            }

        raw_es = float(row.get("esbps", 0.0))
        effective_es = 0.0 if hof_es_zero_penalty else raw_es

        return {
            "serving_esbps": float(effective_es),
            "serving_esbps_raw": float(raw_es),
            "hof_es_zero_penalty": bool(hof_es_zero_penalty),
            "serving_rvt_s": float(row.get("rvt_s", 0.0)),
            "serving_elevation_deg": float(row.get("elevation_deg", 0.0)),
            "serving_distance_m": float(row.get("distance_m", 0.0)),
            "serving_load_ratio": load_ratio,
        }

    def _get_all_infos(
        self,
        extra: Dict[str, Any],
        transition_time_value: Optional[float] = None,
        transition_time_idx: Optional[int] = None,
        action_mask_time_value: Optional[float] = None,
        action_mask_time_idx: Optional[int] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Build infos without mixing transition metrics with the next timestamp.

        ``serving_*`` and event fields describe the transition timestamp.
        ``action_mask`` describes the timestamp of the returned observation, so
        it can safely be used to select the next action.
        """
        if transition_time_value is None:
            idx = min(self.current_t_idx, self.episode_limit - 1)
            transition_time_idx = idx
            transition_time_value = self.timestamps[idx]

        if transition_time_idx is None:
            transition_time_idx = self.time_to_idx[transition_time_value]

        if action_mask_time_value is None and self.current_t_idx < self.episode_limit:
            action_mask_time_idx = self.current_t_idx
            action_mask_time_value = self.timestamps[self.current_t_idx]

        infos: Dict[str, Dict[str, Any]] = {}
        for agent in self.agents:
            if action_mask_time_value is None:
                action_mask = np.zeros(self.n_candidates, dtype=np.int8)
            else:
                action_mask = self._get_action_mask(action_mask_time_value, agent)

            info = {
                "decision_time": transition_time_value,
                "transition_time": transition_time_value,
                "time_col": self.time_col,
                "time_idx": int(transition_time_idx),
                "transition_time_idx": int(transition_time_idx),
                "next_decision_time": action_mask_time_value,
                "next_time_idx": action_mask_time_idx,
                "action_mask_time": action_mask_time_value,
                "serving_sat": self.current_serving.get(agent),
                "prepared_target": self.prepared_target.get(agent),
                "action_mask": action_mask,
                "action_space_type": "continuous_box_quantized" if self.use_continuous_actions else "discrete",
                "load_ratio_invalid_threshold": self.load_ratio_invalid_threshold,
                "max_load_allowed_by_ratio": self._max_load_allowed_by_ratio(),
            }

            # Metrics associated with the transition that just occurred.
            info.update(self._get_serving_metrics(transition_time_value, agent))

            # Optional metrics aligned with the next observation.
            if action_mask_time_value is not None:
                next_metrics = self._get_serving_metrics(action_mask_time_value, agent)
                info.update({f"next_{k}": v for k, v in next_metrics.items()})

            for key, value in extra.items():
                if isinstance(value, dict):
                    info[key] = value.get(agent)
                else:
                    info[key] = value

            infos[agent] = info

        return infos

    def get_global_state(self) -> np.ndarray:
        if self.current_t_idx >= self.episode_limit:
            return np.zeros(self.state_shape, dtype=np.float32)
        obs = self._get_all_observations()
        return np.concatenate([obs[a].reshape(-1) for a in self.possible_agents]).astype(np.float32)

    @property
    def obs_shape(self) -> int:
        return self.n_candidates * self.n_features

    @property
    def state_shape(self) -> int:
        return len(self.possible_agents) * self.obs_shape

    def render(self):
        idx = min(self.current_t_idx, self.episode_limit - 1)
        print(f"time_idx={idx}, {self.time_col}={self.timestamps[idx]}")
        print("serving:", self.current_serving)
        print("prepared_target:", self.prepared_target)
        print("load:", dict(self.sat_load))
        print("episode_debug_summary:", dict(self.episode_debug_summary))

    def close(self):
        pass


# ---------------------------------------------------------------------
# Baseline policies for validation
# ---------------------------------------------------------------------

def _valid_indices_from_obs(
    obs: np.ndarray,
    n_candidates: int,
    n_features: int,
    accessible_idx: int,
) -> np.ndarray:
    mat = obs.reshape(n_candidates, n_features)
    is_accessible = mat[:, accessible_idx] > 0.5
    valid = np.where(is_accessible)[0]
    if len(valid) == 0:
        return np.array([0], dtype=int)
    return valid


def max_es_policy(agent: str, env: ILCHOPettingZooEnv) -> int:
    """Select the accessible current candidate with the largest ES."""
    time_value = env.timestamps[env.current_t_idx]
    group = env.data_by_time_ue.get((time_value, agent))
    if group is None or group.empty:
        return 0

    group = (
        group.sort_values("candidate_rank")
        .head(env.n_candidates)
        .reset_index(drop=True)
    )
    valid = group.apply(
        lambda row: env._is_candidate_row_valid_for_action(time_value, agent, row),
        axis=1,
    )
    if not valid.any():
        return 0

    best_action = group.loc[valid, "esbps"].astype(float).idxmax()
    return int(best_action)


def max_es_oracle_policy(agent: str, env: ILCHOPettingZooEnv) -> int:
    """
    Select, at the current decision time, the candidate whose ES will be
    largest at the next simulation timestamp.

    The returned value is still an action index from the current timestamp.
    Therefore, only satellites that are accessible/currently selectable are
    considered. A candidate must also exist and be accessible at the next
    timestamp. At the final timestamp, the policy falls back to current ES.
    """
    current_idx = env.current_t_idx
    current_time = env.timestamps[current_idx]

    current_group = env.data_by_time_ue.get((current_time, agent))
    if current_group is None or current_group.empty:
        return 0

    current_group = (
        current_group.sort_values("candidate_rank")
        .head(env.n_candidates)
        .reset_index(drop=True)
    )

    valid_current = current_group.apply(
        lambda row: env._is_candidate_row_valid_for_action(current_time, agent, row),
        axis=1,
    )
    if not valid_current.any():
        return 0

    # There is no future sample at the final decision time.
    if current_idx + 1 >= env.episode_limit:
        valid_rows = current_group.loc[valid_current]
        best_label = valid_rows["esbps"].astype(float).idxmax()
        return int(best_label)

    next_time = env.timestamps[current_idx + 1]
    best_action = None
    best_next_es = -np.inf

    for action_idx, row in current_group.iterrows():
        if not env._is_candidate_row_valid_for_action(current_time, agent, row):
            continue

        sat_name = str(row["gnb_name"])
        next_row = env.data_by_time_ue_sat.get((next_time, agent, sat_name))
        if next_row is None or int(next_row.get("is_accessible", 0)) != 1:
            continue

        next_es = float(next_row.get("esbps", 0.0))
        if not np.isfinite(next_es):
            continue

        if next_es > best_next_es:
            best_next_es = next_es
            best_action = int(action_idx)

    if best_action is not None:
        return best_action

    # No currently selectable satellite remains accessible in the next sample.
    # Use the best current ES as a deterministic fallback.
    valid_rows = current_group.loc[valid_current]
    best_label = valid_rows["esbps"].astype(float).idxmax()
    return int(best_label)


def min_distance_policy(obs: np.ndarray, env: ILCHOPettingZooEnv) -> int:
    if "distance_m" not in env.feature_columns:
        raise ValueError("min_distance_policy requires 'distance_m' in env.feature_columns")
    mat = obs.reshape(env.n_candidates, env.n_features)
    accessible_idx = env.feature_columns.index("is_accessible")
    valid = _valid_indices_from_obs(obs, env.n_candidates, env.n_features, accessible_idx)
    distance_idx = env.feature_columns.index("distance_m")
    return int(valid[np.argmin(mat[valid, distance_idx])])


def max_rvt_policy(obs: np.ndarray, env: ILCHOPettingZooEnv) -> int:
    if "rvt_s" not in env.feature_columns:
        raise ValueError("max_rvt_policy requires 'rvt_s' in env.feature_columns")
    mat = obs.reshape(env.n_candidates, env.n_features)
    accessible_idx = env.feature_columns.index("is_accessible")
    valid = _valid_indices_from_obs(obs, env.n_candidates, env.n_features, accessible_idx)
    rvt_idx = env.feature_columns.index("rvt_s")
    return int(valid[np.argmax(mat[valid, rvt_idx])])


def random_masked_policy(agent: str, env: ILCHOPettingZooEnv, info: dict) -> int:
    mask = info[agent]["action_mask"]
    valid = np.where(mask == 1)[0]
    if len(valid) == 0:
        return 0
    return int(env.np_random.choice(valid))


def run_policy(env: ILCHOPettingZooEnv, policy_name: str = "max_es") -> Dict[str, Any]:
    obs, infos = env.reset()

    print("Número de UEs:", len(env.possible_agents))
    print("Número de timestamps:", env.episode_limit)
    print("Serving inicial:")
    print(env.current_serving)
    print("UEs sem serving inicial:", sum(v is None for v in env.current_serving.values()))
    print("Carga inicial:", dict(env.sat_load))

    total_reward = 0.0
    steps = 0
    ho = 0
    hof = 0
    outage = 0
    no_candidate_count = 0

    cho_execution_attempt = 0
    cho_success = 0
    cho_failure = 0
    attach_attempt = 0
    attach_success = 0
    attach_failure = 0
    forced_reconnect_attempt = 0
    forced_reconnect_success = 0
    forced_reconnect_failure = 0

    serving_esbps_sum = 0.0
    serving_esbps_count = 0
    invalid_action_count = 0
    connected_count = 0
    no_serving_count = 0
    
    while env.agents:
        aux_sum_es = 0
        aux_count = 0
        
        if policy_name == "random":
            actions = {
                agent: random_masked_policy(agent, env, infos)
                for agent in env.agents
            }
        elif policy_name == "md":
            actions = {
                agent: min_distance_policy(obs[agent], env)
                for agent in env.agents
            }
        elif policy_name == "mvt":
            actions = {
                agent: max_rvt_policy(obs[agent], env)
                for agent in env.agents
            }
        elif policy_name == "max_es":
            actions = {
                agent: max_es_policy(agent, env)
                for agent in env.agents
            }
        elif policy_name == "max_es_oracle":
            actions = {
                agent: max_es_oracle_policy(agent, env)
                for agent in env.agents
            }
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        # Baseline policies above naturally return discrete candidate indices.
        # When the environment is configured with continuous quantized actions,
        # send the center of the continuous bin that maps back to each index.
        if getattr(env, "use_continuous_actions", False):
            actions = {
                agent: env.candidate_index_to_continuous_action(action_idx)
                for agent, action_idx in actions.items()
            }

        obs, rewards, terminations, truncations, infos = env.step(actions)

        if rewards:
            total_reward += float(np.mean(list(rewards.values())))

        for inf in infos.values():
            invalid_action_count += int(bool(inf.get("invalid_action", False)))
            no_candidate_count += int(bool(inf.get("no_candidate", False)))
            no_serving_count += int(inf.get("serving_sat") is None)

            
            ho += int(bool(inf.get("ho_success", False)))
            hof += int(bool(inf.get("hof", False)))
            outage += int(bool(inf.get("outage", False)))

            cho_execution_attempt += int(bool(inf.get("cho_execution_attempt", False)))
            cho_success += int(bool(inf.get("cho_success", False)))
            cho_failure += int(bool(inf.get("cho_failure", False)))
            attach_attempt += int(bool(inf.get("attach_attempt", False)))
            attach_success += int(bool(inf.get("attach_success", False)))
            attach_failure += int(bool(inf.get("attach_failure", False)))
            forced_reconnect_attempt += int(bool(inf.get("forced_reconnect_attempt", False)))
            forced_reconnect_success += int(bool(inf.get("forced_reconnect_success", False)))
            forced_reconnect_failure += int(bool(inf.get("forced_reconnect_failure", False)))

            if inf.get("serving_sat") is not None:
                aux_sum_es += float(inf.get("serving_esbps", 0.0) or 0.0)
                aux_count += 1
                
                serving_esbps_sum += float(inf.get("serving_esbps", 0.0) or 0.0)
                serving_esbps_count += 1
        steps += 1

    return {
        "policy": policy_name,
        "steps": steps,
        "total_reward": total_reward,
        "avg_reward_per_step": total_reward / max(steps, 1),
        "ho": ho,
        "hof": hof,
        "outage": outage,
        "cho_execution_attempt": cho_execution_attempt,
        "cho_success": cho_success,
        "cho_failure": cho_failure,
        "attach_attempt": attach_attempt,
        "attach_success": attach_success,
        "attach_failure": attach_failure,
        "forced_reconnect_attempt": forced_reconnect_attempt,
        "forced_reconnect_success": forced_reconnect_success,
        "forced_reconnect_failure": forced_reconnect_failure,
        "serving_esbps_mean": serving_esbps_sum / max(serving_esbps_count, 1),
        "invalid_action": invalid_action_count,
        "no_candidate": no_candidate_count,
        "no_serving": no_serving_count,
    }


# ---------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------

if __name__ == "__main__":
    # Adjust these paths to your local files.
    measurement_path = "Dataset/new_dataset_merged/output_Satpathloss.json"
    sat_position_path = "Dataset/new_dataset_merged/output_sat_positions.json"
    ue_position_path = "Dataset/new_dataset_merged/output_ue_positions.json"

    df = build_ilcho_dataframe(
        measurement_path=measurement_path,
        sat_position_path=sat_position_path,
        ue_position_path=ue_position_path,
        min_elevation_deg=30.0,
        use_only_complete_ue_times=False,
        remove_times_with_invalid_values=True,
        max_esbps=10.0,
        min_esbps=0.0,
        invalid_value_columns=None,
        verbose_filter=True,
        n_candidates=15,
        candidate_order="distance",
        cut_candidates_in_loader=False,
        time_col="timestamp",
    )

    no_access_by_time_ue = (
        df.groupby(["timestamp", "ue_name"])["elevation_deg"]
        .max()
        .lt(30)
    )

    #print("Dataset summary")
    #print("Rows:", len(df))
    #print("UEs:", sorted(df["ue_name"].unique()))
    #print("Satellites:", sorted(df["gnb_name"].unique()))
    #print("Rows by time and UE:")
    #print(df.groupby(["time", "ue_name"]).size())

    env = ILCHOPettingZooEnv(
        df=df,
        n_candidates=15,
        max_channels_per_sat=8,
        load_ratio_invalid_threshold=0.70,
        distance_offset_m=50_000,
        reward_mode="es_smooth",
        reward_scope="global",
        flatten_obs=True,
        normalize=True,
        time_col="timestamp",
        type_env="compact_cho",
        use_continuous_actions=False,
        debug_mode=True,
        debug_print_every=1,
        debug_log_path="debug_ilcho.jsonl",
    )



    # Optional PettingZoo API test:
    # from pettingzoo.test import parallel_api_test
    # parallel_api_test(env, num_cycles=10)

    for policy in ["max_es", "max_es_oracle"]:
        # Re-create env for a clean evaluation.
        eval_env = ILCHOPettingZooEnv(
            df=df,
            n_candidates=15,
            max_channels_per_sat=8,
            load_ratio_invalid_threshold=0.70,
            distance_offset_m=50_000,
            reward_mode="es_smooth",
            reward_scope="global",
            flatten_obs=True,
            normalize=True,
            time_col="timestamp",
            type_env="compact_cho",
            use_continuous_actions=False,
            debug_mode=True,
            debug_print_every=50,
            debug_log_path="debug_ilcho.jsonl"
        )
        result = run_policy(eval_env, policy)
        print(result)
        
    debug_df = eval_env.get_debug_dataframe()
    print(debug_df.head())