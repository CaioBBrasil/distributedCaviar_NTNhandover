import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import os
import numpy as np
import pandas as pd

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
    dataset_path: str | Path | None = None,
    measurement_path: str | Path | None = None,
    sat_position_path: str | Path | None = None,
    ue_position_path: str | Path | None = None,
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

    if dataset_path is not None:
        dataset_dir = Path(dataset_path)
        measurement_path = measurement_path or dataset_dir / "output_Satpathloss.json"
        sat_position_path = sat_position_path or dataset_dir / "output_sat_positions.json"
        ue_position_path = ue_position_path or dataset_dir / "output_ue_positions.json"

    if measurement_path is None:
        raise ValueError("measurement_path or dataset_path is required")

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



    remove_collums = ["candidate_local_id", "instance_id", "gnb_local_id", "ue_local_id",
                         "time_uepos", "time_satpos", "event",'sat_x', 'sat_y', 'sat_z', 'ue_id',
                         'ue_x', 'ue_y', 'ue_z',  'excess_loss_db', 'fspl_db', "pathloss", "time", "snrdB"]

    df.drop(columns=remove_collums, inplace=True, errors="ignore")
    df = add_delta_distance(df)

    return df.sort_values(
        ["time_idx", "ue_name"]
    ).reset_index(drop=True)

def add_delta_distance(df) -> None:
        if "delta_distance_m" in df.columns:
            return

        df = df.sort_values(["ue_name", "gnb_name", "time_idx"]).copy()
        df["delta_distance_m"] = (
            df.groupby(["ue_name", "gnb_name"])["distance_m"].diff().fillna(0.0)
        )

        # Indices are rebuilt by the constructor immediately after this method.
        # If this method is called manually after construction, call _build_indices().
        return df

if __name__ == "__main__":

    path_datasets = "Dataset/merged/"

    for folder in os.listdir(path_datasets):

        path_file = "Dataset/merged/" + folder + "/"
        print(path_file)
        df = build_ilcho_dataframe(path_file)
        df.to_pickle("Dataset/dataframe/" + folder + ".pkl")


