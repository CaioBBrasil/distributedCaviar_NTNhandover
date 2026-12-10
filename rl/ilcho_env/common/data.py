"""Cached dataframe loading shared by both environment families."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from ..generate_df import build_ilcho_dataframe


_DATAFRAME_CACHE: dict[tuple, pd.DataFrame] = {}


def _path(value: Any) -> str | None:
    if value in (None, "", "null"):
        return None
    return str(Path(value).expanduser().resolve())


def load_dataframe(config: Mapping[str, Any]) -> pd.DataFrame:
    """Load and cache either a prepared pickle or the raw measurement logs."""
    dataframe_path = _path(config.get("dataframe_path"))
    if dataframe_path is not None:
        key = ("pickle", dataframe_path)
        if key not in _DATAFRAME_CACHE:
            _DATAFRAME_CACHE[key] = pd.read_pickle(dataframe_path)
        return _DATAFRAME_CACHE[key]

    measurement_path = _path(config.get("measurement_path"))
    if measurement_path is None:
        raise ValueError("dataframe_path or measurement_path is required")

    use_positions = bool(config.get("use_position_logs", False))
    sat_path = _path(config.get("sat_position_path")) if use_positions else None
    ue_path = _path(config.get("ue_position_path")) if use_positions else None
    key = (
        "json",
        measurement_path,
        sat_path,
        ue_path,
        float(config.get("min_elevation_deg", 30.0)),
        bool(config.get("use_only_complete_ue_times", False)),
        bool(config.get("remove_times_with_invalid_values", True)),
        float(config.get("max_esbps", 10.0)),
        float(config.get("min_esbps", 0.0)),
        int(config.get("n_candidates", 15)),
        str(config.get("candidate_order", "distance")),
        str(config.get("time_col", "timestamp")),
        bool(config.get("cut_candidates_in_loader", False)),
    )
    if key not in _DATAFRAME_CACHE:
        _DATAFRAME_CACHE[key] = build_ilcho_dataframe(
            measurement_path=measurement_path,
            sat_position_path=sat_path,
            ue_position_path=ue_path,
            min_elevation_deg=key[4],
            use_only_complete_ue_times=key[5],
            remove_times_with_invalid_values=key[6],
            max_esbps=key[7],
            min_esbps=key[8],
            n_candidates=key[9],
            candidate_order=key[10],
            time_col=key[11],
            cut_candidates_in_loader=key[12],
            verbose_filter=bool(config.get("verbose_filter", False)),
        )
    return _DATAFRAME_CACHE[key]
