"""Environment configured for replication of the ILCHO paper."""
from __future__ import annotations

from typing import Any, Mapping

import pandas as pd

from ..ilcho_env import choEnvironment


class PaperCHOEnvironment(choEnvironment):
    """Discrete ILCHO environment with paper observation and reward."""

    def __init__(self, df: pd.DataFrame, config: Mapping[str, Any]):
        config = dict(config)
        super().__init__(
            df=df,
            env_config={
                "n_candidates_per_ue": int(config.get("n_candidates", 15)),
                "max_channels_per_sat": int(config.get("max_channels_per_sat", 8)),
                "load_balance_threshold": float(
                    config.get("load_ratio_invalid_threshold", 0.70)
                ),
                "distance_offset_m": float(config.get("distance_offset_m", 50_000.0)),
                "ranked_type": str(config.get("candidate_order", "distance")),
                "time_col": str(config.get("time_col", "timestamp")),
            },
            agent_config={
                "flatten_obs": bool(config.get("flatten_obs", True)),
                "normalize": bool(config.get("normalize", True)),
                # The paper lets capacity failures become HOFs; load must not
                # remove an action before execution.
                "using_lb_at_mask": False,
                "reward_scope": str(config.get("reward_scope", "global")),
                "observation_space_type": "paper",
                "action_space_type": "discrete",
                "zero_es_on_hof": bool(config.get("zero_es_on_hof", True)),
                # Paper HOF causes include an unavailable/no-RVT target. Its
                # ILCHO controller does not define an automatic reconnect mode.
                "unavailable_target_is_hof": True,
                "force_reconnect_on_serving_loss": False,
            },
            reward_config={
                "reward_scheme": "ilcho",
                "params": {
                    "hof_penalty": float(config.get("hof_penalty", -2.0)),
                    "ho_penalty": float(config.get("ho_penalty", -0.2)),
                    "es_weight": float(config.get("es_weight", 1.0)),
                    "rvt_weight": float(config.get("rvt_weight", 0.3)),
                    "es_sigmoid_center": config.get("es_sigmoid_center"),
                    "es_sigmoid_scale": float(config.get("es_sigmoid_scale", 1.0)),
                    "rvt_sigmoid_center": config.get("rvt_sigmoid_center"),
                    "rvt_sigmoid_scale": float(config.get("rvt_sigmoid_scale", 1.0)),
                },
            },
        )
        self.training_case = "paper"
        # Mask only real accessible candidates versus zero-padding slots.
        self.use_action_mask = True
        self.case_profile = PAPER_PROFILE


PAPER_PROFILE = {
    "name": "paper",
    "type_env": "paper",
    "use_action_mask": True,
    "reward_mode": "sigmoid_ilcho",
    "reward_scope": "global",
    "use_continuous_actions": False,
}
