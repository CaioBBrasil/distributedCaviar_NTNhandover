"""EPyMARL 2.x wrapper for the paper-replication environment."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

try:
    # Available when this package is copied below epymarl/src/envs/.
    from ..multiagentenv import MultiAgentEnv
except (ImportError, ValueError):
    class MultiAgentEnv:  # Minimal fallback for standalone smoke tests.
        def get_env_info(self):
            return {
                "state_shape": self.get_state_size(),
                "obs_shape": self.get_obs_size(),
                "n_actions": self.get_total_actions(),
                "n_agents": self.n_agents,
                "episode_limit": self.episode_limit,
            }

from .paper.config import get_case_profile, make_core_env


_EVENT_KEYS = (
    "preparation_changed",
    "preparation_cancelled",
    "desired_handover",
    "accepted",
    "cho_execution_attempt",
    "cho_success",
    "cho_failure",
    "attach_attempt",
    "attach_success",
    "attach_failure",
    "forced_reconnect_attempt",
    "forced_reconnect_success",
    "forced_reconnect_failure",
    "hof",
    "hof_target_capacity",
    "hof_target_no_rvt",
    "hof_target_inaccessible",
    "outage",
    "invalid_action",
    "no_candidate",
    "prepared_target_expired",
)


class ILCHOEPyMARLEnv(MultiAgentEnv):
    """Adapter expected by EPyMARL's ``EpisodeRunner``.

    EPyMARL 2.x expects ``step`` to return
    ``(observations, reward, terminated, truncated, info)``. The environment
    itself still exposes observations through ``get_obs`` because the runner
    calls this method before every transition.
    """

    def __init__(
        self,
        case: str = "paper",
        common_reward: bool = True,
        reward_scalarisation: str = "sum",
        seed: int = 0,
        map_name: str = "ilcho_ntn",
        key: Optional[str] = None,
        evaluation_trace_path: Optional[str] = None,
        evaluation_trace_label: str = "qmix_epymarl",
        **kwargs: Any,
    ) -> None:
        del reward_scalarisation, key  # Accepted for EPyMARL compatibility.
        if not common_reward:
            raise ValueError("QMIX requires common_reward=True for this setup")

        config = dict(kwargs)
        config["case"] = case
        self.profile = get_case_profile(case)
        if self.profile.use_continuous_actions:
            raise ValueError(
                "ILCHOEPyMARLEnv supports discrete actions only; "
                "use case='paper', 'proposed', or 'proposed_full'."
            )
        self.core = make_core_env(config)
        self.map_name = map_name
        self._seed = int(seed)
        self._evaluation_trace_path = (
            Path(evaluation_trace_path).expanduser().resolve()
            if evaluation_trace_path
            else None
        )
        self._evaluation_trace_label = str(evaluation_trace_label)
        self._trace_rows: List[Dict[str, Any]] = []
        self._trace_episode = -1

        self.agent_names = list(self.core.possible_agents)
        self.n_agents = len(self.agent_names)
        self.n_actions = self.core.n_candidates
        self.episode_limit = self.core.episode_limit

        self._obs_dict: Dict[str, np.ndarray] = {}
        self._infos: Dict[str, Dict[str, Any]] = {}
        self._episode_stats: Counter = Counter()
        self._service_es_sum = 0.0
        self._service_es_count = 0
        self._last_info: Dict[str, Any] = {}

        self.reset(seed=self._seed)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        del options
        if seed is not None:
            self._seed = int(seed)
        self._obs_dict, self._infos = self.core.reset(seed=self._seed)
        self._episode_stats = Counter()
        self._service_es_sum = 0.0
        self._service_es_count = 0
        self._last_info = {}
        self._trace_episode += 1
        return self.get_obs(), self.get_state()

    @staticmethod
    def _trace_value(value: Any) -> Any:
        if isinstance(value, (np.integer, np.floating, np.bool_)):
            return value.item()
        if isinstance(value, np.ndarray):
            return json.dumps(value.tolist(), separators=(",", ":"))
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, separators=(",", ":"), default=str)
        return value

    def _record_evaluation_trace(
        self,
        action_dict: Dict[str, int],
        rewards: Dict[str, float],
        infos: Dict[str, Dict[str, Any]],
    ) -> None:
        if self._evaluation_trace_path is None:
            return
        for agent in self.agent_names:
            agent_info = dict(infos.get(agent, {}))
            components = agent_info.pop("reward_components", {})
            row = {
                "algorithm": self._evaluation_trace_label,
                "case": self.profile.name,
                "episode": self._trace_episode,
                "agent": agent,
                "action": int(action_dict[agent]),
                "reward_returned": float(rewards.get(agent, 0.0)),
                **{
                    key: self._trace_value(value)
                    for key, value in agent_info.items()
                },
            }
            if isinstance(components, dict):
                row.update(
                    {
                        f"reward_component_{key}": self._trace_value(value)
                        for key, value in components.items()
                    }
                )
            self._trace_rows.append(row)

    def _write_evaluation_trace(self) -> None:
        if self._evaluation_trace_path is None or not self._trace_rows:
            return
        self._evaluation_trace_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(
            dict.fromkeys(key for row in self._trace_rows for key in row)
        )
        with self._evaluation_trace_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._trace_rows)

    @staticmethod
    
    def _to_int_actions(actions: Iterable[Any]) -> List[int]:
        """Converte as ações do EPyMARL, inclusive tensors CUDA, para int."""

        try:
            import torch
        except ImportError:
            torch = None

        # Caso normal do EPyMARL:
        # tensor com shape [n_agents] ou [n_agents, 1].
        if torch is not None and torch.is_tensor(actions):
            return (
                actions.detach()
                .to(device="cpu")
                .reshape(-1)
                .to(dtype=torch.long)
                .tolist()
            )

        # Também aceita listas contendo tensors ou valores NumPy.
        values: List[int] = []

        for action in actions:
            if torch is not None and torch.is_tensor(action):
                value = (
                    action.detach()
                    .to(device="cpu")
                    .reshape(-1)[0]
                    .item()
                )
            else:
                value = np.asarray(action).reshape(-1)[0].item()

            values.append(int(value))

        return values

    def step(self, actions):
        action_values = self._to_int_actions(actions)
        if len(action_values) != self.n_agents:
            raise ValueError(
                f"Expected {self.n_agents} actions, received {len(action_values)}"
            )

        action_dict = {
            agent: action_values[i] for i, agent in enumerate(self.agent_names)
        }
        obs, rewards, terminations, truncations, infos = self.core.step(action_dict)
        self._obs_dict = obs
        self._infos = infos
        self._record_evaluation_trace(action_dict, rewards, infos)

        # The core returns the same global reward for every UE.
        reward = float(np.mean(list(rewards.values()))) if rewards else 0.0
        terminated = bool(terminations) and all(bool(v) for v in terminations.values())
        truncated = bool(truncations) and all(bool(v) for v in truncations.values())

        step_counts = Counter()
        serving_values = []
        for info in infos.values():
            for key in _EVENT_KEYS:
                step_counts[key] += int(bool(info.get(key, False)))
            if info.get("serving_sat") is not None:
                es = float(info.get("serving_esbps", 0.0) or 0.0)
                serving_values.append(es)
                self._service_es_sum += es
                self._service_es_count += 1

        self._episode_stats.update(step_counts)
        self._episode_stats["steps"] += 1
        self._episode_stats["ue_steps"] += self.n_agents

        connected = sum(
            int(info.get("serving_sat") is not None) for info in infos.values()
        )
        info = {
            **{f"{key}_count": int(value) for key, value in self._episode_stats.items()},
            "serving_esbps_mean": (
                self._service_es_sum / max(self._service_es_count, 1)
            ),
            "step_serving_esbps_mean": float(np.mean(serving_values))
            if serving_values
            else 0.0,
            "connected_fraction": connected / max(self.n_agents, 1),
            "service_availability": 1.0
            - self._episode_stats["outage"]
            / max(self._episode_stats["ue_steps"], 1),
            "episode_limit": terminated and self.core.current_t_idx >= self.episode_limit,
            
        }
        for key, value in info.items():
            if not isinstance(
                value,
                (int, float, bool, np.integer, np.floating, np.bool_),
            ):
                raise TypeError(
                    f"EPyMARL env_info precisa conter apenas valores numéricos. "
                    f"Campo inválido: {key}={value!r}, tipo={type(value).__name__}"
                )
        self._last_info = info
        if terminated or truncated:
            self._write_evaluation_trace()
        return self.get_obs(), reward, terminated, truncated, info

    def get_obs(self):
        zero = np.zeros(self.get_obs_size(), dtype=np.float32)
        return [
            np.asarray(self._obs_dict.get(agent, zero), dtype=np.float32).reshape(-1)
            for agent in self.agent_names
        ]

    def get_obs_agent(self, agent_id):
        return self.get_obs()[int(agent_id)]

    def get_obs_size(self):
        return int(self.core.obs_shape)

    def get_state(self):
        # At episode end, core.get_global_state() already returns zeros.
        return np.asarray(self.core.get_global_state(), dtype=np.float32).reshape(-1)

    def get_state_size(self):
        return int(self.core.state_shape)

    def get_avail_actions(self):
        if self.profile.use_action_mask:
            return self.core.get_avail_actions().astype(np.int32).tolist()
        return np.ones((self.n_agents, self.n_actions), dtype=np.int32).tolist()

    def get_avail_agent_actions(self, agent_id):
        return self.get_avail_actions()[int(agent_id)]

    def get_total_actions(self):
        return int(self.n_actions)

    def get_env_info(self):
        return {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
        }

    def get_stats(self):
        return dict(self._last_info)

    def seed(self, seed=None):
        self._seed = self._seed if seed is None else int(seed)
        return [self._seed]

    def render(self):
        return self.core.render()

    def close(self):
        self._write_evaluation_trace()
        return self.core.close()

    def save_replay(self):
        return None
