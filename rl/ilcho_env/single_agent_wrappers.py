"""Gymnasium wrappers that expose the ILCHO PettingZoo core as one agent.

Two formulations are provided.

``ILCHOSequentialSingleAgentEnv``
    The controller observes one UE at a time and selects one candidate for that
    UE. The physical timestamp is advanced only after every UE has received an
    action. Intermediate substeps return reward 0; the global environment
    reward is returned after the last UE decision of the timestamp.

``ILCHOCentralizedSingleAgentEnv``
    The controller observes all UEs at the current timestamp and returns one
    candidate index per UE through a ``MultiDiscrete`` action.

Both wrappers preserve the exact handover, capacity, outage, and reward logic
implemented by the validated PettingZoo environment. They only change how the
same transition is presented to a single-agent learning algorithm.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .cases import get_case_profile, make_core_env


_EVENT_KEYS: tuple[str, ...] = (
    "preparation_changed",
    "prepared_target_expired",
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
    "outage",
    "invalid_action",
    "no_candidate",
)


@dataclass(frozen=True)
class ObservationLayout:
    core_size: int
    mask_size: int
    context_size: int

    @property
    def total_size(self) -> int:
        return self.core_size + self.mask_size + self.context_size


class _ILCHOSingleAgentBase(gym.Env):
    """Shared utilities for the sequential and centralized wrappers."""

    metadata = {"render_modes": ["human"], "render_fps": 1}

    def __init__(
        self,
        env_config: Mapping[str, Any],
        *,
        include_action_mask_in_observation: Optional[bool] = None,
        use_hard_action_mask: Optional[bool] = None,
        include_context: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.env_config = dict(env_config)
        self.profile = get_case_profile(str(self.env_config.get("case", "proposed")))
        self.core = make_core_env(self.env_config)

        self.agent_names = list(self.core.possible_agents)
        self.n_ues = len(self.agent_names)
        self.n_candidates = int(self.core.n_candidates)
        self.render_mode = render_mode

        if include_action_mask_in_observation is None:
            include_action_mask_in_observation = self.profile.use_action_mask
        if use_hard_action_mask is None:
            use_hard_action_mask = self.profile.use_action_mask

        self.include_action_mask_in_observation = bool(
            include_action_mask_in_observation
        )
        self.use_hard_action_mask = bool(use_hard_action_mask)
        self.include_context = bool(include_context)

        self._obs_by_ue: Dict[str, np.ndarray] = {}
        self._infos_by_ue: Dict[str, Dict[str, Any]] = {}
        self._episode_done = False
        self._physical_steps = 0
        self._decision_steps = 0

    @property
    def physical_episode_limit(self) -> int:
        return int(self.core.episode_limit)

    def _actual_action_masks(self) -> np.ndarray:
        """Return one valid-action row per UE in the stable UE order."""
        if self._episode_done or self.core.current_t_idx >= self.core.episode_limit:
            return np.ones((self.n_ues, self.n_candidates), dtype=np.int8)

        masks = np.asarray(self.core.get_avail_actions(), dtype=np.int8)
        expected = (self.n_ues, self.n_candidates)
        if masks.shape != expected:
            raise RuntimeError(
                f"Unexpected ILCHO action-mask shape {masks.shape}; expected {expected}"
            )
        return masks

    def _learning_action_masks(self) -> np.ndarray:
        """Return masks exposed to MaskablePPO.

        The paper case can intentionally disable hard masking, in which case all
        nominal actions remain available to the learning algorithm.
        """
        if self.use_hard_action_mask:
            return self._actual_action_masks().astype(bool)
        return np.ones((self.n_ues, self.n_candidates), dtype=bool)

    def _zero_local_observation(self) -> np.ndarray:
        return np.zeros(int(self.core.obs_shape), dtype=np.float32)

    def _local_observation(self, ue_name: str) -> np.ndarray:
        value = self._obs_by_ue.get(ue_name)
        if value is None:
            return self._zero_local_observation()
        return np.asarray(value, dtype=np.float32).reshape(-1)

    def _global_observation(self) -> np.ndarray:
        return np.concatenate(
            [self._local_observation(ue_name) for ue_name in self.agent_names]
        ).astype(np.float32, copy=False)

    def _aggregate_transition_info(
        self,
        infos: Mapping[str, Mapping[str, Any]],
        *,
        global_reward: float,
    ) -> Dict[str, Any]:
        counts = {
            key: int(sum(bool(info.get(key, False)) for info in infos.values()))
            for key in _EVENT_KEYS
        }

        serving_es = [
            float(info.get("serving_esbps", 0.0) or 0.0)
            for info in infos.values()
            if info.get("serving_sat") is not None
        ]
        connected = len(serving_es)

        transition_time_idx = None
        transition_time = None
        invariant_errors: list[str] = []
        if infos:
            first_info = next(iter(infos.values()))
            transition_time_idx = first_info.get("transition_time_idx")
            transition_time = first_info.get("transition_time")
            raw_errors = first_info.get("invariant_errors", [])
            if isinstance(raw_errors, Sequence) and not isinstance(raw_errors, str):
                invariant_errors = [str(value) for value in raw_errors]

        return {
            "physical_step_completed": True,
            "physical_time_idx": transition_time_idx,
            "physical_time": transition_time,
            "next_physical_time_idx": None
            if self._episode_done
            else int(self.core.current_t_idx),
            "global_reward": float(global_reward),
            "connected_ues": int(connected),
            "connected_fraction": float(connected / max(self.n_ues, 1)),
            "serving_esbps_mean": float(np.mean(serving_es)) if serving_es else 0.0,
            "service_availability_step": float(
                1.0 - counts["outage"] / max(self.n_ues, 1)
            ),
            "invariant_errors": invariant_errors,
            **{f"{key}_count": value for key, value in counts.items()},
        }

    def render(self) -> None:
        self.core.render()

    def close(self) -> None:
        self.core.close()


class ILCHOSequentialSingleAgentEnv(_ILCHOSingleAgentBase):
    """Single controller that decides for one UE per Gymnasium step.

    A complete physical timestamp consists of ``n_ues`` Gymnasium steps. The
    same controller/policy is reused for every UE. The core environment is only
    advanced after the last UE action has been collected, preserving the
    simultaneous physical transition and capacity arbitration of the original
    multi-agent environment.

    This wrapper has a ``Discrete(n_candidates)`` action space and is therefore
    directly compatible with SB3 PPO and DQN. MaskablePPO can additionally use
    :meth:`action_masks`.
    """

    def __init__(
        self,
        env_config: Mapping[str, Any],
        *,
        include_action_mask_in_observation: Optional[bool] = None,
        use_hard_action_mask: Optional[bool] = None,
        include_context: bool = True,
        shuffle_ue_order: bool = False,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__(
            env_config,
            include_action_mask_in_observation=include_action_mask_in_observation,
            use_hard_action_mask=use_hard_action_mask,
            include_context=include_context,
            render_mode=render_mode,
        )

        self.shuffle_ue_order = bool(shuffle_ue_order)
        self.action_space = spaces.Discrete(self.n_candidates)

        mask_size = self.n_candidates if self.include_action_mask_in_observation else 0
        # Context = UE position in current timestamp, last-UE flag, timestamp progress.
        context_size = 3 if self.include_context else 0
        self.observation_layout = ObservationLayout(
            core_size=int(self.core.obs_shape),
            mask_size=mask_size,
            context_size=context_size,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_layout.total_size,),
            dtype=np.float32,
        )

        self._ue_order = list(self.agent_names)
        self._ue_cursor = 0
        self._pending_actions: Dict[str, int] = {}

    @property
    def decision_episode_limit(self) -> int:
        return self.physical_episode_limit * self.n_ues

    @property
    def current_ue(self) -> str:
        return self._ue_order[self._ue_cursor]

    def _set_order_for_timestamp(self) -> None:
        self._ue_order = list(self.agent_names)
        if self.shuffle_ue_order:
            self.np_random.shuffle(self._ue_order)

    def _current_context(self) -> np.ndarray:
        if not self.include_context:
            return np.empty(0, dtype=np.float32)

        ue_progress = (
            self._ue_cursor / max(self.n_ues - 1, 1)
            if self.n_ues > 1
            else 0.0
        )
        is_last_ue = float(self._ue_cursor == self.n_ues - 1)
        time_progress = self.core.current_t_idx / max(self.core.episode_limit - 1, 1)
        return np.asarray(
            [ue_progress, is_last_ue, time_progress], dtype=np.float32
        )

    def _observation(self) -> np.ndarray:
        if self._episode_done:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        parts = [self._local_observation(self.current_ue)]
        if self.include_action_mask_in_observation:
            ue_idx = self.agent_names.index(self.current_ue)
            parts.append(self._actual_action_masks()[ue_idx].astype(np.float32))
        if self.include_context:
            parts.append(self._current_context())
        return np.concatenate(parts).astype(np.float32, copy=False)

    def action_masks(self) -> np.ndarray:
        """Mask for the UE currently being processed.

        ``True`` means that the action is selectable. This is the method name
        expected by ``sb3_contrib.MaskablePPO``.
        """
        if self._episode_done:
            return np.ones(self.n_candidates, dtype=bool)
        ue_idx = self.agent_names.index(self.current_ue)
        return self._learning_action_masks()[ue_idx].copy()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        del options

        self._obs_by_ue, self._infos_by_ue = self.core.reset(seed=seed)
        self._episode_done = False
        self._physical_steps = 0
        self._decision_steps = 0
        self._ue_cursor = 0
        self._pending_actions = {}
        self._set_order_for_timestamp()

        info = {
            "current_ue": self.current_ue,
            "ue_cursor": self._ue_cursor,
            "physical_time_idx": int(self.core.current_t_idx),
            "physical_step_completed": False,
            "action_mask": self.action_masks(),
        }
        return self._observation(), info

    def step(
        self, action: int | np.integer | np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._episode_done:
            raise RuntimeError("step() called after episode termination; call reset()")

        action_value = int(np.asarray(action).reshape(-1)[0])
        if not self.action_space.contains(action_value):
            raise ValueError(
                f"Action {action_value} outside Discrete({self.n_candidates})"
            )

        decided_ue = self.current_ue
        mask_before = self.action_masks()
        self._pending_actions[decided_ue] = action_value
        self._decision_steps += 1

        is_last_ue = self._ue_cursor == self.n_ues - 1
        if not is_last_ue:
            self._ue_cursor += 1
            info = {
                "decision_ue": decided_ue,
                "selected_action": action_value,
                "selected_action_was_available": bool(mask_before[action_value]),
                "current_ue": self.current_ue,
                "ue_cursor": self._ue_cursor,
                "pending_actions": len(self._pending_actions),
                "physical_time_idx": int(self.core.current_t_idx),
                "physical_step_completed": False,
                "action_mask": self.action_masks(),
            }
            return self._observation(), 0.0, False, False, info

        if set(self._pending_actions) != set(self.agent_names):
            missing = sorted(set(self.agent_names) - set(self._pending_actions))
            raise RuntimeError(f"Missing sequential actions for UEs: {missing}")

        obs, rewards, terminations, truncations, infos = self.core.step(
            dict(self._pending_actions)
        )
        self._obs_by_ue = obs
        self._infos_by_ue = infos
        self._physical_steps += 1

        terminated = bool(terminations) and all(bool(v) for v in terminations.values())
        truncated = bool(truncations) and all(bool(v) for v in truncations.values())
        self._episode_done = bool(terminated or truncated)
        global_reward = float(np.mean(list(rewards.values()))) if rewards else 0.0

        transition_info = self._aggregate_transition_info(
            infos, global_reward=global_reward
        )
        transition_info.update(
            {
                "decision_ue": decided_ue,
                "selected_action": action_value,
                "selected_action_was_available": bool(mask_before[action_value]),
                "decisions_in_physical_step": self.n_ues,
                "physical_steps": self._physical_steps,
                "decision_steps": self._decision_steps,
            }
        )

        self._pending_actions = {}
        self._ue_cursor = 0
        if not self._episode_done:
            self._set_order_for_timestamp()
            transition_info["current_ue"] = self.current_ue
            transition_info["ue_cursor"] = self._ue_cursor
            transition_info["action_mask"] = self.action_masks()

        return (
            self._observation(),
            global_reward,
            terminated,
            truncated,
            transition_info,
        )


class ILCHOCentralizedSingleAgentEnv(_ILCHOSingleAgentBase):
    """Single controller that decides for every UE in one Gymnasium step.

    The action is a one-dimensional ``MultiDiscrete`` vector with one candidate
    index per UE, ordered according to ``agent_names``. PPO and MaskablePPO
    support this action space. Stock SB3 DQN does not.
    """

    def __init__(
        self,
        env_config: Mapping[str, Any],
        *,
        include_action_mask_in_observation: Optional[bool] = None,
        use_hard_action_mask: Optional[bool] = None,
        include_context: bool = True,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__(
            env_config,
            include_action_mask_in_observation=include_action_mask_in_observation,
            use_hard_action_mask=use_hard_action_mask,
            include_context=include_context,
            render_mode=render_mode,
        )

        # A flat nvec is intentionally used because SB3 does not accept
        # multi-dimensional MultiDiscrete nvec arrays.
        self.action_space = spaces.MultiDiscrete(
            np.full(self.n_ues, self.n_candidates, dtype=np.int64)
        )

        core_size = self.n_ues * int(self.core.obs_shape)
        mask_size = (
            self.n_ues * self.n_candidates
            if self.include_action_mask_in_observation
            else 0
        )
        context_size = 1 if self.include_context else 0
        self.observation_layout = ObservationLayout(
            core_size=core_size,
            mask_size=mask_size,
            context_size=context_size,
        )
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_layout.total_size,),
            dtype=np.float32,
        )

    @property
    def decision_episode_limit(self) -> int:
        return self.physical_episode_limit

    def _observation(self) -> np.ndarray:
        if self._episode_done:
            return np.zeros(self.observation_space.shape, dtype=np.float32)

        parts = [self._global_observation()]
        if self.include_action_mask_in_observation:
            parts.append(self._actual_action_masks().reshape(-1).astype(np.float32))
        if self.include_context:
            time_progress = self.core.current_t_idx / max(
                self.core.episode_limit - 1, 1
            )
            parts.append(np.asarray([time_progress], dtype=np.float32))
        return np.concatenate(parts).astype(np.float32, copy=False)

    def action_masks(self) -> np.ndarray:
        """Flattened mask expected for a MultiDiscrete MaskablePPO policy.

        The values are grouped by UE: all candidate masks for UE 0, followed by
        all candidate masks for UE 1, and so on.
        """
        return self._learning_action_masks().reshape(-1).copy()

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        del options

        self._obs_by_ue, self._infos_by_ue = self.core.reset(seed=seed)
        self._episode_done = False
        self._physical_steps = 0
        self._decision_steps = 0

        info = {
            "agent_order": tuple(self.agent_names),
            "physical_time_idx": int(self.core.current_t_idx),
            "physical_step_completed": False,
            "action_mask": self.action_masks(),
        }
        return self._observation(), info

    def step(
        self, action: np.ndarray | Sequence[int]
    ) -> tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self._episode_done:
            raise RuntimeError("step() called after episode termination; call reset()")

        action_array = np.asarray(action, dtype=np.int64).reshape(-1)
        if action_array.shape != (self.n_ues,):
            raise ValueError(
                f"Expected {self.n_ues} actions, received shape {action_array.shape}"
            )
        if not self.action_space.contains(action_array):
            raise ValueError(
                f"Action vector is outside MultiDiscrete({self.action_space.nvec})"
            )

        mask_before = self._learning_action_masks()
        selected_available = np.asarray(
            [mask_before[i, value] for i, value in enumerate(action_array)],
            dtype=bool,
        )
        action_dict = {
            ue_name: int(action_array[i])
            for i, ue_name in enumerate(self.agent_names)
        }

        obs, rewards, terminations, truncations, infos = self.core.step(action_dict)
        self._obs_by_ue = obs
        self._infos_by_ue = infos
        self._physical_steps += 1
        self._decision_steps += 1

        terminated = bool(terminations) and all(bool(v) for v in terminations.values())
        truncated = bool(truncations) and all(bool(v) for v in truncations.values())
        self._episode_done = bool(terminated or truncated)
        global_reward = float(np.mean(list(rewards.values()))) if rewards else 0.0

        transition_info = self._aggregate_transition_info(
            infos, global_reward=global_reward
        )
        transition_info.update(
            {
                "agent_order": tuple(self.agent_names),
                "selected_actions": action_array.copy(),
                "selected_actions_available": selected_available,
                "selected_unavailable_count": int((~selected_available).sum()),
                "physical_steps": self._physical_steps,
                "decision_steps": self._decision_steps,
            }
        )
        if not self._episode_done:
            transition_info["action_mask"] = self.action_masks()

        return (
            self._observation(),
            global_reward,
            terminated,
            truncated,
            transition_info,
        )
