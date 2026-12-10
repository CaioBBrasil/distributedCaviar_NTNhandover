"""Backward-compatible dispatcher for paper and proposed environment families.

New code should import from :mod:`ilcho_env.paper` or
:mod:`ilcho_env.proposed` directly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping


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

def get_case_profile(case: str) -> CaseProfile:
    key = str(case).strip().lower()
    if key not in CASE_PROFILES:
        raise ValueError(f"Unknown case {case!r}. Use one of {sorted(CASE_PROFILES)}")
    return CASE_PROFILES[key]


def default_env_config(case: str = "proposed") -> Dict[str, Any]:
    """Return defaults from the selected environment family."""
    profile = get_case_profile(case)
    if profile.name == "paper":
        from .paper.config import default_env_config as paper_defaults

        return paper_defaults()

    from .proposed.config import default_env_config as proposed_defaults

    return proposed_defaults(profile.name)


def make_core_env(config: Mapping[str, Any]):
    """Compatibility dispatcher for paper and proposed environment families."""
    case = str(config.get("case", "proposed")).strip().lower()
    if case == "paper":
        from .paper.config import make_core_env as make_paper_env

        return make_paper_env(config)

    from .proposed.config import make_core_env as make_proposed_env

    return make_proposed_env(config)
