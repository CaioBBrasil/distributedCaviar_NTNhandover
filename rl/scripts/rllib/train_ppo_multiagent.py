#!/usr/bin/env python3
"""Train parameter-sharing multi-agent PPO on ILCHO cases.

This script keeps RLlib's old API stack intentionally because the custom
ModelV2 action mask is stable and compact for Ray 2.55.x. It also keeps
manual TensorBoard logging through torch.utils.tensorboard.SummaryWriter.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Optional
import shutil

import numpy as np
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.models import ModelCatalog
from ray.rllib.policy.policy import PolicySpec
from ray.tune.registry import register_env

from ilcho_env.paper.config import default_env_config as paper_default_env_config
from ilcho_env.paper.config import get_case_profile as get_paper_profile
from ilcho_env.paper.rllib_env import PaperRLLibMultiAgentEnv
from ilcho_env.proposed.config import CASE_PROFILES
from ilcho_env.proposed.config import default_env_config as proposed_default_env_config
from ilcho_env.proposed.config import get_case_profile as get_proposed_profile
from ilcho_env.proposed.rllib_callbacks import ILCHOMetricsCallbacks
from ilcho_env.proposed.rllib_env import RLLibILCHOMultiAgentEnv
from ilcho_env.proposed.rllib_model import TorchMaskedMLP

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - depends on optional runtime package.
    SummaryWriter = None
    
ENV_NAME = "ilcho_multiagent_v1"
POLICY_ID = "shared_ppo"


def case_components(case: str):
    if case == "paper":
        return (
            get_paper_profile("paper"),
            paper_default_env_config("paper"),
            PaperRLLibMultiAgentEnv,
        )
    return (
        get_proposed_profile(case),
        proposed_default_env_config(case),
        RLLibILCHOMultiAgentEnv,
    )

def parse_rollout_fragment_length(value: str):
    """Accept RLlib's 'auto' or an integer rollout fragment length."""
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    try:
        parsed = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--rollout-fragment-length must be 'auto' or a positive integer"
        ) from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "--rollout-fragment-length must be 'auto' or a positive integer"
        )
    return parsed


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=sorted((*CASE_PROFILES, "paper")), required=True)
    data = p.add_mutually_exclusive_group(required=True)
    data.add_argument("--measurement", help="Raw output_Satpathloss JSON/JSONL file.")
    data.add_argument("--dataframe", help="Prepared ILCHO dataframe pickle (faster startup).")
    p.add_argument("--sat-positions", default=None)
    p.add_argument("--ue-positions", default=None)
    p.add_argument("--output", default="results/rllib_ppo")
    p.add_argument("--tensorboard-dir", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-env-steps", type=int, default=1_000_000)
    p.add_argument("--num-env-runners", type=int, default=0)
    p.add_argument("--num-gpus", type=float, default=0.0)
    p.add_argument("--train-batch-size", type=int, default=2_000)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--num-epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lambda", dest="lambda_", type=float, default=0.95)
    p.add_argument("--entropy-coeff", type=float, default=0.01)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument(
        "--resume-from",
        default=None,
        help="Resume training state and counters from an RLlib checkpoint directory.",
    )
    p.add_argument("--n-candidates", type=int, default=17)
    p.add_argument("--max-channels-per-sat", type=int, default=8)
    p.add_argument(
        "--load-balance-threshold",
        type=float,
        default=0.70,
        help=(
            "Maximum satellite load ratio accepted by the action mask. For "
            "example, 0.70 with 8 channels permits a projected load of 5."
        ),
    )
    p.add_argument(
        "--load-balance-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable or disable projected-load filtering in the discrete action mask.",
    )
    p.add_argument(
        "--persistent-preparation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep a prepared CHO target across timestamps until execution, "
            "replacement, cancellation, or expiration. Disable only for the "
            "preparation-persistence ablation."
        ),
    )
    p.add_argument("--distance-offset-m", type=float, default=50_000.0)
    p.add_argument("--min-elevation-deg", type=float, default=30.0)
    p.add_argument(
        "--candidate-order",
        default=None,
        help="Candidate ranking; defaults to the selected environment profile.",
    )
    p.add_argument("--ray-address", default=None)

    # Rollout collection. Keep complete episodes by default because one env step
    # represents one physical timestamp with all UEs acting simultaneously.
    p.add_argument(
        "--rollout-fragment-length",
        type=parse_rollout_fragment_length,
        default="auto",
    )
    p.add_argument(
        "--batch-mode",
        choices=("complete_episodes", "truncate_episodes"),
        default="complete_episodes",
    )

    # Environment speed/debug switches. The fast defaults avoid loading position
    # logs, avoid keeping debug events, avoid DataFrame copies, and skip expensive
    # invariant checks during PPO rollouts. Enable the debug flags only when
    # validating the environment.
    p.add_argument(
        "--use-position-logs",
        action="store_true",
        help=(
            "Load and merge satellite/UE position logs. Leave disabled for "
            "training when positions are not used by observations or rewards."
        ),
    )
    p.add_argument(
        "--validate-invariants",
        action="store_true",
        help="Run expensive per-step invariant checks. Use for debugging only.",
    )
    p.add_argument(
        "--copy-df",
        action="store_true",
        help=(
            "Force the core environment to copy the dataframe. Slower but useful "
            "when debugging accidental mutation."
        ),
    )
    p.add_argument(
        "--cut-candidates-in-loader",
        action="store_true",
        help=(
            "Pre-cut the dataframe to the top-N candidates during loading. Faster, "
            "but can change behavior if a serving/prepared satellite leaves top-N."
        ),
    )
    p.add_argument(
        "--verbose-filter",
        action="store_true",
        help="Print dataset filtering diagnostics during environment creation.",
    )
    p.add_argument(
        "--debug-mode",
        action="store_true",
        help="Enable environment debug printing. Not recommended during training.",
    )
    p.add_argument(
        "--debug-log-path",
        default=None,
        help="Optional JSONL debug log path. Only useful with --debug-mode.",
    )
    p.add_argument(
        "--keep-debug-events",
        action="store_true",
        help="Keep debug events in memory. Disable during training for speed.",
    )

    # ES-smooth reward weights. Defaults are normalised values preserving the
    # previously discussed proportions.
    p.add_argument("--es-reward-weight", type=float, default=None)
    p.add_argument("--prep-reward-weight", type=float, default=None)
    p.add_argument("--ho-gain-weight", type=float, default=None)
    p.add_argument("--min-ho-gain", type=float, default=None)
    p.add_argument("--ho-cost", type=float, default=None)
    p.add_argument("--rescue-bonus", type=float, default=None)
    p.add_argument("--hof-cost", type=float, default=None)
    p.add_argument("--outage-cost", type=float, default=None)
    p.add_argument("--invalid-action-cost", type=float, default=None)
    p.add_argument("--prep-sigmoid-scale", type=float, default=None)
    return p


def nested_get(data: Dict[str, Any], *paths, default=0):
    for path in paths:
        cur: Any = data
        ok = True
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                ok = False
                break
            cur = cur[key]
        if ok:
            return cur
    return default


def sampled_env_steps(result: Dict[str, Any]) -> int:
    return int(
        nested_get(
            result,
            ("num_env_steps_sampled_lifetime",),
            ("num_env_steps_sampled",),
            ("env_runners", "num_env_steps_sampled_lifetime"),
            ("sampler_results", "num_env_steps_sampled"),
            ("timesteps_total",),
            default=0,
        )
    )


def save_checkpoint(
    algo,
    destination: Path | str,
    overwrite: bool = True,
) -> str:
    destination = Path(destination).expanduser().resolve()

    if destination.exists() and overwrite:
        shutil.rmtree(destination)

    destination.mkdir(parents=True, exist_ok=False)
    algo.save_checkpoint(str(destination))
    return str(destination)


def checkpoint_iteration(path: Path) -> int:
    """Return the iteration encoded by an iteration_XXXXX checkpoint name."""
    match = re.fullmatch(r"iteration_(\d+)", path.name)
    return int(match.group(1)) if match else 0


def _custom_metric(custom: Dict[str, Any], name: str):
    # RLlib normally appends _mean while aggregating callback custom metrics.
    for key in (f"{name}_mean", name):
        value = custom.get(key)
        if isinstance(value, (int, float)) and np.isfinite(float(value)):
            return float(value)
    return None


def _reward_component_names() -> Iterable[str]:
    return (
        "reward_components/total_mean",
        "reward_components/service_mean",
        "reward_components/q_before_mean",
        "reward_components/q_after_mean",
        "reward_components/delta_q_mean",
        "reward_components/effective_ho_gain_mean",
        "reward_components/ho_gain_mean",
        "reward_components/ho_cost_mean",
        "reward_components/rescue_mean",
        "reward_components/rescue_bonus_mean",
        "reward_components/hof_cost_mean",
        "reward_components/outage_cost_mean",
        "reward_components/invalid_action_cost_mean",
        # Legacy component names kept for reading older experiments.
        "reward_components/reward_total_mean",
        "reward_components/q_serving_mean",
        "reward_components/q_prepared_mean",
        "reward_components/es_before_mean",
        "reward_components/es_after_mean",
        "reward_components/es_prepared_mean",
        "reward_components/delta_es_prepared_mean",
        "reward_components/service_term_mean",
        "reward_components/prep_term_mean",
        "reward_components/ho_gain_term_mean",
        "reward_components/ho_cost_term_mean",
        "reward_components/hof_cost_term_mean",
        "reward_components/outage_cost_term_mean",
        "reward_components/invalid_cost_term_mean",
        "actions/raw_action_mean",
        "actions/quantized_action_mean",
    )


def flatten_result(result: Dict[str, Any], iteration: int) -> Dict[str, Any]:
    env_results = result.get("env_runners", result.get("sampler_results", {}))
    custom = env_results.get("custom_metrics", result.get("custom_metrics", {}))
    row = {
        "training_iteration": iteration,
        "env_steps": sampled_env_steps(result),
        "episode_return_mean": env_results.get(
            "episode_return_mean", result.get("episode_reward_mean")
        ),
        "episode_len_mean": env_results.get(
            "episode_len_mean", result.get("episode_len_mean")
        ),
        "time_total_s": result.get("time_total_s"),
    }
    for name in (
        "service_availability",
        "serving_esbps_mean",
        "cho_success_rate",
        "cho_success_count",
        "cho_failure_count",
        "outage_count",
        "outage_rate",
        "hof_count",
        "hof_rate",
        "attach_failure_count",
        "forced_reconnect_failure_count",
        "preparation_changed_count",
        "preparation_cancelled_count",
        "invalid_action_count",
        "invalid_action_rate",
        "no_candidate_count",
        "mask/action_mask_valid_count_mean",
        "mask/action_mask_accessible_count_mean",
        "mask/action_mask_load_blocked_count_mean",
        "mask/action_mask_load_blocked_fraction_mean",
        "mask/action_mask_valid_fraction_mean",
        "mask/action_mask_fallback_mean",
    ):
        row[f"custom/{name}"] = _custom_metric(custom, name)

    for name in _reward_component_names():
        row[f"custom/{name}"] = _custom_metric(custom, name)
    return row


def _is_numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and np.isfinite(float(value))


def write_tensorboard_scalars(writer, row: Dict[str, Any], step: int) -> None:
    if writer is None:
        return
    for key, value in row.items():
        if key in {"training_iteration", "env_steps"}:
            continue
        if _is_numeric(value):
            writer.add_scalar(key.replace("/", "_"), float(value), step)
    writer.flush()


def main() -> None:
    args = parser().parse_args()
    profile, env_config, env_class = case_components(args.case)
    output = Path(args.output) / args.case / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)

    tensorboard_dir = (
        Path(args.tensorboard_dir)
        if args.tensorboard_dir is not None
        else output / "tensorboard"
    )
    tensorboard_dir.mkdir(parents=True, exist_ok=True)

    # Position logs are usually not needed for the current observation/reward.
    # Keeping them out of the dataframe makes every Ray worker start faster and
    # uses less memory. They can still be enabled explicitly for debugging.
    sat_position_path = args.sat_positions if args.use_position_logs else None
    ue_position_path = args.ue_positions if args.use_position_logs else None

    env_config.update(
        {
            "case": args.case,
            "measurement_path": args.measurement,
            "dataframe_path": args.dataframe,
            "sat_position_path": sat_position_path,
            "ue_position_path": ue_position_path,
            "use_position_logs": bool(args.use_position_logs),
            "n_candidates": args.n_candidates,
            "max_channels_per_sat": args.max_channels_per_sat,
            "load_ratio_invalid_threshold": args.load_balance_threshold,
            "using_lb_at_mask": bool(args.load_balance_mask),
            "persistent_preparation": bool(args.persistent_preparation),
            "distance_offset_m": args.distance_offset_m,
            "min_elevation_deg": args.min_elevation_deg,
            "candidate_order": args.candidate_order or env_config["candidate_order"],
            "verbose_filter": bool(args.verbose_filter),
            "debug_mode": bool(args.debug_mode),
            "debug_log_path": args.debug_log_path,
            "keep_debug_events": bool(args.keep_debug_events),
            "debug_raise_on_invariant_error": bool(args.validate_invariants),
            "validate_invariants": bool(args.validate_invariants),
            "copy_df": bool(args.copy_df),
            "cut_candidates_in_loader": bool(args.cut_candidates_in_loader),
            "use_continuous_actions": profile.use_continuous_actions,
        }
    )
    if args.case == "paper":
        # The paper mask excludes only inaccessible/padded candidates. Capacity
        # remains an execution outcome and can therefore produce a HOF.
        env_config["using_lb_at_mask"] = False

    for cli_name, config_name in (
        ("es_reward_weight", "es_reward_weight"),
        ("prep_reward_weight", "prep_reward_weight"),
        ("ho_gain_weight", "ho_gain_weight"),
        ("min_ho_gain", "min_ho_gain"),
        ("ho_cost", "ho_cost"),
        ("rescue_bonus", "rescue_bonus"),
        ("hof_cost", "hof_cost"),
        ("outage_cost", "outage_cost"),
        ("invalid_action_cost", "invalid_action_cost"),
        ("prep_sigmoid_scale", "prep_sigmoid_scale"),
    ):
        value = getattr(args, cli_name)
        if value is not None:
            env_config[config_name] = value

    with open(output / "env_config.json", "w", encoding="utf-8") as f:
        json.dump(env_config, f, indent=2, ensure_ascii=False)

    print(
        "env_speed_config="
        f"use_position_logs={env_config.get('use_position_logs')} "
        f"validate_invariants={env_config.get('validate_invariants')} "
        f"copy_df={env_config.get('copy_df')} "
        f"cut_candidates_in_loader={env_config.get('cut_candidates_in_loader')} "
        f"keep_debug_events={env_config.get('keep_debug_events')}"
        f" load_balance_mask={env_config.get('using_lb_at_mask')}"
        f" load_balance_threshold={env_config.get('load_ratio_invalid_threshold')}"
        f" persistent_preparation={env_config.get('persistent_preparation')}"
    )

    env_name = f"{ENV_NAME}_{args.case}"
    register_env(env_name, lambda cfg: env_class(dict(cfg)))
    ModelCatalog.register_custom_model("ilcho_masked_mlp", TorchMaskedMLP)

    # Probe once to define the shared policy spaces explicitly.
    probe = env_class(env_config)
    first_agent = probe.possible_agents[0]
    obs_space = probe.get_observation_space(first_agent)
    action_space = probe.get_action_space(first_agent)
    probe.close()

    model = {"fcnet_hiddens": [256, 256], "fcnet_activation": "tanh"}
    if profile.use_action_mask:
        model["custom_model"] = "ilcho_masked_mlp"

    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment(env=env_name, env_config=env_config)
        .framework("torch")
        .env_runners(
            num_env_runners=args.num_env_runners,
            rollout_fragment_length=args.rollout_fragment_length,
            batch_mode=args.batch_mode,
        )
        .training(
            gamma=args.gamma,
            lambda_=args.lambda_,
            lr=args.lr,
            train_batch_size=args.train_batch_size,
            minibatch_size=args.minibatch_size,
            num_epochs=args.num_epochs,
            entropy_coeff=args.entropy_coeff,
            clip_param=0.2,
            vf_clip_param=10.0,
            model=model,
        )
        .multi_agent(
            policies={
                POLICY_ID: PolicySpec(
                    observation_space=obs_space,
                    action_space=action_space,
                )
            },
            policy_mapping_fn=lambda agent_id, *a, **k: POLICY_ID,
            count_steps_by="env_steps",
        )
        .resources(num_gpus=args.num_gpus)
        .callbacks(ILCHOMetricsCallbacks)
        .debugging(seed=args.seed, log_level="WARN")
    )

    ray.init(address=args.ray_address or None, ignore_reinit_error=True)
    algo = config.build()
    resume_path = None
    resumed_iteration = 0
    if args.resume_from is not None:
        resume_path = Path(args.resume_from).expanduser().resolve()
        if not resume_path.is_dir():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        algo.restore(str(resume_path))
        resumed_iteration = checkpoint_iteration(resume_path)
        print(
            f"resumed_from={resume_path} "
            f"checkpoint_iteration={resumed_iteration}"
        )

    writer = None
    if SummaryWriter is not None:
        writer = SummaryWriter(log_dir=str(tensorboard_dir))
        writer.add_text("config/env_config", json.dumps(env_config, indent=2), 0)
        writer.add_text("config/case_profile", json.dumps(profile.__dict__, indent=2), 0)
        writer.flush()
        print(f"tensorboard_logdir={tensorboard_dir.resolve()}")
    else:
        print("TensorBoard writer unavailable: torch.utils.tensorboard could not be imported")

    history_path = output / "training_metrics.csv"
    jsonl_path = output / "training_results.jsonl"
    wrote_header = history_path.exists() and history_path.stat().st_size > 0

    try:
        iteration = resumed_iteration
        while True:
            iteration += 1
            result = algo.train()
            row = flatten_result(result, iteration)
            print(
                f"iter={iteration} env_steps={row['env_steps']} "
                f"return={row['episode_return_mean']} "
                f"availability={row.get('custom/service_availability')} "
                f"es={row.get('custom/serving_esbps_mean')}"
            )

            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

            with open(history_path, "a", newline="", encoding="utf-8") as f:
                writer_csv = csv.DictWriter(f, fieldnames=list(row.keys()))
                if not wrote_header:
                    writer_csv.writeheader()
                    wrote_header = True
                writer_csv.writerow(row)

            write_tensorboard_scalars(writer, row, int(row["env_steps"] or iteration))

            if iteration % args.checkpoint_every == 0:
                checkpoint = save_checkpoint(
                    algo, output / "checkpoints" / f"iteration_{iteration:05d}"
                )
                print(f"checkpoint={checkpoint}")

            if row["env_steps"] >= args.stop_env_steps:
                break

        checkpoint = save_checkpoint(algo, output / "checkpoints" / "final")
        print(f"final_checkpoint={checkpoint}")
        print(f"tensorboard_logdir={tensorboard_dir.resolve()}")
    finally:
        if writer is not None:
            writer.close()
        algo.stop()
        ray.shutdown()


if __name__ == "__main__":
    main()
