# Reproducible LEO NTN handover experiments

This directory contains the code required to train and evaluate the proposed
load-aware PPO method, PPO under the ILCHO-oriented formulation, QMIX under the
same reference formulation, and the Holder, maximum-elevation, and one-step
lookahead baselines.

The repository intentionally excludes generated artifacts: datasets,
checkpoints, logs, transition-level CSV files, virtual environments, plots, and
article sources. The exact processed traces are distributed separately and are
identified by SHA-256 checksums in `Dataset/manifest.sha256`.

## Repository contents

- `ilcho_env/`: common, proposed, and paper-oriented environments and wrappers.
- `scripts/rllib/`: PPO training and evaluation.
- `scripts/epymarl/`: pinned EPyMARL setup, QMIX training, and evaluation.
- `scripts/evaluate_baseline_policies.py`: deterministic and lookahead baselines.
- `scripts/plot_article_results.py`: aggregation and article figures.
- `configs/`: plot configuration.
- `Dataset/`: dataset instructions and integrity manifest, not binary traces.
- `patches/epymarl/`: local EPyMARL integration patch and experiment configs.

## 1. Obtain the traces

Place the five dataframes described in `Dataset/README.md` under
`Dataset/dataframe/`, then verify them:

```bash
cd Dataset
sha256sum --check manifest.sha256
cd ..
```

## 2. Install the PPO environment

Python 3.11 or newer is recommended. To create the local virtual environment:

```bash
bash scripts/setup_rllib.sh
```

PyTorch may be replaced with the wheel appropriate for the local CUDA version.

## 3. Install the pinned EPyMARL environment

The setup script clones EPyMARL at the exact base revision used by the
experiments, applies the integration patch, installs the two ILCHO
configurations, and creates `.epymarl_env`:

```bash
bash scripts/epymarl/setup_epymarl.sh
```

## 4. Train the agents

For a dataset with `N` UEs:

```bash
bash scripts/rllib/train_ppo_proposed.sh N
bash scripts/rllib/train_ppo_paper.sh N
USE_CUDA=True bash scripts/epymarl/train_qmix_paper.sh \
  "Dataset/dataframe/resultsns3_N.pkl"
```

All principal hyperparameters can be overridden through the environment
variables documented in the scripts. The reported experiments use seed 0 and
2,976,000 environment steps.

## 5. Evaluate and plot

Use `scripts/rllib/evaluate_ppo_multiagent.py` for PPO checkpoints,
`scripts/epymarl/evaluate_qmix_paper.sh` for QMIX, and
`scripts/evaluate_baseline_policies.py` for the three baselines. Each command
supports `--help` or documents its required paths at the top of the script.
The plotting workflow reads evaluation CSV files and never requires training
logs or checkpoints once evaluation is complete.

Generated files are written below `results/`, which is ignored by Git.

## Reproducibility boundary

This package reproduces agent training, evaluation, metrics, and plots from the
precomputed physical traces. Regenerating orbital and ns-3 channel traces is a
separate CAVIAR/ns-3 workflow and is not required to reproduce the learning
experiments reported in the article.
