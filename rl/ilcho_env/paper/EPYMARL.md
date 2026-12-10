# QMIX paper training

The EPyMARL integration is installed under `third_party/epymarl` and uses the
paper-only environment from this package.

The paper profile exposes only accessible candidates as actions. A prepared
target that becomes inaccessible or reaches zero RVT is counted as HOF when the
distance execution condition is met. Capacity rejection is also counted as HOF.
This profile does not use the proposed environment's automatic reconnect mode or
load-balancing action mask.
Selecting the current serving satellite is treated as a no-op and clears any
previously prepared CHO target.

## Setup

```bash
bash scripts/epymarl/setup_epymarl.sh
```

## Smoke training

```bash
T_MAX=2000 SAVE_INTERVAL=1000 \
  bash scripts/epymarl/train_qmix_paper.sh
```

`T_MAX` is checked between episodes. With the current dataset, one episode has
992 transitions, so even a very small value still runs a complete episode.

## Full training

```bash
bash scripts/epymarl/train_qmix_paper.sh \
  Dataset/dataframe/resultsns3_20.pkl
```

GPU use is opt-in because the current host may not expose a working NVIDIA
driver:

```bash
USE_CUDA=True bash scripts/epymarl/train_qmix_paper.sh
```

The replay buffer is limited to 64 episodes. EPyMARL's generic default of
5000 would preallocate tens of GB for this environment (20 agents, 17
candidates and 992 transitions per episode). The paper batch size remains 32.

The paper observation uses distance, RVT, occupied-channel count and candidate
rank. Rank is scaled to `[0, 1]` and is an explicit approximation because the
dataset does not expose the constellation-wide logical satellite index from
Eq. (26). Candidates contain accessible satellites only and are ordered by a
stable `gnb_name`. The action mask distinguishes real candidates from padding;
it never filters by load, so resource saturation can still produce a HOF as in
the paper.
The QMIX target follows paper Eq. (25): a soft update with `eta=0.001` every
10 learner updates.

Static timestamp/ranking indexes, link lookup tables and observation/state
caches avoid repeated dataframe scans. On `resultsns3_20.pkl`, the steady-state
20-step profile decreased from 7.47 s to 0.295 s, and a complete environment
episode takes about 6.8 s without neural-network training.

## Train every dataset

The batch runner trains the 20, 40, 60, 80 and 100 UE datasets sequentially,
with CUDA enabled and 17 observed candidates:

```bash
bash scripts/epymarl/train_qmix_paper_all_datasets.sh
```

## Evaluation

List model directories:

```bash
bash scripts/epymarl/find_checkpoints.sh
```

Then evaluate the directory containing timestep subdirectories:

```bash
bash scripts/epymarl/evaluate_qmix_paper.sh \
  third_party/epymarl/results/models/RUN_DIRECTORY
```

`load_step=0` selects the latest saved timestep. Training and evaluation must
use compatible agent counts, observation shapes, and action counts.

Evaluation forces `batch_size=1` and `buffer_size=1`, since it does not need a
training replay buffer.

Periodic test episodes are disabled during training (`test_nepisode: 0`). They
are run only through `evaluate_qmix_paper.sh` after training.
