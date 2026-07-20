# distributedCaviar_NTNhandover

Implementation of a distributed CAVIAR workflow for generating LEO NTN handover datasets and evaluating reinforcement learning policies.

This repository contains the main source code developed for the dissertation, including the distributed simulation modules, dataset processing utilities, the conditional handover environment, reinforcement learning training scripts, baseline evaluation, and result visualization tools.

> This repository contains the main implementation used in the dissertation, but it does not include all generated datasets, trained checkpoints, logs, or experimental results.

## Overview

The project implements a distributed simulation workflow for handover evaluation in Low Earth Orbit Non Terrestrial Networks.

The simulation is divided between two physical machines. The first machine executes the CAVIAR Core and the ns 3 communication module. The second machine executes the NATS server and the mobility modules responsible for satellite and ground user movement.

The distributed workflow generates mobility, visibility, geometry, and communication measurements. After the simulation finishes, the generated files are temporally aligned and merged into datasets used by the reinforcement learning environment.

Reinforcement learning training is performed only after dataset generation and processing have been completed.

## Architecture

The distributed execution is organized as follows.

### Machine 1

The `machine1_core_ns3` directory contains:

- the CAVIAR Core;
- the CAVIAR Agent and BaseModule abstractions;
- the Core state visualizer;
- the ns 3 agent;
- the ns 3 NTN communication module;
- the configuration files required by the Core and ns 3.

This machine is responsible for coordinating the distributed experiment and calculating the communication metrics associated with each user and candidate satellite.

### Machine 2

The `machine2_mobility` directory contains:

- the NATS server initialization;
- the MobSat agent and module;
- the MobGround agent and module;
- the shared CAVIAR kernel;
- the mobility configuration files.

This machine must be started first because it hosts the NATS server used by all distributed components.

### Reinforcement Learning

The `rl` directory contains:

- the conditional handover environment;
- RLlib wrappers and callbacks;
- single agent and multiagent interfaces;
- PPO training and evaluation scripts;
- theoretical baseline policies;
- dataset directories;
- training logs and evaluation outputs;
- scripts used to generate result figures.

### Auxiliary Scripts

The `aux_scripts` directory contains utilities used before and after the distributed simulation, including:

- TLE conversion;
- temporal alignment;
- dataset merging.

## Repository Structure

```text
distributedCaviar_NTNhandover/
├── aux_scripts/
│   ├── convert_tle_to_config.py
│   ├── merge.py
│   └── starlinltle.txt
│
├── machine1_core_ns3/
│   ├── kernel/
│   ├── use_case/handover/
│   ├── req1.txt
│   └── the_caviar_comorc.sh
│
├── machine2_mobility/
│   ├── kernel/
│   ├── use_case/handover/
│   ├── req2.txt
│   └── the_caviar_mob.sh
│
├── rl/
│   ├── Dataset/
│   ├── ilcho_env/
│   ├── scripts/
│   ├── results/
│   ├── req3.txt
│   ├── run_ppo_sweep.sh
│   └── watch_ppo_sweep.sh
│
└── README.md
```

## Execution Workflow

The complete workflow consists of four main stages:

1. Start the NATS server and mobility modules on Machine 2.
2. Start the Core and ns 3 module on Machine 1.
3. Align and merge the generated simulation files.
4. Train and evaluate the reinforcement learning agents using the processed datasets.

The reinforcement learning stage is independent of the distributed execution and begins only after the dataset has been completely generated.

## Requirements

The main execution scripts do not create virtual environments or install dependencies automatically. A Python environment must therefore be created separately for each part of the project.

The ns 3 module is not bundled as a complete ready to build installation. Before running Machine 1, ns 3 and the 5G LENA module must be installed according to their respective official repositories.

The distributed components communicate through a NATS server on port `4222`.

## Environment Setup

### Machine 1 Environment

```bash
cd machine1_core_ns3

python3 -m venv .handover_env
source ..handover_env/bin/activate

pip install -r req1.txt
```

### Machine 2 Environment

```bash
cd machine2_mobility

python3 -m venv .handover_env
source .handover_env/bin/activate

pip install -r req2.txt
```

### Reinforcement Learning Environment

```bash
cd rl

python3 -m venv .rl_env
source .rl_env/bin/activate

pip install -r req3.txt
```

## Installing ns 3 and 5G LENA

Before running the communication node, clone and install ns 3 together with the 5G LENA module by following the instructions provided in their official repositories.

The ns 3 repository must be cloned inside:

```text
machine1_core_ns3/use_case/handover/modules/ns3/
```

After cloning and preparing ns 3, the expected structure is similar to:

```text
machine1_core_ns3/
└── use_case/
    └── handover/
        └── modules/
            └── ns3/
                ├── ns-3-dev/
                ├── ns3.py
                └── ns3_scripts/
```

The files contained in:

```text
machine1_core_ns3/use_case/handover/modules/ns3/ns3_scripts/
```

must then be copied into the ns 3 `scratch` directory:

```text
machine1_core_ns3/use_case/handover/modules/ns3/ns-3-dev/scratch/
```

For example:

```bash
cp -r \
    machine1_core_ns3/use_case/handover/modules/ns3/ns3_scripts/* \
    machine1_core_ns3/use_case/handover/modules/ns3/ns-3-dev/scratch/
```

After copying the files, configure and build ns 3 according to the instructions required by the selected ns 3 and 5G LENA versions.

## Network Configuration

Before starting the distributed simulation, update the IP addresses in the following files:

```text
machine1_core_ns3/use_case/handover/configs/general_config.json
machine1_core_ns3/use_case/handover/configs/ns3_config.json
machine2_mobility/use_case/handover/configs/groundmob.json
machine2_mobility/use_case/handover/configs/mobsat_config.json
```

All distributed components must reference the IP address of the machine hosting the NATS server. In the default two machine deployment, this is Machine 2.

The NATS client port is:

```text
4222
```

Ensure that:

- both machines are connected to the same network;
- Machine 1 can reach Machine 2;
- port `4222` is accessible between them;
- local firewalls do not block the NATS connection;
- the same NATS address is configured consistently in all four configuration files.

## Running the Distributed Simulation

Machine 2 must be started first because it initializes the NATS server.

### 1. Start Machine 2

From the repository root:

```bash
cd machine2_mobility
source .venv/bin/activate

bash the_caviar_mob.sh
```

This script starts the NATS server and the mobility related modules.

### 2. Start Machine 1

After Machine 2 is running and accepting connections on port `4222`:

```bash
cd machine1_core_ns3
source .venv/bin/activate

bash the_caviar_comorc.sh
```

This script starts the CAVIAR Core and the ns 3 communication module.

Both machines must remain connected to the same NATS server during the distributed execution.

## Dataset Alignment and Merge

After the distributed simulation finishes, the generated raw files must be temporally aligned and merged.

From the repository root, run:

```bash
python3 aux_scripts/merge.py \
    --root-dir="machine1_core_ns3/use_case/handover/modules/ns3/ns-3-dev/Dataset/raw/<dataset_name>" \
    --merged-dir="rl/Dataset/merged/<dataset_name>/"
```

For example:

```bash
python3 aux_scripts/merge.py \
    --root-dir="machine1_core_ns3/use_case/handover/modules/ns3/ns-3-dev/Dataset/raw/resultsns3_20" \
    --merged-dir="rl/Dataset/merged/resultsns3_20/"
```

The merge procedure combines the mobility and communication outputs and generates the aligned dataset used by the reinforcement learning environment.

The processed dataset is expected under:

```text
rl/Dataset/merged/<dataset_name>/
```

## Training the PPO Agents

After the processed datasets have been placed under `rl/Dataset/merged`, activate the reinforcement learning environment and run the PPO sweep script:

```bash
cd rl
source .venv/bin/activate

bash run_ppo_sweep.sh
```

The script trains the configured PPO cases across the selected datasets and stores checkpoints, logs, commands, and status information under:

```text
rl/results/rllib_ppo_sweeps/
```

## Evaluating the PPO Agents

To evaluate the trained sweep checkpoints, run the following command from the `rl` directory:

```bash
python scripts/rllib/evaluate_ppo_multiagent.py \
    --eval-sweeps \
    --sweep-root results/rllib_ppo_sweeps \
    --output-root results/evaluation/rllib_ppo_sweeps_multi_dataset \
    --dataset-root Dataset/merged \
    --checkpoint-selection best \
    --best-metric episode_return_mean \
    --metric-mode max
```

This command evaluates the best checkpoint of each sweep according to the mean episode return and stores the evaluation outputs under:

```text
rl/results/evaluation/rllib_ppo_sweeps_multi_dataset/
```

## Main Components

### Distributed CAVIAR Kernel

The shared kernel provides the main execution abstractions used by the distributed workflow:

- `core.py`: global orchestration and lifecycle coordination;
- `agent.py`: runtime wrapper for each simulation module;
- `module.py`: common module lifecycle abstraction;
- `message_syncronizator.py`: synchronization of timestamped messages;
- `core_ui.py`: visualization of Core and agent states;
- `shared/`: common configuration, logging, NATS, process, time, type, and watchdog utilities.

### Mobility Modules

The mobility node contains:

- `mobground.py`: ground user mobility generation;
- `mobsat.py`: satellite propagation and candidate information generation;
- `mobground_agent.py`: CAVIAR Agent used to manage MobGround;
- `mobsat_agent.py`: CAVIAR Agent used to manage MobSat;
- `start_nats.py`: NATS server initialization.

### ns 3 Module

The communication node contains:

- `ns3.py`: Python interface used to manage the ns 3 execution;
- `ns3_agent.py`: CAVIAR Agent responsible for the ns 3 module;
- `ns-3-dev/`: ns 3 source tree and experiment files;
- `ns3_scripts/`: scripts used by the NTN communication simulation.

### Reinforcement Learning Environment

The `rl/ilcho_env` directory contains:

- `ilcho_env.py`: conditional handover environment;
- `cases.py`: definitions of the evaluated cases;
- `rllib_env.py`: RLlib environment interface;
- `rllib_model.py`: custom RLlib model support;
- `rllib_callbacks.py`: callback functions used during training and evaluation;
- `single_agent_wrappers.py`: single agent interfaces;
- `epymarl_wrapper.py`: EPyMARL compatibility wrapper.

### Training and Evaluation Scripts

The `rl/scripts` directory contains:

- `rllib/train_ppo_multiagent.py`: PPO multiagent training;
- `rllib/evaluate_ppo_multiagent.py`: PPO evaluation;
- `evaluate_baseline_policies.py`: evaluation of non learned baseline policies;
- `extract_last_test.py`: extraction of the final test results;
- `plot_ppo_evaluation_comparison.py`: comparison plots;
- `plot_ppo_evaluation_comparison_multi_dataset_split.py`: comparison across multiple datasets;
- `show_debug.py`: inspection of debug outputs.

## Output Directories

The main output directories are:

```text
rl/results/rllib_ppo_sweeps/
rl/results/evaluation/
rl/debug_files/
rl/Dataset/merged/
```

Large datasets, checkpoints, logs, and generated figures may not be included in the repository.

## Reproducibility Notes

- Machine 2 must be started before Machine 1.
- The NATS server listens on port `4222`.
- The IP addresses must be updated in `general_config.json`, `ns3_config.json`, `groundmob.json`, and `mobsat_config.json`.
- Both machines must use the same reachable NATS server.
- ns 3 and 5G LENA must be installed before Machine 1 is executed.
- The contents of `ns3_scripts/` must be copied into the ns 3 `scratch/` directory.
- Reinforcement learning training must begin only after dataset generation and merge are complete.
- The dataset name used in the merge command must match the destination directory expected by the RL scripts.
- The shell scripts do not create Python environments or install dependencies.
- The repository includes the main code, but not every dataset, trained model, log, or result generated during the dissertation.

## Citation

If this repository is used in academic work, please cite the associated dissertation.

A complete citation entry can be added here after publication.

## License

Add the selected software license to the repository and update this section accordingly.