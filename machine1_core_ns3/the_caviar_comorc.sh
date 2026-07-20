#!/bin/bash

SESSION="dev2"

ENV_NAME="distributed-caviar"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"

tmux kill-session -t "$SESSION" 2>/dev/null

tmux new-session -d -s "$SESSION"

# cria panes adicionais
tmux split-window -h -t "$SESSION"
tmux split-window -v -t "$SESSION:0.0"
tmux split-window -v -t "$SESSION:0.1"
tmux split-window -v -t "$SESSION:0.2"

COMMANDS=(
"python3 -m use_case.handover.init_scripts.start_core"
#"python3 -m use_case.hybrid_communication.init_scripts.mobground_agent"
#"python3 -m use_case.hybrid_communication.init_scripts.mobsat_agent"
"python3 -m use_case.handover.init_scripts.ns3_agent"
"python3 kernel/core_ui.py"
)

# organiza layout
tmux select-layout -t "$SESSION" tiled

# ativa conda e executa um comando por pane
for i in 0 1 2 3 4
do
    CMD="${COMMANDS[$i]}"
    tmux send-keys -t "$SESSION:0.$i" "clear && source .handover_env/bin/activate && $CMD"  C-m
done

tmux attach -t "$SESSION"
