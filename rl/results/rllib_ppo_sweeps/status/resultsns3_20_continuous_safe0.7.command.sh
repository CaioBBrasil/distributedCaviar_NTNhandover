export PYTHONPATH="/home/caio/Documents/gitProjects/myProjects/distributedCaviar_NTNhandover/rl:${PYTHONPATH:-}"
python -m scripts.rllib.train_ppo_multiagent \
  --case "continuous" \
  --measurement "Dataset/merged/resultsns3_20/output_Satpathloss.json" \
  --sat-positions "Dataset/merged/resultsns3_20/output_sat_positions.json" \
  --ue-positions "Dataset/merged/resultsns3_20/output_ue_positions.json" \
  --output "results/rllib_ppo_sweeps/resultsns3_20_continuous_safe0.7" \
  --seed "0" \
  --num-env-runners 0 \
  --lr 1e-4 --stop-env-steps 250000 --gamma 0.99 --entropy-coeff 0.0 --n-candidates 15 --max-channels-per-sat 8 --min-elevation-deg 30 --distance-offset-m 50000 --train-batch-size 4096 --minibatch-size 256 --num-epochs 5 --checkpoint-every 5 --es-reward-weight 0.1887 --prep-reward-weight 0.0377 --ho-gain-weight 0.0943 --ho-cost 0.0189 --hof-cost 0.1887 --outage-cost 0.3774 --invalid-action-cost 0.0943
