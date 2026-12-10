# PPO multiagente proposto

O caso `proposed` usa uma política PPO compartilhada por todos os UEs. Cada UE
continua sendo um agente independente, com ação discreta correspondente ao rank
de um dos candidatos observados.

A máscara aceita apenas candidatos acessíveis cuja carga projetada não ultrapasse
`floor(max_channels_per_sat * load_balance_threshold)`. Um UE que já está associado
ao satélite não aumenta sua carga projetada; para os demais, a seleção acrescenta
uma unidade. Com os defaults (`8` canais e limiar `0.70`), o limite é `5` UEs.
O serving permanece selecionável para seu próprio UE mesmo que sua carga já esteja
acima desse limite, pois permanecer nele não cria uma nova associação.
Selecionar o serving funciona como `no-op`: mantém a associação atual e cancela
qualquer alvo de CHO que estivesse preparado.

Esse limite é preventivo e vale somente para a máscara. A associação inicial e a
arbitragem de ações simultâneas usam a capacidade física completa
(`max_channels_per_sat`). Portanto, ações simultâneas podem elevar a ocupação
acima do limiar preventivo e só são recusadas se ultrapassarem a capacidade física.
Um alvo preparado e ainda acessível também não é reprovado novamente pelo limiar
em `t+1`; a concorrência simultânea é tratada pela arbitragem de capacidade.

Para iniciar o treinamento de 20 UEs:

```bash
bash scripts/rllib/train_ppo_proposed.sh 20
```

Para executar sequencialmente 20, 40, 60, 80 e 100 UEs com monitoramento:

```bash
setsid --fork bash scripts/rllib/run_ppo_proposed_all_monitored.sh \
  > training_logs/rllib_ppo_proposed_latest.log 2>&1
```

Cada execução completa fica em
`results/rllib_ppo_proposed_runs/run_<timestamp>/`. Dentro dela há resultados
separados por dataset, logs individuais, `summary.csv`, `status.tsv`,
`gpu_usage.csv`, a configuração utilizada e o PID do lançador. A fila para no
primeiro dataset que falhar para não ocultar erros ou produzir uma coleção
parcial silenciosamente.

Os principais parâmetros podem ser configurados por variáveis de ambiente:

```bash
STOP_ENV_STEPS=2976000 \
LOAD_BALANCE_THRESHOLD=0.70 \
NUM_GPUS=1 \
bash scripts/rllib/train_ppo_proposed.sh 20
```

Os resultados são separados por quantidade de UEs em
`results/rllib_ppo_proposed/resultsns3_<N>/proposed/seed_<seed>`.

A reward proposta é individual por UE e usa os seguintes defaults:

```text
service             = 0.20 * ES_normalizada
effective_ho_gain   = max(0, delta_ES_normalizada - 0.20)
ho_gain             = 0.80 * effective_ho_gain
ho_cost             = 0.10 por CHO/reconnect bem-sucedido
rescue_bonus        = 0.70 por reconnect bem-sucedido quando o serving antigo
                      ficou inacessível em t+1
hof_cost            = 0.30
outage_cost         = 0.50
invalid_action_cost = 0.20
```

O resgate é causal: usa somente o resultado da transição `t -> t+1`, sem
consultar timestamps posteriores.

Além das métricas físicas e de reward, `training_metrics.csv`, o JSONL e o
TensorBoard registram:

- `custom/mask/action_mask_valid_count_mean`: ações válidas por UE;
- `custom/mask/action_mask_accessible_count_mean`: candidatos acessíveis antes da carga;
- `custom/mask/action_mask_load_blocked_count_mean`: candidatos bloqueados por carga;
- `custom/mask/action_mask_load_blocked_fraction_mean`: fração dos acessíveis bloqueada;
- `custom/mask/action_mask_valid_fraction_mean`: fração final de ações válidas;
- `custom/mask/action_mask_fallback_mean`: frequência do fallback contra máscara vazia.

Para desabilitar a avaliação de carga em uma execução direta, use
`--no-load-balance-mask`. O lançador `train_ppo_proposed.sh` sempre a habilita,
pois foi criado para a formulação proposta com balanceamento na máscara.
