#!/usr/bin/env bash
# Reproduces every number and figure in report/report.md.
# Usage (from "project 1 1/"):  bash scripts/run_all.sh
set -euo pipefail

CONFIG=${CONFIG:-configs/main.yaml}

# 1-2. Training: three main seeds and two controlled ablations with two seeds each, 4 at a time.
{
  for seed in 0 1 2; do echo "--seed $seed --out artifacts/main_seed${seed}"; done
  for seed in 0 1; do
    echo "--seed $seed --ablation no_target --out artifacts/no_target_seed${seed}"
    echo "--seed $seed --ablation no_battery_obs --out artifacts/no_battery_obs_seed${seed}"
  done
} | xargs -P 4 -I{} sh -c "uv run python -m dqn_rescue.train --config '$CONFIG' {}"

# 3. Evaluation: DQN runs, then the random and rule-based baselines on the same map seeds.
for run in artifacts/*/; do
  name=$(basename "$run")
  uv run python -m dqn_rescue.evaluate --policy dqn --run-dir "$run" --run-name "$name" --out results
done
uv run python -m dqn_rescue.evaluate --policy random --out results
uv run python -m dqn_rescue.evaluate --policy rule --out results

# 4. Figures and tables.
uv run python -m dqn_rescue.make_figures --artifacts artifacts --results results --figures figures
echo "done"
