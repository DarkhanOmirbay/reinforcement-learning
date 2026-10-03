# Project 1 — Part 2: DQN Disaster Response Robot

Deep Q-Network agent controlling a rescue robot in a damaged 12x12 building: locate and rescue victims, avoid fire and debris, manage battery, recharge at the station, and react to an emergency that starts mid-episode.

## Setup

From the repository root:

```bash
uv sync                      # installs torch, gymnasium, numpy, matplotlib, pyyaml, reportlab, ...
cd "project 1 1"
uv run --with pytest python -m pytest tests -q   # environment and terminal-masking tests
```

Tested with Python 3.14 on macOS (CPU). PyTorch runs on CPU; no GPU is required.

## Reproduce everything

```bash
bash scripts/run_all.sh      # trains 3 main seeds + 2 ablations x 2 seeds, evaluates, writes figures
```

Individual commands:

```bash
# Quick verification run (about 2 minutes)
uv run python -m dqn_rescue.train --config configs/main.yaml --seed 0 --total-steps 20000 --out artifacts/verify

# One full training run
uv run python -m dqn_rescue.train --config configs/main.yaml --seed 0 --out artifacts/main_seed0

# Evaluate a saved checkpoint on seen, unseen, and unseen-emergency maps (no retraining)
uv run python -m dqn_rescue.evaluate --policy dqn --run-dir artifacts/main_seed0 --run-name main_seed0 --out results

# Baselines on the same maps
uv run python -m dqn_rescue.evaluate --policy random --out results
uv run python -m dqn_rescue.evaluate --policy rule --out results

# Regenerate figures and tables from artifacts and results
uv run python -m dqn_rescue.make_figures --artifacts artifacts --results results --figures figures
```

## Layout

| Path | Contents |
|---|---|
| `dqn_rescue/env.py` | Gymnasium environment: map generator, dynamics, rewards, emergency events, observation |
| `dqn_rescue/agent.py` | DQN: MLP Q-network, replay buffer, target network, epsilon-greedy, checkpoints |
| `dqn_rescue/baselines.py` | Uniform random policy and observation-only rule-based policy |
| `dqn_rescue/train.py` | Seeded training loop with validation, logging, checkpointing, ablation switches |
| `dqn_rescue/evaluate.py` | Evaluation on the fixed map sets; metric definitions in `summarize` |
| `dqn_rescue/make_figures.py`, `plots.py` | Figures: training curves, final performance, ablations, trajectories, GIFs |
| `configs/main.yaml` | All hyperparameters for the main configuration |
| `artifacts/` | Per run: `config.json`, `train_log.jsonl`, `checkpoint_final.pt` |
| `results/` | Per run and condition: per-episode JSON, summary CSV (baselines included) |
| `figures/` | Generated figures and demonstration GIFs |
| `pilot/` | Training logs of the single-seed pilot used to choose the main configuration |
| `tests/` | Environment and dynamics tests |

## Map sets (kept separate)

- **Training maps**: seeds 0–999, sampled at random for each training episode.
- **Validation maps**: seeds 5000–5019, used only to draw learning curves. Never used to choose the reported checkpoint.
- **Test maps** (reported): seeds 10000–10049, held out from training and validation.
- **Emergency condition**: test maps with a fire and a battery-drain event triggered at 45% of the step limit. Training used fire and aftershock events at 25–40%.

## Demo

`figures/demo_standard.gif` shows a successful mission on an unseen map; `figures/demo_emergency.gif` shows the emergency condition. These are short animations, not a screen recording.

## Software

Python 3.14, PyTorch (see `uv.lock` for the exact version), Gymnasium, NumPy, Matplotlib, PyYAML, ReportLab. Exact versions are pinned in `uv.lock`.
