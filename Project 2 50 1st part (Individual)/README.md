# Project 2, Part 1: SheepDog — herding a flock with DQN, TD3 and SAC

A sheepdog agent learns to gather a boids-style flock and drive it into a pen. The simulator is written from
scratch (no Gymnasium) and exposes two action interfaces, so a value-based method (DQN with Double, Dueling and
prioritized-replay variants) can be compared with two continuous-control actor-critic methods (TD3, SAC).
All three algorithms are implemented from scratch in PyTorch.

* Brief: [SheepDog_RL_Project_Formulation.pdf](SheepDog_RL_Project_Formulation.pdf)
* Theory and background: [SheepDog_Study_Guide.pdf](SheepDog_Study_Guide.pdf)

## Setup

From the repository root (one shared uv environment; no extra dependencies):

```bash
uv sync
cd "Project 2 50 1st part (Individual)"
uv run --with pytest python -m pytest tests -q        # 31 tests: environment physics, rewards, replay, agents
```

## The environment in one table

| | |
|---|---|
| Field | 50 x 50 continuous arena, pen (12 wide, 6 deep) on the right edge, open on the left; circular obstacles from a pool of layouts |
| Sheep | boids: cohesion and alignment with the 6 nearest sheep, separation, flight from the dog (radius grows with bark), selfish-herd bunching when scared, noise; walls, obstacles and fences repel |
| Levels | 1: 5 sheep, empty field. 2: 20 sheep, 3 obstacles (main). 3: 40 sheep, a wolf, observation noise |
| Observation | 15 numbers: dog position and velocity, flock centroid, spread, farthest straggler, pen (all relative to the dog), fraction penned, wolf relative position + presence flag |
| Actions | DQN: 8 directions + bark (9). TD3/SAC: velocity in [-1,1]^2 + bark intensity in [0,1] |
| Reward | brief's design: +10 per penned sheep, +0.1 x decrease of mean sheep-to-pen distance, -0.01 per tick, spread penalty, -5 per lost sheep, bark cost, +50 when done |
| Episode | ends when no free sheep remain (terminated) or after 500 decisions = 1000 simulation ticks (truncated); frame skip 2 |

## Reproduce

```bash
# one run
uv run python -m sheepdog.train --config configs/sac.yaml --seed 0 --out runs/sac/seed0
# all training experiments (E1, E2, E4) with a bounded number of parallel processes; resumable
uv run python -m sheepdog.run_experiments --experiments E1 E2 E4 --seeds 0 1 2 3 4 --workers 3
# E3 / E5: evaluate the E1 policies and the baselines under the test conditions
uv run python -m sheepdog.evaluate --runs runs --select dqn td3 sac --baselines --out results/eval.jsonl
# figures and tables (E1-E7), videos and trajectory overlays
uv run python -m sheepdog.analysis --runs runs --eval results/eval.jsonl --figures figures --tables results
uv run python -m sheepdog.make_media --runs runs --videos videos --figures figures
```

The 63 runs in the report were trained on a MacBook M1 Pro CPU with [run_local.ipynb](run_local.ipynb)
(live progress dashboard; `max` mode = 8 runs in parallel, about 3.5 h for E1-E4). An equivalent Colab notebook
is in [colab/](colab/).

## Results (details: [report/report.pdf](report/report.pdf), [results/summary.md](results/summary.md))

| Level 2, final policy (5 seeds x 30 test episodes) | Success | Sheep penned |
|---|---|---|
| SAC (learned α) | 79% (IQM 90%) | 92% |
| TD3 | 46% | 84% |
| DQN (Double + Dueling + PER) | 0% | 21% |
| Heuristic shepherd / random dog | 90% / 0% | 93% / 3% |

* E2: TD3 without delayed updates 99%; without twin critics the critic overestimates by +54 (vs +1). In DQN, PER and
  the dueling head inflate the values (+48 for the full combination) and lower the return.
* E3: no drop on unseen obstacle layouts; 40-sheep flocks and the wolf (never seen in training) are not solved, also not
  after training on mixed flocks of 10-20 sheep (which tends to help on 20 sheep: SAC 91% vs 79%, not significant).
* E4: event-only reward reaches the same final performance; shaping speeds SAC up mid-training.
* E5: the learned policies tolerate observation noise far better than the heuristic (90% vs 46% penned at σ = 0.1).
* Videos of each method on the same test episodes: [videos/](videos/).

**Demo presentation (10 min, 14 slides with the videos embedded and speaker notes):**
https://claude.ai/artifact/H3qKJTGcF9gr6nrjQ1357k (private to the author; download as PowerPoint or PDF from the deck's page).

## Layout

| Path | Contents |
|---|---|
| `sheepdog/env.py` | environment: field, boids dynamics, pen, obstacles, wolf, observation, reward, levels |
| `sheepdog/baselines.py` | random dog and a hand-designed shepherd (collect / drive, after Strömbom et al. 2014) |
| `sheepdog/replay.py` | uniform replay and proportional prioritized replay on a vectorized sum-tree |
| `sheepdog/networks.py` | Q-network (optionally dueling), critics, deterministic and tanh-Gaussian actors |
| `sheepdog/agents.py` | DQN (Double, Dueling, PER switches), TD3 (twin / delay / smoothing switches), SAC (learned or fixed α) |
| `sheepdog/train.py` | training loop, periodic evaluation with critic-bias and entropy diagnostics |
| `sheepdog/evaluate.py` | deterministic evaluation; named test conditions for E3 and E5 |
| `sheepdog/run_experiments.py` | experiment definitions and parallel runner |
| `sheepdog/analysis.py` | figures and tables: bootstrap CIs, IQM, exact permutation tests with Holm correction |
| `sheepdog/make_media.py`, `render.py` | videos and trajectory overlays |
| `configs/` | one YAML per algorithm and per ablation, inheriting from `base.yaml` |
| `tests/` | environment and agent unit tests |
| `pilot/` | logs of the level-1 pilot used to choose frame skip and TD3 exploration noise |
| `runs/`, `results/`, `figures/`, `videos/` | training logs and final evaluations, tables, figures, demo videos |

## Seeds

Training seeds 0–4 (E1) and 0–2 (E2, E4). Periodic evaluation: episode seeds 50000–50009. Final evaluation of each
run: 60000–60029. Test conditions (E3, E5) and demo videos: 70000–70029. The same seeds are used for every method.
