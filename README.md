# Reinforcement Learning, from bandits to RLHF

**Darkhan Omirbay** · MSc student · Deep Reinforcement Learning coursework, 2026-2027

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-from_scratch-EE4C2C?logo=pytorch&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.17-5B8CC4)
![Gymnasium](https://img.shields.io/badge/Gymnasium-envs-0081A5)
![uv](https://img.shields.io/badge/uv-reproducible-DE5FE9)

A full path through modern reinforcement learning, built and measured end to end: tabular methods (bandits, DP, Monte Carlo, TD, SARSA, Q-learning), value-based deep RL (DQN, Double, Dueling, PER), continuous-control actor-critics (DDPG, TD3, SAC), PPO, and preference fine-tuning of a language model (SFT + DPO). Three custom simulators, every algorithm implemented from scratch, **118 training runs** in the two Project 2 studies alone, and every comparison backed by seeds, confidence intervals and permutation tests.

## What I built, in numbers

| | |
|---|---|
| Custom simulators written from scratch | 3 (rescue robot grid, SheepDog herding with boids dynamics, VisuoGrasp: 16-DoF hand with two cameras in MuJoCo) |
| Algorithms implemented in PyTorch / NumPy | Q-learning, SARSA, Monte Carlo, TD(0), TD(lambda), DQN (+ Double, Dueling, prioritized replay with a sum-tree), TD3, SAC (learned temperature), PPO (GAE), LinUCB, Thompson sampling, and a hand-written DPO loss (MLX) |
| Training runs with analysis | 63 (SheepDog) + 55 (VisuoGrasp) |
| Unit tests | 31 (SheepDog) + 29 (VisuoGrasp) + environment tests for the rescue robot |
| Write-ups | a report for every project (up to 10 pages, paper style), demo videos, defense guides |
| LLM fine-tuning | Qwen3-0.6B text-to-SQL in Kazakh: **8.7% to 42.7% to 46.0%** execution accuracy (SFT, then DPO + RPO, QLoRA on a free T4) |

## Skills demonstrated

| Area | Evidence in this repo |
|---|---|
| **Value-based deep RL** | DQN with Double, Dueling and prioritized replay; measured how each extension changes critic bias (SheepDog E7) |
| **Actor-critic for continuous control** | TD3 and SAC written from scratch, with ablation switches for twin critics, delayed updates, target smoothing, fixed vs learned temperature |
| **Policy gradients** | PPO with GAE, observation normalization and parallel environments (VisuoGrasp) |
| **Environment and reward design** | boids flock with fear, cohesion and separation; contact-driven grasp reward with sparse / shaped / vision-only variants; reward-hacking analysis |
| **RL for perception** | vision-based contact detectors (geometric, CNN, temporal) used inside the RL loop, with a confirmation rule and an exploitation study |
| **LLM alignment** | SFT, DPO + RPO, QLoRA, preference data built from execution feedback, paired significance test |
| **Experimental rigor** | multi-seed evaluation, bootstrap CIs, interquartile mean, exact permutation tests with Holm correction, held-out episode seeds, critic-bias and entropy diagnostics |
| **Engineering** | one locked `uv` environment, deterministic seeds, resumable parallel runner with a live dashboard, tests, reproducible figures from logs |
| **Communication** | reports, defense guides and study guides written alongside the code (see [Study guides](#study-guides-and-theory)) |

## Contents

1. [Highlights: what I found](#highlights-what-i-found)
2. [Projects](#projects)
3. [Assignments](#assignments)
4. [Lectures and theory notes](#lectures-and-theory-notes)
5. [Study guides and theory](#study-guides-and-theory)
6. [Quick start](#quick-start)
7. [Repository map](#repository-map)
8. [Honest limitations](#honest-limitations)

## Highlights: what I found

These are results from my own experiments, not textbook claims.

- **Twin critics really do remove overestimation.** In SheepDog, TD3 without twin critics overestimates the start-state value by about **+54** reward units; with them the bias is about **+1**. The Double + Dueling + PER combination in DQN inflates values by **+48** and the agent never solves the task.
- **A textbook component can be unnecessary.** TD3 *without* delayed policy updates scored 99% against 68% for the full algorithm (3 seeds, p = 0.10) and was far steadier late in training; on a small, dense-reward problem the delay mostly slows the actor.
- **SAC was the most reliable learner:** 79% success (interquartile mean 90%) vs 46% for TD3 and 0% for DQN on the same herding task, and it solved episodes faster than a hand-designed shepherd (164 vs 252 decisions).
- **In grasping, the action space beat everything else.** Two coupled synergies reached **49%** ground-truth success, four synergies 21%, sixteen joint actions **0%**; vision-confirmed contact performed the same as privileged simulator contact (21% vs 23%).
- **The policy did not exploit the vision detector.** False-confirmed episodes stayed at 0-5% in every configuration, with or without the ensemble uncertainty penalty.
- **I debugged my own simulators the hard way:** stale constraint constants made MuJoCo diverge after changing an object's mass (`mj_setConst`); anti-aliased silhouettes and dark finger links produced fake contacts in the detector; a policy that peaked at 42% and collapsed was stabilized with a time feature, observation scaling and reward scaling.

## Projects

### Final exam: VisuoGrasp-Anywhere, grasping objects anywhere on the table (group)

The task set by the professor: *"develop your hand manipulation so that it can grasp objects at any place, and contact should be confirmed with the help of CV, grasping should work using DRL. Also, grasp confirmation should be done with a force sensor."* It continues Project 2 part 2, whose objects were always at the table centre with the hand placed above them. Everything is in [`final_exam/`](final_exam/) (the Project 2 folder is unchanged).

**Experiment 1, grasp anywhere with force confirmation.** A 4-DoF wrist (x, y, z over the whole 90 x 90 cm table plus a yaw about the pinch point), an overhead camera, a side camera mounted on the wrist, even lighting and a camera-based object tracker (2.4 mm position error). **Fingertip touch sensors and a wrist force sensor**: vision confirms the contacts, force confirms the grasp and the hold. Tested on a fixed 100-episode grid (25 positions x 4 angles), same episodes for every policy.

| Policy (100 test episodes) | All | Inner | Edge | Corner |
|---|---|---|---|---|
| Scripted reach-and-grasp controller (vision + force) | **61%** | 67% | 54% | **69%** |
| Residual RL (SAC corrections on the controller) | 43% | 58% | 38% | 25% |
| Final DRL agent (residual SAC + force-confirmed grasp) | 37% | 53% | 27% | 31% |
| Full RL (SAC learns everything; its critic diverged) | 11% | 19% | 8% | 0% |

Force sensing: grasp-confirmation F1 0.94 (vision 0.91); the wrist weighs a held object to 0.004 N; the robot's own force-confirmed success agrees with the truth in 98% of episodes. DRL grasps anywhere, but none of the three agents beats the hand-designed controller; the report shows why.

**Experiment 2, pick and place anywhere.** Move an object from any point of the table to any other (corner to opposite corner), with a visible 3-joint arm, a careful release and an 8 h SAC run for the fingers: grasped 37%, carried 23%, placed 10% of 60 test episodes. A local **Streamlit demo** (`streamlit run final_exam/app.py`) runs both experiments live.

[README](final_exam/README.md) · [report](final_exam/report/report.pdf) · [task](final_exam/desc_official.txt) · [defense speech](final_exam/defense/Defense_Speech.pdf) · [notebook](final_exam/train_final.ipynb) · videos in `final_exam/videos/`

### Project 2, part 2: VisuoGrasp, grasping with vision-confirmed contact (group)

A 16-DoF Allegro hand in MuJoCo grasps procedural and YCB objects. The contact signal that drives the reward and observation comes from a **vision-based detector, not from the physics engine**; simulator contact only labels detector data and grades the final policy. Detectors: geometric depth-gap (D0), CNN on fingertip patches (D1), temporal (D2), with a K-frame confirmation rule. Learners: SAC, TD3, PPO. 55 runs, 17 configurations, 9 experiments (detector benchmark, contact modes, confirmation, algorithms, action spaces, generalization, reward design, robustness, exploitation).

| Configuration | Ground-truth success |
|---|---|
| Scripted claw grasp (hand-designed reference) | 55% |
| SAC, 2 synergies | **49%** |
| SAC, level B (agent also moves the wrist) | 32% |
| SAC, 4 synergies (main) | 21% |
| TD3 / PPO | 19% / 14% |
| SAC, 16 joint actions | 0% |

Detector F1: 0.90 on training shapes, 0.87 on unseen shapes (geometric baseline 0.81 / 0.85), holding up much better than the geometric one under unseen lighting and doubled sensor noise (F1 0.77 vs 0.52). Authors on the report: Darkhan Omirbay and Beknur Yerzhanov.

[README](Project%202%202nd%20half%20%28In%20group%20by%203%20person%29/README.md) · [report](Project%202%202nd%20half%20%28In%20group%20by%203%20person%29/report/report.pdf) · [brief](Project%202%202nd%20half%20%28In%20group%20by%203%20person%29/VisuoGrasp_DRL_Grasping_Project_Instructions.pdf) · [study guide](Project%202%202nd%20half%20%28In%20group%20by%203%20person%29/VisuoGrasp_Study_Guide.pdf) · videos in `videos/`

### Project 2, part 1: SheepDog, herding with DQN, TD3 and SAC (individual)

A sheepdog gathers a boids-style flock into a pen, in a simulator written without Gymnasium. DQN (Double, Dueling, prioritized replay), TD3 and SAC are implemented from scratch and compared over 5 seeds; ablations, generalization to unseen layouts and larger flocks, observation-noise robustness, sample efficiency, critic-bias and entropy diagnostics (63 runs).

| Level 2 (20 sheep), final policy | Success | Sheep penned |
|---|---|---|
| SAC (learned alpha) | 79% (IQM 90%) | 92% |
| TD3 | 46% | 84% |
| DQN (Double + Dueling + PER) | 0% | 21% |
| Heuristic shepherd / random dog | 90% / 0% | 93% / 3% |

[README](Project%202%2050%201st%20part%20%28Individual%29/README.md) · [report](Project%202%2050%201st%20part%20%28Individual%29/report/report.pdf) · [brief](Project%202%2050%201st%20part%20%28Individual%29/SheepDog_RL_Project_Formulation.pdf) · [study guide](Project%202%2050%201st%20part%20%28Individual%29/SheepDog_Study_Guide.pdf) · videos in `videos/`

### Project 1, part 2: DQN disaster-response robot

A DQN agent controls a rescue robot in a damaged 12x12 building: find victims, avoid fire and debris, manage the battery, recharge, and react to an emergency that starts mid-episode. Custom Gymnasium environment; DQN with replay, target network and epsilon-greedy written from scratch; ablations (no target network, no battery observation); evaluation on training, unseen and unseen-emergency maps against random and rule-based baselines.

| Policy (50 test maps) | Mission success | Victims rescued |
|---|---|---|
| DQN, seen maps | 4.7% | 38% |
| DQN, unseen maps | 6.0% | 41% |
| Random | 0% | 24% |

The agent clearly beats random but rarely completes the mission; most episodes end with a battery failure (77-88% depending on the map set).

[README](project%201%201/README.md) · [report](project%201%201/report/report.pdf) · [code](project%201%201/dqn_rescue/)

### Project 1, part 1: grid world with walls

Monte Carlo, TD(0) and TD(lambda) evaluate a random policy on a 10x10 maze; SARSA and Monte Carlo control learn policies. SARSA converges to the shortest 18-step path; Monte Carlo control, even with exploring starts and decaying exploration, plateaus around 54 steps: a concrete case of Monte Carlo variance against TD bootstrapping.

[Notebook](project%201/project1_part1.ipynb) · [report](project%201/report_part1.md)

## Assignments

### Assignment 2: DPO for Kazakh text-to-SQL

Deep RL for an LLM task. Qwen3-0.6B learns to turn Kazakh questions into SQL: supervised fine-tuning first, then **DPO + RPO** with preference pairs built by *executing* the generated SQL, QLoRA on a free Colab T4. The DPO gain over SFT is significant on a paired test (p = 0.022). The folder also has a first version with the DPO loss written by hand in MLX for Apple Silicon.

| Model | Execution accuracy (761 test questions) |
|---|---|
| Zero-shot | 8.7% |
| + SFT | 42.7% |
| + DPO + RPO | **46.0%** |

[README](assignment2_rlhf/README.md) · [defense write-up with the math](assignment2_rlhf/DEFENSE.md) · [training notebook](assignment2_rlhf/assignment2_sft_dpo.ipynb) · [inference notebook](assignment2_rlhf/assignment2_inference.ipynb) · [brief and idea notes](assignment2_draft/)

### Assignment 1: bandits, MDP and value iteration

Route selection as a multi-armed bandit (random, epsilon-greedy, UCB), then a delivery robot as an MDP solved with value iteration, a stochastic-slippage variant, and an experiment on how transition reliability changes the result.

[Brief](assignment1/MDP_MAB_One_Week_Homework_No_AI.pdf) · [notebook](assignment1/assignment1.ipynb) · [defense preparation](assignment1/defense_preparation.md) · [deep explanation](assignment1/assignment1_deep_explanation.md)

### Practical tasks

| Task | Topic | Where |
|---|---|---|
| PT1 | Tabular Q-learning on FrozenLake: baseline, epsilon/alpha/gamma sweeps, stochastic version | [notebook](week1/practical_task_1.ipynb), [report](week1/report.md) |
| PT2 | Contextual and non-stationary bandits: LinEpsilon-greedy, LinUCB, linear Thompson sampling | [brief](week2/HW1.pdf), [notebook](week2/practical_task_2.ipynb), [report](week2/report_practical_task_2.md) |
| PT3 | Dynamic programming on a 4x4 grid world | [description](practical_tasks/pt3.txt) |
| PT4 | DQN on CartPole: target network and replay | [description](practical_tasks/pt4.txt) |
| PT5 | DDPG on Pendulum | [description](practical_tasks/pt5.txt) |

## Lectures and theory notes

Slides are in the week folders. Each `theory.md` is my own written summary of the week: concepts, equations, worked examples, and corrections of slips in the slides.

| Week | Lecture | Topic | Files |
|---|---|---|---|
| 1 | L1 | Introduction to reinforcement learning | [slides](week1/Lecture%201.pdf), [theory](week1/theory.md) |
| 2 | L2 | Multi-armed bandits: epsilon-greedy, optimism, UCB, contextual bandits | [slides](week2/Lecture%202.pdf), [theory](week2/theory.md) |
| 2 | L3 | MDPs: return, value functions, Bellman equations, model-based vs model-free | [slides](week2/Lecture%203.pdf), [theory](week2/theory.md) |
| 3 | L4 | Dynamic programming: evaluation, policy iteration, value iteration | [slides](week3/Lecture%204.pdf), [theory](week3/theory.md) |
| 3 | L5-6 | Monte Carlo, TD(0), TD(lambda), eligibility traces, SARSA, Q-learning | [slides](week3/Lecture%205-6.pdf), [theory](week3/theory.md) |
| 4 | L7 | Deep Q-networks: replay, target network, Double DQN | [slides](week4/Lecture%207.pdf), [theory](week4/theory.md) |
| 5 | L8 | DDPG: actor-critic for continuous actions | [slides](week5/Lecture%208.pdf), [theory](week5/theory.md) |
| 6 | L9 | DDPG recap, TD3, SAC | [slides](week6/Lecture%209.pdf), [theory](week6/theory.md) |

Policy gradients, PPO/TRPO and RLHF are covered through the projects, Assignment 2 and the study guides rather than from slides in this repository.

## Study guides and theory

| File | What it is |
|---|---|
| [RL_Study_Guide.pdf](output/pdf/RL_Study_Guide.pdf) | 78-page guide to lectures 1-7 with worked arithmetic and assignment explanations |
| [Theory_v2.html](output/pdf/Theory_v2.html) | Concept-first theory for lectures 1-10: ideas in plain words, tips and tricks, "why" questions (open in a browser) |
| [RLHF_DPO_Study_Guide.pdf](assignment2_rlhf/RLHF_DPO_Study_Guide.pdf) | 27 pages from zero to the Assignment 2 method: Bradley-Terry, KL objective, DPO, LoRA, with one worked example carried through |
| [RLHF_Study_and_Assignment_Decision_Guide.pdf](output/pdf/RLHF_Study_and_Assignment_Decision_Guide.pdf) | RLHF background and how to choose the assignment approach |
| [SheepDog_Study_Guide.pdf](Project%202%2050%201st%20part%20%28Individual%29/SheepDog_Study_Guide.pdf) | Theory and background for Project 2, part 1 |
| [VisuoGrasp_Study_Guide.pdf](Project%202%202nd%20half%20%28In%20group%20by%203%20person%29/VisuoGrasp_Study_Guide.pdf) | Theory and how everything was built for Project 2, part 2 |
| [Project2_Defense_Prep.html](output/pdf/Project2_Defense_Prep.html) | Both Project 2 parts: task, method, math, code blocks, results, diagrams, likely questions |
| [Project 1 defense cheat sheet](output/pdf/Project_1_1_Bus_Ride_Defense_Cheat_Sheet.pdf), [audio guide](output/pdf/Project_1_Both_Parts_Defense_Audio_Guide.pdf) | Defense material for Project 1 |
| [assignment1/defense_preparation.md](assignment1/defense_preparation.md), [assignment2_rlhf/DEFENSE.md](assignment2_rlhf/DEFENSE.md) | Speaking plans and Q&A for the two assignments |

`output/pdf/chapters/` and `output/pdf/support/` hold the LaTeX sources and generator scripts for the guides.

## Quick start

```bash
git clone https://github.com/DarkhanOmirbay/reinforcement-learning.git
cd reinforcement-learning
uv sync                                  # one locked environment for everything (Python 3.14)

# a SheepDog run (SAC, ~25 min on one CPU core) and its tests
cd "Project 2 50 1st part (Individual)"
uv run python -m sheepdog.train --config configs/sac.yaml --seed 0 --out runs/sac/seed0
uv run --with pytest python -m pytest tests -q
```

Each project README has the exact commands for tests, training and regenerating figures. The Project 2 studies were run from the `run_local.ipynb` notebooks (resumable, live progress dashboard) on a laptop CPU.

## Repository map

| Path | What it is |
|---|---|
| `week1/` ... `week6/` | Lecture slides, my `theory.md` notes, early practical tasks and reports |
| `practical_tasks/` | Task descriptions for practical tasks 3-5 |
| `assignment1/`, `assignment2_rlhf/`, `assignment2_draft/` | The two assignments |
| `project 1/`, `project 1 1/` | Project 1, parts 1 and 2 |
| `Project 2 50 1st part (Individual)/` | SheepDog (`sheepdog/`, `configs/`, `tests/`, `runs/`, `results/`, `figures/`, `videos/`) |
| `Project 2 2nd half (In group by 3 person)/` | VisuoGrasp (`visuograsp/`, models, runs, results, figures, videos) |
| `final_exam/` | Final exam: grasp anywhere + force sensors (`anygrasp/`), pick and place (Experiment 2, shared separately), Streamlit `app.py`, tests, notebook, report, defense speech |
| `output/pdf/` | Study guides and prep material with their LaTeX sources |
| `pyproject.toml`, `uv.lock` | Locked dependencies |

## Honest limitations

- Most ablations use 3 seeds, so confidence intervals are wide and only the large effects are statistically convincing; the reports say which are which.
- VisuoGrasp trained 120k-200k steps per run, far below the 2-5 million the brief suggests; a hand-designed grasp (55%) still beats the best learned policy (49%).
- SheepDog's wolf level and 40-sheep flocks are not solved, and the rescue-robot DQN rarely completes its mission.
- Lecture 10 onward (policy gradients, PPO/TRPO) is covered by projects and study guides, not slides in this repo.

These gaps are documented in the reports instead of hidden, because knowing where an algorithm stops working is part of knowing it.
