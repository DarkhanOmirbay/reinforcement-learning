"""Experiment registry. The final exam trains two runs (one seed each):

* ``main``: Part 2's SAC agent (two finger synergies, CV-confirmed contact) with the 4-DoF wrist over the whole
  table, learning everything (reach, turn, grasp, lift), 500k steps;
* ``residual``: residual RL (Part 2's stated next step): SAC learns corrections (at most +-0.5) on top of the scripted
  reach-and-grasp controller, 250k steps, learning rate 1e-4, validation every 25k steps;
* ``residual_force`` (the final DRL agent, after the professor's official task): residual RL with smaller corrections
  (at most +-0.2, so the claw's squeeze and lift are not disturbed), the fingertip and wrist force sensors in the
  observation, and the grasp confirmed by the force sensors (CV confirms the contacts); 200k steps.

``config(name)`` merges a configuration over ``BASE``. The other configurations are kept for completeness.
"""
from __future__ import annotations

import copy

BASE = {
    "algo": "sac",                 # sac (full RL) | sac_residual (residual RL on the scripted controller)
    "steps": 500_000,
    "warmup": 5_000,               # full RL: uniform random actions; residual: zero residual + 0.1 noise
    "asym": True,                  # critics see the privileged simulator state
    "demo_episodes": 100,          # scripted controller episodes in the demo buffer (half with action noise)
    "demo_noise": 0.1,
    "demo_noise_frac": 0.5,
    "demo_frac": 0.2,              # share of every batch drawn from the demo buffer
    "demo_frac_until": 10 ** 9,    # (constant share for the whole run)
    "bc_weight": 0.0,              # Q-filtered behaviour cloning on successful demos (0 = off)
    "bc_until": 150_000,           # BC weight decays linearly to 0 by this step
    "curriculum": True,
    "curriculum_cfg": {"p_final": 0.2, "window": 100, "threshold": 0.25, "step_cap": 60_000},
    "residual_beta": 0.5,
    "critic_warmup_updates": 0,    # residual: critic-only updates first
    "eval_every": 50_000,          # validation: 36 fixed episodes (6 families x 3 zones x 2 yaw bins, HOME start)
    "val_episodes": 36,
    "checkpoint_every": 50_000,    # resume.pt
    "final_episodes": 100,         # the fixed test grid (5 x 5 positions x 4 object yaws)
    "agent": {"reward_scale": 0.2, "layer_norm": True, "grad_clip": 10.0},
    "env": {"level": "W", "mode": "M1", "action": "synergy2", "detector": "D2", "placement": "anywhere"},
}

RESIDUAL = {"algo": "sac_residual", "demo_episodes": 0, "curriculum": False, "critic_warmup_updates": 10_000,
            "bc_weight": 0.0}

CONFIGS = {
    # the two runs
    "main": {},
    "residual": {**RESIDUAL, "steps": 250_000, "eval_every": 25_000, "checkpoint_every": 25_000,
                 "agent": {"lr": 1e-4}},
    "residual_force": {**RESIDUAL, "residual_beta": 0.2, "steps": 200_000, "eval_every": 25_000,
                       "checkpoint_every": 25_000, "agent": {"lr": 1e-4},
                       "env": {"confirm": "cv+force", "force_obs": True}},
    # not run in the final exam (kept, tested)
    # "anywhere" questions
    "center_only": {"env": {"placement": "center"}},          # objects only at the centre +-2 cm (Part 2)
    "no_yaw": {"env": {"level": "W3"}},                       # 3-DoF wrist
    # component ablations
    "no_curr": {"curriculum": False},
    "no_demo": {"demo_episodes": 0},
    "no_asym": {"asym": False},
    "M0": {"env": {"mode": "M0"}},                            # privileged contact flags (cost of CV contact)
}

STAGES = {"main": {"title": "full RL: SAC over the whole table, 1 run, 500k steps", "jobs": [("main", 0)]},
          "residual": {"title": "residual RL on the scripted controller, 1 run, 250k steps", "jobs": [("residual", 0)]},
          "residual_force": {"title": "residual RL with force-sensor grasp confirmation, 1 run, 200k steps",
                             "jobs": [("residual_force", 0)]}}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config(name, overrides=None):
    cfg = _merge(BASE, CONFIGS[name])
    cfg["name"] = name
    return _merge(cfg, overrides or {})
