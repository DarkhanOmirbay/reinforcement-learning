"""Experiment registry: every training configuration, the S0 pilots and the stages the notebook runs.

``config(name)`` merges a configuration over ``BASE`` and then over ``decision.json`` (if present): the pilot
go/no-go cell writes the chosen settings there (behaviour cloning, demo share, step size, main method), so every
stage after the pilots uses them without editing code.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECISION = ROOT / "decision.json"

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
    "bc_weight": 0.0,              # Q-filtered behaviour cloning on successful demos (0 = off; pilot decides)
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
    # main comparison
    "main": {},
    "residual": RESIDUAL,
    # "anywhere" questions
    "center_only": {"env": {"placement": "center"}},          # objects only at the centre +-2 cm (Part 2)
    "no_yaw": {"env": {"level": "W3"}},                       # 3-DoF wrist
    # component ablations
    "no_curr": {"curriculum": False},
    "no_demo": {"demo_episodes": 0},
    "no_asym": {"asym": False},
    "M0": {"env": {"mode": "M0"}},                            # privileged contact flags (cost of CV contact)
    # S0 pilots: 150k steps, 1 seed
    "P_main": {"steps": 150_000},
    "P_main_bc": {"steps": 150_000, "bc_weight": 1.0},
    "P_residual": {**RESIDUAL, "steps": 150_000},
    "P_step1cm": {"steps": 150_000, "env": {"step_xy": 0.01, "step_z": 0.0075}},
    "P_nocurr": {"steps": 150_000, "curriculum": False},
    "P_demo50": {"steps": 150_000, "demo_frac": 0.5},
}
PILOTS = ["P_main", "P_main_bc", "P_residual", "P_step1cm", "P_nocurr", "P_demo50"]

STAGES = {   # each stage = one wave of 8 runs in "max" mode; jobs run seed-major
    "S0": {"title": "pilots: full RL variants and residual RL, 150k steps, 1 seed (go/no-go)",
           "jobs": [(p, 0) for p in PILOTS]},
    "S1": {"title": "main comparison: full RL x5, residual RL seeds 0-2",
           "jobs": [("main", s) for s in range(5)] + [("residual", s) for s in range(3)]},
    "S2": {"title": "residual seeds 3-4, centre-only training x5, no-yaw seed 0",
           "jobs": [("residual", 3), ("residual", 4)] + [("center_only", s) for s in range(5)] + [("no_yaw", 0)]},
    "S3": {"title": "no-yaw seeds 1-4, no curriculum x3, no demonstrations seed 0",
           "jobs": [("no_yaw", s) for s in range(1, 5)] + [("no_curr", s) for s in range(3)] + [("no_demo", 0)]},
    "S4": {"title": "no demonstrations seeds 1-2, no asymmetric critic x3, M0 x3",
           "jobs": [("no_demo", 1), ("no_demo", 2)] + [("no_asym", s) for s in range(3)] + [("M0", s)
                                                                                         for s in range(3)]},
}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def decision():
    return json.loads(DECISION.read_text()) if DECISION.exists() else {}


def config(name, overrides=None):
    dec = {k: v for k, v in decision().get("overrides", {}).items()}
    cfg = _merge(BASE, dec)
    spec = CONFIGS[name]
    if cfg.get("algo") != "sac_residual" and spec.get("algo") == "sac_residual":
        cfg = _merge(cfg, {"bc_weight": 0.0})
    cfg = _merge(cfg, spec)
    cfg["name"] = name
    return _merge(cfg, overrides or {})


def main_method():
    """"full" (main) or "residual": which configuration the report calls the main method (pilot decision)."""
    return decision().get("main_method", "full")
