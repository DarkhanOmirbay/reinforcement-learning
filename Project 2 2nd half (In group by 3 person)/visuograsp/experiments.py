"""Experiment registry: every training configuration and the stages the notebook runs (brief 7).

A configuration is a dict with the agent and the environment settings; ``config(name)`` merges it over ``BASE``.
"""
from __future__ import annotations

import copy

BASE = {
    "algo": "sac",
    "steps": 120_000,
    "warmup": 2_000,
    "demo_episodes": 10,          # scripted claw grasps stored as ordinary transitions before learning (SAC/TD3)
    "curriculum_steps": 0,        # > 0: stage-1 objects (large sphere/box/cylinder/ellipsoid) until this step
    "eval_every": 20_000,
    "eval_episodes": 18,          # 3 per training family, fixed validation seeds, deterministic policy; the best
                                  # checkpoint by validation success is kept (model selection, never test seeds)
    "final_episodes": 10,         # per training family at the end, separate test seeds (60 episodes)
    "agent": {"reward_scale": 0.2},   # pilots: rewards x0.2 gave the most stable learning (see report)
    "env": {"level": "A", "mode": "M1", "action": "synergy4", "detector": "D2"},
}

CONFIGS = {
    # E2: privileged versus CV contact (level A)
    "A_M0": {"env": {"mode": "M0"}},
    "A_M1": {},
    "A_M2": {"env": {"mode": "M2"}},
    "A_M3": {"env": {"mode": "M3", "detector": "ensemble"}},
    # E3: confirmation rule inside the loop
    "A_M1_K1": {"env": {"k_on": 1, "m_off": 1, "p_off": 0.5}},
    "A_M1_K5": {"env": {"k_on": 5}},
    # E5: algorithms
    "A_M1_td3": {"algo": "td3"},
    "A_M1_ppo": {"algo": "ppo", "demo_episodes": 0, "warmup": 0, "agent": {}},
    # E6: action spaces
    "A_M1_joint": {"env": {"action": "joint"}},
    "A_M1_syn2": {"env": {"action": "synergy2"}},
    # E8: reward ablations
    "A_M1_sparse": {"env": {"reward": "sparse"}},
    "A_M1_nocontact": {"env": {"reward": "no_contact"}},
    "A_M1_noopp": {"env": {"reward": "no_opposition"}},
    "A_M1_allcv": {"env": {"reward": "all_cv"}},
    # curriculum (brief 6.2): large easy shapes first
    "A_M1_curriculum": {"curriculum_steps": 40_000},
    # E2 at level B (wrist control, random hand offset)
    "B_M0": {"steps": 200_000, "env": {"level": "B", "mode": "M0"}},
    "B_M1": {"steps": 200_000, "env": {"level": "B", "mode": "M1"}},
}

STAGES = {
    "S1": {"title": "main result: CV-confirmed (M1) vs privileged contact (M0), level A", "configs": ["A_M1", "A_M0"],
           "seeds": [0, 1, 2, 3, 4]},
    "S2": {"title": "contact modes M2/M3 and the confirmation rule (E2, E3)",
           "configs": ["A_M2", "A_M3", "A_M1_K1", "A_M1_K5"], "seeds": [0, 1, 2]},
    "S3": {"title": "algorithms and action spaces (E5, E6)",
           "configs": ["A_M1_td3", "A_M1_ppo", "A_M1_joint", "A_M1_syn2"], "seeds": [0, 1, 2]},
    "S4": {"title": "reward ablations and curriculum (E8)",
           "configs": ["A_M1_sparse", "A_M1_nocontact", "A_M1_noopp", "A_M1_allcv", "A_M1_curriculum"],
           "seeds": [0, 1, 2]},
    "S5": {"title": "level B: the agent also moves the wrist (E2-B)", "configs": ["B_M1", "B_M0"], "seeds": [0, 1, 2]},
}
CURRICULUM_STAGE1 = {"families": ("sphere", "box", "cylinder", "ellipsoid"), "size_range": (0.05, 0.08)}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config(name, overrides=None):
    cfg = _merge(BASE, CONFIGS[name])
    if cfg["algo"] == "ppo":
        cfg["agent"].pop("reward_scale", None)
    cfg["name"] = name
    return _merge(cfg, overrides or {})
