"""Scripted claw grasp (milestone M1 baseline and the first data source for the contact detector).

Palm down above the object, the grasp is a horizontal pinch about 10.5 cm below the wrist mount:

1. pre-shape: the thumb rotates under the palm (base 1.3 rad, twist 0.6 rad, nearly straight) and the three fingers
   pre-curl so that their pads point down (proximal 0.6 rad, medial 0.3 rad, distal 0.4 rad);
2. close: the finger proximal joints sweep to 1.6 rad (pads move horizontally towards the thumb) while the thumb flexes
   (0.1 -> 0.9 rad) towards the fingers; the targets lie past the contact point, so the position servos squeeze;
3. the scripted lift of level A raises the wrist from ``lift_step`` on.

A plain fist synergy fails here: the thumb sweeps sideways through the object and the curled fingertips close above
small objects, so spheres are flicked away and roll off the table.
"""
from __future__ import annotations

import numpy as np

from .env import FINGER_STEP, SYN_RANGE, SYNERGY_STEP


def _ramp(t, start, n):
    return float(np.clip((t - start + 1) / n, 0.0, 1.0))


class ScriptedGrasp:
    def __init__(self, env, pre_start=3, pre_steps=10, close_start=14, close_steps=20, closure=None):
        """``closure``: optional per-actuator scale of the closing motion (1 = full squeeze, < 1 stops short; used to
        generate near-miss hard negatives for the detector dataset)."""
        self.env = env
        self.pre_start, self.pre_steps, self.close_start, self.close_steps = pre_start, pre_steps, close_start, close_steps
        self.open, self.pre, self.grasp = env.q_open, env.q_pre, env.q_grasp   # postures PRE and GRASP in env.py
        self.closure = np.ones(16) if closure is None else np.asarray(closure, float)

    def targets(self, t):
        pre, close = _ramp(t, self.pre_start, self.pre_steps), _ramp(t, self.close_start, self.close_steps)
        return self.open + pre * (self.pre - self.open) + close * self.closure * (self.grasp - self.pre)

    def __call__(self, t):
        env = self.env
        if env.cfg.action != "joint":        # the same schedule expressed in synergy coordinates
            pre, close = _ramp(t, self.pre_start, self.pre_steps), _ramp(t, self.close_start, self.close_steps)
            goal = np.array([pre, close] if env.n_fing_act == 2 else [pre, close, close, 0.0])
            if env.cfg.syn_absolute:
                lo, hi = SYN_RANGE[env.cfg.action]
                a = np.clip(2.0 * (goal - lo) / (hi - lo) - 1.0, -1.0, 1.0)
            else:
                a = np.clip((goal - env.syn) / SYNERGY_STEP, -1.0, 1.0)
        else:
            a = np.clip((self.targets(t) - env.ctrl[env.fing_act]) / FINGER_STEP, -1.0, 1.0)
        return np.concatenate([a, np.zeros(env.n_act - env.n_fing_act)])
