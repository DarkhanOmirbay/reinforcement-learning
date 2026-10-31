"""VisuoGrasp environment (Track M, MuJoCo).

* Level A: the agent controls the 16 finger joints; the hand starts open above the object and a scripted lift
  follows the grasp (from ``lift_step`` on, the wrist rises 15 cm and holds).
* Level B: the agent also controls 3-DoF wrist translation and must approach, close and lift.

Action spaces: ``joint`` = 16 normalized joint-target deltas (brief 4.4); ``synergy`` = 2 synergy coordinates (pre-shape
amount, closing amount) that interpolate between the open hand, the claw pre-shape and the claw grasp (brief E6).

Policy at 20 Hz (25 physics steps of 2 ms). Episode horizon 200 steps (10 s). Actions are normalized joint-position
deltas in [-1, 1]. Contact modes (brief 5.5): M0 privileged simulator contact; M1 CV-confirmed contact; M2 = M1 plus
detector confidence in the observation; M3 = M2 plus a penalty on detector uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, object_parts, sample_object
from .perception import (Cameras, Confirmation, DepthGapDetector, fingertip_pads, ground_truth_contacts,
                         object_position_estimate)
from .scene import TIP_BODIES, compile_scene

GRASP_OFFSET = np.array([0.01, 0.015, -0.105])  # object centre relative to the wrist mount for the claw pinch
MIN_MOUNT_Z = 0.12                              # keeps the rotated thumb and the finger pads off the table
FINGER_STEP = 0.10                              # rad per decision at action = 1
WRIST_STEP = 0.01                               # m per decision at action = 1 (level B)
SYNERGY_STEP = 0.08                             # synergy units per decision at action = 1

# claw-grasp postures per finger, in actuator order: abduction, proximal, medial, distal (radians); see scripted.py
PRE = {"ff": [0.0, 0.6, 0.3, 0.4], "mf": [0.0, 0.6, 0.3, 0.4], "rf": [0.0, 0.6, 0.3, 0.4], "th": [1.3, 0.6, 0.1, 0.1]}
GRASP = {"ff": [0.0, 1.6, 0.3, 0.4], "mf": [0.0, 1.6, 0.3, 0.4], "rf": [0.0, 1.6, 0.3, 0.4], "th": [1.3, 0.6, 0.9, 0.9]}


@dataclass
class EnvConfig:
    level: str = "A"
    mode: str = "M1"                 # M0 | M1 | M2 | M3
    object_set: str = "train"        # train | test1 | test2
    families: tuple | None = None    # curriculum: restrict the train families (None = all)
    size_range: tuple | None = None  # curriculum: characteristic size range in metres (None = 4-8 cm)
    action: str = "joint"            # joint | synergy
    horizon: int = 200
    lift_step: int = 80              # level A: scripted lift starts here
    lift_height: float = 0.15
    cam_res: int = 128
    sensor_noise: bool = True
    k_on: int = 3
    m_off: int = 3
    # reward weights (brief 6.1)
    w_contact: float = 0.1
    w_opposition: float = 0.2
    w_approach: float = 0.5
    w_lift: float = 2.0
    w_hold: float = 5.0
    w_drop: float = 2.0
    w_effort: float = 0.001
    w_uncertainty: float = 0.1       # M3 only


class VisuoGraspEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self.detector = DepthGapDetector()
        self.model = None
        self.cams = None
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ helpers
    @property
    def n_fing_act(self):
        return 2 if self.cfg.action == "synergy" else 16

    @property
    def n_act(self):
        return self.n_fing_act + (3 if self.cfg.level == "B" else 0)

    def _sample(self):
        c = self.cfg
        if c.object_set == "test2":
            fam = TEST2_FAMILIES[int(self.rng.integers(len(TEST2_FAMILIES)))]
            return sample_object(self.rng, fam)
        fams = list(c.families or TRAIN_FAMILIES)
        fam = fams[int(self.rng.integers(len(fams)))]
        if c.object_set == "test1":
            size = float(self.rng.choice([0.03, 0.09]))
            return sample_object(self.rng, fam, size=size, aspect_extreme=bool(self.rng.random() < 0.5))
        size = float(self.rng.uniform(*c.size_range)) if c.size_range else None
        return sample_object(self.rng, fam, size=size)

    def _finger_ids(self):
        m = self.model
        self.fing_act = np.array([a for a in range(m.nu) if m.actuator(a).name.startswith("h_")])
        self.wrist_act = np.array([m.actuator(n).id for n in ("awx", "awy", "awz")])
        self.fing_jnt = m.actuator_trnid[self.fing_act, 0]
        self.fing_qadr = m.jnt_qposadr[self.fing_jnt]
        self.fing_vadr = m.jnt_dofadr[self.fing_jnt]
        self.fing_lo, self.fing_hi = m.actuator_ctrlrange[self.fing_act].T
        names = [m.actuator(a).name for a in self.fing_act]                 # e.g. h_ffa1, h_tha0
        self.q_open = np.clip(0.0, self.fing_lo, self.fing_hi)
        self.q_pre = np.array([PRE[n[2:4]][int(n[-1])] for n in names])
        self.q_grasp = np.array([GRASP[n[2:4]][int(n[-1])] for n in names])

    # ------------------------------------------------------------------ reset / step
    def reset(self, seed=None, obj=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.obj = obj or self._sample()
        _, _, hh = object_parts(self.obj)
        top = 2 * hh if self.obj["family"] not in ("l_shape", "bottle") else 2 * hh + self.obj["size"] * 0.6
        obj_xy = self.rng.uniform(-0.02, 0.02, 2)
        center = np.array([obj_xy[0], obj_xy[1], hh])
        mount = center - GRASP_OFFSET
        mount[2] = max(mount[2], MIN_MOUNT_Z, top + 0.03)
        if c.level == "B":   # start away from the object: the agent must approach
            mount = mount + np.array([*self.rng.uniform(-0.03, 0.03, 2), self.rng.uniform(0.05, 0.10)])
        if self.cams is not None:
            self.cams.close()
        self.scene_kw = dict(obj_xy=tuple(obj_xy), obj_yaw=float(self.rng.uniform(0, np.pi)), wrist_start=tuple(mount),
                             cam_res=c.cam_res)                       # kept so that media can replay the episode
        self.model = compile_scene(self.obj, **self.scene_kw)
        self.data = mujoco.MjData(self.model)
        self._finger_ids()
        self.cams = Cameras(self.model, c.cam_res)
        self.ctrl = np.zeros(self.model.nu)
        self.ctrl[self.fing_act] = self.q_open                              # open hand
        self.syn = np.zeros(2)
        self.ctrl[self.wrist_act] = 0.0
        self.data.ctrl[:] = self.ctrl
        for _ in range(150):                      # let the object settle with the hand open
            mujoco.mj_step(self.model, self.data)
        self.rest_z = float(self.data.body("object").xpos[2])
        self.confirm = Confirmation(4, c.k_on, c.m_off)
        self.t, self.prev_action = 0, np.zeros(self.n_act)
        self.lifted, self.hold_steps, self.hold_paid = False, 0, False
        self.success_steps = self.cv_success_steps = 0
        self.ever_success = self.ever_cv_success = False
        return self._observe()

    def _perceive(self):
        noise_rng = self.rng if self.cfg.sensor_noise else None
        self.frames = self.cams.capture(self.data, noise_rng)
        gaps, clouds = self.detector.gaps(self.model, self.data, self.frames)
        self.cv_prob = self.detector.probabilities(gaps)
        self.cv_confirmed = self.confirm.update(self.cv_prob)
        self.gt_contact = ground_truth_contacts(self.model, self.data)
        self.obj_est = object_position_estimate(clouds)
        self.gaps = gaps

    def _contact_signal(self):
        return self.gt_contact.astype(float) if self.cfg.mode == "M0" else self.cv_confirmed.astype(float)

    def _observe(self):
        self._perceive()
        d = self.data
        q = d.qpos[self.fing_qadr]
        qd = d.qvel[self.fing_vadr]
        palm = d.body("h_palm").xpos
        est = self.obj_est if self.obj_est is not None else palm
        parts = [q, 0.1 * qd, self.prev_action, d.qpos[[self.model.joint(n).qposadr[0] for n in ("wx", "wy", "wz")]],
                 self._contact_signal(), est - palm]
        if self.cfg.mode in ("M2", "M3"):
            parts.append(self.cv_prob)
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        c, m, d = self.cfg, self.model, self.data
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        nf = self.n_fing_act
        if c.action == "synergy":
            self.syn = np.clip(self.syn + SYNERGY_STEP * a[:2], 0.0, 1.0)
            tgt = self.q_open + self.syn[0] * (self.q_pre - self.q_open) + self.syn[1] * (self.q_grasp - self.q_pre)
        else:
            tgt = self.ctrl[self.fing_act] + FINGER_STEP * a[:16]
        self.ctrl[self.fing_act] = np.clip(tgt, self.fing_lo, self.fing_hi)
        if c.level == "B":
            w = self.ctrl[self.wrist_act] + WRIST_STEP * a[nf:nf + 3]
            self.ctrl[self.wrist_act] = np.clip(w, m.actuator_ctrlrange[self.wrist_act, 0], m.actuator_ctrlrange[self.wrist_act, 1])
        elif self.t >= c.lift_step:   # scripted lift: 15 cm over 1 s, then hold
            frac = min(1.0, (self.t - c.lift_step + 1) / 20)
            self.ctrl[self.wrist_act[2]] = frac * c.lift_height
        d.ctrl[:] = self.ctrl
        for _ in range(25):
            mujoco.mj_step(m, d)
        self.t += 1
        obs = self._observe()
        r, info = self._reward(a)
        self.prev_action = a
        done = self.t >= c.horizon
        return obs, r, False, done, info

    # ------------------------------------------------------------------ reward and success
    def _reward(self, a):
        """Reward of brief 6.1. Contact and hold terms use the mode's contact signal (CV-confirmed except in M0)."""
        c, d = self.cfg, self.data
        contact = self._contact_signal().astype(bool)
        n = min(int(contact.sum()), 4)
        opposition = contact[3] and contact[:3].any()
        tips = np.array([p for p, _, _ in fingertip_pads(self.model, d)])
        target = self.obj_est if self.obj_est is not None else d.body("h_palm").xpos
        height = float(d.body("object").xpos[2]) - self.rest_z     # privileged height (documented in the brief)
        terms = {"contact": c.w_contact * n, "opposition": c.w_opposition if opposition else 0.0,
                 "approach": -c.w_approach * float(np.linalg.norm(tips - target, axis=1).mean()),
                 "lift": c.w_lift * float(np.clip(height / 0.10, 0.0, 1.0)), "hold": 0.0, "drop": 0.0}
        held = height > 0.10 and n >= 2
        self.hold_steps = self.hold_steps + 1 if held else 0
        if self.hold_steps >= 60 and not self.hold_paid:            # 3 s at 20 Hz
            terms["hold"] = c.w_hold
            self.hold_paid = True
        if height > 0.05:
            self.lifted = True
        if self.lifted and height < 0.03:
            terms["drop"] = -c.w_drop
            self.lifted = False
        qd = d.qvel[self.fing_vadr]
        terms["effort"] = -c.w_effort * float(a @ a + qd @ qd)
        if c.mode == "M3":
            terms["uncertainty"] = -c.w_uncertainty * float(np.sum(self.cv_prob * (1 - self.cv_prob)))
        r = sum(terms.values())
        # success (brief 4.4): >= 10 cm for 3 s with >= 2 fingertips including the thumb in contact; ground truth
        # (evaluation only) and the same rule on CV-confirmed contact
        gt, cv = self.gt_contact, self.cv_confirmed
        self.success_steps = self.success_steps + 1 if (height > 0.10 and gt.sum() >= 2 and gt[3]) else 0
        self.cv_success_steps = self.cv_success_steps + 1 if (height > 0.10 and cv.sum() >= 2 and cv[3]) else 0
        self.ever_success = self.ever_success or self.success_steps >= 60
        self.ever_cv_success = self.ever_cv_success or self.cv_success_steps >= 60
        info = {"height": height, "gt_contact": gt.copy(), "cv_confirmed": cv.copy(), "cv_prob": self.cv_prob.copy(),
                "success": self.ever_success, "cv_success": self.ever_cv_success, "hold_bonus_paid": self.hold_paid,
                "family": self.obj["family"], "reward_terms": terms}
        return float(r), info
