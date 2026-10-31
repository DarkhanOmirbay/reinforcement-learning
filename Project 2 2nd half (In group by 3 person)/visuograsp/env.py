"""VisuoGrasp environment (Track M, MuJoCo).

* Level A: the agent controls the fingers; the hand starts open above the object and a scripted lift follows the
  grasp (from ``lift_step`` on, the wrist rises 15 cm and holds).
* Level B: the agent also controls 3-DoF wrist translation, starts with a random hand offset and must approach, close
  and lift by itself.

Action spaces (brief 4.4, E6), all normalized to [-1, 1] and applied as deltas per decision:
``joint`` = 16 joint-target deltas; ``synergy2`` (alias ``synergy``) = pre-shape amount and closing amount;
``synergy4`` = pre-shape, finger closing, thumb closing and finger curl. Level B adds three wrist deltas.

Policy at 20 Hz (25 physics steps of 2 ms). Episode horizon 200 steps (10 s). Contact modes (brief 5.5): M0 privileged
simulator contact; M1 CV-confirmed contact; M2 = M1 plus detector probabilities in the observation; M3 = M2 plus a
penalty on detector uncertainty (ensemble disagreement for the ensemble detector, p(1-p) otherwise).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, object_parts, sample_object
from .perception import (Cameras, Confirmation, DepthGapDetector, fingertip_pads, ground_truth_contacts,
                         object_extent_estimate, object_position_estimate)
from .scene import FINGERS, compile_scene

ROOT = Path(__file__).resolve().parent.parent
GRASP_OFFSET = np.array([0.01, 0.015, -0.105])  # object centre relative to the wrist mount for the claw pinch
MIN_MOUNT_Z = 0.12                              # keeps the rotated thumb and the finger pads off the table
FINGER_STEP = 0.10                              # rad per decision at action = 1
WRIST_STEP = 0.01                               # m per decision at action = 1 (level B)
SYNERGY_STEP = 0.08                             # synergy units per decision at action = 1

# claw-grasp postures per finger, in actuator order: abduction, proximal, medial, distal (radians); see scripted.py
PRE = {"ff": [0.0, 0.6, 0.3, 0.4], "mf": [0.0, 0.6, 0.3, 0.4], "rf": [0.0, 0.6, 0.3, 0.4], "th": [1.3, 0.6, 0.1, 0.1]}
GRASP = {"ff": [0.0, 1.6, 0.3, 0.4], "mf": [0.0, 1.6, 0.3, 0.4], "rf": [0.0, 1.6, 0.3, 0.4], "th": [1.3, 0.6, 0.9, 0.9]}
CURL = {"ff": [0.0, 0.0, 0.8, 0.6], "mf": [0.0, 0.0, 0.8, 0.6], "rf": [0.0, 0.0, 0.8, 0.6], "th": [0.0, 0.0, 0.0, 0.0]}
SYN_RANGE = {"synergy2": (np.zeros(2), np.ones(2)),
             "synergy4": (np.array([0.0, 0.0, 0.0, -0.5]), np.array([1.0, 1.3, 1.4, 1.0]))}
REWARDS = ("shaped", "sparse", "no_contact", "no_opposition", "all_cv")


@dataclass
class EnvConfig:
    level: str = "A"
    mode: str = "M1"                 # M0 | M1 | M2 | M3
    object_set: str = "train"        # train | test1 | test2 | test3 (YCB)
    families: tuple | None = None    # curriculum: restrict the families (None = all of the set)
    size_range: tuple | None = None  # curriculum: characteristic size range in metres (None = 4-8 cm)
    action: str = "joint"            # joint | synergy2 (synergy) | synergy4
    syn_absolute: bool = False       # synergy actions set target coordinates (rate-limited) instead of deltas
    detector: str = "D0"             # D0 | D1 | D2 | ensemble
    reward: str = "shaped"           # shaped | sparse | no_contact | no_opposition | all_cv  (E8)
    horizon: int = 200
    lift_step: int = 80              # level A: scripted lift starts here
    lift_height: float = 0.15
    cam_res: int = 128
    # confirmation rule (brief 5.3, E3)
    k_on: int = 3
    m_off: int = 3
    p_on: float = 0.5
    p_off: float = 0.3
    # sensors, domain randomization and test-time shifts (brief 4.3, 4.4, E9)
    sensor_noise: bool = True
    depth_noise: float = 0.002
    dropout: float = 0.01
    rgb_noise: float = 4.0
    joint_noise: float = 0.005
    randomize: bool = True           # per-episode lighting intensity in [0.6, 1.4]
    light_scale: float | None = None # fixed lighting factor (overrides randomization)
    cam_jitter_mm: float = 0.0       # camera calibration error: the cameras render from a pose the detector does not know
    cam_jitter_deg: float = 0.0
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    features: bool = False           # compute learned-detector features even when the detector is D0 (dataset)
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
        if self.cfg.action == "synergy":
            self.cfg.action = "synergy2"
        assert self.cfg.reward in REWARDS, self.cfg.reward
        self.detector = DepthGapDetector()
        self.learned = {}
        if self.cfg.detector in ("D1", "D2", "ensemble"):
            from .detectors import LearnedDetector
            for name in (("D1", "D2") if self.cfg.detector == "ensemble" else (self.cfg.detector,)):
                self.learned[name] = LearnedDetector(ROOT / "models" / f"{name.lower()}.pt")
        self.model = None
        self.cams = None
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ helpers
    @property
    def n_fing_act(self):
        return {"joint": 16, "synergy2": 2, "synergy4": 4}[self.cfg.action]

    @property
    def n_act(self):
        return self.n_fing_act + (3 if self.cfg.level == "B" else 0)

    def _sample(self):
        c = self.cfg
        if c.object_set in ("test2", "test3"):
            if c.object_set == "test3":
                from .ycb import TEST3_FAMILIES as default
            else:
                default = TEST2_FAMILIES
            fams = list(c.families or default)
            return sample_object(self.rng, fams[int(self.rng.integers(len(fams)))])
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
        self.wrist_qadr = np.array([m.joint(n).qposadr[0] for n in ("wx", "wy", "wz")])
        self.fing_jnt = m.actuator_trnid[self.fing_act, 0]
        self.fing_qadr = m.jnt_qposadr[self.fing_jnt]
        self.fing_vadr = m.jnt_dofadr[self.fing_jnt]
        self.fing_lo, self.fing_hi = m.actuator_ctrlrange[self.fing_act].T
        names = [m.actuator(a).name for a in self.fing_act]                 # e.g. h_ffa1, h_tha0
        self.finger_idx = np.array([[k for k, n in enumerate(names) if n[2:4] == f and int(n[-1]) == j]
                                    for f in FINGERS for j in range(4)]).reshape(4, 4)
        vec = lambda table: np.array([table[n[2:4]][int(n[-1])] for n in names])
        self.q_open = np.clip(0.0, self.fing_lo, self.fing_hi)
        self.q_pre, self.q_grasp = vec(PRE), vec(GRASP)
        is_th = np.array([n[2:4] == "th" for n in names])
        close = self.q_grasp - self.q_pre
        self.syn_basis = {"pre": self.q_pre - self.q_open, "fclose": np.where(is_th, 0.0, close),
                          "tclose": np.where(is_th, close, 0.0), "curl": vec(CURL)}

    def synergy_targets(self, s):
        b = self.syn_basis
        if self.cfg.action == "synergy2":
            return self.q_open + s[0] * b["pre"] + s[1] * (b["fclose"] + b["tclose"])
        return self.q_open + s[0] * b["pre"] + s[1] * b["fclose"] + s[2] * b["tclose"] + s[3] * b["curl"]

    # ------------------------------------------------------------------ reset / step
    def reset(self, seed=None, obj=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.obj = dict(obj or self._sample())
        self.obj["mass"] *= c.mass_scale
        self.obj["friction"] *= c.friction_scale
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
        light = c.light_scale if c.light_scale is not None else (self.rng.uniform(0.6, 1.4) if c.randomize else 1.0)
        self.model.light_diffuse[:] *= light
        self.jitter = None
        if c.cam_jitter_mm > 0 or c.cam_jitter_deg > 0:
            self.jitter = {}
            for cam in ("wrist_cam", "side_cam"):
                d = self.rng.normal(size=3)
                axis = self.rng.normal(size=3)
                q = np.zeros(4)
                mujoco.mju_axisAngle2Quat(q, axis / np.linalg.norm(axis), np.radians(c.cam_jitter_deg))
                self.jitter[cam] = (d / np.linalg.norm(d) * c.cam_jitter_mm / 1000.0, q)
        self.data = mujoco.MjData(self.model)
        self._finger_ids()
        self.cams = Cameras(self.model, c.cam_res)
        for det in self.learned.values():
            det.reset()
        self.ctrl = np.zeros(self.model.nu)
        self.ctrl[self.fing_act] = self.q_open                              # open hand
        self.syn = np.zeros(self.n_fing_act) if c.action != "joint" else None
        self.ctrl[self.wrist_act] = 0.0
        self.data.ctrl[:] = self.ctrl
        for _ in range(150):                      # let the object settle with the hand open
            mujoco.mj_step(self.model, self.data)
        self.rest_z = float(self.data.body("object").xpos[2])
        self.confirm = Confirmation(4, c.k_on, c.m_off, c.p_on, c.p_off)
        self.t, self.prev_action = 0, np.zeros(self.n_act)
        self.lifted, self.hold_steps, self.hold_paid = False, 0, False
        self.success_steps = self.cv_success_steps = 0
        self.ever_success = self.ever_cv_success = False
        self.obj_est, self.obj_ext, self.est_z0 = None, None, None
        obs = self._observe()
        self.est_z0 = float(self.obj_est[2])
        return obs

    def _perceive(self):
        c = self.cfg
        noise_rng = self.rng if c.sensor_noise else None
        self.frames = self.cams.capture(self.data, noise_rng, c.depth_noise, c.dropout, c.rgb_noise, self.jitter)
        gaps, clouds = self.detector.gaps(self.model, self.data, self.frames)
        p0 = self.detector.probabilities(gaps)
        self.features = None
        if self.learned or c.features:
            from .detectors import extract
            q = self.data.qpos[self.fing_qadr]
            track = (self.ctrl[self.fing_act] - q)[self.finger_idx]          # (4 fingers, 4 joints)
            self.features = extract(self.model, self.data, self.frames, self.detector.cam_gaps, p0, track, c.cam_res)
        probs = {"D0": p0}
        for name, det in self.learned.items():
            probs[name] = det(*self.features)
        self.det_probs = probs
        if c.detector == "ensemble":
            stack = np.stack([probs["D0"], probs["D1"], probs["D2"]])
            self.cv_prob, self.cv_unc = stack.mean(axis=0), stack.std(axis=0)
        else:
            self.cv_prob = probs[c.detector]
            self.cv_unc = self.cv_prob * (1.0 - self.cv_prob)
        self.cv_confirmed = self.confirm.update(self.cv_prob)
        self.gt_contact = ground_truth_contacts(self.model, self.data)
        est, ext = object_position_estimate(clouds), object_extent_estimate(clouds)
        if est is not None:
            self.obj_est = est
        elif self.obj_est is None:                                        # never seen yet: assume below the palm
            self.obj_est = self.data.body("mount").xpos + GRASP_OFFSET
        if ext is not None:
            self.obj_ext = ext
        elif self.obj_ext is None:
            self.obj_ext = np.full(3, 0.06)
        self.gaps = gaps

    def _contact_signal(self):
        return self.gt_contact.astype(float) if self.cfg.mode == "M0" else self.cv_confirmed.astype(float)

    def _observe(self):
        self._perceive()
        c, d = self.cfg, self.data
        q = d.qpos[self.fing_qadr]
        if c.sensor_noise and c.joint_noise > 0:
            q = q + self.rng.normal(0.0, c.joint_noise, q.shape)
        palm = d.body("h_palm").xpos
        # geometric features in decimetres so that they are on the scale of the joint angles; time-awareness
        # (t / horizon) because the episode has a time limit and level A lifts at a fixed time
        parts = [q, 0.1 * d.qvel[self.fing_vadr], self.prev_action, 10.0 * d.qpos[self.wrist_qadr],
                 self._contact_signal(), 10.0 * (self.obj_est - palm), 10.0 * self.obj_ext, [self.t / c.horizon]]
        if c.mode in ("M2", "M3"):
            parts.append(self.cv_prob)
        return np.concatenate(parts).astype(np.float32)

    def step(self, action):
        c, m, d = self.cfg, self.model, self.data
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        nf = self.n_fing_act
        if c.action == "joint":
            tgt = self.ctrl[self.fing_act] + FINGER_STEP * a[:16]
        else:
            lo, hi = SYN_RANGE[c.action]
            if c.syn_absolute:   # the action is the target posture; move towards it at most 1.5 x SYNERGY_STEP
                target = lo + (a[:nf] + 1.0) / 2.0 * (hi - lo)
                self.syn = self.syn + np.clip(target - self.syn, -1.5 * SYNERGY_STEP, 1.5 * SYNERGY_STEP)
            else:
                self.syn = np.clip(self.syn + SYNERGY_STEP * a[:nf], lo, hi)
            tgt = self.synergy_targets(self.syn)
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
        """Reward of brief 6.1 and its E8 variants. Contact and hold terms use the mode's contact signal
        (CV-confirmed except in M0); the height is privileged except in the all-CV variant."""
        c, d = self.cfg, self.data
        contact = self._contact_signal().astype(bool)
        n = min(int(contact.sum()), 4)
        opposition = bool(contact[3] and contact[:3].any())
        height_sim = float(d.body("object").xpos[2]) - self.rest_z
        height_cv = float(self.obj_est[2]) - self.est_z0
        height = height_cv if c.reward == "all_cv" else height_sim
        if c.reward == "sparse":
            terms = {"success_indicator": 1.0 if (height > 0.10 and n >= 2 and contact[3]) else 0.0}
        else:
            tips = np.array([p for p, _, _ in fingertip_pads(self.model, d)])
            terms = {"contact": c.w_contact * n, "opposition": c.w_opposition if opposition else 0.0,
                     "approach": -c.w_approach * float(np.linalg.norm(tips - self.obj_est, axis=1).mean()),
                     "lift": c.w_lift * float(np.clip(height / 0.10, 0.0, 1.0)), "hold": 0.0, "drop": 0.0}
            if c.reward == "no_contact":
                terms["contact"] = terms["opposition"] = 0.0
            if c.reward == "no_opposition":
                terms["opposition"] = 0.0
            self.hold_steps = self.hold_steps + 1 if (height > 0.10 and n >= 2) else 0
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
                terms["uncertainty"] = -c.w_uncertainty * float(np.sum(self.cv_unc))
        r = sum(terms.values())
        # success (brief 4.4): >= 10 cm for 3 s with >= 2 fingertips including the thumb in contact; ground truth
        # (evaluation only) and the same rule on CV-confirmed contact
        gt, cv = self.gt_contact, self.cv_confirmed
        self.success_steps = self.success_steps + 1 if (height_sim > 0.10 and gt.sum() >= 2 and gt[3]) else 0
        self.cv_success_steps = self.cv_success_steps + 1 if (height_sim > 0.10 and cv.sum() >= 2 and cv[3]) else 0
        self.ever_success = self.ever_success or self.success_steps >= 60
        self.ever_cv_success = self.ever_cv_success or self.cv_success_steps >= 60
        info = {"height": height_sim, "height_cv": height_cv, "gt_contact": gt.copy(), "cv_confirmed": cv.copy(),
                "cv_prob": self.cv_prob.copy(), "success": self.ever_success, "cv_success": self.ever_cv_success,
                "hold_bonus_paid": self.hold_paid, "family": self.obj["family"], "reward_terms": terms}
        return float(r), info
