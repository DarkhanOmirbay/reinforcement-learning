"""AnyGrasp environment: grasp an object anywhere on the table (MuJoCo, Allegro hand on a 4-DoF wrist).

Level W: the agent moves the wrist (dx, dy in the hand's yaw frame, dz, dyaw) and the fingers (synergy-2 by default:
pre-shape amount and closing amount). Level W3 has no yaw (ablation). The object is placed uniformly over the table
(``placement="anywhere"``) or at the centre +-2 cm (``"center"``, the Part-2 distribution) with a random yaw; the hand
starts at HOME, at a random pose or where the curriculum puts it.

Policy at 20 Hz (25 physics steps of 2 ms), horizon 250 steps (12.5 s). Contact modes: M0 privileged simulator
contact, M1 CV-confirmed contact (D0/D1/D2 on the palm and wrist-mounted side cameras + K-frame confirmation).

Force sensing (MuJoCo sensors, with noise): a touch sensor on every fingertip pad and a force sensor between the wrist
and the hand. CV confirms the contacts; with ``confirm="cv+force"`` the grasp is confirmed only when the fingertip
force sensors also feel the thumb and a finger pressing; the hold (reward and the robot's own success judgement
``force_success``) is confirmed by the force sensors alone: thumb and a finger pressing, and the wrist feels the
object's weight, for 3 s above 10 cm. Ground-truth success is unchanged.

The actor observation contains only camera-based estimates and proprioception (``obs_parts``); ``self.priv`` holds
privileged simulator state for the asymmetric critic (never given to the actor). Reward: the brief's terms (contact,
opposition and hold on CV-confirmed contact; lift, drop, effort) plus potential-based reach and yaw-alignment shaping
computed from the true object pose (training-only shaping, like the height term), and -10 with termination when the
object leaves the table. Success: ground truth (>= 10 cm for 3 s with >= 2 pads including the thumb in contact).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .localize import ObjectTracker, TrueGeometry
from .objects import TEST2_FAMILIES, TRAIN_FAMILIES, object_parts, sample_object
from .perception import (Cameras, Confirmation, DepthGapDetector, backproject, fingertip_pads, object_mask,
                         pad_normal_forces)
from .placement import HOME_START, max_xy, nearest_yaw, random_start, sample_uniform_xy, zone_of
from .scene import FINGERS, HOME, TABLE_HALF, TOUCH_SENSORS, YAW_LIMIT, Z_RANGE, compile_scene

ROOT = Path(__file__).resolve().parent.parent
FINGER_STEP = 0.10                              # rad per decision at action = 1 (joint actions)
SYNERGY_STEP = 0.08                             # synergy units per decision at action = 1
HAND_CAMS = ("wrist_cam", "side_cam")

# claw-grasp postures per finger, in actuator order: abduction, proximal, medial, distal (radians); see scripted.py
PRE = {"ff": [0.0, 0.6, 0.3, 0.4], "mf": [0.0, 0.6, 0.3, 0.4], "rf": [0.0, 0.6, 0.3, 0.4], "th": [1.3, 0.6, 0.1, 0.1]}
GRASP = {"ff": [0.0, 1.6, 0.3, 0.4], "mf": [0.0, 1.6, 0.3, 0.4], "rf": [0.0, 1.6, 0.3, 0.4], "th": [1.3, 0.6, 0.9, 0.9]}
CURL = {"ff": [0.0, 0.0, 0.8, 0.6], "mf": [0.0, 0.0, 0.8, 0.6], "rf": [0.0, 0.0, 0.8, 0.6], "th": [0.0, 0.0, 0.0, 0.0]}
SYN_RANGE = {"synergy2": (np.zeros(2), np.ones(2)),
             "synergy4": (np.array([0.0, 0.0, 0.0, -0.5]), np.array([1.0, 1.3, 1.4, 1.0]))}
REWARDS = ("shaped", "sparse")


@dataclass
class EnvConfig:
    level: str = "W"                 # W (x, y, z, yaw) | W3 (x, y, z: no yaw)
    mode: str = "M1"                 # M0 privileged contact | M1 CV-confirmed contact
    object_set: str = "train"        # train | test1 | test2 | test3 (YCB)
    families: tuple | None = None
    size_range: tuple | None = None
    action: str = "synergy2"         # synergy2 | synergy4
    detector: str = "D2"             # D0 | D1 | D2
    detector_path: str | None = None # default: models/<d1|d2>.pt, else models/<d1|d2>_old.pt (Part 2)
    reward: str = "shaped"           # shaped | sparse
    placement: str = "anywhere"      # anywhere | center
    start: str = "home"              # home | random (when reset() gets no explicit start)
    horizon: int = 250
    cam_res: int = 128
    side_cam_mode: str = "wrist"     # wrist | fixed_wide | fixed_old
    top_every: int = 4               # overhead camera rendered every k decisions (+ when the hand cameras lose it)
    shadowsize: int = 1024
    step_xy: float = 0.02            # m per decision at action = 1
    step_z: float = 0.015
    step_yaw: float = 0.08           # rad per decision at action = 1
    windup_xyz: float = 0.03         # wrist targets stay within this distance of the measured pose
    windup_yaw: float = 0.25
    stop_on_success: bool = False    # evaluation: end the episode at success
    # confirmation rule
    k_on: int = 3
    m_off: int = 3
    p_on: float = 0.5
    p_off: float = 0.3
    # sensors, domain randomization and test-time shifts
    sensor_noise: bool = True
    depth_noise: float = 0.002
    dropout: float = 0.01
    rgb_noise: float = 4.0
    joint_noise: float = 0.005
    randomize: bool = True           # per-episode lighting intensity in [0.6, 1.4]
    light_scale: float | None = None
    cam_jitter_mm: float = 0.0       # hand-camera calibration error (palm and side cameras)
    cam_jitter_deg: float = 0.0
    top_jitter_mm: float = 0.0       # overhead-camera calibration error
    top_jitter_deg: float = 0.0
    mass_scale: float = 1.0
    friction_scale: float = 1.0
    features: bool = False           # compute learned-detector features even with D0 (dataset)
    # force sensing: a touch sensor on every fingertip pad and a force sensor between the wrist and the hand
    confirm: str = "cv"              # grasp confirmation: "cv" (thumb + finger CV-confirmed) | "cv+force" (and the
                                     # fingertip force sensors feel the thumb and a finger pressing)
    force_obs: bool = False          # put the force readings and confirmations in the observation
    force_noise: float = 0.05        # N, Gaussian noise of every force reading
    touch_threshold: float = 0.3     # N, fingertip force that counts as pressing
    load_threshold: float = 0.3      # N, extra wrist load that counts as holding a lifted object (about 30 g)
    # reward weights
    w_contact: float = 0.1
    w_opposition: float = 0.2
    w_pad: float = 0.5               # pad-to-object distance, clipped at pad_clip (local closing signal)
    pad_clip: float = 0.1
    w_reach: float = 5.0             # potential -w_reach * min(|TCP - object|, 1)
    w_align: float = 1.0             # potential -w_align * (closing width - narrowest width) / widest width
    w_lift: float = 2.0
    w_hold: float = 5.0
    w_drop: float = 2.0
    w_effort: float = 0.001
    off_table_penalty: float = 10.0
    shaping_gamma: float = 0.99


class AnyGraspEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        assert self.cfg.reward in REWARDS and self.cfg.level in ("W", "W3"), (self.cfg.reward, self.cfg.level)
        self.detector = DepthGapDetector()
        self.learned = None
        if self.cfg.detector in ("D1", "D2"):
            from .detectors import LearnedDetector
            self.learned = LearnedDetector(self.detector_file(self.cfg))
        self.tracker = ObjectTracker()
        self.model = self.cams = None
        self.rng = np.random.default_rng(0)

    @staticmethod
    def detector_file(cfg):
        if cfg.detector_path:
            p = Path(cfg.detector_path)
            return p if p.is_absolute() else ROOT / p
        new = ROOT / "models" / f"{cfg.detector.lower()}.pt"
        return new if new.exists() else ROOT / "models" / f"{cfg.detector.lower()}_old.pt"

    # ------------------------------------------------------------------ sizes
    @property
    def n_fing_act(self):
        return {"synergy2": 2, "synergy4": 4}[self.cfg.action]

    @property
    def n_wrist_act(self):
        return 4 if self.cfg.level == "W" else 3

    @property
    def n_act(self):
        return self.n_fing_act + self.n_wrist_act

    # ------------------------------------------------------------------ helpers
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
            return sample_object(self.rng, fam, size=float(self.rng.choice([0.03, 0.09])),
                                 aspect_extreme=bool(self.rng.random() < 0.5))
        size = float(self.rng.uniform(*c.size_range)) if c.size_range else None
        return sample_object(self.rng, fam, size=size)

    def _ids(self):
        m = self.model
        self.fing_act = np.array([a for a in range(m.nu) if m.actuator(a).name.startswith("h_")])
        self.wrist_act = np.array([m.actuator(n).id for n in ("awx", "awy", "awz", "awyaw")])
        self.wrist_qadr = np.array([m.joint(n).qposadr[0] for n in ("wx", "wy", "wz", "wyaw")])
        self.wrist_lo, self.wrist_hi = m.actuator_ctrlrange[self.wrist_act].T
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
        b = m.body("object").id
        self.obj_qadr = m.jnt_qposadr[m.body_jntadr[b]]
        self.obj_vadr = m.jnt_dofadr[m.body_jntadr[b]]
        self.touch_adr = np.array([m.sensor(n).adr[0] for n in TOUCH_SENSORS])
        self.ft_adr = m.sensor("wrist_force").adr[0]
        self.ft_site = m.site("wrist_ft").id

    def wrist_load(self):
        """Vertical force the wrist sensor measures (N): the hand's weight, plus a held object's weight."""
        f = self.data.sensordata[self.ft_adr:self.ft_adr + 3]
        return float((self.data.site_xmat[self.ft_site].reshape(3, 3) @ f)[2])

    def synergy_targets(self, s):
        b = self.syn_basis
        if self.cfg.action == "synergy2":
            return self.q_open + s[0] * b["pre"] + s[1] * (b["fclose"] + b["tclose"])
        return self.q_open + s[0] * b["pre"] + s[1] * b["fclose"] + s[2] * b["tclose"] + s[3] * b["curl"]

    def tcp(self):
        """Measured TCP position (wrist joint encoders: proprioception)."""
        return HOME + self.data.qpos[self.wrist_qadr[:3]]

    def hand_yaw(self):
        return float(self.data.qpos[self.wrist_qadr[3]])

    def obj_pos(self):
        return self.data.body("object").xpos.copy()

    def _jitter(self, names, mm, deg):
        out = {}
        for cam in names:
            d = self.rng.normal(size=3)
            axis = self.rng.normal(size=3)
            q = np.zeros(4)
            mujoco.mju_axisAngle2Quat(q, axis / np.linalg.norm(axis), np.radians(deg))
            out[cam] = (d / np.linalg.norm(d) * mm / 1000.0, q)
        return out

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, obj=None, xy=None, yaw=None, start=None):
        """``xy``/``yaw``: object placement (default: sampled by ``cfg.placement``); ``start``: (x, y, z, yaw) of the
        TCP, or a callable start(rng, obj_xy, obj_top, ideal_yaw) (the curriculum), default by ``cfg.start``."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        self.obj = dict(obj or self._sample())
        self.obj["mass"] *= c.mass_scale
        self.obj["friction"] *= c.friction_scale
        if xy is None:
            xy = self.rng.uniform(-0.02, 0.02, 2) if c.placement == "center" else sample_uniform_xy(self.rng, self.obj)
        if yaw is None:
            yaw = float(self.rng.uniform(0, np.pi))
        if self.cams is not None:
            self.cams.close()
        self.scene_kw = dict(obj_xy=(float(xy[0]), float(xy[1])), obj_yaw=float(yaw), cam_res=c.cam_res,
                             side_cam_mode=c.side_cam_mode, shadowsize=c.shadowsize)
        self.model = compile_scene(self.obj, **self.scene_kw)
        light = c.light_scale if c.light_scale is not None else (self.rng.uniform(0.6, 1.4) if c.randomize else 1.0)
        self.model.light_diffuse[:] *= light
        self.jitter = {}
        if c.cam_jitter_mm > 0 or c.cam_jitter_deg > 0:
            self.jitter.update(self._jitter(HAND_CAMS, c.cam_jitter_mm, c.cam_jitter_deg))
        if c.top_jitter_mm > 0 or c.top_jitter_deg > 0:
            self.jitter.update(self._jitter(("top_cam",), c.top_jitter_mm, c.top_jitter_deg))
        self.data = mujoco.MjData(self.model)
        self._ids()
        mujoco.mj_forward(self.model, self.data)
        self.geom = TrueGeometry(self.model)
        _, _, hh = object_parts(self.obj)
        g0 = self.geom.summary(self.data, 0.0)
        self.zone = zone_of(*xy)
        # start pose of the TCP
        if callable(start):
            start = start(self.rng, np.asarray(xy, float), g0["top"], g0["theta"])
        elif start is None:
            start = HOME_START if c.start == "home" else random_start(self.rng)
        sx, sy, sz, syaw = start
        if c.level == "W3":
            syaw = 0.0
        if np.hypot(sx - xy[0], sy - xy[1]) < 0.15:                 # never spawn the hand inside the object
            sz = max(sz, g0["top"] + 0.03)
        self.start = np.array([sx, sy, float(np.clip(sz, *Z_RANGE)), float(np.clip(syaw, -YAW_LIMIT, YAW_LIMIT))])
        q0 = np.concatenate([self.start[:3] - HOME, [self.start[3]]])
        self.data.qpos[self.wrist_qadr] = q0
        self.ctrl = np.zeros(self.model.nu)
        self.ctrl[self.wrist_act] = q0
        self.ctrl[self.fing_act] = self.q_open
        self.data.ctrl[:] = self.ctrl
        mujoco.mj_forward(self.model, self.data)
        if self.learned is not None:
            self.learned.reset()
        self.cams = Cameras(self.model, c.cam_res)
        for _ in range(150):                                         # let the object settle with the hand open
            mujoco.mj_step(self.model, self.data)
        self.syn = np.zeros(self.n_fing_act)
        self.rest_pos = self.obj_pos()
        self.rest_z = float(self.rest_pos[2])
        self.confirm = Confirmation(4, c.k_on, c.m_off, c.p_on, c.p_off)
        self.force_conf = Confirmation(4, c.k_on, c.m_off, c.p_on, c.p_off)
        self.load0 = self.wrist_load()                               # the free hand's weight (sensor tare)
        self.load_hist = deque(maxlen=5)
        self.force_success_steps, self.ever_force_success = 0, False
        self.tracker.reset()
        self.t, self.prev_action = 0, np.zeros(self.n_act)
        self.lifted, self.hold_steps, self.hold_paid = False, 0, False
        self.success_steps = self.cv_success_steps = 0
        self.ever_success = self.ever_cv_success = False
        self.align_frozen = None
        self.last_top = -10
        self.stats = {"min_dist_xy": np.inf, "reached": False, "max_height": 0.0, "displacement": 0.0,
                      "ever_gt2": False, "off_table": False, "loc_err_sum": 0.0, "loc_err_n": 0, "loc_err_t0": None,
                      "steps_to_success": None,
                      "pinch": {k: np.zeros(4, int) for k in ("cv", "force", "cv+force")}}   # tp, fp, fn, tn
        obs = self._observe(render_top=True)
        est = self.tracker.pos
        self.stats["loc_err_t0"] = None if est is None else float(np.linalg.norm(est - self.obj_pos()))
        self.loc_xy_t0 = None if est is None else float(np.linalg.norm(est[:2] - self.obj_pos()[:2]))
        self.phi_prev = self._potential()
        return obs

    # ------------------------------------------------------------------ perception
    def _perceive(self, render_top):
        c = self.cfg
        noise_rng = self.rng if c.sensor_noise else None
        names = HAND_CAMS + (("top_cam",) if render_top else ())
        frames = self.cams.capture(self.data, noise_rng, c.depth_noise, c.dropout, c.rgb_noise, self.jitter, names)
        if render_top:
            self.last_top = self.t
        hand_frames = {k: frames[k] for k in HAND_CAMS}
        self.frames = frames
        gaps, clouds = self.detector.gaps(self.model, self.data, hand_frames)
        p0 = self.detector.probabilities(gaps)
        self.features = None
        if self.learned is not None or c.features:
            from .detectors import extract
            q = self.data.qpos[self.fing_qadr]
            track = (self.ctrl[self.fing_act] - q)[self.finger_idx]          # (4 fingers, 4 joints)
            self.features = extract(self.model, self.data, hand_frames, self.detector.cam_gaps, p0, track, c.cam_res)
        probs = {"D0": p0}
        if self.learned is not None:
            probs[c.detector] = self.learned(*self.features)
        self.det_probs = probs
        self.cv_prob = probs[c.detector]
        self.cv_confirmed = self.confirm.update(self.cv_prob)
        self.pad_force = pad_normal_forces(self.model, self.data)
        self.gt_contact = self.pad_force > 0.2
        # force sensors: fingertip touch (all contacts at the pad, not only the object) and the wrist load
        noise = self.rng.normal(0.0, c.force_noise, 5) if c.sensor_noise else np.zeros(5)
        self.touch = np.maximum(self.data.sensordata[self.touch_adr] + noise[:4], 0.0)
        self.load_hist.append(self.wrist_load() + noise[4])
        self.load_gain = float(np.mean(self.load_hist)) - self.load0
        self.force_contact = self.force_conf.update((self.touch > c.touch_threshold).astype(float))
        cv = self.cv_confirmed
        self.cv_pinch = bool(cv[3] and cv[:3].any())
        self.force_grasp = bool(self.force_contact[3] and self.force_contact[:3].any())
        # CV confirms the contacts (lift decision: CV pinch, and with "cv+force" the force sensors must agree); the force
        # sensors confirm the grasp and the hold: thumb + finger pressing, and the wrist feels the object's weight
        self.grasp_confirmed = self.cv_pinch and (self.force_grasp if c.confirm == "cv+force" else True)
        self.held_confirmed = self.force_grasp and self.load_gain > c.load_threshold
        self.gaps = gaps
        hand_pts = np.vstack([clouds[k] for k in HAND_CAMS]) if any(len(clouds[k]) for k in HAND_CAMS) else None
        top_pts = None
        if render_top:
            rgb, depth = frames["top_cam"]
            top_pts = backproject(depth, object_mask(rgb), self.model, self.data, "top_cam")
        shape_pts = None
        tr = self.tracker
        if tr.pos is not None and tr.top_z is not None:          # hovering right above the object: palm close-up
            tcp = self.tcp()
            if np.hypot(*(tcp[:2] - tr.pos[:2])) < 0.04 and tcp[2] > tr.top_z + 0.02:
                shape_pts = clouds["wrist_cam"]
        self.tracker.update(hand_pts, top_pts, shape_pts)

    def _contact_signal(self):
        return self.gt_contact.astype(float) if self.cfg.mode == "M0" else self.cv_confirmed.astype(float)

    # ------------------------------------------------------------------ observation and privileged state
    def _observe(self, render_top=False):
        self._perceive(render_top)
        c, d = self.cfg, self.data
        q = d.qpos[self.fing_qadr]
        if c.sensor_noise and c.joint_noise > 0:
            q = q + self.rng.normal(0.0, c.joint_noise, q.shape)
        tcp, psi = self.tcp(), self.hand_yaw()
        cz, sz = np.cos(psi), np.sin(psi)
        to_hand = np.array([[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]])   # world -> hand-yaw frame
        tr = self.tracker
        est = tr.pos if tr.pos is not None else tcp
        werr = self.ctrl[self.wrist_act] - d.qpos[self.wrist_qadr]
        parts = {
            "q": q, "qd": 0.1 * d.qvel[self.fing_vadr], "prev_action": self.prev_action, "syn": self.syn,
            "wrist_err": np.array([20 * werr[0], 20 * werr[1], 20 * werr[2], 2 * werr[3]]),
            "tcp": 2.5 * tcp, "yaw": np.array([np.sin(psi), np.cos(psi)]), "contact": self._contact_signal(),
            "obj_rel": np.clip(5.0 * (to_hand @ (est - tcp)), -5, 5),
            "obj_top": np.array([10.0 * (tr.top_z if tr.top_z is not None else 0.0)]),
            "obj_width": 10.0 * np.array([tr.w_narrow, tr.w_wide]), "align": tr.align_code(psi),
            "track": np.array([min(tr.age, 50) / 50.0, float(tr.source == "hand"), float(tr.source == "top"),
                               np.log1p(tr.n_pts) / 7.0]),
            "time": np.array([self.t / c.horizon]),
        }
        if c.force_obs:
            parts["force"] = np.concatenate([np.log1p(self.touch), [np.clip(self.load_gain, -5.0, 5.0) / 2.0,
                                                                   float(self.force_grasp), float(self.held_confirmed)]])
        self.obs_parts = parts
        # privileged state (asymmetric critic, shaping, evaluation)
        pos = self.obj_pos()
        g = self.geom.summary(d, psi)
        self.geo = g
        vel = d.qvel[self.obj_vadr:self.obj_vadr + 6]
        r_obj = d.body("object").xmat.reshape(3, 3)
        rel_rot = to_hand @ r_obj
        edge = TABLE_HALF - max(abs(pos[0]), abs(pos[1]))
        self.priv = np.concatenate([
            np.clip(5.0 * (to_hand @ (pos - tcp)), -5, 5), 2.0 * (to_hand @ vel[:3]), 0.1 * vel[3:],
            rel_rot[:, 0], rel_rot[:, 1], g["align"], 10.0 * np.array([g["w_min"], g["w_max"], g["w_hand"]]),
            [10.0 * g["top"]], self.gt_contact.astype(float), np.log1p(self.pad_force),
            [10.0 * (pos[2] - self.rest_z)], [5.0 * self.obj["mass"], self.obj["friction"]], [10.0 * edge],
        ]).astype(np.float32)
        return np.concatenate([np.ravel(v) for v in parts.values()]).astype(np.float32)

    # ------------------------------------------------------------------ step
    def step(self, action):
        c, m, d = self.cfg, self.model, self.data
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        nf = self.n_fing_act
        lo, hi = SYN_RANGE[c.action]
        self.syn = np.clip(self.syn + SYNERGY_STEP * a[:nf], lo, hi)
        self.ctrl[self.fing_act] = np.clip(self.synergy_targets(self.syn), self.fing_lo, self.fing_hi)
        aw = a[nf:]
        psi = self.hand_yaw()
        cz, sz = np.cos(psi), np.sin(psi)
        delta = np.array([(cz * aw[0] - sz * aw[1]) * c.step_xy, (sz * aw[0] + cz * aw[1]) * c.step_xy,
                          aw[2] * c.step_z, aw[3] * c.step_yaw if c.level == "W" else 0.0])
        qw = d.qpos[self.wrist_qadr]
        tgt = self.ctrl[self.wrist_act] + delta
        tgt[:3] = np.clip(tgt[:3], qw[:3] - c.windup_xyz, qw[:3] + c.windup_xyz)       # anti-windup
        tgt[3] = np.clip(tgt[3], qw[3] - c.windup_yaw, qw[3] + c.windup_yaw)
        if c.level == "W3":
            tgt[3] = 0.0
        self.ctrl[self.wrist_act] = np.clip(tgt, self.wrist_lo, self.wrist_hi)
        d.ctrl[:] = self.ctrl
        for _ in range(25):
            mujoco.mj_step(m, d)
        self.t += 1
        top = self.t % c.top_every == 0 or (self.tracker.source in ("stale", "none") and self.t - self.last_top >= 2)
        obs = self._observe(render_top=top)
        r, info, term = self._reward(a)
        self.prev_action = a
        st = self.stats["steps_to_success"]
        trunc = self.t >= c.horizon or (c.stop_on_success and self.ever_success and
                                        (self.ever_force_success or self.t - st >= 30))   # give the force check time
        return obs, r, term, trunc, info

    # ------------------------------------------------------------------ reward
    def _potential(self):
        """Potential-based shaping (true pose): reach the object with the TCP and close across its narrow axis.
        The alignment potential is frozen at lift-off (the grasp is made)."""
        c, g = self.cfg, self.geo
        d_reach = float(np.linalg.norm(self.tcp() - self.obj_pos()))
        phi = -c.w_reach * min(d_reach, 1.0)
        align = -c.w_align * (g["w_hand"] - g["w_min"]) / max(g["w_max"], 1e-6)
        if self.lifted and self.align_frozen is None:
            self.align_frozen = align
        return phi + (self.align_frozen if self.align_frozen is not None else align)

    def _reward(self, a):
        c, d = self.cfg, self.data
        contact = self._contact_signal().astype(bool)
        n = min(int(contact.sum()), 4)
        opposition = bool(contact[3] and contact[:3].any())
        pos = self.obj_pos()
        height = float(pos[2]) - self.rest_z
        off_table = bool(pos[2] < -0.01 or abs(pos[0]) > TABLE_HALF or abs(pos[1]) > TABLE_HALF)
        if c.reward == "sparse":
            terms = {"success_indicator": 1.0 if (height > 0.10 and n >= 2 and contact[3]) else 0.0}
        else:
            tips = np.array([p for p, _, _ in fingertip_pads(self.model, d)])
            pad = float(np.linalg.norm(tips - pos, axis=1).mean())
            if height > 0.05:
                self.lifted = True
            phi = self._potential()
            terms = {"contact": c.w_contact * n, "opposition": c.w_opposition if opposition else 0.0,
                     "pad": -c.w_pad * min(pad, c.pad_clip), "shaping": c.shaping_gamma * phi - self.phi_prev,
                     "lift": c.w_lift * float(np.clip(height / 0.10, 0.0, 1.0)), "hold": 0.0, "drop": 0.0}
            self.phi_prev = phi
            held = self.force_grasp if c.confirm == "cv+force" else n >= 2      # force-confirmed grasp
            self.hold_steps = self.hold_steps + 1 if (height > 0.10 and held) else 0
            if self.hold_steps >= 60 and not self.hold_paid:            # 3 s at 20 Hz
                terms["hold"] = c.w_hold
                self.hold_paid = True
            if self.lifted and height < 0.03:
                terms["drop"] = -c.w_drop
                self.lifted = False
                self.align_frozen = None
            qd = d.qvel[self.fing_vadr]
            terms["effort"] = -c.w_effort * float(a @ a + qd @ qd)
        if off_table:
            terms["off_table"] = -c.off_table_penalty
        r = sum(terms.values())
        gt, cv = self.gt_contact, self.cv_confirmed
        self.success_steps = self.success_steps + 1 if (height > 0.10 and gt.sum() >= 2 and gt[3]) else 0
        self.cv_success_steps = self.cv_success_steps + 1 if (height > 0.10 and cv.sum() >= 2 and cv[3]) else 0
        if self.success_steps >= 60 and not self.ever_success:
            self.stats["steps_to_success"] = self.t
        self.ever_success = self.ever_success or self.success_steps >= 60
        self.ever_cv_success = self.ever_cv_success or self.cv_success_steps >= 60
        # the robot's own judgement of success: force-confirmed grasp + the wrist feels the weight, 3 s above 10 cm
        self.force_success_steps = self.force_success_steps + 1 if (height > 0.10 and self.held_confirmed) else 0
        self.ever_force_success = self.ever_force_success or self.force_success_steps >= 60
        gt_pinch = bool(gt[3] and gt[:3].any())
        for key, val in (("cv", self.cv_pinch), ("force", self.force_grasp),
                         ("cv+force", self.cv_pinch and self.force_grasp)):
            self.stats["pinch"][key] += [val and gt_pinch, val and not gt_pinch, gt_pinch and not val,
                                         not val and not gt_pinch]
        # episode statistics (privileged; analysis only)
        st, tcp = self.stats, self.tcp()
        dxy = float(np.hypot(*(tcp[:2] - pos[:2])))
        st["min_dist_xy"] = min(st["min_dist_xy"], dxy)
        st["reached"] = st["reached"] or (dxy < 0.03 and tcp[2] < self.geo["top"])
        st["max_height"] = max(st["max_height"], height)
        if not self.lifted:
            st["displacement"] = max(st["displacement"], float(np.hypot(*(pos[:2] - self.rest_pos[:2]))))
        st["ever_gt2"] = st["ever_gt2"] or bool(gt.sum() >= 2)
        st["off_table"] = st["off_table"] or off_table
        if self.tracker.age == 0 and self.tracker.pos is not None:
            st["loc_err_sum"] += float(np.linalg.norm(self.tracker.pos - pos))
            st["loc_err_n"] += 1
        info = {"height": height, "gt_contact": gt.copy(), "cv_confirmed": cv.copy(), "cv_prob": self.cv_prob.copy(),
                "success": self.ever_success, "cv_success": self.ever_cv_success, "hold_bonus_paid": self.hold_paid,
                "family": self.obj["family"], "reward_terms": terms, "off_table": off_table, "zone": self.zone,
                "touch": self.touch.copy(), "load_gain": self.load_gain, "force_grasp": self.force_grasp,
                "grasp_confirmed": self.grasp_confirmed, "held_confirmed": self.held_confirmed,
                "force_success": self.ever_force_success}
        return float(r), info, off_table

    # ------------------------------------------------------------------ episode summary
    def failure_category(self):
        st = self.stats
        if self.ever_success:
            return "success"
        if st["off_table"]:
            return "off_table"
        if st["max_height"] > 0.05:
            return "dropped"
        if not st["reached"]:
            return "pushed" if st["displacement"] > 0.03 else "never_reached"
        if st["ever_gt2"]:
            return "not_lifted"
        return "pushed" if st["displacement"] > 0.03 else "no_grasp"

    def episode_summary(self):
        st = self.stats
        return {"family": self.obj["family"], "zone": self.zone, "success": bool(self.ever_success),
                "cv_success": bool(self.ever_cv_success), "category": self.failure_category(),
                "steps_to_success": st["steps_to_success"], "max_height": round(st["max_height"], 4),
                "loc_err_t0": None if st["loc_err_t0"] is None else round(st["loc_err_t0"], 4),
                "loc_err_mean": round(st["loc_err_sum"] / st["loc_err_n"], 4) if st["loc_err_n"] else None,
                "reach_dist": round(float(np.linalg.norm(self.start[:2] - self.rest_pos[:2])), 4),
                "obj_xy": [round(float(v), 4) for v in self.rest_pos[:2]], "steps": self.t,
                "force_success": bool(self.ever_force_success),
                "pinch": {k: v.tolist() for k, v in st["pinch"].items()}}

    def ideal_yaw(self):
        """Hand yaw that closes across the object's narrow axis (true geometry; scripted start sampling only)."""
        return nearest_yaw(self.geo["theta"], self.hand_yaw())

    def table_limit(self):
        return max_xy(self.obj)
