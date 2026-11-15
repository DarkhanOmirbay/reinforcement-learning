"""Vision-based scripted reach-and-grasp controller: the reference baseline, the demonstration source and the base
controller of residual RL. It uses only what the policy may use: the camera-based object tracker (position, top
height, narrow axis), CV-confirmed contacts, the commanded joint targets and the joint encoders.

Phases:
  locate   wait for a first object estimate
  transit  move the TCP above the object at a safe height (6 cm over its top) while turning the hand so that its
           closing axis (hand x) lies along the object's narrow axis (the yaw equivalent modulo pi closest to the
           current yaw)
  hover    refine the estimate from the close-up palm camera view (3 decisions)
  preshape thumb under the palm, fingers pre-curled (Part 2 claw posture)
  descend  vertically to the grasp height (TCP at half the object height), correcting x, y
  close    the Part-2 closing schedule (synergy-2: closing amount 0 -> 1 over 20 decisions)
  lift     15 cm, as soon as the grasp is confirmed: thumb + finger CV-confirmed (and, with confirm="cv+force", felt by
           the fingertip force sensors)
  hold     keep the pose; if the object is lost (no confirmed contact and the estimate stays low) the controller
           opens the hand and retries once from ``transit``.
Wrist actions are computed from the error between the goal and the *commanded* target (which leads the measured pose
by the servo lag), so the target converges without overshoot.
"""
from __future__ import annotations

import numpy as np

from .env import SYN_RANGE, SYNERGY_STEP
from .placement import nearest_yaw
from .scene import HOME, Z_RANGE

PHASES = ("locate", "transit", "hover", "preshape", "descend", "close", "lift", "hold")


class ReachGraspController:
    def __init__(self, env, noise=0.0, rng=None, hover=0.06, pre_steps=6, close_steps=20, lift=0.15, retries=1,
                 contacts="cv", use_yaw=True):
        """``contacts="gt"`` uses the simulator's contact flags instead of the CV-confirmed ones (diagnostic upper
        bound in the perception benchmark only); ``use_yaw=False`` never turns the wrist (rotation ablation: the
        hand keeps yaw 0 and closes along world x whatever the object's orientation)."""
        self.env, self.noise, self.contacts, self.use_yaw = env, noise, contacts, use_yaw
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.hover, self.pre_steps, self.close_steps, self.lift_h, self.retries = (hover, pre_steps, close_steps,
                                                                                  lift, retries)
        self.phase, self.k = "locate", 0
        self.goal_yaw, self.z_grasp, self.last_z, self.stuck, self.lost = None, None, None, 0, 0

    # ------------------------------------------------------------------ helpers
    def phase_onehot(self):
        v = np.zeros(len(PHASES), np.float32)
        v[PHASES.index(self.phase)] = 1.0
        return v

    def _go(self, phase):
        self.phase, self.k = phase, 0

    def _targets(self):
        e = self.env
        c = e.ctrl[e.wrist_act]
        return HOME + c[:3], float(c[3])

    def _action(self, goal_xyz, goal_yaw, syn_goal):
        e = self.env
        cfg = e.cfg
        tgt, tgt_yaw = self._targets()
        err = np.asarray(goal_xyz, float) - tgt
        psi = e.hand_yaw()
        cz, sz = np.cos(psi), np.sin(psi)
        ex, ey = cz * err[0] + sz * err[1], -sz * err[0] + cz * err[1]          # world -> hand-yaw frame
        a_w = [ex / cfg.step_xy, ey / cfg.step_xy, err[2] / cfg.step_z]
        if e.n_wrist_act == 4:
            a_w.append((goal_yaw - tgt_yaw) / cfg.step_yaw)
        lo, hi = SYN_RANGE[cfg.action]
        goal = np.clip(np.asarray(syn_goal, float), lo, hi)
        a_f = (goal - e.syn) / SYNERGY_STEP
        a = np.clip(np.concatenate([a_f, a_w]), -1.0, 1.0)
        if self.noise > 0:
            a = np.clip(a + self.rng.normal(0.0, self.noise, a.shape), -1.0, 1.0)
        return a.astype(np.float32)

    def _syn(self, pre, close):
        n = self.env.n_fing_act
        return [pre, close] if n == 2 else [pre, close, close, 0.0]

    # ------------------------------------------------------------------ policy
    def __call__(self, obs=None):
        e, tr = self.env, self.env.tracker
        tcp, psi = e.tcp(), e.hand_yaw()
        tgt, tgt_yaw = self._targets()
        self.k += 1
        if tr.pos is None:                                   # nothing seen yet: hold still, open
            return self._action(tgt, tgt_yaw, self._syn(0, 0))
        est = tr.pos
        top = tr.top_z if tr.top_z is not None else 2 * est[2]
        if self.phase == "locate":
            self._go("transit")
        if self.phase in ("transit", "hover"):
            if e.n_wrist_act == 3 or not self.use_yaw:
                self.goal_yaw = 0.0
            elif tr.e > 0:                                   # elongated: close across the narrow axis
                cand = nearest_yaw(tr.theta, psi if self.goal_yaw is None else self.goal_yaw)
                if self.goal_yaw is None or abs(cand - self.goal_yaw) > 0.25:      # hysteresis against jitter
                    self.goal_yaw = cand
            elif self.goal_yaw is None:
                self.goal_yaw = psi
            goal = np.array([est[0], est[1], np.clip(top + self.hover, *Z_RANGE)])
            if self.phase == "transit":
                arrived = (np.hypot(*(goal[:2] - tcp[:2])) < 0.012 and abs(goal[2] - tcp[2]) < 0.015 and
                           abs(self.goal_yaw - psi) < 0.08)
                if arrived or self.k > 120:
                    self._go("hover")
            elif self.k >= 3:
                self.z_grasp = float(np.clip(max(0.5 * top, Z_RANGE[0]), *Z_RANGE))
                self._go("preshape")
            return self._action(goal, self.goal_yaw, self._syn(0, 0))
        if self.phase == "preshape":
            pre = min(1.0, self.k / self.pre_steps)
            if self.k >= self.pre_steps + 1:
                self._go("descend")
                self.last_z, self.stuck = tcp[2], 0
            return self._action([tgt[0], tgt[1], tgt[2]], self.goal_yaw, self._syn(pre, 0))
        if self.phase == "descend":
            xy = est[:2] if (tr.source == "hand" and tr.age == 0) else tgt[:2]
            goal = np.array([xy[0], xy[1], self.z_grasp])
            self.stuck = self.stuck + 1 if abs(tcp[2] - self.last_z) < 0.002 else 0
            self.last_z = tcp[2]
            if abs(tcp[2] - self.z_grasp) < 0.006 or self.stuck >= 3 or self.k > 40:
                self._go("close")
            return self._action(goal, self.goal_yaw, self._syn(1, 0))
        conf = e.gt_contact if self.contacts == "gt" else e.cv_confirmed
        # grasp confirmed: thumb + finger CV-confirmed (and felt by the fingertip force sensors with confirm="cv+force")
        grasped = bool(conf[3] and conf[:3].sum() >= 1) if self.contacts == "gt" else e.grasp_confirmed
        if self.phase == "close":
            close = min(1.0, self.k / self.close_steps)
            if grasped and self.k >= self.close_steps + 3:           # squeeze settled with a thumb-finger pinch
                self._go("lift")
            elif self.k >= self.close_steps + 12:                    # no pinch: open and try again, else lift
                if self.retries > 0:
                    self.retries -= 1
                    self.goal_yaw = None
                    self._go("transit")
                    return self._action([tgt[0], tgt[1], tgt[2] + 0.03], tgt_yaw, self._syn(0, 0))
                self._go("lift")
            return self._action(tgt, self.goal_yaw, self._syn(1, close))
        # lift / hold (lift at 0.75 cm per decision, as Part 2's scripted lift: fast lifts shake the object loose)
        z_up = float(np.clip(self.z_grasp + self.lift_h, *Z_RANGE))
        if self.phase == "lift" and abs(tcp[2] - z_up) < 0.01:
            self._go("hold")
        if self.phase == "lift":
            z_up = min(z_up, tgt[2] + 0.5 * e.cfg.step_z)
        self.lost = self.lost + 1 if (not conf.any() and est[2] < tcp[2] - 0.04 and tr.age == 0) else 0
        if self.lost >= 5 and self.retries > 0:
            self.retries -= 1
            self.goal_yaw, self.lost = None, 0
            self._go("transit")
            return self._action([tgt[0], tgt[1], tgt[2] + 0.03], tgt_yaw, self._syn(0, 0))
        return self._action([tgt[0], tgt[1], z_up], self.goal_yaw, self._syn(1, 1))


class ResidualPolicy:
    """Residual RL policy: a = clip(a_base + beta * a_res); the actor sees [obs, a_base, phase one-hot]."""

    def __init__(self, env, agent=None, beta=0.5):
        self.env, self.agent, self.beta = env, agent, beta
        self.base = None

    def begin(self):
        self.base = ReachGraspController(self.env)

    def augment(self, obs):
        self.a_base = self.base(obs)
        return np.concatenate([obs, self.a_base, self.base.phase_onehot()]).astype(np.float32)

    def combine(self, a_res):
        return np.clip(self.a_base + self.beta * np.asarray(a_res), -1.0, 1.0).astype(np.float32)
