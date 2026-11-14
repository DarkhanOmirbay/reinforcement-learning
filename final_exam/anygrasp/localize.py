"""Object localisation from the cameras (the actor's only source of object information) and the exact object
geometry from the simulator (privileged: reward shaping, the asymmetric critic and evaluation only).

``ObjectTracker`` fuses the object points back-projected from the cameras:

* position: the overhead estimate (x, y = middle of the 5-95 % range of the top-view points; z = half the top
  height, the object rests on the table) while it is current (at most ``top_valid`` decisions old), unless the hand
  cameras (palm + wrist-mounted side camera) have a close-up view (at least ``close_pts`` object pixels and three
  times as many as the overhead camera), as when hovering: the hand hides the object from the overhead camera
  then. From far away the hand cameras see the object obliquely and their estimate is biased by a few cm, so they
  are used only for close-ups, or when the overhead view is missing. Hand-camera estimate = middle of the 5-95 %
  range in x, y and z. With no current view the last estimate is kept and its age grows.
* shape: the narrow horizontal axis from a min-width sweep over 36 directions (projection width = p95 - p5); the
  elongation e = 1 - w_min / w_max. PCA cannot orient a square (equal second moments in every direction) while the
  width sweep finds a side. Estimates with e < ``e_gate`` count as round (no preferred grasp direction).
"""
from __future__ import annotations

import mujoco
import numpy as np

N_DIRS = 36


def min_width_axis(xy, n=N_DIRS, lo=5.0, hi=95.0):
    """(theta_narrow in [0, pi), w_min, w_max, e) of a 2-D point set by a projection-width sweep."""
    ang = np.arange(n) * np.pi / n
    proj = xy @ np.stack([np.cos(ang), np.sin(ang)])                  # (N, n)
    p_lo, p_hi = np.percentile(proj, [lo, hi], axis=0)
    w = p_hi - p_lo
    k = int(np.argmin(w))
    w_min, w_max = float(w[k]), float(w.max())
    return float(ang[k]), w_min, w_max, 1.0 - w_min / max(w_max, 1e-9)


def wrap_half_pi(a):
    """Wrap an angle difference of an axis (period pi) into (-pi/2, pi/2]."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


def _mid_xy(pts):
    lo, hi = np.percentile(pts[:, :2], [5, 95], axis=0)
    return 0.5 * (lo + hi)


class ObjectTracker:
    def __init__(self, min_pts=15, min_top_pts=6, shape_min_pts=40, close_pts=100, top_valid=4, e_gate=0.2,
                 smooth=0.5):
        self.min_pts, self.shape_min_pts, self.close_pts, self.top_valid = min_pts, shape_min_pts, close_pts, top_valid
        self.min_top_pts = min_top_pts          # overhead: 8 mm pixels, a 3 cm object in a corner is ~10 px
        self.e_gate, self.smooth = e_gate, smooth
        self.reset()

    def reset(self):
        self.pos, self.top_z = None, None
        self.v2 = np.zeros(2)                    # smoothed (e cos 2 theta, e sin 2 theta)
        self.w_narrow, self.w_wide = 0.06, 0.06
        self.n_pts, self.age, self.source, self.ever = 0, 0, "none", False
        self.top_est, self.top_top, self.top_n, self.top_age = None, None, 0, 10 ** 6

    @property
    def theta(self):
        return 0.5 * float(np.arctan2(self.v2[1], self.v2[0]))

    @property
    def e(self):
        e = float(np.linalg.norm(self.v2))
        return e if e >= self.e_gate else 0.0

    def update(self, hand_pts, top_pts, shape_pts=None):
        """``hand_pts``: (N, 3) object points of the palm and side cameras this step; ``top_pts``: (N, 3) points of
        a fresh overhead frame, or None when the overhead camera was not rendered this step; ``shape_pts``: palm
        camera points while the hand hovers right above the object (a near top-down close-up), else None. The shape
        (narrow axis) comes from these close-ups or from the overhead view, never from oblique hand-camera views."""
        n_hand = 0 if hand_pts is None else len(hand_pts)
        n_top = 0 if top_pts is None else len(top_pts)
        if top_pts is not None:                                   # fresh overhead frame
            self.top_n, self.top_age = n_top, 0
            if n_top >= self.min_top_pts:
                self.top_top = float(np.percentile(top_pts[:, 2], 95))
                self.top_est = np.array([*_mid_xy(top_pts), 0.5 * self.top_top])
            else:
                self.top_est = None
        else:
            self.top_age += 1
        top_ok = self.top_est is not None and self.top_age <= self.top_valid
        close_up = n_hand >= max(self.close_pts, 3 * (self.top_n if top_ok else 0))
        if n_hand >= self.min_pts and (close_up or not top_ok):
            src, n, age = "hand", n_hand, 0
            z_lo, top_z = (float(v) for v in np.percentile(hand_pts[:, 2], [5, 95]))
            pos = np.array([*_mid_xy(hand_pts), 0.5 * (z_lo + top_z)])
        elif top_ok:
            src, n, age, pos, top_z = "top", self.top_n, self.top_age, self.top_est.copy(), self.top_top
        else:
            self.age += 1
            self.n_pts = 0
            self.source = "stale" if self.ever else "none"
            return
        self.pos, self.top_z, self.source, self.age, self.n_pts, self.ever = pos, top_z, src, age, n, True
        if shape_pts is not None and len(shape_pts) >= self.shape_min_pts:
            shape = shape_pts
        else:
            shape = top_pts if n_top >= self.min_pts else None
        if shape is not None and len(shape) >= self.min_pts:
            th, w_min, w_max, e = min_width_axis(shape[:, :2])
            v = e * np.array([np.cos(2 * th), np.sin(2 * th)])
            self.v2 = v if not np.any(self.v2) else self.smooth * self.v2 + (1 - self.smooth) * v
            self.w_narrow, self.w_wide = w_min, w_max

    def align_code(self, hand_yaw):
        """(e cos 2 delta, e sin 2 delta, e) with delta = theta_narrow - hand yaw (all zero for round objects)."""
        e = self.e
        if e == 0.0:
            return np.zeros(3)
        dl = 2.0 * (self.theta - hand_yaw)
        return np.array([e * np.cos(dl), e * np.sin(dl), e])


# ----------------------------------------------------------------------------------------------- true geometry
def _fib_sphere(n=64):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    th = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


_DIRS = _fib_sphere(64)
_BOX = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)],
                float)


class TrueGeometry:
    """Surface points of the object's geoms (local frames, sampled once per model); world footprint per step."""

    def __init__(self, model):
        self.model = model
        b = model.body("object").id
        self.geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
        self.local = []
        for g in self.geoms:
            t, s = model.geom_type[g], model.geom_size[g]
            if t == mujoco.mjtGeom.mjGEOM_SPHERE:
                p = s[0] * _DIRS
            elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                p = _DIRS * s[:3]
            elif t == mujoco.mjtGeom.mjGEOM_BOX:
                p = _BOX * s[:3]
            elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                p = s[0] * _DIRS + np.outer(np.sign(_DIRS[:, 2]), [0.0, 0.0, s[1]])
            elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
                a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                ring = np.stack([s[0] * np.cos(a), s[0] * np.sin(a)], 1)
                p = np.vstack([np.column_stack([ring, np.full(24, z)]) for z in (-s[1], s[1])])
            elif t == mujoco.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                adr, num = model.mesh_vertadr[m], model.mesh_vertnum[m]
                p = model.mesh_vert[adr:adr + num].astype(float)
                if len(p) > 400:
                    p = p[np.linspace(0, len(p) - 1, 400).astype(int)]
            else:
                p = model.geom_rbound[g] * _DIRS
            self.local.append(p)

    def points(self, data):
        return np.vstack([data.geom_xpos[g] + p @ data.geom_xmat[g].reshape(3, 3).T
                          for g, p in zip(self.geoms, self.local)])

    def summary(self, data, hand_yaw):
        """Exact footprint quantities: narrow axis, widths, elongation, width along the hand's closing axis, top
        height, and (e cos 2 Delta, e sin 2 Delta, e)."""
        pts = self.points(data)
        xy = pts[:, :2]
        ang = np.arange(72) * np.pi / 72
        proj = xy @ np.stack([np.cos(ang), np.sin(ang)])
        w = proj.max(axis=0) - proj.min(axis=0)
        k = int(np.argmin(w))
        w_min, w_max = float(w[k]), float(w.max())
        u = np.array([np.cos(hand_yaw), np.sin(hand_yaw)])
        p_h = xy @ u
        w_hand = float(p_h.max() - p_h.min())
        e = 1.0 - w_min / max(w_max, 1e-9)
        th = float(ang[k])
        dl = 2.0 * (th - hand_yaw)
        return {"theta": th, "w_min": w_min, "w_max": w_max, "w_hand": w_hand, "e": e,
                "top": float(pts[:, 2].max()), "align": np.array([e * np.cos(dl), e * np.sin(dl), e])}
