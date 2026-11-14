"""Computer-vision contact confirmation (brief section 5).

Pipeline per camera frame, using ONLY image data and robot kinematics (never the simulator's contact flags or
segmentation buffer):

1. Object mask by colour thresholding (HSV saturation/value): the hand is black and white and the table grey,
   while objects are saturated colours. (A small segmentation network can replace this later; brief 5.2.)
2. Back-projection of the masked depth pixels to 3D world points with the camera's intrinsics and pose.
3. D0, the geometric depth-gap detector: for every fingertip pad (centre and radius from forward kinematics) the gap is
   the distance from the pad surface to the nearest visible object point; contact when the gap is below a threshold.
   Gaps from the wrist and the side camera are fused by taking the smaller one (the side camera fills occlusions).
4. Temporal confirmation with hysteresis: confirmed after K consecutive frames above ``p_on``, released after M
   consecutive frames below ``p_off``.

Ground-truth labels (used only for evaluation and detector training, never for the policy in CV modes): a fingertip
is in contact when the total normal force between its pad and the object exceeds 0.2 N.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import FINGERS, TIP_BODIES


# ----------------------------------------------------------------------------------------------- cameras
def camera_intrinsics(model, cam_name, width, height):
    fovy = np.radians(model.cam(cam_name).fovy[0])
    f = 0.5 * height / np.tan(fovy / 2)
    return f, (width - 1) / 2.0, (height - 1) / 2.0


def backproject(depth, mask, model, data, cam_name):
    """World coordinates of the masked pixels (N x 3)."""
    h, w = depth.shape
    f, cx, cy = camera_intrinsics(model, cam_name, w, h)
    v, u = np.nonzero(mask)
    z = depth[v, u]
    keep = z > 0
    u, v, z = u[keep], v[keep], z[keep]
    pts_cam = np.stack([(u - cx) / f * z, -(v - cy) / f * z, -z], axis=1)     # MuJoCo camera looks along -z
    cam = data.cam(cam_name)
    return pts_cam @ cam.xmat.reshape(3, 3).T + cam.xpos


def object_mask(rgb, sat_min=0.45, chroma_min=0.15, erode=0):
    """Saturated pixels = object (hand is black/white, table grey). The absolute chroma test (max - min channel)
    rejects dark hand pixels whose relative saturation is inflated by RGB noise. ``erode`` optionally removes boundary
    pixels (useful when anti-aliasing blends colours at silhouettes; the perception cameras render without it)."""
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    m = (sat > sat_min) & (mx - mn > chroma_min)
    for _ in range(erode):
        e = m.copy()
        e[1:] &= m[:-1]
        e[:-1] &= m[1:]
        e[:, 1:] &= m[:, :-1]
        e[:, :-1] &= m[:, 1:]
        m = e
    return m


class Cameras:
    """One shared offscreen renderer for all perception cameras (separate renderers corrupt frames on macOS)."""

    def __init__(self, model, res=128, names=("wrist_cam", "side_cam", "top_cam")):
        self.model, self.res, self.names = model, res, names
        self.renderer = mujoco.Renderer(model, res, res)

    def capture(self, data, rng=None, depth_noise=0.002, dropout=0.01, rgb_noise=4.0, jitter=None, names=None):
        """RGB and depth from each camera in ``names`` (default: all). ``jitter`` = {camera: (dpos, dquat)} renders
        from a perturbed camera pose while ``data`` keeps the nominal pose, which is what the perception believes
        (camera calibration error)."""
        frames = {}
        for name in (names or self.names):
            if jitter and name in jitter:
                cid = self.model.cam(name).id
                pos0, quat0 = self.model.cam_pos[cid].copy(), self.model.cam_quat[cid].copy()
                self.model.cam_pos[cid] = pos0 + jitter[name][0]
                q = np.zeros(4)
                mujoco.mju_mulQuat(q, quat0, jitter[name][1])
                self.model.cam_quat[cid] = q
                mujoco.mj_camlight(self.model, data)
            self.renderer.update_scene(data, camera=name)                  # one scene update for both passes
            self.renderer.disable_depth_rendering()
            rgb = self.renderer.render().copy()
            self.renderer.enable_depth_rendering()
            depth = self.renderer.render().copy()
            if jitter and name in jitter:
                self.model.cam_pos[cid], self.model.cam_quat[cid] = pos0, quat0
                mujoco.mj_camlight(self.model, data)
            if rng is not None:
                depth = depth + rng.normal(0.0, depth_noise, depth.shape)
                depth[rng.random(depth.shape) < dropout] = 0.0
                rgb = np.clip(rgb.astype(np.float32) + rng.normal(0.0, rgb_noise, rgb.shape), 0, 255).astype(np.uint8)
            frames[name] = (rgb, depth.astype(np.float32))
        self.renderer.disable_depth_rendering()
        return frames

    def close(self):
        self.renderer.close()


# ----------------------------------------------------------------------------------------------- kinematics
def fingertip_pads(model, data):
    """Centre, radius and geom id of each fingertip's collision capsule (forward kinematics, available on a real
    robot)."""
    pads = []
    for body in TIP_BODIES:
        b = model.body(body).id
        g = next(g for g in range(model.ngeom) if model.geom_bodyid[g] == b and model.geom_contype[g])
        pads.append((data.geom_xpos[g].copy(), float(model.geom_size[g][0]), g))
    return pads


def pad_geom_groups(model, bodies=TIP_BODIES):
    """Collision geoms of each contact-pad body: one capsule per Allegro fingertip, two boxes per Robotiq pad."""
    return [[g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(b).id and model.geom_contype[g]]
            for b in bodies]


def geom_surface_distance(pts, model, data, geom):
    """Signed distance from points to the surface of a capsule or box geom (negative inside)."""
    c = data.geom_xpos[geom]
    rot = data.geom_xmat[geom].reshape(3, 3)
    v = pts - c
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_CAPSULE:     # distance to the axis segment minus the radius
        axis = rot[:, 2]
        r, h = model.geom_size[geom][:2]
        s = np.clip(v @ axis, -h, h)
        return np.linalg.norm(v - s[:, None] * axis, axis=1) - r
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        q = np.abs(v @ rot) - model.geom_size[geom]
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)
    raise ValueError("pads must be capsules or boxes")


def ground_truth_contacts(model, data, force_threshold=0.2, pad_bodies=TIP_BODIES):
    """Per pad: True when the total normal force between the pad and the object exceeds the threshold (labels only;
    never given to the policy in the CV modes)."""
    return pad_normal_forces(model, data, pad_bodies) > force_threshold


def pad_normal_forces(model, data, pad_bodies=TIP_BODIES):
    """Total normal force (N) between each pad and the object (simulator; labels and the privileged critic only)."""
    obj = model.body("object").id
    pad_of = {g: i for i, gs in enumerate(pad_geom_groups(model, pad_bodies)) for g in gs}
    force = np.zeros(len(pad_bodies))
    f6 = np.zeros(6)
    for k in range(data.ncon):
        c = data.contact[k]
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if a in pad_of and model.geom_bodyid[b] == obj:
                mujoco.mj_contactForce(model, data, k, f6)
                force[pad_of[a]] += f6[0]
    return force


# ----------------------------------------------------------------------------------------------- D0 detector
@dataclass
class DepthGapDetector:
    """D0: contact probability from the gap between a fingertip pad and the nearest visible object point."""
    gap_threshold: float = 0.004     # metres; the brief suggests 2 mm, raised to cover the 2 mm depth noise
    softness: float = 0.0015         # width of the probability ramp around the threshold
    search_radius: float = 0.035     # only object points this close to the pad are considered
    erode: int = 0                   # mask erosion (pixels)

    def gaps(self, model, data, frames, pad_bodies=TIP_BODIES):
        """Fused per-pad gap (inf when no camera sees object points near the pad), object clouds per camera.
        Per-camera gaps are kept in ``self.cam_gaps`` for occlusion analysis."""
        pads = pad_geom_groups(model, pad_bodies)
        best = np.full(len(pads), np.inf)
        clouds, self.cam_gaps = {}, {}
        for cam, (rgb, depth) in frames.items():
            pts = backproject(depth, object_mask(rgb, erode=self.erode), model, data, cam)
            clouds[cam] = pts
            g = np.full(len(pads), np.inf)
            if len(pts):
                for i, geoms in enumerate(pads):
                    c = data.geom_xpos[geoms].mean(axis=0)
                    near = pts[np.linalg.norm(pts - c, axis=1) < self.search_radius]
                    if len(near):
                        g[i] = min(float(geom_surface_distance(near, model, data, gid).min()) for gid in geoms)
            self.cam_gaps[cam] = g
            best = np.minimum(best, g)
        return best, clouds

    def probabilities(self, gaps):
        z = (self.gap_threshold - gaps) / self.softness
        return np.where(np.isfinite(gaps), 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))), 0.0)


class Confirmation:
    """K-frame confirmation with hysteresis (brief 5.3)."""

    def __init__(self, n=4, k_on=3, m_off=3, p_on=0.5, p_off=0.3):
        self.k_on, self.m_off, self.p_on, self.p_off = k_on, m_off, p_on, p_off
        self.state = np.zeros(n, bool)
        self.above = np.zeros(n, int)
        self.below = np.zeros(n, int)

    def update(self, probs):
        hi, lo = probs > self.p_on, probs < self.p_off
        self.above = np.where(hi, self.above + 1, 0)
        self.below = np.where(lo, self.below + 1, 0)
        self.state = np.where(~self.state & (self.above >= self.k_on), True, self.state)
        self.state = np.where(self.state & (self.below >= self.m_off), False, self.state)
        return self.state.copy()


def true_gaps(model, data, max_dist=0.05, pad_bodies=TIP_BODIES):
    """Exact signed distance between each pad and the object (simulator geometry; analysis only)."""
    obj = model.body("object").id
    obj_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == obj]
    out = np.full(len(pad_bodies), max_dist)
    fromto = np.zeros(6)
    for i, geoms in enumerate(pad_geom_groups(model, pad_bodies)):
        for pg in geoms:
            for og in obj_geoms:
                out[i] = min(out[i], mujoco.mj_geomDistance(model, data, pg, og, max_dist, fromto))
    return out


def object_position_estimate(clouds):
    """Object position from depth and mask: median of all object points seen by the cameras (None if unseen)."""
    pts = [p for p in clouds.values() if len(p)]
    return np.median(np.vstack(pts), axis=0) if pts else None


def object_extent_estimate(clouds, min_points=20):
    """Visible object size per world axis: 10th-90th percentile range of the object points (None if too few)."""
    pts = [p for p in clouds.values() if len(p)]
    if not pts:
        return None
    pts = np.vstack(pts)
    if len(pts) < min_points:
        return None
    lo, hi = np.percentile(pts, [10, 90], axis=0)
    return hi - lo
