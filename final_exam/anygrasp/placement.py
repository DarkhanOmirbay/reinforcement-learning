"""Where objects and the hand start: uniform placement over the table, zones, the fixed evaluation grid, validation and
test episode lists, and the reach curriculum.

Seed bases (one range per purpose, so episode lists never overlap):
    validation 10M, test grid 20M, E7/E9 evaluation 30M, demonstrations 40M, detector data 50M, perception bench 60M,
    training episodes seed * 1_000_003 + episode.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache

import mujoco
import numpy as np

from .objects import TRAIN_FAMILIES, object_xml, sample_object
from .scene import HOME, TABLE_HALF, XY_LIMIT, YAW_LIMIT

SEED_VAL, SEED_TEST, SEED_EVAL, SEED_DEMO, SEED_DATA, SEED_BENCH = (10_000_000, 20_000_000, 30_000_000, 40_000_000,
                                                                    50_000_000, 60_000_000)
GRID = (-0.36, -0.18, 0.0, 0.18, 0.36)
GRID_YAWS_DEG = (0, 45, 90, 135)
ZONES = ("inner", "edge", "corner")
HOME_START = (float(HOME[0]), float(HOME[1]), float(HOME[2]), 0.0)
START_XY = 0.36                    # random starts: TCP x, y within +-0.36
START_Z = (0.25, 0.38)             # random starts: TCP height


def zone_of(x, y):
    ax, ay = abs(x), abs(y)
    if max(ax, ay) <= 0.20:
        return "inner"
    if ax >= 0.27 and ay >= 0.27:
        return "corner"
    return "edge"


@lru_cache(maxsize=8192)
def _footprint_cached(family, size, aspect):
    obj = {"family": family, "size": size, "aspect": list(aspect), "mass": 0.1, "friction": 1.0,
           "rgba": [0.5, 0.5, 0.5, 1.0]}
    body, assets = object_xml(obj, (0.0, 0.0), 0.0, 0.0)
    m = mujoco.MjModel.from_xml_string(f"<mujoco><asset>{assets}</asset><worldbody>{body}</worldbody></mujoco>")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    b = m.body("object").id
    centre = d.xpos[b]
    r = 0.0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b:
            r = max(r, float(np.linalg.norm(d.geom_xpos[g][:2] - centre[:2]) + m.geom_rbound[g]))
    return r


def footprint_radius(obj):
    """Radius of a circle around the body origin that contains the object's footprint (conservative)."""
    return _footprint_cached(obj["family"], round(float(obj["size"]), 6), tuple(round(float(a), 6)
                                                                                for a in obj["aspect"]))


def max_xy(obj, margin=0.02):
    return TABLE_HALF - footprint_radius(obj) - margin


def sample_uniform_xy(rng, obj, margin=0.02):
    lim = max(0.0, max_xy(obj, margin))
    return rng.uniform(-lim, lim, 2)


def random_start(rng):
    xy = rng.uniform(-START_XY, START_XY, 2)
    return (float(xy[0]), float(xy[1]), float(rng.uniform(*START_Z)), float(rng.uniform(-np.pi / 2, np.pi / 2)))


def nearest_yaw(target, current=0.0, limit=YAW_LIMIT):
    """Equivalent of ``target`` modulo pi closest to ``current`` within [-limit, limit] (the claw is symmetric)."""
    cands = target + np.pi * np.arange(-3, 4)
    cands = cands[np.abs(cands) <= limit]
    return float(cands[np.argmin(np.abs(cands - current))]) if len(cands) else float(np.clip(target, -limit, limit))


# ----------------------------------------------------------------------------------------------- episode lists
def grid_episodes(families=TRAIN_FAMILIES, base=SEED_TEST):
    """The fixed test grid: 5 x 5 positions x 4 object yaws = 100 episodes; families in a Latin-square pattern.
    Returns dicts with seed, family, xy, yaw, zone (the object itself comes from ``episode_object``)."""
    eps = []
    for i, x in enumerate(GRID):
        for j, y in enumerate(GRID):
            for k, deg in enumerate(GRID_YAWS_DEG):
                idx = len(eps)
                fam = families[(i + 2 * j + 3 * k) % len(families)]
                eps.append({"seed": base + idx, "family": fam, "xy": (x, y), "yaw": float(np.radians(deg)),
                            "yaw_bin": deg, "zone": zone_of(x, y), "start": HOME_START})
    return eps


def _zone_point(rng, zone, lim):
    for _ in range(1000):
        x, y = rng.uniform(-lim, lim, 2)
        if zone_of(x, y) == zone:
            return float(x), float(y)
    raise RuntimeError(zone)


def validation_episodes(families=TRAIN_FAMILIES, base=SEED_VAL):
    """36 episodes: every family x 3 zones x 2 yaw halves, random positions inside the zone, HOME start."""
    eps = []
    for f, fam in enumerate(families):
        for z, zone in enumerate(ZONES):
            for h in range(2):
                seed = base + 1000 * f + 10 * z + h
                rng = np.random.default_rng(seed)
                obj = episode_object({"seed": seed, "family": fam})
                lim = max(0.2, max_xy(obj))
                x, y = _zone_point(rng, zone, lim)
                yaw = float(rng.uniform(0, np.pi / 2) + h * np.pi / 2)
                eps.append({"seed": seed, "family": fam, "xy": (x, y), "yaw": yaw, "yaw_bin": int(np.degrees(yaw)),
                            "zone": zone, "start": HOME_START})
    return eps


def random_episodes(n, families, base, object_set="train", start="home"):
    """Uniform placements (E7, E9): object and placement from the episode seed; HOME or random start."""
    eps = []
    for k in range(n):
        seed = base + k
        fam = families[k % len(families)]
        rng = np.random.default_rng(seed + 7)
        obj = episode_object({"seed": seed, "family": fam, "object_set": object_set})
        x, y = sample_uniform_xy(rng, obj)
        yaw = float(rng.uniform(0, np.pi))
        st = HOME_START if start == "home" else random_start(rng)       # drawn last: same objects and placements
        eps.append({"seed": seed, "family": fam, "xy": (float(x), float(y)), "yaw": yaw, "zone": zone_of(x, y),
                    "start": st, "object_set": object_set})
    return eps


def episode_object(ep):
    """The object of an episode, from its seed only (identical across runs and policies)."""
    rng = np.random.default_rng(ep["seed"])
    if ep.get("object_set") == "test1":
        return sample_object(rng, ep["family"], size=float(rng.choice([0.03, 0.09])),
                             aspect_extreme=bool(rng.random() < 0.5))
    return sample_object(rng, ep["family"])


# ----------------------------------------------------------------------------------------------- curriculum
CURRICULUM_LEVELS = ((0.03, 0.3), (0.10, 0.6), (0.25, 1.0), (0.50, np.pi / 2))   # (start radius m, yaw error rad)


class ReachCurriculum:
    """Mixture curriculum: objects are always uniform over the table; at least ``p_final`` of the episodes start from
    the final distribution (HOME or a random pose); the others start within radius r of the object with a start yaw
    within +-e of the ideal grasp yaw. The level rises when the success rate of the last ``window`` curriculum
    episodes reaches ``threshold``, and at the latest every ``step_cap`` steps; level 4 = final distribution only."""

    def __init__(self, p_final=0.2, window=100, threshold=0.25, step_cap=60_000):
        self.p_final, self.window, self.threshold, self.step_cap = p_final, window, threshold, step_cap
        self.level = 0
        self.hist = deque(maxlen=window)
        self.last_kind = "final"

    def sample_start(self, rng, obj_xy, obj_top, ideal_yaw):
        if self.level >= len(CURRICULUM_LEVELS) or rng.random() < self.p_final:
            self.last_kind = "final"
            return HOME_START if rng.random() < 0.5 else random_start(rng)
        self.last_kind = "curriculum"
        r, e = CURRICULUM_LEVELS[self.level]
        ang, rad = rng.uniform(0, 2 * np.pi), r * np.sqrt(rng.random())
        xy = np.clip(np.asarray(obj_xy) + rad * np.array([np.cos(ang), np.sin(ang)]), -START_XY, START_XY)
        z = float(np.clip(obj_top + rng.uniform(0.04, 0.10 + 0.5 * r), max(0.06, obj_top + 0.03), START_Z[1]))
        yaw = float(np.clip(nearest_yaw(ideal_yaw) + rng.uniform(-e, e), -YAW_LIMIT, YAW_LIMIT))
        return (float(xy[0]), float(xy[1]), z, yaw)

    def update(self, step, success):
        if self.level >= len(CURRICULUM_LEVELS):
            return
        if self.last_kind == "curriculum":
            self.hist.append(bool(success))
        full = len(self.hist) == self.window and np.mean(self.hist) >= self.threshold
        if full or step >= self.step_cap * (self.level + 1):
            self.level += 1
            self.hist.clear()

    def state_dict(self):
        return {"level": self.level, "hist": list(self.hist), "last_kind": self.last_kind}

    def load_state_dict(self, s):
        self.level, self.last_kind = s["level"], s["last_kind"]
        self.hist = deque(s["hist"], maxlen=self.window)
