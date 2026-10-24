"""Non-learning baselines: a uniform random dog and a hand-designed shepherd (after Strombom et al. 2014).

The heuristic reads only the agent's observation (centroid, spread, straggler, pen, wolf), so it competes
with the learned policies on equal information.
"""
from __future__ import annotations

import numpy as np

from .env import CONT_HIGH, CONT_LOW, DIRECTIONS, N_DISCRETE_ACTIONS


class RandomPolicy:
    def __init__(self, discrete: bool, seed: int = 0):
        self.discrete = discrete
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs):
        if self.discrete:
            return int(self.rng.integers(N_DISCRETE_ACTIONS))
        return self.rng.uniform(CONT_LOW, CONT_HIGH).astype(np.float32)


class HeuristicShepherd:
    """Collect the farthest straggler when the flock is loose; otherwise drive the flock from behind.

    Parameters are in field units. As in Strombom et al., the flock counts as loose when the farthest sheep is
    more than ``collect_coef * sqrt(n_free) + collect_margin`` from the centroid; ``n_free`` is estimated from the
    observed fraction of penned sheep and the flock size the dog is told.
    """

    def __init__(self, discrete: bool, n_sheep: int, width: float = 50.0, pen_depth: float = 6.0,
                 pen_half_height: float = 6.0, collect_coef: float = 1.5, collect_margin: float = 3.0,
                 drive_offset: float = 4.0, collect_offset: float = 2.5, avoid_margin: float = 3.0):
        self.discrete = discrete
        self.n_sheep = n_sheep
        self.W = width
        self.pen_depth = pen_depth
        self.pen_half_height = pen_half_height
        self.collect_coef = collect_coef
        self.collect_margin = collect_margin
        self.drive_offset = drive_offset
        self.collect_offset = collect_offset
        self.avoid_margin = avoid_margin

    def desired_velocity(self, obs):
        W = self.W
        dog = (obs[0:2] + 1.0) / 2.0 * W
        centroid = dog + obs[4:6] * W
        spread = float(obs[6]) * 10.0
        straggler = dog + obs[7:9] * W
        pen = dog + obs[9:11] * W
        # drive toward the pen entrance first; aim inside only once the flock is in front of the opening
        entrance = pen - np.array([self.pen_depth / 2 + 3.0, 0.0])
        in_front = abs(centroid[1] - pen[1]) < self.pen_half_height - 1.0 and centroid[0] > entrance[0] - 6.0
        goal = pen if in_front else entrance
        to_pen = goal - centroid
        to_pen /= max(np.linalg.norm(to_pen), 1e-6)

        if obs[14] > 0.5:  # wolf present: chase it off when it threatens the flock
            wolf = dog + obs[12:14] * W
            if np.linalg.norm(wolf - centroid) < spread + 10.0:
                return self._toward(dog, wolf, centroid, spread, avoid=False), 0.0

        n_free = max(1.0, self.n_sheep * (1.0 - float(obs[11])))
        loose = np.linalg.norm(straggler - centroid) > self.collect_coef * np.sqrt(n_free) + self.collect_margin
        if loose:
            away = straggler - centroid
            away /= max(np.linalg.norm(away), 1e-6)
            target = straggler + away * self.collect_offset
        else:
            target = centroid - to_pen * (spread + self.drive_offset)
        return self._toward(dog, target, centroid, spread, avoid=True), 0.0

    def _toward(self, dog, target, centroid, spread, avoid):
        # the pen sits on the right edge: to cross from above it to below it (or back), walk around its front
        pen_x0 = self.W - self.pen_depth
        y0, y1 = self.W / 2 - self.pen_half_height, self.W / 2 + self.pen_half_height
        if dog[0] > pen_x0 - 2.0 and target[0] > pen_x0 - 2.0 and min(dog[1], target[1]) < y1 and max(dog[1], target[1]) > y0:
            if not (y0 < dog[1] < y1 and y0 < target[1] < y1):
                target = np.array([pen_x0 - 3.0, dog[1]])
        v = target - dog
        dist = np.linalg.norm(v)
        v = v / max(dist, 1e-6)
        if avoid:  # walk around the flock instead of through it
            radius = spread + self.avoid_margin
            d_c = dog - centroid
            dc = np.linalg.norm(d_c)
            if dc < radius:
                v = v + 1.5 * (1.0 - dc / radius) * d_c / max(dc, 1e-6)
                v /= max(np.linalg.norm(v), 1e-6)
        speed = 1.0 if dist > 1.0 else dist
        return v * speed

    def __call__(self, obs):
        v, bark = self.desired_velocity(np.asarray(obs, dtype=np.float64))
        if self.discrete:
            if np.linalg.norm(v) < 0.2:
                return int(np.argmax(DIRECTIONS @ v)) if np.linalg.norm(v) > 0 else 0
            return int(np.argmax(DIRECTIONS @ v))
        return np.array([v[0], v[1], bark], dtype=np.float32)
