"""SheepDog environment, written from scratch (no Gymnasium).

A dog (the agent) herds a flock of boids-style sheep into a pen on the right edge of a 2D field.
The same simulator accepts two action interfaces:

* discrete (DQN): an integer in 0..8 -- eight compass directions at full speed, or 8 = stop and bark;
* continuous (TD3, SAC): a 3-vector -- velocity command (vx, vy) in [-1, 1]^2 and bark intensity in [0, 1].

API (Gymnasium-like): ``obs, info = env.reset(seed)`` and
``obs, reward, terminated, truncated, info = env.step(action)``. ``terminated`` is a true end of the task
(no free sheep left); ``truncated`` is the external step limit. Each agent step applies the action for
``frame_skip`` simulation ticks (default 2): 500 decisions = the brief's 1000 simulation steps.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

FREE, PENNED, LOST = 0, 1, 2
_ANGLES = np.arange(8) * np.pi / 4  # E, NE, N, NW, W, SW, S, SE
DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)], axis=1)
N_DISCRETE_ACTIONS = 9
BARK_ACTION = 8
CONT_LOW = np.array([-1.0, -1.0, 0.0], dtype=np.float32)
CONT_HIGH = np.array([1.0, 1.0, 1.0], dtype=np.float32)
OBS_DIM = 15


@dataclass(frozen=True)
class EnvConfig:
    # scenario
    n_sheep: int = 20
    n_sheep_range: tuple | None = None  # E3: draw the flock size per episode from [lo, hi] (overrides n_sheep)
    n_obstacles: int = 3
    wolf: bool = False
    obs_noise: float = 0.0            # std of Gaussian noise added to the (normalized) observation
    sheep_speed_jitter: float = 0.0   # per-sheep top speed multiplier drawn from U(1-j, 1+j)
    layout_pool: tuple = (0, 50)      # obstacle layouts are drawn from these layout ids (E3 uses unseen ids)
    reward: str = "shaped"            # "shaped" (brief's design) or "sparse" (event rewards only)
    frame_skip: int = 2               # simulation ticks per agent decision (control at half the physics rate)
    max_steps: int = 500              # agent decisions per episode = 1000 simulation ticks
    # geometry
    width: float = 50.0
    height: float = 50.0
    pen_depth: float = 6.0
    pen_half_height: float = 6.0
    # dog
    dog_speed: float = 1.2
    # sheep (boids)
    sheep_speed: float = 0.9
    fear_radius: float = 10.0
    bark_radius_gain: float = 0.6     # fear radius multiplier at full bark: 1 + gain
    bark_force_gain: float = 0.5      # flight strength multiplier at full bark: 1 + gain
    n_neighbours: int = 6             # cohesion and alignment use the k nearest sheep
    separation_radius: float = 1.5
    w_flee: float = 1.0
    w_coh_calm: float = 0.02
    w_coh_alarm: float = 0.9          # scared sheep bunch together (selfish-herd effect)
    w_sep: float = 0.6
    w_ali: float = 0.1
    damping: float = 0.8
    noise: float = 0.05
    # wolf (level 3)
    wolf_speed: float = 0.95           # a bit faster than a fleeing sheep: stragglers can be caught
    wolf_flee_speed: float = 1.0
    wolf_catch_radius: float = 0.8
    wolf_sheep_fear_radius: float = 8.0
    wolf_dog_fear_radius: float = 10.0
    # reward (brief's initial design)
    r_pen: float = 10.0
    r_shaping: float = 0.1
    r_step: float = 0.01
    r_spread: float = 0.02
    spread_coef: float = 1.5          # spread threshold = spread_coef * sqrt(n_free) + spread_offset
    spread_offset: float = 2.0
    r_lost: float = 5.0
    r_bark: float = 0.02
    r_done: float = 50.0


LEVELS = {
    1: EnvConfig(n_sheep=5, n_obstacles=0),
    2: EnvConfig(n_sheep=20, n_obstacles=3),
    3: EnvConfig(n_sheep=40, n_obstacles=3, wolf=True, obs_noise=0.05),
}


def make_config(level: int = 2, **overrides) -> EnvConfig:
    return replace(LEVELS[level], **overrides)


def _unit(v, eps=1e-8):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


def obstacle_layout(cfg: EnvConfig, layout_id: int) -> np.ndarray:
    """Circles (cx, cy, r) for a layout id; the same id always gives the same layout."""
    rng = np.random.default_rng(1_000_003 * (layout_id + 1))
    pen_y = cfg.height / 2
    circles = []
    attempts = 0
    while len(circles) < cfg.n_obstacles and attempts < 1000:
        attempts += 1
        r = rng.uniform(2.5, 4.5)
        c = np.array([rng.uniform(12.0, cfg.width - 12.0), rng.uniform(5.0 + r, cfg.height - 5.0 - r)])
        if c[0] > cfg.width - 16.0 and abs(c[1] - pen_y) < cfg.pen_half_height + 6.0:
            continue  # keep the pen entrance clear
        if any(np.hypot(*(c - o[:2])) < r + o[2] + 4.0 for o in circles):
            continue
        circles.append(np.array([c[0], c[1], r]))
    return np.array(circles).reshape(-1, 3)


class SheepDogEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        c = self.cfg
        self.pen_x0 = c.width - c.pen_depth
        self.pen_y0 = c.height / 2 - c.pen_half_height
        self.pen_y1 = c.height / 2 + c.pen_half_height
        self.pen_center = np.array([c.width - c.pen_depth / 2, c.height / 2])
        self.obs_dim = OBS_DIM
        self.n_actions = N_DISCRETE_ACTIONS
        self.action_low, self.action_high = CONT_LOW.copy(), CONT_HIGH.copy()
        self.rng = np.random.default_rng(0)

    # ------------------------------------------------------------------ geometry helpers
    def _in_pen(self, p):
        return (p[..., 0] >= self.pen_x0) & (p[..., 1] >= self.pen_y0) & (p[..., 1] <= self.pen_y1)

    def _push_out_of_obstacles(self, p):
        for cx, cy, r in self.obstacles:
            d = p - np.array([cx, cy])
            dist = np.linalg.norm(d, axis=-1)
            inside = dist < r + 0.3
            if np.any(inside):
                p[inside] = np.array([cx, cy]) + _unit(d[inside]) * (r + 0.3)
        return p

    def _clamp_field(self, p):
        p[..., 0] = np.clip(p[..., 0], 0.5, self.cfg.width - 0.5)
        p[..., 1] = np.clip(p[..., 1], 0.5, self.cfg.height - 0.5)
        return p

    def _free_spot(self, lo, hi, margin=1.0):
        for _ in range(1000):
            p = self.rng.uniform(lo, hi)
            if self._in_pen(p[None])[0]:
                continue
            if all(np.hypot(*(p - o[:2])) > o[2] + margin for o in self.obstacles):
                return p
        raise RuntimeError("no free spot")

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c = self.cfg
        lo, hi = c.layout_pool
        self.layout_id = int(self.rng.integers(lo, hi))
        self.obstacles = obstacle_layout(c, self.layout_id)

        n = c.n_sheep if c.n_sheep_range is None else int(self.rng.integers(c.n_sheep_range[0], c.n_sheep_range[1] + 1))
        self.n_sheep = n
        center = self._free_spot(np.array([10.0, 10.0]), np.array([30.0, c.height - 10.0]), margin=4.0)
        spread = self.rng.uniform(0.8, 1.4) * np.sqrt(n)
        pos = center + self.rng.normal(0.0, spread, size=(n, 2))
        self.pos = self._push_out_of_obstacles(self._clamp_field(pos))
        self.pos[:, 0] = np.minimum(self.pos[:, 0], self.pen_x0 - 2.0)
        self.vel = np.zeros((n, 2))
        self.status = np.full(n, FREE)
        self.top_speed = c.sheep_speed * self.rng.uniform(1 - c.sheep_speed_jitter, 1 + c.sheep_speed_jitter, size=n)

        self.dog = self._free_spot(np.array([2.0, 2.0]), np.array([self.pen_x0 - 4.0, c.height - 2.0]))
        self.dog_vel = np.zeros(2)
        self.bark = 0.0
        if c.wolf:
            side = self.rng.integers(3)  # left, bottom or top edge
            t = self.rng.uniform(5.0, c.height - 5.0)
            self.wolf_pos = np.array([[1.0, t], [t * 0.6, 1.0], [t * 0.6, c.height - 1.0]][side])
        else:
            self.wolf_pos = None
        self.t = 0
        self.ticks = 0
        self.n_penned_total = 0
        self.n_lost_total = 0
        self.prev_dist = self._pen_distances()
        return self._observe(), self._info()

    # ------------------------------------------------------------------ dynamics
    def _decode(self, action):
        a = np.asarray(action)
        if a.ndim == 0:  # discrete
            k = int(a)
            if k == BARK_ACTION:
                return np.zeros(2), 1.0
            return DIRECTIONS[k] * self.cfg.dog_speed, 0.0
        a = np.clip(a.astype(np.float64), CONT_LOW, CONT_HIGH)
        v = a[:2]
        norm = np.linalg.norm(v)
        if norm > 1.0:
            v = v / norm
        return v * self.cfg.dog_speed, float(a[2])

    def _move_dog(self, vel):
        new = self._clamp_field((self.dog + vel)[None].copy())
        new = self._push_out_of_obstacles(new)[0]
        if self._in_pen(new[None])[0]:  # the dog may not enter the pen: slide along the fence instead
            slide_x = np.array([new[0], self.dog[1]])
            slide_y = np.array([self.dog[0], new[1]])
            if not self._in_pen(slide_x[None])[0]:
                new = slide_x
            elif not self._in_pen(slide_y[None])[0]:
                new = slide_y
            else:
                new = self.dog.copy()
        self.dog_vel = new - self.dog
        self.dog = new

    def _move_wolf(self):
        c = self.cfg
        free = np.flatnonzero(self.status == FREE)
        to_dog = self.wolf_pos - self.dog
        d_dog = np.linalg.norm(to_dog)
        if d_dog < c.wolf_dog_fear_radius:
            step = _unit(to_dog) * c.wolf_flee_speed
        elif len(free):
            d = np.linalg.norm(self.pos[free] - self.wolf_pos, axis=1)
            target = self.pos[free[np.argmin(d)]]
            step = _unit(target - self.wolf_pos) * c.wolf_speed
        else:
            step = np.zeros(2)
        new = self._clamp_field((self.wolf_pos + step)[None].copy())
        new = self._push_out_of_obstacles(new)[0]
        if not self._in_pen(new[None])[0]:
            self.wolf_pos = new

    def _move_sheep(self):
        c = self.cfg
        idx = np.flatnonzero(self.status == FREE)
        if len(idx) == 0:
            return
        X, V = self.pos[idx], self.vel[idx]
        m = len(idx)

        diff = X[:, None, :] - X[None, :, :]                       # x_i - x_j
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        # neighbours: the k nearest sheep, so even a straggler knows where its group is
        k = min(c.n_neighbours, m - 1)
        nbr = np.zeros((m, m), dtype=bool)
        if k > 0:
            nearest = np.argpartition(dist, k - 1, axis=1)[:, :k]
            np.put_along_axis(nbr, nearest, True, axis=1)
        cnt = nbr.sum(1, keepdims=True)
        has = cnt > 0
        mean_pos = (nbr[..., None] * X[None]).sum(1) / np.maximum(cnt, 1)
        mean_vel = (nbr[..., None] * V[None]).sum(1) / np.maximum(cnt, 1)
        coh = np.where(has, _unit(mean_pos - X), 0.0)
        ali = np.where(has, mean_vel - V, 0.0)
        close = dist < c.separation_radius
        sep = (close[..., None] * diff / np.maximum(dist, 0.3)[..., None] ** 2).sum(1)

        # flight from the dog: fear radius and strength grow with bark intensity
        to_dog = X - self.dog
        d_dog = np.linalg.norm(to_dog, axis=1, keepdims=True)
        radius = c.fear_radius * (1.0 + c.bark_radius_gain * self.bark)
        fear = np.clip(1.0 - d_dog / radius, 0.0, 1.0)
        flee = _unit(to_dog) * fear * (1.0 + c.bark_force_gain * self.bark)
        if self.wolf_pos is not None:
            to_wolf = X - self.wolf_pos
            d_w = np.linalg.norm(to_wolf, axis=1, keepdims=True)
            fear_w = np.clip(1.0 - d_w / c.wolf_sheep_fear_radius, 0.0, 1.0)
            flee = flee + _unit(to_wolf) * fear_w
            fear = np.maximum(fear, fear_w)

        # soft repulsion from walls and obstacles
        rep = np.zeros_like(X)
        for k, lim in ((0, c.width), (1, c.height)):
            rep[:, k] += np.clip(1.0 - X[:, k] / 3.0, 0, 1) * 0.5
            rep[:, k] -= np.clip(1.0 - (lim - X[:, k]) / 3.0, 0, 1) * 0.5
        # fences (outside face only): keep sheep from sitting on them
        beside_pen = (X[:, 0] >= self.pen_x0 - 0.5) & ~self._in_pen(X)
        for fy, sign in ((self.pen_y1, 1.0), (self.pen_y0, -1.0)):
            gap = sign * (X[:, 1] - fy)                              # > 0 on the outside face
            near = beside_pen & (gap > 0) & (gap < 2.0)
            rep[near, 1] += sign * (1.0 - gap[near] / 2.0) * 0.5
        for cx, cy, r in self.obstacles:
            d = X - np.array([cx, cy])
            dn = np.linalg.norm(d, axis=1, keepdims=True)
            rep += _unit(d) * np.clip(1.0 - (dn - r) / 1.5, 0, 1) * 0.5

        w_coh = c.w_coh_calm + c.w_coh_alarm * fear
        acc = (c.w_flee * flee + w_coh * coh + c.w_sep * sep + c.w_ali * ali + rep
               + c.noise * self.rng.normal(size=(m, 2)))
        V = c.damping * V + acc
        speed = np.linalg.norm(V, axis=1, keepdims=True)
        top = self.top_speed[idx][:, None]
        V = np.where(speed > top, V / np.maximum(speed, 1e-8) * top, V)
        new = self._clamp_field(X + V)
        new = self._push_out_of_obstacles(new)

        # pen fences: a sheep may enter the pen only through the open left side
        entering = self._in_pen(new) & ~self._in_pen(X)
        through_fence = entering & (X[:, 0] >= self.pen_x0)
        new[through_fence, 1] = X[through_fence, 1]
        self.vel[idx] = new - X
        self.pos[idx] = new

    def _pen_distances(self):
        d = np.linalg.norm(self.pos - self.pen_center, axis=1)
        d[self.status == PENNED] = 0.0
        return d

    def step(self, action):
        """Apply the action for ``frame_skip`` simulation ticks; rewards are summed over the ticks."""
        c = self.cfg
        vel, self.bark = self._decode(action)
        reward, terminated = 0.0, False
        for _ in range(c.frame_skip):
            r, terminated = self._tick(vel)
            reward += r
            if terminated:
                break
        self.t += 1
        truncated = (not terminated) and self.t >= c.max_steps
        return self._observe(), float(reward), bool(terminated), bool(truncated), self._info()

    def _tick(self, vel):
        c = self.cfg
        self._move_dog(vel)
        if self.wolf_pos is not None:
            self._move_wolf()
        self._move_sheep()
        self.ticks += 1

        free = self.status == FREE
        newly_penned = free & self._in_pen(self.pos) & (self.pos[:, 0] >= self.pen_x0 + 0.5)
        self.status[newly_penned] = PENNED
        self.vel[newly_penned] = 0.0
        n_pen = int(newly_penned.sum())
        n_lost = 0
        if self.wolf_pos is not None:
            free = self.status == FREE
            caught = free & (np.linalg.norm(self.pos - self.wolf_pos, axis=1) < c.wolf_catch_radius)
            caught_idx = np.flatnonzero(caught)[:1]  # at most one sheep per tick
            self.status[caught_idx] = LOST
            n_lost = len(caught_idx)
        self.n_penned_total += n_pen
        self.n_lost_total += n_lost

        n_free = int((self.status == FREE).sum())
        terminated = n_free == 0
        all_penned = terminated and self.n_penned_total > 0

        dist = self._pen_distances()
        kept = self.status != LOST                       # same sheep set at both ticks
        reward = c.r_pen * n_pen - c.r_lost * n_lost + (c.r_done if all_penned else 0.0)
        if c.reward == "shaped":
            mean_prev = self.prev_dist[kept].mean() if kept.any() else 0.0
            mean_now = dist[kept].mean() if kept.any() else 0.0
            reward += c.r_shaping * (mean_prev - mean_now) - c.r_step - c.r_bark * self.bark
            if n_free > 1 and self._spread() > c.spread_coef * np.sqrt(n_free) + c.spread_offset:
                reward -= c.r_spread
        self.prev_dist = dist
        return reward, terminated

    # ------------------------------------------------------------------ observation
    def _spread(self):
        X = self.pos[self.status == FREE]
        if len(X) == 0:
            return 0.0
        return float(np.linalg.norm(X - X.mean(0), axis=1).mean())

    def flock_stats(self):
        X = self.pos[self.status == FREE]
        if len(X) == 0:
            return None, 0.0, None
        centroid = X.mean(0)
        d = np.linalg.norm(X - centroid, axis=1)
        return centroid, float(d.mean()), X[np.argmax(d)]

    def _observe(self):
        c = self.cfg
        centroid, spread, straggler = self.flock_stats()
        W = c.width
        o = np.zeros(OBS_DIM, dtype=np.float32)
        o[0:2] = self.dog / W * 2.0 - 1.0
        o[2:4] = self.dog_vel / c.dog_speed
        if centroid is not None:
            o[4:6] = (centroid - self.dog) / W
            o[6] = min(spread / 10.0, 3.0)
            o[7:9] = (straggler - self.dog) / W
        o[9:11] = (self.pen_center - self.dog) / W
        o[11] = self.n_penned_total / self.n_sheep
        if self.wolf_pos is not None:
            o[12:14] = (self.wolf_pos - self.dog) / W
            o[14] = 1.0
        if c.obs_noise > 0:
            o[:14] += self.rng.normal(0.0, c.obs_noise, size=14).astype(np.float32)
        return o

    def _info(self):
        n = self.n_sheep
        n_free = int((self.status == FREE).sum())
        return {"t": self.t, "ticks": self.ticks, "n_penned": self.n_penned_total, "n_lost": self.n_lost_total, "n_free": n_free,
                "frac_penned": self.n_penned_total / n,
                "success": n_free == 0 and self.n_penned_total == n,
                "all_remaining_penned": n_free == 0 and self.n_penned_total > 0,
                "spread": self._spread(), "layout_id": self.layout_id}

    # ------------------------------------------------------------------ for rendering and baselines
    def snapshot(self):
        return {"dog": self.dog.copy(), "pos": self.pos.copy(), "status": self.status.copy(), "bark": self.bark,
                "wolf": None if self.wolf_pos is None else self.wolf_pos.copy(), "t": self.t}
