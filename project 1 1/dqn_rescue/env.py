from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

ACTION_NAMES = ["north", "south", "east", "west", "rescue", "recharge"]
MOVES = {0: (-1, 0), 1: (1, 0), 2: (0, 1), 3: (0, -1)}
N_CHANNELS = 6  # walls/debris, hazards/fire, victim pending, victim rescued, robot, charger
N_SCALARS = 4  # battery, steps remaining, rescued fraction, emergency active
WINDOW = 2  # egocentric window radius: a (2*WINDOW+1)^2 patch centred on the robot
N_COMPASS = 6  # nearest pending victim and nearest charger: (dx, dy, normalized BFS distance)
FIRE_INTERVAL = 5  # fire spreads every 5 steps after ignition
FIRE_MAX_CELLS = 12  # total fire cells cap per episode


@dataclass(frozen=True)
class EnvConfig:
    size: int = 12
    victims_min: int = 3
    victims_max: int = 5
    chargers_min: int = 1
    chargers_max: int = 2
    wall_density: float = 0.18
    hazard_density: float = 0.08
    battery_max: float = 100.0
    move_cost: float = 1.0
    rescue_cost: float = 2.0
    recharge_amount: float = 10.0
    max_steps: int = 200
    drop_battery_obs: bool = False
    reward_step: float = -1.0
    reward_rescue: float = 100.0
    reward_all_rescued: float = 50.0
    reward_hazard: float = -10.0
    reward_collision: float = -20.0
    reward_invalid: float = -5.0
    reward_battery_zero: float = -100.0


@dataclass
class MapSpec:
    walls: np.ndarray
    hazards: np.ndarray
    start: tuple
    chargers: list
    victims: list


def _neighbors(pos, size):
    r, c = pos
    for dr, dc in MOVES.values():
        nr, nc = r + dr, c + dc
        if 0 <= nr < size and 0 <= nc < size:
            yield (nr, nc)


def reachable(walls, start, targets, size):
    seen = {start}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        for nb in _neighbors(cur, size):
            if not walls[nb] and nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return all(t in seen for t in targets)


def generate_map(seed: int, cfg: EnvConfig = EnvConfig()) -> MapSpec:
    rng = np.random.default_rng(seed)
    size = cfg.size
    start = (0, 0)
    for _ in range(500):
        walls = rng.random((size, size)) < cfg.wall_density
        walls[start] = False
        hazards = (rng.random((size, size)) < cfg.hazard_density) & ~walls
        hazards[start] = False
        free = [(r, c) for r in range(size) for c in range(size)
                if not walls[r, c] and not hazards[r, c] and (r, c) != start]
        n_chargers = int(rng.integers(cfg.chargers_min, cfg.chargers_max + 1))
        n_victims = int(rng.integers(cfg.victims_min, cfg.victims_max + 1))
        picks = rng.choice(len(free), size=n_chargers + n_victims, replace=False)
        chosen = [free[i] for i in picks]
        chargers = chosen[:n_chargers]
        victims = chosen[n_chargers:]
        if reachable(walls, start, victims + chargers, size):
            return MapSpec(walls=walls, hazards=hazards, start=start,
                           chargers=chargers, victims=victims)
    raise RuntimeError(f"no solvable map found for seed {seed}")


class RescueRobotEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig = EnvConfig()):
        self.cfg = cfg
        s = cfg.size
        self.obs_dim = (N_CHANNELS * s * s + N_SCALARS
                        + N_CHANNELS * (2 * WINDOW + 1) ** 2 + N_COMPASS)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self._map = None
        self._emergency_cfg = None

    # ----- episode lifecycle -------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self._map = generate_map(options["map_seed"], self.cfg)
        self._emergency_cfg = options.get("emergency")
        m = self._map
        self.walls = m.walls.copy()
        self.hazards = m.hazards.copy()
        self.chargers = list(m.chargers)
        self.victims = list(m.victims)
        self.rescued = [False] * len(self.victims)
        self.pos = m.start
        self.battery = self.cfg.battery_max
        self.step_count = 0
        self.energy_used = 0.0
        self.drain_mult = 1.0
        self.hazard_contacts = 0
        self.collisions = 0
        self.invalid_actions = 0
        self.emergency_active = False
        self.emergency_fired = []
        self.fire_cells = set()
        self.trigger_step = None
        if self._emergency_cfg is not None:
            frac = self._emergency_cfg["trigger_frac"]
            self.trigger_step = int(round(frac * self.cfg.max_steps))
            self.emergency_types = list(self._emergency_cfg["types"])
            self._emergency_rng = np.random.default_rng(options["map_seed"] + 7919)
        else:
            self.emergency_types = []
        return self._obs(), self._info(success=False, battery_failure=False)

    def step(self, action):
        cfg = self.cfg
        reward = cfg.reward_step
        terminated = False
        collided = False
        invalid = False

        if self.trigger_step is not None and not self.emergency_active and self.step_count >= self.trigger_step:
            self._activate_emergency()

        if action in MOVES:
            dr, dc = MOVES[action]
            nxt = (self.pos[0] + dr, self.pos[1] + dc)
            blocked = not (0 <= nxt[0] < cfg.size and 0 <= nxt[1] < cfg.size) or self.walls[nxt]
            if blocked:
                reward += cfg.reward_collision
                collided = True
            else:
                self.pos = nxt
                cost = cfg.move_cost * self.drain_mult
                self.battery -= cost
                self.energy_used += cost
        elif action == 4:
            idx = self._rescuable_index()
            if idx is None:
                reward += cfg.reward_invalid
                invalid = True
            elif self.battery < cfg.rescue_cost:
                reward += cfg.reward_invalid
                invalid = True
            else:
                self.rescued[idx] = True
                self.battery -= cfg.rescue_cost
                self.energy_used += cfg.rescue_cost
                reward += cfg.reward_rescue
                if all(self.rescued):
                    reward += cfg.reward_all_rescued
                    terminated = True
        elif action == 5:
            if self.pos not in self.chargers:
                reward += cfg.reward_invalid
                invalid = True
            else:
                self.battery = min(cfg.battery_max, self.battery + cfg.recharge_amount)
        else:
            raise ValueError(f"unknown action {action}")

        if self.hazards[self.pos]:
            reward += cfg.reward_hazard
            self.hazard_contacts += 1

        if self.emergency_active and "fire" in self.emergency_types:
            self._spread_fire()

        self.step_count += 1
        self.collisions += int(collided)
        self.invalid_actions += int(invalid)

        battery_failure = False
        if not terminated and self.battery <= 0:
            reward += cfg.reward_battery_zero
            battery_failure = True
            terminated = True

        success = all(self.rescued)
        truncated = (not terminated) and self.step_count >= cfg.max_steps
        info = self._info(success=success, battery_failure=battery_failure)
        return self._obs(), float(reward), terminated, truncated, info

    # ----- emergency events ----------------------------------------------------
    def _activate_emergency(self):
        self.emergency_active = True
        for kind in self.emergency_types:
            if kind == "fire":
                self._ignite_fire()
                self.emergency_fired.append("fire")
            elif kind == "aftershock":
                self._add_aftershock_debris()
                self.emergency_fired.append("aftershock")
            elif kind == "drain":
                self.drain_mult = 2.0
                self.emergency_fired.append("drain")

    def _ignite_fire(self):
        cfg = self.cfg
        candidates = [(r, c) for r in range(cfg.size) for c in range(cfg.size)
                      if not self.walls[r, c] and not self.hazards[r, c]
                      and (r, c) not in self.chargers and (r, c) != self.pos]
        if not candidates:
            return
        idx = self._emergency_rng.integers(len(candidates))
        cell = candidates[int(idx)]
        self.hazards[cell] = True
        self.fire_cells.add(cell)

    def _spread_fire(self):
        if self.step_count % FIRE_INTERVAL != 0 or len(self.fire_cells) >= FIRE_MAX_CELLS:
            return
        new_cells = set()
        for (r, c) in sorted(self.fire_cells):
            for nb in _neighbors((r, c), self.cfg.size):
                if self.walls[nb] or self.hazards[nb] or nb in self.chargers:
                    continue
                if (nb[0] + nb[1] + self.step_count // FIRE_INTERVAL) % 2 == 0:
                    new_cells.add(nb)
        for cell in sorted(new_cells)[: FIRE_MAX_CELLS - len(self.fire_cells)]:
            self.hazards[cell] = True
            self.fire_cells.add(cell)

    def _add_aftershock_debris(self, n_cells=3):
        cfg = self.cfg
        candidates = [(r, c) for r in range(cfg.size) for c in range(cfg.size)
                      if not self.walls[r, c] and not self.hazards[r, c]
                      and (r, c) not in self.chargers and (r, c) not in self.victims
                      and (r, c) != self.pos]
        self._emergency_rng.shuffle(candidates)
        added = 0
        for cell in candidates:
            if added >= n_cells:
                break
            self.walls[cell] = True
            if self._solvable_from_here():
                added += 1
            else:
                self.walls[cell] = False

    def _solvable_from_here(self):
        targets = [v for v, done in zip(self.victims, self.rescued) if not done] + list(self.chargers)
        return reachable(self.walls, self.pos, targets, self.cfg.size)

    # ----- helpers -------------------------------------------------------------
    def _rescuable_index(self):
        for i, (v, done) in enumerate(zip(self.victims, self.rescued)):
            if done:
                continue
            if v == self.pos or (abs(v[0] - self.pos[0]) + abs(v[1] - self.pos[1])) == 1:
                return i
        return None

    def _obs(self):
        cfg = self.cfg
        s = cfg.size
        ch = np.zeros((N_CHANNELS, s, s), dtype=np.float32)
        ch[0] = self.walls
        ch[1] = self.hazards
        for (v, done) in zip(self.victims, self.rescued):
            if done:
                ch[3][v] = 1.0
            else:
                ch[2][v] = 1.0
        ch[4][self.pos] = 1.0
        for c in self.chargers:
            ch[5][c] = 1.0
        battery_frac = 0.0 if cfg.drop_battery_obs else self.battery / cfg.battery_max
        scalars = np.array([
            battery_frac,
            1.0 - self.step_count / cfg.max_steps,
            sum(self.rescued) / max(1, len(self.victims)),
            1.0 if self.emergency_active else 0.0,
        ], dtype=np.float32)
        window = self._egocentric_window(ch)
        compass = self._compass()
        return np.concatenate([ch.reshape(-1), scalars, window, compass]).astype(np.float32)

    def _egocentric_window(self, ch):
        pad = WINDOW
        padded = np.zeros((N_CHANNELS, self.cfg.size + 2 * pad, self.cfg.size + 2 * pad), dtype=np.float32)
        padded[0] = 1.0  # outside the grid counts as wall
        padded[:, pad:-pad, pad:-pad] = ch
        r, c = self.pos
        patch = padded[:, r:r + 2 * pad + 1, c:c + 2 * pad + 1]
        return patch.reshape(-1)

    def _distances_from_robot(self):
        size = self.cfg.size
        dist = np.full((size, size), -1, dtype=np.int64)
        dist[self.pos] = 0
        queue = deque([self.pos])
        while queue:
            cur = queue.popleft()
            for nb in _neighbors(cur, size):
                if not self.walls[nb] and dist[nb] < 0:
                    dist[nb] = dist[cur] + 1
                    queue.append(nb)
        return dist

    def _compass(self):
        size = self.cfg.size
        dist = self._distances_from_robot()
        out = np.zeros(N_COMPASS, dtype=np.float32)
        for i, targets in enumerate([
            [v for v, done in zip(self.victims, self.rescued) if not done],
            list(self.chargers),
        ]):
            reachable_targets = [t for t in targets if dist[t] >= 0]
            if not targets or not reachable_targets:
                out[i * 3 + 2] = 1.0
                continue
            best = min(reachable_targets, key=lambda t: dist[t])
            dr, dc = best[0] - self.pos[0], best[1] - self.pos[1]
            out[i * 3 + 0] = dr / size
            out[i * 3 + 1] = dc / size
            out[i * 3 + 2] = min(dist[best], 100) / 100.0
        return out

    def _info(self, success, battery_failure):
        return {
            "success": success,
            "battery_failure": battery_failure,
            "victims_total": len(self.victims),
            "victims_rescued": int(sum(self.rescued)),
            "energy_used": float(self.energy_used),
            "hazard_contacts": self.hazard_contacts,
            "collisions": self.collisions,
            "invalid_actions": self.invalid_actions,
            "steps": self.step_count,
            "emergency_active": self.emergency_active,
            "emergency_fired": list(self.emergency_fired),
        }

    def snapshot(self):
        return {
            "walls": self.walls.copy(),
            "hazards": self.hazards.copy(),
            "victims": list(self.victims),
            "rescued": list(self.rescued),
            "chargers": list(self.chargers),
            "pos": self.pos,
            "battery": self.battery,
            "emergency_active": self.emergency_active,
            "step": self.step_count,
        }


def decode_observation(obs, size):
    """Recover the grid channels from a flat observation, for observation-only baselines."""
    grid = obs[: N_CHANNELS * size * size].reshape(N_CHANNELS, size, size)
    walls = grid[0] > 0.5
    hazards = grid[1] > 0.5
    pending = [tuple(int(x) for x in p) for p in np.argwhere(grid[2] > 0.5)]
    chargers = [tuple(int(x) for x in p) for p in np.argwhere(grid[5] > 0.5)]
    robot = tuple(int(x) for x in np.argwhere(grid[4] > 0.5)[0])
    scalars = obs[N_CHANNELS * size * size:]
    return {"walls": walls, "hazards": hazards, "pending": pending, "chargers": chargers,
            "robot": robot, "battery_frac": float(scalars[0])}
