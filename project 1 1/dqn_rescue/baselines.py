from __future__ import annotations

from collections import deque

import numpy as np

from .env import ACTION_NAMES, MOVES, EnvConfig, decode_observation


class RandomPolicy:
    def __init__(self, n_actions: int, seed: int):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs) -> int:
        return int(self.rng.integers(self.n_actions))


def _bfs_path(walls, start, goal_fn, size):
    """Shortest path (list of cells, excluding start) to the first cell satisfying goal_fn."""
    prev = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur != start and goal_fn(cur):
            path = []
            while cur != start:
                path.append(cur)
                cur = prev[cur]
            return list(reversed(path))
        for dr, dc in MOVES.values():
            nb = (cur[0] + dr, cur[1] + dc)
            if 0 <= nb[0] < size and 0 <= nb[1] < size and not walls[nb] and nb not in prev:
                prev[nb] = cur
                queue.append(nb)
    return None


def _direction(src, dst):
    delta = (dst[0] - src[0], dst[1] - src[1])
    for a, d in MOVES.items():
        if d == delta:
            return a
    raise ValueError(f"non-adjacent step {src}->{dst}")


class RuleBasedPolicy:
    """Observation-only heuristic: rescue when adjacent, go to the nearest pending victim,
    and head to the charger when the battery would not cover the trip to the nearest victim
    plus the trip back to the charger. Recharges whenever at the charger below 50 percent."""

    def __init__(self, cfg: EnvConfig, margin: float = 10.0):
        self.cfg = cfg
        self.margin = margin

    def act(self, obs) -> int:
        size = self.cfg.size
        o = decode_observation(obs, size)
        walls, pos, pending, chargers = o["walls"], o["robot"], o["pending"], o["chargers"]
        battery = o["battery_frac"] * self.cfg.battery_max

        if not pending:
            return ACTION_NAMES.index("recharge") if pos in chargers else self._to_charger(walls, pos, chargers)

        adjacent = [v for v in pending if abs(v[0] - pos[0]) + abs(v[1] - pos[1]) <= 1]
        if adjacent and battery >= self.cfg.rescue_cost:
            return 4

        pending_set = set(pending)
        victim_path = _bfs_path(walls, pos, lambda c: c in pending_set, size)
        if victim_path is None:
            return self._to_charger(walls, pos, chargers) if pos not in chargers else 5

        dist_to_victim = len(victim_path)
        charger_from_victim = min((abs(c[0] - victim_path[-1][0]) + abs(c[1] - victim_path[-1][1])) for c in chargers)
        need = (dist_to_victim + charger_from_victim) * self.cfg.move_cost + self.cfg.rescue_cost
        if battery < need + self.margin:
            if pos in chargers:
                return 5
            return self._to_charger(walls, pos, chargers)
        return _direction(pos, victim_path[0])

    def _to_charger(self, walls, pos, chargers):
        charger_set = set(chargers)
        path = _bfs_path(walls, pos, lambda c: c in charger_set, self.cfg.size)
        if path is None:
            return 0
        return _direction(pos, path[0])
