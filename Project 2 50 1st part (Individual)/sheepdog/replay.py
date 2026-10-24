"""Replay buffers: uniform, and proportional prioritized replay (Schaul et al. 2016) on a sum-tree."""
from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Circular buffer of (obs, action, reward, next_obs, done). ``done`` marks true terminal states only."""

    def __init__(self, capacity: int, obs_dim: int, action_shape: tuple, action_dtype, seed: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros((capacity, *action_shape), dtype=action_dtype)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.ptr = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done):
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i] = obs, action, reward
        self.next_obs[i], self.done[i] = next_obs, float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    def _batch(self, idx):
        return {"obs": self.obs[idx], "action": self.action[idx], "reward": self.reward[idx],
                "next_obs": self.next_obs[idx], "done": self.done[idx]}

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        batch = self._batch(idx)
        batch["weights"] = np.ones(batch_size, dtype=np.float32)
        batch["idx"] = idx
        return batch

    def update_priorities(self, idx, td_errors):  # uniform replay ignores priorities
        pass


class SumTree:
    """Binary tree whose internal nodes store the sum of their children's priorities.

    Leaves live at positions [cap, 2*cap) of a flat array; node k has children 2k and 2k+1. Sampling and
    updating both cost O(log capacity) and are vectorized over the batch.
    """

    def __init__(self, capacity: int):
        self.cap = 1 << int(np.ceil(np.log2(max(capacity, 2))))
        self.tree = np.zeros(2 * self.cap, dtype=np.float64)
        self.depth = int(np.log2(self.cap))

    @property
    def total(self):
        return self.tree[1]

    def update(self, leaf_idx, priorities):
        node = np.asarray(leaf_idx) + self.cap
        self.tree[node] = priorities
        node = np.unique(node // 2)
        while node[0] >= 1:
            self.tree[node] = self.tree[2 * node] + self.tree[2 * node + 1]
            if node[0] == 1:
                break
            node = np.unique(node // 2)

    def find(self, values):
        """For each value in [0, total), the leaf whose cumulative-priority interval contains it."""
        node = np.ones(len(values), dtype=np.int64)
        values = np.asarray(values, dtype=np.float64).copy()
        for _ in range(self.depth):
            left = 2 * node
            go_right = values >= self.tree[left]
            values = np.where(go_right, values - self.tree[left], values)
            node = np.where(go_right, left + 1, left)
        return node - self.cap

    def leaf(self, leaf_idx):
        return self.tree[np.asarray(leaf_idx) + self.cap]


class PrioritizedReplayBuffer(ReplayBuffer):
    """Proportional PER: P(i) = p_i^alpha / sum_k p_k^alpha with p_i = |delta_i| + eps.

    Importance-sampling weights w_i = (N * P(i))^(-beta) / max_j w_j correct the bias of non-uniform sampling;
    beta is annealed to 1 by the caller. New transitions get the current maximum priority.
    """

    def __init__(self, capacity, obs_dim, action_shape, action_dtype, seed, alpha=0.6, eps=1e-3):
        super().__init__(capacity, obs_dim, action_shape, action_dtype, seed)
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.eps = eps
        self.max_priority = 1.0
        self.beta = 0.4

    def add(self, obs, action, reward, next_obs, done):
        i = super().add(obs, action, reward, next_obs, done)
        self.tree.update(np.array([i]), np.array([self.max_priority ** self.alpha]))
        return i

    def sample(self, batch_size: int):
        total = self.tree.total
        # stratified sampling: one value from each of batch_size equal segments of [0, total)
        bounds = np.linspace(0.0, total, batch_size + 1)
        values = self.rng.uniform(bounds[:-1], bounds[1:])
        idx = np.clip(self.tree.find(values), 0, self.size - 1)
        p = self.tree.leaf(idx) / total
        weights = (self.size * np.maximum(p, 1e-12)) ** (-self.beta)
        weights /= weights.max()
        batch = self._batch(idx)
        batch["weights"] = weights.astype(np.float32)
        batch["idx"] = idx
        return batch

    def update_priorities(self, idx, td_errors):
        pr = np.abs(td_errors) + self.eps
        self.max_priority = max(self.max_priority, float(pr.max()))
        self.tree.update(idx, pr ** self.alpha)
