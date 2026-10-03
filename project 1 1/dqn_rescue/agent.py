from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=(128, 128)):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, n_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.rng = rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)  # true termination only, never truncation
        self.size = 0
        self.ptr = 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.ptr
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.action[i] = action
        self.reward[i] = reward
        self.done[i] = float(done)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return (self.obs[idx], self.action[idx], self.reward[idx], self.next_obs[idx], self.done[idx])


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    warmup_steps: int = 1_000
    target_update_every: int = 500
    use_target_network: bool = True
    grad_clip: float = 10.0
    hidden: tuple = (128, 128)


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, cfg: DQNConfig, seed: int):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.q_net = QNetwork(obs_dim, n_actions, cfg.hidden)
        if cfg.use_target_network:
            self.target_net = copy.deepcopy(self.q_net)
            self.target_net.requires_grad_(False)
        else:
            self.target_net = self.q_net  # ablation: bootstrap from the online network itself
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, obs_dim, np.random.default_rng(seed + 1))
        self.rng = np.random.default_rng(seed + 2)
        self.learn_steps = 0

    def act(self, obs, epsilon: float) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy(obs)

    @torch.no_grad()
    def greedy(self, obs) -> int:
        q = self.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(torch.argmax(q, dim=1).item())

    def store(self, obs, action, reward, next_obs, terminated):
        self.buffer.add(obs, action, reward, next_obs, terminated)

    def ready(self, total_env_steps: int) -> bool:
        return total_env_steps >= self.cfg.warmup_steps and self.buffer.size >= self.cfg.batch_size

    def learn(self) -> float:
        obs, action, reward, next_obs, done = self.buffer.sample(self.cfg.batch_size)
        obs = torch.as_tensor(obs)
        next_obs = torch.as_tensor(next_obs)
        action = torch.as_tensor(action).unsqueeze(1)
        reward = torch.as_tensor(reward)
        done = torch.as_tensor(done)

        q_taken = self.q_net(obs).gather(1, action).squeeze(1)
        with torch.no_grad():
            next_max = self.target_net(next_obs).max(dim=1).values
            target = reward + self.cfg.gamma * (1.0 - done) * next_max
        loss = nn.functional.smooth_l1_loss(q_taken, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.learn_steps += 1
        return float(loss.item())

    def maybe_sync_target(self, total_env_steps: int):
        if not self.cfg.use_target_network:
            return
        if total_env_steps % self.cfg.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def save(self, path):
        torch.save({"q_net": self.q_net.state_dict(), "obs_dim": int(self.obs_dim),
                    "n_actions": int(self.n_actions), "hidden": [int(h) for h in self.cfg.hidden]}, path)

    @staticmethod
    def load_policy(path) -> QNetwork:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)  # our own checkpoints
        net = QNetwork(ckpt["obs_dim"], ckpt["n_actions"], tuple(ckpt["hidden"]))
        net.load_state_dict(ckpt["q_net"])
        net.eval()
        return net
