"""Neural networks shared by the agents."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim: int, out_dim: int, hidden=(256, 256)) -> nn.Sequential:
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class QNetwork(nn.Module):
    """Q(s, .) for discrete actions; optionally the dueling head V(s) + A(s, a) - mean_a A(s, a)."""

    def __init__(self, obs_dim, n_actions, hidden=(256, 256), dueling=False):
        super().__init__()
        self.dueling = dueling
        if dueling:
            self.trunk = mlp(obs_dim, hidden[-1], hidden[:-1])
            self.value = nn.Sequential(nn.ReLU(), nn.Linear(hidden[-1], hidden[-1]), nn.ReLU(), nn.Linear(hidden[-1], 1))
            self.adv = nn.Sequential(nn.ReLU(), nn.Linear(hidden[-1], hidden[-1]), nn.ReLU(),
                                     nn.Linear(hidden[-1], n_actions))
        else:
            self.net = mlp(obs_dim, n_actions, hidden)

    def forward(self, obs):
        if not self.dueling:
            return self.net(obs)
        h = self.trunk(obs)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


class Critic(nn.Module):
    """Q(s, a) for continuous actions: state and action are concatenated."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


class DeterministicActor(nn.Module):
    """mu(s) in [-1, 1]^act_dim (TD3)."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)

    def forward(self, obs):
        return torch.tanh(self.net(obs))


LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


class GaussianActor(nn.Module):
    """tanh-squashed diagonal Gaussian policy (SAC)."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.trunk = mlp(obs_dim, 2 * act_dim, hidden)
        self.act_dim = act_dim

    def forward(self, obs, deterministic=False, with_log_prob=True):
        mean, log_std = self.trunk(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        if deterministic:
            return torch.tanh(mean), None
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)          # reparameterization trick
        a = torch.tanh(u)
        if not with_log_prob:
            return a, None
        normal_logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * torch.log(torch.tensor(2 * torch.pi))).sum(-1)
        # change of variables for tanh, in the numerically stable form log(1 - tanh(u)^2) = 2 (log 2 - u - softplus(-2u))
        correction = (2.0 * (torch.log(torch.tensor(2.0)) - u - F.softplus(-2.0 * u))).sum(-1)
        return a, normal_logp - correction
