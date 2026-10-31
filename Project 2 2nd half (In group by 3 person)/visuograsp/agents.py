"""SAC and TD3 for VisuoGrasp, ported from our Part 1 (SheepDog) implementations with arbitrary observation and action
sizes (16 finger deltas at level A, 19 at level B, or 2 to 5 synergy coordinates).

Interface used by the training loop: act(obs, explore), random_action(), store(...), update() -> diagnostics,
state()/load_state(). Actions live in [-1, 1]^act_dim and go to env.step unchanged.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(in_dim, out_dim, hidden=(256, 256)):
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1)).squeeze(-1)


class GaussianActor(nn.Module):
    """tanh-squashed diagonal Gaussian policy (SAC)."""

    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.trunk = mlp(obs_dim, 2 * act_dim, hidden)

    def forward(self, obs, deterministic=False, with_log_prob=True):
        mean, log_std = self.trunk(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        if deterministic:
            return torch.tanh(mean), None
        std = log_std.exp()
        u = mean + std * torch.randn_like(mean)
        a = torch.tanh(u)
        if not with_log_prob:
            return a, None
        normal_logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        correction = (2.0 * (np.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1)
        return a, normal_logp - correction


class DeterministicActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp(obs_dim, act_dim, hidden)

    def forward(self, obs):
        return torch.tanh(self.net(obs))


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim, seed):
        self.obs = np.zeros((capacity, obs_dim), np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), np.float32)
        self.action = np.zeros((capacity, act_dim), np.float32)
        self.reward = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done):
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i], self.next_obs[i], self.done[i] = obs, action, reward, next_obs, done
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, n)
        return {k: torch.as_tensor(getattr(self, k)[idx]) for k in ("obs", "action", "reward", "next_obs", "done")}


def soft_update(target, online, tau):
    with torch.no_grad():
        for tp, p in zip(target.parameters(), online.parameters()):
            tp.mul_(1.0 - tau).add_(p, alpha=tau)


@dataclass
class AgentConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 1_000_000
    hidden: tuple = (256, 256)
    # SAC
    auto_alpha: bool = True
    alpha: float = 0.2
    # TD3
    policy_delay: int = 2
    target_noise: float = 0.2
    noise_clip: float = 0.5
    explore_noise: float = 0.1
    reward_scale: float = 1.0       # rewards are multiplied by this before storage (SAC/TD3)


class SACAgent:
    def __init__(self, obs_dim, act_dim, cfg: AgentConfig | None = None, seed=0):
        torch.manual_seed(seed)
        self.cfg = c = cfg or AgentConfig()
        self.act_dim = act_dim
        self.actor = GaussianActor(obs_dim, act_dim, c.hidden)
        self.critics = nn.ModuleList([Critic(obs_dim, act_dim, c.hidden) for _ in range(2)])
        self.critics_targ = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=c.lr)
        self.log_alpha = torch.tensor(np.log(c.alpha), dtype=torch.float32, requires_grad=c.auto_alpha)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c.lr) if c.auto_alpha else None
        self.target_entropy = -float(act_dim)
        self.buffer = ReplayBuffer(c.buffer_size, obs_dim, act_dim, seed + 1)
        self.rng = np.random.default_rng(seed + 2)

    def random_action(self):
        return self.rng.uniform(-1.0, 1.0, self.act_dim).astype(np.float32)

    @torch.no_grad()
    def act(self, obs, explore=False):
        a, _ = self.actor(torch.as_tensor(obs, dtype=torch.float32)[None], deterministic=not explore,
                          with_log_prob=False)
        return a[0].numpy()

    def store(self, obs, act, rew, nobs, done):
        self.buffer.add(obs, act, rew * self.cfg.reward_scale, nobs, done)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a_next, logp_next = self.actor(b["next_obs"])
            q_next = torch.min(*[q(b["next_obs"], a_next) for q in self.critics_targ])
            y = b["reward"] + c.gamma * (1.0 - b["done"]) * (q_next - alpha * logp_next)
        qs = [q(b["obs"], b["action"]) for q in self.critics]
        critic_loss = sum(0.5 * F.mse_loss(q, y) for q in qs)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        a_new, logp = self.actor(b["obs"])
        actor_loss = (alpha * logp - torch.min(*[q(b["obs"], a_new) for q in self.critics])).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        if c.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
        soft_update(self.critics_targ, self.critics, c.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": actor_loss.item(), "q_mean": qs[0].mean().item(),
                "entropy": -logp.mean().item(), "alpha": self.log_alpha.exp().item()}

    def state(self):
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict(),
                "log_alpha": self.log_alpha.item()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critics.load_state_dict(s["critics"])
        with torch.no_grad():
            self.log_alpha.fill_(s["log_alpha"])


class TD3Agent:
    def __init__(self, obs_dim, act_dim, cfg: AgentConfig | None = None, seed=0):
        torch.manual_seed(seed)
        self.cfg = c = cfg or AgentConfig()
        self.act_dim = act_dim
        self.actor = DeterministicActor(obs_dim, act_dim, c.hidden)
        self.actor_targ = copy.deepcopy(self.actor).requires_grad_(False)
        self.critics = nn.ModuleList([Critic(obs_dim, act_dim, c.hidden) for _ in range(2)])
        self.critics_targ = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=c.lr)
        self.buffer = ReplayBuffer(c.buffer_size, obs_dim, act_dim, seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.n_updates, self._actor_loss = 0, float("nan")

    def random_action(self):
        return self.rng.uniform(-1.0, 1.0, self.act_dim).astype(np.float32)

    @torch.no_grad()
    def act(self, obs, explore=False):
        a = self.actor(torch.as_tensor(obs, dtype=torch.float32)[None])[0].numpy()
        if explore:
            a = np.clip(a + self.rng.normal(0.0, self.cfg.explore_noise, self.act_dim), -1.0, 1.0)
        return a.astype(np.float32)

    def store(self, obs, act, rew, nobs, done):
        self.buffer.add(obs, act, rew * self.cfg.reward_scale, nobs, done)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size)
        with torch.no_grad():
            a_next = self.actor_targ(b["next_obs"])
            noise = (torch.randn_like(a_next) * c.target_noise).clamp(-c.noise_clip, c.noise_clip)
            a_next = (a_next + noise).clamp(-1.0, 1.0)
            q_next = torch.min(*[q(b["next_obs"], a_next) for q in self.critics_targ])
            y = b["reward"] + c.gamma * (1.0 - b["done"]) * q_next
        qs = [q(b["obs"], b["action"]) for q in self.critics]
        critic_loss = sum(F.mse_loss(q, y) for q in qs)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        if self.n_updates % c.policy_delay == 0:
            actor_loss = -self.critics[0](b["obs"], self.actor(b["obs"])).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._actor_loss = actor_loss.item()
            soft_update(self.actor_targ, self.actor, c.tau)
            soft_update(self.critics_targ, self.critics, c.tau)
        return {"critic_loss": critic_loss.item(), "actor_loss": self._actor_loss, "q_mean": qs[0].mean().item()}

    def state(self):
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critics.load_state_dict(s["critics"])


class RunningNorm:
    """Running mean and variance of observations (PPO input normalization)."""

    def __init__(self, dim, clip=10.0):
        self.mean, self.var, self.count, self.clip = np.zeros(dim), np.ones(dim), 1e-4, clip

    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0), len(x)
        delta, tot = b_mean - self.mean, self.count + n
        self.mean = self.mean + delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -self.clip, self.clip).astype(np.float32)


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    minibatch: int = 256
    n_steps: int = 512               # per environment and update
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    init_log_std: float = -0.5
    hidden: tuple = (256, 256)


class PPOAgent:
    """PPO with a clipped surrogate, GAE, a state-independent Gaussian policy and observation normalization. Actions
    are sampled unbounded and clipped by the environment; log-probabilities use the unclipped sample."""

    def __init__(self, obs_dim, act_dim, cfg: PPOConfig | None = None, seed=0):
        torch.manual_seed(seed)
        self.cfg = c = cfg or PPOConfig()
        self.act_dim = act_dim
        self.pi = mlp(obs_dim, act_dim, c.hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), c.init_log_std))
        self.v = mlp(obs_dim, 1, c.hidden)
        self.opt = torch.optim.Adam([*self.pi.parameters(), self.log_std, *self.v.parameters()], lr=c.lr)
        self.norm = RunningNorm(obs_dim)
        self.rng = np.random.default_rng(seed + 2)

    @torch.no_grad()
    def act(self, obs, explore=False):
        o = torch.as_tensor(self.norm(np.asarray(obs)), dtype=torch.float32)
        mean = self.pi(o)
        if not explore:
            return np.clip(mean.numpy(), -1.0, 1.0)
        return (mean + self.log_std.exp() * torch.randn_like(mean)).numpy()

    @torch.no_grad()
    def evaluate(self, obs_n, act):
        o = torch.as_tensor(obs_n)
        dist = torch.distributions.Normal(self.pi(o), self.log_std.exp())
        return dist.log_prob(torch.as_tensor(act)).sum(-1).numpy(), self.v(o).squeeze(-1).numpy()

    @torch.no_grad()
    def value(self, obs_n):
        return self.v(torch.as_tensor(obs_n)).squeeze(-1).numpy()

    def update(self, batch):
        c = self.cfg
        obs, act = torch.as_tensor(batch["obs"]), torch.as_tensor(batch["act"])
        old_logp, adv, ret = (torch.as_tensor(batch[k], dtype=torch.float32) for k in ("logp", "adv", "ret"))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(obs)
        stats = []
        for _ in range(c.epochs):
            for idx in np.array_split(self.rng.permutation(n), max(1, n // c.minibatch)):
                dist = torch.distributions.Normal(self.pi(obs[idx]), self.log_std.exp())
                logp = dist.log_prob(act[idx]).sum(-1)
                ratio = (logp - old_logp[idx]).exp()
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - c.clip, 1 + c.clip) * adv[idx]).mean()
                vloss = 0.5 * (self.v(obs[idx]).squeeze(-1) - ret[idx]).pow(2).mean()
                ent = dist.entropy().sum(-1).mean()
                loss = pg + c.vf_coef * vloss - c.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*self.pi.parameters(), self.log_std, *self.v.parameters()], c.max_grad_norm)
                self.opt.step()
                stats.append((pg.item(), vloss.item(), ent.item(), ((ratio - 1).abs() > c.clip).float().mean().item()))
        pg, vl, en, cf = np.mean(stats, axis=0)
        return {"policy_loss": pg, "value_loss": vl, "entropy": en, "clip_frac": cf,
                "std": self.log_std.detach().exp().mean().item()}

    def state(self):
        return {"pi": self.pi.state_dict(), "v": self.v.state_dict(), "log_std": self.log_std.detach().clone(),
                "norm": (self.norm.mean, self.norm.var, self.norm.count)}

    def load_state(self, s):
        self.pi.load_state_dict(s["pi"])
        self.v.load_state_dict(s["v"])
        with torch.no_grad():
            self.log_std.copy_(s["log_std"])
        self.norm.mean, self.norm.var, self.norm.count = s["norm"]


AGENTS = {"sac": SACAgent, "td3": TD3Agent}


def make_agent(kind, obs_dim, act_dim, params=None, seed=0):
    params = {k: (tuple(v) if k == "hidden" else v) for k, v in (params or {}).items()}
    if kind == "ppo":
        return PPOAgent(obs_dim, act_dim, PPOConfig(**params), seed)
    return AGENTS[kind](obs_dim, act_dim, AgentConfig(**params), seed)
