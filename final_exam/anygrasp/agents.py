"""Soft actor-critic with an asymmetric critic, a demonstration buffer and optional Q-filtered behaviour cloning
(ported from our Part 1 / Part 2 SAC; the actor and its tanh-Gaussian are unchanged).

* Asymmetric actor-critic: the critics see [actor observation, privileged simulator state]; the actor sees the
  observation only, so the deployed policy never uses privileged information (``priv_dim = 0``: a plain critic).
* Demonstrations live in their own buffer and supply a fixed share of every batch (SACfD-style), so 25k demo
  transitions are not washed out by 500k own transitions.
* Q-filtered behaviour cloning (Nair et al. 2018): on successful demo samples, pull the actor's mean action towards
  the demo action only where the critic rates the demo action higher than the policy's own.
* LayerNorm in the critic's hidden layers and critic gradient clipping (stability over 500k updates).
* Residual RL initialisation: the last actor layer is scaled down and the log-std bias lowered, so the initial
  residual is close to zero and the policy starts as the base controller.

Interface: act(obs, explore), store(...), store_demo(...), update(...) -> diagnostics, state()/load_state() (policy for
evaluation), full_state()/load_full_state() (everything, for resuming an interrupted run).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(in_dim, out_dim, hidden=(256, 256), layer_norm=False):
    layers, last = [], in_dim
    for h in hidden:
        layers += [nn.Linear(last, h)] + ([nn.LayerNorm(h)] if layer_norm else []) + [nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out_dim))
    return nn.Sequential(*layers)


class Critic(nn.Module):
    def __init__(self, in_dim, act_dim, hidden=(256, 256), layer_norm=True):
        super().__init__()
        self.net = mlp(in_dim + act_dim, 1, hidden, layer_norm)

    def forward(self, x, act):
        return self.net(torch.cat([x, act], dim=-1)).squeeze(-1)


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


class Buffer:
    """Transitions with the privileged state of both ends (float32 in memory, float16 in resume files)."""

    FIELDS = ("obs", "action", "reward", "next_obs", "done", "priv", "next_priv", "good")

    def __init__(self, capacity, obs_dim, act_dim, priv_dim, seed):
        self.capacity, self.size, self.ptr = int(capacity), 0, 0
        shapes = {"obs": obs_dim, "action": act_dim, "reward": None, "next_obs": obs_dim, "done": None,
                  "priv": priv_dim, "next_priv": priv_dim, "good": None}
        for k, s in shapes.items():
            setattr(self, k, np.zeros((self.capacity,) if s is None else (self.capacity, s), np.float32))
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done, priv, next_priv, good=0.0):
        i = self.ptr
        self.obs[i], self.action[i], self.reward[i], self.next_obs[i], self.done[i] = obs, action, reward, next_obs, done
        self.priv[i], self.next_priv[i], self.good[i] = priv, next_priv, good
        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        idx = self.rng.integers(0, self.size, n)
        return {k: torch.as_tensor(getattr(self, k)[idx]) for k in self.FIELDS}

    def state_dict(self):
        n = self.size
        out = {k: getattr(self, k)[:n].astype(np.float16) for k in self.FIELDS}
        out.update(size=n, ptr=self.ptr, rng=self.rng.bit_generator.state)
        return out

    def load_state_dict(self, s):
        n = s["size"]
        for k in self.FIELDS:
            getattr(self, k)[:n] = s[k].astype(np.float32)
        self.size, self.ptr = n, s["ptr"]
        self.rng.bit_generator.state = s["rng"]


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
    auto_alpha: bool = True
    alpha: float = 0.2
    reward_scale: float = 0.2        # rewards are multiplied by this before storage (Part 2 pilots: most stable)
    layer_norm: bool = True          # critic hidden layers
    grad_clip: float = 10.0          # critic gradient norm


class AsymSACAgent:
    def __init__(self, obs_dim, act_dim, priv_dim=0, cfg: AgentConfig | None = None, seed=0, buffer_size=None,
                 demo_size=0):
        torch.manual_seed(seed)
        self.cfg = c = cfg or AgentConfig()
        self.obs_dim, self.act_dim, self.priv_dim = obs_dim, act_dim, priv_dim
        self.actor = GaussianActor(obs_dim, act_dim, c.hidden)
        self.critics = nn.ModuleList([Critic(obs_dim + priv_dim, act_dim, c.hidden, c.layer_norm) for _ in range(2)])
        self.critics_targ = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=c.lr)
        self.log_alpha = torch.tensor(np.log(c.alpha), dtype=torch.float32, requires_grad=c.auto_alpha)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c.lr) if c.auto_alpha else None
        self.target_entropy = -float(act_dim)
        self.buffer = Buffer(buffer_size or c.buffer_size, obs_dim, act_dim, priv_dim, seed + 1)
        self.demo = Buffer(max(demo_size, 1), obs_dim, act_dim, priv_dim, seed + 3)
        self.rng = np.random.default_rng(seed + 2)
        self.updates = 0

    # ------------------------------------------------------------------ acting
    def random_action(self):
        return self.rng.uniform(-1.0, 1.0, self.act_dim).astype(np.float32)

    @torch.no_grad()
    def act(self, obs, explore=False):
        a, _ = self.actor(torch.as_tensor(obs, dtype=torch.float32)[None], deterministic=not explore,
                          with_log_prob=False)
        return a[0].numpy()

    def init_residual(self, scale=0.01, log_std_bias=-1.5):
        last = self.actor.trunk[-1]
        with torch.no_grad():
            last.weight.mul_(scale)
            last.bias.mul_(scale)
            last.bias[self.act_dim:] = log_std_bias

    # ------------------------------------------------------------------ storage
    def _p(self, priv):
        return np.zeros(0, np.float32) if self.priv_dim == 0 else priv

    def store(self, obs, act, rew, nobs, done, priv, npriv):
        self.buffer.add(obs, act, rew * self.cfg.reward_scale, nobs, done, self._p(priv), self._p(npriv))

    def store_demo(self, obs, act, rew, nobs, done, priv, npriv, good):
        self.demo.add(obs, act, rew * self.cfg.reward_scale, nobs, done, self._p(priv), self._p(npriv), float(good))

    # ------------------------------------------------------------------ learning
    def _x(self, b, nxt=False):
        o, p = (b["next_obs"], b["next_priv"]) if nxt else (b["obs"], b["priv"])
        return torch.cat([o, p], dim=-1) if self.priv_dim else o

    def update(self, demo_frac=0.0, bc_weight=0.0, train_actor=True):
        c = self.cfg
        n_demo = int(round(demo_frac * c.batch_size)) if self.demo.size > 0 else 0
        b = self.buffer.sample(c.batch_size - n_demo)
        if n_demo:
            d = self.demo.sample(n_demo)
            b = {k: torch.cat([b[k], d[k]]) for k in b}
        is_demo = torch.zeros(c.batch_size, dtype=torch.bool)
        if n_demo:
            is_demo[-n_demo:] = True
        alpha = self.log_alpha.exp().detach()
        x, xn = self._x(b), self._x(b, nxt=True)
        with torch.no_grad():
            a_next, logp_next = self.actor(b["next_obs"])
            q_next = torch.min(*[q(xn, a_next) for q in self.critics_targ])
            y = b["reward"] + c.gamma * (1.0 - b["done"]) * (q_next - alpha * logp_next)
        qs = [q(x, b["action"]) for q in self.critics]
        critic_loss = sum(0.5 * F.mse_loss(q, y) for q in qs)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.critics.parameters(), c.grad_clip)
        self.critic_opt.step()
        diag = {"critic_loss": critic_loss.item(), "q_mean": qs[0].mean().item(), "critic_grad": float(gn)}
        if train_actor:
            a_new, logp = self.actor(b["obs"])
            q_new = torch.min(*[q(x, a_new) for q in self.critics])
            actor_loss = (alpha * logp - q_new).mean()
            good = is_demo & (b["good"] > 0.5)
            if bc_weight > 0 and good.any():
                with torch.no_grad():
                    q_demo = torch.min(*[q(x[good], b["action"][good]) for q in self.critics])
                    keep = (q_demo > q_new[good].detach()).float()
                mean_a, _ = self.actor(b["obs"][good], deterministic=True)
                bc = (keep * ((mean_a - b["action"][good]) ** 2).sum(-1)).sum() / keep.sum().clamp(min=1.0)
                actor_loss = actor_loss + bc_weight * bc
                diag["bc_loss"], diag["bc_keep"] = bc.item(), keep.mean().item()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            if c.auto_alpha:
                alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
                self.alpha_opt.zero_grad()
                alpha_loss.backward()
                self.alpha_opt.step()
            diag.update(actor_loss=actor_loss.item(), entropy=-logp.mean().item())
        soft_update(self.critics_targ, self.critics, c.tau)
        self.updates += 1
        diag["alpha"] = self.log_alpha.exp().item()
        return diag

    # ------------------------------------------------------------------ checkpoints
    def state(self):
        """Policy checkpoint (evaluation): actor, critics and temperature."""
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict(),
                "log_alpha": self.log_alpha.item(), "dims": (self.obs_dim, self.act_dim, self.priv_dim)}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critics.load_state_dict(s["critics"])
        with torch.no_grad():
            self.log_alpha.fill_(s["log_alpha"])

    def full_state(self):
        """Everything needed to continue training exactly: networks, targets, optimisers, buffers, RNG."""
        s = {"policy": self.state(), "critics_targ": self.critics_targ.state_dict(),
             "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
             "buffer": self.buffer.state_dict(), "demo": self.demo.state_dict(), "rng": self.rng.bit_generator.state,
             "updates": self.updates, "torch_rng": torch.get_rng_state()}
        if self.alpha_opt is not None:
            s["alpha_opt"] = self.alpha_opt.state_dict()
        return s

    def load_full_state(self, s):
        self.load_state(s["policy"])
        self.critics_targ.load_state_dict(s["critics_targ"])
        self.actor_opt.load_state_dict(s["actor_opt"])
        self.critic_opt.load_state_dict(s["critic_opt"])
        if self.alpha_opt is not None and "alpha_opt" in s:
            self.alpha_opt.load_state_dict(s["alpha_opt"])
        self.buffer.load_state_dict(s["buffer"])
        self.demo.load_state_dict(s["demo"])
        self.rng.bit_generator.state = s["rng"]
        self.updates = s["updates"]
        torch.set_rng_state(s["torch_rng"])


def make_agent(obs_dim, act_dim, priv_dim=0, params=None, seed=0, buffer_size=None, demo_size=0):
    params = {k: (tuple(v) if k == "hidden" else v) for k, v in (params or {}).items()}
    return AsymSACAgent(obs_dim, act_dim, priv_dim, AgentConfig(**params), seed, buffer_size, demo_size)
