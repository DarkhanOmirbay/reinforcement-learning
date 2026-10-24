"""DQN (with Double, Dueling and PER switches), TD3 (with ablation switches) and SAC (fixed or learned alpha).

Common interface used by the training loop:
  act(obs, explore)       -> stored action (int for DQN, normalized vector in [-1, 1]^3 for TD3/SAC)
  random_action()         -> stored action for warm-up
  to_env(stored_action)   -> action passed to env.step
  store(...), update()    -> replay and one gradient step; update returns a dict of diagnostics
  on_step(t, total)       -> schedules (epsilon, PER beta)
  q_value(obs)            -> critic's value of the greedy/deterministic action (overestimation diagnostics)
  save(path), load(path)
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .env import CONT_HIGH, CONT_LOW, N_DISCRETE_ACTIONS, OBS_DIM
from .networks import Critic, DeterministicActor, GaussianActor, QNetwork
from .replay import PrioritizedReplayBuffer, ReplayBuffer

ACT_DIM = 3


def _t(x):
    return torch.as_tensor(x, dtype=torch.float32)


def soft_update(target, online, tau):
    with torch.no_grad():
        for tp, p in zip(target.parameters(), online.parameters()):
            tp.mul_(1.0 - tau).add_(p, alpha=tau)


def norm_to_env(a):
    """[-1, 1]^3 -> env bounds (velocity in [-1, 1]^2, bark in [0, 1])."""
    return CONT_LOW + (np.asarray(a) + 1.0) / 2.0 * (CONT_HIGH - CONT_LOW)


# ====================================================================================================== DQN
@dataclass
class DQNConfig:
    double: bool = True
    dueling: bool = True
    per: bool = True
    lr: float = 1e-4
    gamma: float = 0.99
    batch_size: int = 128
    buffer_size: int = 200_000
    target_update_every: int = 1000
    hidden: tuple = (256, 256)
    grad_clip: float = 10.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_fraction: float = 0.3
    per_alpha: float = 0.6
    per_beta_start: float = 0.4


class DQNAgent:
    discrete = True

    def __init__(self, cfg: DQNConfig, seed: int):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.q = QNetwork(OBS_DIM, N_DISCRETE_ACTIONS, cfg.hidden, cfg.dueling)
        self.q_targ = copy.deepcopy(self.q).requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        Buf = PrioritizedReplayBuffer if cfg.per else ReplayBuffer
        kw = {"alpha": cfg.per_alpha} if cfg.per else {}
        self.buffer = Buf(cfg.buffer_size, OBS_DIM, (), np.int64, seed + 1, **kw)
        self.rng = np.random.default_rng(seed + 2)
        self.epsilon = cfg.eps_start
        self.n_updates = 0

    def on_step(self, t, total):
        frac = min(1.0, t / max(1, self.cfg.eps_decay_fraction * total))
        self.epsilon = self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)
        if self.cfg.per:
            self.buffer.beta = self.cfg.per_beta_start + (1.0 - self.cfg.per_beta_start) * min(1.0, t / total)

    def random_action(self):
        return int(self.rng.integers(N_DISCRETE_ACTIONS))

    @torch.no_grad()
    def act(self, obs, explore=False):
        if explore and self.rng.random() < self.epsilon:
            return self.random_action()
        return int(self.q(_t(obs)[None]).argmax(1).item())

    def to_env(self, a):
        return int(a)

    @torch.no_grad()
    def q_value(self, obs):
        return float(self.q(_t(obs)[None]).max(1).values.item())

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.add(obs, action, reward, next_obs, done)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size)
        obs, nobs = _t(b["obs"]), _t(b["next_obs"])
        act = torch.as_tensor(b["action"], dtype=torch.int64)
        rew, done, w = _t(b["reward"]), _t(b["done"]), _t(b["weights"])
        q_taken = self.q(obs).gather(1, act[:, None]).squeeze(1)
        with torch.no_grad():
            if c.double:   # select with the online network, evaluate with the target network
                a_next = self.q(nobs).argmax(1, keepdim=True)
                q_next = self.q_targ(nobs).gather(1, a_next).squeeze(1)
            else:
                q_next = self.q_targ(nobs).max(1).values
            y = rew + c.gamma * (1.0 - done) * q_next
        td = y - q_taken
        loss = (w * F.smooth_l1_loss(q_taken, y, reduction="none")).mean()
        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.opt.step()
        self.buffer.update_priorities(b["idx"], td.detach().numpy())
        self.n_updates += 1
        if self.n_updates % c.target_update_every == 0:
            self.q_targ.load_state_dict(self.q.state_dict())
        return {"loss": float(loss.item()), "q_mean": float(q_taken.mean().item())}

    def state(self):
        return {"q": self.q.state_dict()}

    def load_state(self, s):
        self.q.load_state_dict(s["q"])


# ====================================================================================================== TD3
@dataclass
class TD3Config:
    twin: bool = True               # clipped double-Q (two critics, min in the target)
    policy_delay: int = 2           # 1 = no delayed updates
    target_noise: float = 0.2       # 0 = no target policy smoothing
    noise_clip: float = 0.5
    explore_noise: float = 0.1
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 200_000
    hidden: tuple = (256, 256)


class TD3Agent:
    discrete = False

    def __init__(self, cfg: TD3Config, seed: int):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.actor = DeterministicActor(OBS_DIM, ACT_DIM, cfg.hidden)
        self.actor_targ = copy.deepcopy(self.actor).requires_grad_(False)
        n_critics = 2 if cfg.twin else 1
        self.critics = torch.nn.ModuleList([Critic(OBS_DIM, ACT_DIM, cfg.hidden) for _ in range(n_critics)])
        self.critics_targ = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(cfg.buffer_size, OBS_DIM, (ACT_DIM,), np.float32, seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.n_updates = 0
        self._last_actor_loss = float("nan")

    def on_step(self, t, total):
        pass

    def random_action(self):
        return self.rng.uniform(-1.0, 1.0, ACT_DIM).astype(np.float32)

    @torch.no_grad()
    def act(self, obs, explore=False):
        a = self.actor(_t(obs)[None])[0].numpy()
        if explore:
            a = np.clip(a + self.rng.normal(0.0, self.cfg.explore_noise, ACT_DIM), -1.0, 1.0)
        return a.astype(np.float32)

    def to_env(self, a):
        return norm_to_env(a)

    @torch.no_grad()
    def q_value(self, obs):
        o = _t(obs)[None]
        return float(self.critics[0](o, self.actor(o)).item())

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.add(obs, action, reward, next_obs, done)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size)
        obs, act, nobs = _t(b["obs"]), _t(b["action"]), _t(b["next_obs"])
        rew, done = _t(b["reward"]), _t(b["done"])
        with torch.no_grad():
            a_next = self.actor_targ(nobs)
            if c.target_noise > 0:   # target policy smoothing
                noise = (torch.randn_like(a_next) * c.target_noise).clamp(-c.noise_clip, c.noise_clip)
                a_next = (a_next + noise).clamp(-1.0, 1.0)
            q_next = torch.stack([q(nobs, a_next) for q in self.critics_targ]).min(0).values
            y = rew + c.gamma * (1.0 - done) * q_next
        qs = [q(obs, act) for q in self.critics]
        critic_loss = sum(F.mse_loss(q, y) for q in qs)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()
        self.n_updates += 1
        if self.n_updates % c.policy_delay == 0:   # delayed actor and target updates
            actor_loss = -self.critics[0](obs, self.actor(obs)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            self._last_actor_loss = float(actor_loss.item())
            soft_update(self.actor_targ, self.actor, c.tau)
            soft_update(self.critics_targ, self.critics, c.tau)
        return {"critic_loss": float(critic_loss.item()), "actor_loss": self._last_actor_loss,
                "q_mean": float(qs[0].mean().item())}

    def state(self):
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict()}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critics.load_state_dict(s["critics"])


# ====================================================================================================== SAC
@dataclass
class SACConfig:
    auto_alpha: bool = True
    alpha: float = 0.2              # initial (auto) or fixed value
    target_entropy: float = -float(ACT_DIM)
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 200_000
    hidden: tuple = (256, 256)


class SACAgent:
    discrete = False

    def __init__(self, cfg: SACConfig, seed: int):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.actor = GaussianActor(OBS_DIM, ACT_DIM, cfg.hidden)
        self.critics = torch.nn.ModuleList([Critic(OBS_DIM, ACT_DIM, cfg.hidden) for _ in range(2)])
        self.critics_targ = copy.deepcopy(self.critics).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critics.parameters(), lr=cfg.lr)
        self.log_alpha = torch.tensor(np.log(cfg.alpha), dtype=torch.float32, requires_grad=cfg.auto_alpha)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr) if cfg.auto_alpha else None
        self.buffer = ReplayBuffer(cfg.buffer_size, OBS_DIM, (ACT_DIM,), np.float32, seed + 1)
        self.rng = np.random.default_rng(seed + 2)

    @property
    def alpha(self):
        return float(self.log_alpha.exp().item())

    def on_step(self, t, total):
        pass

    def random_action(self):
        return self.rng.uniform(-1.0, 1.0, ACT_DIM).astype(np.float32)

    @torch.no_grad()
    def act(self, obs, explore=False):
        a, _ = self.actor(_t(obs)[None], deterministic=not explore, with_log_prob=False)
        return a[0].numpy().astype(np.float32)

    def to_env(self, a):
        return norm_to_env(a)

    @torch.no_grad()
    def q_value(self, obs):
        o = _t(obs)[None]
        a, _ = self.actor(o, deterministic=True)
        return float(torch.min(self.critics[0](o, a), self.critics[1](o, a)).item())

    @torch.no_grad()
    def entropy(self, obs):
        """Single-sample estimate of the policy entropy -log pi(a|s) at a state."""
        _, logp = self.actor(_t(obs)[None])
        return float(-logp.item())

    def store(self, obs, action, reward, next_obs, done):
        self.buffer.add(obs, action, reward, next_obs, done)

    def update(self):
        c = self.cfg
        b = self.buffer.sample(c.batch_size)
        obs, act, nobs = _t(b["obs"]), _t(b["action"]), _t(b["next_obs"])
        rew, done = _t(b["reward"]), _t(b["done"])
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a_next, logp_next = self.actor(nobs)     # fresh sample from the current policy
            q_next = torch.min(*[q(nobs, a_next) for q in self.critics_targ])
            y = rew + c.gamma * (1.0 - done) * (q_next - alpha * logp_next)
        qs = [q(obs, act) for q in self.critics]
        critic_loss = sum(0.5 * F.mse_loss(q, y) for q in qs)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        a_new, logp = self.actor(obs)
        q_new = torch.min(*[q(obs, a_new) for q in self.critics])
        actor_loss = (alpha * logp - q_new).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        if c.auto_alpha:
            alpha_loss = -(self.log_alpha * (logp.detach() + c.target_entropy)).mean()
            self.alpha_opt.zero_grad()
            alpha_loss.backward()
            self.alpha_opt.step()
        soft_update(self.critics_targ, self.critics, c.tau)
        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(actor_loss.item()),
                "q_mean": float(qs[0].mean().item()), "entropy": float(-logp.mean().item()), "alpha": self.alpha}

    def state(self):
        return {"actor": self.actor.state_dict(), "critics": self.critics.state_dict(),
                "log_alpha": float(self.log_alpha.item())}

    def load_state(self, s):
        self.actor.load_state_dict(s["actor"])
        self.critics.load_state_dict(s["critics"])
        with torch.no_grad():
            self.log_alpha.fill_(s["log_alpha"])


# ====================================================================================================== factory
AGENTS = {"dqn": (DQNAgent, DQNConfig), "td3": (TD3Agent, TD3Config), "sac": (SACAgent, SACConfig)}


def make_agent(kind: str, params: dict, seed: int):
    cls, cfg_cls = AGENTS[kind]
    params = {k: (tuple(v) if k == "hidden" else v) for k, v in (params or {}).items()}
    return cls(cfg_cls(**params), seed)


def save_agent(agent, kind, params, path):
    torch.save({"kind": kind, "params": params, "state": agent.state()}, path)


def load_agent(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)   # our own checkpoints
    agent = make_agent(ckpt["kind"], ckpt["params"], seed=0)
    agent.load_state(ckpt["state"])
    return agent, ckpt["kind"]
