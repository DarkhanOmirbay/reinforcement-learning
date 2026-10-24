import numpy as np
import pytest
import torch

from sheepdog.agents import make_agent, norm_to_env, save_agent, load_agent
from sheepdog.env import OBS_DIM
from sheepdog.networks import GaussianActor, QNetwork
from sheepdog.replay import PrioritizedReplayBuffer, SumTree


def test_sum_tree_totals_and_lookup():
    tree = SumTree(8)
    tree.update(np.arange(5), np.array([1.0, 2.0, 3.0, 4.0, 0.0]))
    assert tree.total == pytest.approx(10.0)
    # cumulative intervals: [0,1) -> 0, [1,3) -> 1, [3,6) -> 2, [6,10) -> 3
    np.testing.assert_array_equal(tree.find(np.array([0.5, 1.0, 2.9, 3.0, 9.99])), [0, 1, 1, 2, 3])
    tree.update(np.array([1]), np.array([0.0]))
    assert tree.total == pytest.approx(8.0)


def test_prioritized_sampling_follows_priorities():
    buf = PrioritizedReplayBuffer(16, OBS_DIM, (), np.int64, seed=0, alpha=1.0, eps=0.0)
    for i in range(4):
        buf.add(np.zeros(OBS_DIM), i, 0.0, np.zeros(OBS_DIM), False)
    buf.update_priorities(np.arange(4), np.array([1.0, 1.0, 1.0, 7.0]))
    counts = np.bincount(np.concatenate([buf.sample(32)["idx"] for _ in range(300)]), minlength=4)
    assert counts[3] / counts.sum() == pytest.approx(0.7, abs=0.05)
    w = buf.sample(32)["weights"]
    assert w.max() == pytest.approx(1.0) and np.all(w > 0)


def test_dueling_head_has_zero_mean_advantage():
    net = QNetwork(OBS_DIM, 9, (32, 32), dueling=True)
    obs = torch.randn(5, OBS_DIM)
    q = net(obs)
    h = net.trunk(obs)
    np.testing.assert_allclose(q.mean(1).detach(), net.value(h).squeeze(1).detach(), atol=1e-5)


def test_tanh_gaussian_log_prob_matches_numerical_density():
    torch.manual_seed(0)
    actor = GaussianActor(OBS_DIM, 1, (16,))
    obs = torch.randn(1, OBS_DIM)
    with torch.no_grad():
        mean, log_std = actor.trunk(obs).chunk(2, dim=-1)
        torch.manual_seed(1)
        a, logp = actor(obs)
    # density of a = tanh(u), u ~ N(mean, std): p(a) = N(atanh(a)) / (1 - a^2)
    u = torch.atanh(a)
    std = log_std.clamp(-20, 2).exp()
    expected = torch.distributions.Normal(mean, std).log_prob(u) - torch.log(1 - a ** 2)
    assert logp.item() == pytest.approx(expected.sum().item(), abs=1e-4)


def test_continuous_action_mapping_to_env_bounds():
    np.testing.assert_allclose(norm_to_env([-1, 1, -1]), [-1, 1, 0])
    np.testing.assert_allclose(norm_to_env([0, 0, 1]), [0, 0, 1])


@pytest.mark.parametrize("kind,params", [
    ("dqn", {"double": True, "dueling": True, "per": True}),
    ("dqn", {"double": False, "dueling": False, "per": False}),
    ("td3", {}), ("td3", {"twin": False, "policy_delay": 1, "target_noise": 0.0}),
    ("sac", {}), ("sac", {"auto_alpha": False}),
])
def test_agents_update_and_round_trip(kind, params, tmp_path):
    params = {**params, "batch_size": 16, "buffer_size": 256, "hidden": [32, 32]}
    agent = make_agent(kind, params, seed=0)
    rng = np.random.default_rng(0)
    for t in range(64):
        obs, nobs = rng.normal(size=OBS_DIM).astype(np.float32), rng.normal(size=OBS_DIM).astype(np.float32)
        a = agent.random_action()
        agent.store(obs, a, float(rng.normal()), nobs, t % 10 == 0)
        agent.on_step(t, 100)
    for _ in range(5):
        m = agent.update()
        assert all(np.isfinite(v) or np.isnan(v) for v in m.values())
    obs = rng.normal(size=OBS_DIM).astype(np.float32)
    a = agent.act(obs, explore=False)
    if kind == "dqn":
        assert 0 <= a < 9
    else:
        assert a.shape == (3,) and np.all(np.abs(a) <= 1.0)
    path = tmp_path / "agent.pt"
    save_agent(agent, kind, params, path)
    loaded, k = load_agent(path)
    assert k == kind
    if kind == "sac":  # deterministic action of a stochastic policy
        np.testing.assert_allclose(loaded.act(obs, explore=False), agent.act(obs, explore=False), atol=1e-6)
    else:
        assert np.allclose(loaded.act(obs), agent.act(obs))


def test_sac_learned_temperature_rises_when_entropy_is_below_target():
    agent = make_agent("sac", {"batch_size": 16, "buffer_size": 256, "hidden": [32, 32], "target_entropy": 10.0},
                       seed=0)
    rng = np.random.default_rng(0)
    for _ in range(64):
        agent.store(rng.normal(size=OBS_DIM), agent.random_action(), 0.0, rng.normal(size=OBS_DIM), False)
    a0 = agent.alpha
    for _ in range(20):
        agent.update()
    assert agent.alpha > a0  # 3-D policy entropy can never reach +10, so alpha must grow
