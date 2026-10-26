from dataclasses import replace

import numpy as np
import pytest

from sheepdog.env import (BARK_ACTION, FREE, LOST, OBS_DIM, PENNED, SheepDogEnv, make_config,
                          obstacle_layout)


def quiet_env(level=1, **overrides):
    """An environment without random sheep noise, for deterministic physics checks."""
    return SheepDogEnv(make_config(level, noise=0.0, **overrides))


def place(env, sheep_xy, dog_xy):
    env.pos = np.array(sheep_xy, dtype=float)
    env.vel = np.zeros_like(env.pos)
    env.status = np.full(len(env.pos), FREE)
    env.top_speed = np.full(len(env.pos), env.cfg.sheep_speed)
    env.cfg = replace(env.cfg, n_sheep=len(env.pos))
    env.n_sheep = len(env.pos)
    env.dog = np.array(dog_xy, dtype=float)
    env.prev_dist = env._pen_distances()


def test_reset_is_deterministic_for_a_seed():
    env_a, env_b = SheepDogEnv(make_config(2)), SheepDogEnv(make_config(2))
    obs_a, _ = env_a.reset(seed=123)
    obs_b, _ = env_b.reset(seed=123)
    np.testing.assert_array_equal(obs_a, obs_b)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = int(rng.integers(9))
        ra = env_a.step(a)
        rb = env_b.step(a)
        np.testing.assert_array_equal(ra[0], rb[0])
        assert ra[1] == rb[1] and ra[2:4] == rb[2:4]


def test_different_seeds_give_different_episodes():
    env = SheepDogEnv(make_config(2))
    a, _ = env.reset(seed=1)
    b, _ = env.reset(seed=2)
    assert not np.allclose(a, b)


@pytest.mark.parametrize("level", [1, 2, 3])
def test_observation_shape_and_range(level):
    env = SheepDogEnv(make_config(level))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, r, term, trunc, info = env.step(rng.uniform([-1, -1, 0], [1, 1, 1]))
        assert np.all(np.isfinite(obs)) and np.isfinite(r)
        assert np.all(np.abs(obs) < 5.0)
        if term or trunc:
            break


def test_continuous_action_is_clipped_to_dog_speed():
    env = quiet_env()
    env.reset(seed=0)
    env.dog = np.array([20.0, 20.0])
    env.step(np.array([10.0, 10.0, 5.0]))
    assert np.linalg.norm(env.dog_vel) <= env.cfg.dog_speed + 1e-9
    assert env.bark == 1.0


def test_discrete_bark_action_stops_the_dog_and_barks():
    env = quiet_env()
    env.reset(seed=0)
    before = env.dog.copy()
    env.step(BARK_ACTION)
    np.testing.assert_allclose(env.dog, before)
    assert env.bark == 1.0


def test_sheep_flee_from_a_nearby_dog():
    env = quiet_env()
    env.reset(seed=0)
    place(env, [[20.0, 25.0]], dog_xy=[17.0, 25.0])
    env.step(np.array([0.0, 0.0, 0.0]))
    assert env.pos[0, 0] > 20.0  # moved away from the dog (in +x)


def test_bark_scares_sheep_beyond_the_normal_fear_radius():
    env = quiet_env()
    env.reset(seed=0)
    far = env.cfg.fear_radius + 3.0
    place(env, [[20.0 + far, 25.0]], dog_xy=[20.0, 25.0])
    env.step(np.array([0.0, 0.0, 0.0]))
    quiet = abs(env.vel[0, 0])
    place(env, [[20.0 + far, 25.0]], dog_xy=[20.0, 25.0])
    env.step(np.array([0.0, 0.0, 1.0]))
    assert env.vel[0, 0] > quiet + 0.05


def test_separation_pushes_very_close_sheep_apart():
    env = quiet_env(w_coh_calm=0.0)
    env.reset(seed=0)
    place(env, [[20.0, 25.0], [20.5, 25.0]], dog_xy=[2.0, 2.0])
    env.step(np.array([0.0, 0.0, 0.0]))
    assert np.linalg.norm(env.pos[0] - env.pos[1]) > 0.5


def test_scared_sheep_bunch_together():
    env = quiet_env(w_sep=0.0)
    env.reset(seed=0)
    place(env, [[20.0, 20.0], [20.0, 30.0]], dog_xy=[12.0, 25.0])
    d0 = np.linalg.norm(env.pos[0] - env.pos[1])
    for _ in range(5):
        env.step(np.array([0.0, 0.0, 0.0]))
    assert np.linalg.norm(env.pos[0] - env.pos[1]) < d0


def test_bodies_stay_in_the_field_out_of_obstacles_and_dog_out_of_the_pen():
    env = SheepDogEnv(make_config(2))
    rng = np.random.default_rng(1)
    for seed in range(3):
        env.reset(seed=seed)
        for _ in range(400):
            env.step(int(rng.integers(9)))
            for p in np.vstack([env.pos[env.status == FREE], env.dog[None]]):
                assert 0.0 <= p[0] <= env.cfg.width and 0.0 <= p[1] <= env.cfg.height
                for cx, cy, r in env.obstacles:
                    assert np.hypot(p[0] - cx, p[1] - cy) >= r
            assert not env._in_pen(env.dog[None])[0]


def test_a_sheep_cannot_enter_the_pen_through_a_fence():
    env = quiet_env()
    env.reset(seed=0)
    x = env.pen_x0 + 2.0
    place(env, [[x, env.pen_y1 + 0.5]], dog_xy=[x, env.pen_y1 + 3.0])  # dog above pushes it down
    for _ in range(10):
        env.step(np.array([0.0, -0.2, 1.0]))
    assert env.status[0] == FREE and env.pos[0, 1] > env.pen_y1


def test_penning_is_counted_once_with_reward_and_termination():
    env = quiet_env()
    env.reset(seed=0)
    inside = env.pen_center + np.array([1.0, 0.0])
    place(env, [inside, [20.0, 25.0]], dog_xy=[2.0, 2.0])
    _, r, term, trunc, info = env.step(np.array([0.0, 0.0, 0.0]))
    assert env.status[0] == PENNED and info["n_penned"] == 1
    assert r > 9.0 and not term
    _, r2, _, _, info = env.step(np.array([0.0, 0.0, 0.0]))
    assert info["n_penned"] == 1 and r2 < 1.0  # not counted again
    env.pos[1] = env.pen_center
    _, r3, term, trunc, info = env.step(np.array([0.0, 0.0, 0.0]))
    assert term and not trunc and info["success"]
    assert r3 > env.cfg.r_pen + env.cfg.r_done - 1.0


def test_step_limit_truncates_without_terminating():
    env = SheepDogEnv(make_config(1, max_steps=25))
    env.reset(seed=0)
    for _ in range(25):
        _, _, term, trunc, info = env.step(np.array([0.0, 0.0, 0.0]))
    assert trunc and not term and info["t"] == 25


def test_shaping_rewards_moving_the_flock_toward_the_pen():
    env = quiet_env(r_step=0.0, r_bark=0.0, r_spread=0.0)
    env.reset(seed=0)
    place(env, [[30.0, 25.0]], dog_xy=[26.5, 25.0])   # dog behind the sheep, pen to the right
    _, r, _, _, _ = env.step(np.array([1.0, 0.0, 0.0]))
    assert r > 0.0


def test_sparse_reward_has_no_shaping():
    env = quiet_env(reward="sparse")
    env.reset(seed=0)
    place(env, [[30.0, 25.0]], dog_xy=[26.5, 25.0])
    _, r, _, _, _ = env.step(np.array([1.0, 0.0, 1.0]))
    assert r == 0.0


def test_wolf_can_catch_an_unprotected_sheep():
    env = SheepDogEnv(make_config(3, obs_noise=0.0, noise=0.0))
    env.reset(seed=0)
    place(env, [[0.5, 0.5]], dog_xy=[45.0, 45.0])   # a sheep cornered by the wolf
    env.wolf_pos = np.array([1.5, 1.5])
    _, r, term, _, info = env.step(np.array([0.0, 0.0, 0.0]))
    assert env.status[0] == LOST and info["n_lost"] == 1 and r < -4.0 and term


def test_layouts_are_reproducible_and_keep_the_pen_entrance_clear():
    cfg = make_config(2)
    np.testing.assert_array_equal(obstacle_layout(cfg, 7), obstacle_layout(cfg, 7))
    for lid in range(100):
        for cx, cy, r in obstacle_layout(cfg, lid):
            assert not (cx > cfg.width - 16.0 and abs(cy - cfg.height / 2) < cfg.pen_half_height + 6.0)


def test_flock_size_can_vary_per_episode():
    env = SheepDogEnv(make_config(2, n_sheep_range=(10, 20)))
    sizes = set()
    for seed in range(30):
        obs, info = env.reset(seed=seed)
        sizes.add(len(env.pos))
        assert env.n_sheep == len(env.pos) and info["n_free"] == len(env.pos)
        env.step(np.array([0.0, 0.0, 0.0]))
    assert min(sizes) >= 10 and max(sizes) <= 20 and len(sizes) > 3
