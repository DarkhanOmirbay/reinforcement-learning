import numpy as np

from dqn_rescue.env import ACTION_NAMES, N_CHANNELS, EnvConfig, RescueRobotEnv, decode_observation, generate_map, reachable


def test_generated_maps_are_solvable_and_have_required_elements():
    cfg = EnvConfig()
    for seed in range(40):
        m = generate_map(seed, cfg)
        assert cfg.victims_min <= len(m.victims) <= cfg.victims_max
        assert 1 <= len(m.chargers) <= 2
        assert not m.walls[m.start]
        assert reachable(m.walls, m.start, m.victims + m.chargers, cfg.size)


def test_map_generation_is_deterministic():
    a = generate_map(123)
    b = generate_map(123)
    assert np.array_equal(a.walls, b.walls) and a.victims == b.victims and a.chargers == b.chargers


def test_observation_shape_and_range():
    env = RescueRobotEnv()
    obs, info = env.reset(options={"map_seed": 5})
    assert obs.shape == (env.obs_dim,)
    assert obs.min() >= 0.0 and obs.max() <= 1.0
    dec = decode_observation(obs, env.cfg.size)
    assert dec["robot"] == env.pos
    assert set(dec["pending"]) == set(env.victims)


def test_wall_collision_keeps_position_and_penalizes():
    env = RescueRobotEnv()
    env.reset(options={"map_seed": 5})
    # find a direction that leaves the grid from start (0,0): north is out of bounds
    _, reward, term, trunc, info = env.step(0)
    assert env.pos == (0, 0)
    assert info["collisions"] == 1
    assert reward <= env.cfg.reward_collision + env.cfg.reward_step + 1e-9
    assert not term


def test_rescue_requires_adjacent_victim_and_pays_out():
    env = RescueRobotEnv()
    env.reset(options={"map_seed": 5})
    victim = env.victims[0]
    env.pos = (victim[0], victim[1])
    _, reward, _, _, info = env.step(4)
    assert info["victims_rescued"] == 1
    assert reward >= env.cfg.reward_rescue - 1


def test_invalid_rescue_is_penalized_without_effect():
    env = RescueRobotEnv()
    env.reset(options={"map_seed": 5})
    far = next((r, c) for r in range(env.cfg.size) for c in range(env.cfg.size)
               if not env.walls[r, c] and all(abs(v[0] - r) + abs(v[1] - c) > 1 for v in env.victims))
    env.pos = far
    before = env.battery
    _, reward, _, _, info = env.step(4)
    assert info["victims_rescued"] == 0
    assert env.battery == before
    assert reward <= env.cfg.reward_invalid + env.cfg.reward_step + 1e-9


def test_recharge_only_at_charger():
    env = RescueRobotEnv()
    env.reset(options={"map_seed": 5})
    env.battery = 50.0
    env.pos = (0, 0)
    env.step(5)
    assert env.battery == 50.0
    env.pos = env.chargers[0]
    env.step(5)
    assert env.battery == min(env.cfg.battery_max, 50.0 + env.cfg.recharge_amount)


def test_battery_zero_terminates_with_failure():
    env = RescueRobotEnv()
    env.reset(options={"map_seed": 5})
    env.battery = 0.5
    _, reward, term, trunc, info = env.step(2)
    assert term and info["battery_failure"]
    assert reward <= env.cfg.reward_battery_zero + env.cfg.reward_step + 1e-9


def test_truncation_is_distinct_from_termination():
    cfg = EnvConfig(max_steps=5)
    env = RescueRobotEnv(cfg)
    env.reset(options={"map_seed": 5})
    truncated = False
    terminated = False
    for _ in range(5):
        _, _, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated


def test_emergency_visible_in_observation_and_fire_spreads():
    env = RescueRobotEnv()
    obs, _ = env.reset(options={"map_seed": 9, "emergency": {"types": ["fire"], "trigger_frac": 0.1}})
    flag_index = N_CHANNELS * env.cfg.size ** 2 + 3  # emergency flag is the 4th scalar
    assert obs[flag_index] == 0.0
    fire_before = int(env.hazards.sum())
    for _ in range(int(0.1 * env.cfg.max_steps) + 6):
        obs, _, term, trunc, info = env.step(0)
        if term or trunc:
            break
    assert obs[flag_index] == 1.0
    assert int(env.hazards.sum()) > fire_before


def test_aftershock_keeps_map_solvable():
    env = RescueRobotEnv()
    env.reset(options={"map_seed": 17, "emergency": {"types": ["aftershock"], "trigger_frac": 0.0}})
    env.step(0)
    assert env._solvable_from_here()


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
