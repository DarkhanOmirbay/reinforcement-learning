import mujoco
import numpy as np
import pytest

from visuograsp.env import EnvConfig, VisuoGraspEnv
from visuograsp.objects import TEST2_FAMILIES, TRAIN_FAMILIES, object_parts, sample_object
from visuograsp.perception import Cameras, Confirmation, backproject, object_mask
from visuograsp.scene import compile_scene
from visuograsp.scripted import ScriptedGrasp


@pytest.mark.parametrize("family", TRAIN_FAMILIES + TEST2_FAMILIES)
def test_every_family_compiles_and_rests_on_the_table(family):
    obj = sample_object(np.random.default_rng(0), family)
    model = compile_scene(obj, wrist_start=(0.0, 0.0, 0.3))
    data = mujoco.MjData(model)
    for _ in range(300):
        mujoco.mj_step(model, data)
    _, _, hh = object_parts(obj)
    assert np.isfinite(data.qpos).all()
    assert abs(data.body("object").xpos[2] - hh) < 0.01
    assert abs(model.body_mass[model.body("object").id] - obj["mass"]) < 1e-9


def test_backprojection_lands_on_the_sphere_surface():
    obj = sample_object(np.random.default_rng(1), "sphere", size=0.06)
    model = compile_scene(obj, wrist_start=(0.0, -0.015, 0.14))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cams = Cameras(model, 128)
    frames = cams.capture(data)
    cams.close()
    for cam, (rgb, depth) in frames.items():
        pts = backproject(depth, object_mask(rgb), model, data, cam)
        assert len(pts) > 50
        err = np.linalg.norm(pts - data.body("object").xpos, axis=1) - obj["size"] / 2
        assert np.abs(err).max() < 0.001


def test_mask_accepts_object_colours_and_rejects_noisy_hand_pixels():
    rng = np.random.default_rng(0)
    hand = np.clip(rng.normal([30, 30, 30], 4, (5000, 3)), 0, 255)          # dark links with RGB noise
    white = np.clip(rng.normal([210, 210, 210], 4, (5000, 3)), 0, 255)
    rgb = np.concatenate([hand, white]).astype(np.uint8)[None]
    assert object_mask(rgb).sum() == 0
    obj = np.array([[[200, 40, 40], [40, 160, 50], [30, 90, 210], [210, 190, 20], [90, 15, 15]]], np.uint8)
    assert object_mask(obj).all()


def test_confirmation_needs_k_frames_and_releases_with_hysteresis():
    c = Confirmation(1, k_on=3, m_off=2, p_on=0.5, p_off=0.3)
    seq = [0.9, 0.9, 0.9, 0.4, 0.4, 0.2, 0.2, 0.9]
    out = [bool(c.update(np.array([p]))[0]) for p in seq]
    assert out == [False, False, True, True, True, True, False, False]


@pytest.mark.parametrize("cfg, dim, n_act", [(EnvConfig(mode="M1"), 62, 16), (EnvConfig(mode="M2"), 66, 16),
                                             (EnvConfig(mode="M1", action="synergy2"), 48, 2),
                                             (EnvConfig(mode="M1", action="synergy4"), 50, 4),
                                             (EnvConfig(level="B", mode="M3"), 69, 19),
                                             (EnvConfig(mode="M1", reward="sparse"), 62, 16),
                                             (EnvConfig(mode="M1", reward="all_cv", cam_jitter_mm=2, cam_jitter_deg=1), 62, 16)])
def test_observation_and_action_sizes(cfg, dim, n_act):
    env = VisuoGraspEnv(cfg)
    obs = env.reset(seed=0)
    assert obs.shape == (dim,) and env.n_act == n_act
    obs, r, term, trunc, info = env.step(np.zeros(n_act))
    assert obs.shape == (dim,) and not term and not trunc
    assert r == pytest.approx(sum(info["reward_terms"].values()))
    env.cams.close()


@pytest.mark.parametrize("action", ["joint", "synergy2", "synergy4"])
def test_scripted_claw_grasp_lifts_a_cylinder(action):
    env = VisuoGraspEnv(EnvConfig(level="A", mode="M1", action=action))
    env.reset(seed=1, obj=sample_object(np.random.default_rng(3), "cylinder", size=0.06))
    pol = ScriptedGrasp(env)
    for t in range(200):
        _, _, _, _, info = env.step(pol(t))
    env.cams.close()
    assert info["height"] > 0.10 and info["success"]
    assert info["gt_contact"][3]                     # the thumb holds it


def test_gripper_variant_lifts_a_box_and_d0_sees_both_pads():
    from visuograsp.gripper_variant import episode
    rec = episode(sample_object(np.random.default_rng(3), "box", size=0.06), np.random.default_rng(4), steps=140)
    assert rec["success"] and rec["cv_success"]
    assert rec["tp"] > 10 * rec["fp"]


def test_learned_detector_features_and_inference():
    from visuograsp.detectors import N_SCALAR, PATCH
    env = VisuoGraspEnv(EnvConfig(mode="M3", detector="ensemble", action="synergy4"))
    env.reset(seed=2, obj=sample_object(np.random.default_rng(1), "box", size=0.06))
    pol = ScriptedGrasp(env)
    for t in range(40):
        _, _, _, _, info = env.step(pol(t))
    patches, scalars = env.features
    assert patches.shape == (4, 10, PATCH, PATCH) and scalars.shape == (4, N_SCALAR)
    for name in ("D0", "D1", "D2"):
        p = env.det_probs[name]
        assert p.shape == (4,) and np.all((p >= 0) & (p <= 1))
    assert "uncertainty" in info["reward_terms"]
    env.cams.close()


def test_ycb_objects_rest_on_the_table():
    from visuograsp.ycb import TEST3_FAMILIES, available
    if not available():
        pytest.skip("YCB meshes not downloaded (python -m visuograsp.ycb --download)")
    for fam in TEST3_FAMILIES[:4]:
        obj = sample_object(np.random.default_rng(0), fam)
        model = compile_scene(obj, wrist_start=(0.0, 0.0, 0.3))
        data = mujoco.MjData(model)
        for _ in range(300):
            mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all() and 0.0 < data.body("object").xpos[2] < 0.12


def test_ppo_update_runs():
    from visuograsp.agents import make_agent
    agent = make_agent("ppo", 8, 3, {"minibatch": 16, "epochs": 2})
    obs = np.random.randn(64, 8).astype(np.float32)
    agent.norm.update(obs)
    on = agent.norm(obs)
    act = np.stack([agent.act(o, explore=True) for o in obs]).astype(np.float32)
    logp, val = agent.evaluate(on, act)
    stats = agent.update({"obs": on, "act": act, "logp": logp, "adv": np.random.randn(64), "ret": val + 1.0})
    assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["value_loss"])


def test_experiment_registry_configs_build():
    from visuograsp.experiments import CONFIGS, STAGES, config
    for stage in STAGES.values():
        for name in stage["configs"]:
            cfg = config(name)
            env = EnvConfig(**cfg["env"])
            assert env.action in ("joint", "synergy2", "synergy4") and cfg["steps"] > 0
    assert set(n for s in STAGES.values() for n in s["configs"]) <= set(CONFIGS)
