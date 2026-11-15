"""Tests for the AnyGrasp system (pytest-compatible; ``python tests/run_tests.py`` runs them without pytest)."""
import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from anygrasp.agents import make_agent
from anygrasp.controller import ReachGraspController, ResidualPolicy
from anygrasp.env import AnyGraspEnv, EnvConfig
from anygrasp.experiments import CONFIGS, STAGES, config
from anygrasp.localize import min_width_axis
from anygrasp.objects import TRAIN_FAMILIES, sample_object
from anygrasp.perception import backproject, camera_intrinsics, object_mask
from anygrasp.placement import GRID, HOME_START, ReachCurriculum, grid_episodes, validation_episodes
from anygrasp.scene import HOME, SIDE_CAM_REL, TOP_CAM_POS, compile_scene

ENV = {}


def env(**kw):
    key = tuple(sorted(kw.items()))
    if key not in ENV:
        ENV[key] = AnyGraspEnv(EnvConfig(detector="D0", **kw))
    return ENV[key]


def test_objects_rest_at_corners_and_hand_holds_still():
    e = env()
    rng = np.random.default_rng(0)
    for k, fam in enumerate(TRAIN_FAMILIES):
        xy = (GRID[0] if k % 2 else GRID[-1], GRID[-1] if k % 3 else GRID[0])
        e.reset(seed=k, obj=sample_object(rng, fam), xy=xy, yaw=0.4, start=HOME_START)
        pos = e.obj_pos()
        assert np.hypot(*(pos[:2] - np.array(xy))) < 0.01, (fam, pos)
        assert 0.0 < pos[2] < 0.1, (fam, pos)
        assert np.linalg.norm(e.tcp() - np.array(HOME_START[:3])) < 0.003


def test_yaw_turns_about_the_pinch_point():
    m = compile_scene(sample_object(np.random.default_rng(1), "box"))
    d = mujoco.MjData(m)
    q = m.jnt_qposadr[m.joint("wyaw").id]
    tcps = []
    for yaw in np.linspace(-2.0, 2.0, 9):
        mujoco.mj_resetData(m, d)
        d.qpos[q] = yaw
        mujoco.mj_forward(m, d)
        tcps.append(d.site("tcp").xpos.copy())
    assert np.ptp(np.array(tcps), axis=0).max() < 1e-3
    assert np.allclose(tcps[0], HOME, atol=1e-6)


def test_side_camera_matches_part2_view_relative_to_the_hand():
    m = compile_scene(sample_object(np.random.default_rng(1), "box"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rel = d.cam("side_cam").xpos - d.site("tcp").xpos
    assert np.allclose(rel, SIDE_CAM_REL, atol=1e-6)
    fwd = -d.cam("side_cam").xmat.reshape(3, 3)[:, 2]
    old = np.array([0.0, 0.0, 0.09]) - np.array([0.05, -0.28, 0.12])        # Part 2: camera -> object (z = 0.03)
    assert np.degrees(np.arccos(fwd @ old / np.linalg.norm(old))) < 0.5


def test_wrist_servos_and_anti_windup():
    e = env()
    e.reset(seed=3, obj=sample_object(np.random.default_rng(3), "sphere"), xy=(0.3, 0.3), start=HOME_START)
    a = np.zeros(e.n_act)
    a[-1] = 1.0
    for _ in range(4):                                                      # yaw command 4 x 0.08 = 0.32 rad
        e.step(a)
    a[-1] = 0.0
    for _ in range(4):
        e.step(a)
    assert abs(e.hand_yaw() - 0.32) < 0.03
    a = np.zeros(e.n_act)
    a[4] = -1.0                                                             # push down into the table for 40 steps
    for _ in range(40):
        e.step(a)
    werr = e.ctrl[e.wrist_act] - e.data.qpos[e.wrist_qadr]
    assert np.all(np.abs(werr[:3]) <= e.cfg.windup_xyz + 1e-6)
    assert np.all(np.abs(e.data.actuator_force[e.wrist_act[:3]]) <= 150.0 + 1e-6)


def test_overhead_camera_sees_the_table_and_localises_at_corners():
    rng = np.random.default_rng(4)
    obj = sample_object(rng, "sphere", size=0.05)
    m = compile_scene(obj, obj_xy=(0.36, -0.36))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    f, cx, cy = camera_intrinsics(m, "top_cam", 128, 128)
    for x, y in ((0.45, 0.45), (-0.45, 0.45), (0.45, -0.45), (-0.45, -0.45)):
        u, v = cx + f * x / TOP_CAM_POS[2], cy - f * y / TOP_CAM_POS[2]
        assert 0 <= u < 128 and 0 <= v < 128
    r = mujoco.Renderer(m, 128, 128)
    r.update_scene(d, camera="top_cam")
    rgb = r.render().copy()
    r.enable_depth_rendering()
    depth = r.render().copy()
    r.close()
    pts = backproject(depth, object_mask(rgb), m, d, "top_cam")
    assert len(pts) > 15
    assert np.hypot(*(np.median(pts[:, :2], axis=0) - np.array([0.36, -0.36]))) < 0.01


def test_small_object_is_seen_at_reset_everywhere():
    e = env()
    rng = np.random.default_rng(5)
    for x in GRID:
        for y in GRID:
            e.reset(seed=6, obj=sample_object(rng, "sphere", size=0.03), xy=(x, y), start=HOME_START)
            assert e.tracker.pos is not None and e.tracker.n_pts >= 6, (x, y, e.tracker.n_pts)
            assert np.hypot(*(e.tracker.pos[:2] - e.obj_pos()[:2])) < 0.015, (x, y)


def test_min_width_axis():
    rng = np.random.default_rng(0)
    th = 0.7
    u = rng.uniform(-1, 1, (800, 2)) * [0.03, 0.05]                          # box 6 x 10 cm, narrow along x
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    est, w_min, w_max, e = min_width_axis(u @ rot.T)
    d = (est - th + np.pi / 2) % np.pi - np.pi / 2
    assert abs(np.degrees(d)) < 10 and e > 0.3
    ang = rng.uniform(0, 2 * np.pi, 800)
    disk = np.sqrt(rng.uniform(0, 1, 800))[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1) * 0.03
    assert min_width_axis(disk)[3] < 0.1


def test_observation_action_and_privileged_sizes():
    e = env()
    o = e.reset(seed=1, start=HOME_START)
    assert o.shape == (67,) and e.n_act == 6 and e.priv.shape == (34,)
    assert list(e.obs_parts) == ["q", "qd", "prev_action", "syn", "wrist_err", "tcp", "yaw", "contact", "obj_rel",
                                 "obj_top", "obj_width", "align", "track", "time"]
    e3 = env(level="W3")
    assert e3.reset(seed=1, start=HOME_START).shape == (66,) and e3.n_act == 5


def test_reward_is_the_sum_of_its_terms_and_off_table_ends_the_episode():
    e = env()
    e.reset(seed=2, start=HOME_START)
    _, r, term, _, info = e.step(np.zeros(e.n_act))
    assert abs(r - sum(info["reward_terms"].values())) < 1e-9 and not term
    adr = e.obj_qadr
    e.data.qpos[adr:adr + 3] = [0.6, 0.0, -0.03]                            # past the edge, below the table top
    _, r, term, _, info = e.step(np.zeros(e.n_act))
    assert term and info["reward_terms"]["off_table"] == -10.0


def test_same_seed_same_first_observation():
    e = env()
    ep = grid_episodes()[17]
    from anygrasp.placement import episode_object
    o1 = e.reset(seed=ep["seed"], obj=episode_object(ep), xy=ep["xy"], yaw=ep["yaw"], start=ep["start"])
    o2 = e.reset(seed=ep["seed"], obj=episode_object(ep), xy=ep["xy"], yaw=ep["yaw"], start=ep["start"])
    assert np.allclose(o1, o2)


def test_curriculum_starts_and_levels():
    c = ReachCurriculum()
    rng = np.random.default_rng(0)
    finals = 0
    for k in range(500):
        s = c.sample_start(rng, np.array([0.3, -0.3]), 0.05, 0.4)
        finals += c.last_kind == "final"
        assert abs(s[0]) <= 0.36 and abs(s[1]) <= 0.36 and 0.06 <= s[2] <= 0.38 and abs(s[3]) <= 2.0
    assert finals / 500 >= 0.15
    c.update(60_000, False)
    assert c.level == 1
    assert len(grid_episodes()) == 100 and len(validation_episodes()) == 36


def test_asymmetric_sac_update_and_checkpoint_round_trip():
    rng = np.random.default_rng(0)
    for priv_dim in (0, 34):
        ag = make_agent(67, 6, priv_dim, {"batch_size": 32}, seed=0, buffer_size=500, demo_size=100)
        for _ in range(200):
            o, p = rng.normal(size=67).astype(np.float32), rng.normal(size=34).astype(np.float32)
            ag.store(o, rng.uniform(-1, 1, 6), 1.0, o, 0.0, p, p)
            ag.store_demo(o, rng.uniform(-1, 1, 6), 1.0, o, 0.0, p, p, True)
        d = ag.update(demo_frac=0.25, bc_weight=1.0)
        assert np.isfinite(d["critic_loss"]) and "bc_loss" in d
        ag2 = make_agent(67, 6, priv_dim, {"batch_size": 32}, seed=1, buffer_size=500, demo_size=100)
        ag2.load_full_state(ag.full_state())
        x = rng.normal(size=67).astype(np.float32)
        assert np.allclose(ag.act(x), ag2.act(x)) and ag2.buffer.size == 200 and ag2.updates == 1


def test_zero_residual_reproduces_the_controller():
    e = env()
    o = e.reset(seed=4, start=HOME_START)
    rp = ResidualPolicy(e, None, 0.5)
    rp.begin()
    x = rp.augment(o)
    assert x.shape == (67 + 6 + 8,)
    assert np.allclose(rp.combine(np.zeros(6)), rp.a_base)


def test_controller_lifts_a_cylinder_in_a_corner():
    e = env()
    e.reset(seed=8, obj=sample_object(np.random.default_rng(8), "cylinder"), xy=(-0.36, 0.36), yaw=0.0,
            start=HOME_START)
    ctl = ReachGraspController(e)
    o, done = None, False
    while not done:
        o, r, term, trunc, info = e.step(ctl(o))
        done = term or trunc or info["success"]
    assert info["success"], e.failure_category()


def test_training_resumes_from_its_checkpoint():
    from anygrasp.train import train
    cfg = config("main", {"steps": 400, "warmup": 100, "demo_episodes": 0, "eval_every": 10 ** 9,
                          "checkpoint_every": 200, "agent": {"batch_size": 32}, "curriculum": False})
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        train(cfg, 0, out)[3].close()
        assert (out / "resume.pt").exists()
        cfg["steps"] = 600
        env_, agent, best, log = train(cfg, 0, out)
        log.close()
        assert agent.buffer.size == 600
        steps = [int(r.split(",")[0]) for r in (out / "episodes.csv").read_text().splitlines()[1:]]
        assert steps == sorted(steps) and len(steps) == len(set(steps))


def test_registry():
    assert {k: v["jobs"] for k, v in STAGES.items()} == {"main": [("main", 0)], "residual": [("residual", 0)],
                                                         "residual_force": [("residual_force", 0)]}
    fin = config("residual_force")
    assert fin["residual_beta"] == 0.2 and fin["env"]["confirm"] == "cv+force" and fin["env"]["force_obs"]
    res = config("residual")
    assert res["algo"] == "sac_residual" and res["steps"] == 250_000 and res["agent"]["lr"] == 1e-4
    assert res["demo_episodes"] == 0 and not res["curriculum"] and res["eval_every"] == 25_000
    for c in CONFIGS:
        assert config(c)["name"] == c
    main = config("main")
    assert main["steps"] == 500_000 and main["algo"] == "sac" and main["env"]["action"] == "synergy2"
    assert main["env"]["mode"] == "M1" and main["env"]["detector"] == "D2" and main["env"]["placement"] == "anywhere"
    json.dumps(main)


def test_force_sensors_confirm_the_grasp_and_feel_the_weight():
    e = env(confirm="cv+force", force_obs=True)
    obj = sample_object(np.random.default_rng(8), "cylinder")
    o = e.reset(seed=8, obj=obj, xy=(-0.36, 0.36), yaw=0.0, start=HOME_START)
    assert o.shape == (74,) and np.allclose(e.touch, 0.0, atol=0.25) and abs(e.load_gain) < 0.3   # free hand
    ctl = ReachGraspController(e)
    loads, done = [], False
    while not done:
        o, r, term, trunc, info = e.step(ctl(o))
        if info["held_confirmed"]:
            loads.append(info["load_gain"])
        done = term or trunc or info["force_success"]
    assert info["success"] and info["force_success"]
    assert abs(np.median(loads) - obj["mass"] * 9.81) < 0.2 * obj["mass"] * 9.81      # the wrist feels the weight
    s = e.episode_summary()
    tp, fp, fn, tn = s["pinch"]["force"]
    assert 2 * tp / (2 * tp + fp + fn) > 0.8                                          # force grasp agrees with truth
