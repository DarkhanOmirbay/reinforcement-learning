#!/usr/bin/env python3
"""Read-only checks supporting the RL study guide's project discussions.

Run: python3 output/pdf/support/verify_project.py
Uses only Python's standard library, saved JSON, and literal notebook constants.
Does not execute notebooks, load checkpoints, train agents, or modify source files.
The original course directory must retain its layout above output/pdf/support/.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[3]


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def solve_linear(matrix, rhs):
    """Gaussian elimination with partial pivoting, for the small Bellman system."""
    n = len(rhs)
    aug = [list(row) + [b] for row, b in zip(matrix, rhs)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(aug[row][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise ArithmeticError("Singular linear system")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        for row in range(col + 1, n):
            factor = aug[row][col] / aug[col][col]
            for j in range(col, n + 1):
                aug[row][j] -= factor * aug[col][j]
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        solution[row] = (
            aug[row][n]
            - sum(aug[row][j] * solution[j] for j in range(row + 1, n))
        ) / aug[row][row]
    return solution


def check_maze():
    notebook = load_json(ROOT / "project 1/project1_part1.ipynb")
    source = "".join(notebook["cells"][5]["source"])
    wanted = {"GRID_SIZE", "WALLS", "START", "GOAL", "ACTIONS", "DELTA", "GAMMA"}
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in wanted:
                constants[target.id] = ast.literal_eval(node.value)
    assert set(constants) == wanted
    size, walls, goal = (constants[k] for k in ("GRID_SIZE", "WALLS", "GOAL"))
    actions, delta, gamma = (constants[k] for k in ("ACTIONS", "DELTA", "GAMMA"))
    states = [(r, c) for r in range(size) for c in range(size) if (r, c) not in walls]
    index = {s: i for i, s in enumerate(states)}
    n = len(states)
    assert n == 79 and len(walls) == 21
    transition = [[0.0] * n for _ in range(n)]
    expected_reward = [0.0] * n
    for s in states:
        if s == goal:
            continue
        i = index[s]
        for action in actions:
            dr, dc = delta[action]
            nxt = (s[0] + dr, s[1] + dc)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size) or nxt in walls:
                nxt, reward = s, -3.0
            else:
                reward = 10.0 if nxt == goal else -1.0
            expected_reward[i] += reward / len(actions)
            if nxt != goal:
                transition[i][index[nxt]] += 1.0 / len(actions)
    matrix = [
        [float(i == j) - gamma * transition[i][j] for j in range(n)]
        for i in range(n)
    ]
    values = solve_linear(matrix, expected_reward)
    residual = max(
        abs(values[i] - expected_reward[i]
            - gamma * sum(transition[i][j] * values[j] for j in range(n)))
        for i in range(n)
    )
    assert residual < 1e-10
    expected = {
        (5, 0): -14.86816699, (5, 5): -3.41715513,
        (1, 1): -13.45729786, (0, 9): -15.86711098,
    }
    print("Part 1: exact uniform-policy model, terminal goal, no artificial horizon")
    for state, reference in expected.items():
        v = values[index[state]]
        assert math.isclose(v, reference, abs_tol=1e-7)
        print(f"  V{state} = {v:.8f}")
    route_return = -sum(gamma**k for k in range(17)) + 10 * gamma**17
    assert math.isclose(route_return, -6.664563660066684, abs_tol=1e-10)
    print(f"  Bellman residual: {residual:.3g}; 18-step return: {route_return:.8f}")


def check_dqn():
    project = ROOT / "project 1 1"
    for path in sorted((project / "artifacts").glob("*/config.json")):
        config = load_json(path)
        assert config["dqn"]["gamma"] == 0.95
        assert config["dqn"]["lr"] == 0.0005
        assert config["train"]["total_steps"] == 400000
    obs_dim = 6 * 12 * 12 + 4 + 6 * 5 * 5 + 6
    parameters = (obs_dim + 1) * 128 + (128 + 1) * 128 + (128 + 1) * 6
    assert obs_dim == 1024 and parameters == 148486
    print("Part 2: saved DQN configuration and evaluation")
    print(f"  Observation dimension: {obs_dim}; network parameters: {parameters}")
    seen_rates, unseen_rates, seen_fractions, unseen_fractions = [], [], [], []
    exposure_total = post_event_success = 0
    pooled_unseen_main = []
    for run in ["main_seed0", "main_seed1", "main_seed2", "random", "rule"]:
        standard = load_json(project / "results" / f"{run}__unseen_standard.json")
        emergency = load_json(project / "results" / f"{run}__unseen_emergency.json")
        records = emergency["episodes"]
        exposed = [r for r in records if r["emergency_active"]]
        successful_after = sum(bool(r["success"]) for r in exposed)
        success = sum(bool(r["success"]) for r in records)
        print(f"  {run}: event exposed {len(exposed)}/50; "
              f"success after event {successful_after}; total success {success}/50")
        assert len(records) == 50
        assert [r["map_seed"] for r in records] == [r["map_seed"] for r in standard["episodes"]]
        if run.startswith("main"):
            pooled_unseen_main.extend(standard["episodes"])
            exposure_total += len(exposed)
            post_event_success += successful_after
            seen = load_json(project / "results" / f"{run}__seen_maps.json")
            seen_rates.append(seen["summary"]["success_rate"])
            unseen_rates.append(standard["summary"]["success_rate"])
            seen_fractions.append(seen["summary"]["victims_rescued_fraction"])
            unseen_fractions.append(standard["summary"]["victims_rescued_fraction"])
        if run == "rule":
            assert len(exposed) == 0
            assert max(r["steps"] for r in records) == 46
            assert mean(r["steps"] for r in records) == 25.82
    assert exposure_total == 141 and post_event_success == 1
    ci = 1.96 * stdev(unseen_rates) / math.sqrt(len(unseen_rates))
    assert math.isclose(mean(unseen_rates), 0.06)
    assert math.isclose(ci, 0.022632130552233332)
    print(f"  Main post-event descriptive success: {post_event_success}/{exposure_total} "
          f"= {100 * post_event_success / exposure_total:.6f}%")
    print(f"  Main unseen success mean: {mean(unseen_rates):.6f}; "
          f"reported normal 95% half-width: {ci:.6f}")
    print(f"  Success gap (seen - unseen): {mean(seen_rates)-mean(unseen_rates):.8f}")
    print(f"  Victim-fraction gap: {mean(seen_fractions)-mean(unseen_fractions):.8f}")
    victim_counts = [r["victims_rescued"] for r in pooled_unseen_main]
    success_steps = [r["steps"] for r in pooled_unseen_main if r["success"]]
    assert math.isclose(mean(victim_counts), 1.62)
    assert len(success_steps) == 9
    assert math.isclose(mean(success_steps), 26.333333333333332)
    print(f"  Main unseen rescued count mean/episode SD: "
          f"{mean(victim_counts):.6f}/{stdev(victim_counts):.6f}; "
          f"successful steps mean: {mean(success_steps):.6f}, n={len(success_steps)}")
    target = -1 + 0.95 * 6
    error = target - 5
    assert math.isclose(target, 4.7) and math.isclose(0.5 * error**2, 0.045)
    assert math.isclose((0.045 + 8.5) / 2, 4.2725)
    print("  Original target/Huber examples and reward arithmetic checked.")


if __name__ == "__main__":
    check_maze()
    check_dqn()
    print("All read-only project checks passed.")
