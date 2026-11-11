#!/usr/bin/env python3
"""Check selected hand-calculation examples; uses Python's standard library.

This verifies arithmetic and consistency, not stochastic training performance.
The printed guide contains the reasoning; this script is optional.
"""
from math import isclose, log, sqrt
from statistics import mean


def equal(actual, expected, tolerance=1e-6):
    assert isclose(actual, expected, abs_tol=tolerance), (actual, expected)


def returns(rewards, gamma):
    result, g = [], 0.0
    for r in reversed(rewards):
        g = r + gamma * g
        result.append(g)
    return list(reversed(result))


def update(old, target, alpha):
    return old + alpha * (target - old)


def shared_sweep(values, optimal=False):
    a = [2, 0.9 * values[1]]
    b = [4, -2]
    aggregate = max if optimal else mean
    return [aggregate(a), aggregate(b)]


def check_foundations():
    equal(0.25 * 4 + 0.75 * 0, 1)
    equal(0.06 / 0.20, 0.30)
    equal(0.7 * 2 + 0.3 * -1, 1.1)
    equal(0.25 * 0.8 + 0.75 * 0.2, 0.35)
    for gamma, expected in [(0, 2), (0.5, 2.875), (0.9, 6.527), (1, 8)]:
        equal(returns([2, -1, 4, 3], gamma)[0], expected)
    assert returns([2, -1, 4, 3], 0.5) == [2.875, 1.75, 5.5, 3]
    equal(0.7 * (2 + 0.9 * 3) + 0.3 * -1, 2.99)
    assert shared_sweep([0, 0]) == [1, 1]
    assert shared_sweep([1, 1]) == [1.45, 1]
    assert shared_sweep([0, 0], True) == [2, 4]
    assert shared_sweep([2, 4], True) == [3.6, 4]
    for alpha, expected in [(0.1, 1.4), (0.5, 3), (1, 5)]:
        equal(update(1, 5, alpha), expected)
    qa = qb = 0
    for expected in [(0, 2), (0.9, 3)]:
        qa = update(qa, 0.9 * qb, 0.5)
        qb = update(qb, 4, 0.5)
        equal(qa, expected[0]); equal(qb, expected[1])
    equal(0.99 ** 5, 0.9509900499)


def check_bandits():
    q = 0
    for count, reward in enumerate([2, 4, -1], 1):
        q = update(q, reward, 1 / count)
    equal(q, 5 / 3)
    q = 0
    for reward in [2, 4, -1]:
        q = update(q, reward, 0.5)
    equal(q, 0.75)
    equal(0.5 ** 3 * 0 + 0.125 * 2 + 0.25 * 4 + 0.5 * -1, q)
    for actions, ties, epsilon in [(4, 1, 0.2), (4, 2, 0.2), (3, 2, 0.3)]:
        probs = [epsilon / actions + ((1 - epsilon) / ties if a < ties else 0)
                 for a in range(actions)]
        equal(sum(probs), 1)
    scores = [q + sqrt(log(21) / n) for q, n in zip([1.2, 1, 0.8], [10, 6, 4])]
    for score, reference in zip(scores, [1.751772, 1.712334, 1.672428]):
        equal(score, reference)
    assert scores.index(max(scores)) == 0
    scores2 = [q + 2 * sqrt(log(21) / n) for q, n in zip([1.2, 1, 0.8], [10, 6, 4])]
    assert scores2.index(max(scores2)) == 2
    equal(mean([1, 1.5, 2.2, 0.8, 1.8]), 1.46)
    equal(0.92 * 2.2 + 0.02 * (1 + 1.5 + 0.8 + 1.8), 2.126)


def check_delivery():
    # S0 below, S1 left, S2 center, S3 right, S4 terminal; up/down/left/right.
    grid = [(0, -1), (-1, 0), (0, 0), (1, 0), (0, 1)]
    actions = [(0, 1), (0, -1), (-1, 0), (1, 0)]
    model = []
    for state, (x, y) in enumerate(grid):
        row = []
        for dx, dy in actions:
            if state == 4:
                nxt, reward = 4, 0
            elif (x + dx, y + dy) not in grid:
                nxt, reward = state, -3
            else:
                nxt = grid.index((x + dx, y + dy))
                reward = 10 if nxt == 4 else -1
            row.append((nxt, reward))
        model.append(row)
    values = [0] * 5
    for expected in [[-1, -1, 10, -1, 0], [8, 8, 10, 8, 0], [8, 8, 10, 8, 0]]:
        values = [max(r + 0.9 * values[n] for n, r in row) for row in model]
        assert values == expected
    # Independently compare all stochastic actions after solving the symmetry equations.
    for p in [1, 0.9, 0.8, 0.6]:
        x = (-3 + 2*p + 0.9*p*(11*p-1)) / (1-0.9*(1-p)-0.81*p*(1-p))
        y = 11*p-1+0.9*(1-p)*x
        optimal_values = [x, x, y, x, 0]
        for s, row in enumerate(model):
            backups = []
            for a in range(4):
                perpendicular = [2, 3] if a < 2 else [0, 1]
                weighted = [(a, p)] + [(b, (1-p)/2) for b in perpendicular]
                backups.append(sum(w*(row[b][1]+0.9*optimal_values[row[b][0]])
                                   for b, w in weighted))
            equal(max(backups), optimal_values[s])
        if p == 0.8:
            equal(x, 6.1066048667); equal(y, 8.8991888760)
            equal(0.1 * (-1 + 0.9*y) + 0.9 * (-3 + 0.9*x), 2.947277)
        if p == 0.6:
            equal(x, 2.746858); equal(y, 6.588869)
    equal(0.8 * (-1 + 0.9*8) + 0.2 * (-3 + 0.9*5), 5.26)


def check_mc_td():
    g1, g2 = returns([3, 2, -4, 4, -3], 1), returns([-2, 3, -3], 1)
    assert g1 == [2, -1, -3, 1, -3] and g2 == [-2, 0, -3]
    equal(mean([g1[0], g2[1]]), 1)
    equal(mean([g1[2], g2[0]]), -2.5)
    equal(mean([g1[0], g1[1], g1[3], g2[1]]), 0.5)
    equal(mean([g1[2], g1[4], g2[0], g2[2]]), -2.75)
    equal(mean([3.6, -1.8]), 0.9)
    equal(0.5*4*0.9*0.8, 1.44)
    equal(0.9*(0.72)+1, 1.648)
    g_one, g_two, g_full = 1+0.9*4, 1+0.9*2+0.81*5, returns([1, 2, 3], 0.9)[0]
    equal(g_one, 4.6); equal(g_two, 6.85); equal(g_full, 5.23)
    equal(0.5*g_one+0.25*g_two+0.25*g_full, 5.32)
    equal(update(2, 5.32, 0.1), 2.332)
    equal(update(2, -1+0.9*(-2), 0.1), 1.52)
    equal(update(2, -1+0.9*4, 0.1), 2.06)
    equal(update(2, -1+0.9*5, 0.2), 2.3)
    equal(update(2, -1, 0.2), 1.4)


def check_deep_q():
    equal(mean([max(a, b) for a in [-1, 1] for b in [-1, 1]]), 0.5)
    qa, qb = [5, 4], [3, 6]
    a_star = qa.index(max(qa))
    equal(1+0.9*max(qb), 6.4)
    equal(1+0.9*qb[a_star], 3.7)
    equal(update(2, 3.7, 0.2), 2.34)
    equal(2+0.01*(8-2*3)*3, 2.06)
    equal(2.06*3, 6.18)
    width = 84
    for kernel, stride, expected in [(8,4,20), (4,2,9), (3,1,7)]:
        width = (width-kernel)//stride+1
        assert width == expected
    assert 64*width*width == 3136
    equal(0.9*2+0.1*4, 2.2)


if __name__ == '__main__':
    for check in [check_foundations, check_bandits, check_delivery, check_mc_td, check_deep_q]:
        check()
        print(f'{check.__name__}: passed')
    print('All selected arithmetic and consistency checks passed.')
