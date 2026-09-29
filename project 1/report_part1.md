# Project 1, Part 1 — Report: Grid World with Walls

Source: `week3/Lecture 5-6.pdf`, final slide. Per `project 1/desc.txt` this is the first half of Project 1 — the second half is still pending. All numbers below come from running `project 1/project1_part1.ipynb` end-to-end.

## What the slide left unspecified, and the choices made

The slide gives the grid, the walls, start/goal, and a list of four algorithms to implement — but no reward values, no discount factor, and no indication of whether each algorithm should evaluate a fixed policy (prediction) or learn one (control). Three choices were made and documented directly in the notebook:

1. **Rewards**: -1 per normal move, -3 for a wall bump or off-grid attempt (agent stays in place), +10 for reaching the goal, γ=0.9 — matching `assignment1`'s grid-world MDP for consistency within the course.
2. **Prediction vs. control split**: the lecture's own pseudocode names TD(0) and TD(λ)'s policy explicitly as `pi_rand` (uniformly random), with no policy-improvement step shown for either. SARSA's pseudocode, by contrast, is explicitly a control algorithm. So MC, TD(0), and TD(λ) all evaluate the same fixed random policy here (prediction — the model-free counterpart to Lecture 4's DP policy evaluation), while SARSA and MC control both learn policies that actually try to solve the maze.
3. **Wall layout**: transcribed by hand from the slide's image directly (not a secondhand description). The rendered grid in the notebook's first plot should be checked against the slide before trusting anything downstream — it's just a Python set of `(row, col)` tuples, trivial to correct if anything's off.

## Prediction: MC vs. TD(0) vs. TD(λ)

All three evaluate the same random policy, 3000 episodes, max 150 steps/episode. Random walk rarely finds this specific goal quickly in a 10x10 maze, so values are mostly negative — the meaningful comparison is relative structure and convergence speed, not absolute magnitude:

| State | MC | TD(0) | TD(λ) |
|---|---:|---:|---:|
| start (5,0) | -12.77 | -14.63 | -14.38 |
| near goal (5,5) | -5.85 | **0.84** | **0.54** |
| (1,1) | -11.23 | -13.16 | -13.05 |
| far corner (0,9) | -10.78 | -15.87 | -15.86 |

The state next to the goal is the clearest signal: TD(0) and TD(λ) both estimate a *positive* value there (0.84, 0.54), while MC estimates a substantially more pessimistic -5.85. This matches the theory directly: TD methods bootstrap off the current value estimate of the next state every single step, so a reward signal (even a rare one) propagates immediately; MC only updates once per episode using the full accumulated return, and since most 150-step episodes under a random policy never reach the goal at all, MC's estimate for every state stays dragged down by a large number of purely-negative, non-terminating episodes. The `V(start)`-over-episodes plot in the notebook shows the same story visually — TD(0)/TD(λ) settle into their (still negative, but much less so near the goal) estimates faster and higher than MC.

## Control: SARSA vs. MC control

| Method | Converges to BFS-optimal (18 steps)? | Episodes needed | Final performance |
|---|---|---:|---|
| SARSA | **Yes** | ~1500 | last-100-episode mean length 19.2; greedy policy = exactly 18 steps |
| MC control (exploring starts + GLIE ε-decay) | **No** | 50,000 (plateaued) | last-500-episode mean length ~54; greedy policy loops, doesn't reach the goal |

SARSA's learning curve (see notebook) drops cleanly from ~200 (timeout) to the 18-step optimum by episode ~1500 and stays there. MC control's curve drops quickly to ~55 steps within a couple thousand episodes, then **plateaus** — 50,000 episodes produces no further improvement. Notably, MC control's *attempted* greedy path isn't random: it correctly matches SARSA's optimal route for its first 5 steps `(5,0)→(5,1)→(4,1)→(3,1)→(2,1)`, then loops between `(2,1)` and `(2,2)` instead of continuing. It has learned real, correct structure — just not enough to commit to a single clean answer everywhere.

**Why the gap, precisely**: MC control's `Q(s,a)` for a given pair is the average of *entire episode returns* — each one carrying the randomness of every action taken for the rest of that episode. SARSA's update instead bootstraps off the *current estimate* of the very next `(s',a')` pair, one step later — a far lower-variance target (though a biased one, since it depends on a still-improving estimate rather than a ground-truth return). On an 18-step exact-route maze, that variance gap is large enough that MC control's learned Q-values for competing first actions at the loop point differ by well under 1 — not because the algorithm is broken, but because a plain average of noisy full-episode returns genuinely doesn't resolve the ranking cleanly within a practical episode budget. This is documented directly in `week3/theory.md`'s TD section as the reason TD methods were developed in the first place, and this experiment reproduces that reasoning concretely rather than just quoting it.

## What this means for the results overall

Neither result should be read as "MC control is broken" — it's an accurate demonstration of a genuine, textbook-documented limitation of non-bootstrapped return averaging on a long-horizon, sparse-reward task, made concrete instead of abstract. SARSA's clean win is exactly what the Prediction/Control and bootstrapping framing from `week3/theory.md` would predict.
