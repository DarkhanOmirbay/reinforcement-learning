# Practical Task 1 — Report: Q-Learning from Scratch on FrozenLake

All numbers below come directly from running `week1/practical_task_1.ipynb` end-to-end; see that notebook for the full code, plots, and raw output.

## What does the Q-table represent?

The Q-table is a 16x4 array holding the current estimate of `Q(s,a)` for every state-action pair: the expected total discounted future reward if the agent is in state `s`, takes action `a` right now, and then follows the optimal policy afterward. It starts at all zeros (no knowledge) and is updated one step at a time via the Q-learning rule; once trained, the optimal action in any state is simply the column with the highest value in that state's row (`argmax`). Traced from the start state, the learned policy correctly threads around all four holes to the goal — see Section 4 of the notebook.

## Why is exploration necessary?

If the agent always picked the current best-known action (pure exploitation), it would never test alternatives, so a wrong early belief about which action is best could persist forever. Exploration — occasionally taking a random action — is what lets the agent discover that some untried action actually leads somewhere better. The exploration experiment below shows this isn't just theoretical: with almost no exploration, the agent genuinely never learned anything at all.

## What happens when epsilon is too high or too low?

Section 5's exploration experiment used three **fixed** (non-decaying) epsilon values, holding alpha and gamma at baseline:

| epsilon | success rate (last 100 episodes) |
|---|---|
| 0.05 | **0.00** |
| 0.30 | **0.58–0.65** (plateau, noisy) |
| 0.70 | **0.15–0.25** (plateau, noisy) |

This is a clean, non-monotonic result: too little exploration (0.05) means the agent almost never tries anything other than its initial (uninformed, all-zero) policy, so it never discovers the path to the goal at all — 0% success across all 5000 episodes. Too much exploration (0.7) means even once the Q-table has learned a good policy, 70% of actions are still random, so the agent frequently wanders off the correct path or falls into a hole by chance — capping performance well below what the Q-table actually "knows." The middle value (0.3) does best, balancing enough randomness to have originally discovered the goal with enough exploitation to reliably follow the learned path afterward. This is exactly why decaying epsilon (used in the baseline, Section 4) works better than any single fixed value: it gets the benefit of high exploration early and low exploration later, instead of being stuck with one tradeoff for the whole run.

## What effect does gamma have?

| gamma | success rate (last 100 episodes) |
|---|---|
| 0.80 | 0.98 |
| 0.99 | 0.99 |

The effect here is small, because the successful path to the goal is short (around 6 steps), and `0.8^6 ≈ 0.26` — still enough of the +1 reward signal survives the discounting to propagate backward through the Bellman updates and reach earlier states. Gamma's effect would likely be far more visible on a larger grid (e.g. 8x8 FrozenLake) where the path to the goal is much longer: a low gamma would cause the reward signal to decay to near-zero before it reaches states many steps from the goal, making it much harder for those early states to learn a useful value at all.

## Why is stochastic FrozenLake more difficult?

| environment | episodes | success rate (last 100 episodes) |
|---|---|---|
| deterministic (`is_slippery=False`) | 5000 | 0.99–1.00 |
| stochastic (`is_slippery=True`) | 20000 (4x more, slower epsilon decay) | 0.66–0.70 |

With `is_slippery=True`, an action doesn't reliably lead to the intended tile — the agent can slip perpendicular to the direction it chose. This means the transition function `P(s'|s,a)` spreads probability across multiple possible next states instead of being certain, so even the *optimal* policy can still slip into a hole purely by chance. That puts a hard ceiling on achievable success rate well below 100% — no amount of training removes the inherent randomness of the ice itself. It also means each `(s,a)` pair needs many more visits before its Q-value estimate is reliable, since the actual outcome varies run to run even with the same action — which is exactly why the value function had to be defined as an *expectation* over outcomes (see `theory.md`), and why 4x more training episodes were needed just to reach a lower ceiling.

## Which AI suggestions were actually useful?

The most useful AI contribution was catching a real bug: an early version of the training loop had `epsilon = 1.0` fixed with no decay. Since `np.random.rand()` draws from `[0, 1)`, the condition `< epsilon` was always true, meaning the exploit branch of `choose_action` (`np.argmax(Q[state])`) could never execute — the agent would have acted 100% randomly for all 5000 episodes no matter what the Q-table learned. Adding per-episode epsilon decay (`epsilon_start=1.0 -> epsilon_min=0.01`, decayed over episodes) fixed this, and the effect was immediately visible in the data: success rate went from ~3% (first 100 episodes) to ~99% (last 100 episodes) with a clear rising learning curve, versus what would have been a flat, non-improving curve otherwise. See the AI Interaction Log (Section 7) for the full exchange.

## Did Claude make any incorrect or questionable suggestions?

Yes — the AI-suggested improvement (Section 6) was optimistic Q-table initialization (`Q0 = 1.0` instead of `0.0`), reasoning that untried actions would look artificially attractive and get explored earlier, independent of epsilon. This is a legitimate, well-known RL technique in general, but tested experimentally here against the zero-init baseline (same hyperparameters otherwise), it provided **no real benefit**: both reached the same final ~99% success rate, and optimistic init actually reached the 90%-success milestone slightly *later* (episode 2047) than zero-init (episode 1982). The likely reason: FrozenLake's state space is tiny (16 states), and epsilon-decay alone already explores it thoroughly enough that the extra exploration pressure from optimistic initialization was redundant — and the optimistic bias took a few extra episodes to "unlearn" before Q-values could settle to accurate levels. This is a good concrete example of why AI suggestions need experimental verification rather than being trusted at face value, even when the underlying reasoning sounds correct.

## Reflection: what skills does the researcher still need, if AI can generate the whole implementation in seconds?

Generating code is not the same as knowing whether it's correct. Concretely, from this assignment: the `epsilon=1.0` bug produced code that *ran without error* and *looked reasonable* at a glance — you needed to understand what `epsilon` and `np.random.rand()`'s range actually mean to realize the exploit branch was dead code. Without that conceptual understanding of epsilon-greedy, nothing about the code itself would have flagged the problem. Similarly, recognizing that a flat, non-improving reward curve is a red flag (rather than "FrozenLake is just hard") requires knowing what a *working* learning curve should look like in the first place.

Beyond spotting bugs, this assignment needed: designing experiments that actually isolate one variable at a time (holding alpha/gamma fixed while sweeping epsilon, and vice versa); choosing a meaningful comparison metric (e.g., "first episode reaching 90% rolling success" to compare convergence speed, not just final performance); and being willing to report a negative result honestly (the optimistic-init experiment) rather than reshaping the story to make an AI suggestion look successful. None of that is something an AI-generated code block does on its own — it requires the researcher to already understand the theory well enough to know what evidence would prove an implementation right or wrong, and the discipline to actually go check.
