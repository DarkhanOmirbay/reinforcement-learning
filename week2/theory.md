# Week 2 — Theory Notes

Course: Algorithms and Methods of Reinforcement Learning
Topic: Multi-Armed Bandits (Lecture 2), MDP/Bellman extension (Lecture 3)

MDP/Bellman basics (the MDP tuple, the Bellman equation, the Q-learning TD update, epsilon-greedy) were already covered in `week1/theory.md` — this file briefly confirms those and focuses on what's new: bandits, and the broader RL algorithm landscape.

## Multi-Armed Bandit Problem

A multi-armed bandit is a *simplified* RL problem: there is **no state**. At every time step the agent just picks one of `k` arms (actions) `a in {1, ..., k}`, and each arm has its own fixed, unknown reward distribution. Pulling arm `a` at time `t` gives a reward `R_t` sampled from that arm's distribution — nothing else changes as a result (unlike FrozenLake, where the action also moves you to a new state). Only the reward for the arm actually pulled is observed; the rewards of unpulled arms stay unknown ("bandit feedback").

The goal is to maximize total reward over a finite number of pulls, which requires balancing **exploration** (trying arms to learn their true value) against **exploitation** (pulling the best-known arm). This is exactly the same explore/exploit tension seen in Q-learning's epsilon-greedy — but here it's the *entire* problem, since there's no state/transition structure to reason about at all.

Formally: each arm `a` has a true expected value `q*(a) = E[R_t | A_t = a]`. The agent maintains an estimate `Q_t(a)` and wants `Q_t(a) ≈ q*(a)` for every arm, using only the history of arms pulled and rewards seen so far.

## Action-Value Methods & Incremental Updates

The natural estimate for `q*(a)` is the **sample average** of rewards observed so far when `a` was chosen:

```
Q_t(a) = (sum of rewards when a was taken before t) / (number of times a was taken before t)
```

(defined as 0 if `a` has never been tried; by the law of large numbers, this converges to `q*(a)` as the number of samples grows).

Computing this naively would require storing every past reward. There's a neat trick to update it **incrementally**, one reward at a time, using only the previous estimate and a count. If `Q_n` is the average of the first `n-1` rewards for an arm, and `R_n` is the n-th new reward, then:

```
Q_(n+1) = Q_n + (1/n) * [R_n - Q_n]
```

This is the same shape as the Q-learning update from week 1 — `NewEstimate <- OldEstimate + StepSize * [Target - OldEstimate]` — just with `1/n` as the step size instead of a fixed `alpha`, and `R_n` (the observed reward) as the target instead of a TD target. `(1/n)` naturally shrinks over time as more samples accumulate (later rewards move the average less), which is appropriate for a **stationary** bandit (true reward distributions don't change). For a **non-stationary** bandit (true values drift over time), a fixed step size `alpha` is used instead, which keeps weighting recent rewards more heavily rather than averaging over the entire history equally.

## Epsilon-Greedy in the Bandit Setting

Same idea as week 1: with probability `epsilon`, pick a random arm (explore); otherwise pick `argmax_a Q_t(a)` (exploit). The key experimental result from the lecture's "10-armed testbed" (2000 randomly generated bandit problems, 1000 pulls each, averaged): pure greedy (`epsilon=0`) improves fastest at first but plateaus early, getting permanently stuck on a suboptimal arm whenever its first few samples happened to look good by chance. `epsilon=0.1` and `epsilon=0.01` both keep exploring and eventually overtake greedy — `0.1` faster short-term, `0.01` slower to improve but *very* close to `0.1`'s performance long-term, since it wastes fewer pulls on already-known-suboptimal arms once the estimates are accurate. This mirrors exactly what was found experimentally with FrozenLake's fixed-epsilon sweep in week 1 (eps=0.05 got stuck, eps=0.3 did best, eps=0.7 was worse than 0.3) — same underlying tradeoff, different problem.

## Optimistic Initial Values

Instead of (or alongside) epsilon-greedy, you can encourage exploration by **initializing `Q_1(a)` optimistically** — e.g. `Q_1(a) = 5` when true rewards are around 0-1. Since every arm now looks "better than expected" until it's actually tried, even a purely greedy policy (`epsilon=0`) ends up trying every arm early on, because trying an arm and getting a realistic (lower) reward makes that arm look worse relative to the still-inflated, untried alternatives — so the agent keeps shifting to whatever still looks best, which cycles through arms. This is exactly the technique tested as week 1's "AI-suggested improvement" (`Q0=1.0` instead of `0.0` on FrozenLake) — there, it didn't help much, because FrozenLake's epsilon-decay already explored thoroughly on its own. The bandit testbed shows the technique in the setting it's actually designed for: a *fixed*, low epsilon (or none at all) where extra built-in exploration pressure has more room to matter. One caveat from the lecture: this bias is temporary for sample-average updates (washes out once every action's been tried), but *permanent* for a fixed step size `alpha` (never fully forgotten) — so it's best suited to stationary problems and early-training exploration, not a permanent fix.

## Upper-Confidence-Bound (UCB) Action Selection

Epsilon-greedy explores *indiscriminately* — a random arm, regardless of how much is already known about it. UCB instead prefers arms whose value estimate is both promising **and** uncertain:

```
A_t = argmax_a [ Q_t(a) + c * sqrt( ln(t) / N_t(a) ) ]
```

`N_t(a)` = number of times arm `a` has been picked so far; `c > 0` controls how much to weight uncertainty. The square-root term is large when `N_t(a)` is small (arm rarely tried — high uncertainty, worth investigating) and shrinks as `N_t(a)` grows (arm well understood already). The `ln(t)` in the numerator means the uncertainty bonus grows slowly over time for arms that keep being neglected, eventually forcing even a consistently-mediocre-looking arm to get re-checked occasionally — guaranteeing every arm keeps getting *some* attention, unlike epsilon-greedy, where an arm could unluckily just never get selected by the random draws. On the 10-armed testbed, UCB (c=2) outperforms epsilon-greedy (eps=0.1) on average reward, precisely because its exploration is targeted rather than uniform-random.

## Return, Policy, Value — the Decision-Making Trio

Lecture 3 frames "how does the agent pick an action" around three linked concepts, which is a useful lens even though the underlying math (return, Bellman equation) is exactly what was already derived in week 1:

- **Return**: `G_t = R_t + gamma*R_(t+1) + gamma^2*R_(t+2) + ...` — total discounted future reward from a point in a trajectory (same formula as week 1, R-indexing shifted by one slide-convention but identical concept).
- **Policy**: the strategy that maps states to actions — either **deterministic** (`pi(s) = a`, always the same action for a state) or **stochastic** (`pi(a|s)` = a probability distribution over actions for a state, e.g. epsilon-greedy is technically a stochastic policy: probability `1-epsilon + epsilon/k` on the greedy action, `epsilon/k` on each other action).
- **Value**: the *expected* Return if the agent starts from a state (or state-action pair) and follows a given policy from then on — same `v(s) = E[G_t | S_t=s]` from week 1, just now explicitly tied to "under policy pi," i.e. `v_pi(s)`.

Two related value functions: **State-Value** `V(s)` (expected return from a state, under a policy) and **State-Action Value** `Q(s,a)` (expected return from taking a specific action in a state, then following the policy after) — this is exactly the `v(s)` vs `Q(s,a)` distinction from week 1's theory, now named alongside Return and Policy as the three things that let you evaluate and compare policies. The **optimal policy** `pi*` is simply whichever policy achieves the highest value in every state — and since value functions let you numerically compare any two policies, finding the optimal policy reduces to a search/optimization problem over value functions (exactly what Value Iteration, covered in Assignment 1, and Q-learning, covered in week 1, both do — via different mechanisms).

## Model-Based vs Model-Free

This distinction is about whether the agent **knows** the environment's transition function `P(s'|s,a)` and reward function `R(s,a,s')` in advance:

- **Model-based**: the agent has (or builds) an explicit model of `P` and `R`, and can plan using it directly — e.g. chess programs that know the full rules and can simulate ahead. Dynamic Programming methods (Value Iteration, Policy Iteration — used in Assignment 1's MDP part) are model-based: they require `P` and `R` to be known upfront to compute the Bellman update.
- **Model-free**: the agent only learns from actually interacting with the environment — trying an action and observing what happens (next state, reward), without ever being told `P` or `R` directly. **Q-learning, which was implemented from scratch in week 1, is model-free** — the update rule only ever uses the observed `(s, a, r, s')` tuple from a real step, never an assumed transition probability.

The lecture's framing: "most interesting real-world problems are model-free control problems" — this is the practical reason Q-learning, Deep Q-Networks, policy gradient methods, etc. dominate applied RL: you usually don't have (or can't fully specify) an accurate model of the environment's dynamics.

## Policy-Based vs Value-Based

A second, independent axis, about *what the algorithm actually outputs and learns*:

- **Value-based**: learn a value function (e.g. `Q(s,a)`) first, and derive the policy indirectly from it (`pi(s) = argmax_a Q(s,a)`). **Q-learning is value-based** — everything learned is stored in the Q-table; the "policy" is just reading off the best column each state.
- **Policy-based**: learn the policy directly — e.g. a table or function `pi(a|s)` whose probabilities get adjusted based on whether an action led to good or bad outcomes, without necessarily maintaining an explicit value table at all (Policy Gradient methods).
- Some methods are both (Actor-Critic): a policy ("actor") and a value function ("critic") learned together, the critic's value estimates used to improve the actor's policy updates.

## RL Algorithm Taxonomy

The lecture organizes model-free algorithms along "what it outputs" (State Value / State-Action Value / Policy) x "when it updates" (every step vs. only at the end of an episode) x "how far it looks" (one step vs. multi-step):

| Algorithm | Output | Update frequency | Update basis |
|---|---|---|---|
| Monte Carlo Prediction | State Value | End of episode | Actual (full) Return |
| TD(0) | State Value | Every step | 1-step TD error |
| TD(lambda) | State Value | Every step | N-step weighted TD error |
| Monte Carlo Control | State-Action Value | End of episode | Actual (full) Return |
| Sarsa | State-Action Value | Every step | 1-step TD error (on-policy) |
| **Q-Learning** | State-Action Value | Every step | 1-step TD error, using **max** over next actions (off-policy) |
| Deep Q-Networks | State-Action Value | Every step | Same as Q-learning, with a neural network instead of a table |
| Policy Gradient | Policy | End of episode | Return-based |
| Actor-Critic | Policy + Value | Every step | Advantage-based (critic corrects the actor) |

**Where week 1's Q-learning sits in this landscape**: model-free, value-based, state-action-value output, updates every step using a 1-step TD error with a max over next-state actions (which is what makes it off-policy, as already derived in week 1's theory — the update target assumes the greedy next action regardless of what epsilon-greedy actually picks next). Sarsa is the closest relative — nearly identical update rule, except it uses the Q-value of the action *actually* taken next (on-policy) instead of the max over all next actions.

**Sarsa vs Q-learning — the one-symbol difference worth remembering**: Sarsa's update is `Q(S,A) <- Q(S,A) + alpha*(R + gamma*Q(S',A') - Q(S,A))` where `A'` is the action *actually* selected next (by the same epsilon-greedy policy generating behavior) — On-policy. Q-learning's update instead uses `max_a' Q(S',a')` — the best possible action from `S'`, regardless of what gets picked next — Off-policy. This single substitution is why Q-learning can learn the optimal policy even while behaving epsilon-greedily (exploring), while Sarsa learns the value of the policy it's *actually following*, exploration included.
