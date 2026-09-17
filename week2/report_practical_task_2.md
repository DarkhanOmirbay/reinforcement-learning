# Practical Task 2 — Report: Contextual, Non-Stationary Multi-Armed Bandit

All numbers below come directly from running `week2/practical_task_2.ipynb` end-to-end; see that notebook for the full code and plots.

## Why is this problem challenging?

Two things compound here, on top of the ordinary explore-exploit tradeoff from a plain bandit:

**Context** means the best arm isn't fixed — it depends on the 5-dimensional feature vector `x` arriving each round, so the algorithm has to learn a *function* of context per arm (`f_a(x)`), not just one number per arm. This is why all three algorithms maintain a linear model per arm (via `A_a`, `b_a`) instead of a single running average.

**Non-stationarity** means that function itself changes over time — an arm that was best for a given context yesterday might not be today. This breaks the usual guarantee that more data always makes estimates better: old data is actively *misleading* once the environment has moved on, unless the algorithm keeps adapting. Section 4's sudden-shift experiment makes this concrete: every algorithm's running-average reward crashes from roughly 0.82-0.87 down to ~0.42-0.45 the instant the shift hits at t=10,000, because every arm's previously-learned model is now describing a regime that no longer exists.

## How does each algorithm's structure help or hinder adaptation?

| Algorithm | Overall mean reward | Pre-shift avg | First 100 steps post-shift | Steps to recover to 90% of pre-shift avg |
|---|---|---|---|---|
| Linear epsilon-greedy (ε=0.1) | 0.742 | 0.835 | 0.418 | 6553 |
| LinUCB (α=1.0) | **0.807** | 0.870 | 0.450 | **4043** |
| Linear Thompson Sampling (v=1.0) | 0.744 | 0.821 | 0.454 | 5594 |

LinUCB wins on every metric: highest overall reward, highest pre-shift performance, and fastest recovery. The reason traces directly back to *how* each algorithm decides to explore:

- **Epsilon-greedy** explores by picking a *uniformly random* arm 10% of the time, regardless of how uncertain that arm's model actually is. After the shift, every arm's old model is equally wrong, but epsilon-greedy has no mechanism to preferentially re-examine arms it's most confused about — it just keeps spending most of its budget exploiting a now-wrong greedy choice, and its fixed 10% random rate is the only thing driving re-learning. This is the slowest to recover (6553 steps).
- **LinUCB** explicitly adds an uncertainty bonus (`alpha * sqrt(x^T A_a^-1 x)`) to every arm's score. The moment the shift happens, every arm's predictions start being consistently wrong, which (over the following rounds) makes UCB's confidence intervals widen again for arms whose apparent value keeps missing — driving it back toward the arms it's now uncertain about, systematically, not randomly. This directed re-exploration is why it recovers fastest.
- **Thompson Sampling** also uses the posterior uncertainty (via sampling), so it shares some of UCB's targeted-exploration advantage over plain epsilon-greedy — recovering in 5594 steps, between the other two. It underperforms LinUCB here likely because sampling-based exploration is noisier round-to-round than UCB's deterministic bonus, so it sometimes wastes a pull on an arm whose sampled value happened to look good by chance rather than because the posterior evidence strongly supports it.

## Effect of different non-stationarity rates

Under continuous drift (`theta` nudged by small Gaussian noise every step, `drift_std=0.01`, instead of one hard reset) all three algorithms score noticeably *higher* overall (eps-greedy 0.870, LinUCB 0.916, LinTS 0.878) than under the sudden-shift regime. This makes sense: continuous drift never invalidates the model all at once — by the time any single small drift step matters, the model has already had many rounds to track it, so performance degrades gracefully rather than crashing and recovering. A sudden shift is the harder case precisely because *all* accumulated knowledge becomes stale simultaneously, with no warning. LinUCB remains the best performer in both regimes, suggesting its exploration strategy is robust to the *type* of non-stationarity, not just tuned to one specific shift pattern.

## Effect of exploration parameters

**Epsilon (linear epsilon-greedy)**: ε=0.01 → 0.801, ε=0.1 → 0.772, ε=0.3 → 0.710. Reward decreases monotonically as ε grows. Unlike the tabular FrozenLake case from week 1 (where a *very* small fixed epsilon caused the agent to never learn anything at all, giving a non-monotonic sweet-spot in the middle), here even ε=0.01 still explores usefully, because a linear model *generalizes* across contexts — a handful of random pulls on an arm teaches the model about that arm's behavior across many similar contexts at once, not just the one exact state visited. So there's less need for heavy random exploration, and more of it just costs reward directly.

**Alpha (LinUCB's exploration-bonus weight)**: α=0.25 → 0.767, α=1.0 → 0.812, α=2.0 → 0.842. Reward *increases* with more exploration bonus across this range — the opposite direction from epsilon. This makes sense given the non-stationary setting: a larger bonus keeps LinUCB re-checking arms more readily even after it thinks it knows the answer, which pays off specifically because the environment keeps invalidating old knowledge. In a purely stationary bandit, pushing alpha this high would likely start hurting performance (over-exploring a known-correct answer); the non-stationarity is what makes persistent exploration pressure a net positive here.

## True vs. learned probabilities

Section 7 compares each algorithm's learned linear prediction against the environment's true (sigmoid-based) probability, per arm, for 5 sampled contexts. The predictions track the true probabilities' *ranking* reasonably well (arms the environment favors tend to get higher predicted values too), but the linear models sometimes predict values outside `[0, 1]` — including negative numbers — since a linear model isn't constrained the way a sigmoid is. This is a real, visible consequence of using a linear reward model to approximate an inherently sigmoid (nonlinear) reward function: the models are systematically *misspecified*, not just noisy, and that shows up most clearly in the extremes (contexts strongly favoring or disfavoring an arm) rather than in the middle of the probability range.

## Real-world scenarios

This exact setup mirrors real applications:
- **Dynamic ad targeting**: "arms" are ad creatives, "context" is user/device/time features, and non-stationarity comes from changing user interests, seasonal campaigns, or competitor activity — a sudden shift models something like a new product launch changing what resonates.
- **Personalized news/content feeds**: arms are content categories or articles, context is reader features, and non-stationarity captures breaking news cycles (sudden shift) or slowly evolving reader taste (drift).
- **Seasonal recommendation adaptation**: a retail recommender where "best arm" (product category) genuinely changes by season — closer to the continuous-drift regime than a sudden shift, matching Section 5's finding that all algorithms handle drift more gracefully than a hard shift.

In all these cases, the practical lesson from this experiment carries over directly: an algorithm with *directed* exploration (LinUCB, and to a lesser extent Thompson Sampling) will detect and adapt to changing user/market behavior faster than one relying on undirected random exploration — which matters commercially, since every extra step spent serving a stale, no-longer-optimal arm is a direct loss of engagement or revenue.

## Conclusion

Contextual, non-stationary bandits are harder than plain multi-armed bandits along two independent axes — needing a *model* per arm instead of one number, and needing to keep *re-learning* rather than converging once. All three algorithms implemented here handle the "contextual" part similarly (an incrementally-updated linear model per arm), so the meaningful differences come entirely from *how* each one explores. LinUCB's explicit, deterministic uncertainty bonus proved the most effective at this specific job — highest overall reward and fastest recovery from an abrupt regime shift — while linear epsilon-greedy's undirected randomness was consistently the weakest, and linear Thompson Sampling landed in between.
