# Week 3 — Theory Notes

Course: Algorithms and Methods of Reinforcement Learning
Topic: Dynamic Programming (Lecture 4), Monte Carlo Methods (Lecture 5), Temporal-Difference Learning & SARSA (Lecture 6)

The MDP tuple, the Bellman equation, Q-learning's TD update, and epsilon-greedy are already covered in `week1/theory.md` — not re-derived here. Value Iteration's mechanics were already implemented in `assignment1/assignment1.ipynb`. This file focuses on what's genuinely new: the Dynamic Programming Prediction/Control framing, Monte Carlo methods (entirely new), and TD(0)/TD(lambda)/SARSA (new beyond the TD update rule itself).

## Dynamic Programming: Prediction vs Control

Dynamic Programming (DP) solves an MDP by breaking it into overlapping sub-problems and reusing solved sub-problems, rather than solving each one independently — exactly the idea already used implicitly in the Bellman equation (week 1): "the value of a state is the immediate reward plus the value of the next state," which lets you build up V(s) for every state without recomputing full trajectories from scratch each time.

Solving an MDP `(S, A, P, R, gamma)` splits into two distinct jobs:

- **Prediction**: given a fixed policy `pi`, find its value function `v_pi(s)` — "how good is this policy?" Uses the **Bellman Expectation Equation**:
  ```
  v_(k+1)(s) = sum_a pi(a|s) * ( R(s,a) + gamma * sum_s' P(s'|s,a) * v_k(s') )
  ```
  applied iteratively across *every* state each sweep (called **synchronous backups**), starting from an arbitrary `v_0` and converging to `v_pi`.
- **Control**: find the *optimal* value function and optimal policy — "what's the best possible policy?" This is what Value Iteration (already implemented in `assignment1`) does, via the **Bellman Optimality Equation**:
  ```
  V(s) = max_a [ R(s,a) + gamma * sum_s' P(s'|s,a) * V(s') ]
  ```
  the `max_a` (instead of prediction's `sum_a pi(a|s)`) is the whole difference — instead of averaging over whatever the policy happens to do, control always takes the best available action.

This Prediction/Control split is a recurring theme for the rest of the course: Monte Carlo and TD methods below each have both a *prediction* variant (evaluate a given policy) and a *control* variant (find a good policy) — same underlying idea, different question being asked.

**Stochastic vs. deterministic transition models**: when `P(s'|s,a)` puts probability on multiple possible next states (stochastic, e.g. week 1's slippery FrozenLake or `assignment1`'s wrong-movement model), the `sum_s' P(s'|s,a) V(s')` term genuinely sums over several terms. When the environment is deterministic, `P(s'|s,a)` is 1 for exactly one `s'`, so the sum collapses to a single term — this is exactly the same distinction already used throughout `assignment1`.

**Convergence conditions for Value Iteration**: finite state space, finite action space, and `gamma < 1`. Under these conditions the iteration provably converges to the unique optimal value function `V*(s)`, from which the optimal policy is `pi*(s) = argmax_a Q(s,a)`.

## Monte Carlo Methods

Monte Carlo (MC) methods learn `v_pi(s)` (or `q_pi(s,a)`) directly from **complete episodes of experience**, with no knowledge of `P` or `R` required — the core idea is simply **value = mean return**: play out full episodes under policy `pi`, and average the actual returns observed after visiting each state. Because this needs an actual final return `G_t`, MC only works for **episodic** tasks where every episode terminates.

Recall from week 1: `G_t = R_(t+1) + gamma*R_(t+2) + ... + gamma^(T-1)*R_T` (total discounted reward to the end of the episode) and `v_pi(s) = E[G_t | S_t=s]`. MC policy evaluation replaces this *expectation* with an **empirical mean** over observed episodes — no model of the environment needed, unlike DP.

**First-visit vs. every-visit MC**: within a single episode, a state can be visited more than once.
- **First-visit MC**: only the *first* time `s` is visited in an episode counts — increment `N(s)`, add that visit's return `G_t` to `S(s)`, estimate `V(s) = S(s)/N(s)`.
- **Every-visit MC**: *every* visit to `s` in the episode counts toward the average, not just the first.
- Both converge to the true `v_pi(s)` as `N(s) -> infinity`, by the law of large numbers (same convergence argument as week 2's bandit sample-average).

**MC prediction algorithm** (first-visit): generate a full episode under `pi`, then walk *backward* through it accumulating the return `G <- gamma*G + R_(t+1)`, and for each state's first occurrence, record `G` into `Returns(s)` and set `V(s)` to the average. Walking backward is what makes the discounted-return accumulation simple — by the time you reach the start of the episode, `G` already holds the full discounted sum of everything after it.

**MC control (on-policy, epsilon-soft)**: same idea, but tracking `Q(s,a)` (state-action pairs) instead of `V(s)`, so a policy can actually be extracted without needing a model. After updating `Q(S_t,A_t)` from the episode's returns, the policy is nudged toward the greedy action `A* = argmax_a Q(S_t,a)`: probability `1 - epsilon + epsilon/|A(s)|` on `A*`, probability `epsilon/|A(s)|` on every other action. This is the same epsilon-greedy exploration idea from week 1/2, just used here to keep the *policy itself* soft (never fully deterministic) so every action keeps getting sampled, which MC control needs since it only learns from actions it actually observes being taken.

**Constant-alpha MC**: instead of a true running average (`V(s) = S(s)/N(s)`), update with a fixed step size: `V(S_t) <- V(S_t) + alpha*[G - V(S_t)]` — the same incremental-update shape seen in week 1's Q-learning and week 2's bandit updates, trading the sample-average's guaranteed convergence (on stationary problems) for the ability to keep adapting if the underlying values drift.

## Temporal-Difference Learning

TD learning is positioned explicitly as a **hybrid of MC and DP**:
> "TD methods combine the sampling of Monte Carlo with the bootstrapping of DP — in MC the target is an estimate because it's a sample return, not a true expectation; in DP the target is an estimate because the *next state's value* is itself only an estimate (bootstrapping); TD's target is an estimate for **both** reasons at once."

Concretely, compare the two update rules directly:
```
MC update:  V(S_t) <- V(S_t) + alpha*[ G_t                      - V(S_t) ]
TD update:  V(S_t) <- V(S_t) + alpha*[ R_(t+1) + gamma*V(S_(t+1)) - V(S_t) ]
```
MC waits for the *actual* full return `G_t` (only available once the episode ends). TD instead uses `R_(t+1) + gamma*V(S_(t+1))` — one real reward, plus the *current estimate* of the next state's value — as a stand-in target, available immediately after a single step. This is exactly the Bellman-equation-as-update-rule idea from week 1, generalized: TD(0) is a **1-step** lookahead; MC is effectively an **infinity-step** lookahead (wait for the whole episode); DP's Bellman expectation backup is the same 1-step idea but using the *true* model instead of a sampled transition.

**TD(0) prediction algorithm**: initialize `V(s)` arbitrarily (terminal states at 0); each step, take an action, observe `(R, S')`, and immediately update `V(S) <- V(S) + alpha*[R + gamma*V(S') - V(S)]`, then move on (`S <- S'`) — no need to wait for the episode to finish, unlike MC.

**TD(lambda) and eligibility traces**: TD(0) only credits the *immediately preceding* state for a new observation; TD(lambda) spreads credit back across recently-visited states too, controlled by `lambda in [0,1]`. The lambda-return blends all the n-step returns:
```
L_t = (1-lambda) * sum_(n=1 to inf) lambda^(n-1) * G_t^(t+n)
```
implemented efficiently via an **eligibility trace** `E(s)` per state — a decaying record of "how recently and how often was this state visited": `E(s) <- gamma*lambda*E(s)` every step (decay), plus a boost when `s` is the current state (accumulating: `E(S) += 1`; dutch: `E(S) <- (1-alpha)*E(S) + 1`; replacing: `E(S) <- 1`). Every state is then updated in proportion to its trace: `V(s) <- V(s) + alpha * delta * E(s)` for *all* `s`, where `delta = R + gamma*V(S') - V(S)` is the same TD error as TD(0). `lambda=0` recovers exactly TD(0) (only the current state has nonzero trace); `lambda=1` recovers something close to MC (credit spreads all the way back through the episode).

## SARSA: On-Policy TD Control

TD(0)/TD(lambda) as shown above are **prediction only** — they evaluate a fixed policy's `V(s)`, with no policy improvement. SARSA is TD's **control** counterpart: instead of `V(s)`, it learns `Q(s,a)`, using the actual *quintuple* of events that gives the algorithm its name: `(S_t, A_t, R_(t+1), S_(t+1), A_(t+1))`.

```
Q(S_t, A_t) <- Q(S_t, A_t) + alpha*[ R_(t+1) + gamma*Q(S_(t+1), A_(t+1)) - Q(S_t, A_t) ]
```

Each step: in state `S`, an epsilon-greedy policy derived from `Q` picks action `A`; take it, observe `(R, S')`; **pick the next action `A'`** the same way (epsilon-greedy from `Q`); update using that *actual* `A'`; then `S<-S'`, `A<-A'`.

## SARSA vs. Q-Learning

Week 1 already covered Q-learning's update rule and its off-policy character; here's the precise, side-by-side contrast now that SARSA is fully derived:

```
SARSA:      Q(S,A) <- Q(S,A) + alpha*[ R + gamma*Q(S',A')      - Q(S,A) ]   (A' = actually chosen next action)
Q-learning: Q(S,A) <- Q(S,A) + alpha*[ R + gamma*max_a Q(S',a) - Q(S,A) ]   (best possible next action)
```

One substitution — `Q(S',A')` vs. `max_a Q(S',a)` — is the entire difference:
- **SARSA is on-policy**: it updates using the value of the action its *own* (exploring, epsilon-greedy) policy actually picked next. It learns the value of the policy it is actually following, exploration included — so it "knows" its own exploratory mistakes are part of its behavior and factors that in. This tends to make SARSA learn a *safer* policy in environments with risk (e.g. near a cliff/hole), since an occasional random exploratory step into danger gets reflected in the learned values.
- **Q-learning is off-policy**: it updates using the value of the *best possible* next action, regardless of what its exploring policy actually does next. It learns the optimal policy's values directly, even while behaving epsilon-greedily — this is why week 1's Q-learning agent could learn a fully deterministic optimal FrozenLake policy even though it trained with substantial random exploration.
- SARSA "uses Policy Iteration" in spirit (evaluate the current behavior policy, then it naturally improves as `Q` and the epsilon-greedy policy derived from it improve together); Q-learning "uses Value Iteration" in spirit (always bootstraps toward the optimal `Q*` directly, regardless of current behavior).
