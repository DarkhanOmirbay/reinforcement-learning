# Week 1 — Theory Notes

Course: Algorithms and Methods of Reinforcement Learning
Topic: Introduction to RL, MDPs, and Q-Learning

*(Filled in progressively as we work through each concept.)*

## Agent-Environment Interaction Loop

At each time step `t`, the agent is in a **state** `s_t`, picks an **action** `a_t`, and the environment responds with a **reward** `r_(t+1)` and a new state `s_(t+1)`. The reward is indexed `t+1` because it's the *result* of the transition that just happened.

**FrozenLake state space**: the grid is 4x4 (16 tiles). A tile at row `r`, column `c` (both 0-indexed) is encoded as a single integer:

```
s = r * 4 + c
```

giving states 0-15, laid out reading left-to-right, top-to-bottom:

| r\c | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| **0** | 0 | 1 | 2 | 3 |
| **1** | 4 | 5 | 6 | 7 |
| **2** | 8 | 9 | 10 | 11 |
| **3** | 12 | 13 | 14 | 15 |

**Action space**: 4 discrete actions — `0=Left, 1=Down, 2=Right, 3=Up`.

**Reward structure** (FrozenLake-v1 default — notably sparse):
- Reaching the goal tile: **+1**
- Falling into a hole: **0** (episode terminates — `done=True`)
- Any ordinary frozen tile: **0**

Falling into a hole isn't penalized directly; it's costly because it **ends the episode**, permanently forfeiting any future chance at the +1 goal reward. This is why RL cares about *return* (total future reward), not just the immediate reward — see below.

**Worked trace example**:

```
t=0: s_0 = 0.  agent picks a_0 = Right  ->  r_1 = 0, s_1 = 1
t=1: s_1 = 1.  agent picks a_1 = Down   ->  r_2 = 0, s_2 = 5
t=2: s_2 = 5.  agent picks a_2 = Down   ->  r_3 = 1, s_3 = 15 (goal), episode ends
```

## Markov Decision Process (MDP)

Everything above — states, actions, rewards, the discount factor — packages into a formal object called a **Markov Decision Process**, defined by the tuple:

```
(S, A, P, R, gamma)
```

- `S`: the set of all possible states (FrozenLake: 16 states, 0-15)
- `A`: the set of all possible actions (FrozenLake: 4 actions, Left/Down/Right/Up)
- `P`: the **transition function** — `P(s' | s, a)`, the probability of ending up in state `s'` given you were in state `s` and took action `a`. This is where `is_slippery` lives:
  - `is_slippery=False` (deterministic): `P(s' | s, a)` is 1 for exactly one `s'` (the tile the action actually points to) and 0 for everything else.
  - `is_slippery=True` (stochastic): the intended direction only happens with some probability; the rest of the probability mass is split across slipping perpendicular to the intended direction. So `P(s' | s, a)` is spread across multiple possible `s'`.
- `R`: the reward function, `R(s, a, s')` — the reward for that transition (for FrozenLake: +1 only for landing on the goal, 0 otherwise).
- `gamma`: the discount factor.

**Markov property**: the defining assumption that makes this whole framework tractable — the future only depends on the *current* state and action, not on the history of how you got there. Formally, `P(s_(t+1) | s_t, a_t)` doesn't need to know `s_(t-1), s_(t-2), ...` — the current state `s_t` already summarizes everything relevant. For FrozenLake, this holds because your position on the grid is all that matters for what happens next; the path you took to get there is irrelevant.

## Return, Discounting, and the Value Function

**Return** `G_t`: total reward accumulated from time `t` onward until the episode ends:

```
G_t = r_(t+1) + r_(t+2) + r_(t+3) + ...
```

For the trace above: `G_0 = r_1 + r_2 + r_3 = 0 + 0 + 1 = 1`, `G_1 = r_2 + r_3 = 1`, `G_2 = r_3 = 1`.

**Discount factor `gamma` (0 <= gamma <= 1)**: future rewards are discounted by how many steps away they are:

```
G_t = r_(t+1) + gamma * r_(t+2) + gamma^2 * r_(t+3) + ...
```

The immediate next reward `r_(t+1)` always keeps full weight (`gamma^0 = 1`); it's *later* rewards whose weight depends on gamma.
- `gamma = 0`: totally myopic — only the very next reward matters, everything after is ignored.
- `gamma` close to 1 (e.g. 0.99): future rewards barely decay — the agent is far-sighted, caring almost as much about long-term consequences as immediate ones.

**Expected value** (the general idea, from a simple gamble example: an 80%-heads/20%-tails coin paying $1/$0): `E[X] = sum over outcomes of (probability of outcome x value of outcome)`. E.g. `0.8 x $1 + 0.2 x $0 = $0.8` — the long-run average payout per play, even though no single play ever actually pays $0.8.

**Value function**: because the stochastic FrozenLake (`is_slippery=True`) means an action doesn't always lead to the same next state (the agent can slip), the return from a state is random. So we define the value of a state as an *expectation* over all the ways things could unfold:

```
v(s) = E[G_t | S_t = s]
```

This is exactly why a frozen tile near the goal has *higher value* than a frozen tile deep in a risky area surrounded by holes: not because any single lucky run couldn't succeed from the risky tile, but because, averaged over many attempts, the near-goal tile reaches the +1 far more often.

## Bellman Equation

The return has a recursive structure: pull the first term out of the sum, and what's left is just the return starting one step later, scaled by `gamma`:

```
G_t = r_(t+1) + gamma*r_(t+2) + gamma^2*r_(t+3) + ...
    = r_(t+1) + gamma * (r_(t+2) + gamma*r_(t+3) + ...)
    = r_(t+1) + gamma * G_(t+1)
```

Taking expectations of both sides gives the **Bellman equation**:

```
v(s) = E[ r_(t+1) + gamma * v(s_(t+1)) | S_t = s ]
```

In words: *the value of a state = the expected immediate reward, plus the discounted value of whatever state you land in next.* This turns an infinite (or long, episodic) sum into a one-step relationship between neighboring states' values — you don't need to replay an entire episode to know a state's value, just the immediate reward and the value of the very next state.

**Concrete check, using our worked trace** (`s_0=0 -> r_1=0 -> s_1=1 -> r_2=0 -> s_2=5 -> r_3=1 -> s_3=15 (goal, terminal)`), with `gamma=1` for simplicity: the terminal/goal state has no future, so `v(s_3) = 0`. Applying the Bellman equation backward from the goal:

```
v(s_2) = r_3 + gamma*v(s_3) = 1 + 1*0 = 1
v(s_1) = r_2 + gamma*v(s_2) = 0 + 1*1 = 1
v(s_0) = r_1 + gamma*v(s_1) = 0 + 1*1 = 1
```

This exactly matches `G_0 = G_1 = G_2 = 1` computed earlier by directly summing rewards — the Bellman equation is just a recursive shortcut for the same quantity, computable one step at a time instead of needing the whole future trajectory up front. This "computable one step at a time" property is precisely what makes Q-learning possible (see below): it can update its estimates after every single step, using only the reward just received and its current estimate of the next state's value, without waiting for the episode to end.

## Q-Learning Update Rule

Q-learning uses a slightly different value function than `v(s)`: the **action-value function** `Q(s, a)` — the expected return if you're in state `s`, take action `a` *right now*, and then follow the optimal policy afterward:

```
Q(s, a) = E[ r_(t+1) + gamma * max_(a') Q(s_(t+1), a') | S_t = s, A_t = a ]
```

This is the Bellman *optimality* equation for `Q`. The `max_(a')` term is the key idea: whatever state you land in next, assume you'll act optimally (pick the best available action) from there onward — regardless of which action your *exploration* strategy actually happens to pick next. This is why Q-learning is called **off-policy**: the action you actually take next (chosen via epsilon-greedy, see below) can differ from the action assumed in the update target (the greedy/max one). The agent can explore randomly while still learning about the optimal policy.

Since we don't know the true `Q(s,a)` values up front, Q-learning maintains a table of *estimates* and nudges them toward the Bellman-optimality relationship after every step, using a **learning rate `alpha`** (`0 < alpha <= 1`) to control how big a step to take:

```
Q(s_t, a_t)  <-  Q(s_t, a_t)  +  alpha * [ r_(t+1) + gamma * max_(a') Q(s_(t+1), a')  -  Q(s_t, a_t) ]
```

Breaking down the bracketed term (the **TD error**, "temporal-difference error"):
- `r_(t+1) + gamma * max_(a') Q(s_(t+1), a')` is the **TD target** — a fresh, one-step-lookahead estimate of what `Q(s_t, a_t)` should be, built from the reward just observed plus the current estimate of the best possible value from the next state.
- Subtracting the current `Q(s_t, a_t)` gives the error between "what we currently believe" and "what the new evidence suggests."
- Multiplying by `alpha` and adding it back nudges the estimate partway toward the new target — `alpha` close to 0 means slow, cautious updates; `alpha` close to 1 means the new estimate almost entirely overwrites the old one each time.

Over many episodes, repeating this update for every `(s, a)` pair visited causes the `Q`-table to converge toward the true optimal `Q`-values, from which the optimal policy is simply: in state `s`, pick `a = argmax_a Q(s, a)`.

## Epsilon-Greedy Exploration

If the agent always picked `argmax_a Q(s,a)` (purely greedy), it would only ever act on its *current* (possibly wrong, especially early on) estimates, and might never discover that some untried action actually leads to a better outcome. This is the **exploration vs. exploitation trade-off**: explore to discover better options vs. exploit what's already known to work.

**Epsilon-greedy** is the simplest standard solution: given a state `s` and an exploration probability `epsilon` (`0 <= epsilon <= 1`):
- with probability `epsilon`: pick a **random** action (explore)
- with probability `1 - epsilon`: pick `argmax_a Q(s,a)`, the action with the highest current estimated value (exploit)

Typically `epsilon` starts high (e.g. close to 1, so training begins with lots of exploration while the Q-table is still uninformed) and decays over episodes toward a small value (so the agent increasingly exploits what it has learned as its estimates become more reliable). `epsilon` is one of the required hyperparameters in the assignment, alongside `alpha`, `gamma`, number of episodes, and max steps per episode.

**What happens at the extremes** (report question):
- **`epsilon` too small** (rarely explores): if the Q-table is still inaccurate (e.g. early in training), the agent confidently keeps repeating whatever action looked slightly better by chance, and may never discover a genuinely better path. Risk: getting stuck on a suboptimal policy.
- **`epsilon` too large** (explores constantly, e.g. fixed near 1): the agent essentially acts randomly regardless of what it has learned. Good for broad coverage early on, but if kept high forever, the agent never actually *uses* its learned Q-values, so performance stays poor even after the Q-table becomes accurate. Risk: never reliably converging to good behavior even though it "knows" the answer.

This is why decaying `epsilon` (high -> low over episodes) is standard: broad exploration while uninformed, increasing trust in the learned policy as training progresses.
