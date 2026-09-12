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

*(to be filled in once formalized: the tuple (S, A, P, R, gamma) and the Markov property)*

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

## Q-Learning Update Rule

## Epsilon-Greedy Exploration
