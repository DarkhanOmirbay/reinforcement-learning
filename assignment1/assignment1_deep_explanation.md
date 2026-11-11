# Assignment 1: complete conceptual and code explanation

This is a study companion to [`assignment1.ipynb`](assignment1.ipynb). Open the notebook beside this file and follow the cell numbers below. The assignment asks you to connect multi-armed bandits (MABs), Markov decision processes (MDPs), Bellman optimality, and Value Iteration through a delivery robot example. The point is to understand **what each line computes, why it is needed, and what the outputs mean**.

## 0. The big picture and notation

In reinforcement learning, an agent chooses an action, receives a reward, and tries to maximize reward over time. The important distinction in this assignment is whether an action changes the situation in which the next decision is made.

- In **Part 1**, choosing a delivery route is a bandit pull. The robot chooses one of five routes, receives one noisy reward, and is back in the same decision situation for the next pull. There is no position to track.
- In **Parts 2-4**, the robot moves among locations. Its next decision depends on its new location. This is an MDP.
- **Part 6** changes motor reliability to see how transition uncertainty affects the best achievable return.

Notation used throughout:

| Symbol | Meaning here |
|---|---|
| $t$ | Decision time or bandit pull number. |
| $a$ | An arm in the bandit, or a direction in the MDP. The context determines which. |
| $s,s'$ | Current and next robot locations. |
| $R_t$ | Observed reward at bandit time $t$. |
| $\mu_a$ | True mean reward of arm $a$; known to the simulator but hidden from the agent. |
| $Q(a)$ or `Q[a]` | The agent's estimate of $\mu_a$. |
| $N(a)$ or `N[a]` | Number of times arm $a$ has been selected. |
| $P(s'\mid s,a)$ | Probability of reaching $s'$ after choosing $a$ in $s$. |
| $R(s,a,s')$ | Immediate reward for that transition. |
| $\gamma$ | Discount factor, here $0.9$. |
| $V^*(s)$ | Maximum expected discounted future reward starting at $s$. |
| $\pi^*(s)$ | Action that achieves the maximum at state $s$. |

The bandit task is **learning from samples**: the means are hidden from the agent. The navigation task is **planning with a specified model**: the code builds $P$ and $R$ explicitly, then computes an optimal policy. Value Iteration here is not Q-learning and does not learn the transition model from experience.

## 1. Bandit simulator and agents (cells 2-4)

### Imports (cell 2)

`import numpy as np` provides arrays, random sampling, logarithms, square roots, and array reductions. `import matplotlib.pyplot as plt` provides plots. The alias `np` is conventional Python shorthand for NumPy.

### Simulator constants and `pull` (cell 4)

```python
TRUE_REWARDS = np.array([1.0, 1.5, 2.2, 0.8, 1.8])
N_ARMS = len(TRUE_REWARDS)
OPTIMAL_ARM = int(np.argmax(TRUE_REWARDS))
ITERATIONS = 2000
N_TRIALS = 200

def pull(arm, rng):
    return rng.normal(TRUE_REWARDS[arm], 1.0)
```

- `TRUE_REWARDS` holds the five actual expected rewards $\mu_0,\ldots,\mu_4$. These are part of the *simulator*. None of the agent classes reads this array when selecting actions.
- `N_ARMS` evaluates to 5. `np.argmax` returns index 2 because $2.2$ is the largest mean. Python uses zero-based indices: arm 2 is the **third** route. `int(...)` converts a NumPy integer to a Python integer.
- `ITERATIONS = 2000` means each agent makes 2,000 choices in one trial. `N_TRIALS = 200` means each method is run independently 200 times; the assignment asks for at least 20.
- `pull(arm, rng)` samples $R_t\mid A_t=a\sim\mathcal N(\mu_a,1^2)$. The first argument to `normal` is the mean, and the second is the **standard deviation** 1. Thus the variance is also 1 here. An arm with mean 1.0 can occasionally return more than an arm with mean 2.2 because individual observations are noisy.

The best possible expected reward from always choosing the truly best arm is $2.2$ per pull. A uniformly random arm has expected reward

$$
\frac{1.0+1.5+2.2+0.8+1.8}{5}=1.46.
$$

This gives a useful check: the notebook's random baseline reports 1.462, close to 1.46.

### Shared agent interface

Each class has `select()` and `update(arm, r)`. `select` chooses an arm using information currently available to the agent. `update` processes the reward obtained after the pull. This common interface lets `run_bandit_trial` test all three methods with the same loop.

### `RandomBandit`

```python
class RandomBandit:
    def __init__(self, k, rng):
        self.k = k
        self.rng = rng

    def select(self):
        return int(self.rng.integers(self.k))

    def update(self, arm, r):
        pass
```

- `__init__` stores the arm count and a random number generator on `self`, the current agent instance.
- `rng.integers(k)` returns one of $0,\ldots,k-1$ uniformly. With five arms, each has selection probability $1/5=20\%$ on every pull.
- `update` contains `pass`: the method exists to satisfy the common interface but deliberately ignores feedback. Random selection is a baseline, not a learning algorithm.

Expected optimal-action rate: $20\%$. Expected reward per pull: $1.46$. Its cumulative reward should grow approximately linearly at slope 1.46.

### `EpsilonGreedyBandit`

```python
self.Q = np.zeros(k)
self.N = np.zeros(k)
```

`Q[a]` starts at 0 for every arm and estimates its reward mean. `N[a]` starts at 0 and counts pulls. The default floating-point counts work, although integer counts would also be valid.

```python
if self.rng.random() < self.epsilon:
    return int(self.rng.integers(self.k))
return int(np.argmax(self.Q))
```

`rng.random()` draws a number uniformly from $[0,1)$. If it is below $\epsilon$, the agent **explores** by selecting one of all five arms uniformly. Otherwise it **exploits** the arm with the largest current `Q`. Exploration can also pick the current best arm; it is not restricted to other arms. `np.argmax` resolves ties by taking the first maximum, so with all initial estimates equal to zero, the first exploitation choice is arm 0. That initial tie-break is deterministic and can matter when $\epsilon$ is very small.

For $\epsilon=0.1$, an exploration branch happens on about 10% of decisions. If the agent has correctly learned arm 2 as best, its probability of choosing arm 2 on a pull is $0.9 + 0.1/5 = 0.92$, or about 92%. The final-500 measured rate, 91.9%, is close to this calculation.

```python
self.N[arm] += 1
self.Q[arm] += (r - self.Q[arm]) / self.N[arm]
```

The count must increase *before* the division, so the first reward uses denominator 1. The update is the running mean formula:

$$
Q_n(a)=Q_{n-1}(a)+\frac{R_n-Q_{n-1}(a)}{n}.
$$

Why does this equal the sample mean? If $Q_{n-1}=\frac{1}{n-1}\sum_{i=1}^{n-1}R_i$, then

$$
Q_n=\frac{(n-1)Q_{n-1}+R_n}{n}
=Q_{n-1}+\frac{R_n-Q_{n-1}}{n}
=\frac{1}{n}\sum_{i=1}^{n}R_i.
$$

`r - Q[arm]` is the prediction error: positive if the new reward exceeds the current estimate, negative otherwise. Dividing by `N[arm]` makes each new observation less influential as evidence accumulates. Only the selected arm's `Q` and `N` change; the agent never observes counterfactual rewards from unselected arms.

### `UCBBandit`

UCB means **Upper Confidence Bound**. In this implementation its selection score is

$$
\operatorname{score}_t(a)=Q_t(a)+c\sqrt{\frac{\ln t}{N_t(a)}}.
$$

The first term rewards arms with high observed mean. The second term rewards arms with little data. `c=2` controls how strongly uncertainty influences selection. $\ln t$ grows slowly as time passes; $N_t(a)$ grows when arm $a$ is sampled. Therefore an ignored arm's bonus grows relative to often sampled arms, eventually encouraging another test. The exact displayed formula is a UCB-style exploration rule; with Gaussian rewards, it should not be described as a guaranteed confidence interval with coverage specified by this notebook.

Line by line:

- `self.Q`, `self.N` start at zero as with epsilon-greedy; `self.t = 0` records total selections.
- `self.t += 1` occurs at the start of `select`, so the first decision has $t=1$.
- `np.where(self.N == 0)[0]` finds all arms never tried. Taking `untried[0]` tries arms 0, 1, 2, 3, 4 in that order. This avoids division by zero in $1/N(a)$ and ensures each arm has initial evidence.
- `self.Q + self.c * np.sqrt(np.log(self.t) / self.N)` computes the UCB score for every arm at once. `np.argmax` chooses the largest score; ties go to the first arm.
- `update` uses the same running mean as epsilon-greedy.

Do not confuse “UCB won in this experiment” with “UCB always beats epsilon-greedy.” Performance depends on reward distributions, horizon, and chosen `c` and $\epsilon$.

## 2. Bandit experiments and plots (cells 5-10)

### `run_bandit_trial` (cell 6)

```python
rng = np.random.default_rng(seed)
agent = agent_ctor(rng)
rewards = np.zeros(ITERATIONS)
optimal = np.zeros(ITERATIONS)
```

The seed makes a trial reproducible. `agent_ctor` is a constructor function passed into the trial runner, so the same runner can build any of the three agents. The arrays reserve one slot per decision: `rewards[t]` for the observed reward and `optimal[t]` for an indicator equal to 1 when the chosen arm is the true best arm, 0 otherwise.

```python
for t in range(ITERATIONS):
    arm = agent.select()
    r = pull(arm, rng)
    agent.update(arm, r)
    rewards[t] = r
    optimal[t] = (arm == OPTIMAL_ARM)
```

The order matters: choose using current knowledge, observe only that arm's reward, then update. `arm == OPTIMAL_ARM` is a Boolean; NumPy stores it as 1.0 or 0.0 in the floating-point array. `t` indexes recorded results; UCB separately maintains `self.t` internally. The simulator's knowledge of `OPTIMAL_ARM` is used **only for evaluation**, not supplied to the agent.

The same generator handles an agent's random choices and reward noise within a trial. Running algorithms with the same numerical seed makes their experiments reproducible; it does not imply they receive identical reward draws, because their action choices consume random numbers in different patterns.

### `run_many_trials` and agent constructors (cell 6)

`all_rewards` and `all_optimal` each have shape `(200, 2000)`: rows are independent trials, columns are decision times. The `for trial` loop calls `run_bandit_trial` with seeds 0 through 199. For example, `all_rewards[17, 100]` is the reward at time index 100 of trial 17.

`bandit_agents` maps readable plot labels to short `lambda rng: ...` constructors. `bandit_results = {...}` runs the experiment for each method and stores a `(rewards, optimal)` pair.

`rewards.mean()` averages every entry in the matrix, yielding average reward across trials and time. `optimal.mean()` is the fraction of all choices that selected arm 2. Multiplication by 100 expresses it as a percentage. `:.3f` and `:.1f` are output formatting; they do not change the underlying values. The strings use `%%` as literal percent signs, so the notebook prints double percent signs (`%%`); this is a presentation typo, not a numerical error.

Recorded result:

| Method | Mean observed reward | Optimal selections |
|---|---:|---:|
| Random | 1.462 | 20.0% |
| Epsilon-greedy, $\epsilon=0.1$ | 2.093 | 86.0% |
| UCB, $c=2$ | 2.145 | 91.0% |

The rates are averaged over **all 2,000 decisions**, including early exploration. They are lower than some later-window rates because learning takes time.

### Three comparison plots (cell 7)

`plt.subplots(1, 3, figsize=(18, 4.5))` creates one row of three graph axes. Each `for name, (rewards, optimal) ...` loop draws one line per algorithm.

1. `rewards.mean(axis=0)` averages **down the trial axis**. It produces a 2,000-point curve: mean observed reward at each decision time. Noise remains, though averaging 200 trials reduces it. Its late level indicates per-step performance.
2. `np.cumsum(rewards.mean(axis=0))` sums the mean rewards up to each time. Algebraically this equals the average cumulative reward across trials because summation and averaging commute. The method with the steepest sustained slope accumulates reward fastest.
3. `100 * optimal.mean(axis=0)` is the percentage of trials whose agent selected the truly optimal arm at that exact time. It is **not** a cumulative percentage, nor proof that every individual agent permanently identified the best arm.

`set_xlabel`, `set_ylabel`, and `set_title` label the graphs; `legend()` maps lines to methods. `tight_layout()` reduces overlap; `show()` displays the figure.

### Epsilon sensitivity (cells 8-9)

`eps_values = [0.01, 0.1, 0.3]` specifies three separate epsilon-greedy experiments. The dictionary comprehension creates one result pair for each epsilon. In `lambda rng, eps=eps: ...`, the default argument freezes the current epsilon value inside that constructor; without it, Python's late binding could make every constructor use the final loop value when called later.

The two plots compare mean reward and per-time optimal-action rate. The output then selects `rewards[:, -500:]`: all 200 trial rows, last 500 decision columns. The corresponding `optimal[:, -500:]` gives the late optimal-action fraction.

| Epsilon | Final-500 mean reward | Final-500 optimal selections |
|---|---:|---:|
| 0.01 | 2.111 | 80.6% |
| 0.1 | 2.127 | 91.9% |
| 0.3 | 1.984 | 76.3% |

**Important correction:** cells 10 and 25 of the notebook *say* $\epsilon=0.01$ outperformed the others. The printed data say $\epsilon=0.1$ had the highest late mean reward and optimal-action rate in this recorded run. In a defense, point to the numbers and state the corrected conclusion. Small epsilon can give excellent exploitation once an arm is identified, but here it also increased the chance of insufficient exploration and getting stuck with an early mistaken estimate. At $\epsilon=0.3$, exploration keeps spending many pulls on inferior arms. A finite simulation is evidence about this configuration, not a universal ranking of epsilon values.

### Exploration, exploitation, and regret (cell 10)

**Exploration** chooses actions partly to improve knowledge. **Exploitation** chooses the action currently estimated best to get reward now. Greedy-only selection can commit to the wrong arm after an unlucky sample. Random-only selection gathers observations but never uses them to improve decisions. Epsilon-greedy and UCB balance these two needs differently.

An optional way to describe performance is expected regret against an oracle that always chooses arm 2:

$$
\operatorname{Regret}(T)=T\mu_* - \mathbb E\left[\sum_{t=1}^{T}R_t\right],\qquad \mu_*=2.2.
$$

Here $T\mu_*$ is the oracle's expected total reward, and the second term is the algorithm's expected total reward. Lower regret means less reward lost while learning. The notebook plots cumulative reward rather than regret, but the two provide equivalent rankings at a fixed $T$ because $T\mu_*$ is common to all methods.

## 3. Formal navigation MDP (cells 11-12)

The locations form a cross:

```text
        S4 (goal)
         |
S1 ----- S2 ----- S3
         |
        S0 (start)
```

An MDP is the tuple $(\mathcal S,\mathcal A,P,R,\gamma)$:

- $\mathcal S=\{S0,S1,S2,S3,S4\}$ contains robot locations.
- $\mathcal A=\{\text{up, down, left, right}\}$ contains **attempted** directions. Every direction is offered in every nonterminal state; an invalid one causes a penalized self-loop.
- $P(s'\mid s,a)$ describes next-state probabilities. In the deterministic version exactly one next state has probability 1 for each pair $(s,a)$.
- $R(s,a,s')$ describes the immediate reward: $-1$ for a normal move, $+10$ upon entering S4, $-3$ for an invalid move. In the implementation S4 is absorbing and yields 0 afterward.
- $\gamma=0.9$ discounts future rewards. A reward one step later is multiplied by 0.9, two steps later by $0.9^2=0.81$.

The **Markov property** is $P(S_{t+1},R_{t+1}\mid S_t,A_t,\text{entire earlier history})=P(S_{t+1},R_{t+1}\mid S_t,A_t)$. The current location is sufficient here because the grid, reward rules, and motor behavior do not depend on how the robot arrived there. If motor wear or remaining battery affected transitions, those variables would also need to be included in the state.

### Geometry constants (cell 12)

- `POS` maps each state to a `(row, column)` grid coordinate. `S2` is `(1,1)`; S4 is directly above at `(0,1)`.
- `POS_TO_STATE = {v: k for k, v in POS.items()}` reverses the mapping so a computed coordinate can be looked up as a state name.
- `STATES` and `ACTIONS` set iteration order. Policy tie-breaking uses `ACTIONS` order when action values are exactly equal.
- `DELTA` maps a direction to a coordinate change: up `(-1,0)`, down `(1,0)`, left `(0,-1)`, right `(0,1)`.
- `GOAL` and `GAMMA` make those model parameters explicit.

### `deterministic_outcome(s, a)` (cell 12)

If `s == GOAL`, the function returns `(S4, 0)`. This is an **absorbing terminal state**: after arrival, the robot stays there without collecting the goal reward again.

Otherwise `r, c = POS[s]` obtains current coordinates; `dr, dc = DELTA[a]` obtains the requested step; `target = (r + dr, c + dc)` computes the attempted destination. If that coordinate exists in `POS_TO_STATE`, `ns` is the corresponding next state. Reward is 10 if `ns == GOAL`, otherwise -1. If the target coordinate is absent, the action is invalid, so the function returns the original state `s` and reward -3.

Examples:

| Input | Output | Reason |
|---|---|---|
| `(S0, up)` | `(S2, -1)` | Valid ordinary move. |
| `(S2, up)` | `(S4, +10)` | Reaches goal. |
| `(S0, left)` | `(S0, -3)` | No state to the left; self-loop. |
| `(S4, down)` | `(S4, 0)` | Terminal state is absorbing. |

### Deterministic $P$ and $R$ tables (cell 12)

The nested dictionaries use the structure `P_det[s][a][ns] = probability` and `R_det[s][a][ns] = reward`. The nested loops visit all $5\times4=20$ state-action pairs. For each, `deterministic_outcome` gives the sole outcome, so `P_det[s][a] = {ns: 1.0}`. The corresponding reward table stores `{ns: r}`. The print loop displays the complete transition table and helps you audit geometry and reward assignments.

## 4. Bellman optimality and Value Iteration (cells 13-15)

### Return, value, and action value

The discounted return from time $t$ is

$$
G_t=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\cdots.
$$

The reward immediately after the current action is undiscounted. Each later reward receives one additional factor of $\gamma$. The optimal state value is $V^*(s)=\max_\pi\mathbb E_\pi[G_t\mid S_t=s]$. It asks: starting in $s$, how much discounted reward can the best possible policy obtain on average?

For a specific first action $a$, define

$$
Q^*(s,a)=\sum_{s'}P(s'\mid s,a)\bigl[R(s,a,s')+\gamma V^*(s')\bigr].
$$

Each next state contributes **probability × (immediate reward + discounted future value)**. Since the agent picks the best action,

$$
V^*(s)=\max_a Q^*(s,a)
=\max_a\sum_{s'}P(s'\mid s,a)\bigl[R(s,a,s')+\gamma V^*(s')\bigr].
$$

This is the **Bellman optimality equation**. It relates a state's value to one decision now plus the best attainable future from the resulting state. The sum is needed for stochastic transitions; in a deterministic transition with probability 1, it reduces to one term.

### `value_iteration` implementation (cell 14)

`value_iteration(P, R, states, actions, gamma, goal, tol=1e-6)` receives the model rather than hard-coding one environment. This permits reuse for deterministic, stochastic, and reliability-sweep models.

```python
V = {s: 0.0 for s in states}
while True:
    V_new = {}
    delta = 0.0
```

Every state starts with estimated value zero. Each `while` pass is a Bellman sweep. `V_new` stores new estimates separately; `delta` tracks the largest change in that sweep.

```python
if s == goal:
    V_new[s] = 0.0
    continue
```

The terminal state's value is fixed at zero. `continue` skips action evaluation for S4.

```python
v = sum(p * (R[s][a][ns] + gamma * V[ns])
        for ns, p in P[s][a].items())
action_values.append(v)
V_new[s] = max(action_values)
```

The generator iterates over possible next states and probabilities. The dictionary lookup retrieves each transition reward. `sum` computes that action's expected immediate-plus-future return. `max` selects the best action value for the current state. It uses the **old** `V` throughout the sweep and writes results into `V_new`: this is a synchronous update, so state iteration order does not affect values within that sweep.

```python
delta = max(delta, abs(V_new[s] - V[s]))
V = V_new
if delta < tol:
    break
```

`delta` is $\max_s|V_{k+1}(s)-V_k(s)|$, the largest value change. The stopping rule is exactly the threshold requested in the assignment. It is a numerical convergence criterion; the values are approximate to a small tolerance, though printed as four decimals. Because $0<\gamma<1$ and the state and action sets are finite, the Bellman optimality operator is a contraction and these updates converge to $V^*$.

After convergence, a second loop computes each action's expected return using final `V` and chooses the largest. `best_v = -np.inf` ensures any finite action value can replace it; `best_a` holds the selected action. `if v > best_v` means an exact tie keeps the earlier action in `ACTIONS`. The goal is excluded from the policy because no decision is needed after termination. The function returns `(V, policy)`.

### Verify the deterministic answer by hand

From S2, `up` directly reaches S4 and earns 10. Since $V^*(S4)=0$,

$$
V^*(S2)=10+0.9(0)=10.
$$

From each spoke, one valid move reaches S2 and costs -1:

$$
V^*(S0)=V^*(S1)=V^*(S3)=-1+0.9(10)=8.
$$

For instance, from S0, `up` has value 8. An invalid `left` self-loop would have value $-3+0.9V^*(S0)=-3+7.2=4.2$, so `up` is better. From S2, going down to S0 would have value $-1+0.9(8)=6.2$, below 10. Similar reasoning checks the other directions.

| State | $V^*$ | $\pi^*$ |
|---|---:|---|
| S0 | 8 | up |
| S1 | 8 | right |
| S2 | 10 | up |
| S3 | 8 | left |
| S4 | 0 | terminal |

**Why is the goal value zero?** The +10 belongs to the transition *into* S4. At S4 itself, the episode has ended and future reward is zero. Assigning both +10 on entry and a positive terminal value for the same reward would double-count it.

### `plot_policy` (cell 15)

`arrow` maps action names to small graphical displacements. If no `ax` is supplied, the function creates its own figure; supplying `ax` lets later code draw multiple policies side by side. The `for s, (r, c) in POS.items()` loop places a circle at `x=c, y=-r`; negating the row makes “up” appear higher on the image. S4 is gold and other states are light blue. `scatter` draws circles, `annotate(s, ...)` prints state labels, and the second `annotate` draws a red arrow for policy states. Axes limits, hidden tick marks, and equal aspect ratio make the layout readable. This function visualizes an already computed policy; it does not solve the MDP.

## 5. Stochastic motor model (cells 16-19)

The assignment specifies $P(\text{intended})=0.8$ and $P(\text{wrong})=0.2$ but leaves the wrong-move distribution to the student. The notebook chooses two **perpendicular** directions at 0.1 each and gives the opposite direction probability zero. The total is $0.8+0.1+0.1=1$.

`PERP` records the two sideways actions for each intended action. For example, intended `up` has possible actual directions `up`, `left`, and `right`.

### `stochastic_outcome_dist(s, a)` (cell 17)

The goal case returns `{S4: 1.0}` and `{S4: 0.0}`. Otherwise `outcomes` is a list of `(actual_direction, probability)` pairs. The loop calls `deterministic_outcome(s, act)` for each actual direction; that existing function applies geometry and reward rules consistently to intended moves and slips.

`P_sa` accumulates probability by **next state**. `R_sa` stores the corresponding reward. Multiple actual directions can land in the same next state, usually because invalid moves self-loop. When this happens, the code adds their probability masses and computes their probability-weighted mean reward:

$$
P(s'\mid s,a)=\sum_{j:\,s'_j=s'}p_j,
\qquad
\bar R(s,a,s')=\frac{\sum_{j:\,s'_j=s'}p_jr_j}{\sum_{j:\,s'_j=s'}p_j}.
$$

This preserves the expected reward term because $P(s'\mid s,a)\bar R(s,a,s')=\sum_{j:s'_j=s'}p_jr_j$. If two physical outcomes reach the same $s'$ with different rewards, averaging them this way is essential for the notebook's dictionary representation.

Example: from S0, intending `up` gives S2 with probability 0.8 and reward -1. Sideways `left` and `right` are both invalid, so together they give S0 with probability 0.2 and reward -3. Therefore

$$
Q(S0,\text{up})=0.8[-1+0.9V(S2)]+0.2[-3+0.9V(S0)].
$$

This equation shows why stochastic values can involve a state's **own** value: a failed move may leave the robot in place to try again. It also makes clear why $0.8$ refers to the intended **direction outcome**, not necessarily to the probability of changing state; if the intended move itself is invalid, its 0.8 mass can also be a self-loop.

### Building and checking the stochastic model

The nested loops build `P_sto` and `R_sto` for all 20 state-action pairs. `assert abs(sum(P_sa.values()) - 1.0) < 1e-9` checks that each aggregated next-state distribution sums to one, allowing a small floating-point error. Then the **same** `value_iteration` function computes `V_sto` and `pi_sto`. This reuse demonstrates that the Bellman algorithm does not care whether transitions are deterministic or stochastic; only $P$ and $R$ change.

Results:

| State | Deterministic $V^*$ | Stochastic $V^*$ | Optimal action in both |
|---|---:|---:|---|
| S0 | 8.0000 | 6.1066 | up |
| S1 | 8.0000 | 6.1066 | right |
| S2 | 10.0000 | 8.8992 | up |
| S3 | 8.0000 | 6.1066 | left |
| S4 | 0.0000 | 0.0000 | terminal |

The code prints these results with formatting widths such as `:16.4f` to align columns. `pi_det.get(s, "-")` and `pi_sto.get(s, "-")` show `-` for S4, which is absent from the policy dictionaries. Cell 18 passes two axes to `plot_policy`, displaying deterministic and stochastic policies side by side.

### Derive the stochastic values, rather than memorizing them

Symmetry gives the same value $x$ for S0, S1, S3 and a central value $y$ for S2. Under the displayed optimal actions and $\gamma=0.9$:

$$
x=0.8(-1+0.9y)+0.2(-3+0.9x)
  =-1.4+0.72y+0.18x,
$$

because the spoke's two sideways slips are invalid. At S2, intending up reaches the goal with probability 0.8 and slips left/right to spoke states with total probability 0.2:

$$
y=0.8(10+0.9\cdot0)+0.2(-1+0.9x)
  =7.8+0.18x.
$$

Solving these simultaneous equations gives $x\approx6.1066$ and $y\approx8.8992$. The calculation is a compact explanation for the numeric output. The values fall because unsuccessful movement costs reward and delays the terminal +10. The policy stays the same in this specific symmetric cross: from each spoke, moving toward S2 remains the best direction; at S2, moving toward S4 remains best. In another layout or reward structure, changed transition probabilities could change the action ranking and hence the policy.

## 6. Bandit versus MDP (cell 20)

| Question | Bandit answer | MDP answer |
|---|---|---|
| What describes the situation? | One repeated decision context. | Current state, here robot location. |
| What does an action affect? | Current reward observation. | Current reward **and** next state. |
| Is there a transition model? | No meaningful state transition in this example. | Yes, $P(s'\mid s,a)$. |
| What is the decision rule based on? | Estimated value of each arm. | State-dependent future return of each action. |
| What is the objective here? | High total reward over 2,000 pulls. | High discounted reward along a trajectory to the goal. |

The same direction can have different meanings: `up` at S0 earns -1 and reaches S2; `up` at S2 earns +10 and reaches S4. A stateless bandit would assign one context-free quality to `up` and miss this difference. It would also miss the fact that going from S0 to S2 makes the high-reward goal move available next. This is the core reason the navigation task needs an MDP.

## 7. Reliability experiment (cells 21-24)

Part 6 of the assignment asks for one additional experiment. The notebook chooses transition reliability. The general function `stochastic_outcome_dist_general(s, a, p_success)` repeats the Part 4 model but replaces fixed 0.8 with a parameter $p$. It sets each sideways probability to $(1-p)/2$, so

$$
p+\frac{1-p}{2}+\frac{1-p}{2}=1.
$$

When $p=1$, the sideways probabilities are zero; `if prob == 0.0: continue` skips them. This exactly recovers deterministic transitions. When $p=0.6$, each sideways outcome has probability 0.2.

`p_success_values = [1.0, 0.9, 0.8, 0.6]` defines four scenarios. For each one, the nested loops rebuild `P_p` and `R_p`, call `value_iteration`, and store `(V_p, pi_p)` in `reliability_results[p_success]`. Thus the experiment changes only transition reliability while holding grid geometry, rewards, and $\gamma$ fixed. Its output isolates the effect of $P$ within this model.

| $p$ | $V^*(S0)$ | $V^*(S1)$ | $V^*(S2)$ | $V^*(S3)$ | $V^*(S4)$ |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 8.000 | 8.000 | 10.000 | 8.000 | 0.000 |
| 0.9 | 7.178 | 7.178 | 9.546 | 7.178 | 0.000 |
| 0.8 | 6.107 | 6.107 | 8.899 | 6.107 | 0.000 |
| 0.6 | 2.747 | 2.747 | 6.589 | 2.747 | 0.000 |

Cell 23 creates a line for each nonterminal state. `reliability_results[p][0][s]` means: select reliability `p`, take index 0 of its `(V, policy)` pair, then select state `s` from the value dictionary. `marker="o"` marks tested points. `invert_xaxis()` displays reliability decreasing from left to right, making the decline in value visually intuitive; it does not alter the data.

As reliability decreases, the optimal values decrease in the **tested range**. S2 retains the largest value because it is near the goal and its perpendicular slips move to valid spoke states. The spoke states are more sensitive because perpendicular slips from their optimal inward direction become invalid penalized self-loops. The policy remains `up/right/up/left` for all four tested probabilities. Avoid claiming that value must decrease with reliability in every possible MDP; this is an empirical and model-specific finding here.

## 8. Important implementation details to explain if challenged

1. **Bandit rewards versus MDP rewards.** The bandit uses random Gaussian rewards with hidden means. The MDP uses fixed rewards attached to transitions. Stochasticity in Part 4 concerns *where the robot moves*, not random Gaussian noise on each MDP reward.
2. **The environment knows the optimal bandit arm.** `OPTIMAL_ARM` is needed to score the experiment. The agent's `select` methods see only their own estimates and random generator.
3. **The environment model is known in Value Iteration.** The algorithm reads all probabilities and rewards from `P` and `R`. A model-free method such as Q-learning would instead learn from sampled transitions.
4. **The goal is terminal.** S4 has a self-loop with zero reward. The +10 is paid once, on entry.
5. **The stopping tolerance is not the reward tolerance.** `1e-6` limits the largest change between consecutive value sweeps. It is not a claim that every printed reward is accurate to exactly six decimal places.
6. **The stochastic model's 0.2 must be specified.** The assignment gives only “wrong movement = 0.2.” Splitting it into two perpendicular directions is a modeling decision made in this notebook; a different valid distribution could produce different values or policy.
7. **Policy versus value.** $V^*(s)$ says how good starting in a state is; $\pi^*(s)$ says which action to choose there. Two environments can have the same best actions but different values, as deterministic and stochastic results do here.
8. **Printed epsilon explanation is wrong.** The measured final-500 results rank 0.1 first, 0.01 second, 0.3 third in both mean reward and optimal-action percentage. The notebook prose in cells 10 and 25 needs to be interpreted using the numeric outputs, and should be corrected if the notebook itself is revised.

## 9. Oral check: can you derive and explain these?

1. Why is the random baseline's expected reward $1.46$ and its optimal-action rate $20\%$?
2. Starting from the sample mean, derive `Q[a] += (r-Q[a])/N[a]`.
3. In UCB, what happens to the exploration bonus as $N(a)$ rises? What happens as $t$ rises while an arm is ignored?
4. Why can epsilon-greedy's exploration branch still choose the currently best arm?
5. What is the difference between `rewards.mean(axis=0)` and `rewards.mean()`?
6. Why does $V^*(S0)=8$ while $V^*(S4)=0$?
7. Write the Bellman optimality equation and explain the maximum, sum, probability, reward, and discounted future value.
8. For an intended `up` action in S0, list every possible stochastic outcome with probability and reward.
9. Use the two simultaneous equations above to explain why the stochastic values are below deterministic values.
10. Give one concrete reason a bandit model cannot describe this navigation problem.

If you can answer these aloud while pointing to the relevant notebook cell, you understand the assignment rather than only memorizing its outputs.
