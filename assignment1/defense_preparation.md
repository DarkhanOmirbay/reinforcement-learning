# Assignment 1 - Defense Preparation

Use this guide while opening `assignment1.ipynb`. Do not read it word-for-word; use it to keep the explanation structured and precise.

## 5-10 minute speaking plan

### 0:00-0:45 - Purpose and roadmap

> My assignment connects two reinforcement-learning settings. First, I solve a stateless route-selection problem as a multi-armed bandit. Then I model real navigation as a Markov decision process, because the robot's location changes the meaning and future consequence of each action. I compare bandit algorithms, define the MDP formally, solve it with Value Iteration, make transitions stochastic, and test how transition reliability affects the result.

### 0:45-2:30 - Multi-armed bandit

Show the simulation and algorithm cells.

- There are five arms with hidden means `[1.0, 1.5, 2.2, 0.8, 1.8]`. The third arm, index `2`, is optimal because its expected reward is `2.2`.
- A pull returns `Normal(mu_a, 1)`, so a single observed reward is noisy. The agent must explore to estimate which arm is truly best.
- Random selection samples every arm uniformly and never learns from feedback.
- Epsilon-greedy selects a uniformly random arm with probability epsilon and otherwise exploits `argmax(Q)`.
- The update `Q[a] += (r - Q[a]) / N[a]` is an incremental sample mean: it updates an arm's estimated reward without storing every old reward.
- UCB selects the arm with the largest `Q(a) + c * sqrt(ln(t) / N(a))`. The second term is an uncertainty bonus, so rarely selected arms are explored deliberately.

Quote the recorded results:

| Method | Mean reward | Optimal action rate |
|---|---:|---:|
| Random | 1.462 | 20.0% |
| Epsilon-greedy, epsilon = 0.1 | 2.093 | 86.0% |
| UCB, c = 2 | 2.145 | 91.0% |

> UCB performed best in this experiment because it explores under-sampled arms using an uncertainty bonus instead of exploring uniformly at random.

### 2:30-3:20 - Epsilon sensitivity

Show the epsilon plot and printed final-500 statistics.

| Epsilon | Final-500 mean reward | Final-500 optimal action rate |
|---|---:|---:|
| 0.01 | 2.111 | 80.6% |
| 0.1 | 2.127 | 91.9% |
| 0.3 | 1.984 | 76.3% |

> In my recorded experiment, epsilon `0.1` performed best. Epsilon `0.3` continues to explore too often, so it repeatedly chooses arms already known to be worse. Very small epsilon can reduce random actions late in training, but it also risks insufficient early exploration; its relative performance can depend on the noisy sample path and experimental configuration.

Important: do **not** say that epsilon `0.01` was best. That would contradict the displayed measurements.

### 3:20-5:10 - MDP and Value Iteration

Show the environment definition, then the Value Iteration cell.

- `S = {S0, S1, S2, S3, S4}` is the set of locations; S0 is the start and S4 is the terminal goal.
- `A = {up, down, left, right}`.
- `P(s' | s, a)` says how a state-action pair produces a next state.
- `R(s, a, s')` gives `-1` for a valid normal move, `+10` when entering S4, and `-3` for an invalid move that leaves the robot in the same state.
- `gamma = 0.9` discounts delayed rewards, so an earlier goal is preferred.
- The Markov property holds because the current location contains all information needed to determine the next-state distribution and reward; previous locations are unnecessary.

State the Bellman optimality update:

```text
V(s) = max_a sum_s' P(s' | s, a) [R(s, a, s') + gamma V(s')]
```

> Value Iteration initializes state values, calculates the expected return of every action, assigns each state the largest action value, and repeats until the largest update is below `10^-6`. After convergence, I derive the policy by selecting the action with the largest final expected return.

Deterministic result:

| State | V*(s) | Optimal action |
|---|---:|---|
| S0 | 8.0 | up |
| S1 | 8.0 | right |
| S2 | 10.0 | up |
| S3 | 8.0 | left |
| S4 | 0.0 | terminal |

Derivation to know by heart:

```text
V*(S2) = 10
V*(S0) = -1 + 0.9 * V*(S2) = -1 + 0.9 * 10 = 8
```

S4 has value zero because it is terminal and absorbing. The `+10` reward is received on the transition **into** S4, not repeatedly after arrival.

### 5:10-6:30 - Stochastic MDP

Show the stochastic-transition cell and comparison table.

> I made the modeling choice that intended movement occurs with probability `0.8`, and each perpendicular direction occurs with probability `0.1`. Thus `0.8 + 0.1 + 0.1 = 1.0` for every state-action pair. This represents sideways motor slip; invalid slipped moves remain in the current state and receive the invalid-move reward.

| State | Deterministic V* | Stochastic V* | Policy unchanged? |
|---|---:|---:|---|
| S0 | 8.0000 | 6.1066 | Yes, up |
| S1 | 8.0000 | 6.1066 | Yes, right |
| S2 | 10.0000 | 8.8992 | Yes, up |
| S3 | 8.0000 | 6.1066 | Yes, left |
| S4 | 0.0000 | 0.0000 | terminal |

> Values fall because the expected future return now includes accidental detours and invalid-move penalties. The policy does not change in this particular cross-shaped grid because its symmetry preserves the ranking of directions. In a different geometry, uncertainty could make a previously best action too risky and change the policy.

### 6:30-7:30 - Research experiment and conclusion

Show the reliability experiment plot.

- I tested intended-movement reliability `1.0, 0.9, 0.8, 0.6`.
- Values decrease monotonically as reliability falls.
- S2 remains the highest-value state because it is one move from the goal and its sideways outcomes remain valid moves.
- The policy remains the same across this range in this particular symmetric environment.

> The main conclusion is that bandits model independent choices with immediate rewards, whereas an MDP models state-dependent decisions whose actions change future opportunities. This is why robot navigation cannot generally be solved as a multi-armed bandit.

## Code walkthrough: what each implementation block does

| Notebook part | Explain this purpose |
|---|---|
| `pull` | Simulates one noisy reward draw from the chosen arm. |
| `RandomBandit` | Baseline with uniform actions and no update. |
| `EpsilonGreedyBandit` | Maintains `Q` and visit counts `N`; randomly explores with probability epsilon. |
| `UCBBandit` | Pulls every arm once, then balances estimated reward and uncertainty. |
| `run_bandit_trial` / `run_many_trials` | Runs 2,000 decisions per trial and averages 200 independent trials. |
| `deterministic_outcome` | Encodes legal moves, invalid self-loops, rewards, and terminal S4. |
| `P_det`, `R_det` | Converts each deterministic outcome into formal transition and reward tables. |
| `value_iteration` | Repeated Bellman optimality backups until convergence, then greedy policy extraction. |
| `stochastic_outcome_dist` | Splits probability across intended and perpendicular moves, combining probabilities that land in the same state. |
| Reliability sweep | Re-solves the MDP at several success probabilities and plots value sensitivity. |

## Examiner questions and concise answers

1. **Why was UCB better here?**  
   It chooses uncertain arms when their possible information value is high. Epsilon-greedy explores blindly, while UCB directs exploration toward arms with fewer samples.

2. **Why run 200 independent trials?**  
   Rewards are stochastic. A single run can be unusually lucky or unlucky, so averaging independent trials better estimates expected performance and gives smoother plots.

3. **What does the incremental Q update calculate?**  
   The sample-average reward estimate for the selected arm. It is memory efficient because it uses only the old estimate, the new reward, and the count.

4. **Why is purely greedy selection dangerous?**  
   Early noise can make a suboptimal arm appear best. If the agent never explores again, it cannot discover or correct that mistake.

5. **Why not set epsilon to zero after learning?**  
   In a known stationary environment that can be reasonable, but during learning it risks committing to an incorrect estimate. In changing environments, continuing exploration is also needed to detect change.

6. **What does gamma = 0.9 mean?**  
   A reward one time step later is weighted by 0.9 relative to an immediate reward. It makes the robot prefer reaching the goal sooner while still valuing future rewards strongly.

7. **Why is S4's value zero despite the +10 goal reward?**  
   The +10 is assigned when the transition enters S4. Once already at the terminal state, there are no future rewards.

8. **Why does V*(S0) equal 8?**  
   The optimal path is S0 to S2 for `-1`, then S2 to S4 for `+10`: `-1 + 0.9 * 10 = 8`.

9. **How can policy change if rewards do not change?**  
   Action values depend on both rewards and transition probabilities. Different risks change expected future return, which can reverse the action ranking.

10. **Why does the policy not change in your stochastic result?**  
    The cross-shaped layout is symmetric. Slippage lowers the values but affects competing directions in a way that preserves the best-direction ranking.

11. **Why is navigation not a bandit?**  
    The same action has a different outcome in S0 and S2, and every move changes the next state and therefore which future actions are useful. A bandit has neither state nor chained consequences.

12. **What would change if the goal reward were lower?**  
    All state values would generally decrease. If the goal reward became too small relative to movement and risk costs, the preferred policy could also change.

## Final self-check

Before the defense, close the guide and answer these from memory:

- State the UCB formula and explain each term.
- State the Bellman optimality equation.
- Derive `V*(S0) = 8` aloud.
- List the deterministic policy: S0 up, S1 right, S2 up, S3 left.
- State the stochastic probabilities: 0.8 intended, 0.1 per perpendicular direction.
- Quote the correct epsilon comparison: epsilon `0.1` was best in the recorded final-500 results.
- Explain bandit versus MDP in two sentences.

If you can do each answer in 30-60 seconds without reading the notebook text, you are ready.
