# Week 6 — Theory Notes

Course: Algorithms and Methods of Reinforcement Learning  
Topic: DDPG → TD3 → SAC, Lecture 9  
Primary source: [Lecture 9](Lecture%209.pdf), slides 1–25.

Lecture 9 finishes the course's tour of off-policy actor-critic methods for continuous actions. Slides 2–8 repeat DDPG from Lecture 8 (see [week 5 notes](../week5/theory.md)). Slides 9–14 present **TD3**, which fixes DDPG's main failure mode. Slides 15–24 present **SAC**, which replaces DDPG's deterministic actor with a stochastic one and adds an entropy bonus to the objective. The equations below use one consistent notation and correct several slips in the slides (listed near the end).

Notation used throughout:

```text
s, a, r, s_next, d        one replay transition (d = 1 if s_next is a true terminal state)
gamma                     discount factor
mu_theta(s)               deterministic actor (DDPG, TD3)
pi_omega(a|s)             stochastic actor (SAC)
Q_phi1, Q_phi2            the two online critics (TD3, SAC)
Q_phi1_targ, Q_phi2_targ  their slowly updated target copies
tau                       soft-update weight of the ONLINE network (e.g. 0.005)
alpha                     SAC entropy temperature
```

## 1. DDPG in one paragraph (slides 2–8)

DDPG learns a deterministic actor `mu_theta(s)` and a critic `Q_phi(s, a)`. The critic regresses toward the TD target `y = r + gamma (1 - d) Q_phi_targ(s_next, mu_theta_targ(s_next))` using replayed transitions; the actor climbs the critic by minimizing `-mean Q_phi(s, mu_theta(s))`; both target networks follow their online networks slowly; exploration is noise added to the actor's output. Slide 8 shows the full pseudocode from the original paper (Lillicrap et al.), with the update order: act → store → sample → critic step → actor step → soft target update. Everything in week 5's notes still applies.

## 2. Why DDPG needs fixing: overestimation from function approximation

Week 4 showed that Q-learning's `max` over noisy estimates is biased upward: if the estimates are `Q(a) = true(a) + noise(a)`, then `E[max_a Q(a)] >= max_a true(a)`. DDPG has no explicit `max`, but the actor plays the same role: it is trained to find the action where the critic is **highest**, and some of that height is critic error. The target `Q_phi_targ(s_next, mu_theta_targ(s_next))` therefore tends to be too large, the critic regresses toward the inflated target, the actor follows the inflated critic, and errors accumulate through bootstrapping.

Symptoms in practice: Q-values that grow far above any achievable return, a policy that suddenly collapses, and strong sensitivity to seeds and hyperparameters. The benchmark figure on slide 15 (from the SAC paper) shows this: DDPG (brown) is the weakest and least stable curve on most MuJoCo tasks.

TD3 and SAC both keep DDPG's skeleton (off-policy, replay buffer, target networks, critic trained by TD regression, actor trained through the critic) and attack this bias.

## 3. TD3: Twin Delayed DDPG (slides 9–14)

TD3 (Fujimoto, van Hoof and Meger, 2018) is DDPG plus three changes. Slide 14 lists them; slide 13's diagram shows where they act.

### 3.1 Clipped double Q-learning (the "twin")

Train **two** critics `Q_phi1`, `Q_phi2`, each with its own target copy. Build **one** target from the smaller of the two target critics, and regress **both** critics onto it:

```text
y = r + gamma * (1 - d) * min( Q_phi1_targ(s_next, a_next), Q_phi2_targ(s_next, a_next) )

L_critic(phi_j) = mean over batch of ( Q_phij(s, a) - y )^2,    for j = 1, 2
```

The two critics start from different random weights and see different minibatch noise, so their errors are partly independent. Taking the minimum swaps systematic overestimation for mild underestimation, which is much less harmful: an underestimated action is simply avoided, while an overestimated one attracts the actor and its error propagates. This is the continuous-action relative of Double DQN (week 4), adapted because DDPG's single critic cannot cleanly separate "who selects" from "who evaluates".

### 3.2 Target policy smoothing

The next action in the target is the target actor's action plus **clipped** Gaussian noise:

```text
eps    = clip( Normal(0, sigma_target), -c, +c )          # e.g. sigma_target = 0.2, c = 0.5
a_next = clip( mu_theta_targ(s_next) + eps, action_low, action_high )
```

A deterministic actor can latch onto a narrow, sharp peak in the critic, often an artefact of approximation error. Averaging the target over a small neighbourhood of actions acts as a regularizer: similar actions should have similar values, so the critic cannot reward a needle-thin spike. The clipping keeps the perturbed action close to the target actor's action. Note that the noise is added to the **target action**, not to the Q-values (slide 14's wording is loose).

### 3.3 Delayed policy updates

Update the critics every step, but the actor and **all** target networks only every `d` critic steps (`d = 2` in the paper):

```text
every step:                  update Q_phi1 and Q_phi2 toward y
every d-th step (if t % d == 0):
    L_actor = -mean Q_phi1(s, mu_theta(s))                # uses critic 1 only
    update theta
    soft-update theta_targ, phi1_targ, phi2_targ with tau
```

The actor follows the critic's action-gradient. If the critic is still noisy, frequent actor updates chase noise, and the changed policy then shifts the critic's target again. Letting the critic settle for a few steps reduces this feedback loop. The actor uses only `Q_phi1`; using the minimum there is unnecessary because the bias problem lives in the bootstrap target.

### 3.4 Exploration

TD3 uses plain uncorrelated Gaussian noise on the behaviour action, `a = clip(mu_theta(s) + Normal(0, 0.1), low, high)`, instead of DDPG's Ornstein–Uhlenbeck noise; the paper found no benefit from temporal correlation. A warm-up phase of purely random actions (a few thousand steps) fills the buffer before learning starts. Evaluation uses `mu_theta(s)` without noise.

### 3.5 TD3 pseudocode

```text
Initialize actor theta, critics phi1, phi2 (independent random init)
Copy all three into targets; initialize replay buffer D

for t = 1 .. T:
    a = clip(mu_theta(s) + Normal(0, sigma_explore), low, high)   # random during warm-up
    step env; store (s, a, r, s_next, d) in D

    sample minibatch from D
    with no gradient:
        eps    = clip(Normal(0, sigma_target), -c, c)
        a_next = clip(mu_theta_targ(s_next) + eps, low, high)
        y      = r + gamma (1 - d) min_j Q_phij_targ(s_next, a_next)
    update phi1, phi2 by MSE toward y

    if t % policy_delay == 0:
        update theta by minimizing -mean Q_phi1(s, mu_theta(s))
        soft-update theta_targ, phi1_targ, phi2_targ
```

Network count (slide 12): one actor + two critics, each with a target copy, so **six** networks in total.

### 3.6 Worked example

A transition with `r = 1`, `gamma = 0.99`, not terminal. The smoothed target action gets `Q_phi1_targ = 5.0` and `Q_phi2_targ = 4.2`:

```text
y = 1 + 0.99 * min(5.0, 4.2) = 1 + 0.99 * 4.2 = 5.158
```

DDPG with only critic 1 would have used `1 + 0.99 * 5.0 = 5.95`. If critic 1 is the one that is wrong, TD3 prevents 0.79 of inflated value from entering the target, and from there propagating backward through every earlier state.

## 4. SAC: Soft Actor-Critic (slides 15–24)

SAC (Haarnoja et al., 2018) keeps the off-policy, replay-based actor-critic structure, but it changes **what is optimized**: the agent is rewarded for return *and* for keeping its policy random.

### 4.1 Maximum-entropy objective (slide 16)

The entropy of a policy at a state measures how spread out its action distribution is:

```text
H(pi(.|s)) = E_{a ~ pi(.|s)} [ -log pi(a|s) ]
```

SAC maximizes

```text
J(pi) = sum_t E[ r(s_t, a_t) + alpha * H(pi(.|s_t)) ]
```

where the temperature `alpha > 0` trades reward against randomness. As slide 16 argues, a low-entropy policy puts its probability mass on a few actions and stops exploring early; rewarding entropy (1) builds exploration into the objective itself instead of bolting on external noise, and (2) lets the policy keep several near-equally good behaviours instead of committing prematurely to one, which also makes it more robust. As `alpha -> 0`, the objective returns to the standard one.

### 4.2 Background: policy iteration and the Bellman operator (slide 17)

Classical policy iteration alternates **evaluation** (compute `V_pi`) and **improvement** (make the policy greedier). Evaluation repeatedly applies the Bellman operator for the fixed policy:

```text
[T_pi V](s) = E_{a ~ pi(.|s)} [ r(s, a) + gamma * E_{s' | s, a}[ V(s') ] ]
[T_* V]     = max_pi [T_pi V]          # the optimality operator
```

This is week 2–3's dynamic programming written as operators: `T_pi` is a contraction, so iterating it converges to `V_pi`.

### 4.3 Soft policy iteration (slides 18–19)

Haarnoja et al. repeat policy iteration with entropy folded into the value.

**Soft policy evaluation.** The soft Bellman operator for a fixed policy is

```text
[T_pi Q](s, a) = r(s, a) + gamma * E_{s'} [ V_soft(s') ]
V_soft(s')     = E_{a' ~ pi(.|s')} [ Q(s', a') - alpha * log pi(a'|s') ]
```

The soft value is the expected Q plus `alpha` times the entropy at the next state, because `-alpha log pi` averaged over `pi` is `alpha * H`. Iterating this operator converges to the soft Q-function `Q_pi` of the policy.

**Soft policy improvement.** The improved policy is the one closest, in KL divergence, to the Boltzmann (softmax) distribution of the current Q:

```text
pi_new = argmin over pi in Pi of  KL( pi(.|s) || exp(Q_pi_old(s, .) / alpha) / Z(s) )
Z(s)   = integral over a of exp(Q_pi_old(s, a) / alpha)     # sum over a for discrete actions
```

The target distribution puts the most mass on high-Q actions but still assigns mass to every action, more evenly when `alpha` is large. The KL projection is needed because `pi` is restricted to a tractable family `Pi` (e.g. Gaussians). Haarnoja et al. prove that, in the tabular case, alternating these two steps converges to the optimal maximum-entropy policy within `Pi`. SAC is the function-approximation version: one gradient step on each instead of running each to convergence.

### 4.4 The practical SAC components (slides 20–22)

- **Two soft Q-networks** `Q_phi1`, `Q_phi2` with target copies, using TD3's clipped double-Q minimum. (The very first SAC version also trained a separate state-value network; the standard version drops it.)
- **A stochastic actor**: a network outputs a mean `m_omega(s)` and log-standard-deviation `log sigma_omega(s)` for each action dimension (a diagonal Gaussian), and the sample is squashed through `tanh` to respect action bounds.
- **No target actor.** Next actions are sampled from the current policy.

### 4.5 Critic update (slide 20, corrected)

```text
a_next ~ pi_omega(.|s_next)                         # fresh sample from the CURRENT policy, not from replay
y = r + gamma * (1 - d) * ( min_j Q_phij_targ(s_next, a_next) - alpha * log pi_omega(a_next|s_next) )

J_Q(phi_j) = mean over batch of 1/2 * ( Q_phij(s, a) - y )^2,     for j = 1, 2
```

As in DDPG and TD3, the **replay action** `a` appears on the prediction side, because the stored reward and next state followed from it; the **policy's action** appears only inside the target. This is why a stochastic, entropy-seeking policy can still learn off-policy from old data.

### 4.6 Reparameterization trick and the tanh correction (slides 21–22)

To train the actor we need gradients of `E_{a ~ pi_omega}[ ... ]` with respect to `omega`. Sampling `a` directly hides `omega` inside a random draw. The reparameterization trick moves the randomness into a fixed noise variable:

```text
xi ~ Normal(0, I)                              # noise, independent of omega
u  = m_omega(s) + sigma_omega(s) * xi          # pre-squash Gaussian sample (rsample in PyTorch)
a  = tanh(u)                                   # squashed into (-1, 1)
```

Now `a` is a differentiable function of `omega`, so the gradient flows from the critic's action input back into the actor, exactly as in DDPG's chain rule. This has much lower variance than a score-function (REINFORCE) estimator, which only uses `log pi` times a return.

Squashing changes the density. By the change-of-variables formula, with `d a_i / d u_i = 1 - tanh^2(u_i)`:

```text
log pi(a|s) = log N(u; m_omega(s), sigma_omega(s)) - sum_{i=1..D} log(1 - tanh^2(u_i))
```

Slide 22's code is exactly this (summed over the `D` action dimensions, with a small `epsilon` to avoid `log(0)`):

```python
mean, log_std = self.forward(state)
std = log_std.exp()
normal = Normal(mean, std)
z = normal.rsample()                                   # reparameterized sample u
log_pi = (normal.log_prob(z) - torch.log(1 - torch.tanh(z).pow(2) + epsilon)).sum(1, keepdim=True)
```

Implementation notes: clamp `log_std` (e.g. to `[-20, 2]`); a numerically safer form of the correction is `log(1 - tanh^2(u)) = 2 * (log 2 - u - softplus(-2u))`; if the environment's bounds are not `[-1, 1]`, rescale `a` affinely *after* `tanh` (the rescaling adds only a constant to `log pi`).

### 4.7 Actor update (slide 23, corrected)

Writing out the KL from 4.3 and dropping `log Z(s)`, which does not depend on `omega` and therefore has zero gradient (this is the "ignore the denominator" remark on slide 23), gives

```text
J_pi(omega) = E_{s ~ D, xi ~ N(0, I)} [ alpha * log pi_omega(a_omega(s, xi) | s) - min_j Q_phij(s, a_omega(s, xi)) ]
```

Minimizing it pushes toward actions with high Q, while the `alpha * log pi` term penalizes collapsing to a narrow distribution. States come from replay; actions are freshly sampled from the current policy. The critic parameters are held fixed during this step.

### 4.8 Automatic temperature tuning

A fixed `alpha` is hard to choose: the right value depends on the reward scale and changes during training. The second SAC paper (Haarnoja et al., 2018b) treats entropy as a constraint, keeping average entropy at least `H_target`, and learns `alpha` by minimizing

```text
J(alpha) = E_{a ~ pi_omega} [ -alpha * ( log pi_omega(a|s) + H_target ) ],     H_target = -dim(action space)
```

When the policy's entropy falls below the target (`-log pi < H_target`), the gradient increases `alpha`, which raises the entropy bonus; when entropy is above target, `alpha` shrinks. In code, optimize `log_alpha` so `alpha` stays positive. Slide 15's figure compares "SAC (learned temperature)" with "SAC (fixed temperature)": the learned version is comparable on most tasks and clearly better on Humanoid-v2, while removing one tuning knob, but on rllab Humanoid the fixed version is higher and much smoother. Learned temperature is a convenience, not a guaranteed win.

### 4.9 SAC pseudocode

```text
Initialize actor omega, critics phi1, phi2, targets phi1_targ, phi2_targ, log_alpha, replay D

for t = 1 .. T:
    a ~ pi_omega(.|s)                       # stochastic policy explores by itself (random during warm-up)
    step env; store (s, a, r, s_next, d)

    sample minibatch
    with no gradient:  a_next ~ pi_omega(.|s_next);  y as in 4.5
    update phi1, phi2 toward y
    update omega with J_pi (reparameterized sample, min of the two online critics)
    update log_alpha with J(alpha)
    soft-update phi1_targ, phi2_targ

Evaluation: a = tanh(m_omega(s))            # deterministic mean action, no sampling
```

### 4.10 Worked example

`r = 1`, `gamma = 0.99`, not terminal, `alpha = 0.2`. One sampled next action has `Q_phi1_targ = 5.0`, `Q_phi2_targ = 4.5`, `log pi = -1.2`:

```text
soft next value = min(5.0, 4.5) - 0.2 * (-1.2) = 4.5 + 0.24 = 4.74
y               = 1 + 0.99 * 4.74 = 5.693
```

The `+0.24` is the entropy bonus: a next state where the policy is still uncertain is worth slightly more, which steers the agent toward situations that keep options open.

### 4.11 Slide 24: SAC architecture in an application

Slide 24 shows SAC used in an applied system whose environment is a flow of arriving user tasks served by service providers (a scheduling-style problem, not robotics): the environment emits state and reward, the actor DNN outputs a distribution (the small Gaussian icon) from which the action is sampled, transitions go to replay memory, and the critic block holds **two** DNNs with their losses. It is the same structure as above; the lecture uses it to show that SAC applies beyond robotics benchmarks.

## 5. DDPG, TD3 and SAC compared

| Question | DDPG | TD3 | SAC |
|---|---|---|---|
| Policy | Deterministic `mu(s)` | Deterministic `mu(s)` | Stochastic tanh-Gaussian `pi(a\|s)` |
| Objective | Expected return | Expected return | Return + `alpha` × entropy |
| Critics | 1 (+ target) | 2 (+ targets), min in target | 2 (+ targets), min in target and actor |
| Target actor | Yes | Yes, with clipped noise (smoothing) | No: sample from current policy |
| Exploration | OU or Gaussian noise added to action | Gaussian noise added to action | Built in: sampling + entropy bonus |
| Actor update frequency | Every step | Every `d` steps (delayed) | Every step |
| Extra learned parameter | — | — | Temperature `alpha` (optional) |
| Main fix | — | Overestimation, brittleness | Exploration, robustness, fewer knobs |
| Evaluation action | `mu(s)` | `mu(s)` | `tanh(mean)` |

All three are model-free, off-policy, replay-based actor-critic methods for continuous actions. Typical starting hyperparameters (also the ones Project 2 suggests): learning rate `3e-4`, `gamma = 0.99`, `tau = 0.005`, two hidden layers of 256 units, batch 256.

## 6. Implementation checks

- **Targets without gradients.** Compute `y` under `torch.no_grad()` (TD3 and SAC alike); in SAC that includes sampling `a_next` and `log pi(a_next|s_next)`.
- **Replay action on the prediction side, policy action in the target and actor loss.** Mixing them up is the most common bug (week 5 also corrected this in Lecture 8).
- **Independent critic initializations** in TD3/SAC; two identical critics make the min useless.
- **TD3:** update the target networks only in the delayed step; clip the smoothing noise *and* the resulting action.
- **SAC:** use `rsample()`, not `sample()`, in the actor loss; sum `log_prob` over action dimensions; include the tanh correction; detach `log pi` in the temperature loss; use the deterministic mean action for evaluation.
- **Terminal vs time limit.** Mask the bootstrap with `d` only for real terminal states, not for an episode cut off by a step limit (see week 5).
- **Diagnostics worth logging:** mean Q-predictions against actual Monte Carlo returns (the size of the overestimation), the policy's entropy, and `alpha` (SAC). These are exactly experiment E7 in Project 2.

## 7. Corrections and notation traps in Lecture 9

1. **Slide 9** says policy-based methods optimise the policy "without requiring Q values". That describes REINFORCE-style methods, not TD3: TD3's actor is trained entirely through the critic's `Q_phi1(s, mu(s))`, so it is an actor-critic method.
2. **Slide 11** says better Q-values "encourage exploration". Exploration in TD3 comes from the Gaussian action noise; the critic only evaluates actions.
3. **Slide 14** says noise is "added to the Q value targets". It is added to the **target action** `mu_theta_targ(s_next)` and clipped, before the target critics evaluate it.
4. **Slide 18** omits the temperature (`alpha = 1` implicitly) and the expectation over the next state; it also writes `pi(a'|s_t)` where the next state `s_{t+1}` is meant.
5. **Slide 19** writes the softmax normalizer as `sum_a exp Q(s, .)`. For continuous actions it is an integral `Z(s) = integral exp(Q(s, a)/alpha) da`, and the temperature divides Q.
6. **Slide 20's target `q_t`** is missing the discount `gamma` and the terminal mask, uses the online `Q_theta` where the target critics (and their minimum) belong, and mixes `a` and `a'`. The corrected target is in 4.5.
7. **Slide 23** samples `a'` but evaluates `a_t`; both must be the same freshly reparameterized action, as in 4.7.
8. Slides 20–23 name the critic parameters `theta` and the actor `omega`, the opposite of Lecture 8 and of these notes for DDPG/TD3 (`theta` = actor). Check which convention a formula uses before copying it.

## 8. Connection to Project 2

- **Project 2, part 1 (SheepDog, individual)** asks you to implement **DQN (with Double, Dueling, PER), TD3 and SAC from scratch** on a self-built herding environment. Its ablations map one-to-one onto this lecture: TD3 without twin critics, without delayed updates and without target smoothing (sections 3.1–3.3), and SAC with fixed vs learned temperature (4.8). Its suggested SAC target entropy, "minus the action dimension", is `H_target = -3` for the 3-D continuous action. Its bark intensity lives in `[0, 1]` while velocity lives in `[-1, 1]`, so the tanh output for that dimension must be rescaled (4.6).
- **Project 2, part 2 (VisuoGrasp, group)** lists SAC and TD3 as the main state-based learners and DrQ-style augmented SAC/TD3 for pixels. It allows an *asymmetric* actor-critic, where only the critic sees privileged simulator state. That works with any method in this lecture, because the critic is used only during training.

## Self-check questions

1. Why does a DDPG actor tend to exploit critic errors, and why does that produce overestimation?
2. In TD3, why do both critics regress to the **same** target built from the minimum?
3. What exactly is perturbed in target policy smoothing, and what does the clip protect against?
4. Why are the actor and the target networks updated less often than the critics?
5. Why does SAC not need external exploration noise or a target actor?
6. Why is `-alpha log pi(a'|s')` inside the critic target, and what does it represent?
7. Why does the reparameterization trick give lower-variance gradients than REINFORCE?
8. Where does the `- sum log(1 - tanh^2(u_i))` term come from?
9. If the policy's entropy falls below `H_target`, in which direction does `alpha` move, and why?
10. Which action (replay or freshly sampled) enters each of SAC's three losses?

## Sources

- [Lecture 9](Lecture%209.pdf): primary source (DDPG recap, TD3, SAC, slide-specific corrections).
- [Week 5 notes](../week5/theory.md): DDPG in detail; [week 4 notes](../week4/theory.md): DQN, Double DQN and overestimation.
- [Fujimoto, van Hoof and Meger, *Addressing Function Approximation Error in Actor-Critic Methods*](https://arxiv.org/abs/1802.09477) (TD3): clipped double Q, target smoothing, delayed updates, Gaussian exploration.
- [Haarnoja et al., *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor*](https://arxiv.org/abs/1801.01290): maximum-entropy objective, soft policy iteration, reparameterized actor, tanh correction.
- [Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*](https://arxiv.org/abs/1812.05905): twin critics without a value network, automatic temperature tuning (slide 15's learned vs fixed temperature curves).
- [OpenAI Spinning Up: TD3](https://spinningup.openai.com/en/latest/algorithms/td3.html) and [SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html): implementation-level pseudocode used to cross-check the update order.
