# Week 5 — Theory Notes

Course: Algorithms and Methods of Reinforcement Learning  
Topic: Deep Deterministic Policy Gradient (DDPG), Lecture 8  
Primary source: [Lecture 8](Lecture%208.pdf), slides 1–21.

Week 4 introduced DQN: learn Q-values with a neural network, stabilize training with replay and a target network, and select the best discrete action. Lecture 8 extends these ideas to continuous actions by learning both an actor and a critic. The equations below use consistent notation and correct several inconsistencies in the slides. Implementation advice and the final NLP connection are explanatory extensions.

## Why DQN needs an extension

For a small discrete action space, DQN can output one value per action and choose `argmax_a Q(s,a)`. A continuous action might be a motor torque anywhere in `[-2,2]`, or a vector of joint commands. We cannot enumerate every possible action. Repeatedly solving a continuous maximization problem inside every action selection and TD target would also be expensive.

DDPG learns an actor `mu(s; theta)` that directly proposes a continuous action. A critic `Q(s,a; phi)` estimates its expected discounted return. The actor learns to choose actions the critic values highly; it approximates the action maximization rather than guaranteeing its exact solution.

DDPG is **model-free**, **off-policy**, and **actor-critic**. Model-free means it does not learn or require an explicit transition model. Off-policy means replayed transitions can come from older, noisy behavior policies, rather than only the current actor.

## Deterministic policy, noisy behavior

A stochastic policy `pi(a|s)` defines an action distribution. A deterministic policy produces one action:

```text
a = mu(s; theta)
```

For fixed parameters and a fixed state, the actor returns the same action. This does not imply a deterministic environment or noise-free training. During data collection:

```text
a_behavior = clip(mu(s; theta) + noise, action_low, action_high)
```

Exploration noise creates alternative actions to learn from. During evaluation, normally remove that noise. For bounded actions, an actor can use `tanh` and then scale and shift its output to the environment's actual bounds.

## The four networks

| Network | Input → output | Role |
|---|---|---|
| Online actor, `mu_theta` | State → action vector | Acts and learns the policy |
| Online critic, `Q_phi` | State and action → one scalar | Estimates return and supplies the actor's learning signal |
| Target actor, `mu_theta_target` | Next state → next action | Supplies a slowly changing action for the TD target |
| Target critic, `Q_phi_target` | Next state and target action → one scalar | Supplies a slowly changing bootstrap value |

Initialize each target as an exact copy of its online network. A typical critic concatenates state features with action features. Unlike DQN, it evaluates a supplied action instead of outputting a vector covering all discrete actions.

## Critic learning: regression toward a TD target

Store experience as `(s, a, r, s_next, terminal)` and sample a minibatch of size `B`. Here `a` is the action actually executed, including any exploration noise.

```text
a_next_i = mu_theta_target(s_next_i)
y_i = r_i + gamma * (1 - terminal_i)
                  * Q_phi_target(s_next_i, a_next_i)

L_critic(phi) = (1/B) * sum_i (Q_phi(s_i, a_i) - y_i)^2
phi <- phi - alpha_critic * gradient_phi L_critic
```

Treat `y_i` as a constant during the critic update: no gradient should flow into either target network. The target estimates one observed reward plus future return; it is not a directly observed full return.

At a genuine terminal state, the target is just `r_i`. An external time limit does not automatically make the underlying state terminal: bootstrap when the task continues conceptually. If a finite horizon is part of the task, represent the remaining horizon in the state and respect its terminal boundary.

The critic must use the replay action `a_i` on the prediction side. The observed reward and next state belong to that action, not to whatever action the current actor would choose now.

## Actor learning: differentiate through the critic

For states sampled from replay, maximize the critic's evaluation of the current actor:

```text
J_actor(theta) = (1/B) * sum_i Q_phi(s_i, mu_theta(s_i))

gradient_theta J_actor = (1/B) * sum_i [
    gradient_a Q_phi(s_i, a) evaluated at a = mu_theta(s_i)
    * gradient_theta mu_theta(s_i)
]

theta <- theta + alpha_actor * gradient_theta J_actor
```

The chain rule connects “how should the action change to increase Q?” with “how should the actor's weights change to produce that action?” The critic's parameters stay fixed for this step, but differentiation through its action input must remain enabled.

With a gradient-descent optimizer, use the negative objective:

```text
L_actor = -mean(Q_phi(states, mu_theta(states)))
```

Minimizing positive `mean(Q)` would train the actor to choose worse actions. Also, detaching the actor's action before passing it to the critic would break the actor gradient. We differentiate through the neural critic, not through the real environment.

## Slow target updates

After online updates, move both targets a little toward their online counterparts:

```text
theta_target <- (1 - tau) * theta_target + tau * theta
phi_target   <- (1 - tau) * phi_target   + tau * phi
```

Here `tau` is the weight of the **new online parameters** and is small. For example, `tau=0.005` retains 99.5% of the previous target and adds 0.5% of the online network. These soft updates reduce how rapidly the bootstrap target moves, but do not guarantee stable learning.

Some sources write `target <- rho*target + (1-rho)*online`, where `rho` is close to 1. This is the same rule with `rho=1-tau`. Check which coefficient a formula or implementation uses before choosing a value.

## Experience replay and OU noise

Replay stores past transitions and samples random minibatches. This reduces temporal correlation and allows reuse of interactions. It does not create new experience or guarantee coverage of useful actions.

The lecture uses Ornstein–Uhlenbeck (OU) noise, a mean-reverting process whose values are correlated across time. One discretization is:

```text
n_next = n + kappa * (m - n) * dt + sigma * sqrt(dt) * Normal(0, I)
```

`m` is the long-run noise mean (usually zero), `kappa` controls reversion, and `sigma` controls randomness. Reset the noise state between episodes. The lecture code uses the unit-time-step form. Temporally correlated perturbations can produce smoother exploration in physical control tasks; OU noise is an exploration choice, not a requirement of the DDPG update equations.

## Training loop

```text
Initialize online actor theta and critic phi
Copy them to target actor theta_target and target critic phi_target
Initialize replay buffer D

For each episode:
    Reset environment and exploration noise
    Repeat until termination or rollout truncation:
        Choose a = clip(mu_theta(s) + noise, low, high)
        Execute a; observe reward, next state, and episode flags
        Store (s, a, reward, next state, terminal) in D

        If enough transitions are available:
            Sample a minibatch from D
            Compute y using target actor and target critic, without gradients
            Update online critic on mean squared TD error using replay actions
            Update online actor on -mean(Q_phi(s, mu_theta(s)))
            Soft-update both target networks

        Move to the next state

Evaluate separately without exploration noise
```

Random-action warm-up before actor-based exploration is a useful implementation option. Keep rollout stopping logic separate from the terminal flag used to mask bootstrapping.

## Small worked example

Suppose a replay transition has reward `r=1`, discount `gamma=0.9`, and is not terminal. The target actor proposes a next action that the target critic values at `4`:

```text
y = 1 + 0.9 * 4 = 4.6
Q_phi(s, replay_action) = 3.0
TD error = 4.6 - 3.0 = 1.6
Squared critic error = 1.6^2 = 2.56
```

The critic update raises its prediction toward 4.6. Separately, if its action derivative at the current actor's output is positive, the actor gradient favors increasing that action coordinate locally. This is a local direction from an approximate critic, not proof that the action is globally optimal. If the transition were terminal, `y=1` instead.

## DQN and DDPG compared

| Question | DQN | DDPG |
|---|---|---|
| Typical action space | Small discrete set | Continuous vector |
| How is an action chosen? | Argmax of Q-values, with exploration | Actor output, with exploration noise |
| Critic input/output | State → Q-value for each action | State and action → one Q-value |
| Bootstrap action | Max over next actions | Target actor's next action |
| Networks | Online and target Q-networks | Online and target actor/critic pairs |
| Replay | Yes | Yes |
| Policy update | Implicit through Q | Explicit gradient through critic |

## Limitations and implementation checks

The lecture emphasizes interaction cost and sensitivity to learning rates, discounting, and architecture. A further consequence of actor-critic coupling is that an inaccurate critic can guide the actor toward actions with unrealistically high predicted values.

- Check action dimensions, scaling, and clipping against the environment.
- Train the critic on executed replay actions; train the actor on its current actions.
- Stop gradients through TD targets, but preserve gradients through the critic's action input during actor learning.
- Initialize both targets correctly and keep their updates slow.
- Monitor evaluation return as well as losses: a lower critic loss alone does not prove a better policy.
- Compare several seeds when assessing learning reliability; one successful rollout is insufficient evidence.

## Corrections and notation traps in Lecture 8

1. **Slide 9:** the displayed critic loss uses `Q(s_i, mu(s_i))` as its prediction. Standard replay-based critic training uses `Q(s_i, a_i)`, because the stored transition was generated by `a_i`. The current actor's action belongs in the actor objective.
2. **Slides 9–10:** the positive mean Q expression is an objective to maximize. Negate it when calling it a loss minimized by gradient descent.
3. **Slide 10:** despite the “Critic loss” heading, the displayed `J_mu` and its gradient describe the actor objective. The action derivative and actor-parameter derivative must be distinguished, as in the chain rule above.
4. **Slides 11–12:** slide 11 weights the old target by `tau`, while the pseudocode uses `tau` for the online network. Both conventions can work with complementary coefficient values; mixing them makes a supposedly slow update almost a full copy.
5. **Slides 12 and 17:** the simplified bootstrap expressions omit a terminal mask. Add it for tasks with terminal states, as slide 9 does.

## Connection to Assignment 2 and NLP (extension beyond this lecture)

The assignment asks for DRL on a chosen NLP or LLM task. DDPG illustrates useful ideas about policies, critics, rewards, and optimization, but ordinary language generation selects **discrete tokens**. Standard DDPG cannot directly differentiate through a sampled token ID; it is not the default algorithm for fine-tuning a language model.

An NLP project might optimize a text-generating policy from reward, or train a decision policy around a language system. Identify the actual action space and reward before choosing an algorithm. A continuous controller around an NLP system would need its own justified continuous-action formulation.

RLHF and methods such as PPO or DPO were not taught in this lecture. Treat them as additional study for the assignment. Synthetic demonstrations followed by supervised fine-tuning alone do not implement DRL; a preference-training route also needs its relationship to the assignment clarified.

## Self-check questions

1. Why does continuous action selection make a DQN-style exhaustive argmax difficult?
2. Why does the critic use replay actions while the actor uses current actions?
3. Which two networks compute the TD target, and why are they updated slowly?
4. Why does minimizing the actor loss require a minus sign?
5. How can a deterministic policy still explore?
6. What changes in the target at a true terminal state?
7. Why should DDPG not be applied directly to discrete token generation?

## Sources

- [Lecture 8](Lecture%208.pdf): primary source for the topic, architecture, objectives, pseudocode, OU noise, and slide-specific corrections.
- [Week 4 notes](../week4/theory.md): course context for DQN and replay.
- [Assignment 2 description](../assignment2/description.txt): the NLP/LLM requirement.
- [Lillicrap et al., Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971): original DDPG paper, supporting the continuous-control and actor-critic framing.
