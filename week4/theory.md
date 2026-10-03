# Week 4 — Theory Notes

Course: Algorithms and Methods of Reinforcement Learning
Topic: Q-learning and Deep Q-Learning (Lecture 7)

Tabular Q-learning, the TD target, epsilon-greedy, and off-policy control were covered in `week1/theory.md` and `week3/theory.md`. This file covers what changes when the Q-table becomes a neural network: the DQN loss, the two stabilizing mechanisms (target network and experience replay), the training loop, and Double DQN.

## From Q-table to Q-function

A Q-table has one entry per state-action pair. That works for FrozenLake (16 states) and the 10x10 grid (79 free cells), but the table grows multiplicatively with each state dimension (the curse of dimensionality: adding a single extra input feature multiplies the number of states). Raw images, sensor vectors, or a battery level combined with positions make an explicit table impossible.

The fix is to replace the table with a parametric function approximator:

```
Q(s, a)  ->  Q(s, a; theta)
```

For discrete actions, the common design is one network that takes the state and outputs one Q-value per action (the output layer has `|A|` units). This gives a single forward pass to evaluate all actions, which is what `argmax_a Q(s,a;theta)` needs.

## The DQN loss

Tabular Q-learning moves a single cell toward its TD target. A network cannot update one entry in isolation, so the update becomes a regression: make `Q(s,a;theta)` match a target `y` by minimizing a squared Bellman error:

```
y = r + gamma * max_a' Q(s', a'; theta_minus)                  (TD target)
L(theta) = ( y - Q(s, a; theta) )^2                             (squared Bellman error)
```

- `theta` are the online network's weights, updated by gradient descent.
- `theta_minus` are the target network's weights, held fixed between periodic copies (below).
- Terminal transitions use `y = r` only (no bootstrap). In the code this is written `y = r + gamma * (1 - done) * max_a' Q_target(s', a')`.

The gradient step is parameter-space gradient descent: `theta <- theta - alpha * grad_theta L`. The lecture writes the update as a value update in places (`Q <- Q + alpha[...] grad Q`), which is only a loose analogy. The correct parametric form is the gradient of the loss with respect to `theta`.

## Why two stabilizers are needed

Naively combining a neural network with bootstrapped Q-learning is unstable. Two problems appear:

1. **Moving target**: the target `y` depends on the same network being trained, so every gradient step also moves the target. The lecture describes this as "chasing a nonstationary target."
2. **Correlated samples**: consecutive transitions from one trajectory are highly correlated. Training on them in order makes the gradient steps push the network in the same direction repeatedly, which causes divergence or catastrophic forgetting of earlier experience.

Two mechanisms address these directly:

### Target network

A second network with identical architecture holds the parameters `theta_minus`. It supplies the bootstrap term in the TD target. Every `C` steps (a hyperparameter), its parameters are overwritten with the online network's parameters (a **hard update**). Between copies the target is fixed, so the regression problem is stationary for that window. Soft (Polyak) updates `theta_minus <- tau*theta + (1-tau)*theta_minus` are an equivalent alternative.

### Experience replay

Transitions `(s, a, r, s', done)` are stored in a buffer (capacity N, e.g. 50,000). Each training step samples a random minibatch from the buffer rather than using the most recent transition. This breaks the temporal correlation, reuses each transition many times (better sample efficiency), and keeps old experience in the training distribution, which avoids forgetting rare rewards.

## DQN Algorithm 1 (as implemented in the lecture)

```
Initialize replay memory D with capacity N
Initialize Q with random weights theta
Initialize target network theta_minus = theta
for each episode:
    s = initial state
    for each step:
        with probability epsilon: a = random action
        otherwise:               a = argmax_a Q(s, a; theta)
        execute a, observe r, s', done
        store (s, a, r, s', done) in D
        sample random minibatch of transitions from D
        y_j = r_j                                            if done_j
        y_j = r_j + gamma * max_a' Q(s'_j, a'; theta_minus)  otherwise
        gradient step on (y_j - Q(s_j, a_j; theta))^2 w.r.t. theta
        every C steps: theta_minus <- theta
```

Only the **online** network chooses actions. The target network appears only inside the target `y`. (The lecture's slide 14 says the target network selects the epsilon-greedy action; that is inconsistent with its own Algorithm 1 and with standard DQN, and should be ignored.)

Warm-up: before training starts, the buffer is filled with some random interactions so the first minibatches are not dominated by a single trajectory.

## Practical training loop details

- **Epsilon schedule**: linearly or exponentially decay epsilon from about 1.0 to a small floor (0.05 to 0.1) over the first part of training.
- **Loss**: squared error (MSE) or Huber loss. Huber limits the gradient magnitude for large TD errors, which helps when rewards are on a large scale.
- **Gradient clipping**: clip the gradient norm (e.g. 10) to guard against occasional large TD errors.
- **Truncation vs. termination**: a true terminal state (goal reached, battery empty) sets `done=True` and masks the bootstrap. A time-limit truncation does **not** mean the state is terminal, so the bootstrap should still be used.

## Worked example: the lecture's Lunar Lander model

The lecture's Lunar Lander uses an 8-dimensional observation (x, y, vx, vy, angle, angular velocity, two leg-contact flags) and a 4-action output (do nothing, left engine, main engine, right engine). The network is fully connected with two hidden layers of 32 and 64 units. It is a standard example of a DQN with a small MLP and a continuous observation vector.

## Double Q-learning and Double DQN

Standard Q-learning and DQN use the same `max` to both **select** the best next action and **evaluate** its value. If the Q-estimates are noisy, `max` is biased upward (the maximum of noisy estimates overestimates the true maximum), so the bias propagates through bootstrapping.

Double Q-learning separates the two roles, using two estimators `Q^A` and `Q^B`. Each update picks the argmax with one estimator and evaluates it with the other:

```
a* = argmax_a Q^A(s', a)
Q^A(s,a) <- Q^A(s,a) + alpha * ( r + gamma * Q^B(s', a*) - Q^A(s,a) )
```

Double DQN (DDQN) applies the same idea with the existing networks, avoiding a second full network. The online network selects the action and the target network evaluates it:

```
y = r + gamma * Q_target( s', argmax_a Q_online(s', a) )
```

The lecture's DDQN slides write the target with an ambiguous `a`. The intended form is the one above: the argmax comes from the online network, and the evaluation comes from the target network.

## Slide problems to avoid when reusing this material

1. Slide 14: the target network does not select actions in DQN. Only the online network acts.
2. Slide 16: the update is written as a tabular value update with a gradient term. The correct form is a gradient step on the loss with respect to `theta`.
3. Slide 27: the `td_target` helper (`self.td_estimate(next_state, action)`) uses the online network and the batch's own action, and omits reward, discount, and the done mask. It is not a DQN target. The correct target uses `r + gamma*(1-done)*max_a' Q_target(s',a')`.
4. Slide 8: the tabular `q_table` is shaped `(4, 4, 4)`. It should have shape `(n_states, n_actions)`. `np.argmax` over a 2D slice of a state row returns a flat index, not an action index, unless the shape is right.
5. Slide 25 says 64 frames per batch; slide 27 uses 32. Either is valid; the choice is a hyperparameter.
6. Slide 26: the `DQN` class header appears twice in the code block. It is a copy artifact.
