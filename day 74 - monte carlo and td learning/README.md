# Monte Carlo and TD learning: turning experience into values when nobody hands you the rules

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates one episode read two
different ways, what each method writes into `V`, the noise and the bias measured side by
side, the step-size table that decides which one wins, n-step and TD(lambda), the eight
episodes that get two different answers, and the two ways an episode breaks the method.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_backups.png?raw=true)

Three ways to fill in the same update, with the part of the future each one actually
looks at drawn underneath it, and the two axes they differ on: how many branches a
backup covers, and how far ahead it reaches.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_algorithm.png?raw=true)

The figure above is the whole algorithm: what the learner is handed, the two control
flows it can run over the same episodes, and the knob that sits between them.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_overview.png?raw=true)

Day 73 had the rules written down, so the value of a policy was a linear solve. Here the
learner gets episodes and nothing else, and there are two ways to turn them into the same
numbers:

```
Monte Carlo   V(s) <- V(s) + alpha * (       G_t        - V(s))
TD(0)         V(s) <- V(s) + alpha * ( r + gamma V(s')  - V(s))
```

Monte Carlo waits for the episode to end and uses what actually happened. TD takes one real
step and then leans on its own current estimate for the rest. The policy being evaluated is
fixed and the model is still known to *us*, so every estimate here is scored against the
exact answer rather than against another estimate.

## Two worlds

| world | states | mean episode | V(start) |
|---|---|---|---|
| grid (Day 73, under Day 73's optimal policy) | 9 | 5.25 steps | +0.7453 |
| walk (19-state random walk) | 19 | 70.0 steps | 0.0000 |

Both episode lengths are solved rather than sampled: the expected number of steps to
absorption is `solve(I - P, 1)`, the same trick Day 73 used for its trap probabilities.

## One episode, two targets

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_0.png?raw=true)

```python
G = returns_from(rewards)             # what actually happened, from t to the end
mc_target = G[t]

tail = nexts[t]                       # where that one step led
v_next = 0.0 if tail in world.terminal else V[tail]
td_target = rewards[t] + gamma * v_next
```

Both targets are estimates of the same number. How much they move is not the same at all -
measured with the exact `V` on both sides, so only the target noise is being compared:

| world | Monte Carlo target | TD target | ratio |
|---|---|---|---|
| grid | std 0.2468 | std 0.0347 | 7.12x |
| walk | std 1.0000 | std 0.1000 | 10.00x |

The walk's 10.00 is arithmetic: the return from the centre is +1 or -1, and the TD target is
the neighbour's value, +0.1 or -0.1.

## Bias and variance

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_2.png?raw=true)

`V(start)` after 200 episodes, over 400 independent runs:

| method | mean | bias | variance | mse |
|---|---|---|---|---|
| Monte Carlo (running average) | 0.7481 | +0.0028 | 0.00069 | 0.00070 |
| Monte Carlo (constant 0.05) | 0.7369 | -0.0085 | 0.00147 | 0.00154 |
| TD(0) (constant 0.05) | 0.4656 | **-0.2797** | 0.00132 | 0.07955 |

TD's bias is a budget, not a limit: it is bootstrapping off a `V` that is still mostly
zeros, and tabular TD(0) converges to the same exact values given enough episodes.

## The step size decides more than the update rule does

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_1.png?raw=true)

```python
def step_size(alpha, decay, count):
    return alpha if decay == 0.0 else alpha / (count ** decay)
```

| step rule | grid MC | grid TD | walk MC | walk TD |
|---|---|---|---|---|
| constant 0.02 | 0.0844 | 0.3889 | 0.1980 | 0.4147 |
| constant 0.05 | 0.0545 | 0.1497 | 0.1071 | 0.2706 |
| constant 0.10 | 0.0812 | 0.0605 | 0.1604 | 0.1198 |
| constant 0.20 | 0.1231 | 0.0954 | 0.2468 | **0.0693** |
| constant 0.30 | 0.1560 | 0.1203 | 0.3157 | 0.1261 |
| 1 / n | **0.0389** | 0.3399 | 0.0968 | 0.3583 |
| 1 / n^0.7 | 0.0536 | 0.0470 | 0.1291 | 0.2272 |

Monte Carlo can use `1/n` because a return is a sample of something that never changes; TD
cannot, because its target is built from `V` - `1/n` is the best cell of the MC column and
the second-worst of the TD column in both worlds, beaten only by a step size that is simply
too small. On the grid (5.25-step episodes) the best cell overall is Monte Carlo's; on the
walk (70-step episodes) it is TD's. Episode length is the difference that seems to matter,
but these two worlds differ in more than that, so read it as two data points rather than an
experiment that isolates one variable.

## n-step and TD(lambda)

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_3.png?raw=true)

| n | 1 | 2 | 4 | 8 | 16 | 32 | 64 | whole episode |
|---|---|---|---|---|---|---|---|---|
| rms | 0.0802 | **0.0688** | 0.0696 | 0.1018 | 0.0999 | 0.1311 | 0.1880 | 0.2742 |
| sem | 0.0058 | 0.0056 | 0.0053 | 0.0045 | 0.0076 | 0.0124 | 0.0167 | 0.0259 |
| best alpha | 0.20 | 0.10 | 0.05 | 0.02 | 0.02 | 0.02 | 0.02 | 0.02 |

The last column is the same estimator as the others (every-visit, constant step), so it
really is `n` running past the end of the episode rather than a different method. The three
columns on the left are separated by less than their standard errors - a plateau, not a
winner - while the right-hand end is clearly worse.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_4.png?raw=true)

| lambda | 0.00 | 0.40 | 0.80 | 0.90 | 0.95 | 0.99 | 1.00 |
|---|---|---|---|---|---|---|---|
| rms | 0.0733 | **0.0671** | 0.0768 | 0.1069 | 0.1107 | 0.1749 | 0.2958 |
| sem | 0.0035 | 0.0035 | 0.0052 | 0.0095 | 0.0079 | 0.0192 | 0.0273 |

`lambda` averages every n-step return at once, and in practice it is implemented with an
eligibility trace rather than a sum:

```python
e *= gamma * lam
e[s] += 1.0
dV += alpha * delta * e
```

Forward view and backward view are the same updates when held to the end of the episode:
over 200 episodes the largest disagreement is 4.7e-16, against individual updates averaging
0.45 per episode. Offline, `lambda = 1` is *exactly* every-visit Monte Carlo (the module
asserts it); it is the online accumulating-trace version that is unstable, and 2 of the 5
step sizes tried at `lambda = 1.0` diverged.

## The same data, two different answers

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2074%20-%20monte%20carlo%20and%20td%20learning/imgs/day74_5.png?raw=true)

Eight episodes - `A, 0 -> B, 0`, then `B, 1` six times, then `B, 0` - replayed until neither
rule moves:

| | V(A) | V(B) |
|---|---|---|
| batch Monte Carlo | 0.00 | 0.75 |
| batch TD(0) | **0.75** | 0.75 |

Monte Carlo minimises squared error against the returns that were observed; A was seen once
and that episode returned 0. TD counts transitions instead, which is the value of A in the
maximum-likelihood MDP built from the data. Neither is a bug, and TD's is the one that
generalises.

## The step size never goes away

| step rule | rms@250 | rms@1000 | rms@4000 |
|---|---|---|---|
| constant 0.30 | 0.1172 | 0.1160 | 0.1082 |
| constant 0.10 | 0.1316 | 0.0640 | 0.0474 |
| constant 0.03 | 0.4120 | 0.0827 | 0.0286 |
| 1 / n^0.7 | 0.0917 | 0.0404 | 0.0189 |

Each checkpoint averages +/- 100 episodes as well as 8 runs, because a single episode's
error is noisy enough that a trend read off three of them would be noise. A constant step
converges to a distribution, not a point: 0.30 is flat at about 0.11 from 250 episodes
onwards, while the decaying rule keeps going down. Which is what you want when the world
moves. With the step cost changing from -0.04 to -0.40 halfway through (and `V(start)`
from +0.7453 to -1.3003), Monte Carlo with `1/n` is 3.0x better before the change and 6.3x
worse after it (0.0276 / 0.8916 against 0.0824 / 0.1409).

## Two ways the episode itself breaks the method

| handling (6-step cap, 34.2% of episodes cut off) | V(start) | rms |
|---|---|---|
| no cap (the full episode) | 0.7505 | 0.0574 |
| cap, bootstrap at the cut | 0.7461 | 0.0562 |
| cap, treat the cut as the end | **0.2963** | **0.3498** |

A time limit is not an ending; treating it as one throws away the +1 at the end of the
episode, so every square comes out low - 6.2x the error, silently. And in the other
direction, an improper policy whose episodes never finish leaves Monte Carlo with nothing to
average: pointing every square "down" makes the probability of ever reaching a terminal
square **0.0 from the start square** (only 4 of the 9 squares can still escape, via the top
row, so a uniformly random start gets out 4.8% of the time). Monte Carlo then averages
returns cut off at the 2,000-step cap, `V(start) = -79.01`, while TD bootstraps steadily
down to -35.86 without ever needing an ending.

## Complexity

| Operation | Cost |
|---|---|
| one Monte Carlo update | O(1) per visit, but only after the episode ends |
| one TD(0) update | O(1) per step, available immediately |
| one n-step update | O(n) per step as written here (O(1) with a rolling sum) |
| TD(lambda), forward view | O(T) per episode, and it needs the whole episode |
| TD(lambda), backward view | O(S) per step for the trace vector, online |
| memory | O(S) for V, plus O(S) for the trace |

## References

- [Sutton & Barto, *Reinforcement Learning*, chapters 5-7 and 12](http://incompleteideas.net/book/the-book.html) - the A/B batch example is their Example 6.4
- [Sutton (1988), *Learning to Predict by the Methods of Temporal Differences*](https://link.springer.com/article/10.1007/BF00115009)
- [Schulman et al. (2015), *Generalized Advantage Estimation*](https://arxiv.org/abs/1506.02438) - the same lambda, inside a policy-gradient method
