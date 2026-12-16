# A2C and GAE: replacing the return in the policy gradient with a prediction of it

More details in:
https://medium.com/100-days-of-python

One runnable file: `actor_critic.py` (about 18 s). The world is small enough that the true
policy gradient is solved for, so the bias introduced here is computed rather than estimated.

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates one episode turning into
deltas and then into advantages, the exact bias of GAE(lambda) for three critics, the
bias-against-spread trade, A2C with a critic it has to learn as it goes, the time-limit
bootstrap, and the difference between lambda and gamma.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2079%20-%20actor%20critic%20and%20gae/imgs/day79_lead.png?raw=true)

One actor, one critic, a line of arithmetic between them and a dial.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2079%20-%20actor%20critic%20and%20gae/imgs/day79_overview.png?raw=true)

Day 78 weighted step `t` by `G_t`, the return actually collected from there on: unbiased, and
noisy - 366 episodes before the estimate was as large as the gradient, or 148 once the square
average `V(s)` was subtracted from it. (Those are Day 78's "reward to go" and "+ value
baseline" rows; today's `lambda = 1` is the second of the two.) Today a critic predicts that
return and the weight becomes an advantage built from its predictions:

```
delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
A_t     = delta_t + gamma * lam * A_{t+1}
```

`lambda = 0` is one step; `lambda = 1` telescopes back to `G_t - V(s_t)`, which is Day 78's
baseline. The world is Day 73's grid - Russell & Norvig's 4x3 world from AIMA figure 17.1 -
and the policy used for the measurements has `J = 0.5699` against a ceiling of `0.7453`, with
a true gradient of length `0.0843`. (AIMA prints `0.705` for that square: this module charges
the step cost on the square you land on, so every value here sits exactly `0.04` above the
book's, with an identical optimal policy.)

## GAE is a dial, not a number of steps

Expanded, GAE(lambda) is a weighted average over *every* n-step estimator, with weight
`(1-lambda) * lambda^(n-1)` on the n-step one. Checked rather than quoted: the backward
recursion and the explicit mixture agree to `2e-16 / 4e-16 / 2e-15` at lambda = 0.3, 0.7, 0.9.

## What the critic costs, exactly

The conditional mean of GAE(lambda) satisfies a linear system, so the expected gradient is
solved for and compared with the true one. No episodes are drawn in this table.

| critic rms error | lam 0 | lam 0.5 | lam 0.9 | lam 0.95 | lam 0.99 | lam 1 |
|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 0.05 | 0.257 | 0.140 | 0.035 | 0.018 | 0.004 | **0.000** |
| 0.20 | **1.028** | 0.561 | 0.141 | 0.073 | 0.015 | **0.000** |

Each cell is how far the expected gradient moves, in units of the true gradient's own length.
Two of these zeros are identities rather than small numbers, and both come back as 2e-15 -
floating point rather than luck. A correct critic is unbiased at every lambda.
**lambda = 1 is unbiased for any critic at all**,
because there the advantages telescope to `G_t - Vhat(s_t)` and a wrong critic shifts every
action in a square by the same amount - which Day 78 showed multiplies into exactly zero.
Below 1 that protection goes: with an rms error of 0.20, against values living between -0.35
and 0.91, lambda = 0 moves the expected gradient further than its own length.

## What each half costs

Bias exact, spread sampled over 30,000 episodes, critic rms error 0.05.

| lambda | bias / \|grad J\| | spread / \|grad J\| | episodes to be close | uphill with 32 | bias, in sems |
|---|---|---|---|---|---|
| 0 | 0.257 | 4.2 | **18** | 1.000 | 10.6 |
| 0.5 | 0.140 | 4.6 | 22 | 1.000 | 5.1 |
| 0.9 | 0.035 | 8.0 | 65 | 0.996 | 1.1 |
| 0.95 | 0.018 | 9.6 | 92 | 0.993 | 0.8 |
| 1 | **0.000** | 12.2 | 148 | 0.981 | 0.6 |

"Episodes to be close" is `var / (|grad J|^2 - bias^2)`, and there is no such number once the
bias alone is already a gradient-length. The last column is the cross-check that earns the
word *computed*: the sampled mean lands where the linear system said it would, 10.6 standard
errors from the true gradient at lambda = 0 and within one at lambda = 1.

lambda = 1 lands on 148, the same number Day 78 measured for its value-baseline row - but
that is this critic being nearly right, not an identity: with the rms 0.20 critic the same
lambda = 1 costs 157. Swap that critic in (same seed, same 30,000 episodes, only the critic
changes) and lambda = 0 goes from an eighth of the cost to **never**:

| lambda | bias | spread | episodes |
|---|---|---|---|
| 0 | 1.028 | 5.2 | **never** |
| 0.95 | 0.073 | 10.0 | 101 |
| 1 | 0.000 | 12.5 | 157 |

How far down the dial you can go is a property of your critic, not of the algorithm.

## A2C, with a critic it has to learn as it goes

Critic starts at zero, fitted towards the same lambda-return the actor was handed. Each lambda
tuned at its own step size on separate seeds; 1,200 episodes, an update every ten.

| lambda | lr | median J | mean J | sem | < .65 | per seed |
|---|---|---|---|---|---|---|
| 0 | 6 | 0.729 | 0.733 | 0.0027 | 0/8 | 0.74 0.73 0.73 0.73 0.74 0.74 0.73 0.73 |
| 0.5 | 24 | **0.738** | 0.737 | 0.0026 | 0/8 | 0.73 0.73 0.74 0.73 0.74 0.74 0.74 0.73 |
| 0.9 | 12 | 0.735 | 0.660 | 0.0518 | 2/8 | 0.74 0.51 0.74 0.74 0.73 0.74 0.72 0.36 |
| 0.95 | 6 | 0.733 | 0.678 | 0.0375 | 2/8 | 0.74 0.51 0.74 0.74 0.73 0.74 0.51 0.73 |
| 1 | 2 | 0.716 | 0.689 | 0.0291 | 1/8 | 0.73 0.71 0.71 0.72 0.70 0.73 0.49 0.73 |

Read the per-seed column before the means: tuning on four seeds can hand a weight a step size
that then fails one of the eight reported runs, which is why three of the means sit so far
below their medians. On medians, lambda = 1 is at 0.716 against 0.738 for lambda = 0.5. Day 78
measured 0.703 for that same weight in the same budget; the difference is mostly that the
step-size grid below runs further.

| lambda | 0.03 | 0.1 | 0.3 | 1 | 2 | 3 | 6 | 12 | 24 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | −0.30 | 0.48 | 0.67 | 0.71 | 0.73 | 0.73 | 0.74 | 0.74 | 0.73 |
| 0.5 | −0.15 | 0.49 | 0.66 | 0.72 | 0.73 | 0.74 | 0.74 | 0.74 | 0.74 |
| 0.9 | −0.08 | 0.47 | 0.64 | 0.71 | 0.73 | 0.73 | 0.74 | 0.74 | 0.44 |
| 0.95 | −0.08 | 0.47 | 0.64 | 0.71 | 0.73 | 0.73 | 0.74 | 0.57 | 0.12 |
| 1 | −0.11 | 0.46 | 0.63 | 0.71 | 0.72 | 0.62 | 0.44 | −0.18 | −0.83 |

That is the sweep, as medians over the tuning seeds. Every row climbs and then falls over, and
where it falls over moves with lambda: taking "still works" to mean within 0.01 of that row's
own best, the largest step that still works is 12, 24, 12, 6, 2 as lambda goes 0, 0.5, 0.9,
0.95, 1. That tracks the spread column above from lambda = 0.5 onwards (lambda = 0 and 0.5 are
not separable, which their spreads of 4.2 and 4.6 would predict), and it is what less spread
actually buys: not score directly, but how big a step survives. An earlier version of this
sweep stopped at 3.0, where every lambda < 1 was still climbing - and duly reported that they
all "chose" 3.

## Four ways this goes wrong quietly

| clock | cut off | bias | sems | uphill | bias, no bootstrap | sems | uphill |
|---|---|---|---|---|---|---|---|
| 6 | 77.0% | 0.50 | 13.1 | 0.997 | 0.70 | 5.7 | 0.952 |
| 10 | 28.1% | 0.23 | 3.5 | 0.989 | **0.93** | 7.7 | **1.000** |
| 20 | 1.6% | 0.07 | 0.9 | 0.995 | 0.12 | 1.3 | 0.997 |
| none | 0.0% | 0.08 | 0.9 | 0.997 | 0.08 | 0.9 | 0.997 |

**A clock is not the world ending.** The last row is the floor of the measurement, and the
`sems` columns say which rows are readings: only 6 and 10 are resolved, while 20 sits inside
the floor. A clock cutting 28% of episodes costs 23% of the gradient with the bootstrap term
and 93% without it - and the uphill columns are the silent part, because the four-times-more-
biased estimator points uphill 1.000 of the time against 0.989 for the correct one. The
handiest metric prefers the bug.

At a limit of 6 even the correct version is 50% off. The control says why: rerun that row
with a *correct* critic, where a bootstrapped cut-off leaves no critic error at all, and it
still reads 0.52 (13.6 sems). That residual is the clock changing which squares you stand on -
a changed distribution, which no bootstrap value repairs.

**Fitting the critic on the batch it is subtracted from.** Wrong in principle; 0.2 standard
errors here, so this world cannot see it.

**Normalising the advantages per batch.** 2.1 standard errors, which eight seeds cannot
carry. What is visible is that the tuned step size moves from 3 to 1 - comparing the two at a
fixed step size measures that rescaling.

**Treating lambda and gamma alike.** With a correct critic every lambda gives the same
expected gradient to `3.5e-17`. Four values of gamma give four different optimal policies
(`>>>^^^>^v` at 0.5 through `>>>^^^<<<` at 1): a discount that is too impatient answers a
different question, and answers it well.

## Complexity

| Operation | Cost |
|---|---|
| one advantage sweep | O(T) per episode, one backward pass |
| one gradient estimate | O(total steps in the batch) |
| the exact bias of GAE(lambda) | one 9x9 linear solve per lambda |
| critic update | O(states touched) for a table; O(parameters) otherwise |

## References

- [Russell & Norvig, *AIMA*, chapter 17](https://aima.cs.berkeley.edu/) - where the 4x3 grid comes from (figure 17.1)
- [Sutton, McAllester, Singh & Mansour (2000), *Policy gradient methods for reinforcement learning with function approximation*](https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation) - the theorem the exact gradient here comes from, including the actor-critic form
- [Schulman, Moritz, Levine, Jordan & Abbeel (2016), *High-dimensional continuous control using generalized advantage estimation*](https://arxiv.org/abs/1506.02438) - GAE
- [Mnih et al. (2016), *Asynchronous methods for deep reinforcement learning*](https://arxiv.org/abs/1602.01783) - A3C, of which A2C is the synchronous version
- [Sutton & Barto, *Reinforcement Learning*, chapters 12-13](http://incompleteideas.net/book/the-book.html) - chapter 12 is eligibility traces and the same lambda one level down; chapter 13 is policy gradient methods and actor-critic
- [Pardo, Tavakoli, Levdik & Kormushev (2018), *Time limits in reinforcement learning*](https://arxiv.org/abs/1712.00378) - why a time limit needs the bootstrap term
