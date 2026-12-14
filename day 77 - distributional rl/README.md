# Distributional RL: learning the whole spread of outcomes, not just the average

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the two routes with the
same average, what the shape of the loss decides, C51's projection and its clamping, QR's
quantiles and the Huber blur, CVaR as a slice of the same row, and what each of the three
tables ends up holding.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_algorithm.png?raw=true)

The same Bellman update, and three different things to keep on the left of it: one number,
a histogram on a fixed grid, or a row of quantiles.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_overview.png?raw=true)

Day 76 kept one number per (state, action): `Q(s, a)`, the mean return. Today that number
becomes a whole distribution, `Z(s, a)`, and the update barely changes shape:

```
Z(s, a)  <-  r  +  gamma * Z(s', a')
```

read the whole next distribution, scale it by `gamma`, slide it along by the reward. What
changes is what you have to store on the left, and every method below is a different answer
to that one question.

## Two routes home, and the number that cannot tell them apart

| from the start | mean | worst case | P(worse than -20) | CVaR at 20% |
|---|---|---|---|---|
| the fast road | -15.0 | -43 | 0.20 | **-39.0** |
| the slow road | -15.0 | -16 | 0.00 | **-16.0** |

The fast road's return distribution is `{-43: 0.1, -35: 0.1, -10: 0.4, -8: 0.4}`; the slow
road's is `{-16: 0.5, -14: 0.5}`. Their averages are **identical**, so every algorithm up to
Day 76 is exactly indifferent between them and the argmax tie-break decides which one you
drive every day. One of them strands you one morning in five.

The world is a DAG ending at home, so one backward pass writes the exact return distribution
down. Against 60,000 sampled episodes the largest gap in any atom's probability is 0.0006,
which is what makes everything below scoreable against the truth rather than against another
estimate.

## What makes a quantile a quantile is the shape of the loss

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_1.png?raw=true)

Fit a single number to the same 4,000 returns under different losses:

| tau | squared error fits | pinball fits | the true quantile |
|---|---|---|---|
| 0.05 | -15.02 | -42.99 | -43.00 |
| 0.15 | -15.02 | -34.98 | -35.00 |
| 0.50 | -15.02 | -9.94 | -10.00 |
| 0.75 | -15.02 | -8.06 | -8.00 |
| 0.95 | -15.02 | -8.00 | -8.00 |

Read the second column first: it is the same number on every row, because a squared error
has one minimiser and it is the mean (-15.02 here against a true -15.00), whatever `tau` you
asked for. The pinball loss charges `tau` for being under and `1 - tau` for being over, and
that asymmetry is the entire mechanism - it moves the minimiser to the point with `tau` of
the mass below it.

## C51: pin the values to a grid, let the probabilities move

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_2.png?raw=true)

| atoms | spacing | mean it reports | Wasserstein-1 | Cramér |
|---|---|---|---|---|
| 5 | 10.25 | -15.0 | 3.395 | 1.057 |
| 11 | 4.10 | -15.0 | 0.928 | 0.474 |
| 21 | 2.05 | -15.0 | 0.292 | 0.230 |
| 51 | 0.82 | -15.0 | 0.293 | 0.233 |

The projection splits each atom between its two neighbours in exactly the proportion that
keeps the mean, so the mean survives at every resolution and only the shape blurs.

### the one line that can quietly ruin it

```python
v = min(max(v, z[0]), z[-1])      # anything past the end is clamped onto the end
```

| lowest atom | reaches the real worst case | fast looks like | slow looks like | it picks |
|---|---|---|---|---|
| -43 | yes | -15.0 | -15.0 | a coin toss |
| -34 | no | -14.0 | -15.0 | the fast road |
| -30 | no | -13.2 | -15.0 | the fast road |
| -24 | no | -12.0 | -15.0 | the fast road |

A floor of -30 turns a -43 morning into a -30 one. The fast road gains 1.8 it never earned,
the tie becomes a preference for the risky route, and the reported worst case is exactly the
number you chose rather than anything the world ever did - while the histogram still sums to
one. Nothing in the output says the support was too short.

## QR-DQN: pin the probabilities, let the values move

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_3.png?raw=true)

Turning C51 inside out removes the support, and with it the clamping. The Huber width is not
free, though. The true quantiles here are -43 (lowest), -10 (middle) and -8 (highest):

| kappa | lowest | middle | highest | how far the "good" quantiles sit from either real outcome | Wasserstein-1 |
|---|---|---|---|---|---|
| 0.10 | -42.87 | -9.91 | -8.06 | 0.09 | 0.676 |
| 0.25 | -42.67 | -9.76 | -8.16 | 0.23 | 0.791 |
| 1.00 | -41.81 | -9.44 | -8.62 | 0.61 | 1.172 |
| 4.00 | -37.99 | -10.96 | -9.16 | 1.08 | 2.450 |

Inside a band of width `kappa` the loss is a squared error, and a squared error returns a
mean - so each quantile settles on its own weighted average of whatever is near it instead
of on a value the world actually produces. Nine of the eleven quantiles belong on the two
good mornings, which are 2.0 apart. They do not collapse into one number: the row stops
being a step and becomes a **ramp**, and the average distance from each of those nine to the
nearer of the two real outcomes grows from 0.09 to 1.08 as `kappa` goes from 0.1 to 4.
Robustness is not free; it is paid for in the resolution of the thing you came for.

## The same experience, three different tables

6,000 episodes, 11 atoms or quantiles, for the fast road:

| | the fast road | | | | the slow road | | | |
|---|---|---|---|---|---|---|---|---|
| | true | TD | C51 | QR | true | TD | C51 | QR |
| mean | -15.0 | -15.12 | -15.12 | -14.39 | -15.0 | -14.95 | -15.02 | -14.92 |
| CVaR at 20% | -39.0 | — | -38.85 | -34.74 | -16.0 | — | -19.32 | -15.34 |
| Wasserstein-1 | 0 | — | 1.86 | 1.38 | 0 | — | 1.98 | 0.77 |

All three recover the mean. What the extra machinery buys is the second row - a method that
keeps only the mean has no entry there at all. Note that the two routes do not rank the two
distributional methods the same way: C51 is much closer on the fast road's tail (-38.85
against a true -39.0) while QR is closer on the slow road overall (W1 0.77 against 1.98).

| n | C51 floor | C51 after learning | QR floor | QR after learning | QR with 5x the data |
|---|---|---|---|---|---|
| 5 | 3.395 | 4.701 | 0.800 | 1.332 | 1.344 |
| 11 | 0.928 | 1.858 | 0.600 | 1.383 | 1.213 |
| 21 | 0.292 | 0.846 | 0.314 | 1.984 | 1.015 |
| 51 | 0.293 | 0.635 | 0.129 | 2.014 | 1.375 |

(The "floor" columns are what each representation could do with no learning at all: the
projection of the exact distribution onto n atoms, and the exact n-quantile summary of it.)

C51 improves with resolution and stays above its own floor, which is what it should do. QR
gets *worse* with resolution at this budget, and it is worth being careful about why. Part
of it is the budget - five times the data takes 21 quantiles from 1.98 to 1.01 - but 1.01 is
still 3.2x QR's own floor of 0.31. Changing one other thing says where the rest is:

| kappa | episodes | Wasserstein-1 |
|---|---|---|
| 1.0 | 6,000 | 1.984 |
| 1.0 | 30,000 | 1.015 |
| 0.1 | 6,000 | 1.534 |
| 0.1 | 30,000 | **0.489** |

At n = 21, dropping the Huber width from 1.0 to 0.1 buys more than five times the data does.
The residual is mostly the bias from the section above, not the resolution - though more
quantiles are not free either, since each one is a number that has to be learned.

## Risk is a reweighting of numbers you already have

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_4.png?raw=true)

| alpha | exact: fast / slow | the exact choice | learned: fast / slow | the learned choice |
|---|---|---|---|---|
| 0.05 | -43.0 / -16.0 | the slow road | -42.04 / -15.61 | the slow road |
| 0.10 | -43.0 / -16.0 | the slow road | -41.31 / -15.53 | the slow road |
| 0.20 | -39.0 / -16.0 | the slow road | -34.52 / -15.43 | the slow road |
| 0.50 | -21.6 / -16.0 | the slow road | -19.74 / -15.26 | the slow road |
| 1.00 | -15.0 / -15.0 | a coin toss | -14.38 / -15.02 | the fast road |

Nothing is retrained between those rows. CVaR at `alpha` is the average of the quantiles
below `alpha`, so once the row exists, how cautious the agent is becomes a choice about which
slice of it to read. A sweep over `alpha` finds no level at all where the fast road is
strictly better: the two curves do not cross, they **touch** at `alpha = 1`, which is the
mean, where it merely ties.

At every level a cautious agent would actually use, the *learned* table makes the same call
as the exact one - a distribution is close enough to act on long before it is close enough to
be called accurate. The exception is the last row, where it picks the fast road: there it is
choosing between two numbers that are supposed to be equal, so a small error decides it.

## Does it make the average better?

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2077%20-%20distributional%20rl/imgs/day77_5.png?raw=true)

The absolute error in the mean at the start, over 8 seeds and both routes:

| table | median \|error\| | mean \|error\| | sem | worst | errors all one sign |
|---|---|---|---|---|---|
| one number (TD) | 0.085 | 0.142 | 0.040 | 0.584 | no |
| C51 | 0.071 | 0.153 | 0.043 | 0.621 | no |
| QR | 0.298 | 0.552 | 0.130 | 1.350 | **yes** |

No. C51 is indistinguishable from plain TD, and QR is worse - and the last column says what
kind of worse: every one of its 16 errors points the same way, so this is a bias rather than
noise. The mean of a row of Huber-fitted quantiles is not an unbiased mean. Paired by seed
(the two routes inside one seed are not independent), QR - TD is 0.41 with a standard error
of 0.08. This table uses n = 21, not the n = 11 of the table further up.

On a table, a distribution is extra information rather than a better estimator. The
deep-RL results that made these methods famous are on networks, where the richer target is
also a richer training signal for a shared body of weights - a different claim, and not one
this file can test.

## Four ways this goes wrong quietly

1. **A support that does not reach.** The floor deletes the tail, moves the mean and flips
   the decision, and every histogram it prints still sums to one.
2. **A Huber width larger than the gaps you care about.** At `kappa = 4` the quantiles that
   belong on the two good mornings sit 1.08 away from the nearer of them on average, against
   0.09 at `kappa = 0.1`.
3. **Reading CVaR off the worst k samples.** On a discrete distribution the cut-off usually
   falls inside an atom, and the atom has to be split - otherwise the number quietly becomes
   CVaR at whatever level the atom boundary happens to sit at.
4. **Expecting a better mean.** That is not what this buys, and a benchmark that only scores
   the mean will show these methods as a rounding error or worse.

## Complexity

| Operation | Cost |
|---|---|
| C51 update | O(n) per transition, plus the projection over the atoms it touches |
| QR update | O(n²) per transition for the full quantile-against-target matrix |
| reading the mean | O(n) either way |
| reading CVaR at alpha | O(n) once the row is sorted |
| memory | n numbers per (state, action) instead of one |

## References

- [Bellemare, Dabney & Munos (2017), *A Distributional Perspective on RL*](https://arxiv.org/abs/1707.06887) - C51 and the projected Bellman operator
- [Dabney et al. (2018), *Distributional RL with Quantile Regression*](https://arxiv.org/abs/1710.10044) - QR-DQN and the Huber quantile loss
- [Dabney et al. (2018), *Implicit Quantile Networks*](https://arxiv.org/abs/1806.06923) - sampling tau instead of fixing it, and risk as a distortion of that sampling
- [Hessel et al. (2018), *Rainbow*](https://arxiv.org/abs/1710.02298) - where C51 sits among the other DQN pieces
- [Rockafellar & Uryasev (2000), *Optimization of Conditional Value-at-Risk*](https://www.ise.ufl.edu/uryasev/files/2011/11/CVaR1_JOR.pdf) - CVaR, for continuous loss distributions
- [Rockafellar & Uryasev (2002), *CVaR for General Loss Distributions*](https://www.ise.ufl.edu/uryasev/files/2011/11/CVaR2_JBF.pdf) - the discrete case, and why the atom at the cut-off has to be split
- [Bellemare, Dabney & Rowland (2023), *Distributional Reinforcement Learning*](https://www.distributional-rl.org/) - the book-length version, free online
