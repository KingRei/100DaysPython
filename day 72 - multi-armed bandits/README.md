# Multi-armed bandits: how much to spend finding out whether something better exists

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates greedy locking onto the
first machine that pays, the epsilon knob moving with the horizon, the UCB bonus equalising
ten upper bounds, Thompson's posteriors collapsing, the regret curves, and what happens when
the machines drift.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2072%20-%20multi-armed%20bandits/imgs/day72_overview.png?raw=true)

Ten slot machines, each paying out at a rate you do not know, and a finite number of pulls.
Nothing you do changes the machines - no state, no transitions - so the only decision left is
how much to spend finding out. Because this file knows the payouts and the agent does not,
the cost of every decision is exact.

```python
ARMS = np.array([0.50, 0.45, 0.42, 0.40, 0.38,
                 0.35, 0.32, 0.30, 0.25, 0.20])
```

**Regret** is the ruler: what the best arm would have paid over the same pulls, minus what
the policy actually collected. Average reward is useless here - every policy collects between
0.36 and 0.49 per pull over its last 500 - and regret separates the same policies by a factor
of seven. Every number below is a mean over 800 runs, vectorised with numpy. The `optimal_end`
column is the share of the **last 200** pulls that landed on the best arm, and `worse_on_top`
is the share of runs whose most-pulled arm is not the best one (for greedy that is literally
being stuck; for a policy that keeps exploring it is a much weaker statement).

## Greedy locks in

```python
elif policy in ('greedy', 'optimistic'):
    a = _argmax(Q, rng)
...
rows = np.arange(runs)
p_win = mu[rows, a]
r = (rng.random(runs) < p_win).astype(float)

N[rows, a] += 1
step = alpha if alpha is not None else 1.0 / N[rows, a]
Q[rows, a] += step * (r - Q[rows, a])
```

All estimates start at zero, so the first arm that pays anything becomes "the best" and
greedy never looks anywhere else: **86.6% of runs end with a worse arm on top** - and that
arm is the first one that ever paid, in every single run - 13.4% of its last 200 pulls land
on the best arm, regret 370 over 3,000 pulls. Nothing is broken; it was just never told to
check.

## epsilon-greedy, and the knob that moves with the horizon

| eps | regret @200 | regret @3,000 | regret @12,000 |
|---|---|---|---|
| 0.00 | 25.1 | 376.1 | 1504.1 |
| 0.02 | 22.0 | 162.9 | 385.4 |
| 0.05 | 19.5 | 128.7 | **298.3** |
| 0.10 | 18.1 | **121.6** | 307.5 |
| 0.20 | **17.8** | 138.9 | 420.2 |
| 0.50 | 21.7 | 241.0 | 889.3 |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2072%20-%20multi-armed%20bandits/imgs/day72_2.png?raw=true)

The cheapest cell moves - 0.20, 0.10, 0.05 - but the middle of the curve is flat and which
cell wins moves with the seed, so read a fixed pair instead: **eps=0.20 costs 1.00x the best
at 200 pulls and 1.41x at 12,000, while eps=0.05 costs 1.10x and then 1.00x**. They swap. And
the spread between sensible settings widens with the horizon (1.24x at 200 pulls, 1.41x at
12,000), so a short pilot run cannot tune this. An exploration rate is not a property of the
problem, it is the problem *and your horizon together*.

## Optimism and UCB

Optimistic initialisation explores with no exploration rule at all (61% of its last 200 pulls
on the best arm), but only with a step size that forgets slowly: with a sample average the
first Bernoulli payout overwrites the optimism and it collapses back to greedy (**192 regret
instead of 163**, same runs and seed).

```python
bonus = np.where(N > 0,
                 c * np.sqrt(np.log(t + 1) / np.maximum(N, 1)),
                 np.inf)
a = _argmax(Q + bonus, rng)
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2072%20-%20multi-armed%20bandits/imgs/day72_0.png?raw=true)

After 120 pulls the best machine has been tried 30 times and the worst 4, and the ten upper
bounds sit within 0.061 of each other - averaged over 400 runs; inside a single run it is
0.148, because one run's estimates are noisy. UCB picks the arm that could still be highest,
not the one that looks highest.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2072%20-%20multi-armed%20bandits/imgs/day72_3.png?raw=true)

| c | regret |
|---|---|
| 0.20 | 88.3 |
| **0.30** | **67.1** |
| 0.50 | 89.0 |
| 1.00 | 198.6 |
| 1.41 (sqrt 2) | 254.5 |
| 2.00 | 300.9 |

The textbook constant costs 3.8x the best one here. The knob did not disappear, it got
better hidden.

## Thompson sampling

```python
wins = np.ones((runs, k))               # Thompson: Beta(1, 1) prior
losses = np.ones((runs, k))
...
a = _argmax(rng.beta(wins, losses), rng)
...
wins[rows, a] += r
losses[rows, a] += 1 - r
```

Exploration falls out of the posterior width, and the only parameter is the prior. A worse
arm ends up on top in **5.1%** of runs against greedy's 86.6%.

## The table

| policy | regret | optimal_end | worse_on_top | growth |
|---|---|---|---|---|
| random | 429.0 | 0.098 | 0.879 | 2.00 |
| greedy | 370.3 | 0.134 | 0.866 | 2.00 |
| optimistic q0=1.0 a=0.05 | 162.6 | 0.613 | 0.194 | 1.48 |
| eps-greedy eps=0.10 | 119.7 | 0.702 | 0.292 | 1.59 |
| eps-decay eps=1.00 | 121.9 | 0.584 | 0.453 | 1.66 |
| ucb c=0.3 | **61.7** | 0.875 | 0.146 | **1.30** |
| thompson | 105.2 | 0.860 | **0.051** | 1.32 |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2072%20-%20multi-armed%20bandits/imgs/day72_1.png?raw=true)

`growth` is regret at 3,000 over regret at 1,500: a policy that keeps paying the same price
per pull doubles its regret when the run doubles. Random's 2.00 is arithmetic (it pays the
mean gap every pull by construction); greedy's 2.00 is a measurement, and it is what locking
in looks like. UCB and Thompson sit at 1.30 and 1.32 - they stop paying once they are
confident. And the ranking depends on when you look: eps-greedy is cheaper than Thompson at
pull 1,000 (58 against 64) and only loses for good at around pull 1,950 (±a couple of hundred
with the seed).

## Temperature is the same knob

| temperature | regret | optimal_end |
|---|---|---|
| 0.02 | 359.5 | 0.128 |
| 0.05 | **196.8** | 0.360 |
| 0.10 | 229.1 | 0.312 |
| 0.30 | 355.8 | 0.155 |
| 1.00 | 406.5 | 0.116 |

Day 59's sampling temperature, applied to arms instead of tokens. `tau` is measured against
the gaps between values (~0.05 here), so anything much above that is noise and anything below
is greedy.

## When the machines drift

```python
if drift:                            # the world moves under the agent
    mu += rng.normal(0.0, drift, size=(runs, k))
    np.clip(mu, 0.02, 0.98, out=mu)
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2072%20-%20multi-armed%20bandits/imgs/day72_4.png?raw=true)

| estimate | stationary | drifting |
|---|---|---|
| sample average (1/n) | **68.7%** | 49.4% |
| constant step alpha=0.1 | 41.7% | **58.4%** |

Share of pulls on the best arm (the two worlds are not comparable in reward). Neither
estimator is more correct; they encode different beliefs about whether the world holds still.

## Four ways this goes wrong quietly

1. **Tuning the exploration rate on a horizon you will not run** - eps=0.20 is free at 200
   pulls and costs 1.41x by 12,000.
2. **Judging a policy by average reward** - they are all within 0.13 of each other per pull.
3. **Comparing on one run** - greedy ends on the best arm in 13% of runs; a single seed shows
   anything.
4. **Assuming the world holds still** - the estimator that wins when it does loses when it
   does not.

## Complexity

| Operation | Cost |
|---|---|
| one pull | O(k) for the argmax, O(1) to update |
| epsilon-greedy / optimistic | O(k) per pull, one array of estimates |
| UCB | O(k) per pull, plus a count per arm |
| Thompson | O(k) per pull, two counters per arm, one Beta draw each |
| regret of a run | O(T), known exactly only because the payouts are known |

## References

- [Sutton & Barto, *Reinforcement Learning*, chapter 2](http://incompleteideas.net/book/the-book.html)
- [Auer, Cesa-Bianchi & Fischer, *Finite-time Analysis of the Multiarmed Bandit Problem*](https://link.springer.com/article/10.1023/A:1013689704352)
- [Chapelle & Li, *An Empirical Evaluation of Thompson Sampling*](https://papers.nips.cc/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html)
- [Lattimore & Szepesvári, *Bandit Algorithms*](https://tor-lattimore.com/downloads/book/book.pdf)
