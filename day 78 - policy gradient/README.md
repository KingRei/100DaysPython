# REINFORCE: improving a policy directly, with no value table in the middle

More details in:
https://medium.com/100-days-of-python

One runnable file: `policy_gradient.py` (about 35 s) measures every claim below against the
exact gradient, which this world is small enough to solve for.

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the policy sharpening
under exact ascent, the staircase that makes a pathwise derivative exactly zero, the five
candidate weights on one episode, the two knobs that change no answer, the vanishing push on
a saturated action, and the reuse experiment together with its control.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2078%20-%20policy%20gradient/imgs/day78_lead.png?raw=true)

One pass: run some episodes, give every step a weight, multiply the weights by `∇log π` and
add them up, take a step in that direction.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2078%20-%20policy%20gradient/imgs/day78_overview.png?raw=true)

Days 73 to 77 learned a value and read a policy off it with an `argmax`. Today the policy has
parameters of its own and they are pushed by `J(theta)`, the reward the policy collects. The
world is Day 73's grid - Russell & Norvig's 4x3 world from AIMA figure 17.1, with the step
cost charged on the square you land on - so the policy is 9 x 4 = 36 numbers through a softmax
and the true gradient can be written down by linear algebra:

```
grad J = visits(s) * pi(a|s) * ( Q(s,a) - V(s) )
```

The last term is an advantage, which is the first point of the day: a baseline is not a trick
bolted onto REINFORCE, it is already inside the gradient REINFORCE is estimating.

| policy | J(theta) |
|---|---|
| all four actions equally likely | −1.5473 |
| after exact gradient ascent | **0.7447** |
| the best any policy can do (Day 73) | 0.7453 |

The last two differ by 0.0006 and always will: a softmax never reaches probability one, so
the policy class does not contain the optimum.

## The one line

`E[f(a)]` with `a` drawn from `pi(theta)` cannot be differentiated through the draw. With the
dice held fixed the sampled average is a staircase: nudging a logit by `1e-6` changes the
drawn action in **0 of 200,000** draws (at 0.05 it changes 18,625 of them), so differentiating
the samples returns exactly 0.0000 and always will. The score-function form moves the
derivative onto the probability instead:

```
d/dtheta E[f(a)] = E[ f(a) * d/dtheta log pi(a) ]
```

`f` is only ever read, never differentiated.

## Five weights, scored against the truth

30,000 episodes at a policy ten exact-ascent steps from uniform (J = 0.5699, |grad J| =
0.0843). All five weights are read off the same episodes.

| weight | bias | (in sems) | episodes to match | uphill with 32 |
|---|---|---|---|---|
| whole-episode return | 0.0068 | 0.9 | 269 | 0.898 |
| reward to go | 0.0075 | 0.8 | 366 | 0.863 |
| + constant baseline | 0.0040 | 0.6 | **171** | 0.975 |
| + value baseline | 0.0038 | 0.6 | **148** | **0.980** |
| + action baseline (wrong) | 0.0854 | **15.1** | 136 (meaningless) | **0.411** |

"Episodes to match" is total variance over `|grad J|` squared: how many episodes before the
noise is as large as the gradient. The last row's 136 is the smallest number in that column
and means nothing: an estimator with no mean has nothing to converge to. The first four rows are unbiased. The fifth is not noisy,
it has no mean at all - `E[G | s, a]` *is* `Q(s,a)`, so the length of its mean is 0.0043
against a real gradient of 0.0843, and 32 episodes point uphill less often than a coin would.

Any baseline that ignores the action is free because
`sum_a pi(a|s) * dlogpi(a|s) = sum_a dpi(a|s) = d(1) = 0`; the largest that sum ever reaches
here is 1.39e-16.

## Two knobs that change no answer

Both leave `grad J` unchanged bit for bit, and each wrecks one weight.

Both tables are the same run as the table above (same seed, same 30,000 episodes), so the
c = 0 rows reproduce it exactly.

| toll at the start, c | whole return | reward to go | + value baseline |
|---|---|---|---|
| 0 | 269 | 366 | 148 |
| 1 | 840 | 420 | 197 |
| 2 | 2,555 | 591 | 368 |
| 5 | 14,528 | 1,792 | 1,567 |
| 10 | 57,243 | **6,078** | 5,852 |

| constant on every return, c | reward to go | + constant baseline | + value baseline |
|---|---|---|---|
| 0 | 366 | 171 | 148 |
| 1 | 1,620 | 171 | 148 |
| 5 | 18,116 | 171 | 148 |
| 20 | 243,590 | **171** | **148** |

Reward to go pays for itself when noise lands *before* a decision, and only then: the toll is
paid once, at the start, so every step but the first can drop it, and that is worth 9.4x at
c = 10. The size of that multiple depends on the toll being paid once - an earlier version of
this module charged it on every visit to the start square, the agent comes back, and 2.3 of
the 9.4 steps still carried a coin, which cut the saving to 3.2x. A baseline on states buys
almost nothing more (5,852 against 6,078): no function of which square you are on predicts a
coin flip.

The baseline columns of the second table do not move at all - and that is an identity, not a
measurement. Those baselines are *handed* the constant, which is what a fitted one converges
to, so the columns agree to nine decimal places rather than within noise. The measured
version is the learning curve below, where a baseline that has to learn the constant from the
same data recovers most of the damage and not all of it.

## In a learning curve

Each weight is tuned at its own step size first - four tuning seeds, disjoint from the eight
reported - then run for 1,200 episodes with an update every ten.

| weight | lr | median J | mean J | below 0.65 | per seed |
|---|---|---|---|---|---|
| whole-episode return | 0.3 | 0.616 | 0.612 | 8/8 | 0.63 0.61 0.64 0.55 0.61 0.60 0.62 0.64 |
| reward to go | 1 | 0.699 | 0.703 | 0/8 | 0.70 0.72 0.72 0.69 0.71 0.70 0.70 0.70 |
| + constant baseline | 1 | 0.700 | 0.680 | 1/8 | 0.71 0.70 0.70 0.72 0.68 0.52 0.69 0.72 |
| + value baseline | 1 | 0.703 | 0.659 | 2/8 | 0.71 0.71 0.69 0.70 0.51 0.72 0.52 0.71 |
| + action baseline (wrong) | 0.03 | −1.590 | −1.582 | 8/8 | −1.42 −1.45 −1.59 −1.71 −1.59 −1.53 −1.72 −1.65 |

The middle three are indistinguishable. Row one sits below all three medians and below every
seed of reward to go - though not below every seed of the baseline rows, which contain a 0.52
and a 0.51 of their own.

Why it is slower needs care. At lr = 1 it averages 0.040, but that mean is one blow-up: the
four tuning seeds there are 0.714, −1.967, 0.699, 0.713. Three of four reach the same ~0.71
as everyone else. Ranking step sizes by the mean therefore hands this weight lr = 0.3, and a
smaller step is a slower run - so the honest statement is about the tail, not the typical run.
The control agrees: at a shared lr = 0.3 all four land within a standard error of each other.

| weight, all at lr = 0.3 | mean J | sem |
|---|---|---|
| whole-episode return | 0.6119 | 0.0104 |
| reward to go | 0.6242 | 0.0060 |
| + constant baseline | 0.6228 | 0.0054 |
| + value baseline | 0.6291 | 0.0051 |

The gap between the first two is 0.0123 against a combined sem of 0.0120, so nothing may be
claimed there. What survives is narrower and more useful: the table above gave the
whole-episode weight the *lower* variance, and it is still the one that cannot be run at the
step size the others use. A variance column is not a full description of an estimator.

The "below 0.65" column means two things here, which is why every seed is printed: row one is
uniformly slow (0.55 to 0.64), while rows three and four have one or two runs near 0.52 that
committed to a worse route.

## The push dies where it is needed

| p on one action in the start square | push, good action | J | push, bad action | J |
|---|---|---|---|---|
| 0.25 | 0.12397 | 0.5823 | 0.06096 | 0.5823 |
| 0.5 | 0.05621 | 0.6787 | 0.12130 | 0.4830 |
| 0.8 | 0.01599 | 0.7236 | **0.14406** | 0.2847 |
| 0.95 | 0.00349 | 0.7365 | 0.06378 | 0.1198 |
| 0.99 | 0.00067 | 0.7393 | 0.01501 | 0.0627 |
| 0.999 | 0.00007 | 0.7399 | **0.00156** | **0.0489** |

(p = 0.25 is the uniform row, so both halves describe the same policy.) The push to fix a
mistake peaks at p = 0.8, not at the half-made p = 0.5, and by the time the policy is 99.9%
sure it is **92x smaller than that peak** (78x smaller than the half-made row) - exactly when
J is worst. Starting from the 99%-committed policy (J = 0.0627), 1,500 episodes with a value
baseline:

| entropy bonus | median J | below 0.65 | still on the wrong action | keep all but the start | keep only the start |
|---|---|---|---|---|---|
| 0 | 0.539 | 8/8 | 0.977 | 0.726 | **0.098** |
| 0.01 | 0.529 | 7/8 | 0.974 | 0.725 | 0.100 |
| 0.05 | **0.708** | 1/8 | **0.051** | 0.726 | **0.724** |

The last two columns are the control that separates "fixed it" from "worked around it".
Putting the *start square* back the way the trained policy had it reads about 0.726 on every
row, which only says the remaining gap lives there. The other way round - keep this run's own
start square and restore every other square - separates them: 0.098 without the bonus against
0.724 with it. Without the bonus that square was never fixed, and the climb from 0.0627 to
0.539 came from the other squares learning to live with it. The bonus costs ceiling: 0.708
rather than 0.739.

## When the data expires

Sixteen updates on one fixed batch of 4,000 episodes: the cosine with the current policy's
true gradient falls 0.983 → 0.962.

| passes over each batch | median J (lr = 1) | below 0.65 | median J (lr = 1/k) | below 0.65 |
|---|---|---|---|---|
| 1 | 0.703 | 1/6 | 0.703 | 1/6 |
| 2 | 0.375 | 5/6 | 0.700 | 0/6 |
| 4 | 0.313 | 6/6 | 0.685 | 2/6 |
| 16 | −1.147 | 6/6 | **0.583** | 3/6 |

The left column on its own is not evidence - k passes at one step size move the parameters k
times as far. The right column is the control, at about the same total distance, and it is
where the real cost of reuse shows up: 0.703 down to 0.583 by k = 16. Which is why the fix is
not "never reuse a batch" but "reuse it, and keep the policy from walking away while you do".

Getting this wrong is easy: the first version of this experiment recomputed the policy once
per batch rather than once per pass, which makes k passes at lr/k *algebraically identical* to
one pass at lr. The control came back perfectly flat for a reason that had nothing to do with
reinforcement learning.

## Complexity

| Operation | Cost |
|---|---|
| one episode | O(T), and T is what the policy makes it |
| one gradient estimate | O(total steps in the batch), independent of the number of states |
| the exact gradient (this world only) | two 9x9 linear solves |
| memory | O(states x actions) for a table; O(parameters) for anything else |

## References

- [Williams (1992), *Simple statistical gradient-following algorithms*](https://link.springer.com/article/10.1007/BF00992696) - REINFORCE
- [Sutton, McAllester, Singh & Mansour (2000), *Policy gradient methods with function approximation*](https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation) - the policy gradient theorem
- [Greensmith, Bartlett & Baxter (2004), *Variance reduction techniques for gradient estimates*](https://www.jmlr.org/papers/v5/greensmith04a.html) - which baselines help, and by how much
- [Russell & Norvig, *AIMA*, chapter 17](https://aima.cs.berkeley.edu/) - where the 4x3 grid comes from (figure 17.1); the values here sit 0.04 above the book's because the step cost is charged on the square you land on
- [Williams & Peng (1991), *Function optimization using connectionist RL algorithms*](https://doi.org/10.1080/09540099108946587) - the entropy bonus
- [Mnih et al. (2016), *Asynchronous methods for deep RL*](https://arxiv.org/abs/1602.01783) - the form the entropy bonus is usually written in today
- [Tucker et al. (2018), *The mirage of action-dependent baselines*](https://arxiv.org/abs/1802.10031) - action-dependent baselines done *correctly* (with their correction term) buy almost nothing; the version on this page has no correction term, which is a different and much louder failure
- [Schulman et al. (2015), *High-dimensional continuous control using GAE*](https://arxiv.org/abs/1506.02438) - the advantage estimator this leads to
