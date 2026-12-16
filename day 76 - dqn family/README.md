# From tabular Q-learning to deep Q-learning (DQN)

More details in:
https://medium.com/100-days-of-python

Two runnable files: `dqn.py` measures the five repairs on Day 75's cliff, where the exact
`Q*` is computable; `breakout.py` points the same code at a game, where it is not.

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the swap from table to
function, Baird's seven-state divergence, what a replay buffer does to a batch, the
ablation, the overestimation curves, the dueling split and the segment tree, and the gap
between the loss and the policy.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_lead.png?raw=true)

One action out, one transition into the buffer; the Q network predicts and the target
network supplies the label; on the right, the five steps of the training loop.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_overview.png?raw=true)

Day 75 kept one number per (state, action). Replace the table with a function and the update
does not change -

```
loss = ( r + gamma * max_b Q_target(s', b) - Q(s, a) )^2
```

- but three things break together: a bootstrapped target, parameters shared between states,
and data from a different policy. Sutton calls it the **deadly triad**. The first three
pieces of DQN aim one at each leg - a replay buffer for the data, a target network for the
bootstrap, double Q for the max over a shared function - and the last two, dueling heads and
prioritised replay, are not triad repairs at all: they fix identifiability and sample
efficiency. The world is Day 75's cliff, so the exact `Q*` is still computable and every
number here is scored against it.

Settings for every measurement below, unless a table says otherwise: 8,000 environment
steps, 8 seeds, a 16-input / 32-hidden / 4-output tanh network trained with Adam at
`lr = 0.01`, batch 32, replay capacity 2,000, target network copied every 200 updates,
`gamma = 1`, and `eps` annealed from 0.5 to 0.05 over the first half of training.

## The swap, counted

| states | actions | table entries | network inputs | network parameters | ratio |
|---|---|---|---|---|---|
| 48 | 4 | 192 | 16 | 676 | 3.52 |

The network is not smaller - it has 3.52x the numbers. What it buys is that it reads a
description of the square instead of an index, so one update moves every square that shares
a row or a column. Every failure below is that property seen from a different angle.

## The deadly triad, on seven states

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_0.png?raw=true)

Baird's counterexample: seven states, eight weights, every reward zero - so `V = 0` is the
exact answer and any growth is divergence.

| sampling | largest weight after 2,000 updates | V of the first three states |
|---|---|---|
| off-policy | **2823.9** | 5026.1, 4728.6, 4980.7 |
| on-policy | 8.46 | 0.01, 0.01, 0.01 |

The weights double every few hundred updates: 19.6 → 35.0 → 74.5 → 159.0 → 261.0. The same
code on data the evaluated policy collected itself stops growing instead - 9.77 at 200
updates, 8.46 at 2,000, still inching down - with the first five states at 0.01.

## Why a replay buffer

A uniformly random walk - all four moves equally likely, not an epsilon-greedy agent - of
2,000 transitions through the same cliff, batches of 32:

| | consecutive | sampled from the buffer |
|---|---|---|
| distinct squares in a batch of 32 | 9.1 | 12.6 |
| neighbouring pairs inside the batch | 96.7% | 31.6% |

Both numbers in the second row are the same adjacency test - is this pair of transitions at
most one square apart - applied once to a window of 32 consecutive steps and once to 32
steps drawn at random. Over the whole 2,000-step walk the figure is 96.6%, which is the same
fact again rather than a second one.

The buffer does not spread the data over the world. Only 37 of the 48 squares are places the
walk can stand on - ten are cliff squares, which cost 100 and teleport it back to the start,
and one is the goal, which ends the episode - and the walk spends most of its time in a
corner of those 37; 12.6 is simply what 32 independent draws from that same lopsided
distribution look like. What the buffer removes is the *order* - the batch stops being a
trajectory, so consecutive gradient steps stop pulling the same corner of the grid.

## The ablation

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_1.png?raw=true)

| setup | median rms | mean rms | sem | runs that ended above 50 | runs that walk to the goal |
|---|---|---|---|---|---|
| plain Q-learning, no replay, no target | 221.81 | 202.73 | 56.76 | 6 of 8 | 2 of 8 |
| + replay buffer | 18.21 | 28.98 | 11.60 | 2 of 8 | 2 of 8 |
| + target network | 5.10 | 6.72 | 2.13 | 0 of 8 | 2 of 8 |
| + double Q | 2.67 | 6.07 | 2.85 | 0 of 8 | 2 of 8 |
| + prioritised replay | 3.96 | 3.80 | 0.81 | 0 of 8 | 5 of 8 |
| + dueling heads | 7.19 | 6.98 | 1.74 | 0 of 8 | 2 of 8 |

The outcome is heavy-tailed - a run either learns something or diverges - so the mean is
mostly a report on how many runs blew up. Here are the same runs individually:

| setup | per-seed rms |
|---|---|
| plain Q-learning, no replay, no target | 50.26, 328.71, 22.95, 32.90, 339.64, 376.75, 114.91, 355.71 |
| + replay buffer | 1.27, 76.66, 0.98, 0.95, 42.53, 1.34, 73.04, 35.08 |
| + target network | 5.26, 5.03, 12.45, 4.87, 1.37, 5.18, 0.81, 18.82 |
| + double Q | 1.85, 3.08, 0.60, 1.82, 2.25, 25.07, 6.04, 7.82 |
| + prioritised replay | 4.06, 3.86, 0.68, 4.08, 1.16, 8.09, 3.45, 4.98 |
| + dueling heads | 8.77, 1.27, 4.03, 17.33, 7.25, 7.13, 7.35, 2.67 |

**Read the blow-up column first.** Six of eight runs end above 50 with neither repair, two
with a replay buffer alone, and none once the target network stops the label moving. That is
what those two repairs buy: they remove a failure mode, not a few points of error. Note
which comparison belongs to which repair - the target network's own contribution is the step
from two blow-ups to none, not the step from six.

The medians fall along the way (222, 18.2, 5.1, 2.7), but only the first of those steps is
bigger than the noise: 204 against a standard error of 57, or 3.6x. From the replay buffer
onwards each step is about one standard error, so the staircase is real and no individual
stair is.

The last two rows are aimed at symptoms a 48-square world with sixteen features barely has,
with one exception worth saying out loud: prioritised replay is the only row where more runs
walk to the goal, 5 of 8 against 2 of 8 everywhere else. At eight seeds that is about p =
0.3 on a two-sided exact test - suggestive, not established, and not something to build on.

## The max, again

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_2.png?raw=true)

```python
# the online network picks, the target network scores
pick = net.q(x2).argmax(axis=1)
boot = q_next[np.arange(len(pick)), pick]
```

| steps | DQN | double DQN |
|---|---|---|
| 1000 | 16.44 | 8.25 |
| 2000 | 19.43 | 5.03 |
| 3000 | 18.82 | 1.68 |
| 4000 | 15.84 | -1.25 |
| 5000 | 12.62 | -2.13 |
| 6000 | 9.57 | -1.92 |
| 7000 | 6.53 | -2.06 |
| 8000 | 3.89 | -2.31 |

## Dueling heads

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_3.png?raw=true)

Four seeds each:

| mean-subtracted | median rms | sem | mean (V head − mean_a Q) | spread over seeds |
|---|---|---|---|---|
| yes | 6.40 | 3.52 | 0.000 | 0.000 |
| no | 3.24 | 0.62 | 6.611 | 4.349 |

The zero is arithmetic: with the mean subtracted, `V = mean_a Q` is forced by the formula.
The measured part is the drift beside it - without the subtraction the split between the two
heads lands anywhere in a 4.3-wide range across seeds, with no warning. The accuracy
columns do not separate at four seeds, and they are not the point: identifiability is.

## Prioritised replay and the segment tree

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_4.png?raw=true)

Four seeds each, with `beta` annealed from 0.4 to 1:

| sampling | median rms | mean rms | sem |
|---|---|---|---|
| uniform replay | 1.84 | 1.84 | 0.51 |
| prioritised + IS weights | 3.96 | 3.17 | 0.83 |
| prioritised, weights forgotten | 3.87 | 4.25 | 1.03 |

On this task prioritising does not pay. Uniform replay is the best of the three rows on
either statistic, and on the means the gap to the row that forgets the weights is 2.41
against a pooled standard error of 1.15, or 2.1x - small, but pointing the wrong way for prioritisation, and the eight-seed ablation
above agrees. What the table cannot do is defend dropping the correction. That is about
**which function is being minimised**, and a score on a 48-square world cannot see it.

| buffer size | tree depth | µs per batch of 32, tree | µs per batch, re-adding every priority |
|---|---|---|---|
| 1,000 | 10 | 293 | 16 |
| 10,000 | 14 | 402 | 58 |
| 50,000 | 16 | 464 | 224 |
| 100,000 | 17 | 992 | 674 |
| 500,000 | 19 | 684 | 2861 |

Read the shape, not the cells: the tree column is roughly flat in `n` (that is the log), the
re-adding column grows with `n`, and in this run they cross somewhere between a hundred
thousand and half a million transitions. Wall-clock timings on a shared machine move by tens
of percent between runs, so no single cell here is a number to quote - and the crossing
point moves with them.

## The loss is not the policy

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_5.png?raw=true)

The same runs as the `+ double Q` row above, seed by seed:

| seed | rms vs Q* | greedy actions that match | greedy walk | steps |
|---|---|---|---|---|
| 0 | 1.85 | 81% | reached the goal | 13 |
| 1 | 3.08 | 54% | never finished | 200 |
| 2 | 0.60 | 70% | reached the goal | 13 |
| 3 | 1.82 | 70% | never finished | 200 |
| 4 | 2.25 | 43% | never finished | 200 |
| 5 | 25.07 | 16% | never finished | 200 |
| 6 | 6.04 | 84% | never finished | 200 |
| 7 | 7.82 | 32% | never finished | 200 |

A network that gets a third of the squares wrong can still walk the optimal route, because
the walk only visits a dozen of them; and a network with a small error can still produce a
walk that never finishes. The policy is an argmax of the values, which is a step function,
so a loss curve cannot tell you which of these you have.

## Four ways this goes wrong quietly

1. **Reading the loss as the thing you care about** - see the table above.
2. **Letting the target move while you fit it** - two runs in eight still blow up with a
   replay buffer and none do once the target network is added (six in eight blow up with
   neither, but that number belongs to both repairs together).
3. **Trusting a max over a function that shares parameters** - the overestimation above.
4. **Prioritising without re-weighting** - the sampling works, the objective moved.

## The same DQN, pointed at a game

`breakout.py` in this folder is the second half of the day: the game DeepMind's 2015 Nature
paper is remembered for, shrunk until it runs in numpy. Six columns, two rows of bricks, a
paddle two wide. The network, the replay buffer, the target network and the loss are
**imported from `dqn.py` unchanged** - only what they point at is new.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2076%20-%20dqn%20family/imgs/day76_6.png?raw=true)

A table here would need **11,796,480** numbers (48 ball positions x 4 directions x 5 paddle
positions x 4,096 brick patterns x 3 actions); the network that replaces it has **4,227
parameters**. That is an upper bound rather than a count of the reachable states - in 40,000
steps a ball-following policy visits 1,752 distinct states and a random one 2,155 - but
either way there is no list worth indexing.

**One screen is not a state.** A frame says where the ball is and not which way it is going,
which is why DeepMind stacked four of them. Here two are enough:

| frames stacked | inputs | median score | per seed | boards cleared |
|---|---|---|---|---|
| 1 | 31 | 2.90 | 2.27, 2.90, 4.11 | 0 of 600 |
| 2 | 62 | **12.00** | 11.52, 12.00, 12.00 | **592 of 600** |

Twelve bricks is the whole board. 24,000 training steps and three seeds each, everything
else identical. `check()` asserts the cause directly: the same ball in the same square going
up-right and down-left produces the identical input array.

| policy | mean score | boards cleared | mean length |
|---|---|---|---|
| random | 0.60 | 0 of 200 | 9.5 steps |
| follow the ball | 8.82 | 147 of 200 | 121.3 steps |
| DQN, 2 frames | **11.52** | 192 of 200 | 153.4 steps |

And the two repairs, on a task with no exact answer: without a replay buffer the agent
scores 1.39 and never clears a board, while **removing the target network changes nothing
measurable here** (12.00 either way) - worth saying out loud, because the cliff on its own
would have let the claim stand that it always matters.

## Complexity

| Operation | Cost |
|---|---|
| one update | O(batch × network), and the forward pass dominates |
| acting | one forward pass per step |
| uniform replay sample | O(batch) |
| prioritised sample + update | O(batch log n) - and the constant decides until n is large |
| memory | O(capacity) transitions plus the two networks |

## References

- [Lin (1992), *Self-improving reactive agents*](https://link.springer.com/article/10.1007/BF00992699) - experience replay
- [Mnih et al. (2015), *Human-level control through deep reinforcement learning*](https://www.nature.com/articles/nature14236) - the target network
- [van Hasselt (2010), *Double Q-learning*](https://papers.nips.cc/paper/3964-double-q-learning) - the estimator itself, which Day 75 used on a table
- [van Hasselt, Guez & Silver (2016), *Deep RL with Double Q-learning*](https://arxiv.org/abs/1509.06461) - the same estimator inside DQN
- [Mnih et al. (2013), *Playing Atari with deep reinforcement learning*](https://arxiv.org/abs/1312.5602) - replay at scale
- [Wang et al. (2016), *Dueling network architectures*](https://arxiv.org/abs/1511.06581)
- [Schaul et al. (2016), *Prioritized experience replay*](https://arxiv.org/abs/1511.05952)
- [Baird (1995), *Residual algorithms*](https://doi.org/10.1016/B978-1-55860-377-6.50013-X) - the seven-state counterexample
- [PyTorch, *Reinforcement Learning (DQN) Tutorial*](https://docs.pytorch.org/tutorials/intermediate/reinforcement_q_learning.html) - the same parts on CartPole, with AdamW, a Huber loss, and a soft target update `θ′ ← τθ + (1−τ)θ′` instead of a periodic copy
- [PyTorch, *Train a Mario-playing RL Agent*](https://docs.pytorch.org/tutorials/intermediate/mario_rl_tutorial.html) - the full-size version of `breakout.py`: a convolutional network on pixels, frame skipping, stacked frames, double DQN
