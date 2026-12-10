# Q-learning and SARSA: learning to act when the data comes from your own mistakes

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the two routes on the
cliff, what each algorithm collects while learning against what its table is worth
afterwards, what happens as `eps` is turned down, the greedy readout that gets stuck, the
maximisation bias that double Q-learning fixes, and the walk back to Day 73's answer.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_algorithm.png?raw=true)

The backup diagram each rule draws, the three lines both of them are made of, and what
the one difference between them costs.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_overview.png?raw=true)

Day 73 solved for the best policy with the rules in hand. Day 74 scored a *fixed* policy
from episodes. Here the policy is the thing being learned, which means the data is collected
by the answer you are still looking for. Three updates, one line apart:

```
SARSA           Q(s,a) += alpha ( r + gamma Q(s', a')      - Q(s,a) )   # the action taken
Q-learning      Q(s,a) += alpha ( r + gamma max_b Q(s', b) - Q(s,a) )   # the best action
expected SARSA  Q(s,a) += alpha ( r + gamma E_pi[Q(s',.)]  - Q(s,a) )   # the average
```

The table is `Q(s, a)` and not `V(s)` because without a model you cannot ask which action
leads to the best next state - so each action keeps its own number and acting is an argmax
over a row.


## The three lines, in order

Both algorithms are the same three lines; only the first differs.

| | SARSA | Q-learning |
|---|---|---|
| 1. TD target | `y_t = r_(t+1) + gamma * Q(s_(t+1), a_(t+1))` | `y_t = r_(t+1) + gamma * max_a Q(s_(t+1), a)` |
| 2. TD error | `delta_t = y_t - Q(s_t, a_t)` | `delta_t = y_t - Q(s_t, a_t)` |
| 3. update | `Q(s_t, a_t) <- Q(s_t, a_t) + alpha * delta_t` | `Q(s_t, a_t) <- Q(s_t, a_t) + alpha * delta_t` |

`r_(t+1)` is the reward the world just paid for taking `a_t` in `s_t` - the only part of the
target that is not an opinion. `gamma` says how much a reward one step later counts; here it
is 1, because episodes end on their own. The last term is the current belief about what
happens after the move, and it is the only disagreement: SARSA uses the action the agent is
really about to take, exploration included, while Q-learning uses the largest number in that
row, an action it may never take. **When `s_(t+1)` is terminal the whole `gamma` term is
dropped** - there is no future there, whatever the table still holds for that row.

The update sign is a **plus**: `delta_t` already points from the number you have towards the
number you want. Written out it is `Q <- (1 - alpha) * Q + alpha * y_t`, which is what
`alpha` actually means - how much of the new estimate to believe and how much of the old one
to keep. A learning rate is needed because the equation being solved is an expectation while
one step gives exactly one sample of it; stepping a fraction of the way towards each sample
is what averages them.


## The cliff

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_0.png?raw=true)

4x12, start bottom-left, goal bottom-right, ten cliff squares between them that cost -100
and send you back to the start. Every other step costs -1, so the shortest route hugs the
edge.

| rule | online return while learning | greedy runs that reach the goal | steps when they do |
|---|---|---|---|
| SARSA | **-25.95** | 22 of 30 | 17.0 |
| Q-learning | -49.27 | 30 of 30 | **13.0** |
| expected SARSA | **-20.90** | 30 of 30 | 15.0 |

The last column only averages the runs whose greedy policy reaches the goal, because a run
that never finishes has no number to average - the count in the middle column is where that
failure is recorded, and section four is about it.

While it is learning the agent is `eps`-greedy, so one step in ten is random and the edge is
genuinely expensive - SARSA has that priced in. Once the exploration is switched off, only
the table matters, and Q-learning's is the better one.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_1.png?raw=true)

## Expected SARSA, and what `eps` does

```python
p = np.full(n_actions, eps / n_actions)
row = q[s]
best = np.flatnonzero(row == row.max())
p[best] += (1.0 - eps) / len(best)
```

With `eps = 0` the average under the policy *is* the max, so expected SARSA becomes
Q-learning: over five seeds of 400 episodes the largest difference between the two tables is
**0.0**, against 61.07 at `eps = 0.1`. (It is the same arithmetic up to the order of a
floating-point sum, so the module asserts a 1e-12 bound rather than exact equality.)

| eps | SARSA online | SARSA greedy reaches | steps when they do | Q online | Q greedy | steps |
|---|---|---|---|---|---|---|
| 0.50 | -159.2 | 1/12 | 17.0 | -672.2 | 12/12 | 13.0 |
| 0.20 | -39.6 | 10/12 | 17.0 | -97.1 | 12/12 | 13.0 |
| 0.10 | -25.9 | 12/12 | 17.2 | -52.4 | 12/12 | 13.0 |
| 0.05 | -20.3 | 12/12 | 17.0 | -30.7 | 12/12 | 13.0 |
| 0.00 | -13.0 | 12/12 | 13.0 | -13.0 | 12/12 | 13.0 |

Q-learning's greedy policy is the 13-step path at every `eps` - that is what off-policy
means. SARSA's moves with `eps`, and the two coincide at `eps = 0`.

## `eps` is not the whole exploration story

| eps | Q starts at | reachable pairs tried | greedy return |
|---|---|---|---|
| 0.0 | 0.0 | 148 of 148 | -13.0 |
| 0.0 | -20.0 | 145 of 148 | -13.9 |
| 0.0 | -200.0 | 145 of 148 | -14.4 |
| 0.1 | 0.0 | 148 of 148 | -13.0 |
| 0.1 | -20.0 | 148 of 148 | -13.4 |
| 0.1 | -200.0 | 148 of 148 | -13.8 |

Only 148 of the table's 192 cells can ever be updated: the cliff squares are never occupied
(stepping in returns the agent to the start) and the goal is terminal, which leaves 37
reachable states. With `eps = 0` essentially all of them get tried anyway.

The reason is not optimism in the usual sense. Every reward here is negative, so the first
backup of any action is about `q0 - 1`, *below* whatever the table started at - an action
that has been tried looks worse than one that has not, for any constant initialisation,
which is why the -200 row explores too. Greedy behaviour on such a table is exploration, so
the `eps = 0` row says something about the initialisation rather than about `eps`-greedy.

## Turning the exploration off is a change of policy

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_2.png?raw=true)

Trained with `eps = 0.1`, then deployed with the exploration off:

| rule | deployed with eps | runs that reach the goal | steps when they do |
|---|---|---|---|
| SARSA | 0.00 | **22 of 30** | 17.0 |
| SARSA | 0.05 | 30 of 30 | 38.2 |
| SARSA | 0.10 | 30 of 30 | 30.6 |
| Q-learning | 0.00 | 30 of 30 | 13.0 |
| Q-learning | 0.05 | 30 of 30 | 14.2 |
| Q-learning | 0.10 | 30 of 30 | 15.4 |

Switching the exploration off leaves 8 of 30 SARSA runs unable to reach the goal at all. The
price of keeping it is a slower route - 30.6 steps instead of 17 - but it finishes. In all 8
failing runs the greedy policy stops on a single square whose best action walks into the edge
of the grid, which leaves the agent where it was:

```
>>>>^>vv>>>v
^^^>>^>>>>>v
^^<^^^^^>^^v
^^^^^^^^^^^^
Q row at (0, 4): [-19.337, -19.541, -19.655, -21.807]   (up, right, down, left)
```

Not a tie - "up" wins by 0.2. Nothing in SARSA's update ever asked whether the greedy policy
read off that table makes progress; with `eps` on, one random step pops the agent out.

## The maximum of noisy estimates

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_3.png?raw=true)

From A, "right" ends the episode with 0; "left" leads to ten actions each ending with
`N(-0.1, 1)`, so left is worth -0.1 and right is correct.

| learner | left@10 | left@50 | left@100 | left@300 | Q(A, left) at the end |
|---|---|---|---|---|---|
| Q-learning | **0.905** | 0.835 | 0.400 | 0.130 | -0.0302 |
| double Q-learning | 0.455 | 0.155 | 0.095 | 0.070 | -0.0392 |
| eps-greedy floor | 0.050 | 0.050 | 0.050 | 0.050 | |

```python
if rng.random() < 0.5:
    nxt = 0.0 if done else q2[s2, int(q1[s2].argmax())]
    q1[s, a] += alpha * (r + gamma * nxt - q1[s, a])
else:
    nxt = 0.0 if done else q1[s2, int(q2[s2].argmax())]
    q2[s, a] += alpha * (r + gamma * nxt - q2[s, a])
```

One table picks the action, the other says what it is worth, so the noise that made an action
look best does not also set its value. By episode 300 double Q-learning is at 7.0%, close to
the 5% floor `eps`-greedy itself creates, while plain Q-learning is still at 13.0%. Both end
with `Q(A, left)` near -0.03 and -0.04 against a true -0.1 - the damage was in which action
got taken, long before the numbers settled.

## Back to Day 73's grid

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2075%20-%20q-learning%20and%20sarsa/imgs/day75_4.png?raw=true)

| episodes | greedy action matches the optimum | worst V error | same, constant step 0.10 |
|---|---|---|---|
| 100 | 76% | 0.540 | 67%, 0.614 |
| 500 | 81% | 0.383 | 71%, 0.328 |
| 2,000 | 88% | 0.245 | 88%, 0.177 |
| 10,000 | 97% | 0.102 | 97%, 0.123 |

The first two columns use a decaying step size (`1/n^0.7`); the last repeats the study with a
constant 0.10. The decaying rule is ahead on policy agreement early (76% against 67% at 100
episodes, over 10 runs) and the two are level by 2,000; the value-error column does not
separate them at this budget.

Day 73 reached `V(start) = 0.7453` in 46 value-iteration sweeps, or five exact solves, with
the rules in hand. Here the same answer is rebuilt from thousands of episodes.

## Four ways this goes wrong quietly

1. **Deploying greedy what you learned on-policy** - 8 of 30 SARSA runs never reach the goal.
2. **Trusting a max over estimates** - 90.5% wrong actions at episode 10, with no bug.
3. **Reading `eps` as the whole exploration story** - every reachable pair gets tried at
   `eps = 0`, for a reason that has nothing to do with `eps`-greedy.
4. **Bootstrapping off a terminal state** - it has no future, so its row must not be read.

## Complexity

| Operation | Cost |
|---|---|
| one update (any of the three) | O(A) for the max or the expectation, O(1) for SARSA |
| acting | O(A) per step - an argmax over one row |
| memory | O(S·A), and O(2·S·A) for double Q-learning |
| episodes to a good policy | the expensive part: thousands, here, on 11 states |

## References

- [Sutton & Barto, *Reinforcement Learning*, chapter 6](http://incompleteideas.net/book/the-book.html) - the cliff is their example 6.6 and the two-state bias problem is their figure 6.5
- [Watkins & Dayan (1992), *Q-learning*](https://link.springer.com/article/10.1007/BF00992698)
- [van Hasselt (2010), *Double Q-learning*](https://papers.nips.cc/paper/3964-double-q-learning)
