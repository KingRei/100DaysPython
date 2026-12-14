# The environment interface in reinforcement learning: turning a task into a loop an agent can practise on

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates one `step` and its five
return values, the two ways an episode can end and the two targets they imply, what merging
them costs against an exactly solved value function, the two seeding mistakes, wrapper order,
the batched rollout and its straggler tax, autoreset, and the time axis the collector has to
keep.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_loop.png?raw=true)

Everything in reinforcement learning happens inside this loop. The agent sends one action;
the world sends back five things, and those five are the entire interface every algorithm
after this will ever see.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_overview.png?raw=true)

Teaching a dog to sit works like this: it does something, you decide whether that deserved a
treat, and it does more of whatever earns treats. Reinforcement learning is that loop written
down. Most of reinforcement learning is about turning that number into better behaviour;
this day is the other half of the loop - **the thing handing out the treats**. It is a piece
of code with two functions: `reset()` puts the dog back at the start of the room, `step(a)`
takes one action and says what happened. An algorithm sees the world through those two
functions and nothing else, so if they are wrong, everything built on them is wrong. None of
what follows is learning, and all of it changes the answer.

The world is a 5x5 grid with four walls, a goal that ends the episode, a step cost of 0.04
and a 10% slip. It is deliberately small enough that the value of a policy can be solved
rather than estimated - 21 states, one linear system - which is what gives every estimate
below a ruler.

## Two booleans, because an episode can end for two different reasons

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_0.png?raw=true)

```python
def step(self, a):
    self.t += 1
    nxts, ps = zip(*transition(self.s, a))
    self.s = self.rng.choices(nxts, weights=ps)[0]
    terminated = self.s == GOAL
    truncated = (not terminated) and self.t >= self.time_limit
    reward = GOAL_REWARD if terminated else STEP_COST
    return self.s, reward, terminated, truncated, {'t': self.t}
```

There is a difference between *the dog found the treat* and *you called it a day and went
home*. `terminated` means the MDP ended and the future really is worth zero. `truncated`
means the clock stopped - the agent is still standing somewhere worth something, and the dog
that was one step away did not fail. The difference is one
line in the update:

```python
if terminated:
    target = rew
elif truncated and not bootstrap_on_truncation:
    target = rew                            # the bug
else:
    target = rew + GAMMA * V[nxt]
V[s] += alpha * (target - V[s])
```

| time limit | truncated | err, correct | err, bug | V(start) correct | V(start) bug | exact |
|---|---|---|---|---|---|---|
| 10 | 85.2% | 0.0219 | 0.3733 | +0.077 | **-0.216** | +0.065 |
| 30 | 2.9% | 0.0103 | 0.0097 | +0.066 | +0.058 | +0.065 |
| 100 | 0.0% | 0.0156 | 0.0156 | +0.066 | +0.066 | +0.065 |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_1.png?raw=true)

17x the value error, and the sign of the start state flips: a policy that reaches the goal
reads as a policy that loses. At a 100-step limit the two columns are identical - the bug is
invisible until the time limit bites.

## Randomness has more than one job

One seed for eight copies keeps them in lockstep: 16 distinct states instead of 20, and all
eight finish in the same square. The subtler one is sharing a seed between the policy and the
environment - both streams then produce the same uniforms, the two draws stop being
independent, and the simulated world is no longer the MDP on paper.

| streams | mean abs err | V(start) | exact |
|---|---|---|---|
| separate streams | 0.0156 | 0.0658 | 0.0651 |
| policy and env share a seed | 0.0756 | **0.1550** | 0.0651 |

```python
def policy_rng(seed):
    """The policy gets its own stream, and it must not be the same stream the
    environment is using."""
    return random.Random(seed * 1_000_003 + 17)
```

2.4x too high, no exception, perfectly reproducible. The first version of this module had
both seeded from `seed`; the exact solve is what caught it.

## A wrapper stack is a composition

| order | goal reward | step cost | return per episode |
|---|---|---|---|
| scale(10) then clip to [-1, 1] | +1.0 | -0.40 | -5.127 |
| clip to [-1, 1] then scale(10) | +10.0 | -0.40 | +3.603 |

Same agent, same seed, same two wrappers, opposite signs.

## A rollout is a batch

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_2.png?raw=true)

| envs | policy forward passes | obs batch |
|---|---|---|
| 1 | 10,000 | (1, 2) |
| 4 | 2,500 | (4, 2) |
| 16 | 625 | (16, 2) |
| 64 | 157 | (64, 2) |

Day 43's work-versus-depth and Day 64's continuous batching, wearing a third hat - and it
brings three problems with it.

**Autoreset.** A vector env resets a slot the moment that episode ends, so the observation it
returns for that step already belongs to the next episode.

```python
if te or tr:
    info = dict(info, final_observation=o,
                terminated=te, truncated=tr)
    o = e.reset()[0]                 # autoreset: a new episode
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_3.png?raw=true)

8.25% of 3,200 transitions are handed back like that, and the two endings are wrong in
different ways: the 227 truncated ones should bootstrap from `final_observation` (off by
0.510 on average, 0.836 at worst), while the 37 terminated ones should target zero and are
each off by exactly `gamma * V(start)` = 0.0618, because `reset()` always returns the same
square.

**Stragglers.** With a quarter of steps costing 3 units instead of 1, the slowest of 64
copies is almost always the expensive kind and 50% of the env slots sit idle - which at that
limit is arithmetic (1.5 units of work against a slowest-of-many of 3); what the numbers add
is that 16 copies already reach it and 4 already waste 37%. Measured in work units, not
seconds.

**The time axis.** The buffer is `(T, N)` because returns, n-step targets and GAE walk
backwards along it.

```python
for t in reversed(range(horizon)):
    run_m = R[t] + GAMMA * run_m * (1.0 - D[t])
    run_l = R[t] + GAMMA * run_l
    masked[t] = run_m
    leaky[t] = run_l
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout/imgs/day71_4.png?raw=true)

There are 14 boundaries in the buffer; drop the mask and 167 of the 256 returns (65%) are
wrong, by up to 0.526.

## Four ways this goes wrong quietly

1. **One `done` flag** - flips the sign of the start state's value, and only when the time
   limit is short enough to bite.
2. **One seed for everything** - shared with the policy it changes the dynamics; shared
   across copies it turns a batch into one trajectory.
3. **Trusting the observation after a terminal step** - 8.25% of transitions bootstrap from an
   episode they never saw, by 0.510 on a truncation and a flat 0.0618 on a termination.
4. **Flattening before computing returns** - the time axis is the only thing that knows where
   episodes end.

All four reproduce perfectly, with no exception and no warning.

## Complexity

| Operation | Cost |
|---|---|
| `step` | O(1) - four outcome states |
| exact policy evaluation | O(S³) once, 21 states here |
| TD(0) update | O(1) per step |
| vector env step | O(N), one policy call per N steps |
| returns over a buffer | O(T·N), backwards along the time axis |

## References

- [Gymnasium: handling time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)
- [Pardo et al., *Time Limits in Reinforcement Learning*](https://arxiv.org/abs/1712.00378)
- [CleanRL](https://github.com/vwxyzjn/cleanrl) and [TorchRL](https://github.com/pytorch/rl)
- [EnvPool](https://github.com/sail-sg/envpool)
