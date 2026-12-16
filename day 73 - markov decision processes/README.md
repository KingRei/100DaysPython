# Markov decision processes: computing the best plan when you know the rules

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates one Bellman backup on a
single square, value iteration sweeping until the numbers stop, policy iteration converging
in five rounds, the way a truncated evaluation stops quietly on a worse policy, the four
different plans that one step cost produces, and what the discount does.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_intro.png?raw=true)

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_overview.png?raw=true)

A slippery 3x4 grid: you go where you meant 80% of the time and 10% to each side, there is a
+1 in one corner and a -1 right next to it, and every step costs a little. Day 71 wrote down
an environment and Day 72 pulled levers with no state at all; today the state is back **and
the rules are known**, so the best policy and what it is worth can be solved rather than
estimated.

Nothing in `mdp.py` samples anything - no episodes, no seeds, no averages over runs. That is
what makes this day the yardstick for everything after it, all of which is trying to find
the same answer without being shown the table.


## What an agent can keep about a world

Day 71 drew the loop all of this happens inside: the agent sends one action, the world sends
back an observation and a reward, and the agent picks again from what it now sees. What is
new here is that **the observation is the whole state of the world** - nothing hidden - and
that is what turns the loop into a **Markov decision process**.

**Markov** means this square and this action are enough to say what happens next, so the
route that got you here can be thrown away. That is a property of the state you chose, not
of the world: if a coffee-order robot is also paid for clearing a backlog, "the current
order" stops being Markov, and the fix is a bigger state rather than a different algorithm.

Given the same world an agent can hold three different things, and which one it has decides
what it can do:

| | what it is | what it buys |
|---|---|---|
| policy | one action per state | it can act, but cannot say why or what anything is worth |
| value function | one number per state | it can rank squares; acting means looking one step ahead |
| model | `P(s' \| s, a)` and `R` | it can plan without moving |

In the figure, panel (a) is the world itself - the open squares are where you are *allowed
to stand*, not squares already visited - and (b), (c), (d) are that same world written as a
policy, a value function and a model.

**Today the model is handed to you**, which is why the answer comes out exact: the policy
and the values are computed, not learned. Note also that reward and value are not the same
quantity. Every non-terminal square here pays the same -0.04 for stepping onto it, yet the
square two right of the start is worth 0.9578 and the one above the trap 0.7003 - same
immediate reward, very different futures.


## The model is two arrays

```python
def model(slip=SLIP, step_cost=STEP_COST):
    """The whole MDP as two arrays: `P[s, a, s']` and `R[s, a]`."""
    P = np.zeros((N, 4, N))
    R = np.zeros((N, 4))
    for s in S:
        i = SID[s]
        if s in TERMINAL:
            continue                       # absorbing: no actions, no reward
        for a in range(4):
            for nxt, p in transition(s, a, slip):
                R[i, a] += p * reward(nxt, step_cost)
                if nxt not in TERMINAL:
                    P[i, a, SID[nxt]] += p
    return P, R
```

11 states, 4 actions, 484 numbers in `P` and 44 in `R`. Nothing else in the file samples
anything.

## One backup

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_0.png?raw=true)

Standing left of the trap and choosing "up": 80% of the time you arrive at the square worth
0.958, 10% of the time you stay where you are, and 10% of the time you slide into the -1.
Weight each landing by its probability, add what it pays now to what the square it lands on
is worth later, and that is `Q(s, "up") = +0.7003`. The best of the four actions is `V(s)`.
Everything below is that line, applied in a different order.

## Value iteration

```python
for k in range(1, max_sweeps + 1):
    Q = R + gamma * P @ V
    new = Q.max(axis=1)
    delta = float(np.abs(new - V).max())
    V = new
    ...
    if delta < tol:
        break
```

| sweep | max change | V(start) | policy is final |
|---|---|---|---|
| 1 | 7.9e-01 | -0.040 | False |
| 5 | 3.4e-01 | 0.178 | False |
| 10 | 4.5e-02 | 0.714 | False |
| **12** | 1.7e-02 | 0.737 | **True** |
| 20 | 3.6e-04 | 0.745 | True |
| 46 | 8.1e-13 | 0.745 | True |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_1.png?raw=true)

The values take 46 sweeps to settle; **the policy stops changing at sweep 12**. The 34
sweeps in between polish decimals no decision depends on - stopping on "V stopped moving"
is 3.8x the work when the policy is what you wanted.

## Policy iteration

```python
pi = np.zeros(N, dtype=int)            # "up" everywhere - a proper policy
work = 0
V = None
for rounds in range(1, max_rounds + 1):
    V, used = policy_evaluation(pi, gamma, slip, step_cost,
                                sweeps=eval_sweeps,
                                V0=V if warm_start else None)
    work += used
    new_pi = greedy(V, gamma, slip, step_cost)
    if np.array_equal(new_pi, pi):
        return V, pi, rounds, work
    pi = new_pi
```

Evaluation is Day 71's linear solve applied to the current policy:

```python
A = np.eye(N) - gamma * P_pi
if np.linalg.matrix_rank(A) < N:
    raise np.linalg.LinAlgError('improper policy: (I - P_pi) is '
                                'singular, so this policy never ends')
return np.linalg.solve(A, r_pi), 1
```

**5 rounds, 5 solves**, exact rather than within a tolerance, V(start) = **0.7453**:

```
 >  >  >  G 
 ^  #  ^  T 
 ^  <  <  < 
```

An episode ends after 6.7 steps on average and 1.4% of them end in the trap - both solved
from the absorbing chain, not simulated. The square below the trap points *away* from the
goal.

The starting policy matters more than it looks. All-"up" is a *proper* policy: from every
square it eventually reaches a terminal state, so `I - gamma*P_pi` is invertible. Point every
square "down" instead and the bottom row becomes a closed class nothing escapes, so no square
reaches a terminal state with probability 1; the matrix is singular and `np.linalg.solve`
returns values around 1e15 - finite, plausible-looking garbage, with no error. That rank
check is the only thing standing between you and those numbers.

## The family in between fails quietly

| method | rounds | evaluations | V(start) | worst gap over all states |
|---|---|---|---|---|
| value iteration | 46 | 46 | 0.7453 | 0.0000 |
| modified PI, 1 sweep each | 5 | 5 | 0.7310 | **0.1287** |
| modified PI, 3 sweeps each | 3 | 9 | 0.7310 | **0.1287** |
| modified PI, 10 sweeps each | 5 | 50 | 0.7453 | 0.0000 |
| modified PI, 30 sweeps each | 5 | 117 | 0.7453 | 0.0000 |
| policy iteration (exact solve) | 5 | 5 | 0.7453 | 0.0000 |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_3.png?raw=true)

With one sweep per improvement the loop stops after 5 rounds because the policy stopped
changing - and it stopped changing only because the values were too rough to tell the
actions apart; the loop's only test is whether the array changed.

The two value columns have to be read together. At the start square the truncated policy is
behind by 0.0143, which is easy to dismiss as noise. Scored at *every* square, its worst one
is 0.1287 behind - nine times larger. The start square happens to route around the squares
where that policy is bad. **Scoring a policy at one state hides most of what is wrong with
it.**

## One number changes the plan

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_2.png?raw=true)

| step cost | steps per episode | ends in the trap | V(start) |
|---|---|---|---|
| -0.01 | 7.7 | 0.0% | +0.933 |
| -0.04 | 6.7 | 1.4% | +0.745 |
| -0.10 | 6.4 | 2.7% | +0.409 |
| -0.40 | 6.4 | 2.7% | -1.200 |
| -2.00 | 5.0 | **89.0%** | -8.815 |

At -0.01 the agent walks into the edge of the grid (a bump leaves it where it is, which is
nearly free) to stay clear of the -1. At -2.00 a step hurts more
than the trap does, so the optimal policy aims for it on purpose. Reward hacking, in an MDP
you can solve by hand.

## Discounting is a deadline

| gamma | horizon ~1/(1-g) | sweeps | V(start) | trap | steps |
|---|---|---|---|---|---|
| 0.50 | 2.0 | 32 | -0.044 | 2.6% | 6.5 |
| 0.90 | 10.0 | 37 | +0.374 | 2.7% | 6.4 |
| 0.99 | 100.0 | 44 | +0.698 | 1.4% | 6.7 |
| 1.00 | - | 46 | +0.745 | 1.4% | 6.7 |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_4.png?raw=true)

The trap column is not monotone, because the policy is not sliding along a dial: at 0.50 and
0.90 it takes the short route past the trap, at 0.99 and 1.00 the long way round.

And gamma=1 with **no step cost**: every policy that reaches the goal is worth 1.0, so the
action values **tie to within float noise in 7 of the 9 non-terminal squares**. "The optimal
policy" is then whatever `argmax` returns on a tie - here one that wanders for **63.7
steps**. The number is a tie-break artifact, which is exactly the point: with no step cost,
nothing in the problem prefers a short path.

## Five ways this goes wrong quietly

1. **Truncated evaluation plus "the policy stopped changing"** - returns a policy 0.1287
   behind at its worst square, silently.
2. **Scoring a policy at one state** - the same policy looks 0.0143 behind at the start and
   0.1287 behind where it actually matters.
3. **Reading only the score of a reward function** - at -2.00 per step the optimum is to
   dive into the -1.
4. **gamma=1 with nothing to lose by waiting** - 7 of 9 squares tie, and "optimal" becomes
   whatever the tie-break says: 63.7 steps.
5. **Starting policy iteration from an improper policy** - the evaluation solve is singular
   and numpy hands back values around 1e15 without complaining.

## Complexity

| Operation | Cost |
|---|---|
| one Bellman backup | O(S·A·S) - here a single `P @ V` |
| value iteration | O(S·A·S) per sweep; the sweep count here is set by how fast the chain absorbs, not by gamma (1/(1-gamma) runs 2 → 1000 while the sweeps run 32 → 46) |
| policy evaluation (exact) | O(S³) once per round |
| policy iteration | few rounds, each a solve; exact on termination |
| storing the model | S·A·S numbers - the reason the rest of Part 10 exists |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2073%20-%20markov%20decision%20processes/imgs/day73_rules.png?raw=true)

The rules in full: twelve squares with a wall in the middle of the second row, start
bottom-left, a +1 and the -1 directly below it that both end the episode, four actions,
80% where you aimed and 10% to each side (never backwards), a bump into a wall or the edge
leaves you where you were and still costs you, -0.04 a step, and `gamma = 1`.

## References

- [Sutton & Barto, *Reinforcement Learning*, chapters 3-4](http://incompleteideas.net/book/the-book.html)
- [Russell & Norvig, *AIMA*, chapter 17](https://aima.cs.berkeley.edu/) - this is their 4x3 grid, with one difference: the step cost here is charged on the square you *land on* rather than the one you leave, so the final step into a terminal is free and every utility comes out exactly 0.04 above theirs (the optimal policy is identical)
- [David Silver's RL course](https://davidstarsilver.wordpress.com/teaching/) - the agent-environment loop and the policy / value / model split are his lectures 1-2
- [Bellman, *Dynamic Programming* (1957)](https://press.princeton.edu/books/paperback/9780691146683/dynamic-programming)
- [Puterman, *Markov Decision Processes*](https://onlinelibrary.wiley.com/doi/book/10.1002/9780470316887)
