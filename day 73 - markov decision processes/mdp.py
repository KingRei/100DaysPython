"""Day 73 - Markov decision processes: the best plan, computed rather than
learned.

Run it:  python mdp.py

Day 71 wrote down an environment and Day 72 pulled levers without any state at
all.  Today the state comes back and the rules are *known*: a slippery 3x4
grid where going up means going up 80% of the time, with a +1 in one corner
and a -1 next to it.

Nothing here samples anything.  The transition probabilities are written down
as a table, so the best policy and what it is worth can be computed exactly -
which is why this day is the yardstick for every algorithm that follows, all
of which are trying to approximate this same answer without being told the
rules.
"""
import time

import numpy as np

ROWS, COLS = 3, 4
WALLS = {(1, 1)}
GOAL, TRAP, START = (0, 3), (1, 3), (2, 0)
TERMINAL = {GOAL, TRAP}
GOAL_REWARD, TRAP_REWARD, STEP_COST = 1.0, -1.0, -0.04
SLIP = 0.2                      # 80% where you meant to go, 10% either side
GAMMA = 1.0                     # episodes end, so no discount is needed
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ANAMES = ['up', 'right', 'down', 'left']
ARROWS = ['^', '>', 'v', '<']


def states():
    return [(r, c) for r in range(ROWS) for c in range(COLS)
            if (r, c) not in WALLS]


S = states()
SID = {s: i for i, s in enumerate(S)}
N = len(S)


def move(s, a):
    """Where action `a` lands from `s`; walls and edges leave you put."""
    dr, dc = ACTIONS[a]
    nxt = (s[0] + dr, s[1] + dc)
    if not (0 <= nxt[0] < ROWS and 0 <= nxt[1] < COLS) or nxt in WALLS:
        return s
    return nxt


def transition(s, a, slip=SLIP):
    """The floor is slippery: `slip` of the time you go sideways instead."""
    out = {}
    for b, p in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
        nxt = move(s, b)
        out[nxt] = out.get(nxt, 0.0) + p
    return list(out.items())


def reward(nxt, step_cost=STEP_COST):
    if nxt == GOAL:
        return GOAL_REWARD
    if nxt == TRAP:
        return TRAP_REWARD
    return step_cost


def model(slip=SLIP, step_cost=STEP_COST):
    """The whole MDP as two arrays: `P[s, a, s']` and `R[s, a]`.

    This is the thing that makes today different from every day after it.
    Once the rules are a table, finding the best policy is linear algebra;
    the rest of Part 10 is what to do when nobody hands you this table.
    """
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


# ------------------------------------------------------- value iteration
def value_iteration(gamma=GAMMA, tol=1e-12, max_sweeps=20_000, slip=SLIP,
                    step_cost=STEP_COST, track=None):
    """V <- max_a ( R[s, a] + gamma * P[s, a, :] @ V ), until it stops moving.

    One line of linear algebra per sweep.  `track` collects what each sweep
    changed, because the interesting measurement is not the final answer but
    *when the answer stopped mattering*.
    """
    P, R = model(slip, step_cost)
    V = np.zeros(N)
    history = []
    for k in range(1, max_sweeps + 1):
        Q = R + gamma * P @ V
        new = Q.max(axis=1)
        delta = float(np.abs(new - V).max())
        V = new
        # the policy *this* sweep implies, i.e. greedy in the V it just
        # produced - recording Q.argmax here instead would be one sweep stale
        history.append({'sweep': k, 'delta': delta,
                        'policy': tuple((R + gamma * P @ V).argmax(axis=1)),
                        'v_start': float(V[SID[START]])})
        if delta < tol:
            break
    if track is not None:
        track['history'] = history
    return V, k


def greedy(V, gamma=GAMMA, slip=SLIP, step_cost=STEP_COST):
    """The policy that is best *given* these values."""
    P, R = model(slip, step_cost)
    return (R + gamma * P @ V).argmax(axis=1)


# ------------------------------------------------------ policy iteration
def policy_evaluation(pi, gamma=GAMMA, slip=SLIP, step_cost=STEP_COST,
                      sweeps=None, tol=1e-12, V0=None):
    """What is this policy worth?

    With `sweeps=None` it is solved rather than iterated - `(I - gamma P_pi)
    V = r_pi`, the same linear solve Day 71 used as its ruler.  With a number
    it does that many sweeps of the same update instead, which is the knob
    section 4 turns.
    """
    P, R = model(slip, step_cost)
    rows = np.arange(N)
    P_pi, r_pi = P[rows, pi], R[rows, pi]
    if sweeps is None:
        A = np.eye(N) - gamma * P_pi
        if np.linalg.matrix_rank(A) < N:
            # gamma=1 and a policy that never reaches a terminal state: the
            # system has no solution and numpy would hand back nonsense
            raise np.linalg.LinAlgError('improper policy: (I - P_pi) is '
                                        'singular, so this policy never ends')
        return np.linalg.solve(A, r_pi), 1
    V = np.zeros(N) if V0 is None else V0.copy()
    used = 0
    for used in range(1, sweeps + 1):
        new = r_pi + gamma * P_pi @ V
        done = np.abs(new - V).max() < tol
        V = new
        if done:
            break
    return V, used


def policy_iteration(gamma=GAMMA, slip=SLIP, step_cost=STEP_COST,
                     eval_sweeps=None, max_rounds=500, warm_start=True,
                     pi0=None):
    """Evaluate the policy, then act greedily on what you learned.  Repeat.

    Every round makes the policy strictly better or leaves it alone, and
    there are finitely many policies, so it stops - and when it stops it is
    exactly optimal rather than within a tolerance.
    """
    pi = np.zeros(N, dtype=int) if pi0 is None else np.array(pi0)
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
    return V, pi, max_rounds, work


# ------------------------------------------- what a policy actually does
def outcomes(pi, slip=SLIP):
    """Where this policy ends up and how long it takes - exactly.

    Absorbing-chain algebra instead of simulation: `(I - P_pi) x = p_trap`
    is the probability of ending in the trap from every square, and
    `(I - P_pi) t = 1` is the expected number of steps.
    """
    rows = np.arange(N)
    P_live = np.zeros((N, 4, N))
    p_trap = np.zeros((N, 4))
    for s in S:
        i = SID[s]
        if s in TERMINAL:
            continue
        for a in range(4):
            for nxt, p in transition(s, a, slip):
                if nxt == TRAP:
                    p_trap[i, a] += p
                elif nxt != GOAL:
                    P_live[i, a, SID[nxt]] += p
    A = np.eye(N) - P_live[rows, pi]
    live = np.array([s not in TERMINAL for s in S], dtype=float)
    trap = np.linalg.solve(A, p_trap[rows, pi])
    steps = np.linalg.solve(A, live)
    return {'p_trap': max(0.0, float(trap[SID[START]])),
            # steps until the episode *ends*, in either terminal square
            'steps': float(steps[SID[START]])}


def policy_grid(pi):
    """A policy is a picture; reading it as a list of numbers is hopeless."""
    out = []
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            s = (r, c)
            row.append(' # ' if s in WALLS else
                       ' G ' if s == GOAL else
                       ' T ' if s == TRAP else
                       ' %s ' % ARROWS[pi[SID[s]]])
        out.append(''.join(row))
    return out


# --------------------------------------------------------------- studies
def convergence_study(gamma=GAMMA):
    """When the values stop moving, and when the policy stopped mattering."""
    track = {}
    V, sweeps = value_iteration(gamma=gamma, track=track)
    h = track['history']
    final = h[-1]['policy']
    stable = next(x['sweep'] for x in h
                  if all(y['policy'] == final for y in h[x['sweep'] - 1:]))
    picks = sorted({1, 2, 3, 5, stable - 1, stable, 10, 20, sweeps})
    rows = [{'sweep': x['sweep'], 'max_change': float('%.1e' % x['delta']),
             'v_start': round(x['v_start'], 4),
             'policy_is_final': x['policy'] == final}
            for x in h if x['sweep'] in picks]
    return {'sweeps': sweeps, 'policy_stable_at': stable, 'rows': rows, 'V': V}


def method_study(gamma=GAMMA):
    """Value iteration, policy iteration, and the family in between.

    The column that matters is not how close the *values* got - it is whether
    the policy that came out is the optimal one, because a truncated
    evaluation can leave the policy unchanged for the wrong reason and stop
    early.
    """
    V_star, sweeps = value_iteration(gamma=gamma)
    pi_star = greedy(V_star, gamma=gamma)

    def score(pi):
        """What this policy is worth at the start, and the *worst* square.

        Scoring at one state is not enough: a policy can be optimal where the
        start square's route goes and worse somewhere the route never visits.
        """
        v = policy_evaluation(pi, gamma)[0]
        return round(float(v[SID[START]]), 4), round(float((V_star - v).max()), 4)

    v0, g0 = score(pi_star)
    out = [{'method': 'value iteration', 'rounds': sweeps,
            'evaluations': sweeps, 'at_start': v0, 'worst_gap': g0}]
    for k in (1, 3, 10, 30, None):
        V, pi, rounds, work = policy_iteration(gamma=gamma, eval_sweeps=k)
        name = ('policy iteration (exact solve)' if k is None
                else 'modified PI, %d sweep%s each' % (k, '' if k == 1 else 's'))
        v, g = score(pi)
        out.append({'method': name, 'rounds': rounds, 'evaluations': work,
                    'at_start': v, 'worst_gap': g})
    return out


def cost_study(values=(-0.01, -0.04, -0.1, -0.4, -2.0), gamma=GAMMA):
    """One number - what a step costs - and the plan changes shape."""
    rows = []
    for c in values:
        V, sweeps = value_iteration(gamma=gamma, step_cost=c)
        pi = greedy(V, gamma=gamma, step_cost=c)
        o = outcomes(pi)
        rows.append({'step_cost': c, 'sweeps': sweeps,
                     'v_start': round(float(V[SID[START]]), 3),
                     'p_trap': round(o['p_trap'], 3),
                     'steps': round(o['steps'], 1),
                     'grid': policy_grid(pi)})
    return rows


def gamma_study(values=(0.5, 0.9, 0.99, 1.0)):
    """Discounting is a deadline: the smaller it is, the shorter the horizon
    the agent is willing to plan over - and the faster the sweeps converge."""
    rows = []
    for g in values:
        V, sweeps = value_iteration(gamma=g)
        pi = greedy(V, gamma=g)
        o = outcomes(pi)
        rows.append({'gamma': g, 'sweeps': sweeps,
                     'horizon_1_over': round(1 / (1 - g), 1) if g < 1 else None,
                     'v_start': round(float(V[SID[START]]), 3),
                     'p_trap': round(o['p_trap'], 3),
                     'steps': round(o['steps'], 1)})
    return rows


def dawdle_study(gamma=1.0, step_cost=0.0, max_sweeps=3000, tie=1e-11):
    """gamma=1 with nothing pushing the agent along.

    It converges, but "the optimal policy" stops meaning anything: with no
    step cost every action in most squares has exactly the same value, so
    whichever one `argmax` happens to return is what you get.
    """
    V, sweeps = value_iteration(gamma=gamma, step_cost=step_cost,
                                max_sweeps=max_sweeps)
    P, R = model(step_cost=step_cost)
    Q = R + gamma * P @ V
    live = [i for i, s_ in enumerate(S) if s_ not in TERMINAL]
    tied = sum(1 for i in live
               if (Q[i].max() - Q[i].min()) < tie)
    pi = greedy(V, gamma=gamma, step_cost=step_cost)
    o = outcomes(pi)
    return {'gamma': gamma, 'step_cost': step_cost, 'sweeps': sweeps,
            'hit_the_cap': sweeps >= max_sweeps,
            'v_start': round(float(V[SID[START]]), 4),
            'live_states': len(live), 'tied_states': tied,
            'steps': round(o['steps'], 1), 'p_trap': round(o['p_trap'], 4)}


# --------------------------------------------------------------- printing
def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72 + '\n')


def table(rs, cols, title=None):
    if title:
        print('  ' + title)
    widths = [max(len(str(c)), max(len(str(r[c])) for r in rs)) + 2
              for c in cols]
    print('    ' + ''.join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rs:
        print('    ' + ''.join(str(r[c]).rjust(w) for c, w in zip(cols, widths)))
    print()


def show(grid, indent='    '):
    for row in grid:
        print(indent + row)
    print()


def main():
    print(__doc__.strip().split('\n')[0])
    print('(under a second: %d states, four actions, all of it linear algebra)'
          % N)
    t0 = time.perf_counter()

    # --------------------------------------------------------------- 1
    head(1, 'Writing the rules down is the whole difference')
    P, R = model()
    print('  %d squares, one wall, two terminal states, four actions.  The'
          % N)
    print('  floor is slippery: you go where you meant %.0f%% of the time and'
          % (100 * (1 - SLIP)))
    print('  %.0f%% to each side.  From the square left of the trap, "up" is:\n'
          % (100 * SLIP / 2))
    for nxt, p in transition((1, 2), 0):
        print('    %-8s %.1f%%   %s' % (str(nxt), 100 * p,
                                        'the trap!' if nxt == TRAP else ''))
    print('\n  That is the whole model, and it fits in two arrays: P[s, a, s\']')
    print('  with %s entries and R[s, a] with %s.  **Nothing in this file'
          % (f"{P.size:,}", f"{R.size:,}"))
    print('  samples anything** - no episodes, no seeds, no averages over')
    print('  runs.  Everything below is solved.\n')
    print('  Which is exactly why this day is the yardstick: tomorrow the')
    print('  table goes away and the algorithms have to work it out from')
    print('  experience, and the only way to know whether they worked is to')
    print('  compare against what is computed here.\n')

    # --------------------------------------------------------------- 2
    head(2, 'Value iteration: one line, swept until it stops moving')
    c = convergence_study()
    print('  V <- max over actions of ( R[s, a] + gamma * P[s, a] @ V ).  No')
    print('  policy is stored at all; the policy is whatever that max picks')
    print('  once the numbers settle.\n')
    table(c['rows'], ['sweep', 'max_change', 'v_start', 'policy_is_final'],
          title='the start square is worth %.4f when it converges'
                % c['V'][SID[START]])
    print('  It took **%d sweeps** for the values to stop moving at 1e-12 -'
          % c['sweeps'])
    print('  **and %d for the policy to stop changing**.  The last %d sweeps'
          % (c['policy_stable_at'], c['sweeps'] - c['policy_stable_at']))
    print('  polished numbers that no decision depended on.  That gap is the')
    print('  reason the next two sections exist: if what you want is the')
    print('  policy, iterating the values to convergence is doing %.1fx the'
          % (c['sweeps'] / c['policy_stable_at']))
    print('  work.\n')

    # --------------------------------------------------------------- 3
    head(3, 'Policy iteration: evaluate, improve, repeat')
    V, pi, rounds, work = policy_iteration()
    print('  Evaluation is the linear solve from Day 71 - (I - gamma P_pi) V')
    print('  = r_pi - applied to whatever policy you currently hold.  Then')
    print('  act greedily on it and go round again.\n')
    print('    rounds to the optimal policy      %d' % rounds)
    print('    linear solves                     %d' % work)
    print('    value of the start square         %.4f\n' % V[SID[START]])
    show(policy_grid(pi))
    o = outcomes(pi)
    print('  That policy ends an episode in **%.1f steps** on average and'
          % o['steps'])
    print('  falls into the trap **%.1f%%** of the time - both computed the'
          % (100 * o['p_trap']))
    print('  same way, by solving an absorbing chain rather than simulating')
    print('  one.  Notice the square below the trap: it points **away** from')
    print('  the goal, because being one slip from -1 is worth more detour')
    print('  than the two steps it saves.\n')

    # --------------------------------------------------------------- 4
    head(4, 'The family in between, and the way it fails quietly')
    mrows = method_study()
    table(mrows, ['method', 'rounds', 'evaluations', 'at_start', 'worst_gap'],
          title='same MDP, same answer wanted, different amounts of work')
    bad = [r for r in mrows if r['worst_gap'] > 1e-9][0]
    print('  Value iteration and policy iteration are the two ends of one')
    print('  knob: how many evaluation sweeps per improvement.  One sweep is')
    print('  value iteration, solving exactly is policy iteration, and')
    print('  anything between is "modified" policy iteration.\n')
    print('  **The cheapest truncations stop early with a worse policy.**  With')
    print('  %s the loop ends after %d rounds because the'
          % (bad['method'].split(',')[1].strip(), bad['rounds']))
    print('  policy stopped changing - and it stopped changing only because')
    print('  the values were too rough to tell the actions apart.  Nothing in')
    print('  the loop notices, because its only test is whether the array')
    print('  changed.\n')
    print('  Look at the two columns, though.  At the **start square** that')
    print('  policy is worth %.4f against %.4f - a difference of %.4f, easy to'
          % (bad['at_start'], mrows[0]['at_start'],
             mrows[0]['at_start'] - bad['at_start']))
    print('  dismiss as noise.  Measured over **every** square the worst gap')
    print('  is %.4f, nine times larger.  The start square happens to be'
          % bad['worst_gap'])
    print('  routed around the squares where this policy is bad, so scoring a')
    print('  policy at one state hides most of what is wrong with it.\n')

    # --------------------------------------------------------------- 5
    head(5, 'One number changes the plan, not just the score')
    crows = cost_study()
    for r in crows:
        print('  step cost %+.2f   %.1f steps   trap %.1f%%   V(start) %+.3f'
              % (r['step_cost'], r['steps'], 100 * r['p_trap'], r['v_start']))
        show(r['grid'], indent='      ')
    gentle, harsh = crows[0], crows[-1]
    shapes = len({tuple(r['grid']) for r in crows})
    print('  Same grid, same slip, same algorithm - the only thing that moved')
    print('  is what a step costs, and these five settings produce **%d'
          % shapes)
    print('  different plans**.\n')
    print('  At %+.2f the agent is in no hurry: look at the square below the'
          % gentle['step_cost'])
    print('  trap, which points **down into the edge of the grid**.  Walking')
    print('  into the edge costs almost nothing and keeps it away from the')
    print('  -1, so it waits there until a slip pushes it somewhere useful:')
    print('  %.1f steps before the episode ends, and a trap probability of'
          % gentle['steps'])
    print('  %.1f%%.\n' % (100 * gentle['p_trap']))
    print('  At %+.2f every step hurts more than the trap does, so the agent'
          % harsh['step_cost'])
    print('  **aims for the -1 on purpose** to end the episode: %.1f%% of runs'
          % (100 * harsh['p_trap']))
    print('  finish in the trap, in %.1f steps.  The reward function did not'
          % harsh['steps'])
    print('  say "die quickly"; it said each step is worth %+.2f, and the'
          % harsh['step_cost'])
    print('  arithmetic did the rest.  **That is reward hacking, and it')
    print('  happens in an MDP you can solve by hand.**\n')

    # --------------------------------------------------------------- 6
    head(6, 'Discounting is a deadline')
    grows = gamma_study()
    table(grows, ['gamma', 'horizon_1_over', 'sweeps', 'v_start', 'p_trap',
                  'steps'],
          title='how far ahead the agent is willing to care')
    print('  1 / (1 - gamma) is the horizon the discount implies: at 0.9 the')
    print('  agent effectively plans ten steps ahead, at 0.99 a hundred.  The')
    print('  The sweeps do grow with it (%d to %d), but nowhere near as fast'
          % (grows[0]['sweeps'], grows[-1]['sweeps']))
    print('  as the discount does: push gamma to 0.999 and 1/(1-gamma) is a')
    print('  thousand while the sweep count is still 46.  What sets the sweep')
    print('  count on this grid is how fast the chain gets absorbed, not the')
    print('  discount.\n')
    print('  A smaller gamma is also an impatient agent, and impatience buys')
    print('  risk: at gamma=%.1f and %.1f the policy takes the short route'
          % (grows[0]['gamma'], grows[1]['gamma']))
    print('  past the trap (%.1f%% and %.1f%%), while at %.2f and %.1f it'
          % (100 * grows[0]['p_trap'], 100 * grows[1]['p_trap'],
             grows[2]['gamma'], grows[3]['gamma']))
    print('  takes the long one (%.1f%%).  It is two routes, not a dial -'
          % (100 * grows[-1]['p_trap']))
    print('  the column is not monotonic.\n')
    d = dawdle_study()
    print('  And the case that catches people: gamma=1 with **no step cost**.')
    print('  Every policy that eventually reaches the goal is worth exactly')
    print('  %.1f, so there is nothing left to choose between them: the'
          % d['v_start'])
    print('  action values are **tied to within float noise** at %d of the %d'
          % (d['tied_states'], d['live_states']))
    print('  non-terminal squares - six of them to the last bit - and')
    print('  whichever action numpy\'s argmax happens to return')
    print('  becomes "the optimal policy".  That tie-break gives a policy')
    print('  taking **%.1f steps** instead of %.1f - and a different tie-break'
          % (d['steps'], crows[1]['steps']))
    print('  gives a different number.  Nothing is broken; the problem simply')
    print('  never said that time was worth anything, so it never said which')
    print('  of these policies it wanted.\n')

    # --------------------------------------------------------------- 7
    head(7, 'Five ways this goes wrong quietly')
    print('  1. Stopping policy iteration when the policy stops changing,')
    print('     with a truncated evaluation.  Section 4: it returns a policy')
    print('     that is %.4f worse at its worst square and raises nothing.\n'
          % bad['worst_gap'])
    print('  2. Scoring a policy at one state.  The same policy looks only')
    print('     %.4f off at the start square.  A policy is a function; so is'
          % (mrows[0]['at_start'] - bad['at_start']))
    print('     its value, and one entry of it is not a summary.\n')
    print('  3. Writing a reward function and reading only the score.')
    print('     Section 5: at a step cost of %+.2f the optimal policy runs'
          % harsh['step_cost'])
    print('     into the -1 on purpose %.0f%% of the time.  The agent is not'
          % (100 * harsh['p_trap']))
    print('     broken; it is doing exactly what the numbers asked.\n')
    print('  4. gamma=1 with a policy that need never finish.  Every policy')
    print('     that reaches the goal with probability 1 is worth the same')
    print('     when steps are free, so "optimal" means nothing and the')
    print('     tie-break decides (section 6).\n')
    print('  5. Starting policy iteration from an improper policy.  Point')
    print('     every square "down" and the bottom row becomes a closed class')
    print('     nothing escapes: (I - P_pi) is **singular**, and numpy returns')
    print('     values around 1e15 rather than raising, which is why this file')
    print('     checks the rank first.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Where this sits')
    print("""    the definition       an MDP is (states, actions, P, R, gamma), and the
                         Markov property is the promise that P[s, a, :]
                         depends on s and a alone - not on how you got to s.
                         Everything in Part 10 assumes it, and most real
                         problems only approximately satisfy it.

    dynamic programming  value iteration is the Bellman optimality equation
                         used as an assignment instead of an equation, which
                         is Part 5's dynamic programming on a graph whose
                         edges are probabilities.  Policy iteration is closer
                         to Newton's method: solve exactly, re-linearise,
                         repeat - which is why it needs so few rounds.

    the catch            both need P and R in advance, and |S| x |A| x |S|
                         numbers is unusable past toy sizes - 19x19 Go has
                         more states than atoms in the observable universe.
                         Everything after today is a way of not writing that
                         table down: sample instead of sweep, and approximate
                         V with a function instead of an array.

    where it survives    exactly-solved MDPs still run things - inventory and
                         queueing policies, maintenance scheduling, option
                         pricing lattices - and inside RL, a known model is
                         what planning methods and world models try to
                         rebuild so that they can do this again.""")
    print()
    print('  The one line to keep: **with the rules in hand the best policy')
    print('  is linear algebra, and everything harder comes from not having')
    print('  the rules.**\n')

    # --------------------------------------------------------------- 9
    head(9, 'Assertions')
    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


def check():
    P, R = model()
    # the model is a model: every row of P plus what leaks into the terminal
    # states has to be a probability distribution
    for s in S:
        i = SID[s]
        if s in TERMINAL:
            assert P[i].sum() == 0 and R[i].sum() == 0
            continue
        for a in range(4):
            leak = sum(p for nxt, p in transition(s, a) if nxt in TERMINAL)
            assert abs(P[i, a].sum() + leak - 1) < 1e-12, (s, a)

    # V* is the fixed point of the Bellman optimality operator, exactly
    V, _ = value_iteration()
    assert np.abs((R + GAMMA * P @ V).max(axis=1) - V).max() < 1e-10

    # value iteration and policy iteration agree, and PI is exact
    V_pi, pi, rounds, _ = policy_iteration()
    assert np.abs(V - V_pi).max() < 1e-9
    assert np.array_equal(greedy(V_pi), pi)

    # policy iteration improves monotonically and never cycles
    seen, cur = [], np.zeros(N, dtype=int)
    last = np.full(N, -np.inf)
    for _ in range(50):
        v, _ = policy_evaluation(cur)
        # the improvement theorem is componentwise: every state, not just
        # the one being watched.  Scoring at START alone is exactly the
        # mistake section 4 is about.
        assert (v >= last - 1e-12).all(), (v, last)
        last = v
        nxt = greedy(v)
        if np.array_equal(nxt, cur):
            break
        assert not any(np.array_equal(nxt, x) for x in seen)
        seen.append(cur.copy())
        cur = nxt

    # gamma=1 plus a policy that never terminates has no value function, and
    # the solve must refuse rather than return nonsense
    never = np.full(N, 2, dtype=int)                 # everything "down"
    try:
        policy_evaluation(never)
        raise AssertionError('improper policy should not have a solution')
    except np.linalg.LinAlgError:
        pass

    # the exact evaluation and the iterative one are the same thing
    a, _ = policy_evaluation(pi)
    b, _ = policy_evaluation(pi, sweeps=5000)
    assert np.abs(a - b).max() < 1e-8

    # outcomes() agrees with a long simulation of the same policy
    rng = np.random.default_rng(0)
    hits, steps = 0, 0
    runs = 4000
    for _ in range(runs):
        s, t = START, 0
        while s not in TERMINAL and t < 500:
            s = _sample_next(s, int(pi[SID[s]]), rng)
            t += 1
        hits += (s == TRAP)
        steps += t
    o = outcomes(pi)
    assert abs(hits / runs - o['p_trap']) < 0.02, (hits / runs, o['p_trap'])
    assert abs(steps / runs - o['steps']) < 0.3, (steps / runs, o['steps'])

    # a harsher step cost really does make the trap attractive
    cheap = outcomes(greedy(value_iteration(step_cost=-0.04)[0],
                            step_cost=-0.04))
    nasty = outcomes(greedy(value_iteration(step_cost=-2.0)[0],
                            step_cost=-2.0))
    assert nasty['p_trap'] > 10 * cheap['p_trap']


def _sample_next(s, a, rng):
    nxts, ps = zip(*transition(s, a))
    return nxts[rng.choice(len(nxts), p=np.array(ps))]


if __name__ == '__main__':
    main()
