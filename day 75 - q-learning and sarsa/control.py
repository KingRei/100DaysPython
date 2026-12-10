"""Day 75 - Q-learning and SARSA: learning to act, not just to score.

Day 74 estimated what a *fixed* policy was worth.  Today the policy is the
thing being learned, and that one change brings in everything that makes
reinforcement learning awkward: the data is collected by the policy you are
still changing, so the answer depends on how you behave while you learn.

Three updates, one line apart:

    SARSA            Q(s,a) <- Q(s,a) + alpha ( r + gamma Q(s', a')      - Q(s,a) )
    Q-learning       Q(s,a) <- Q(s,a) + alpha ( r + gamma max_b Q(s', b) - Q(s,a) )
    expected SARSA   Q(s,a) <- Q(s,a) + alpha ( r + gamma E_pi[Q(s',.)]  - Q(s,a) )

`a'` is the action actually taken next, so SARSA learns the value of the
policy it is following, exploration included - on-policy.  `max_b` is the best
action available, whether or not it gets taken, so Q-learning learns the value
of the greedy policy while behaving some other way - off-policy.

Why Q and not V: without a model you cannot turn V into a decision, because
"which action leads to the best next state" needs the transition table.  Q
stores the answer per action, so acting is an argmax over a row.

    python control.py
"""

import time

import numpy as np

GAMMA = 1.0

# --------------------------------------------------------------------------- #
# world 1: the cliff (Sutton & Barto, example 6.6)                             #
# --------------------------------------------------------------------------- #
# A 4x12 grid.  Start bottom-left, goal bottom-right, and the ten squares
# between them are a cliff: stepping in costs -100 and sends you back to the
# start.  Every other step costs -1, so the shortest path hugs the edge.
CLIFF_ROWS, CLIFF_COLS = 4, 12
ANAMES = ['up', 'right', 'down', 'left']
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ['^', '>', 'v', '<']


class World:
    """A tabular environment: step() is the only thing the learner may call."""

    def __init__(self, name, n_states, n_actions, step, start, terminal,
                 shape=None):
        self.name = name
        self.n_states, self.n_actions = n_states, n_actions
        self._step = step
        self.start = start
        self.terminal = terminal
        self.shape = shape

    def step(self, s, a, rng):
        """One transition: returns (next state, reward, done)."""
        return self._step(s, a, rng)

    def episode(self, q, rng, eps, alpha=None, rule=None, max_steps=10_000,
                start=None, count=None, decay=0.0, gamma=GAMMA):
        """Run one episode, optionally learning from it as it goes.

        `decay` is Day 74's step-size knob, per state-action pair: 0 keeps a
        constant step (and the error floor that comes with it), 0.7 shrinks it
        slowly enough to keep learning and fast enough to settle.
        """
        s = self.start if start is None else start
        a = eps_greedy(q, s, eps, rng)
        total, steps = 0.0, 0
        for steps in range(1, max_steps + 1):
            s2, r, done = self.step(s, a, rng)
            total += r
            a2 = None if done else eps_greedy(q, s2, eps, rng)
            if rule is not None:
                target = backup(rule, q, s2, a2, r, done, eps, self.n_actions,
                                gamma)
                step = alpha
                if decay:
                    count[s, a] += 1
                    step = alpha / (count[s, a] ** decay)
                q[s, a] += step * (target - q[s, a])
            if done:
                return total, steps
            s, a = s2, a2
        return total, steps


def cliff_world(cliff_cost=-100.0, step_cost=-1.0, slip=0.0):
    """The cliff.  `slip` turns the deterministic version into a windy one."""
    n = CLIFF_ROWS * CLIFF_COLS
    start = (CLIFF_ROWS - 1) * CLIFF_COLS
    goal = n - 1
    cliff = set(range(start + 1, goal))

    def step(s, a, rng):
        r, c = divmod(s, CLIFF_COLS)
        if slip and rng.random() < slip:
            a = int(rng.integers(4))
        dr, dc = MOVES[a]
        r2 = min(max(r + dr, 0), CLIFF_ROWS - 1)
        c2 = min(max(c + dc, 0), CLIFF_COLS - 1)
        s2 = r2 * CLIFF_COLS + c2
        if s2 in cliff:
            return start, cliff_cost, False      # back to the start, not an ending
        return s2, step_cost, s2 == goal

    w = World('cliff', n, 4, step, start, {goal}, shape=(CLIFF_ROWS, CLIFF_COLS))
    w.cliff = cliff
    w.goal = goal
    return w


# --------------------------------------------------------------------------- #
# world 2: the two-state MDP that makes a maximum look good                    #
# --------------------------------------------------------------------------- #
# State A has two actions: "right" ends the episode with reward 0, "left" moves
# to state B.  B has `n_b` actions, each ending the episode with a reward drawn
# from N(-0.1, 1).  Going left is worth -0.1, so a correct learner prefers
# right - but a learner that takes a max over noisy estimates does not.
def bias_world(n_b=10, mean=-0.1, sd=1.0):
    A, B, END = 0, 1, 2

    def step(s, a, rng):
        if s == A:
            if a == 0:                       # "right": straight out, nothing paid
                return END, 0.0, True
            return B, 0.0, False             # "left"
        return END, float(rng.normal(mean, sd)), True

    w = World('bias', 3, max(2, n_b), step, A, {END})
    w.n_b = n_b
    w.true_left_value = mean
    return w


# --------------------------------------------------------------------------- #
# acting and backing up                                                        #
# --------------------------------------------------------------------------- #
def eps_greedy(q, s, eps, rng):
    """Mostly the best action so far, sometimes a random one."""
    if eps > 0 and rng.random() < eps:
        return int(rng.integers(q.shape[1]))
    row = q[s]
    best = np.flatnonzero(row == row.max())
    return int(best[0]) if len(best) == 1 else int(rng.choice(best))


def policy_probs(q, s, eps, n_actions):
    """What eps-greedy would do here, as a distribution."""
    p = np.full(n_actions, eps / n_actions)
    row = q[s]
    best = np.flatnonzero(row == row.max())
    p[best] += (1.0 - eps) / len(best)
    return p


def backup(rule, q, s2, a2, r, done, eps, n_actions, gamma=GAMMA):
    """The one line the three algorithms disagree about.

    A terminal state has no future, so its bootstrap term is zero - not
    `max_b Q(terminal, b)`, which is whatever the table happens to hold.
    """
    if done:
        return r
    if rule == 'sarsa':
        return r + gamma * q[s2, a2]
    if rule == 'q':
        return r + gamma * q[s2].max()
    if rule == 'expected':
        return r + gamma * float(policy_probs(q, s2, eps, n_actions) @ q[s2])
    raise ValueError(rule)


def greedy_policy(q):
    return q.argmax(axis=1)


def train(world, rule='q', episodes=500, alpha=0.5, eps=0.1, seed=0,
          gamma=GAMMA, q0=0.0, max_steps=10_000, track=None, decay=0.0):
    """Learn a Q table by acting in the world and updating as you go."""
    rng = np.random.default_rng(seed)
    q = np.full((world.n_states, world.n_actions), float(q0))
    for s in world.terminal:
        q[s] = 0.0
    count = np.zeros_like(q)
    curve = []
    for k in range(1, episodes + 1):
        total, steps = world.episode(q, rng, eps, alpha, rule, max_steps,
                                     count=count, decay=decay, gamma=gamma)
        if track and k % track == 0:
            curve.append((k, total, steps))
    return q, curve


def evaluate(world, q, episodes=200, seed=999, eps=0.0, max_steps=10_000):
    """What the learned policy is actually worth, run without learning."""
    rng = np.random.default_rng(seed)
    totals, lengths = [], []
    for _ in range(episodes):
        total, steps = world.episode(q.copy(), rng, eps, None, None, max_steps)
        totals.append(total)
        lengths.append(steps)
    return {'mean_return': float(np.mean(totals)),
            'mean_steps': float(np.mean(lengths))}


# --------------------------------------------------------------------------- #
# 1. the cliff: the same algorithm pair, two different answers                 #
# --------------------------------------------------------------------------- #
def path_of(world, q, max_steps=60):
    """The squares a greedy run visits, for drawing."""
    s, out = world.start, [world.start]
    for _ in range(max_steps):
        a = int(q[s].argmax())
        r, c = divmod(s, CLIFF_COLS)
        dr, dc = MOVES[a]
        s = min(max(r + dr, 0), CLIFF_ROWS - 1) * CLIFF_COLS + \
            min(max(c + dc, 0), CLIFF_COLS - 1)
        out.append(s)
        if s in world.terminal or s in world.cliff:
            break
    return out


def cliff_study(episodes=500, runs=50, alpha=0.5, eps=0.1, rules=('sarsa', 'q', 'expected')):
    """Online return while learning, against the value of what was learned.

    Two different questions, and the answer swaps between them.  While it is
    learning, the agent is eps-greedy, so it falls off the cliff sometimes; once
    training stops, the exploration is switched off and only the table matters.
    """
    world = cliff_world()
    cap = 200
    rows = []
    for rule in rules:
        online, greedy, lengths, done = [], [], [], 0
        for r in range(runs):
            q, curve = train(world, rule, episodes, alpha, eps, seed=100 + r,
                             track=1)
            online.append(np.mean([c[1] for c in curve[-100:]]))
            ev = evaluate(world, q, episodes=5, seed=5_000 + r, max_steps=cap)
            if ev['mean_steps'] < cap:
                # a greedy policy that never reaches the goal has no return to
                # average - that failure is counted in its own column instead
                done += 1
                greedy.append(ev['mean_return'])
                lengths.append(ev['mean_steps'])
        rows.append({'rule': rule,
                     'online return while learning': round(float(np.mean(online)), 2),
                     'greedy runs that reach the goal': '%d of %d' % (done, runs),
                     'their return': round(float(np.mean(greedy)), 2),
                     'their steps': round(float(np.mean(lengths)), 1)})
    return rows


def learning_curves(episodes=500, runs=50, alpha=0.5, eps=0.1,
                    rules=('sarsa', 'q'), smooth=10):
    """Online return per episode, averaged over runs and smoothed."""
    world = cliff_world()
    out = {}
    for rule in rules:
        acc = np.zeros(episodes)
        for r in range(runs):
            _, curve = train(world, rule, episodes, alpha, eps, seed=100 + r,
                             track=1)
            acc += np.array([c[1] for c in curve])
        acc /= runs
        ker = np.ones(smooth) / smooth
        sm = np.convolve(acc, ker, mode='valid')
        out[rule] = [(int(i + smooth), round(float(v), 2))
                     for i, v in enumerate(sm)]
    return out


def eps_study(values=(0.5, 0.2, 0.1, 0.05, 0.0), episodes=500, runs=30,
              alpha=0.5, cap=200):
    """Turn the exploration down and see what each algorithm converges to.

    The greedy columns only average the runs whose greedy policy reaches the
    goal; the rest are counted instead, because a run that never finishes has
    no return to average.
    """
    world = cliff_world()
    rows = []
    for e in values:
        row = {'eps': e}
        for rule in ('sarsa', 'q'):
            online, steps, done = [], [], 0
            for r in range(runs):
                q, curve = train(world, rule, episodes, alpha, e, seed=200 + r,
                                 track=1, max_steps=2_000)
                online.append(np.mean([c[1] for c in curve[-100:]]))
                ev = evaluate(world, q, episodes=5, seed=6_000 + r, max_steps=cap)
                if ev['mean_steps'] < cap:
                    done += 1
                    steps.append(ev['mean_steps'])
            row[rule + ' online'] = round(float(np.mean(online)), 1)
            row[rule + ' greedy reaches'] = '%d/%d' % (done, runs)
            row[rule + ' greedy steps'] = (round(float(np.mean(steps)), 1)
                                           if steps else None)
        rows.append(row)
    return rows


def expected_sarsa_check(episodes=400, runs=5, alpha=0.5, seed=0):
    """With eps = 0, expected SARSA *is* Q-learning - the same numbers, not close.

    The expectation under a greedy policy puts all of its weight on the max, so
    the two targets are the same arithmetic.  (With ties the greedy policy
    splits its weight evenly, which is an average of equal numbers.)
    """
    world = cliff_world()
    worst = 0.0
    for r in range(runs):
        a = train(world, 'expected', episodes, alpha, 0.0, seed=seed + r)[0]
        b = train(world, 'q', episodes, alpha, 0.0, seed=seed + r)[0]
        worst = max(worst, float(np.abs(a - b).max()))
    # and with exploration they are different algorithms again
    c = train(world, 'expected', episodes, alpha, 0.1, seed=seed)[0]
    d = train(world, 'q', episodes, alpha, 0.1, seed=seed)[0]
    return {'episodes': episodes, 'runs': runs,
            'largest_difference_at_eps_0': worst,
            'largest_difference_at_eps_0.1': round(float(np.abs(c - d).max()), 4)}


def deploy_study(episodes=500, runs=30, alpha=0.5, eps=0.1,
                 deploy=(0.0, 0.05, 0.1), cap=400):
    """What happens when you switch the exploration off at deployment.

    SARSA learned the value of the eps-greedy policy.  Nothing in its update
    ever asked whether the *greedy* policy read off that table is any good, and
    on this world it sometimes is not: the arrows in the safe rows can point in
    a circle, and a greedy run then never reaches the goal at all.
    """
    world = cliff_world()
    rows = []
    for rule in ('sarsa', 'q'):
        tables = [train(world, rule, episodes, alpha, eps, seed=100 + r)[0]
                  for r in range(runs)]
        for e in deploy:
            reached, steps = 0, []
            for q in tables:
                ev = evaluate(world, q, episodes=5, seed=7_000, eps=e,
                              max_steps=cap)
                if ev['mean_steps'] < cap:
                    # a run that hits the cap never finished, so it has no step
                    # count to average - it is counted instead
                    reached += 1
                    steps.append(ev['mean_steps'])
            rows.append({'rule': rule, 'deployed with eps': e,
                         'runs that reach the goal': '%d of %d' % (reached, runs),
                         'steps when they do': round(float(np.mean(steps)), 1)})
    return rows


def stuck_study(runs=30, episodes=500, alpha=0.5, eps=0.1, cap=120):
    """Every SARSA run whose greedy policy never finishes, and why.

    Nothing here is asserted: the loop is found by walking the greedy policy
    until a square repeats, and `self_loop` records whether that square's best
    action simply walks into the edge of the grid and stays put.
    """
    world = cliff_world()
    failures, example = [], None
    for r in range(runs):
        q, _ = train(world, 'sarsa', episodes, alpha, eps, seed=100 + r)
        path = path_of(world, q, max_steps=cap)
        if path[-1] == world.goal:
            continue
        seen, cycle = {}, []
        for i, sq in enumerate(path):
            if sq in seen:
                cycle = path[seen[sq]:i]
                break
            seen[sq] = i
        stuck = cycle[0] if cycle else path[-1]
        failures.append({'seed': 100 + r,
                         'stuck at': list(divmod(stuck, CLIFF_COLS)),
                         'cycle length': len(cycle),
                         'self_loop': len(cycle) == 1})
        if example is None:
            example = {'seed': 100 + r, 'stuck': list(divmod(stuck, CLIFF_COLS)),
                       'policy': [''.join(ARROWS[int(q[r2 * CLIFF_COLS + c].argmax())]
                                          for c in range(CLIFF_COLS))
                                  for r2 in range(CLIFF_ROWS)],
                       'q_row': [round(float(x), 3) for x in q[stuck]]}
    return {'runs': runs, 'failures': len(failures),
            'all_self_loops': all(f['self_loop'] for f in failures),
            'stuck_squares': [f['stuck at'] for f in failures],
            'example': example}


def reachable_pairs(world=None):
    """How many (state, action) pairs can be visited at all.

    The cliff squares are never occupied - stepping in returns the agent to the
    start - and the goal is terminal, so 44 of the 192 cells of the table can
    never be the thing being updated, whatever the algorithm does.
    """
    world = cliff_world() if world is None else world
    rng = np.random.default_rng(0)
    seen, frontier = set(), {world.start}
    states = set()
    while frontier:
        s = frontier.pop()
        if s in states or s in world.terminal:
            continue
        states.add(s)
        for a in range(world.n_actions):
            seen.add((s, a))
            for _ in range(60):          # enough draws to see every outcome
                s2, _, _ = world.step(s, a, rng)
                if s2 not in states:
                    frontier.add(s2)
    return len(seen), len(states)


def coverage_study(episodes=500, runs=20, alpha=0.5, values=(0.0, 0.1),
                   inits=(0.0, -20.0, -200.0)):
    """Why eps = 0 still learns here, and why that is not about optimism.

    Every reward on the cliff is negative, so the first backup of any action is
    `r + max Q(s') ~ q0 - 1`, which is *below* whatever the table started at.
    An action that has been tried therefore looks worse than one that has not,
    whatever constant the table was initialised to - pessimistic inits included,
    which is why there is a -200 row.  Greedy behaviour on such a table is
    exploration; the bonus has moved out of eps and into the initialisation.
    """
    world = cliff_world()
    total, _ = reachable_pairs(world)
    rows = []
    for e in values:
        for q0 in inits:
            tried, greedy = [], []
            for r in range(runs):
                rng = np.random.default_rng(400 + r)
                q = np.full((world.n_states, world.n_actions), float(q0))
                for s in world.terminal:
                    q[s] = 0.0
                seen = set()
                for _ in range(episodes):
                    s = world.start
                    a = eps_greedy(q, s, e, rng)
                    for _ in range(2_000):
                        seen.add((s, a))
                        s2, rew, done = world.step(s, a, rng)
                        a2 = None if done else eps_greedy(q, s2, e, rng)
                        q[s, a] += alpha * (backup('q', q, s2, a2, rew, done, e,
                                                   world.n_actions) - q[s, a])
                        if done:
                            break
                        s, a = s2, a2
                tried.append(len(seen))
                greedy.append(evaluate(world, q, episodes=5, seed=9_000 + r,
                                       max_steps=400)['mean_return'])
            rows.append({'eps': e, 'Q starts at': q0,
                         'reachable pairs tried':
                             '%d of %d' % (round(float(np.mean(tried))), total),
                         'greedy return': round(float(np.mean(greedy)), 1)})
    return rows


# --------------------------------------------------------------------------- #
# 2. the maximum of noisy estimates is not the estimate of the maximum         #
# --------------------------------------------------------------------------- #
def double_q_train(world, episodes=300, alpha=0.1, eps=0.1, seed=0,
                   gamma=GAMMA, double=True):
    """Q-learning, optionally with two tables that check each other.

    One table picks the action, the other says what it is worth.  Neither is
    both the chooser and the judge, so the noise that made an action look best
    does not also get to set its value.
    """
    rng = np.random.default_rng(seed)
    q1 = np.zeros((world.n_states, world.n_actions))
    q2 = np.zeros((world.n_states, world.n_actions))
    left_taken = []
    for _ in range(episodes):
        s = world.start
        took_left = 0
        for _ in range(100):
            n_a = world.n_b if s == 1 else 2
            pick = (q1 + q2)[s, :n_a] if double else q1[s, :n_a]
            if rng.random() < eps:
                a = int(rng.integers(n_a))
            else:
                best = np.flatnonzero(pick == pick.max())
                a = int(rng.choice(best))
            if s == 0 and a == 1:
                took_left = 1
            s2, r, done = world.step(s, a, rng)
            if double:
                if rng.random() < 0.5:
                    nxt = 0.0 if done else q2[s2, int(q1[s2].argmax())]
                    q1[s, a] += alpha * (r + gamma * nxt - q1[s, a])
                else:
                    nxt = 0.0 if done else q1[s2, int(q2[s2].argmax())]
                    q2[s, a] += alpha * (r + gamma * nxt - q2[s, a])
            else:
                nxt = 0.0 if done else q1[s2].max()
                q1[s, a] += alpha * (r + gamma * nxt - q1[s, a])
            if done:
                break
            s = s2
        left_taken.append(took_left)
    return (q1 + q2) / 2 if double else q1, left_taken


def bias_study(episodes=300, runs=200, alpha=0.1, eps=0.1, n_b=10,
               checkpoints=(10, 50, 100, 300)):
    """How often each learner walks into the room that pays -0.1 on average."""
    world = bias_world(n_b=n_b)
    rows = []
    for name, double in (('Q-learning', False), ('double Q-learning', True)):
        hist = np.zeros(episodes)
        qs = []
        for r in range(runs):
            q, left = double_q_train(world, episodes, alpha, eps, seed=700 + r,
                                     double=double)
            hist += np.array(left)
            qs.append(q[0, 1])
        hist /= runs
        row = {'learner': name,
               'Q(A, left) at the end': round(float(np.mean(qs)), 4),
               'true value': world.true_left_value}
        for k in checkpoints:
            row['left@%d' % k] = round(float(hist[k - 1]), 3)
        rows.append(row)
    rows.append({'learner': 'eps-greedy floor', 'Q(A, left) at the end': None,
                 'true value': None,
                 **{'left@%d' % k: round(eps / 2, 3) for k in checkpoints}})
    return rows


def bias_curves(episodes=300, runs=200, alpha=0.1, eps=0.1, n_b=10):
    """The same two learners, every episode, for the figure."""
    world = bias_world(n_b=n_b)
    out = {}
    for name, double in (('Q-learning', False), ('double Q-learning', True)):
        hist = np.zeros(episodes)
        for r in range(runs):
            _, left = double_q_train(world, episodes, alpha, eps, seed=700 + r,
                                     double=double)
            hist += np.array(left)
        out[name] = [(i + 1, round(float(v / runs), 4)) for i, v in enumerate(hist)]
    return out


# --------------------------------------------------------------------------- #
# 3. back to Day 73's grid: does sampled control find the solved answer?       #
# --------------------------------------------------------------------------- #
GRID_ROWS, GRID_COLS = 3, 4
GRID_WALLS = [(1, 1)]
GRID_GOAL, GRID_TRAP, GRID_START = (0, 3), (1, 3), (2, 0)
GRID_SLIP, GRID_STEP_COST = 0.2, -0.04

GRID_S = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)
          if (r, c) not in GRID_WALLS]
GRID_ID = {s: i for i, s in enumerate(GRID_S)}
GRID_TERM = {GRID_ID[GRID_GOAL], GRID_ID[GRID_TRAP]}


def grid_move(s, a):
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    if 0 <= r < GRID_ROWS and 0 <= c < GRID_COLS and (r, c) not in GRID_WALLS:
        return (r, c)
    return s


def grid_transition(s, a, slip=GRID_SLIP):
    out = {}
    for b, p in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
        nxt = grid_move(s, b)
        out[nxt] = out.get(nxt, 0.0) + p
    return list(out.items())


def grid_reward(nxt, step_cost=GRID_STEP_COST):
    if nxt == GRID_GOAL:
        return 1.0
    if nxt == GRID_TRAP:
        return -1.0
    return step_cost


def grid_model(slip=GRID_SLIP, step_cost=GRID_STEP_COST):
    n = len(GRID_S)
    P, R = np.zeros((n, 4, n)), np.zeros((n, 4))
    for s in GRID_S:
        i = GRID_ID[s]
        if i in GRID_TERM:
            continue
        for a in range(4):
            for nxt, p in grid_transition(s, a, slip):
                R[i, a] += p * grid_reward(nxt, step_cost)
                if GRID_ID[nxt] not in GRID_TERM:
                    P[i, a, GRID_ID[nxt]] += p
    return P, R


def grid_optimal(gamma=1.0, tol=1e-13):
    """Day 73's answer, recomputed here so the comparison is self-contained."""
    P, R = grid_model()
    V = np.zeros(len(GRID_S))
    for _ in range(20_000):
        Q = R + gamma * P @ V
        new = Q.max(axis=1)
        if np.abs(new - V).max() < tol:
            V = new
            break
        V = new
    return R + gamma * P @ V, V


def grid_world():
    """The same grid as a sampler, with no model handed to the learner."""
    def step(s, a, rng):
        outs = grid_transition(GRID_S[s], a)
        cum = np.cumsum([p for _, p in outs])
        nxt = outs[int(np.searchsorted(cum, rng.random()))][0]
        j = GRID_ID[nxt]
        return j, grid_reward(nxt), j in GRID_TERM

    w = World('grid', len(GRID_S), 4, step, GRID_ID[GRID_START], GRID_TERM,
              shape=(GRID_ROWS, GRID_COLS))
    return w


def grid_study(budgets=(100, 500, 2_000, 10_000), runs=10, eps=0.2,
               rules=(('constant 0.10', 0.10, 0.0), ('1 / n^0.7', 1.0, 0.7))):
    """How much acting it takes to recover an answer Day 73 solved for.

    Two step-size rules, because Day 74 measured that a constant step leaves a
    floor.  Here the decaying rule is ahead on policy agreement early and the
    two are level later; the value-error column does not separate them at this
    budget, and the table says so rather than pretending otherwise.
    """
    world = grid_world()
    q_star, v_star = grid_optimal()
    live = [i for i in range(len(GRID_S)) if i not in GRID_TERM]
    pi_star = q_star.argmax(axis=1)
    rows = []
    for n in budgets:
        row = {'episodes': n}
        for name, a, d in rules:
            agree, gap = [], []
            for r in range(runs):
                q, _ = train(world, 'q', n, a, eps, seed=900 + r, decay=d)
                agree.append(np.mean([q[i].argmax() == pi_star[i] for i in live]))
                gap.append(np.abs(q[live].max(axis=1) - v_star[live]).max())
            row[name + ': policy'] = '%.0f%%' % (100 * float(np.mean(agree)))
            row[name + ': worst V error'] = round(float(np.mean(gap)), 3)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# assertions                                                                   #
# --------------------------------------------------------------------------- #
def check():
    """Identities first, then the convergences the theory promises."""
    world = cliff_world()

    # eps-greedy really is eps-greedy, in both branches
    rng = np.random.default_rng(0)
    q = np.zeros((2, 4))
    q[0] = [0.0, 1.0, 0.0, 0.0]
    assert set(eps_greedy(q, 0, 0.0, rng) for _ in range(200)) == {1}
    picks = np.array([eps_greedy(q, 0, 0.5, rng) for _ in range(20_000)])
    share = np.bincount(picks, minlength=4) / len(picks)
    assert abs(share[1] - (0.5 + 0.5 / 4)) < 0.02, share      # best: eps/4 + 1-eps
    for a in (0, 2, 3):
        assert abs(share[a] - 0.5 / 4) < 0.02, share
    p = policy_probs(q, 0, 0.2, 4)
    assert abs(p.sum() - 1.0) < 1e-12 and abs(p[1] - (0.8 + 0.05)) < 1e-12

    # with eps = 0 the expectation is the max, so expected SARSA *is* Q-learning
    # the two targets are the same number here; float addition orders them
    # differently, so the bound is a tolerance rather than exact equality
    eq = expected_sarsa_check(episodes=120, runs=3)
    assert eq['largest_difference_at_eps_0'] < 1e-12
    assert eq['largest_difference_at_eps_0.1'] > 1.0

    # a terminal state has no future: the backup must not read its row
    qt = np.zeros((3, 2))
    qt[2] = [99.0, 99.0]
    assert backup('q', qt, 2, None, -1.0, True, 0.1, 2) == -1.0
    assert backup('sarsa', qt, 2, 0, -1.0, True, 0.1, 2) == -1.0

    # Q-learning finds the optimal cliff path; SARSA finds a longer, safer one
    qq = train(world, 'q', 500, 0.5, 0.1, seed=1)[0]
    qs = train(world, 'sarsa', 500, 0.5, 0.1, seed=1)[0]
    assert evaluate(world, qq, episodes=5)['mean_steps'] == 13
    # longer, but still finishing - a stuck policy would report the step cap
    sarsa_steps = evaluate(world, qs, episodes=5, max_steps=400)['mean_steps']
    assert 13 < sarsa_steps < 60, sarsa_steps

    # the sampled answer on Day 73's grid is Day 73's answer
    q_star, v_star = grid_optimal()
    assert abs(v_star[GRID_ID[GRID_START]] - 0.7453) < 5e-5
    live = [i for i in range(len(GRID_S)) if i not in GRID_TERM]
    agree, worst = [], []
    for seed in range(4):                      # one seed is luck, four is a claim
        gq = train(grid_world(), 'q', 10_000, 1.0, 0.2, seed=seed, decay=0.7)[0]
        agree.append(np.mean([gq[i].argmax() == q_star[i].argmax() for i in live]))
        worst.append(np.abs(gq[live].max(axis=1) - v_star[live]).max())
    # measured over 10 seeds: mean agreement 0.889, mean worst error 0.088
    assert np.mean(agree) > 0.85, agree
    assert np.mean(worst) < 0.15, worst

    # double Q-learning does not fix the bias by refusing to explore
    rows = bias_study(episodes=60, runs=40, checkpoints=(10, 50))
    assert rows[0]['left@10'] > rows[1]['left@10']        # single is worse early
    assert rows[1]['left@10'] > 0.05                      # but still above the floor


def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72 + '\n')


def table(rs, cols, title=None):
    if title:
        print('  ' + title)
    widths = [max(len(str(c)), max(len(str(r.get(c, ''))) for r in rs)) + 2
              for c in cols]
    print('    ' + ''.join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rs:
        print('    ' + ''.join(str(r.get(c, '')).rjust(w)
                               for c, w in zip(cols, widths)))
    print()


def show_cliff(q, title):
    world = cliff_world()
    print('  ' + title)
    pol = greedy_policy(q)
    path = set(path_of(world, q))
    for r in range(CLIFF_ROWS):
        line = ''
        for c in range(CLIFF_COLS):
            s = r * CLIFF_COLS + c
            if s in world.cliff:
                line += ' X'
            elif s == world.goal:
                line += ' G'
            else:
                line += ('*' if s in path else ' ') + ARROWS[pol[s]]
        print('    ' + line)
    print()


def main():
    print(__doc__.strip().split('\n')[0])
    t0 = time.perf_counter()
    world = cliff_world()

    # --------------------------------------------------------------- 1
    head(1, 'Control: the policy is now the thing being learned')
    print('  Day 74 scored a fixed policy.  Here the policy is whatever the')
    print('  table currently says, so the data depends on the answer and the')
    print('  answer depends on the data.  Two consequences straight away:\n')
    print('  * the table is Q(s, a), not V(s) - without a model you cannot ask')
    print('    "which action leads to the best next state", so the value of each')
    print('    action is stored separately and acting is an argmax over a row;')
    print('  * the agent must sometimes do something other than the best known')
    print('    action, or it never finds out what the others are worth.\n')
    print('  The cliff: %dx%d, start bottom-left, goal bottom-right, and the %d'
          % (CLIFF_ROWS, CLIFF_COLS, len(world.cliff)))
    print('  squares between them cost %d and put you back at the start.  Every'
          % -100)
    print('  other step costs -1, so the shortest route runs along the edge.\n')

    # --------------------------------------------------------------- 2
    head(2, 'One line apart, and a different answer each')
    qq = train(world, 'q', 500, 0.5, 0.1, seed=1)[0]
    qs = train(world, 'sarsa', 500, 0.5, 0.1, seed=1)[0]
    show_cliff(qq, 'Q-learning: the greedy policy after 500 episodes')
    show_cliff(qs, 'SARSA: the greedy policy after 500 episodes')
    rows = cliff_study(runs=30)
    table(rows, ['rule', 'online return while learning',
                 'greedy runs that reach the goal', 'their return',
                 'their steps'],
          title='cliff, 500 episodes, alpha 0.5, eps 0.1, mean of 30 runs')
    print('  Q-learning learns the best route (%s steps) while collecting %s'
          % (rows[1]['their steps'], rows[1]['online return while learning']))
    print('  per episode as it learns; SARSA collects %s but walks a longer'
          % rows[0]['online return while learning'])
    reach = rows[0]['greedy runs that reach the goal'].split(' of ')
    print('  way round - and in %d of its %s runs the greedy readout does not'
          % (int(reach[1]) - int(reach[0]), reach[1]))
    print('  reach the goal at all, which is section 4.  Both are right about')
    print('  different questions:')
    print('  Q-learning is pricing the greedy policy, SARSA is pricing the')
    print('  policy it is actually running - exploration included.  While eps')
    print('  is switched on, "the policy it is actually running" sometimes')
    print('  steps off the cliff, and SARSA has priced that in.\n')

    # --------------------------------------------------------------- 3
    head(3, 'Expected SARSA, and what eps is really doing')
    eq = expected_sarsa_check()
    print('  Expected SARSA replaces the sampled next action with the average')
    print('  over the policy, which removes one source of noise.  With eps = 0')
    print('  the average *is* the max, so it becomes Q-learning exactly:')
    print('  largest difference between the two tables after %d episodes is %s;'
          % (eq['episodes'], eq['largest_difference_at_eps_0']))
    print('  with eps = 0.1 the same comparison is %s.\n'
          % eq['largest_difference_at_eps_0.1'])
    table(eps_study(runs=12), ['eps', 'sarsa online', 'sarsa greedy reaches',
                               'sarsa greedy steps', 'q online',
                               'q greedy reaches', 'q greedy steps'],
          title='cliff, 500 episodes: turn the exploration down')
    print('  Q-learning\'s greedy policy is the %s-step path at every eps - that'
          % 13)
    print('  is what off-policy means: it prices the greedy policy no matter')
    print('  how it behaves.  SARSA\'s prices whatever it is running, so as eps')
    print('  falls the two converge; at large eps its greedy readout is mostly')
    print('  unusable, which is the next section.\n')
    total, states = reachable_pairs()
    table(coverage_study(runs=12), ['eps', 'Q starts at',
                                    'reachable pairs tried', 'greedy return'],
          title='but eps is not the only thing that explores')
    print('  Only %d of the %d cells of the table can ever be updated: the'
          % (total, CLIFF_ROWS * CLIFF_COLS * 4))
    print('  cliff squares are never occupied and the goal is terminal, which')
    print('  leaves %d reachable states.  Every reward is negative, so the first'
          % states)
    print('  backup of any action is about q0 - 1, below whatever the table')
    print('  started at: an action that has been tried looks worse than one')
    print('  that has not, for *any* constant initialisation - which is why the')
    print('  -200 row explores too.  Greedy behaviour on such a table is')
    print('  exploration, so the eps = 0 row above says something about the')
    print('  initialisation rather than about eps-greedy.\n')

    # --------------------------------------------------------------- 4
    head(4, 'Turning the exploration off is a change of policy')
    table(deploy_study(runs=30), ['rule', 'deployed with eps',
                                  'runs that reach the goal', 'steps when they do'],
          title='train with eps = 0.1, then deploy with this eps instead')
    st = stuck_study()
    print('  SARSA priced the eps-greedy policy.  Nothing in its update ever')
    print('  asked whether the *greedy* policy read off that table works, and')
    print('  in %d of %d runs it does not.  Walking each failing policy until a'
          % (st['failures'], st['runs']))
    print('  square repeats: every one of them gets stuck on a single square')
    print('  whose best action walks into the edge of the grid and stays there')
    print('  (all self-loops: %s; squares %s).' % (st['all_self_loops'],
                                                   st['stuck_squares'][:4]))
    print('  Seed %d, stuck at %s:\n' % (st['example']['seed'],
                                         st['example']['stuck']))
    for line in st['example']['policy']:
        print('      ' + line)
    print('\n      %s   (the four actions: %s)\n'
          % (st['example']['q_row'], ', '.join(ANAMES)))
    print('  Keep exploring at deployment and the same table is fine - eps pops')
    print('  the agent out of the dead end.  The policy that was learned works')
    print('  only with the exploration it was learned under.\n')

    # --------------------------------------------------------------- 5
    head(5, 'The maximum of noisy estimates is not the estimate of the maximum')
    print('  Two states.  From A, "right" ends the episode with 0; "left" goes')
    print('  to B, where every action ends the episode with a reward drawn from')
    print('  N(-0.1, 1).  Going left is worth -0.1, so "right" is correct.\n')
    rows = bias_study()
    table(rows, ['learner', 'left@10', 'left@50', 'left@100', 'left@300',
                 'Q(A, left) at the end'],
          title='share of episodes that take the wrong action, 200 runs')
    print('  With 10 noisy actions in B, the best of them looks good by')
    print('  accident, and `max` believes it.  At episode 10 Q-learning takes')
    print('  the wrong action %.1f%% of the time against double Q-learning\'s'
          % (100 * rows[0]['left@10']))
    print('  %.1f%%.  By episode 300 double Q-learning is at %.1f%%, close to'
          % (100 * rows[1]['left@10'], 100 * rows[1]['left@300']))
    print('  the %.0f%% floor that eps-greedy itself creates, while plain'
          % (100 * rows[2]['left@300']))
    print('  Q-learning is still at %.1f%%.'
          % (100 * rows[0]['left@300']))
    print('  Double Q-learning keeps two tables and lets one pick the')
    print('  action while the other says what it is worth, so the noise that')
    print('  made an action look best does not also get to set its value.')
    print('  Both end with Q(A, left) near %.3f and %.3f against a true %.1f -'
          % (rows[0]['Q(A, left) at the end'], rows[1]['Q(A, left) at the end'],
             rows[0]['true value']))
    print('  so the bias')
    print('  is in *which action gets taken*, long before the numbers settle.\n')

    # --------------------------------------------------------------- 6
    head(6, "Back to Day 73's grid: does acting recover what solving found?")
    table(grid_study(), ['episodes', 'constant 0.10: policy',
                                'constant 0.10: worst V error',
                                '1 / n^0.7: policy', '1 / n^0.7: worst V error'],
          title='Q-learning on the slippery grid, against the exact answer')
    q_star, v_star = grid_optimal()
    print('  Day 73 reached V(start) = %.4f either in 46 value-iteration'
          % v_star[GRID_ID[GRID_START]])
    print('  sweeps or in five exact solves, with the rules in hand.  Here the')
    print('  same answer is being rebuilt from episodes, and it takes thousands')
    print('  of them.  The decaying step size is ahead on policy agreement')
    print('  early and the two rules are level by the end; the worst-value-error')
    print('  column does not separate them at this budget.\n')

    # --------------------------------------------------------------- 7
    head(7, 'Four ways this goes wrong quietly')
    print('  1. Deploying greedy what you learned on-policy.  SARSA\'s table')
    print('     is the value of the exploring policy; the greedy version of it')
    print('     can contain a square that never leaves.\n')
    print('  2. Trusting a max over estimates.  The bias in section 5 is not a')
    print('     bug in the code - `max` is doing exactly what it says, on')
    print('     numbers that are each a little wrong in a random direction.\n')
    print('  3. Reading eps as the whole exploration story.  The table\'s')
    print('     starting value is the other half, and on a task with negative')
    print('     rewards an all-zero table is an exploration bonus.\n')
    print('  4. Bootstrapping off a terminal state.  It has no future, so its')
    print('     row must not be read; if you forget, every episode that ends')
    print('     inherits whatever the table was initialised to.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Where this sits')
    print("""    the loop            act with the table, update the table from what
                        happened, repeat.  Evaluation and improvement are
                        no longer separate phases - which is why this is
                        called generalised policy iteration.

    what carries over   Q-learning with a network in place of the table is
                        DQN; the max that causes the bias in section 5 is
                        what Double DQN splits apart; SARSA and expected
                        SARSA are the on-policy side that the
                        policy-gradient methods belong to.

    what is still here  exploration.  Nothing in these three updates says
                        how to explore - eps-greedy is a placeholder, and
                        Day 72's bandit algorithms are the alternatives.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
