"""Day 74 - Monte Carlo and temporal-difference learning.

Day 73 had the rules written down, so the value of a policy was a linear solve.
Today the table is taken away: all that is left is experience - episodes sampled
from the same grid - and the question is how to turn that into the same numbers.

Two answers, one line apart:

    Monte Carlo   V(s) <- V(s) + alpha * (       G_t        - V(s))
    TD(0)         V(s) <- V(s) + alpha * ( r + gamma V(s')  - V(s))

Monte Carlo waits for the episode to end and uses what actually happened.  TD
uses one real reward and then its own estimate of the rest.  Everything measured
here follows from that: the Monte Carlo target is unbiased and noisy, the TD
target is biased and quiet, and the useful algorithms sit between them (n-step,
TD(lambda)).

The policy being evaluated is fixed and the model is still known to *us* - never
to the learner - so every estimate can be scored against the exact answer rather
than against another estimate.

Two worlds, because they answer different questions:

    grid   Day 73's slippery 3x4 grid.  Episodes are short - 5.25 steps from a
           random start, solved rather than sampled.
    walk   the 19-state random walk.  Episodes are long - exactly 70 steps on
           average - which is what gives n-step and lambda room to matter.

    python td_learning.py
"""

import time

import numpy as np

GAMMA = 1.0

# --------------------------------------------------------------------------- #
# world 1: the slippery grid from Day 73                                       #
# --------------------------------------------------------------------------- #
ROWS, COLS = 3, 4
WALLS = [(1, 1)]
GOAL, TRAP = (0, 3), (1, 3)
TERMINAL = {GOAL, TRAP}
START = (2, 0)

SLIP = 0.2            # 80% intended, 10% to each side
STEP_COST = -0.04
GOAL_REWARD, TRAP_REWARD = 1.0, -1.0

S = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS]
SID = {s: i for i, s in enumerate(S)}
N = len(S)

ANAMES = ['up', 'right', 'down', 'left']
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ['^', '>', 'v', '<']

# Day 73's optimal policy, written as a picture.  `#` is the wall, `G` and `T`
# are the two terminal squares.
PI_GRID = ['>>>G',
           '^#^T',
           '^<<<']


def move(s, a):
    """Where the agent ends up if the floor cooperates (walls and edges hold)."""
    r, c = s[0] + MOVES[a][0], s[1] + MOVES[a][1]
    if 0 <= r < ROWS and 0 <= c < COLS and (r, c) not in WALLS:
        return (r, c)
    return s


def transition(s, a, slip=SLIP):
    """The floor is slippery: `slip` of the time you go sideways instead."""
    out = {}
    for b, p in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
        nxt = move(s, b)
        out[nxt] = out.get(nxt, 0.0) + p
    return list(out.items())


def reward(nxt, step_cost=STEP_COST):
    """Paid on arrival: the square you land on decides what the step was worth."""
    if nxt == GOAL:
        return GOAL_REWARD
    if nxt == TRAP:
        return TRAP_REWARD
    return step_cost


def policy_array(grid=PI_GRID):
    """Turn the picture into one action per square."""
    pi = np.zeros(N, dtype=int)
    for r, row in enumerate(grid):
        for c, ch in enumerate(row):
            if ch in ARROWS:
                pi[SID[(r, c)]] = ARROWS.index(ch)
    return pi


PI = policy_array()


def model(slip=SLIP, step_cost=STEP_COST):
    """`P[s, a, s']` and `R[s, a]` - known to us, never to the learner."""
    P = np.zeros((N, 4, N))
    R = np.zeros((N, 4))
    for s in S:
        i = SID[s]
        if s in TERMINAL:
            continue
        for a in range(4):
            for nxt, p in transition(s, a, slip):
                R[i, a] += p * reward(nxt, step_cost)
                if nxt not in TERMINAL:
                    P[i, a, SID[nxt]] += p
    return P, R


def exact_values(pi=None, gamma=GAMMA, slip=SLIP, step_cost=STEP_COST):
    """V_pi by the Day 73 linear solve - the ruler everything is measured against."""
    pi = PI if pi is None else pi
    P, R = model(slip, step_cost)
    rows = np.arange(N)
    A = np.eye(N) - gamma * P[rows, pi]
    return np.linalg.solve(A, R[rows, pi])


# --------------------------------------------------------------------------- #
# both worlds behind one sampler                                               #
# --------------------------------------------------------------------------- #
class World:
    """What the learner is allowed to touch: `reset`-ish starts and sampled steps.

    The transition table lives in here, but nothing in the learning code ever
    reads it - the only way out is `episode()`, which returns what happened.
    `V` is the exact answer, kept for scoring, never for learning.
    """

    def __init__(self, name, nxt, cum, rew, terminal, live, V, start=None):
        self.name = name
        self.nxt, self.cum, self.rew = nxt, cum, rew
        self.terminal, self.live = terminal, live
        self.V = V
        self.n = len(V)
        self.start = start

    def episode(self, rng, start=None, max_steps=10_000):
        """One run: the states visited, the rewards collected, where each step led.

        `truncated` is True when the run hit `max_steps` instead of a terminal
        square - Day 71's second boolean, back again and about to matter.
        """
        s = int(rng.choice(self.live)) if start is None else int(start)
        states, rewards, nexts = [], [], []
        for _ in range(max_steps):
            k = int(np.searchsorted(self.cum[s], rng.random()))
            s2, r = int(self.nxt[s][k]), float(self.rew[s][k])
            states.append(s)
            rewards.append(r)
            nexts.append(s2)
            s = s2
            if s in self.terminal:
                return np.array(states), np.array(rewards), np.array(nexts), False
        return np.array(states), np.array(rewards), np.array(nexts), True

    def matrix(self):
        """The transition matrix the sampler is drawing from (for us, not the learner)."""
        P = np.zeros((self.n, self.n))
        for i in range(self.n):
            if i in self.terminal:
                continue
            probs = np.diff(np.concatenate(([0.0], self.cum[i])))
            for j, p in zip(self.nxt[i], probs):
                P[i, j] += p
        return P

    def mean_episode_length(self):
        """Expected steps to absorption from a uniform random start, solved exactly."""
        P = self.matrix()[np.ix_(self.live, self.live)]
        steps = np.linalg.solve(np.eye(len(self.live)) - P, np.ones(len(self.live)))
        return float(steps.mean())

    def rms(self, V, truth=None):
        """Root-mean-square error over the squares that are actually states."""
        truth = self.V if truth is None else truth
        d = V[self.live] - truth[self.live]
        return float(np.sqrt(np.mean(d * d)))


def grid_world(slip=SLIP, step_cost=STEP_COST, pi=None, gamma=GAMMA):
    """Day 73's grid under a fixed policy, flattened into sampling tables."""
    pi = PI if pi is None else pi
    nxt, cum, rew = [None] * N, [None] * N, [None] * N
    for s in S:
        i = SID[s]
        outs = transition(s, int(pi[i]), slip)
        nxt[i] = np.array([SID[o] for o, _ in outs], dtype=int)
        cum[i] = np.cumsum([p for _, p in outs])
        rew[i] = np.array([reward(o, step_cost) for o, _ in outs])
    terminal = {SID[s] for s in TERMINAL}
    live = [i for i in range(N) if i not in terminal]
    V = exact_values(pi, gamma, slip, step_cost)
    return World('grid', nxt, cum, rew, terminal, live, V, start=SID[START])


def walk_world(n_states=19):
    """The 19-state random walk: a corridor, a coin flip, -1 at one end, +1 at the other.

    The textbook example for n-step and lambda, and it is here for one reason:
    its episodes are long, so "how far ahead do you look" is a real question.
    Values are exactly linear from -1 to +1, which makes the ruler free.
    """
    n = n_states + 2                       # two terminal squares at the ends
    left, right = 0, n - 1
    nxt, cum, rew = [None] * n, [None] * n, [None] * n
    for i in range(n):
        lo, hi = i - 1, i + 1
        nxt[i] = np.array([max(lo, 0), min(hi, n - 1)], dtype=int)
        cum[i] = np.array([0.5, 1.0])
        rew[i] = np.array([-1.0 if lo == left else 0.0,
                           1.0 if hi == right else 0.0])
    V = np.zeros(n)
    for i in range(1, n - 1):
        V[i] = -1.0 + 2.0 * i / (n_states + 1)
    live = list(range(1, n - 1))
    return World('walk', nxt, cum, rew, {left, right}, live, V,
                 start=(n_states + 1) // 2)


GRID = grid_world()
WALK = walk_world()


def example_episode(seed=4, length=5, world=None):
    """The short episode used by the figure, the notebook and the demo.

    Episodes from the start square run from one step to dozens; this takes the
    first one of a given length so the same picture can be drawn everywhere.
    The filter is on the length only, never on the rewards.
    """
    world = GRID if world is None else world
    rng = np.random.default_rng(seed)
    while True:
        out = world.episode(rng, start=world.start)
        if len(out[0]) == length:
            return out


def returns_from(rewards, gamma=GAMMA):
    """G_t for every t, in one pass from the back."""
    G = np.empty(len(rewards))
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


# --------------------------------------------------------------------------- #
# 1. the two estimators                                                        #
# --------------------------------------------------------------------------- #
def step_size(alpha, decay, count):
    """The one knob both methods share: how much of the target to believe.

    `decay=0` is a constant step (an exponential recency-weighted average),
    `alpha=1, decay=1` is the plain running average 1/n, and in between is the
    Robbins-Monro middle ground that section 2 measures.
    """
    return alpha if decay == 0.0 else alpha / (count ** decay)


def mc_prediction(episodes, world=GRID, seed=0, first_visit=True, alpha=1.0,
                  decay=1.0, gamma=GAMMA, track=None, max_steps=10_000):
    """Average the returns that actually happened.

    The default is the plain running average over returns, which is the
    unbiased estimator; a constant step turns it into a recency-weighted one.
    """
    rng = np.random.default_rng(seed)
    V = np.zeros(world.n)
    count = np.zeros(world.n)
    curve = []
    for k in range(1, episodes + 1):
        states, rewards, _, _ = world.episode(rng, max_steps=max_steps)
        G = returns_from(rewards, gamma)
        seen = set()
        for t, s in enumerate(states):
            if first_visit:
                if s in seen:
                    continue
                seen.add(s)
            count[s] += 1
            V[s] += step_size(alpha, decay, count[s]) * (G[t] - V[s])
        if track and k % track == 0:
            curve.append((k, world.rms(V)))
    return V, curve


def td_prediction(episodes, world=GRID, seed=0, alpha=0.1, decay=0.0, n=1,
                  gamma=GAMMA, track=None, max_steps=10_000,
                  bootstrap_on_truncation=True, truth=None):
    """Update from one step of reality plus the current guess about the rest.

    `n` is how many real rewards to use before falling back on `V`: n=1 is
    TD(0), n beyond the episode length is Monte Carlo, and in between is
    section 3.
    """
    rng = np.random.default_rng(seed)
    V = np.zeros(world.n)
    count = np.zeros(world.n)
    curve = []
    for k in range(1, episodes + 1):
        states, rewards, nexts, truncated = world.episode(rng, max_steps=max_steps)
        T_ = len(states)
        for t in range(T_):
            end = min(t + n, T_)
            G = 0.0
            for j in range(end - 1, t - 1, -1):
                G = rewards[j] + gamma * G
            tail = nexts[end - 1]
            bootstrapped = (end < T_) or (truncated and bootstrap_on_truncation)
            if bootstrapped and tail not in world.terminal:
                G += (gamma ** (end - t)) * V[tail]
            s = states[t]
            count[s] += 1
            V[s] += step_size(alpha, decay, count[s]) * (G - V[s])
        if track and k % track == 0:
            curve.append((k, world.rms(V, truth)))
    return V, curve


def learning_curves(world=GRID, episodes=400, runs=30, alpha=0.1, track=20):
    """How fast each one gets close, averaged over independent runs."""
    jobs = [('MC, running average', 'mc', 1.0, 1.0),
            ('MC, constant %.2f' % alpha, 'mc', alpha, 0.0),
            ('TD(0), running average', 'td', 1.0, 1.0),
            ('TD(0), constant %.2f' % alpha, 'td', alpha, 0.0)]
    out = {}
    for name, kind, a, d in jobs:
        acc, xs = None, None
        for r in range(runs):
            fn = mc_prediction if kind == 'mc' else td_prediction
            _, c = fn(episodes, world, seed=2000 + r, alpha=a, decay=d, track=track)
            arr = np.array([e[1] for e in c])
            acc = arr if acc is None else acc + arr
            xs = [e[0] for e in c]
        out[name] = list(zip(xs, (acc / runs).tolist()))
    return out


def step_rule_study(world=GRID, episodes=400, runs=30, rules=None):
    """The same two methods under the same step-size rules.

    "Which one learns faster" is not a property of the update rule on its own,
    it is a property of the pair (update rule, step size) - and which step sizes
    are available to you is decided by whether the target sits still.
    """
    rules = rules or [('constant 0.02', 0.02, 0.0), ('constant 0.05', 0.05, 0.0),
                      ('constant 0.10', 0.10, 0.0), ('constant 0.20', 0.20, 0.0),
                      ('constant 0.30', 0.30, 0.0), ('1 / n', 1.0, 1.0),
                      ('1 / n^0.7', 1.0, 0.7)]
    rows = []
    for name, a, d in rules:
        mc = float(np.mean([world.rms(mc_prediction(episodes, world, seed=2000 + r,
                                                    alpha=a, decay=d)[0])
                            for r in range(runs)]))
        td = float(np.mean([world.rms(td_prediction(episodes, world, seed=2000 + r,
                                                    alpha=a, decay=d)[0])
                            for r in range(runs)]))
        rows.append({'step rule': name, 'mc_rms': round(mc, 4), 'td_rms': round(td, 4),
                     'winner': 'MC' if mc < td else 'TD'})
    return rows


def visit_study(world=GRID, episodes=200, runs=200):
    """First-visit and every-visit disagree about how to count a revisited square."""
    rows = []
    for name, fv in (('first-visit', True), ('every-visit', False)):
        est = np.array([mc_prediction(episodes, world, seed=5000 + r, first_visit=fv)[0]
                        for r in range(runs)])
        mean = est.mean(axis=0)
        i = world.start
        rows.append({'estimator': name,
                     'mean_V_start': round(float(mean[i]), 4),
                     'bias_at_start': round(float(mean[i] - world.V[i]), 4),
                     'rms_of_the_average': round(world.rms(mean), 4),
                     'mean_rms_per_run': round(float(np.mean([world.rms(e) for e in est])), 4)})
    return rows


# --------------------------------------------------------------------------- #
# 2. what the difference actually is: bias and variance                        #
# --------------------------------------------------------------------------- #
def target_spread(world=GRID, samples=4000, seed=7, state=None):
    """The noise in one update, measured on the targets themselves.

    Both methods are asked for their update target from the same square, and the
    TD target is given the *exact* V to bootstrap from, so the only thing being
    compared is how much each target jumps around from one episode to the next.
    """
    state = world.start if state is None else state
    rng = np.random.default_rng(seed)
    mc, td = [], []
    for _ in range(samples):
        states, rewards, nexts, _ = world.episode(rng, start=state)
        mc.append(returns_from(rewards)[0])
        tail = nexts[0]
        td.append(rewards[0] + (0.0 if tail in world.terminal else GAMMA * world.V[tail]))
    mc, td = np.array(mc), np.array(td)
    return {'world': world.name, 'samples': samples,
            'mc_target_mean': round(float(mc.mean()), 4),
            'mc_target_std': round(float(mc.std()), 4),
            'td_target_mean': round(float(td.mean()), 4),
            'td_target_std': round(float(td.std()), 4),
            'std_ratio': round(float(mc.std() / td.std()), 2),
            'true_value': round(float(world.V[state]), 4)}


def bias_variance(world=GRID, episodes=200, runs=400, alpha=0.05, state=None):
    """Run the whole thing many times and take the estimate apart.

    MSE = bias^2 + variance is an identity, not a measurement - it is checked
    here only so the two columns can be trusted to add up.
    """
    state = world.start if state is None else state
    i = state
    jobs = [('Monte Carlo (running average)', dict(kind='mc', alpha=1.0, decay=1.0)),
            ('Monte Carlo (constant %.2f)' % alpha, dict(kind='mc', alpha=alpha, decay=0.0)),
            ('TD(0) (constant %.2f)' % alpha, dict(kind='td', alpha=alpha, decay=0.0))]
    rows = []
    for name, cfg in jobs:
        fn = mc_prediction if cfg['kind'] == 'mc' else td_prediction
        est = np.array([fn(episodes, world, seed=9000 + r,
                           alpha=cfg['alpha'], decay=cfg['decay'])[0][i]
                        for r in range(runs)])
        bias = float(est.mean() - world.V[i])
        var = float(est.var())
        mse = float(np.mean((est - world.V[i]) ** 2))
        rows.append({'method': name, 'mean': round(float(est.mean()), 4),
                     'bias': round(bias, 4), 'variance': round(var, 5),
                     'mse': round(mse, 5), 'bias2_plus_variance': round(bias * bias + var, 5),
                     'identity_error': abs(mse - (bias * bias + var))})
    return rows


# --------------------------------------------------------------------------- #
# 3. everything in between: n-step                                             #
# --------------------------------------------------------------------------- #
def nstep_study(world=WALK, episodes=100, runs=20, ns=(1, 2, 4, 8, 16, 32, 64),
                alphas=(0.02, 0.05, 0.1, 0.2, 0.4, 0.8)):
    """How many real rewards to use before falling back on the guess.

    Each n is given its own best step size, because otherwise the table is
    measuring the step size instead of n: a longer backup carries more reward
    noise, so it wants a smaller alpha.  `sem` is the standard error of the
    winning cell over the runs - neighbouring columns here are not separated by
    much more than that.
    """
    rows = []
    for n in list(ns) + ['whole episode']:
        best = None
        for a in alphas:
            if n == 'whole episode':
                # the same estimator as every other row (every-visit, constant
                # step), so this column really is n -> infinity rather than a
                # different method wearing the same label
                errs = [world.rms(mc_prediction(episodes, world, seed=3000 + r,
                                                alpha=a, decay=0.0,
                                                first_visit=False)[0])
                        for r in range(runs)]
            else:
                errs = [world.rms(td_prediction(episodes, world, seed=3000 + r,
                                                alpha=a, n=n)[0]) for r in range(runs)]
            e = float(np.mean(errs))
            if best is None or e < best[0]:
                best = (e, a, float(np.std(errs) / np.sqrt(len(errs))))
        rows.append({'n': n, 'best_alpha': best[1], 'rms': round(best[0], 4),
                     'sem': round(best[2], 4)})
    return rows


# --------------------------------------------------------------------------- #
# 4. TD(lambda): every n-step return at once                                   #
# --------------------------------------------------------------------------- #
def lambda_return(rewards, nexts, V, world, lam, gamma=GAMMA, truncated=False):
    """The forward view: G_t^lambda for every t, computed backwards in one pass.

    G_t^lambda = (1-lambda) * sum_n lambda^(n-1) G_t^(n), with the weight left
    over going to the full return.  The recursion below is the same number
    without the sum:  G_t = r + gamma[(1-lambda) V(s') + lambda G_(t+1)].
    """
    T_ = len(rewards)
    out = np.empty(T_)
    tail = nexts[T_ - 1]
    acc = rewards[T_ - 1] + (gamma * V[tail]
                             if (truncated and tail not in world.terminal) else 0.0)
    out[T_ - 1] = acc
    for t in range(T_ - 2, -1, -1):
        v_next = V[nexts[t]] if nexts[t] not in world.terminal else 0.0
        acc = rewards[t] + gamma * ((1 - lam) * v_next + lam * acc)
        out[t] = acc
    return out


def forward_updates(states, rewards, nexts, V, world, lam, alpha, gamma=GAMMA):
    """Offline TD(lambda), forward view: one update per visit, from G^lambda."""
    G = lambda_return(rewards, nexts, V, world, lam, gamma)
    dV = np.zeros(world.n)
    for t, s in enumerate(states):
        dV[s] += alpha * (G[t] - V[s])
    return dV


def backward_updates(states, rewards, nexts, V, world, lam, alpha, gamma=GAMMA):
    """Offline TD(lambda), backward view: one TD error, spread over the traces.

    Nobody computes G^lambda in a real implementation.  They keep an eligibility
    trace per state, bump it on every visit and decay it by gamma*lambda each
    step, so each TD error is handed backwards to whatever is still eligible.
    Held back to the end of the episode, the two views are the same numbers.
    """
    e = np.zeros(world.n)
    dV = np.zeros(world.n)
    for t, s in enumerate(states):
        tail = nexts[t]
        v_next = 0.0 if tail in world.terminal else V[tail]
        delta = rewards[t] + gamma * v_next - V[s]
        e *= gamma * lam
        e[s] += 1.0
        dV += alpha * delta * e
    return dV


def equivalence_check(world=WALK, episodes=200, lam=0.8, alpha=0.1, seed=11):
    """Forward view and backward view, same episodes, same numbers."""
    rng = np.random.default_rng(seed)
    V, _ = td_prediction(50, world, seed=3, alpha=0.1)
    worst, total = 0.0, 0.0
    for _ in range(episodes):
        states, rewards, nexts, _ = world.episode(rng)
        f = forward_updates(states, rewards, nexts, V, world, lam, alpha)
        b = backward_updates(states, rewards, nexts, V, world, lam, alpha)
        worst = max(worst, float(np.abs(f - b).max()))
        total += float(np.abs(f).sum())
    return {'world': world.name, 'episodes': episodes, 'lambda': lam, 'alpha': alpha,
            'largest_disagreement': worst, 'total_update_size': round(total, 3)}


def td_lambda(episodes, world=WALK, seed=0, lam=0.8, alpha=0.1, gamma=GAMMA,
              track=None, online=True):
    """TD(lambda) with accumulating traces, updating as it goes."""
    rng = np.random.default_rng(seed)
    V = np.zeros(world.n)
    curve = []
    for k in range(1, episodes + 1):
        states, rewards, nexts, _ = world.episode(rng)
        if online:
            e = np.zeros(world.n)
            for t, s in enumerate(states):
                tail = nexts[t]
                v_next = 0.0 if tail in world.terminal else V[tail]
                delta = rewards[t] + gamma * v_next - V[s]
                e *= gamma * lam
                e[s] += 1.0
                V += alpha * delta * e
        else:
            V = V + backward_updates(states, rewards, nexts, V, world, lam, alpha, gamma)
        if track and k % track == 0:
            curve.append((k, world.rms(V)))
    return V, curve


def lambda_study(world=WALK, episodes=100, runs=20,
                 lams=(0.0, 0.4, 0.8, 0.9, 0.95, 0.99, 1.0),
                 alphas=(0.02, 0.05, 0.1, 0.2, 0.4)):
    """One knob that is TD(0) at 0 and (nearly) Monte Carlo at 1."""
    rows = []
    for lam in lams:
        best, blew_up = None, 0
        for a in alphas:
            with np.errstate(over='ignore', invalid='ignore'):
                errs = [world.rms(td_lambda(episodes, world, seed=4000 + r,
                                            lam=lam, alpha=a)[0]) for r in range(runs)]
            if not all(np.isfinite(errs)):
                # accumulating traces plus a long episode can feed a TD error
                # back into the trace that produced it; at large lambda and
                # large alpha that loop runs away.  Report it, do not hide it.
                blew_up += 1
                continue
            e = float(np.mean(errs))
            if best is None or e < best[0]:
                best = (e, a, float(np.std(errs) / np.sqrt(len(errs))))
        rows.append({'lambda': lam, 'best_alpha': best[1], 'rms': round(best[0], 4),
                     'sem': round(best[2], 4),
                     'step sizes that diverged': '%d of %d' % (blew_up, len(alphas))})
    return rows


def trace_decay(lam=0.9, gamma=GAMMA, steps=8):
    """What one TD error is worth to the squares behind it."""
    return [round((gamma * lam) ** k, 4) for k in range(steps)]


# --------------------------------------------------------------------------- #
# 5. same data, two answers: batch Monte Carlo against batch TD                #
# --------------------------------------------------------------------------- #
AB_BATCH = [[('A', 0.0), ('B', 0.0)]] + [[('B', 1.0)] for _ in range(6)] + [[('B', 0.0)]]


def batch_answers(batch=None, alpha=0.001, sweeps=20_000, gamma=1.0):
    """Sweep the same eight episodes until neither update rule moves any more.

    Batch Monte Carlo minimises the squared error against the returns that were
    actually observed.  Batch TD solves the MDP you would build by counting the
    transitions in the data - the maximum-likelihood model - and reads its
    values off that.  With these eight episodes the two disagree about A.
    """
    batch = AB_BATCH if batch is None else batch
    names = sorted({s for ep in batch for s, _ in ep})
    idx = {s: i for i, s in enumerate(names)}
    out = {}
    for rule in ('mc', 'td'):
        V = np.zeros(len(names))
        for _ in range(sweeps):
            dV = np.zeros(len(names))
            for ep in batch:
                rewards = [r for _, r in ep]
                for t, (s, _) in enumerate(ep):
                    if rule == 'mc':
                        target = sum(gamma ** k * rewards[t + k]
                                     for k in range(len(ep) - t))
                    else:
                        nxt = ep[t + 1][0] if t + 1 < len(ep) else None
                        target = rewards[t] + (gamma * V[idx[nxt]] if nxt else 0.0)
                    dV[idx[s]] += alpha * (target - V[idx[s]])
            V = V + dV
            if np.abs(dV).max() < 1e-12:
                break
        out[rule] = {n: round(float(V[idx[n]]), 4) for n in names}
    out['episodes'] = len(batch)
    out['A_appears_in'] = sum(1 for ep in batch if any(s == 'A' for s, _ in ep))
    return out


# --------------------------------------------------------------------------- #
# 6. the step size does not go away                                            #
# --------------------------------------------------------------------------- #
def floor_study(world=GRID, episodes=4_000, runs=8,
                rules=(('constant 0.30', 0.30, 0.0), ('constant 0.10', 0.10, 0.0),
                       ('constant 0.03', 0.03, 0.0), ('1 / n^0.7', 1.0, 0.7)),
                checkpoints=(250, 1_000, 4_000), window=100):
    """A constant step size never stops moving, so the error never reaches zero.

    Each checkpoint is averaged over +/- `window` episodes as well as over the
    runs: one episode's error is noisy enough that reading a trend off three
    single episodes would be reading the noise.
    """
    rows = []
    for name, a, d in rules:
        acc = None
        for r in range(runs):
            _, c = td_prediction(episodes, world, seed=6000 + r, alpha=a, decay=d,
                                 track=1)
            arr = np.array([e[1] for e in c])
            acc = arr if acc is None else acc + arr
        acc = acc / runs
        row = {'step rule': name}
        for k in checkpoints:
            lo, hi = max(0, k - 1 - window), min(len(acc), k + window)
            row['rms@%d' % k] = round(float(acc[lo:hi].mean()), 4)
        rows.append(row)
    return rows


def nonstationary_study(phase=600, runs=12, alpha=0.1, old_cost=STEP_COST,
                        new_cost=-0.4):
    """The reason anyone uses a constant step size: the world moves.

    Same policy, same grid, but after `phase` episodes a step starts costing
    `new_cost` instead of `old_cost`.  Both columns are Monte Carlo, so this is
    only about the step size: the running average has already decided what the
    old world was worth and barely moves, while the constant step forgets at a
    fixed rate and catches up.
    """
    before = grid_world(step_cost=old_cost)
    after = grid_world(step_cost=new_cost)
    rows = []
    for name, a, d in (('constant %.2f' % alpha, alpha, 0.0), ('1 / n', 1.0, 1.0)):
        err_before, err_after = [], []
        for r in range(runs):
            rng = np.random.default_rng(7000 + r)
            V = np.zeros(before.n)
            count = np.zeros(before.n)
            for k in range(2 * phase):
                world = before if k < phase else after
                states, rewards, _, _ = world.episode(rng)
                G = returns_from(rewards)
                seen = set()
                for t, s in enumerate(states):
                    if s in seen:
                        continue
                    seen.add(s)
                    count[s] += 1
                    V[s] += step_size(a, d, count[s]) * (G[t] - V[s])
                if k == phase - 1:
                    err_before.append(before.rms(V))
            err_after.append(after.rms(V))
        rows.append({'step rule': name,
                     'rms_before_the_change': round(float(np.mean(err_before)), 4),
                     'rms_after_the_change': round(float(np.mean(err_after)), 4)})
    return rows


# --------------------------------------------------------------------------- #
# 7. two ways the episode itself breaks the method                             #
# --------------------------------------------------------------------------- #
def truncation_study(world=GRID, episodes=400, runs=30, alpha=0.1, cap=6):
    """Day 71's two booleans, now inside the update rule.

    A run cut off by a time limit has not ended - the rest of the return still
    exists.  Treating the cut-off as a terminal square throws it away, and
    because the thrown-away part is the +1 at the end, every value comes out low.
    """
    rng = np.random.default_rng(31)
    # the share of *episodes* that hit the cap, over 2,000 samples
    cut = np.mean([world.episode(rng, max_steps=cap)[3] for _ in range(2_000)])
    rows = [{'handling': 'no cap (the full episode)', 'truncated_share': 0.0,
             'v_start': None, 'rms': None}]
    for name, boot in (('cap %d, bootstrap at the cut' % cap, True),
                       ('cap %d, treat the cut as the end' % cap, False)):
        est = np.array([td_prediction(episodes, world, seed=8000 + r, alpha=alpha,
                                      max_steps=cap, bootstrap_on_truncation=boot)[0]
                        for r in range(runs)])
        # mean of the per-run errors, the same statistic every other table uses
        rows.append({'handling': name, 'truncated_share': round(float(cut), 3),
                     'v_start': round(float(est.mean(axis=0)[world.start]), 4),
                     'rms': round(float(np.mean([world.rms(e) for e in est])), 4)})
    base = np.array([td_prediction(episodes, world, seed=8000 + r, alpha=alpha)[0]
                     for r in range(runs)])
    rows[0]['v_start'] = round(float(base.mean(axis=0)[world.start]), 4)
    rows[0]['rms'] = round(float(np.mean([world.rms(e) for e in base])), 4)
    return rows


def endless_study(episodes=20, cap=2_000, alpha=0.1, seed=5):
    """A policy whose episodes never end, and what each method does about it.

    Point every square "down" and the bottom row becomes a closed class: the
    run never reaches a terminal square.  Monte Carlo has nothing to average
    until it does, so it averages a cut-off number instead; TD never needed the
    end of the episode and keeps updating happily.  Neither raises anything.
    """
    pi = np.full(N, 2)                       # 2 = "down" everywhere
    world = grid_world(pi=pi)
    # Which squares can still reach a terminal state at all?  (I - P) is
    # singular here - that is exactly Day 73's improper policy - so the
    # absorption probabilities are iterated instead of solved.
    P = world.matrix()
    live = world.live
    leak = np.array([sum(P[i, j] for j in world.terminal) for i in live])
    Pl = P[np.ix_(live, live)]
    absorb = np.zeros(len(live))
    for _ in range(20_000):
        nxt = leak + Pl @ absorb
        if np.abs(nxt - absorb).max() < 1e-14:
            absorb = nxt
            break
        absorb = nxt
    mc, _ = mc_prediction(episodes, world, seed=seed, max_steps=cap)
    td, _ = td_prediction(episodes, world, seed=seed, alpha=alpha, max_steps=cap)
    return {'episodes': episodes, 'step_cap': cap,
            'p_end_from_the_start_square': round(float(absorb[live.index(world.start)]), 4),
            'p_end_from_a_random_start': round(float(absorb.mean()), 4),
            'squares_that_can_still_end': int(sum(1 for v in absorb if v > 1e-12)),
            'squares': len(live),
            'mc_v_start': round(float(mc[world.start]), 2),
            'td_v_start': round(float(td[world.start]), 2),
            'true_v_start': 'does not exist from the start square'}


# --------------------------------------------------------------------------- #
# assertions                                                                   #
# --------------------------------------------------------------------------- #
def check():
    """Everything here is either an identity or a convergence the theory promises."""
    # the sampler agrees with the model it was built from
    for w in (GRID, WALK):
        for i in w.live:
            assert abs(w.cum[i][-1] - 1.0) < 1e-12

    # V_pi is the exact fixed point of the Bellman *expectation* equation
    P, R = model()
    rows = np.arange(N)
    resid = np.abs(R[rows, PI] + GAMMA * P[rows, PI] @ GRID.V - GRID.V).max()
    assert resid < 1e-12, resid
    # and it is still Day 73's number
    assert abs(GRID.V[SID[START]] - 0.7453) < 5e-5

    # the walk's values are linear, and each one is the average of its neighbours
    for i in WALK.live:
        nb = 0.5 * (WALK.V[i - 1] + WALK.V[i + 1]) + 0.5 * (
            (-1.0 if i - 1 == 0 else 0.0) + (1.0 if i + 1 == WALK.n - 1 else 0.0))
        assert abs(nb - WALK.V[i]) < 1e-12

    # the walk's expected episode length is i*(n+1-i), averaged over the starts
    assert abs(WALK.mean_episode_length() - 70.0) < 1e-9

    # n-step with n past the end of the episode *is* every-visit Monte Carlo
    a = td_prediction(60, GRID, seed=42, alpha=0.1, n=10_000)[0]
    b = mc_prediction(60, GRID, seed=42, alpha=0.1, decay=0.0, first_visit=False)[0]
    assert np.abs(a - b).max() < 1e-12, np.abs(a - b).max()

    # TD(lambda) at lambda=0 is TD(0); at lambda=1 it is every-visit Monte Carlo
    rng = np.random.default_rng(3)
    V = td_prediction(30, WALK, seed=2, alpha=0.1)[0]
    for _ in range(50):
        states, rewards, nexts, _ = WALK.episode(rng)
        f0 = forward_updates(states, rewards, nexts, V, WALK, 0.0, 0.1)
        b0 = backward_updates(states, rewards, nexts, V, WALK, 0.0, 0.1)
        assert np.abs(f0 - b0).max() < 1e-12
        f1 = lambda_return(rewards, nexts, V, WALK, 1.0)
        assert np.abs(f1 - returns_from(rewards)).max() < 1e-12
        # forward and backward views agree for any lambda, offline
        f = forward_updates(states, rewards, nexts, V, WALK, 0.7, 0.1)
        b = backward_updates(states, rewards, nexts, V, WALK, 0.7, 0.1)
        assert np.abs(f - b).max() < 1e-12

    # both estimators converge to the exact values given enough episodes
    assert GRID.rms(mc_prediction(20_000, GRID, seed=1)[0]) < 0.02
    assert GRID.rms(td_prediction(20_000, GRID, seed=1, alpha=1.0, decay=0.7)[0]) < 0.02

    # the batch answers are the two different things they are supposed to be
    ab = batch_answers()
    assert abs(ab['mc']['A'] - 0.0) < 1e-6 and abs(ab['td']['A'] - 0.75) < 1e-6
    assert abs(ab['mc']['B'] - 0.75) < 1e-6 and abs(ab['td']['B'] - 0.75) < 1e-6

    # a run cut off by the step cap is reported as truncated, and one that
    # reached a terminal square is not
    rng = np.random.default_rng(0)
    cut = [WALK.episode(rng, start=WALK.start, max_steps=3) for _ in range(20)]
    assert all(e[3] is True for e in cut)        # 3 steps cannot cross 9 squares
    full = [WALK.episode(rng, start=WALK.start) for _ in range(20)]
    assert all(e[3] is False for e in full)
    assert all(e[2][-1] in WALK.terminal for e in full)

    # MSE = bias^2 + variance, to float precision
    for r in bias_variance(runs=60, episodes=60):
        assert r['identity_error'] < 1e-15


def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72 + '\n')


def table(rs, cols, title=None):
    if title:
        print('  ' + title)
    widths = [max(len(str(c)), max(len(str(r[c])) for r in rs)) + 2 for c in cols]
    print('    ' + ''.join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rs:
        print('    ' + ''.join(str(r[c]).rjust(w) for c, w in zip(cols, widths)))
    print()


def main():
    print(__doc__.strip().split('\n')[0])
    t0 = time.perf_counter()
    grid_len = GRID.mean_episode_length()
    walk_len = WALK.mean_episode_length()

    # --------------------------------------------------------------- 1
    head(1, 'Two worlds, and the ruler')
    print('  The learner is handed episodes and nothing else.  We keep the model')
    print('  so that every estimate can be scored against the exact answer.\n')
    table([{'world': 'grid (Day 73, fixed policy)', 'states': len(GRID.live),
            'mean episode length': round(grid_len, 2),
            'V(start)': round(float(GRID.V[GRID.start]), 4)},
           {'world': 'walk (19-state random walk)', 'states': len(WALK.live),
            'mean episode length': round(walk_len, 2),
            'V(start)': round(float(WALK.V[WALK.start]), 4)}],
          ['world', 'states', 'mean episode length', 'V(start)'])
    print('  Both lengths are solved, not sampled - the walk\'s is exactly 70')
    print('  (the average of i*(n+1-i) over the starts).\n')
    print('  The grid is Day 73\'s, evaluated under Day 73\'s optimal policy, so')
    print('  V(start) = %.4f is the same number that day solved for.\n'
          % GRID.V[GRID.start])

    # --------------------------------------------------------------- 2
    head(2, 'One line apart, and the noise that follows from it')
    for w in (GRID, WALK):
        s = target_spread(w)
        print('  %s: a single update target from the start square, %d samples'
              % (w.name, s['samples']))
        print('    Monte Carlo   mean %+.4f   std %.4f' % (s['mc_target_mean'],
                                                           s['mc_target_std']))
        print('    TD(0)         mean %+.4f   std %.4f   (bootstrapping off the'
              % (s['td_target_mean'], s['td_target_std']))
        print('                                             exact V, on purpose)')
        print('    the Monte Carlo target is %.2fx noisier, and both are aimed at'
              % s['std_ratio'])
        print('    the same true value %.4f\n' % s['true_value'])
    print('  On the walk those two numbers are arithmetic, not luck: the return')
    print('  from the centre is +1 or -1, and the TD target is the neighbour\'s')
    print('  value, +0.1 or -0.1.  Exactly ten times smaller, every time.\n')

    # --------------------------------------------------------------- 3
    head(3, 'Bias and variance, measured')
    table(bias_variance(), ['method', 'mean', 'bias', 'variance', 'mse',
                            'bias2_plus_variance'],
          title='grid, V(start) after 200 episodes, over 400 independent runs')
    print('  The running-average Monte Carlo estimate is unbiased: its average')
    print('  lands on the true value and what is left is spread.  (The constant-')
    print('  step version is not - it is still carrying V = 0 from the start.)')
    print('  TD(0) is a long way off, and off in a particular direction: it is')
    print('  bootstrapping off a V that is')
    print('  still mostly zeros.  **That bias is a budget effect, not a')
    print('  property of the algorithm**: tabular TD(0) converges to the exact')
    print('  V_pi too, it just has to propagate the information backwards one')
    print('  square per update first.\n')

    table(visit_study(), ['estimator', 'mean_V_start', 'bias_at_start',
                          'rms_of_the_average', 'mean_rms_per_run'],
          title='grid, 200 episodes, 200 runs: counting a revisited square once '
                'or every time')
    print('  Both are unbiased in the limit; every-visit is what the n-step code')
    print('  does naturally, so it is what the n-step table in section 5 uses for')
    print('  its "whole episode" column too.\n')

    # --------------------------------------------------------------- 4
    head(4, 'Who wins depends on the step size, and on the world')
    g = step_rule_study(GRID)
    w = step_rule_study(WALK, episodes=100, runs=20)
    table(g, ['step rule', 'mc_rms', 'td_rms', 'winner'],
          title='grid, error after 400 episodes (mean of 30 runs)')
    table(w, ['step rule', 'mc_rms', 'td_rms', 'winner'],
          title='walk, error after 100 episodes (mean of 20 runs)')
    for name, rows in (('grid', g), ('walk', w)):
        mc = min(r['mc_rms'] for r in rows)
        td = min(r['td_rms'] for r in rows)
        print('  %s: best Monte Carlo cell %.4f, best TD cell %.4f -> %s by %.2fx'
              % (name, mc, td, 'MC' if mc < td else 'TD', max(mc, td) / min(mc, td)))
    print('  The winner flips between the two worlds, and the difference we')
    print('  think matters is the episode length - one return has to carry every')
    print('  reward in a %.0f-step episode while a TD target carries one.  But'
          % walk_len)
    print('  these two worlds differ in more than that (9 states against %d, a'
          % len(WALK.live))
    print('  step cost against none), so that is a reading of two data points,')
    print('  not an experiment that isolates episode length.\n')
    print('  Monte Carlo can use 1/n because its target never moves - the return')
    print('  is a sample of the same thing on every episode.  TD cannot: its')
    print('  target is built from V, V keeps changing, and a step size that')
    print('  shrinks like 1/n stops listening long before V is right.  That is')
    print('  why the two columns want different rules, and why "which one is')
    print('  faster" is only a question about a (rule, step size) pair.\n')

    # --------------------------------------------------------------- 5
    head(5, 'Everything in between: n-step and TD(lambda)')
    ns = nstep_study()
    lam = lambda_study()
    table(ns, ['n', 'best_alpha', 'rms', 'sem'],
          title='walk, 100 episodes, each n given its own best step size')
    table(lam, ['lambda', 'best_alpha', 'rms', 'sem', 'step sizes that diverged'],
          title='walk, 100 episodes, TD(lambda) with accumulating traces')
    print('  Read those with the sem column in hand: n=2 beats n=1 by %.4f with'
          % (ns[0]['rms'] - ns[1]['rms']))
    print('  a standard error of %.4f, so the top of each table is a plateau'
          % ns[1]['sem'])
    print('  rather than a winner.  What the tables do show clearly is that the')
    print('  far end is much worse: %.4f at n -> the whole episode and %.4f at'
          % (ns[-1]['rms'], lam[-1]['rms']))
    print('  lambda = 1, several standard errors above the middle.\n')
    eq = equivalence_check()
    print('  lambda is a soft version of n: instead of using exactly n real')
    print('  rewards it averages every n-step return, weighted by lambda^(n-1).')
    print('  One TD error is then worth %s to the squares behind it.'
          % trace_decay(0.9, GAMMA, 5))
    print('  Forward view (compute G^lambda) and backward view (eligibility')
    print('  traces) are the same updates: largest disagreement over %d episodes'
          % eq['episodes'])
    print('  is %.1e, against a total update size of %.1f.\n'
          % (eq['largest_disagreement'], eq['total_update_size']))

    # --------------------------------------------------------------- 6
    head(6, 'Same data, two different answers')
    ab = batch_answers()
    print('  Eight episodes, replayed until neither rule moves any more:\n')
    print('    A, 0, B, 0        B, 1   (six times)        B, 0\n')
    table([{'rule': 'batch Monte Carlo', 'V(A)': ab['mc']['A'], 'V(B)': ab['mc']['B']},
           {'rule': 'batch TD(0)', 'V(A)': ab['td']['A'], 'V(B)': ab['td']['B']}],
          ['rule', 'V(A)', 'V(B)'])
    print('  A was seen once and that episode returned 0, so Monte Carlo says')
    print('  V(A) = 0 - it minimises the error against the returns in the data.')
    print('  TD counts transitions instead: A always went to B, B pays 0.75 on')
    print('  average, so V(A) = 0.75.  That is the value in the most likely MDP')
    print('  given this data.  Neither is a bug; they are answers to two')
    print('  different questions, and TD is the one that generalises.\n')

    # --------------------------------------------------------------- 7
    head(7, 'The step size does not go away')
    table(floor_study(), ['step rule', 'rms@250', 'rms@1000', 'rms@4000'],
          title='grid, TD(0), mean of 8 runs - a constant step never settles')
    table(nonstationary_study(), ['step rule', 'rms_before_the_change',
                                  'rms_after_the_change'],
          title='Monte Carlo, 600 episodes each side of a change in the step cost')
    print('  A constant step size keeps a window open on the recent past, so the')
    print('  error stops falling at a floor set by alpha.  That is exactly what')
    print('  you want when the world moves: after a step costs -0.40 instead of')
    print('  -0.04, the running average is still describing the old world.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Four ways this goes wrong quietly')
    trunc = truncation_study()
    table(trunc, ['handling', 'truncated_share', 'v_start', 'rms'],
          title='grid, TD(0) with a 6-step cap on the episode')
    e = endless_study()
    print('  1. Treating a time limit as the end of the episode.  Day 71 measured')
    print('     this on the returns; here it is inside the update rule and it')
    print('     costs the same way: V(start) = %.4f instead of %.4f, and the'
          % (trunc[2]['v_start'], trunc[1]['v_start']))
    print('     error is %.1fx larger (%.4f against %.4f, the mean of the'
          % (trunc[2]['rms'] / trunc[1]['rms'], trunc[2]['rms'], trunc[1]['rms']))
    print('     per-run errors).  %.0f%% of the episodes were cut off, and what'
          % (100 * trunc[1]['truncated_share']))
    print('     is thrown away is the +1 at the end.\n')
    print('  2. Episodes that never end.  Point every square "down" and the')
    print('     bottom row becomes a closed class: from the start square the')
    print('     probability of ever reaching a terminal state is %.1f, and only'
          % e['p_end_from_the_start_square'])
    print('     %d of the %d squares can still finish at all (a random start'
          % (e['squares_that_can_still_end'], e['squares']))
    print('     escapes %.1f%% of the time).  Monte Carlo has no target until an'
          % (100 * e['p_end_from_a_random_start']))
    print('     episode ends, so it averages whatever the %d-step cap produced'
          % e['step_cap'])
    print('     (V(start) = %.1f); TD never needed an ending and carries on'
          % e['mc_v_start'])
    print('     (%.1f).  Both return an array of floats.\n' % e['td_v_start'])
    print('  3. Using 1/n for TD.  It is the right step size for an average over')
    print('     a fixed distribution and the wrong one for a moving target: in')
    print('     section 4 it is the second-worst cell of the TD column in both')
    print('     worlds, beaten only by a step size that is simply too small.\n')
    print('  4. Reading a bias column as a property of the algorithm.  TD(0)\'s')
    print('     bias in section 3 is what a limited budget looks like, not a')
    print('     limit.  The thing that is permanent is the step size floor.\n')

    # --------------------------------------------------------------- 9
    head(9, 'Where this sits')
    print("""    the two targets      G_t is what happened; r + gamma V(s') is one
                         real step plus a guess.  Every algorithm after
                         today picks a point between those two.

    what carries over    the TD error r + gamma V(s') - V(s) becomes the
                         thing a neural network regresses on, and the
                         eligibility trace becomes GAE's lambda.

    what does not        none of this chooses actions.  Evaluating a fixed
                         policy is half the loop; the other half - using
                         the values to act, and the exploration that makes
                         them trustworthy - is control.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
