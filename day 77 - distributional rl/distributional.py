"""Day 77 - Distributional RL: learning the whole spread of outcomes, not
just the average of them.

Run it:  python distributional.py

Day 76 ended with one number per (state, action): Q(s, a), the *mean* return.
Today that single number becomes a whole distribution, Z(s, a), and the first
thing that falls out is a question the mean cannot answer at all - two routes
home with exactly the same average cost, one of which strands you once a week.

The world is small enough that the true return distribution can be written
down exactly by hand, so every learned distribution below is scored against
the real one rather than against another estimate.
"""
import math
import time

import numpy as np

GAMMA = 1.0                      # episodes terminate, so nothing is discounted

# --------------------------------------------------------------------------- #
# the world: two routes home, and one decision on each of them                 #
# --------------------------------------------------------------------------- #
START, F1, F2, JAM, S1, S2, HOME = range(7)
SNAMES = ['start', 'on the fast road', 'past the junction', 'stuck in the jam',
          'on the slow road', 'the last stretch', 'home']
TERMINAL = {HOME}
N_STATES, N_ACTIONS = 7, 2

# P[s][a] = [(probability, next state, reward), ...]
# States that are not decision points list the same transition under both
# actions, so every table in this file can stay a plain (states, actions)
# array - only `start` and `on the fast road` actually choose anything.
_CARRY_ON = {
    F2: [(0.5, HOME, -2.0), (0.5, HOME, -4.0)],      # mean -3
    JAM: [(0.5, HOME, -6.0), (0.5, HOME, -14.0)],    # mean -10
    S1: [(1.0, S2, -5.0)],
    S2: [(0.5, HOME, -4.0), (0.5, HOME, -6.0)],      # mean -5
}
P = [[None, None] for _ in range(N_STATES)]
P[START][0] = [(1.0, F1, -3.0)]                      # take the fast road
P[START][1] = [(1.0, S1, -5.0)]                      # take the slow road
P[F1][0] = [(0.8, F2, -3.0), (0.2, JAM, -26.0)]      # push on past the junction
P[F1][1] = [(1.0, S2, -8.0)]                         # turn off onto the slow road
for _s, _t in _CARRY_ON.items():
    P[_s][0] = P[_s][1] = _t
P[HOME][0] = P[HOME][1] = []

ANAMES = {START: ('the fast road', 'the slow road'),
          F1: ('push on', 'turn off')}


def action_names(s):
    return ANAMES.get(s, ('carry on', 'carry on'))


def step(s, a, rng):
    """One sampled transition, for the parts of the file that learn."""
    outcomes = P[s][a]
    probs = [p for p, _, _ in outcomes]
    i = int(rng.choice(len(outcomes), p=probs))
    _, s2, r = outcomes[i]
    return s2, r, s2 in TERMINAL


# --------------------------------------------------------------------------- #
# distributions as atoms: {value: probability}                                 #
# --------------------------------------------------------------------------- #
def atoms_add(dist, shift):
    """Shift every outcome by `shift` - this is the reward arriving."""
    out = {}
    for v, p in dist.items():
        out[round(v + shift, 9)] = out.get(round(v + shift, 9), 0.0) + p
    return out


def atoms_mix(parts):
    """Mix distributions with weights: parts = [(weight, dist), ...]."""
    out = {}
    for w, d in parts:
        for v, p in d.items():
            out[v] = out.get(v, 0.0) + w * p
    return {v: p for v, p in sorted(out.items()) if p > 1e-15}


def mean(dist):
    return sum(v * p for v, p in dist.items())


def quantile(dist, tau):
    """The tau-quantile: the smallest value whose cumulative mass reaches tau."""
    acc = 0.0
    for v, p in sorted(dist.items()):
        acc += p
        if acc >= tau - 1e-12:
            return v
    return max(dist)


def cvar(dist, alpha):
    """The average of the worst `alpha` of the outcomes.

    Written as an integral of the quantile function so that it is right even
    when an atom straddles the cut-off, which is the usual place this gets
    silently wrong on a discrete distribution.
    """
    need, total = alpha, 0.0
    for v, p in sorted(dist.items()):
        take = min(p, need)
        total += take * v
        need -= take
        if need <= 1e-12:
            break
    return total / alpha


def w1(d1, d2):
    """Wasserstein-1 distance: the area between the two step CDFs."""
    vals = sorted(set(d1) | set(d2))
    c1 = c2 = 0.0
    total = 0.0
    for i, v in enumerate(vals[:-1]):
        c1 += d1.get(v, 0.0)
        c2 += d2.get(v, 0.0)
        total += abs(c1 - c2) * (vals[i + 1] - v)
    return total


def cramer(d1, d2):
    """Cramer distance: the L2 version of the same area."""
    vals = sorted(set(d1) | set(d2))
    c1 = c2 = 0.0
    total = 0.0
    for i, v in enumerate(vals[:-1]):
        c1 += d1.get(v, 0.0)
        c2 += d2.get(v, 0.0)
        total += (c1 - c2) ** 2 * (vals[i + 1] - v)
    return math.sqrt(total)


# --------------------------------------------------------------------------- #
# 1. the exact answer, written down rather than estimated                      #
# --------------------------------------------------------------------------- #
def exact_z(policy=None):
    """The true return distribution for every (state, action).

    The world is a DAG ending at `home`, so one backward pass gives the exact
    answer: Z(s, a) is the reward of this step added to Z of wherever it lands,
    mixed over the places it can land.  `policy[s]` says which action is taken
    at state s when a distribution over a *state* is needed; with no policy,
    the mean-greedy one is worked out on the way.
    """
    order = [HOME, F2, JAM, S2, S1, F1, START]      # children before parents
    zs = {}                                          # state -> distribution
    za = {}                                          # (state, action) -> dist
    greedy = {}
    for s in order:
        if s in TERMINAL:
            zs[s] = {0.0: 1.0}
            za[(s, 0)] = za[(s, 1)] = {0.0: 1.0}
            greedy[s] = 0
            continue
        for a in range(N_ACTIONS):
            za[(s, a)] = atoms_mix([(p, atoms_add(zs[s2], r))
                                    for p, s2, r in P[s][a]])
        best = max(range(N_ACTIONS), key=lambda a: mean(za[(s, a)]))
        greedy[s] = best
        pick = best if policy is None else policy[s]
        zs[s] = za[(s, pick)]
    return zs, za, greedy


Z_STATE, Z_ACTION, GREEDY = exact_z()
Q_STAR = np.array([[mean(Z_ACTION[(s, a)]) for a in range(N_ACTIONS)]
                   for s in range(N_STATES)])
# the support a fixed-grid method has to cover: every return that any
# (state, action) can actually produce, terminal states excluded
V_MIN = min(min(d) for (s, _), d in Z_ACTION.items() if s not in TERMINAL)
V_MAX = max(max(d) for (s, _), d in Z_ACTION.items() if s not in TERMINAL)


def the_tie():
    """The two routes out of `start`, and every way of comparing them."""
    rows = []
    for a, name in enumerate(action_names(START)):
        d = Z_ACTION[(START, a)]
        rows.append({'from the start': name,
                     'mean return': round(mean(d), 2),
                     'worst case': round(min(d), 1),
                     'P(worse than -20)': round(float(sum(
                         p for v, p in d.items() if v < -20)), 2),
                     'CVaR at 20%': round(cvar(d, 0.20), 2),
                     'outcomes': {round(v, 1): round(p, 3)
                                  for v, p in sorted(d.items())}})
    return rows


def sampled_check(episodes=200_000, seed=0):
    """Walk the world and confirm the hand-written distribution is real."""
    rng = np.random.default_rng(seed)
    counts = {}
    for _ in range(episodes):
        s, total = START, 0.0
        while s not in TERMINAL:
            a = GREEDY[s]
            s, r, _ = step(s, a, rng)
            total += r
        counts[round(total, 1)] = counts.get(round(total, 1), 0) + 1
    emp = {v: c / episodes for v, c in sorted(counts.items())}
    return {'episodes': episodes, 'sampled': emp,
            'exact': {round(v, 1): round(p, 4)
                      for v, p in sorted(Z_STATE[START].items())},
            'largest gap': round(max(abs(emp.get(v, 0.0) - p)
                                     for v, p in Z_STATE[START].items()), 4)}


# --------------------------------------------------------------------------- #
# 2. the only thing that makes a quantile a quantile is the loss               #
# --------------------------------------------------------------------------- #
def pinball(u, tau):
    """The asymmetric ("pinball") loss: being under costs tau, over costs 1-tau."""
    return u * (tau - (1.0 if u < 0 else 0.0))


def huber_pinball(u, tau, kappa=1.0):
    """QR-DQN's loss: pinball weights on a Huber, so one bad sample cannot
    yank the estimate as far as a squared error would."""
    h = 0.5 * u * u if abs(u) <= kappa else kappa * (abs(u) - 0.5 * kappa)
    return abs(tau - (1.0 if u < 0 else 0.0)) * h / kappa


def fit_one_number(samples, loss, lr=0.05, steps=20_000, start=0.0,
                   decay=0.0015, **kw):
    """Gradient descent on a single number, under whichever loss is passed.

    The gradients are written out by hand rather than imported, because the
    whole point of this section is that the *shape* of the loss decides what
    the number converges to.
    """
    x = np.asarray(samples, dtype=float)
    theta = float(start)
    for t in range(steps):
        # the pinball gradient has constant size, so a fixed step can only
        # ever oscillate around the answer - the step has to shrink
        step_size = lr / (1.0 + decay * t)
        u = x - theta
        under = (u < 0).astype(float)
        if loss == 'l2':
            g = -2.0 * u
        elif loss == 'pinball':
            g = -(kw['tau'] - under)
        elif loss == 'huber':
            tau, kappa = kw['tau'], kw.get('kappa', 1.0)
            d = np.clip(u, -kappa, kappa)
            g = -np.abs(tau - under) * d / kappa
        else:
            raise ValueError(loss)
        theta -= step_size * float(g.mean())
    # the pinball loss is monotone outside the range of the data, so a
    # minimiser can never be past either end of it - without this clamp the
    # oscillation can leave the estimate somewhere no loss would put it
    return float(min(max(theta, x.min()), x.max()))


def loss_study(episodes=4000, seed=0, taus=(0.05, 0.15, 0.5, 0.75, 0.95)):
    """Fit one number to the same sample three ways, and see what each is."""
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(episodes):
        s, total = START, 0.0
        while s not in TERMINAL:
            s, r, _ = step(s, GREEDY[s], rng)
            total += r
        samples.append(total)
    samples = np.array(samples)
    exact = Z_STATE[START]
    rows = []
    for tau in taus:
        rows.append({
            'tau': tau,
            'squared error fits': round(fit_one_number(samples, 'l2', lr=0.2,
                                                       steps=2000), 2),
            'pinball fits': round(fit_one_number(samples, 'pinball', lr=12.0,
                                                 tau=tau), 2),
            'Huber pinball fits': round(fit_one_number(samples, 'huber',
                                                       lr=12.0, tau=tau), 2),
            'the true quantile': round(quantile(exact, tau), 2)})
    return {'samples': int(len(samples)),
            'sample mean': round(float(samples.mean()), 3),
            'atoms of the true distribution':
                {round(v, 1): round(p, 3) for v, p in sorted(exact.items())},
            'true mean': round(mean(exact), 3), 'rows': rows}


# --------------------------------------------------------------------------- #
# 3. C51: pin the values down, learn the probabilities                         #
# --------------------------------------------------------------------------- #
def support(n_atoms, vmin=None, vmax=None):
    vmin = V_MIN if vmin is None else vmin
    vmax = V_MAX if vmax is None else vmax
    return np.linspace(vmin, vmax, n_atoms)


def project(dist, z):
    """The categorical projection: spread every atom of `dist` onto the two
    nearest points of the fixed support `z`, keeping the mean of the pair.

    Anything outside the support is clamped onto the end, which is the one
    line in C51 that can quietly destroy the answer.
    """
    out = np.zeros(len(z))
    dz = z[1] - z[0]
    for v, p in dist.items():
        v = min(max(v, z[0]), z[-1])
        b = (v - z[0]) / dz
        lo, hi = int(math.floor(b)), int(math.ceil(b))
        lo = min(max(lo, 0), len(z) - 1)
        hi = min(max(hi, 0), len(z) - 1)
        if lo == hi:            # the atom landed exactly on a grid point -
            out[lo] += p        # which is the common case here, not an edge
        else:
            out[lo] += p * (hi - b)
            out[hi] += p * (b - lo)
    return out


def as_dist(probs, z, eps=1e-12):
    return {round(float(v), 9): float(p)
            for v, p in zip(z, probs) if p > eps}


def projection_study(sizes=(5, 11, 21, 51)):
    """What the fixed grid costs before any learning happens at all."""
    exact = Z_STATE[START]
    rows = []
    for n in sizes:
        z = support(n)
        got = as_dist(project(exact, z), z)
        rows.append({'atoms': n,
                     'spacing': round(float(z[1] - z[0]), 2),
                     'mean it reports': round(mean(got), 3),
                     'Wasserstein-1 error': round(w1(exact, got), 3),
                     'Cramer error': round(cramer(exact, got), 3)})
    return rows


def narrow_support_study(floors=None):
    """The silent failure: a support that does not reach the worst outcome."""
    floors = (V_MIN, -34.0, -30.0, -24.0) if floors is None else floors
    rows = []
    for vmin in floors:
        z = support(51, vmin=vmin, vmax=V_MAX)
        fast = as_dist(project(Z_ACTION[(START, 0)], z), z)
        slow = as_dist(project(Z_ACTION[(START, 1)], z), z)
        rows.append({'lowest atom': vmin,
                     'reaches the real worst case': vmin <= V_MIN,
                     'fast road appears to be worth': round(mean(fast), 2),
                     'slow road appears to be worth': round(mean(slow), 2),
                     'it would now pick': ('the fast road'
                                           if mean(fast) > mean(slow) + 1e-9
                                           else ('a coin toss'
                                                 if abs(mean(fast) - mean(slow)) <= 1e-9
                                                 else 'the slow road')),
                     'CVaR it reports for the fast road':
                         round(cvar(fast, 0.20), 2)})
    return rows


# --------------------------------------------------------------------------- #
# 4. three tables: a number, a histogram, a row of quantiles                   #
# --------------------------------------------------------------------------- #
# All three learn Z for a *fixed* policy, the way Day 74 learned V for a fixed
# policy before Day 75 touched control.  The behaviour splits evenly between
# the two routes at `start` so both get the same amount of data, and follows
# the policy everywhere else; the target always uses the policy's action, so
# nothing here depends on an argmax over noisy estimates.  Control comes back
# in section 6, computed rather than learned.
def _rollout_pairs(rng, policy):
    """One episode under the behaviour, as (s, a, r, s2, done) tuples."""
    s, out = START, []
    while s not in TERMINAL:
        a = int(rng.integers(N_ACTIONS)) if s == START else policy[s]
        s2, r, done = step(s, a, rng)
        out.append((s, a, r, s2, done))
        s = s2
    return out


def expected_td(episodes=6000, seed=0, gamma=GAMMA, policy=None):
    """Day 74's update, kept here as the thing to beat: one number per pair.

    The step size is 1 / (times this pair has been seen), which makes the
    estimate an honest running average of its own targets rather than an
    exponential one with a noise floor.
    """
    policy = GREEDY if policy is None else policy
    rng = np.random.default_rng(seed)
    q = np.zeros((N_STATES, N_ACTIONS))
    seen = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(episodes):
        for s, a, r, s2, done in _rollout_pairs(rng, policy):
            seen[s, a] += 1
            target = r if done else r + gamma * q[s2, policy[s2]]
            q[s, a] += (target - q[s, a]) / seen[s, a]
    return q


def categorical_td(episodes=6000, n_atoms=51, seed=0, gamma=GAMMA,
                   vmin=None, vmax=None, policy=None):
    """C51, tabular: the values are pinned to a grid, the probabilities move.

    Deep C51 minimises the cross-entropy between the stored histogram and the
    projected target; with a table there is nothing to fit, so the row is
    averaged towards the projected target instead.  Same fixed point, no
    network in the way.
    """
    policy = GREEDY if policy is None else policy
    z = support(n_atoms, vmin, vmax)
    rng = np.random.default_rng(seed)
    # a flat prior over the support: putting the mass on one end would be a
    # choice about the answer, and 0 is outside [vmin, vmax] here anyway
    probs = np.full((N_STATES, N_ACTIONS, n_atoms), 1.0 / n_atoms)
    seen = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(episodes):
        for s, a, r, s2, done in _rollout_pairs(rng, policy):
            seen[s, a] += 1
            if done:
                target = project({r: 1.0}, z)
            else:
                b = policy[s2]
                shifted = {float(r + gamma * zi): float(p)
                           for zi, p in zip(z, probs[s2, b]) if p > 0}
                target = project(shifted, z)
            probs[s, a] += (target - probs[s, a]) / seen[s, a]
    return probs, z


def quantile_td(episodes=6000, n_quantiles=11, alpha=0.5, seed=0,
                gamma=GAMMA, kappa=1.0, half_life=600, policy=None):
    """QR-DQN, tabular: the probabilities are pinned to 1/N, the values move.

    Exactly the mirror image of C51 - and the reason it needs no support at
    all, because nothing is ever clamped.  `kappa` is in units of return and
    is a bias knob, not a free choice: inside a band of that width the loss
    is a squared error, so outcomes closer together than kappa get averaged
    into one number instead of kept apart.  The step size cannot be 1/n -
    the quantile gradient has a fixed size, so a 1/n schedule runs out of
    travel before the estimate ever arrives.
    """
    policy = GREEDY if policy is None else policy
    rng = np.random.default_rng(seed)
    taus = (np.arange(n_quantiles) + 0.5) / n_quantiles
    theta = np.zeros((N_STATES, N_ACTIONS, n_quantiles))
    seen = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(episodes):
        for s, a, r, s2, done in _rollout_pairs(rng, policy):
            seen[s, a] += 1
            alpha_k = alpha / (1.0 + seen[s, a] / half_life)
            if done:
                targets = np.full(n_quantiles, float(r))
            else:
                targets = r + gamma * theta[s2, policy[s2]]
            u = targets[None, :] - theta[s, a][:, None]      # (i, j)
            d = np.clip(u, -kappa, kappa)                    # Huber derivative
            w = np.abs(taus[:, None] - (u < 0).astype(float))
            theta[s, a] += alpha_k * (w * d / kappa).mean(axis=1)
            theta[s, a].sort()                 # quantiles are non-decreasing
    return theta, taus


def theta_to_dist(theta_row):
    """A row of quantiles read back as a distribution: 1/N of the mass each."""
    n = len(theta_row)
    out = {}
    for v in theta_row:
        out[round(float(v), 6)] = out.get(round(float(v), 6), 0.0) + 1.0 / n
    return out


def learning_study(episodes=6000, n=11, seed=0):
    """All three tables, on the same experience, against the truth."""
    q = expected_td(episodes=episodes, seed=seed)
    probs, z = categorical_td(episodes=episodes, n_atoms=n, seed=seed)
    theta, _ = quantile_td(episodes=episodes, n_quantiles=n, seed=seed)
    rows = []
    for a, name in enumerate(action_names(START)):
        exact = Z_ACTION[(START, a)]
        cat = as_dist(probs[START, a], z)
        qr = theta_to_dist(theta[START, a])
        rows.append({'from the start': name,
                     'true mean': round(mean(exact), 2),
                     'one number (TD)': round(float(q[START, a]), 2),
                     'C51 mean': round(mean(cat), 2),
                     'QR mean': round(mean(qr), 2),
                     'C51 Wasserstein-1': round(w1(exact, cat), 2),
                     'QR Wasserstein-1': round(w1(exact, qr), 2),
                     'true CVaR 20%': round(cvar(exact, 0.2), 2),
                     'C51 CVaR 20%': round(cvar(cat, 0.2), 2),
                     'QR CVaR 20%': round(cvar(qr, 0.2), 2)})
    return {'episodes': episodes, 'n': n, 'rows': rows,
            'tables': {'q': q, 'probs': probs, 'z': z, 'theta': theta}}


def kappa_study(episodes=12000, n=11, kappas=(0.1, 0.25, 1.0, 4.0), seed=0):
    """The Huber width is a bias knob: it is not a free robustness upgrade.

    The thing to watch is not whether two nearby outcomes "collapse into one
    number" - they never do - but that the row stops being a step and turns
    into a ramp.  Inside the band the loss is a squared error, so each
    quantile settles on its own weighted average of the outcomes near it,
    and the quantiles that ought to be sitting on the two good outcomes
    spread out instead.
    """
    exact = Z_ACTION[(START, 0)]
    good = sorted(exact)[-2:]                      # the two good outcomes
    taus_n = (np.arange(n) + 0.5) / n
    on_good = [i for i in range(n) if quantile(exact, float(taus_n[i])) in good]
    rows = []
    for k in kappas:
        theta, taus = quantile_td(episodes=episodes, n_quantiles=n, kappa=k,
                                  seed=seed)
        row = theta[START, 0]
        rows.append({'kappa': k,
                     'lowest quantile': round(float(row[0]), 2),
                     'middle quantile': round(float(row[n // 2]), 2),
                     'highest quantile': round(float(row[-1]), 2),
                     'spread of the good quantiles': round(
                         float(row[on_good[-1]] - row[on_good[0]]), 2),
                     'how far they sit from either outcome': round(float(
                         np.mean([min(abs(row[i] - g) for g in good)
                                  for i in on_good])), 2),
                     'Wasserstein-1': round(w1(exact, theta_to_dist(row)), 3)})
    return {'rows': rows,
            'true lowest': round(quantile(exact, float(taus[0])), 2),
            'true middle': round(quantile(exact, float(taus[n // 2])), 2),
            'true highest': round(quantile(exact, float(taus[-1])), 2),
            'quantiles that should sit on the two good outcomes': len(on_good),
            'their true spread': round(good[1] - good[0], 1),
            'the two good outcomes are': round(good[1] - good[0], 1)}


def qr_floor(n, dist=None):
    """The best an n-quantile representation can do, before any learning."""
    dist = Z_ACTION[(START, 0)] if dist is None else dist
    taus = (np.arange(n) + 0.5) / n
    return w1(dist, theta_to_dist(np.array([quantile(dist, float(t))
                                            for t in taus])))


def huber_control(n=21, episodes=6000, longer=5, kappas=(1.0, 0.1), seed=0):
    """Is QR's residual error budget or bias?  Change one thing and see."""
    exact = Z_ACTION[(START, 0)]
    rows = []
    for k in kappas:
        for ep in (episodes, episodes * longer):
            theta, _ = quantile_td(episodes=ep, n_quantiles=n, kappa=k,
                                   seed=seed)
            rows.append({'kappa': k, 'episodes': ep,
                         'Wasserstein-1': round(
                             w1(exact, theta_to_dist(theta[START, 0])), 3)})
    return {'n': n, 'floor': round(qr_floor(n), 3), 'rows': rows}


def resolution_study(episodes=6000, sizes=(5, 11, 21, 51), seed=0,
                     longer=5):
    """How much of the error is the grid, and how much is the learning."""
    exact = Z_ACTION[(START, 0)]
    rows = []
    for n in sizes:
        z = support(n)
        floor_cat = w1(exact, as_dist(project(exact, z), z))
        probs, _ = categorical_td(episodes=episodes, n_atoms=n, seed=seed)
        theta, _ = quantile_td(episodes=episodes, n_quantiles=n, seed=seed)
        long_theta, _ = quantile_td(episodes=episodes * longer, n_quantiles=n,
                                    seed=seed)
        rows.append({'n': n,
                     'C51 floor (projection only)': round(floor_cat, 3),
                     'C51 after learning': round(
                         w1(exact, as_dist(probs[START, 0], z)), 3),
                     'QR floor (quantiles only)': round(qr_floor(n), 3),
                     'QR after learning': round(
                         w1(exact, theta_to_dist(theta[START, 0])), 3),
                     'QR with %dx the data' % longer: round(
                         w1(exact, theta_to_dist(long_theta[START, 0])), 3)})
    return {'episodes': episodes, 'longer': longer, 'rows': rows}


# --------------------------------------------------------------------------- #
# 5. risk is a reweighting of numbers you already have                         #
# --------------------------------------------------------------------------- #
def risk_study(alphas=(0.05, 0.1, 0.2, 0.5, 1.0), episodes=12000, n=21,
               seed=0):
    """Act by the worst alpha of the outcomes instead of by the average.

    Nothing new is learned.  CVaR at level alpha is the average of the
    quantiles below alpha, so once a quantile table exists, changing how
    risk-averse the agent is means changing which slice of the row to read.
    """
    theta, taus = quantile_td(episodes=episodes, n_quantiles=n, seed=seed)
    learned = {a: theta_to_dist(theta[START, a]) for a in range(N_ACTIONS)}
    names = action_names(START)
    rows = []
    for al in alphas:
        ex = [cvar(Z_ACTION[(START, a)], al) for a in range(N_ACTIONS)]
        lr = [cvar(learned[a], al) for a in range(N_ACTIONS)]
        pick = lambda vals: (names[int(np.argmax(vals))]
                             if abs(vals[0] - vals[1]) > 1e-9 else 'a coin toss')
        rows.append({'alpha': al,
                     'exact, fast road': round(ex[0], 2),
                     'exact, slow road': round(ex[1], 2),
                     'the exact choice': pick(ex),
                     'learned, fast road': round(lr[0], 2),
                     'learned, slow road': round(lr[1], 2),
                     'the learned choice': pick(lr)})
    return rows


def crossover(steps=2000):
    """Is there a risk level at which the two routes swap places?

    A bisection would happily return an endpoint here whether or not a
    crossing exists, so this sweeps instead and reports what it finds.
    """
    fast, slow = Z_ACTION[(START, 0)], Z_ACTION[(START, 1)]
    xs = [(i + 1) / steps for i in range(steps)]
    gaps = [cvar(fast, a) - cvar(slow, a) for a in xs]
    swaps = [a for a, g in zip(xs, gaps) if g > 1e-12]
    return {'any alpha where the fast road is strictly better': swaps[:3],
            'they are equal at alpha = 1': abs(gaps[-1]) < 1e-12,
            'largest gap in the slow road\'s favour': round(-min(gaps), 2),
            'smallest gap': round(-max(gaps), 4)}


# --------------------------------------------------------------------------- #
# 6. does any of this make the average itself better?                          #
# --------------------------------------------------------------------------- #
def mean_quality(episodes=6000, n=21, seeds=(0, 1, 2, 3, 4, 5, 6, 7)):
    """The honest question: on a table, is a distribution a better mean?

    Signed errors are kept as well as absolute ones, because a row whose
    errors all point the same way is a bias and a row whose errors straddle
    zero is noise, and the two deserve different words.
    """
    errs = {'one number (TD)': [], 'C51': [], 'QR': []}
    signed = {k: [] for k in errs}
    for sd in seeds:
        q = expected_td(episodes=episodes, seed=sd)
        probs, z = categorical_td(episodes=episodes, n_atoms=n, seed=sd)
        theta, _ = quantile_td(episodes=episodes, n_quantiles=n, seed=sd)
        for a in range(N_ACTIONS):
            true = mean(Z_ACTION[(START, a)])
            for name, got in (('one number (TD)', float(q[START, a])),
                              ('C51', mean(as_dist(probs[START, a], z))),
                              ('QR', mean(theta_to_dist(theta[START, a])))):
                errs[name].append(abs(got - true))
                signed[name].append(got - true)
    out = []
    for name, vals in errs.items():
        v, sg = np.array(vals), np.array(signed[name])
        out.append({'table': name,
                    'median |error|': round(float(np.median(v)), 3),
                    'mean |error|': round(float(v.mean()), 3),
                    'sem': round(float(v.std(ddof=1) / math.sqrt(len(v))), 3),
                    'worst': round(float(v.max()), 3),
                    'errors all the same sign': bool(np.all(sg > 0)
                                                     or np.all(sg < 0)),
                    'signed mean': round(float(sg.mean()), 3)})
    # the two actions inside one seed are not independent, so the comparison
    # that matters is the per-seed paired difference
    per_seed = {name: np.array(errs[name]).reshape(len(seeds), 2).mean(axis=1)
                for name in errs}
    d = per_seed['QR'] - per_seed['one number (TD)']
    return {'seeds': len(seeds), 'n': n, 'rows': out,
            'QR minus TD, paired by seed': round(float(d.mean()), 3),
            'its sem': round(float(d.std(ddof=1) / math.sqrt(len(d))), 3)}


# --------------------------------------------------------------------------- #
# the assertions this file has to survive                                      #
# --------------------------------------------------------------------------- #
def check():
    # the hand-written distributions really are distributions
    for key, d in Z_ACTION.items():
        assert abs(sum(d.values()) - 1.0) < 1e-12, key

    # and they really are the distributions the world produces
    emp = sampled_check(episodes=60_000, seed=7)
    assert emp['largest gap'] < 0.01, emp['largest gap']

    # the two routes tie in the mean and could not differ more in shape
    fast, slow = Z_ACTION[(START, 0)], Z_ACTION[(START, 1)]
    assert abs(mean(fast) - mean(slow)) < 1e-12
    assert w1(fast, slow) > 4.0, w1(fast, slow)
    assert cvar(fast, 0.2) < cvar(slow, 0.2) - 20.0

    # CVaR at level 1 is just the mean, and on a point mass it is the point
    assert abs(cvar(fast, 1.0) - mean(fast)) < 1e-9
    assert abs(cvar({-7.0: 1.0}, 0.3) + 7.0) < 1e-12
    # ... and it has to split an atom that straddles the cut-off, which the
    # "average the worst k samples" version silently gets wrong
    assert abs(cvar({-10.0: 0.5, 0.0: 0.5}, 0.8) - (-6.25)) < 1e-12

    # the two distances agree with their definitions on a case that can be
    # done by hand: two point masses 3 apart have |F - G| = 1 on a stretch of
    # width 3, so W1 = 3 and the Cramer distance is sqrt(3)
    assert w1({0.0: 1.0}, {3.0: 1.0}) == 3.0
    assert abs(cramer({0.0: 1.0}, {3.0: 1.0}) - math.sqrt(3.0)) < 1e-12
    # and a half-and-half against a point mass in the middle of it
    assert abs(w1({0.0: 0.5, 4.0: 0.5}, {2.0: 1.0}) - 2.0) < 1e-12

    # the projection keeps the mean while the support still reaches,
    # and stops keeping it the moment anything is clamped
    z_ok = support(51)
    assert abs(mean(as_dist(project(fast, z_ok), z_ok)) - mean(fast)) < 1e-9
    z_bad = support(51, vmin=-30.0)
    assert mean(as_dist(project(fast, z_bad), z_bad)) > mean(fast) + 1.0

    # the quantile reader agrees with the definition on a known case
    d = {-43.0: 0.1, -35.0: 0.1, -10.0: 0.4, -8.0: 0.4}
    assert quantile(d, 0.05) == -43.0 and quantile(d, 0.15) == -35.0
    assert quantile(d, 0.55) == -10.0 and quantile(d, 0.95) == -8.0

    # the asymmetric loss is what makes a quantile a quantile: at tau = 0.2
    # the true quantile has to beat both of its neighbours, and the squared
    # error has to prefer the mean to all three
    sample = [v for v, p in d.items() for _ in range(int(round(p * 100)))]
    pin = lambda th: sum(pinball(x - th, 0.2) for x in sample)
    assert pin(-35.0) < pin(-34.0) and pin(-35.0) < pin(-36.0)
    # the squared error prefers the mean to any of the atoms, which is the
    # other half of the same point
    sq = lambda th: sum((x - th) ** 2 for x in sample)
    assert all(sq(mean(d)) < sq(v) for v in d), [sq(v) for v in d]

    # and swapping the pinball loss for its Huber version pulls the estimate
    # off the quantile - the bias the article charges kappa with
    pin_err = hub_err = 0.0
    # taus strictly inside a step of the CDF, so the minimiser is a single
    # point: on a boundary the whole flat stretch minimises and any value in
    # it would be a correct answer
    for tau in (0.05, 0.3, 0.7):
        true = quantile(d, tau)
        pin_err += abs(fit_one_number(sample, 'pinball', lr=12.0, tau=tau)
                       - true)
        hub_err += abs(fit_one_number(sample, 'huber', lr=12.0, tau=tau,
                                      kappa=4.0) - true)
    assert pin_err < hub_err / 3.0, (pin_err, hub_err)
    assert huber_pinball(0.0, 0.5) == 0.0

    # the learners land on the right answer, on more than one seed - and on
    # the shape, not only on the mean, because the shape is the point
    for sd in (0, 1, 2):
        theta, _ = quantile_td(episodes=6000, seed=sd)
        row = theta[START, 0]
        assert abs(mean(theta_to_dist(row)) - mean(fast)) < 1.2, row
        probs, z = categorical_td(episodes=6000, n_atoms=21, seed=sd)
        got = as_dist(probs[START, 0], z)
        assert abs(mean(got) - mean(fast)) < 0.8, mean(got)
        assert w1(fast, got) < 1.5, w1(fast, got)
        assert abs(cvar(got, 0.2) - cvar(fast, 0.2)) < 2.5, cvar(got, 0.2)

    # the Huber width really is a bias: a wide band leaves the quantiles that
    # belong on the two good outcomes sitting further from both of them
    ks = kappa_study(episodes=6000)
    far = [r['how far they sit from either outcome'] for r in ks['rows']]
    assert far[0] < far[-1] / 3.0, far
    assert ks['rows'][0]['Wasserstein-1'] < ks['rows'][-1]['Wasserstein-1']

    # and there is no risk level at which the fast road is the better bet
    cr = crossover(steps=500)
    assert cr['any alpha where the fast road is strictly better'] == []
    assert cr['they are equal at alpha = 1']

    # and the risk-averse reading of a *learned* table still picks the safe
    # route, which is the whole claim of the day
    theta, _ = quantile_td(episodes=12000, n_quantiles=21, seed=0)
    learned = [theta_to_dist(theta[START, a]) for a in range(N_ACTIONS)]
    assert cvar(learned[1], 0.2) > cvar(learned[0], 0.2) + 10.0


# --------------------------------------------------------------------------- #
# the walkthrough                                                              #
# --------------------------------------------------------------------------- #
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


def bars(dist, width=46):
    """The distribution, drawn, because that is the whole point."""
    for v, p in sorted(dist.items()):
        n = int(round(p * width))
        print('    %7.1f  %-*s %.2f' % (v, width, '#' * n, p))
    print()


def main():
    t0 = time.perf_counter()

    # --------------------------------------------------------------- 1
    head(1, 'Two routes home, and the number that cannot tell them apart')
    table(the_tie(), ['from the start', 'mean return', 'worst case',
                      'P(worse than -20)', 'CVaR at 20%'])
    print('  the fast road')
    bars(Z_ACTION[(START, 0)])
    print('  the slow road')
    bars(Z_ACTION[(START, 1)])
    print('  Both routes are worth exactly %.1f on average, so every algorithm'
          % mean(Z_ACTION[(START, 0)]))
    print('  up to Day 76 is indifferent between them and the tie-break picks')
    print('  which one you drive.  One of them strands you one morning in')
    print('  five.  That is not a rounding error in the value - it is a fact')
    print('  about the return that a single number has no room to hold.\n')

    # --------------------------------------------------------------- 2
    head(2, 'The exact answer, so that everything below can be scored')
    emp = sampled_check(episodes=60_000, seed=1)
    table([{'return': v,
            'exact': emp['exact'].get(v, 0.0),
            'measured over %d episodes' % emp['episodes']:
                round(emp['sampled'].get(v, 0.0), 4)}
           for v in sorted(set(emp['exact']) | set(emp['sampled']))],
          ['return', 'exact',
           'measured over %d episodes' % emp['episodes']],
          title='the return distribution of the route the mean prefers')
    print('  The world is a DAG ending at home, so one backward pass writes')
    print('  the whole distribution down exactly: largest gap against %d'
          % emp['episodes'])
    print('  sampled episodes is %.4f.  Every number after this is scored'
          % emp['largest gap'])
    print('  against that, not against another estimate.\n')

    # --------------------------------------------------------------- 3
    head(3, 'What makes a quantile a quantile is the shape of the loss')
    ls = loss_study()
    table(ls['rows'], ['tau', 'squared error fits', 'pinball fits',
                       'Huber pinball fits', 'the true quantile'],
          title='one number fitted to the same %d returns, three ways'
                % ls['samples'])
    print('  Read the second column first: it is the same value on every row.')
    print('  A squared error has one minimiser and it is the mean (%.2f here,'
          % ls['sample mean'])
    print('  against a true %.2f), no matter what tau you asked for.  The'
          % ls['true mean'])
    print('  pinball loss charges tau for being under and 1 - tau for being')
    print('  over, and that asymmetry is the entire mechanism - it moves the')
    print('  minimiser to the point with tau of the mass below it.\n')

    # --------------------------------------------------------------- 4
    head(4, 'C51: pin the values to a grid, let the probabilities move')
    table(projection_study(), ['atoms', 'spacing', 'mean it reports',
                               'Wasserstein-1 error', 'Cramer error'],
          title='the exact distribution, projected onto a fixed support')
    print('  The projection splits each atom between its two neighbours in')
    print('  the proportion that keeps the mean, so the mean survives exactly')
    print('  at every resolution and only the shape blurs.\n')
    ns = narrow_support_study()
    table(ns, ['lowest atom',
                                   'reaches the real worst case',
                                   'fast road appears to be worth',
                                   'slow road appears to be worth',
                                   'it would now pick',
                                   'CVaR it reports for the fast road'],
          title='and what happens when the support does not reach far enough')
    print('  This is the one line of C51 that can quietly ruin the answer.')
    print('  Anything past the end of the support is clamped onto the end, so')
    bad = [r for r in ns if r['lowest atom'] == -30.0][0]
    print('  a floor of %.0f turns a %.0f morning into a %.0f one: the fast'
          % (bad['lowest atom'], V_MIN, bad['lowest atom']))
    print('  road now looks %.1f better than it is, the tie becomes a'
          % abs(bad['fast road appears to be worth'] - mean(Z_ACTION[(START, 0)])))
    print('  preference', end=' ')
    print('for the risky route, and the reported worst case is exactly')
    print('  the number you chose rather than anything the world ever did.\n')

    # --------------------------------------------------------------- 5
    head(5, 'QR-DQN: pin the probabilities, let the values move')
    ks = kappa_study()
    table(ks['rows'], ['kappa', 'lowest quantile', 'middle quantile',
                       'highest quantile', 'spread of the good quantiles',
                       'how far they sit from either outcome',
                       'Wasserstein-1'],
          title='11 quantiles; the true ones are %.1f, %.1f and %.1f'
                % (ks['true lowest'], ks['true middle'], ks['true highest']))
    print('  Turning C51 inside out removes the support and with it the')
    print('  clamping: the values are free, so nothing can fall off the end.')
    print('  The Huber width is not free, though.  Inside a band of width')
    print('  kappa the loss is a squared error, and a squared error returns')
    print('  a mean - so each quantile settles on its own weighted average of')
    print('  whatever is near it instead of on a value the world produces.')
    print('  %d of the 11 quantiles belong on the two good mornings, which are'
          % ks['quantiles that should sit on the two good outcomes'])
    print('  %.1f apart.  They do not collapse into one number; they turn'
          % ks['their true spread'])
    print('  into a ramp, and the distance from each of them to the nearer of')
    print('  the two real outcomes goes %.2f -> %.2f -> %.2f -> %.2f as kappa'
          % tuple(r['how far they sit from either outcome'] for r in ks['rows']))
    print('  goes %s.  W1 follows it.\n'
          % ' -> '.join(str(r['kappa']) for r in ks['rows']))

    # --------------------------------------------------------------- 6
    head(6, 'The same experience, three different tables')
    ln = learning_study()
    table(ln['rows'], ['from the start', 'true mean', 'one number (TD)',
                       'C51 mean', 'QR mean'],
          title='%d episodes, %d atoms or quantiles: the mean'
                % (ln['episodes'], ln['n']))
    table(ln['rows'], ['from the start', 'true CVaR 20%', 'C51 CVaR 20%',
                       'QR CVaR 20%', 'C51 Wasserstein-1', 'QR Wasserstein-1'],
          title='and the part only a distribution has')
    print('  All three recover the mean, which is the point: the extra')
    print('  machinery is not buying a better average.  What it buys is the')
    print('  bottom half of the second table - a method that keeps only the')
    print('  mean has no entry there at all.\n')
    res = resolution_study()
    long_col = 'QR with %dx the data' % res['longer']
    table(res['rows'], ['n', 'C51 floor (projection only)',
                        'C51 after learning', 'QR floor (quantiles only)',
                        'QR after learning', long_col],
          title='resolution, at a fixed budget of %d episodes'
                % res['episodes'])
    r21 = [r for r in res['rows'] if r['n'] == 21][0]
    hc = huber_control()
    print('  C51 improves with resolution and stays above its own projection')
    print('  floor, which is what it should do.  QR gets *worse* with')
    print('  resolution at this budget, and it is worth being careful about')
    print('  why.  Part of it is the budget: %dx the data takes 21 quantiles'
          % res['longer'])
    print('  from %.2f to %.2f.  But %.2f is still %.1fx QR\'s own floor of'
          % (r21['QR after learning'], r21[long_col], r21[long_col],
             r21[long_col] / r21['QR floor (quantiles only)']))
    print('  %.2f, and the rest is the Huber bias from section 5:'
          % r21['QR floor (quantiles only)'])
    table(hc['rows'], ['kappa', 'episodes', 'Wasserstein-1'],
          title='n = %d, whose floor is %.2f' % (hc['n'], hc['floor']))
    print('  changing one thing - kappa from 1.0 to 0.1 - buys more at this')
    print('  resolution than five times the data does.  More quantiles are')
    print('  not free either: each one is a number that has to be learned.\n')

    # --------------------------------------------------------------- 7
    head(7, 'Risk is a reweighting of numbers you already have')
    table(risk_study(), ['alpha', 'exact, fast road', 'exact, slow road',
                         'the exact choice', 'learned, fast road',
                         'learned, slow road', 'the learned choice'],
          title='CVaR at alpha: the average of the worst alpha of the outcomes')
    print('  Nothing is retrained between those rows.  CVaR at alpha is the')
    print('  average of the quantiles below alpha, so once the row exists,')
    print('  how cautious the agent is becomes a choice about which slice of')
    cr = crossover()
    print('  it to read.  The fast road is never the better choice under any')
    print('  amount of caution - a sweep over alpha finds %d levels where it'
          % len(cr['any alpha where the fast road is strictly better']))
    print('  is strictly better.  The two curves do not cross; they touch at')
    print('  alpha = 1, which is the mean, where the fast road merely ties.')
    print('  And at every level a cautious agent would actually use, the')
    print('  *learned* table makes the same call as the exact one - at alpha')
    print('  = 1 it does not, because there it is choosing between two')
    print('  numbers that are supposed to be equal.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Does learning the distribution make the average better?')
    mq = mean_quality()
    table(mq['rows'], ['table', 'median |error|', 'mean |error|', 'sem',
                       'worst', 'errors all the same sign', 'signed mean'],
          title='error in the mean at the start, %d seeds x 2 actions, n = %d'
                % (mq['seeds'], mq['n']))
    print('  No.  C51 is indistinguishable from plain TD.  QR is worse, and')
    print('  the last two columns say what kind of worse: every one of its')
    print('  %d errors has the same sign, so this is a bias and not noise -'
          % (2 * mq['seeds']))
    print('  the mean of a row of Huber-fitted quantiles is not an unbiased')
    print('  mean.  Paired by seed, QR - TD is %.2f with a standard error of'
          % mq['QR minus TD, paired by seed'])
    print('  %.2f.  On a table, a distribution is extra information, not a'
          % mq['its sem'])
    print('  better estimator.  The deep-RL results that made these methods')
    print('  famous are on networks, where the richer target is also a richer')
    print('  training signal for a shared body of weights - a different')
    print('  claim, and not one this file can test.\n')

    # --------------------------------------------------------------- 9
    head(9, 'Four ways this goes wrong quietly')
    print('  1. A support that does not reach.  Section 4: a floor of -30')
    print('     deletes the tail, moves the mean, and flips the decision -')
    print('     and every histogram it prints still sums to one.\n')
    print('  2. A Huber width larger than the gaps you care about.')
    blur = [r for r in ks['rows'] if r['kappa'] == 4.0][0]
    print('     Section 5: at kappa = 4 the quantiles that belong on the two')
    print('     good mornings sit %.2f away from the nearer of them on'
          % blur['how far they sit from either outcome'])
    print('     average, against %.2f at kappa = 0.1.\n'
          % ks['rows'][0]['how far they sit from either outcome'])
    print('  3. Reading CVaR off the worst k samples.  On a discrete')
    print('     distribution the cut-off usually falls inside an atom, and')
    print('     the atom has to be split - otherwise the number quietly')
    print('     becomes CVaR at whatever level the atom boundary happens to')
    print('     sit at.\n')
    print('  4. Expecting a better mean.  Section 8: that is not what this')
    print('     buys, and a benchmark that only scores the mean will show')
    print('     these methods as a rounding error or worse.\n')

    # --------------------------------------------------------------- 10
    head(10, 'Where this sits')
    print("""    what is new        Z(s, a), a whole distribution, where Day 76
                       kept Q(s, a), one number.  Two parameterisations:
                       fixed values with learned probabilities (C51), and
                       fixed probabilities with learned values (QR).

    what carries over  the Bellman update, unchanged in shape: a reward
                       arrives, the rest is shifted and scaled by gamma,
                       and the result replaces what was there.

    what it is for     the tail.  "What is the average outcome" and "how
                       bad is the bad case" are different questions, and
                       only one of them fits in a single number.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
