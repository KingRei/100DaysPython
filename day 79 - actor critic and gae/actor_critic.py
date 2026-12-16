"""Day 79 - A2C and GAE: replacing the return in the policy gradient with
something a critic predicts, and what that costs.

Run it:  python actor_critic.py

Day 78 weighted each step by G_t, the return actually collected from there
on.  That is unbiased and very noisy.  Today a second table - the critic -
predicts the return instead, and the weight becomes an *advantage* built
out of its predictions.  GAE is the dial between the two extremes.

The world is Day 73's grid again, for one reason: the true policy gradient
can be solved for exactly, so the bias this introduces is not estimated
here, it is computed in closed form.
"""
import time

import numpy as np

# --------------------------------------------------------------------------- #
# the world: Russell & Norvig's 4x3 grid (AIMA figure 17.1), as on Day 73      #
# --------------------------------------------------------------------------- #
ROWS, COLS = 3, 4
WALLS = {(1, 1)}
GOAL, TRAP, START = (0, 3), (1, 3), (2, 0)
TERMINAL = {GOAL, TRAP}
GOAL_REWARD, TRAP_REWARD, STEP_COST = 1.0, -1.0, -0.04
SLIP = 0.2                       # 80% where you meant to go, 10% either side
GAMMA = 1.0                      # episodes end, so nothing is discounted
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ANAMES = ['up', 'right', 'down', 'left']
ARROWS = ['^', '>', 'v', '<']

NT = [(r, c) for r in range(ROWS) for c in range(COLS)
      if (r, c) not in WALLS and (r, c) not in TERMINAL]
SID = {s: i for i, s in enumerate(NT)}
N_S, N_A = len(NT), 4
START_ID = SID[START]


def move(s, a):
    dr, dc = ACTIONS[a]
    nxt = (s[0] + dr, s[1] + dc)
    if not (0 <= nxt[0] < ROWS and 0 <= nxt[1] < COLS) or nxt in WALLS:
        return s
    return nxt


def transition(s, a, slip=SLIP):
    out = {}
    for b, p in ((a, 1 - slip), ((a - 1) % 4, slip / 2), ((a + 1) % 4, slip / 2)):
        nxt = move(s, b)
        out[nxt] = out.get(nxt, 0.0) + p
    return sorted(out.items())


def reward(nxt):
    if nxt == GOAL:
        return GOAL_REWARD
    if nxt == TRAP:
        return TRAP_REWARD
    return STEP_COST


def build():
    P = np.zeros((N_S, N_A, N_S))
    R = np.zeros((N_S, N_A))
    sample = [[None] * N_A for _ in range(N_S)]
    for s in NT:
        i = SID[s]
        for a in range(N_A):
            cum, nxt_ids, rews = [], [], []
            acc = 0.0
            for nxt, p in transition(s, a):
                r = reward(nxt)
                R[i, a] += p * r
                if nxt not in TERMINAL:
                    P[i, a, SID[nxt]] += p
                acc += p
                cum.append(acc)
                nxt_ids.append(-1 if nxt in TERMINAL else SID[nxt])
                rews.append(r)
            sample[i][a] = (cum, nxt_ids, rews)
    return P, R, sample


P, R, SAMPLE = build()
EYE = np.eye(N_S)


# --------------------------------------------------------------------------- #
# the policy, and the gradient it is being pushed by (Day 78, unchanged)       #
# --------------------------------------------------------------------------- #
def softmax(theta):
    z = theta - theta.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def evaluate(theta, gamma=GAMMA):
    """Everything exact about this policy, by linear algebra - no sampling."""
    pi = softmax(theta)
    Ppi = np.einsum('sa,sat->st', pi, P)
    rpi = (pi * R).sum(axis=1)
    M = EYE - gamma * Ppi
    V = np.linalg.solve(M, rpi)
    Q = R + gamma * P @ V
    adv = Q - V[:, None]
    e0 = np.zeros(N_S)
    e0[START_ID] = 1.0
    visits = np.linalg.solve(M.T, e0)
    grad = visits[:, None] * pi * adv
    return dict(pi=pi, V=V, Q=Q, adv=adv, visits=visits, grad=grad,
                J=V[START_ID], Ppi=Ppi)


def grad_from_advantage(theta, A, gamma=GAMMA):
    """The same policy gradient with A(s, a) swapped for anything else.

    Every estimator today is `sum_t w_t * grad log pi`, and in expectation
    that is this expression with w's own conditional mean in place of A.
    So comparing estimators is comparing the table that goes in here.

    The `- mean_a` is not cosmetic: grad log pi carries a `-pi(b|s)` term,
    which subtracts the policy's own average of whatever is handed in.
    That single line is why anything constant across the actions of a
    square - including a critic that is simply wrong by a fixed amount
    there - cannot move the gradient at all.
    """
    ex = evaluate(theta, gamma)
    pi = ex['pi']
    centred = A - (pi * A).sum(axis=1, keepdims=True)
    return ex['visits'][:, None] * pi * centred


def value_iteration(tol=1e-13, max_sweeps=5000):
    V = np.zeros(N_S)
    for _ in range(max_sweeps):
        Vn = (R + GAMMA * P @ V).max(axis=1)
        if np.abs(Vn - V).max() < tol:
            return Vn
        V = Vn
    return V


def warm(steps=10, lr=2.0):
    """A policy part-way through training, reached without any sampling."""
    theta = np.zeros((N_S, N_A))
    for _ in range(steps):
        theta = theta + lr * evaluate(theta)['grad']
    return theta


# --------------------------------------------------------------------------- #
# 1. the ladder of advantage estimators, and GAE as the dial between them      #
# --------------------------------------------------------------------------- #
def td_residual(theta, Vhat, gamma=GAMMA):
    """D(s, a) = R(s, a) + gamma * E[Vhat(s')] - Vhat(s), one per (s, a).

    Terminal successors are simply absent from P, which is the same thing
    as bootstrapping zero when an episode ends - the single most common
    place this gets written wrong.
    """
    return R + gamma * P @ Vhat - Vhat[:, None]


def lambda_advantage(theta, Vhat, lam, gamma=GAMMA):
    """E[ GAE(lambda) advantage | s, a ], exactly, by solving for it.

    GAE is sum_l (gamma*lam)^l delta_{t+l}, so its conditional mean obeys
        A_hat(s, a) = D(s, a) + gamma*lam * E_{s', a'} A_hat(s', a')
    which is a linear system in 9 unknowns once a' is averaged out.  No
    sampling is involved, so the bias below is a computed number and not
    an estimated one.
    """
    ex = evaluate(theta, gamma)
    pi, Ppi = ex['pi'], ex['Ppi']
    D = td_residual(theta, Vhat, gamma)
    d_pi = (pi * D).sum(axis=1)
    u = np.linalg.solve(EYE - gamma * lam * Ppi, d_pi)
    return D + gamma * lam * (P @ u)


def nstep_advantage(theta, Vhat, n, gamma=GAMMA):
    """E[ the n-step advantage | s, a ], exactly, for comparison with GAE."""
    ex = evaluate(theta, gamma)
    pi, Ppi = ex['pi'], ex['Ppi']
    D = td_residual(theta, Vhat, gamma)
    d_pi = (pi * D).sum(axis=1)
    acc = d_pi.copy()                       # the l = 1 term of the sum
    power = np.eye(N_S)
    for _ in range(n - 2):
        power = power @ (gamma * Ppi)
        acc = acc + power @ d_pi
    return D + gamma * (P @ acc) if n > 1 else D


def gae_is_a_mixture(theta, Vhat, lam, upto=400, gamma=GAMMA):
    """GAE(lambda) is (1-lambda) * sum_n lambda^(n-1) * (the n-step one).

    Checked here rather than asserted from the paper: the two tables agree
    to machine precision once the tail is long enough.
    """
    mix = np.zeros((N_S, N_A))
    for n in range(1, upto + 1):
        mix = mix + (1 - lam) * lam ** (n - 1) * nstep_advantage(
            theta, Vhat, n, gamma)
    return mix


# --------------------------------------------------------------------------- #
# 2. critics of a chosen quality, so the bias can be dialled                   #
# --------------------------------------------------------------------------- #
def critic(theta, err=0.0, seed=0, kind='noise', gamma=GAMMA):
    """A critic that is wrong by a controlled amount.

    `kind='noise'`  V_pi plus zero-mean noise of size `err`
    `kind='flat'`   the same number everywhere (the average value)
    `kind='zero'`   all zeros, which is where a fresh critic starts
    """
    ex = evaluate(theta, gamma)
    V = ex['V']
    if kind == 'zero':
        return np.zeros(N_S)
    if kind == 'flat':
        return np.full(N_S, float(ex['visits'] @ V / ex['visits'].sum()))
    rng = np.random.default_rng(seed)
    e = rng.normal(size=N_S)
    e -= e.mean()
    e = e / np.linalg.norm(e) * err * np.sqrt(N_S)
    return V + e


def bias_study(theta, lams=(0.0, 0.5, 0.9, 0.95, 0.99, 1.0),
               errs=(0.0, 0.05, 0.2), seed=0):
    """How far the *expected* gradient moves, as a fraction of the real one.

    Every number here is exact: no episodes are drawn anywhere.
    """
    ex = evaluate(theta)
    gstar = ex['grad']
    gnorm = np.linalg.norm(gstar)
    rows = []
    for err in errs:
        Vhat = critic(theta, err=err, seed=seed)
        rel = []
        for lam in lams:
            A = lambda_advantage(theta, Vhat, lam)
            g = grad_from_advantage(theta, A)
            rel.append(float(np.linalg.norm(g - gstar) / gnorm))
        rows.append(dict(err=err,
                         critic_rms=float(np.sqrt(np.mean((Vhat - ex['V']) ** 2))),
                         rel=rel))
    return dict(lams=list(lams), rows=rows, gnorm=float(gnorm))


# --------------------------------------------------------------------------- #
# 3. sampling: the same estimators, drawn from episodes                        #
# --------------------------------------------------------------------------- #
def cumulative(pi):
    """Plain Python lists - the inner sampling loop runs millions of times."""
    return np.cumsum(pi, axis=1).tolist()


def episode(pi_cum, rng, cap=4000, time_limit=None):
    """One episode.  Returns (states, actions, rewards, ended_by_itself).

    `time_limit` cuts the episode off without the world having ended, which
    is the distinction Day 71 spent a whole section on and which the next
    section measures the price of.
    """
    s = START_ID
    states, actions, rewards = [], [], []
    limit = cap if time_limit is None else min(cap, time_limit)
    for _ in range(limit):
        u = rng.random()
        row = pi_cum[s]
        a = 0
        while a < N_A - 1 and row[a] < u:
            a += 1
        cum, nxt_ids, rews = SAMPLE[s][a]
        v = rng.random()
        k = 0
        while cum[k] < v:
            k += 1
        states.append(s)
        actions.append(a)
        rewards.append(rews[k])
        s = nxt_ids[k]
        if s < 0:
            return states, actions, rewards, True, -1
    return states, actions, rewards, False, s


def gae(states, rewards, Vhat, lam, last_state, done, gamma=GAMMA,
        bootstrap_cut=True):
    """The advantages, by the backward recursion GAE is usually written as.

    `done` says the world ended; otherwise the episode was cut off and the
    value of where it stopped still has to be added back.  Passing
    `bootstrap_cut=False` is the bug, kept here so it can be measured.
    """
    T = len(rewards)
    out = np.empty(T)
    acc = 0.0
    nxt_v = 0.0
    if not done and bootstrap_cut:
        nxt_v = Vhat[last_state]
    for t in range(T - 1, -1, -1):
        delta = rewards[t] + gamma * nxt_v - Vhat[states[t]]
        acc = delta + gamma * lam * acc
        out[t] = acc
        nxt_v = Vhat[states[t]]
    return out


def sample_stats(theta, Vhat, lams, n=30_000, seed=1, batch=32,
                 time_limit=None, bootstrap_cut=True):
    """Spread and direction of the GAE estimator, one column per lambda."""
    ex = evaluate(theta)
    pi = ex['pi']
    pi_cum = cumulative(pi)
    gstar = ex['grad']
    gnorm = np.linalg.norm(gstar)
    K = len(lams)
    rng = np.random.default_rng(seed)
    S1 = np.zeros((K, N_S, N_A))
    S2 = np.zeros((K, N_S, N_A))
    uphill_one = np.zeros(K)
    batch_sum = np.zeros((K, N_S, N_A))
    uphill_batch, n_batches = np.zeros(K), 0
    lengths, cut = 0, 0
    kidx = np.arange(K)[:, None]

    for i in range(n):
        st, at, rw, done, last = episode(pi_cum, rng, time_limit=time_limit)
        cut += (not done)
        lengths += len(st)
        W = np.stack([gae(st, rw, Vhat, lam, last, done,
                          bootstrap_cut=bootstrap_cut) for lam in lams])
        st_a = np.asarray(st)
        at_a = np.asarray(at)
        g = np.zeros((K, N_S, N_A))
        np.add.at(g, (kidx, st_a[None, :], at_a[None, :]), W)
        c = np.zeros((K, N_S))
        np.add.at(c, (kidx, st_a[None, :]), W)
        g -= c[:, :, None] * pi[None, :, :]
        S1 += g
        S2 += g * g
        flat = g.reshape(K, -1)
        uphill_one += (flat @ gstar.ravel()) > 0
        batch_sum += g
        if (i + 1) % batch == 0:
            uphill_batch += (batch_sum.reshape(K, -1) @ gstar.ravel()) > 0
            n_batches += 1
            batch_sum[:] = 0.0

    mean = S1 / n
    var = S2 / n - mean * mean
    rows = []
    for k, lam in enumerate(lams):
        sem_vec = np.sqrt(np.maximum(var[k], 0) / n)
        gap = np.linalg.norm(mean[k] - gstar)
        rows.append(dict(
            lam=lam,
            measured_bias=float(gap),
            bias_in_sems=float(gap / max(np.linalg.norm(sem_vec), 1e-300)),
            total_var=float(var[k].sum()),
            rel_sd=float(np.sqrt(var[k].sum()) / gnorm),
            episodes_to_match=float(var[k].sum()) / gnorm ** 2,
            uphill_one=uphill_one[k] / n,
            uphill_batch=uphill_batch[k] / max(n_batches, 1),
            mean=mean[k].copy(),
            sem_norm=float(np.linalg.norm(sem_vec))))
    return dict(rows=rows, gnorm=float(gnorm), mean_len=lengths / n,
                cut=cut, n=n, batch=batch)


def tradeoff(theta, Vhat, lams, n=30_000, seed=1):
    """Bias (exact) and spread (sampled) side by side, plus what they cost.

    A batch of m episodes has expected squared error bias^2 + var/m, so the
    m at which that falls to one gradient-length is var / (|g|^2 - bias^2),
    and there is no such m once the bias alone is already that large.
    """
    ex = evaluate(theta)
    gstar = ex['grad']
    g2 = float(gstar @ gstar.T.ravel()) if False else float((gstar ** 2).sum())
    st = sample_stats(theta, Vhat, lams, n=n, seed=seed)
    rows = []
    for k, lam in enumerate(lams):
        A = lambda_advantage(theta, Vhat, lam)
        bias = float(np.linalg.norm(grad_from_advantage(theta, A) - gstar))
        var = st['rows'][k]['total_var']
        room = g2 - bias ** 2
        rows.append(dict(lam=lam, bias=bias, rel_bias=bias / np.sqrt(g2),
                         var=var, rel_sd=st['rows'][k]['rel_sd'],
                         episodes=(var / room if room > 0 else float('inf')),
                         uphill_batch=st['rows'][k]['uphill_batch'],
                         measured_bias=st['rows'][k]['measured_bias'],
                         bias_in_sems=st['rows'][k]['bias_in_sems']))
    return dict(rows=rows, gnorm=float(np.sqrt(g2)), mean_len=st['mean_len'],
                n=n)


# --------------------------------------------------------------------------- #
# 4. A2C: the critic has to be learned at the same time                        #
# --------------------------------------------------------------------------- #
def a2c(lam, lr, seed, episodes=1200, batch=10, critic_lr=0.15, theta0=None,
        time_limit=None, bootstrap_cut=True, normalise=False,
        critic_first=False, track_every=0, gamma=GAMMA):
    """One training run.  Returns the exact J of the policy it ends with.

    The critic is a plain table updated towards the lambda-return, which is
    `advantage + Vhat(s)` - the same quantity the actor was just handed, so
    nothing extra has to be computed.
    """
    theta = np.zeros((N_S, N_A)) if theta0 is None else theta0.copy()
    Vhat = np.zeros(N_S)
    rng = np.random.default_rng(seed)
    curve = []
    done_eps = 0
    while done_eps < episodes:
        pi = softmax(theta)
        pi_cum = cumulative(pi)
        eps = []
        for _ in range(batch):
            st, at, rw, done, last = episode(pi_cum, rng, time_limit=time_limit)
            eps.append((np.asarray(st), np.asarray(at), rw, done, last))
        done_eps += batch

        def advantages(V):
            return [gae(st, rw, V, lam, last, done, gamma=gamma,
                        bootstrap_cut=bootstrap_cut)
                    for st, _, rw, done, last in eps]

        if critic_first:                      # the wrong order, measured below
            Vhat = fit_critic(Vhat, eps, advantages(Vhat), critic_lr)
        adv = advantages(Vhat)
        if normalise:
            flat = np.concatenate(adv)
            m, sd = flat.mean(), flat.std()
            adv = [(a - m) / (sd + 1e-8) for a in adv]
        g = np.zeros((N_S, N_A))
        for (st, at, _, _, _), w in zip(eps, adv):
            np.add.at(g, (st, at), w)
            c = np.zeros(N_S)
            np.add.at(c, st, w)
            g -= c[:, None] * pi
        theta = theta + lr * (g / batch)
        if not critic_first:
            Vhat = fit_critic(Vhat, eps, adv if not normalise
                              else advantages(Vhat), critic_lr)
        if track_every and done_eps % track_every == 0:
            curve.append((done_eps, evaluate(theta)['J'],
                          float(np.sqrt(np.mean(
                              (Vhat - evaluate(theta)['V']) ** 2)))))
    return theta, Vhat, curve


def fit_critic(Vhat, eps, adv, alpha):
    """Move Vhat towards the lambda-return, one batch at a time."""
    tot = np.zeros(N_S)
    cnt = np.zeros(N_S)
    for (st, _, _, _, _), w in zip(eps, adv):
        np.add.at(tot, st, w + Vhat[st])      # the target
        np.add.at(cnt, st, 1.0)
    hit = cnt > 0
    out = Vhat.copy()
    out[hit] += alpha * (tot[hit] / cnt[hit] - Vhat[hit])
    return out


LAMS = (0.0, 0.5, 0.9, 0.95, 1.0)
# The first version of this grid stopped at 3.0, and every lambda < 1 was
# still improving there - so "they all take 3" was the edge of the sweep
# talking, not the estimator.  It now runs until each one actually breaks.
LRS = (0.03, 0.1, 0.3, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0)


def tuned(lam, lrs=LRS, seeds=8, episodes=1200, tune_seeds=4, **kw):
    """Each lambda gets its own best step size, swept on separate seeds."""
    sweep, sweep_js = [], []
    for lr in lrs:
        js = [evaluate(a2c(lam, lr, s, episodes=episodes, **kw)[0])['J']
              for s in range(100, 100 + tune_seeds)]
        sweep.append(float(np.mean(js)))
        sweep_js.append([float(j) for j in js])
    lr = lrs[int(np.argmax(sweep))]
    js, crit = [], []
    for s in range(seeds):
        th, Vh, _ = a2c(lam, lr, s, episodes=episodes, **kw)
        ex = evaluate(th)
        js.append(float(ex['J']))
        crit.append(float(np.sqrt(np.mean((Vh - ex['V']) ** 2))))
    return dict(lam=lam, lr=lr, sweep=sweep, sweep_js=sweep_js, js=js,
                sweep_median=[float(np.median(x)) for x in sweep_js],
                median=float(np.median(js)), mean=float(np.mean(js)),
                sem=float(np.std(js, ddof=1) / np.sqrt(len(js))),
                critic_rms=float(np.median(crit)),
                stuck=int(sum(j < 0.65 for j in js)))


def learning_study(lams=LAMS, seeds=8, episodes=1200):
    return dict(rows=[tuned(l, seeds=seeds, episodes=episodes) for l in lams],
                lrs=list(LRS), seeds=seeds, episodes=episodes)


# --------------------------------------------------------------------------- #
# 5. four ways this goes wrong without an error message                        #
# --------------------------------------------------------------------------- #
def truncation_study(theta, Vhat, lam=0.95, limits=(6, 10, 20, None),
                     n=20_000, seed=4, control_limit=6):
    """Cutting an episode on a clock is not the world ending.

    Day 71 measured this inside a value estimate; here it lands inside the
    gradient, because the advantage of the last step is computed as if the
    future were worth zero.
    """
    rows = []
    for lim in limits:
        good = sample_stats(theta, Vhat, (lam,), n=n, seed=seed,
                            time_limit=lim, bootstrap_cut=True)['rows'][0]
        bad = sample_stats(theta, Vhat, (lam,), n=n, seed=seed,
                           time_limit=lim, bootstrap_cut=False)['rows'][0]
        st = sample_stats(theta, Vhat, (lam,), n=2000, seed=seed,
                          time_limit=lim)
        rows.append(dict(limit=lim, cut=st['cut'] / 2000,
                         bias_ok=good['measured_bias'],
                         sems_ok=good['bias_in_sems'],
                         bias_bug=bad['measured_bias'],
                         sems_bug=bad['bias_in_sems'],
                         up_ok=good['uphill_batch'],
                         up_bug=bad['uphill_batch']))
    # the control for the tightest clock: with a *correct* critic the only
    # bias a bootstrapped cut-off can leave is the changed visit
    # distribution, so this isolates "the clock moved you" from "the critic
    # was wrong"
    exact = sample_stats(theta, evaluate(theta)['V'], (lam,), n=n, seed=seed,
                         time_limit=control_limit,
                         bootstrap_cut=True)['rows'][0]
    return dict(rows=rows, lam=lam, control_limit=control_limit,
                control_bias=exact['measured_bias'],
                control_sems=exact['bias_in_sems'],
                gnorm=float(np.linalg.norm(evaluate(theta)['grad'])))


def order_study(lam=0.95, seeds=8, episodes=1200, lrs=LRS):
    """Fitting the critic on the batch it is about to be subtracted from."""
    honest = tuned(lam, lrs=lrs, seeds=seeds, episodes=episodes)
    first = tuned(lam, lrs=lrs, seeds=seeds, episodes=episodes,
                  critic_first=True)
    return dict(honest=honest, critic_first=first, lam=lam)


def normalise_study(lam=0.95, seeds=8, episodes=1200, lrs=LRS):
    """Dividing the advantages by their own spread, per batch."""
    plain = tuned(lam, lrs=lrs, seeds=seeds, episodes=episodes)
    norm = tuned(lam, lrs=lrs, seeds=seeds, episodes=episodes, normalise=True)
    return dict(plain=plain, normalised=norm, lam=lam)


def gamma_vs_lambda(theta, gammas=(0.5, 0.9, 0.99, 1.0)):
    """One of these two dials changes the answer; the other never does.

    lambda: with a correct critic the expected gradient is the same table
    for every value of it, to machine precision.
    gamma: a different discount is a different problem, with a different
    optimal policy.
    """
    ex = evaluate(theta)
    base = grad_from_advantage(theta, lambda_advantage(theta, ex['V'], 1.0))
    lam_gap = max(
        float(np.abs(grad_from_advantage(
            theta, lambda_advantage(theta, ex['V'], l)) - base).max())
        for l in (0.0, 0.3, 0.6, 0.9, 1.0))
    rows = []
    for g in gammas:
        V = np.zeros(N_S)
        for _ in range(20_000):
            Vn = (R + g * P @ V).max(axis=1)
            if np.abs(Vn - V).max() < 1e-13:
                break
            V = Vn
        pol = (R + g * P @ V).argmax(axis=1)
        rows.append(dict(gamma=g, V_start=float(V[START_ID]),
                         policy=''.join(ARROWS[a] for a in pol)))
    changed = len({r['policy'] for r in rows})
    return dict(lam_gap=lam_gap, rows=rows, distinct_policies=changed)


# --------------------------------------------------------------------------- #
# checks                                                                       #
# --------------------------------------------------------------------------- #
def check():
    rng = np.random.default_rng(11)

    # Everything that compares a sampled estimator with an exact one assumes
    # GAMMA == 1: `evaluate` builds the gradient from the discounted
    # occupancy while `sample_stats` sums w_t * grad log pi with no gamma^t
    # in front.  They agree only here, and nothing else in this file guards
    # it, so it is guarded here.
    assert GAMMA == 1.0, 'the sampled and exact gradients only match at gamma = 1'
    theta = warm(10)
    ex = evaluate(theta)

    # the world is still Day 73's world
    assert abs(value_iteration()[START_ID] - 0.7453) < 5e-5

    # the exact gradient is the derivative of J
    th2 = rng.normal(size=(N_S, N_A)) * 0.7
    g = evaluate(th2)['grad']
    eps = 1e-6
    worst = 0.0
    for i in range(N_S):
        for j in range(N_A):
            hi, lo = th2.copy(), th2.copy()
            hi[i, j] += eps
            lo[i, j] -= eps
            fd = (evaluate(hi)['J'] - evaluate(lo)['J']) / (2 * eps)
            worst = max(worst, abs(fd - g[i, j]))
    assert worst < 1e-7, worst

    # handing the true advantage to the generic form reproduces it
    assert np.abs(grad_from_advantage(theta, ex['adv']) - ex['grad']).max() < 1e-14

    # a correct critic is unbiased at every lambda
    for lam in (0.0, 0.25, 0.5, 0.9, 1.0):
        A = lambda_advantage(theta, ex['V'], lam)
        assert np.abs(A - ex['adv']).max() < 1e-12, lam
        assert np.abs(grad_from_advantage(theta, A) - ex['grad']).max() < 1e-14

    # at lambda = 1 *any* critic error is only a baseline
    for err in (0.1, 0.5, 2.0):
        Vh = critic(theta, err=err, seed=3)
        A1 = lambda_advantage(theta, Vh, 1.0)
        assert np.abs(A1 - (ex['adv'] - (Vh - ex['V'])[:, None])).max() < 1e-12
        assert np.abs(grad_from_advantage(theta, A1) - ex['grad']).max() < 1e-14
    # ... and below 1 it is not
    Vh = critic(theta, err=0.2, seed=3)
    A0 = lambda_advantage(theta, Vh, 0.0)
    assert np.linalg.norm(grad_from_advantage(theta, A0) - ex['grad']) \
        > 0.5 * np.linalg.norm(ex['grad'])

    # GAE is the exponentially weighted average of the n-step advantages
    for lam in (0.3, 0.7, 0.9):
        assert np.abs(lambda_advantage(theta, Vh, lam)
                      - gae_is_a_mixture(theta, Vh, lam)).max() < 1e-10, lam
    assert np.abs(nstep_advantage(theta, Vh, 1)
                  - td_residual(theta, Vh)).max() == 0.0

    # the sampled estimator really does have the mean that was solved for
    st = sample_stats(theta, Vh, (0.0, 1.0), n=20_000, seed=7)
    for k, lam in enumerate((0.0, 1.0)):
        want = grad_from_advantage(theta, lambda_advantage(theta, Vh, lam))
        got = st['rows'][k]
        # the sampled mean lands on the table that was solved for
        off = float(np.linalg.norm(got['mean'] - want)) / got['sem_norm']
        assert off < 4.0, (lam, off)
    assert st['cut'] == 0

    # GAE(1) is exactly Day 78's value-baseline weight: G_t - Vhat(s_t)
    pi_cum = cumulative(ex['pi'])
    r2 = np.random.default_rng(5)
    stt, _, rw, done, last = episode(pi_cum, r2)
    a1 = gae(stt, rw, Vh, 1.0, last, done)
    G = np.cumsum(rw[::-1])[::-1]
    assert np.abs(a1 - (G - Vh[np.asarray(stt)])).max() < 1e-12

    # lambda never changes the thing being estimated; gamma always does
    gl = gamma_vs_lambda(theta)
    assert gl['lam_gap'] < 1e-14, gl['lam_gap']
    assert gl['distinct_policies'] > 1


def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72)


def main():
    t0 = time.perf_counter()
    np.set_printoptions(precision=4, suppress=True, linewidth=100)
    theta = warm(10)
    ex = evaluate(theta)
    Vstar = value_iteration()[START_ID]

    # --------------------------------------------------------------- 1
    head(1, 'The return in the gradient, replaced by a prediction of it')
    print('    Day 78 weighted step t by G_t, the return actually collected')
    print('    from there on.  Unbiased, and noisy: 366 episodes before the')
    print('    estimate was as large as the gradient, or 148 once the square')
    print('    average V(s) was subtracted from it.  (Those are Day 78\'s')
    print('    "reward to go" and "+ value baseline" rows; today\'s lambda = 1')
    print('    is the second of the two.)')
    print()
    print('    Today a second table - the critic - predicts that return, and')
    print('    the weight is built from its predictions instead:')
    print()
    print('        one step      A = r + gamma*V(s\') - V(s)')
    print('        n steps       A = r_1 + ... + gamma^n V(s_n) - V(s)')
    print('        all the way   A = G_t - V(s_t)        <- Day 78\'s baseline')
    print()
    print('    GAE is the dial between them, written as one line:')
    print()
    print('        A_t = delta_t + gamma*lambda * A_{t+1},   delta_t = r + gamma*V(s\') - V(s)')
    print()
    print('    lambda = 0 is the first row, lambda = 1 is the last, and it is')
    print('    the same lambda as Day 74 - only now the weighted average is')
    print('    being taken over *advantages* inside a gradient, rather than')
    print('    over returns inside a value estimate.')
    print()
    print('    The world is Day 73\'s grid again, for one reason: the true')
    print('    gradient can be solved for, so the bias introduced below is')
    print('    not estimated, it is computed.  J at the policy used for the')
    print('    measurements is %.4f, the best possible is %.4f.'
          % (ex['J'], Vstar))

    # --------------------------------------------------------------- 2
    head(2, 'GAE is the exponentially weighted average of the n-step ones')
    Vh = critic(theta, err=0.2, seed=3)
    print('    Not quoted from the paper - checked.  With a critic whose rms')
    print('    error is %.2f, the largest disagreement between GAE(lambda)'
          % float(np.sqrt(np.mean((Vh - ex['V']) ** 2))))
    print('    and (1-lambda) * sum_n lambda^(n-1) * A^(n) is:\n')
    for lam in (0.3, 0.7, 0.9):
        gap = float(np.abs(lambda_advantage(theta, Vh, lam)
                           - gae_is_a_mixture(theta, Vh, lam)).max())
        print('        lambda = %.1f   %.2e' % (lam, gap))
    print()
    print('    So lambda is a weighting over horizons, not a horizon.  Every')
    print('    n-step estimator is in there; lambda only says how much.')

    # --------------------------------------------------------------- 3
    head(3, 'What the critic costs, exactly')
    bs = bias_study(theta)
    print('    The conditional mean of GAE(lambda) satisfies a linear system,')
    print('    so the expected gradient can be solved for and compared with')
    print('    the true one.  No episodes are drawn in this table at all.\n')
    print('    %-22s %s' % ('critic rms error',
                            ' '.join('%8s' % ('lam ' + ('%g' % l))
                                     for l in bs['lams'])))
    for r in bs['rows']:
        print('    %-22.3f %s' % (r['critic_rms'],
                                  ' '.join('%8.3f' % x for x in r['rel'])))
    print()
    print('    Each cell is how far the *expected* gradient moves, as a')
    print('    fraction of the true gradient\'s own length.  Three things:')
    print()
    print('    Two of these zeros are identities rather than small numbers.')
    print('    A correct critic is unbiased at every lambda (the first row;')
    print('    check() asserts it to 1e-12, and the residual is 2e-15).')
    print()
    print('    **lambda = 1 is unbiased for any critic at all**, however')
    print('    wrong - the last column is zero in every row, to the same')
    print('    2e-15, which is floating point rather than luck.')
    print('    The reason is Day 78\'s identity: at lambda = 1 the advantages')
    print('    telescope to G_t - Vhat(s_t), so a wrong critic shifts every')
    print('    action in a square by the same amount, and anything constant')
    print('    across a square\'s actions multiplies into zero.')
    print()
    worst = bs['rows'][-1]
    print('    Below 1 that protection is gone, and it goes fast.  With an')
    print('    rms error of %.2f - against values that live between %.2f and'
          % (worst['critic_rms'], ex['V'].min()))
    print('    %.2f - lambda = 0 moves the expected gradient by %.0f%% of its'
          % (ex['V'].max(), 100 * worst['rel'][0]))
    print('    own length.  It is not noisy there; it points somewhere else.')

    # --------------------------------------------------------------- 4
    head(4, 'What it buys, and where the two curves cross')
    Vmid = critic(theta, err=0.05, seed=0)
    tr = tradeoff(theta, Vmid, LAMS, n=30_000, seed=1)
    print('    The same critic (rms error %.2f) and %d episodes.  The bias'
          % (float(np.sqrt(np.mean((Vmid - ex['V']) ** 2))), tr['n']))
    print('    column is exact, everything else is sampled.\n')
    print('    %6s %10s %10s %12s %9s %9s'
          % ('lambda', 'bias', 'spread', 'episodes', 'uphill', 'measured'))
    print('    %6s %10s %10s %12s %9s %9s'
          % ('', '/ |grad J|', '/ |grad J|', 'to be close', '32 eps', 'in sems'))
    for r in tr['rows']:
        ep = ('%12.0f' % r['episodes']) if np.isfinite(r['episodes']) \
            else '%12s' % 'never'
        print('    %6g %10.3f %10.1f %s %9.3f %9.1f'
              % (r['lam'], r['rel_bias'], r['rel_sd'], ep, r['uphill_batch'],
                 r['bias_in_sems']))
    print()
    print('    "episodes to be close" is where bias^2 + variance/m falls to')
    print('    one gradient-length: var / (|grad J|^2 - bias^2), and there is')
    print('    no such m once the bias alone is already that big.')
    print()
    lo, hi = tr['rows'][0], tr['rows'][-1]
    print('    At this critic quality the trade is worth taking: lambda = 0')
    print('    is biased by %.0f%% and needs %.0f episodes, while lambda = 1'
          % (100 * lo['rel_bias'], lo['episodes']))
    print('    is exactly unbiased and needs %.0f - %.1fx more.  The last'
          % (hi['episodes'], hi['episodes'] / lo['episodes']))
    print('    column is the cross-check: the sampled mean sits where the')
    print('    linear system said it would (section 3 predicted %.3f of a'
          % lo['rel_bias'])
    print('    gradient-length at lambda = 0, and %.1f standard errors is'
          % lo['bias_in_sems'])
    print('    what that looks like from %d episodes).' % tr['n'])
    print()
    Vbad = critic(theta, err=0.2, seed=0)        # the last row of section 3
    # same episodes, same seed as the table above: only the critic changes
    worse = tradeoff(theta, Vbad, (0.0, 0.95, 1.0), n=30_000, seed=1)
    print('    Make the critic worse - the rms %.2f row of section 3 - and'
          % float(np.sqrt(np.mean((Vbad - ex['V']) ** 2))))
    print('    the same table reads:\n')
    for r in worse['rows']:
        ep = ('%10.0f' % r['episodes']) if np.isfinite(r['episodes']) \
            else '%10s' % 'never'
        print('        lambda %-5g bias %6.3f   spread %6.1f   episodes %s'
              % (r['lam'], r['rel_bias'], r['rel_sd'], ep))
    print()
    print('    lambda = 0 has moved from "%.0fx cheaper" to "no number of'
          % (hi['episodes'] / lo['episodes']))
    print('    episodes is enough", without anything else changing.  That')
    print('    is the whole trade: how far down the dial you can go is a')
    print('    property of your critic, not of the algorithm.')

    # --------------------------------------------------------------- 5
    head(5, 'A2C: the critic has to be learned while it is being used')
    ls = learning_study()
    print('    Both tables start from nothing - the critic is all zeros and')
    print('    is fitted towards the same lambda-return the actor is handed.')
    print('    Each lambda gets its own best step size (swept on four tuning')
    print('    seeds, reported on eight fresh ones), %d episodes, batches of'
          % ls['episodes'])
    print('    10:\n')
    print('    %7s %5s %9s %9s %8s %7s   %s'
          % ('lambda', 'lr', 'median J', 'mean J', 'sem', '< .65',
             'per seed'))
    for r in ls['rows']:
        print('    %7g %5g %9.3f %9.3f %8.4f %4d/%d   %s'
              % (r['lam'], r['lr'], r['median'], r['mean'], r['sem'],
                 r['stuck'], ls['seeds'],
                 ' '.join('%.2f' % j for j in r['js'])))
    print()
    rows = {r['lam']: r for r in ls['rows']}
    one, half = rows[1.0], rows[0.5]
    gap = half['median'] - one['median']
    print('    The one clean result: lambda = 1 - which is Day 78\'s value')
    print('    baseline, the critic used only as a baseline and never as a')
    print('    substitute for the return - has a median of %.3f against %.3f'
          % (one['median'], half['median']))
    print('    for lambda = 0.5, a gap of %.3f.  Day 78 measured %.3f for'
          % (gap, 0.703))
    print('    the same weight on this grid in the same budget; today it')
    print('    reaches %.3f, and the difference between those two is mostly'
          % one['median'])
    print('    that the step-size grid below runs further.  The ceiling is')
    print('    %.4f.' % Vstar)
    print()
    print('    Read the per-seed column before the means.  Tuning on four')
    print('    seeds can hand a weight a step size that then fails one of')
    print('    the eight reported runs - lambda = 0.95 and lambda = 1 each')
    print('    have a run that collapses, which is why their means (%.3f and'
          % rows[0.95]['mean'])
    print('    %.3f) sit so far below their medians (%.3f and %.3f).'
          % (one['mean'], rows[0.95]['median'], one['median']))
    print()
    print('    Now the step sizes, which is where the spread column of')
    print('    section 4 shows up.  Median J over the tuning seeds, across')
    print('    the whole sweep:\n')
    print('    %7s %s' % ('lambda', ' '.join('%6g' % x for x in ls['lrs'])))
    for r in ls['rows']:
        print('    %7g %s' % (r['lam'],
                              ' '.join('%6.2f' % x for x in r['sweep_median'])))
    tol = 0.01
    biggest = []
    for r in ls['rows']:
        best = max(r['sweep_median'])
        ok = [lr for lr, m in zip(ls['lrs'], r['sweep_median'])
              if m >= best - tol]
        biggest.append(max(ok))
    print()
    print('    Each row climbs and then falls over, and where it falls over')
    print('    moves with lambda.  Taking "still works" to mean "within %.2f'
          % tol)
    print('    of that row\'s own best", the largest step that still works is')
    print('    %s as lambda goes %s.'
          % (', '.join('%g' % b for b in biggest),
             ', '.join('%g' % r['lam'] for r in ls['rows'])))
    print('    That tracks the spread column of section 4 (%s)'
          % ', '.join('%.1f' % r['rel_sd'] for r in tr['rows']))
    print('    from lambda = 0.5 onwards; lambda = 0 and lambda = 0.5 are')
    print('    not separable at this resolution, which is what their spreads')
    print('    (%.1f against %.1f) would predict.  So this is what "less'
          % (tr['rows'][0]['rel_sd'], tr['rows'][1]['rel_sd']))
    print('    spread" actually buys: not score directly,')
    print('    but how big a step survives.  (The first version of this sweep')
    print('    stopped at 3.0 and every lambda < 1 was still climbing there,')
    print('    so it reported "they all take 3" - which was the edge of the')
    print('    grid talking.)')

    # --------------------------------------------------------------- 6
    head(6, 'Four ways this goes wrong without an error message')
    print('    (a) a clock is not the world ending')
    tcs = truncation_study(theta, Vmid, n=12_000)
    print('        lambda = %g, and the only difference between the two'
          % tcs['lam'])
    print('        halves is whether gamma*Vhat(where it stopped) is added')
    print('        back when an episode is cut off rather than finished.')
    print()
    print('        %7s %8s   %21s   %21s'
          % ('clock', 'cut off', 'bootstrapped', 'not bootstrapped'))
    print('        %7s %8s   %6s %6s %6s   %6s %6s %6s'
          % ('', '', 'bias', 'sems', 'uphill', 'bias', 'sems', 'uphill'))
    for r in tcs['rows']:
        print('        %7s %7.1f%%   %6.2f %6.1f %6.3f   %6.2f %6.1f %6.3f'
              % ('none' if r['limit'] is None else r['limit'],
                 100 * r['cut'],
                 r['bias_ok'] / tcs['gnorm'], r['sems_ok'], r['up_ok'],
                 r['bias_bug'] / tcs['gnorm'], r['sems_bug'], r['up_bug']))
    print()
    ten = [r for r in tcs['rows'] if r['limit'] == 10][0]
    six = [r for r in tcs['rows'] if r['limit'] == 6][0]
    print('        Bias is again as a fraction of |grad J|, and the last')
    none = [r for r in tcs['rows'] if r['limit'] is None][0]
    print('        row is the floor of the measurement: with no clock at all')
    print('        it reads %.2f, which is what %d episodes of noise looks'
          % (none['bias_ok'] / tcs['gnorm'], 12_000))
    print('        like.  A clock that cuts %.0f%% of episodes costs %.0f%% of'
          % (100 * ten['cut'], 100 * ten['bias_ok'] / tcs['gnorm']))
    print('        the gradient when the value of the cut-off is added back')
    print('        and %.0f%% when it is not - a %.1fx difference from one'
          % (100 * ten['bias_bug'] / tcs['gnorm'],
             ten['bias_bug'] / ten['bias_ok']))
    print('        missing term.')
    print()
    print('        The "sems" columns say which rows are readings and which')
    print('        are noise: only the 6 and 10 rows are resolved (%.1f and'
          % tcs['rows'][0]['sems_ok'])
    print('        %.1f standard errors).  The 20 row sits inside the floor.'
          % tcs['rows'][1]['sems_ok'])
    print()
    print('        And look at the uphill columns, which is the part that')
    print('        makes this a silent failure: at a limit of 10 the *buggy*')
    print('        estimator points uphill %.3f of the time against %.3f for'
          % (ten['up_bug'], ten['up_ok']))
    print('        the correct one.  Being four times more biased made it')
    print('        look better by the measure anyone would reach for.')
    print()
    print('        One more thing before concluding that bootstrapping')
    print('        rescues a clock.  At a limit of 6, %.0f%% of episodes are'
          % (100 * six['cut']))
    print('        cut and the correct version is still %.0f%% off.  The'
          % (100 * six['bias_ok'] / tcs['gnorm']))
    print('        control: rerun that row with a *correct* critic, where a')
    print('        bootstrapped cut-off leaves no critic error at all, and')
    print('        it still reads %.2f (%.1f sems).  So that residual is the'
          % (tcs['control_bias'] / tcs['gnorm'], tcs['control_sems']))
    print('        clock changing which squares you stand on, not the critic')
    print('        being wrong - and no bootstrap value repairs a changed')
    print('        distribution.')
    print()
    print('    (b) fitting the critic on the batch it is subtracted from')
    od = order_study()
    for name, r in (('subtract first, then fit', od['honest']),
                    ('fit first, then subtract', od['critic_first'])):
        print('        %-26s lr %-4g median %.3f  mean %.3f +- %.4f'
              % (name, r['lr'], r['median'], r['mean'], r['sem']))
    g2 = od['honest']['mean'] - od['critic_first']['mean']
    s2 = (od['honest']['sem'] ** 2 + od['critic_first']['sem'] ** 2) ** 0.5
    print('        The discipline is right - a critic fitted on the very')
    print('        returns it is about to be subtracted from is correlated')
    print('        with them - but this world cannot see it: %.4f apart'
          % abs(g2))
    print('        against a combined standard error of %.4f, which is %.1f'
          % (s2, abs(g2) / s2))
    print('        of them.  Reported because the measurement was run, not')
    print('        because it found anything.')
    print()
    print('    (c) dividing the advantages by their own spread')
    ns = normalise_study()
    for name, r in (('as they come', ns['plain']),
                    ('normalised per batch', ns['normalised'])):
        print('        %-26s lr %-4g median %.3f  mean %.3f +- %.4f'
              % (name, r['lr'], r['median'], r['mean'], r['sem']))
    g3 = ns['normalised']['mean'] - ns['plain']['mean']
    s3 = (ns['normalised']['sem'] ** 2 + ns['plain']['sem'] ** 2) ** 0.5
    print('        %.4f apart against a combined standard error of %.4f -'
          % (g3, s3))
    print('        %.1f of them, which is suggestive and not something to'
          % (g3 / s3))
    print('        bank on at eight seeds.  What *is* visible is the step')
    print('        size: normalising rescales the gradient, and the tuned')
    print('        step moves from %g to %g.  Anyone comparing the two at a'
          % (ns['plain']['lr'], ns['normalised']['lr']))
    print('        fixed step size is measuring that rescaling.')
    print()
    print('    (d) treating lambda and gamma as two of the same thing')
    gl = gamma_vs_lambda(theta)
    print('        With a correct critic, every lambda from 0 to 1 gives the')
    print('        *same* expected gradient - largest disagreement %.1e.'
          % gl['lam_gap'])
    print('        lambda is a property of the estimator and changes nothing')
    print('        about the answer.  gamma is part of the question:\n')
    print('        %7s %11s   %s' % ('gamma', 'V*(start)', 'the optimal policy'))
    for r in gl['rows']:
        print('        %7g %11.4f   %s' % (r['gamma'], r['V_start'],
                                           r['policy']))
    print()
    print('        %d different policies in %d rows.  A discount that is a'
          % (gl['distinct_policies'], len(gl['rows'])))
    print('        little too impatient does not estimate the answer badly,')
    print('        it answers a different question well.')

    # --------------------------------------------------------------- 7
    head(7, 'Where this sits')
    print("""    what is new        a critic: a second table that predicts the
                       return, so the weight on each step stops being the
                       return itself.  lambda says how much of the real
                       return is still in there.

    what carries over  the baseline identity from Day 78 - which is why
                       lambda = 1 is immune to a wrong critic - and the
                       lambda from Day 74, now averaging advantages
                       inside a gradient rather than returns inside a
                       value.

    what it costs      bias you cannot see.  A wrong critic below
                       lambda = 1 does not make the gradient noisy, it
                       makes it point somewhere else, and nothing in a
                       learning curve says which of the two is happening.

    what it unlocks    an advantage small enough and cheap enough to be
                       clipped and reused, which is what the next step
                       in this family needs.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
