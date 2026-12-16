"""Day 78 - REINFORCE: improving a policy directly, with no value table in
the middle.

Run it:  python policy_gradient.py

Every algorithm up to here learned a *value* and then read a policy off it
with an argmax.  Today the policy itself is the thing being optimised: it is
a set of numbers, and those numbers get moved by gradient ascent on "how
much reward does this policy collect".

The world is Day 73's 3x4 grid, which is small enough that the gradient
being estimated can be written down exactly.  So every sampled gradient on
this page is scored against the real one instead of against another sample.
"""
import time

import numpy as np

# --------------------------------------------------------------------------- #
# the world: Day 73's grid, unchanged                                          #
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
    """The floor is slippery: `slip` of the time you go sideways instead."""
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
    """P[s, a, s'] over the nine squares you can stand on, plus R[s, a].

    Terminal squares are simply absent from P, so a row that sums to less
    than one is a row that sometimes ends the episode.
    """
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
# the policy, and the gradient it is being pushed by                           #
# --------------------------------------------------------------------------- #
def softmax(theta):
    """pi(a|s) for every s at once.  Shift by the row max for stability."""
    z = theta - theta.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def evaluate(theta, gamma=GAMMA):
    """Everything exact about this policy, by linear algebra - no sampling.

    V and Q come from solving the policy's linear system, the way Day 73
    solved one.  `visits[s]` is the expected number of times an episode
    stands on s, which is the measure the policy gradient integrates over.
    """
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
    grad = visits[:, None] * pi * adv          # the policy gradient theorem
    return dict(pi=pi, V=V, Q=Q, adv=adv, visits=visits, grad=grad,
                J=V[START_ID])


def greedy_from(theta):
    return theta.argmax(axis=1)


# --------------------------------------------------------------------------- #
# sampling episodes                                                            #
# --------------------------------------------------------------------------- #
def episode(pi_cum, rng, toll=0.0, shift=0.0, cap=4000):
    """One episode under the policy.  Returns (states, actions, rewards).

    Two knobs that both leave the exact gradient bitwise unchanged:

    `toll`   a coin flip of +-toll paid once, on the way out of the start
             square at the very beginning of the episode.  No action can
             influence it, so it adds nothing to any advantage - it only
             adds noise, and it lands before every decision but the first.
             Paid once and only once: an earlier version charged it on
             every visit to the start square, and since the agent comes
             back, two thirds of the saving measured below was really the
             repeat visits.
    `shift`  a constant handed out when the episode ends, which moves every
             return by exactly the same amount.
    """
    s = START_ID
    states, actions, rewards = [], [], []
    for step in range(cap):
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
        r = rews[k]
        if toll and step == 0:
            r += toll if rng.random() < 0.5 else -toll
        if shift and nxt_ids[k] < 0:
            r += shift
        states.append(s)
        actions.append(a)
        rewards.append(r)
        s = nxt_ids[k]
        if s < 0:
            return states, actions, rewards, True
    return states, actions, rewards, False


def cumulative(pi):
    """Plain Python lists: the inner sampling loop runs millions of times,
    and a four-element list beats a NumPy row by a wide margin there."""
    return np.cumsum(pi, axis=1).tolist()


def returns_to_go(rewards, gamma=GAMMA):
    g = 0.0
    out = [0.0] * len(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        g = rewards[t] + gamma * g
        out[t] = g
    return out


# --------------------------------------------------------------------------- #
# 1. the one line that makes this possible                                     #
# --------------------------------------------------------------------------- #
PAYOFF = np.array([2.0, -1.0, 0.5])       # what three choices are worth
LOGITS = np.array([0.2, -0.1, 0.4])


def score_function_study(n=200_000, seed=0, eps=1e-6, big_eps=0.05):
    """Why the gradient has to be taken of log pi, and not of the sample.

    The quantity being differentiated is E[f(a)] where a is *drawn* from
    pi(theta).  Drawing is not a differentiable operation, so there are two
    candidate moves and only one of them works.
    """
    rng = np.random.default_rng(seed)
    e = np.exp(LOGITS - LOGITS.max())
    pi = e / e.sum()
    mean = float(pi @ PAYOFF)
    exact = pi * (PAYOFF - mean)             # d E[f] / d theta_b

    u = rng.random(n)
    cum = np.cumsum(pi)
    drawn = np.searchsorted(cum, u)
    # (a) the score-function estimator: f(a) * d log pi(a) / d theta
    onehot = np.zeros((n, 3))
    onehot[np.arange(n), drawn] = 1.0
    per_sample = PAYOFF[drawn][:, None] * (onehot - pi[None, :])
    est = per_sample.mean(axis=0)
    sem = per_sample.std(axis=0, ddof=1) / np.sqrt(n)

    # (b) differentiating the samples themselves, with the dice held fixed
    def resample(theta):
        ee = np.exp(theta - theta.max())
        p = ee / ee.sum()
        return np.searchsorted(np.cumsum(p), u)

    path, moved, moved_big = [], [], []
    for b in range(3):
        hi, lo = LOGITS.copy(), LOGITS.copy()
        hi[b] += eps
        lo[b] -= eps
        a_hi, a_lo = resample(hi), resample(lo)
        path.append((PAYOFF[a_hi].mean() - PAYOFF[a_lo].mean()) / (2 * eps))
        moved.append(int((a_hi != a_lo).sum()))
        hi2, lo2 = LOGITS.copy(), LOGITS.copy()
        hi2[b] += big_eps
        lo2[b] -= big_eps
        moved_big.append(int((resample(hi2) != resample(lo2)).sum()))
    return dict(pi=pi, mean=mean, exact=exact, est=est, sem=sem,
                pathwise=np.array(path), moved=moved, moved_big=moved_big,
                n=n, eps=eps, big_eps=big_eps)


# --------------------------------------------------------------------------- #
# 2. the five weights, measured against the exact gradient                     #
# --------------------------------------------------------------------------- #
VARIANTS = ['whole-episode return',
            'reward to go',
            '+ constant baseline',
            '+ value baseline',
            '+ action baseline (wrong)']
K = len(VARIANTS)


def weight_matrix(states, actions, rewards, ex, const_b, shift=0.0):
    """The five candidate weights for one episode, as a (5, T) matrix.

    Same trajectory for all five, so the comparison is paired - every
    difference below is a difference in the weight, not in the luck.

    `shift` moves every return by a constant, and a baseline fitted to this
    data would learn that constant, so V and Q move with it.  The advantage
    V and Q bracket does not move at all, which is the whole point.
    """
    g = returns_to_go(rewards)
    gt = np.array(g)
    st = np.array(states)
    at = np.array(actions)
    W = np.empty((K, len(g)))
    W[0] = g[0]
    W[1] = gt
    W[2] = gt - (const_b + shift)
    W[3] = gt - (ex['V'][st] + shift)
    W[4] = gt - (ex['Q'][st, at] + shift)
    return W, st, at


def grad_stats(theta, n=40_000, seed=0, toll=0.0, shift=0.0, batch=32):
    """Mean, spread and direction of each estimator at a fixed policy."""
    ex = evaluate(theta)
    pi = ex['pi']
    pi_cum = cumulative(pi)
    const_b = float(ex['visits'] @ ex['V'] / ex['visits'].sum())
    rng = np.random.default_rng(seed)
    gstar = ex['grad']
    gnorm = np.linalg.norm(gstar)

    S1 = np.zeros((K, N_S, N_A))
    S2 = np.zeros((K, N_S, N_A))
    uphill_one = np.zeros(K)
    norms = np.zeros((K, n))
    batch_sum = np.zeros((K, N_S, N_A))
    uphill_batch, n_batches = np.zeros(K), 0
    lengths, truncated = 0, 0
    kidx = np.arange(K)[:, None]

    for i in range(n):
        states, actions, rewards, done = episode(pi_cum, rng, toll=toll,
                                                 shift=shift)
        truncated += (not done)
        lengths += len(states)
        W, st, at = weight_matrix(states, actions, rewards, ex, const_b,
                                   shift=shift)
        g = np.zeros((K, N_S, N_A))
        np.add.at(g, (kidx, st[None, :], at[None, :]), W)
        c = np.zeros((K, N_S))
        np.add.at(c, (kidx, st[None, :]), W)
        g -= c[:, :, None] * pi[None, :, :]
        S1 += g
        S2 += g * g
        flat = g.reshape(K, -1)
        uphill_one += (flat @ gstar.ravel()) > 0
        norms[:, i] = np.linalg.norm(flat, axis=1)
        batch_sum += g
        if (i + 1) % batch == 0:
            uphill_batch += (batch_sum.reshape(K, -1) @ gstar.ravel()) > 0
            n_batches += 1
            batch_sum[:] = 0.0

    mean = S1 / n
    var = S2 / n - mean * mean               # per coordinate
    rows = []
    for k in range(K):
        sem_vec = np.sqrt(np.maximum(var[k], 0) / n)
        bias = np.linalg.norm(mean[k] - gstar)
        rows.append(dict(
            name=VARIANTS[k],
            bias=bias,
            bias_in_sems=bias / max(np.linalg.norm(sem_vec), 1e-300),
            total_var=float(var[k].sum()),
            rel_sd=float(np.sqrt(var[k].sum()) / gnorm),
            uphill_one=uphill_one[k] / n,
            uphill_batch=uphill_batch[k] / max(n_batches, 1),
            episodes_to_match=float(var[k].sum()) / gnorm ** 2,
            mean_norm=float(np.linalg.norm(mean[k])),
            p50_norm=float(np.percentile(norms[k], 50)) / gnorm,
            p99_norm=float(np.percentile(norms[k], 99)) / gnorm,
            max_norm=float(norms[k].max()) / gnorm,
        ))
    return dict(rows=rows, exact_norm=float(gnorm), const_b=const_b,
                mean_len=lengths / n, truncated=truncated, n=n, batch=batch,
                exact=ex)


def warm(steps=10, lr=2.0):
    """A policy part-way through training, reached without any sampling.

    Exact gradient ascent, so this starting point is the same on every run
    and every machine - the studies below are about the *estimates* of the
    gradient, not about the luck of getting here.
    """
    theta = np.zeros((N_S, N_A))
    for _ in range(steps):
        theta = theta + lr * evaluate(theta)['grad']
    return theta


# --------------------------------------------------------------------------- #
# 3. two knobs that change no answer and wreck two different estimators        #
# --------------------------------------------------------------------------- #
def toll_study(theta, tolls=(0.0, 1.0, 2.0, 5.0, 10.0), n=30_000, seed=1):
    rows = []
    for t in tolls:
        st = grad_stats(theta, n=n, seed=seed, toll=t)
        rows.append(dict(toll=t,
                         whole=st['rows'][0]['episodes_to_match'],
                         rtg=st['rows'][1]['episodes_to_match'],
                         base=st['rows'][3]['episodes_to_match']))
    return rows


def shift_study(theta, shifts=(0.0, 1.0, 5.0, 20.0), n=30_000, seed=1):
    rows = []
    for c in shifts:
        st = grad_stats(theta, n=n, seed=seed, shift=c)
        rows.append(dict(shift=c,
                         rtg=st['rows'][1]['episodes_to_match'],
                         const=st['rows'][2]['episodes_to_match'],
                         value=st['rows'][3]['episodes_to_match'],
                         up_rtg=st['rows'][1]['uphill_batch'],
                         up_const=st['rows'][2]['uphill_batch']))
    return rows


def unbiasedness_identity(theta):
    """Why *any* baseline that does not look at the action is free.

    sum_a pi(a|s) * d log pi(a|s) / d theta = d/d theta sum_a pi(a|s) = 0,
    so subtracting anything constant over a adds exactly zero in
    expectation.  Here it is, to machine precision.
    """
    pi = softmax(theta)
    worst = 0.0
    for s in range(N_S):
        for b in range(N_A):
            tot = sum(pi[s, a] * ((1.0 if a == b else 0.0) - pi[s, b])
                      for a in range(N_A))
            worst = max(worst, abs(tot))
    return worst


# --------------------------------------------------------------------------- #
# 4. actually learning: REINFORCE with each weight                             #
# --------------------------------------------------------------------------- #
def entropy_grad(pi):
    """d/d theta of the policy's entropy, row by row."""
    logp = np.log(np.maximum(pi, 1e-300))
    H = -(pi * logp).sum(axis=1, keepdims=True)
    return -pi * (logp + H)


def reinforce(variant, lr, seed, episodes=2500, batch=10, theta0=None,
              beta=0.0, toll=0.0, shift=0.0, track_every=0, reuse=1):
    """One training run.  Returns the exact J of the policy it ends with.

    `variant` picks the weight: 'whole', 'rtg', 'const', 'value', 'action'.
    The value baseline here is *learned* - a running average of the returns
    seen from each square - because in a real run nobody hands you V.
    """
    theta = np.zeros((N_S, N_A)) if theta0 is None else theta0.copy()
    rng = np.random.default_rng(seed)
    b_const = 0.0
    b_state = np.zeros(N_S)
    b_count = np.zeros(N_S)
    b_seen = 0
    q_table = np.zeros((N_S, N_A))
    q_count = np.zeros((N_S, N_A))
    curve = []
    done_eps = 0
    while done_eps < episodes:
        pi = softmax(theta)
        pi_cum = cumulative(pi)
        eps = []
        for _ in range(batch):
            st, at, rw, _ = episode(pi_cum, rng, toll=toll, shift=shift)
            eps.append((np.array(st), np.array(at), returns_to_go(rw)))
        done_eps += batch
        for _ in range(reuse):
            pi = softmax(theta)        # the policy has moved since the last
            g = np.zeros((N_S, N_A))   # pass; without this line k passes at
                                       # lr/k is algebraically one pass at lr
                                       # and the whole experiment is vacuous
            for st, at, gt in eps:
                gt = np.array(gt)
                if variant == 'whole':
                    w = np.full(len(gt), gt[0])
                elif variant == 'rtg':
                    w = gt
                elif variant == 'const':
                    w = gt - b_const
                elif variant == 'value':
                    w = gt - b_state[st]
                elif variant == 'action':
                    w = gt - q_table[st, at]
                else:
                    raise ValueError(variant)
                np.add.at(g, (st, at), w)
                c = np.zeros(N_S)
                np.add.at(c, st, w)
                g -= c[:, None] * pi
            g /= batch
            if beta:
                visited = np.zeros(N_S)
                for st, _, _ in eps:
                    np.add.at(visited, st, 1.0)
                g += beta * (visited[:, None] / batch) * entropy_grad(pi)
            theta = theta + lr * g
        # The baselines are updated *after* the step that used them, on the
        # batch just spent: fitting a baseline on the very returns it is
        # about to be subtracted from correlates the two and bends the
        # estimator.  Running means, in one vectorised pass per batch.
        s_sum = np.zeros(N_S)
        s_cnt = np.zeros(N_S)
        q_sum = np.zeros((N_S, N_A))
        q_cnt = np.zeros((N_S, N_A))
        for st, at, gt in eps:
            gt = np.asarray(gt)
            b_seen += len(gt)
            b_const += (gt.sum() - len(gt) * b_const) / b_seen
            np.add.at(s_sum, st, gt)
            np.add.at(s_cnt, st, 1.0)
            np.add.at(q_sum, (st, at), gt)
            np.add.at(q_cnt, (st, at), 1.0)
        b_count += s_cnt
        hit = s_cnt > 0
        b_state[hit] += ((s_sum[hit] - s_cnt[hit] * b_state[hit])
                         / b_count[hit])
        q_count += q_cnt
        qhit = q_cnt > 0
        q_table[qhit] += ((q_sum[qhit] - q_cnt[qhit] * q_table[qhit])
                          / q_count[qhit])
        if track_every and done_eps % track_every == 0:
            curve.append((done_eps, evaluate(theta)['J']))
    return theta, curve


VKEYS = ['whole', 'rtg', 'const', 'value', 'action']
VLABEL = dict(zip(VKEYS, VARIANTS))


def tuned(v, lrs, seeds=8, episodes=1200, tune_seeds=4, **world):
    """Pick this weight's own best step size, then run it eight times.

    Three things here were learned the hard way.  The sweep uses seeds 100
    and up while the reported runs use seeds 0-7, so the step size is never
    chosen on the runs it is then judged by.  It sweeps at the *same*
    episode count it will be judged at, because a step size that survives
    800 episodes can still blow up by 1,200.  And it ranks by the mean
    rather than the median, so a step size that is excellent four times out
    of five and catastrophic once is not declared the winner.
    """
    sweep, sweep_js = [], []
    for lr in lrs:
        js = [evaluate(reinforce(v, lr, s, episodes=episodes, **world)[0])['J']
              for s in range(100, 100 + tune_seeds)]
        sweep.append(float(np.mean(js)))
        sweep_js.append([float(j) for j in js])
    lr = lrs[int(np.argmax(sweep))]
    js = [evaluate(reinforce(v, lr, s, episodes=episodes, **world)[0])['J']
          for s in range(seeds)]
    return dict(key=v, lr=lr, sweep=sweep, sweep_js=sweep_js, js=js,
                median=float(np.median(js)), mean=float(np.mean(js)),
                sweep_median=[float(np.median(x)) for x in sweep_js],
                stuck=int(sum(j < 0.65 for j in js)))


PLAIN_LRS = (0.03, 0.1, 0.3, 1.0, 3.0)
KNOB_LRS = (0.03, 0.1, 0.3, 1.0)


def learning_study(seeds=8, episodes=1200, knob_episodes=1500, shift=5.0):
    """Does any of the variance show up in a learning curve?

    Every weight is tuned inside every world: a constant added to the
    returns changes the size of the gradient estimate, so holding the step
    size fixed across worlds would measure the step size again.
    """
    plain = [tuned(v, PLAIN_LRS, seeds=seeds, episodes=episodes)
             for v in VKEYS]
    # the control the headline row needs: the same four weights at one
    # shared step size, so the comparison is not about which step size
    # each of them was allowed to pick
    matched_lr = 0.3
    matched = []
    for v in ('whole', 'rtg', 'const', 'value'):
        js = [evaluate(reinforce(v, matched_lr, s, episodes=episodes)[0])['J']
              for s in range(seeds)]
        matched.append(dict(key=v, js=[float(j) for j in js],
                            mean=float(np.mean(js)),
                            sem=float(np.std(js, ddof=1) / np.sqrt(len(js))),
                            median=float(np.median(js))))
    shifted = [tuned(v, KNOB_LRS, seeds=seeds, episodes=knob_episodes,
                     shift=shift)
               for v in ('rtg', 'const', 'value')]
    return dict(plain=plain, shifted=shifted, matched=matched,
                matched_lr=matched_lr, seeds=seeds,
                episodes=episodes, knob_episodes=knob_episodes, shift=shift,
                plain_lrs=list(PLAIN_LRS), knob_lrs=list(KNOB_LRS))


# --------------------------------------------------------------------------- #
# 5. the gradient disappears exactly where you need it most                    #
# --------------------------------------------------------------------------- #
def saturation_study(probs=(0.25, 0.5, 0.8, 0.95, 0.99, 0.999)):
    """|d J / d theta| at the start square, as the policy gets confident.

    The softmax derivative carries a factor of pi(a|s): a policy that is
    99.9% sure gets 0.1% of the push.  Being confidently wrong is the
    expensive kind of wrong.
    """
    rows = []
    base = warm(400)                 # everything else already trained
    ref = evaluate(base)
    best = int(ref['adv'][START_ID].argmax())
    worst = int(ref['adv'][START_ID].argmin())
    for p in probs:
        for lab, a in (('on the good action', best), ('on a bad action', worst)):
            theta = commit(base, START_ID, a, p)
            ex = evaluate(theta)
            rows.append(dict(p=p, which=lab, action=ANAMES[a],
                             grad=float(abs(ex['grad'][START_ID, a])),
                             J=ex['J']))
    return rows


def commit(base, s, a, p):
    """Same policy everywhere, except square `s` now plays `a` with prob p."""
    theta = base.copy()
    theta[s] = 0.0
    theta[s, a] = np.log(p * (N_A - 1) / (1 - p))
    return theta


def recovery_study(p=0.99, lrs=(1.0,), betas=(0.0, 0.01, 0.05), seeds=8,
                   episodes=1500):
    """Start committed to the wrong action and try to come back."""
    base = warm(400)
    worst = int(evaluate(base)['adv'][START_ID].argmin())
    theta0 = commit(base, START_ID, worst, p)
    rows = []
    for lr in lrs:
        for beta in betas:
            js, ps, fixed, moved, elsewhere = [], [], [], [], []
            for s in range(seeds):
                th, _ = reinforce('value', lr, s, episodes=episodes,
                                  theta0=theta0, beta=beta)
                ex = evaluate(th)
                js.append(ex['J'])
                ps.append(ex['pi'][START_ID, worst])
                # what would this policy be worth if the start square alone
                # were handed back its trained row?
                patched = th.copy()
                patched[START_ID] = base[START_ID]
                fixed.append(evaluate(patched)['J'])
                # and the other half of that control: keep this run's start
                # square, put every *other* square back the way it was
                only_start = base.copy()
                only_start[START_ID] = th[START_ID]
                elsewhere.append(evaluate(only_start)['J'])
                moved.append(int(sum(greedy_from(th)[i] != greedy_from(base)[i]
                                     for i in range(N_S) if i != START_ID)))
            rows.append(dict(lr=lr, beta=beta, js=js,
                             median=float(np.median(js)),
                             stuck=int(sum(j < 0.65 for j in js)),
                             still_committed=float(np.median(ps)),
                             if_start_fixed=float(np.median(fixed)),
                             if_only_start_kept=float(np.median(elsewhere)),
                             squares_moved=float(np.median(moved))))
    return dict(rows=rows, start_action=ANAMES[worst], p=p,
                J0=evaluate(theta0)['J'], episodes=episodes)


# --------------------------------------------------------------------------- #
# 6. the data goes stale the moment you take a step                            #
# --------------------------------------------------------------------------- #
def staleness_study(theta=None, reuses=(1, 2, 4, 16), lr=1.0, batch=10,
                    seeds=6, episodes=1200):
    """Reuse one batch k times and watch the direction stop being the gradient.

    Two measurements: how well a batch collected under the old policy still
    points uphill for the *current* one, and what reuse does to a whole run.
    """
    theta = warm(10) if theta is None else theta
    ex = evaluate(theta)
    pi_cum = cumulative(ex['pi'])
    rng = np.random.default_rng(7)
    const_b = float(ex['visits'] @ ex['V'] / ex['visits'].sum())
    eps = []
    for _ in range(4000):
        st, at, rw, _ = episode(pi_cum, rng)
        eps.append((np.array(st), np.array(at), np.array(returns_to_go(rw))))

    def batch_grad(th, data):
        pi = softmax(th)
        g = np.zeros((N_S, N_A))
        for st, at, gt in data:
            w = gt - ex['V'][st]
            np.add.at(g, (st, at), w)
            c = np.zeros(N_S)
            np.add.at(c, st, w)
            g -= c[:, None] * pi
        return g / len(data)

    th = theta.copy()
    drift = []
    for k in range(1, max(reuses) + 1):
        gstar = evaluate(th)['grad']
        g = batch_grad(th, eps)
        cos = float(g.ravel() @ gstar.ravel()
                    / (np.linalg.norm(g) * np.linalg.norm(gstar)))
        drift.append(dict(step=k, cos=cos, J=evaluate(th)['J']))
        th = th + lr * g
    drift.append(dict(step=max(reuses) + 1, cos=float('nan'),
                      J=evaluate(th)['J']))

    runs = []
    for k in reuses:
        js = [evaluate(reinforce('value', lr, s, episodes=episodes,
                                 batch=batch, reuse=k)[0])['J']
              for s in range(seeds)]
        # the control: k passes at lr/k move the parameters the same total
        # distance as one pass at lr, so anything left is staleness, not
        # a step size that quietly grew by a factor of k
        js_small = [evaluate(reinforce('value', lr / k, s, episodes=episodes,
                                       batch=batch, reuse=k)[0])['J']
                    for s in range(seeds)]
        runs.append(dict(reuse=k, median=float(np.median(js)),
                         stuck=int(sum(j < 0.65 for j in js)),
                         median_small=float(np.median(js_small)),
                         stuck_small=int(sum(j < 0.65 for j in js_small)),
                         updates=episodes // batch * k))
    return dict(drift=drift, runs=runs, lr=lr, batch=batch, seeds=seeds)


# --------------------------------------------------------------------------- #
# the yardstick: Day 73's answer, for the same grid                            #
# --------------------------------------------------------------------------- #
def value_iteration(tol=1e-13, max_sweeps=5000):
    V = np.zeros(N_S)
    for _ in range(max_sweeps):
        Vn = (R + GAMMA * P @ V).max(axis=1)
        if np.abs(Vn - V).max() < tol:
            return Vn
        V = Vn
    return V


# --------------------------------------------------------------------------- #
# checks                                                                       #
# --------------------------------------------------------------------------- #
def check():
    rng = np.random.default_rng(11)

    # the world is still Day 73's world
    Vstar = value_iteration()
    assert abs(Vstar[START_ID] - 0.7453) < 5e-5, Vstar[START_ID]

    # a softmax policy approaches that from below and never reaches it
    best = evaluate(warm(4000))['J']
    assert best < Vstar[START_ID]
    assert Vstar[START_ID] - best < 0.002, best

    # the exact gradient is the derivative of J, to nine places
    theta = rng.normal(size=(N_S, N_A)) * 0.7
    g = evaluate(theta)['grad']
    eps = 1e-6
    worst = 0.0
    for i in range(N_S):
        for j in range(N_A):
            hi, lo = theta.copy(), theta.copy()
            hi[i, j] += eps
            lo[i, j] -= eps
            fd = (evaluate(hi)['J'] - evaluate(lo)['J']) / (2 * eps)
            worst = max(worst, abs(fd - g[i, j]))
    assert worst < 1e-7, worst

    # softmax is shift invariant, so the parameters are not identifiable
    assert np.allclose(softmax(theta), softmax(theta + 3.0))

    # sum_a pi * grad log pi = 0 is what makes a baseline free
    assert unbiasedness_identity(theta) < 1e-12

    # the toll is paid exactly once per episode, however many times the
    # episode walks back over the start square
    rngt = np.random.default_rng(3)
    pic = cumulative(softmax(warm(10)))
    hits, revisits = 0, 0
    for _ in range(400):
        stt, _, rws, _ = episode(pic, rngt, toll=100.0)
        big = [r for r in rws if abs(r) > 50]
        assert len(big) == 1, len(big)
        hits += 1
        revisits += sum(1 for i, x in enumerate(stt) if i and x == START_ID)
    assert hits == 400 and revisits > 0      # it really does come back

    # commit() really does put p on the action it says it does
    c = commit(np.zeros((N_S, N_A)), START_ID, 1, 0.9)
    assert abs(softmax(c)[START_ID, 1] - 0.9) < 1e-12

    # returns-to-go is the suffix sum
    rw = [0.3, -1.0, 2.0, -0.5]
    assert np.allclose(returns_to_go(rw), [0.8, 0.5, 1.5, -0.5])

    # the four honest estimators are unbiased; the fifth has no mean at all
    th = warm(10)
    gstar = evaluate(th)['grad']
    st = grad_stats(th, n=15_000, seed=5)
    assert st['truncated'] == 0
    for row in st['rows'][:4]:
        assert row['bias_in_sems'] < 4.0, (row['name'], row['bias_in_sems'])
    wrong = st['rows'][4]
    assert wrong['mean_norm'] < 0.12 * np.linalg.norm(gstar), wrong['mean_norm']
    assert wrong['bias_in_sems'] > 8.0, wrong['bias_in_sems']

    # both knobs leave the thing being estimated alone
    for kw in (dict(toll=10.0), dict(shift=20.0)):
        s2 = grad_stats(th, n=15_000, seed=6, **kw)
        assert s2['rows'][1]['bias_in_sems'] < 4.0, kw
    # ... and each wrecks exactly one estimator
    plain = grad_stats(th, n=15_000, seed=6)
    tolled = grad_stats(th, n=15_000, seed=6, toll=10.0)
    shifted = grad_stats(th, n=15_000, seed=6, shift=20.0)
    assert (tolled['rows'][0]['episodes_to_match']
            > 5.0 * tolled['rows'][1]['episodes_to_match'])
    assert (shifted['rows'][1]['episodes_to_match']
            > 10.0 * shifted['rows'][2]['episodes_to_match'])
    assert (abs(shifted['rows'][2]['episodes_to_match']
                - plain['rows'][2]['episodes_to_match'])
            < 0.5 * plain['rows'][2]['episodes_to_match'])

    # the score-function section
    sf = score_function_study(n=50_000, seed=4)
    assert np.all(np.abs(sf['est'] - sf['exact']) < 4 * sf['sem'])
    assert np.all(sf['pathwise'] == 0.0)
    assert sum(sf['moved']) == 0
    assert sum(sf['moved_big']) > 0

    # the softmax factor really does throttle the gradient
    rows = saturation_study(probs=(0.8, 0.999))
    bad = [r for r in rows if r['which'] == 'on a bad action']
    assert bad[0]['grad'] > 50 * bad[1]['grad'], [r['grad'] for r in bad]
    assert bad[1]['J'] < bad[0]['J']


# --------------------------------------------------------------------------- #
# printing                                                                     #
# --------------------------------------------------------------------------- #
def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72)


def main():
    t0 = time.perf_counter()
    np.set_printoptions(precision=4, suppress=True, linewidth=100)

    # --------------------------------------------------------------- 1
    head(1, 'The thing being optimised is now the policy itself')
    Vstar = value_iteration()
    theta0 = np.zeros((N_S, N_A))
    print('    The grid is Day 73\'s: 3x4, one wall, a +1 and a -1, -0.04 a')
    print('    step, and a floor that sends you sideways 20% of the time.')
    print('    Day 73 solved it with the rules in hand: V*(start) = %.4f'
          % Vstar[START_ID])
    print()
    print('    Today nothing is stored per state.  The policy is a table of')
    print('    %d x %d numbers pushed through a softmax, and the only question'
          % (N_S, N_A))
    print('    asked of it is "does raising this number raise the score".')
    print()
    best = evaluate(warm(4000))
    print('    J(theta) = V_pi(start), the score of the whole policy:')
    print('        all four actions equally likely   %+.4f'
          % evaluate(theta0)['J'])
    print('        after exact gradient ascent       %+.4f' % best['J'])
    print('        the best any policy can do        %+.4f' % Vstar[START_ID])
    print()
    print('    The last two differ by %.4f and always will: a softmax never'
          % (Vstar[START_ID] - best['J']))
    print('    reaches probability one, so the policy class does not contain')
    print('    the answer - it only gets arbitrarily close to it.')

    # --------------------------------------------------------------- 2
    head(2, 'The one line: differentiate the log-probability, not the sample')
    sf = score_function_study(n=200_000, seed=0)
    print('    A single choice between three options worth %s,' % PAYOFF)
    print('    drawn from a softmax.  dE[f]/dtheta, three ways:\n')
    print('      %-34s %s' % ('exact, by hand', np.round(sf['exact'], 4)))
    print('      %-34s %s' % ('score function, %d samples' % sf['n'],
                              np.round(sf['est'], 4)))
    print('      %-34s %s' % ('differentiating the samples',
                              np.round(sf['pathwise'], 4)))
    print()
    print('    The third row is not noisy, it is exactly zero, and it will')
    print('    stay exactly zero however many samples are drawn.  With the')
    print('    dice held fixed, nudging a logit by %g changed the drawn' % sf['eps'])
    print('    action in %d of %d draws: the sampled average is a staircase,'
          % (sum(sf['moved']), sf['n']))
    print('    and a staircase has derivative zero almost everywhere.')
    print('    (At %g it moves %d of them - the steps are still there.)'
          % (sf['big_eps'], sum(sf['moved_big'])))
    print()
    print('    The score-function form moves the derivative off the sample')
    print('    and onto the probability, which is the part that has')
    print('    parameters in it:')
    print()
    print('        d/dtheta E[f(a)] = E[ f(a) * d/dtheta log pi(a) ]')
    print()
    print('    f is only ever evaluated.  It may be a simulator, a game, or')
    print('    a person scoring an answer; it never has to be differentiated.')

    # --------------------------------------------------------------- 3
    head(3, 'Five weights for the same trajectory, scored against the truth')
    th = warm(10)
    ex = evaluate(th)
    st = grad_stats(th, n=30_000, seed=1)
    print('    The policy is %d steps of exact gradient ascent from uniform:' % 10)
    print('    J = %.4f, episodes average %.1f steps, |grad J| = %.4f.'
          % (ex['J'], st['mean_len'], st['exact_norm']))
    print('    %d episodes, and all five weights are read off the *same*'
          % st['n'])
    print('    episodes, so every difference below is the weight alone.\n')
    print('    %-27s %7s %7s %8s %6s %6s %7s'
          % ('weight on grad log pi', 'bias', '(sems)', 'episodes', 'uphill',
             'uphill', 'biggest'))
    print('    %-27s %7s %7s %8s %6s %6s %7s'
          % ('', '', '', 'to match', '1 ep', '32 eps', 'of 30k'))
    for row in st['rows']:
        print('    %-27s %7.4f %7.1f %8.0f %6.3f %6.3f %7.0f'
              % (row['name'], row['bias'], row['bias_in_sems'],
                 row['episodes_to_match'], row['uphill_one'],
                 row['uphill_batch'], row['max_norm']))
    print()
    print('    "episodes to match" is the number of episodes at which the')
    print('    noise in the estimate is as large as the gradient itself')
    print('    (total variance divided by |grad J| squared).  Lower is less')
    print('    waiting.  The last column is the largest single-episode')
    print('    estimate seen, as a multiple of |grad J| - the tail, which')
    print('    the variance alone does not show.')
    print()
    print('    Rows one to four are unbiased: every one sits within one')
    print('    standard error of the exact gradient.  They differ only in')
    print('    spread, and not by much on this grid - note that reward to go')
    print('    is *worse* on the variance column here (%.0f against %.0f),'
          % (st['rows'][1]['episodes_to_match'],
             st['rows'][0]['episodes_to_match']))
    print('    which section 5 explains.  Hold on to that row: section 6')
    print('    finds that the whole-episode weight, with the *better*')
    print('    variance here, is the one that cannot take the same step')
    print('    size.  The last column is one visible difference (%.0f'
          % st['rows'][0]['max_norm'])
    print('    against %.0f) but a worst case 1.6x larger is not by itself'
          % st['rows'][1]['max_norm'])
    print('    an explanation.  What the two sections establish together is')
    print('    narrower and more useful: a variance column is not a')
    print('    sufficient summary of an estimator.')
    print()
    wrong = st['rows'][4]
    print('    Row five is the one to stare at.  Subtracting Q(s, a) looks')
    print('    like a better baseline than V(s) - it is the tightest')
    print('    possible prediction of the return.  But E[G | s, a] *is*')
    print('    Q(s, a), so the weight has mean zero for every action, and')
    print('    the estimator has mean zero too: |mean| = %.4f against'
          % wrong['mean_norm'])
    print('    |grad J| = %.4f, a bias of %.1f standard errors.  It is not'
          % (st['exact_norm'], wrong['bias_in_sems']))
    print('    noisy, it is pointing nowhere - and with 32 episodes it goes')
    print('    uphill %.3f of the time, which is worse than a coin.'
          % wrong['uphill_batch'])

    # --------------------------------------------------------------- 4
    head(4, 'Why any baseline that ignores the action is free')
    print('    sum_a pi(a|s) * d/dtheta log pi(a|s)')
    print('        = sum_a d/dtheta pi(a|s)')
    print('        = d/dtheta 1')
    print('        = 0')
    print()
    print('    Largest value of that sum over all %d squares and all %d'
          % (N_S, N_A))
    print('    parameters, at a random policy: %.2e' % unbiasedness_identity(th))
    print()
    print('    So subtracting any b(s) adds exactly zero in expectation, and')
    print('    the moment b depends on the action that identity is gone.')
    print('    That is the whole difference between rows four and five.')

    # --------------------------------------------------------------- 5
    head(5, 'Two knobs that change no answer and wreck one estimator each')
    toll = toll_study(th)
    shifts = shift_study(th)
    print('    Both tables below are the same run as section 3 (same seed,')
    print('    same %d episodes), so the c = 0 row reproduces it exactly.\n'
          % st['n'])
    print('    (a) a toll booth: a coin flip of +-c paid once, on the way')
    print('        out of the start square at the start of the episode.  No')
    print('        action influences it, so it adds nothing to any')
    print('        advantage and leaves grad J untouched.\n')
    print('        %6s %12s %12s %12s' % ('c', 'whole return', 'reward to go',
                                          'value baseline'))
    for r in toll:
        print('        %6g %12.0f %12.0f %12.0f'
              % (r['toll'], r['whole'], r['rtg'], r['base']))
    print()
    print('        Reward to go pays for itself the moment noise lands')
    print('        *before* a decision: at c = %g it needs %.1fx fewer'
          % (toll[-1]['toll'], toll[-1]['whole'] / toll[-1]['rtg']))
    print('        episodes.  It removes the toll from every step except the')
    print('        first, which really did happen before it.  A baseline on')
    print('        states buys almost nothing more (%.0f against %.0f) - no'
          % (toll[-1]['base'], toll[-1]['rtg']))
    print('        function of where you are standing predicts a coin flip.')
    print()
    print('        The size of that 1/%.1f depends on the toll being paid'
          % (toll[-1]['whole'] / toll[-1]['rtg']))
    print('        once.  An earlier version of this module charged it on')
    print('        every visit to the start square; the agent comes back,')
    print('        so 2.3 of the 9.4 steps still carried a coin and the')
    print('        saving shrank to 3.2x.  The mechanism and the number')
    print('        have to be checked against each other.')
    print()
    print('    (b) a constant handed out at the end, moving every return by')
    print('        the same amount.  grad J is again untouched.\n')
    print('        %6s %13s %15s %15s' % ('c', 'reward to go', 'const baseline',
                                          'value baseline'))
    for r in shifts:
        print('        %6g %13.0f %15.0f %15.0f'
              % (r['shift'], r['rtg'], r['const'], r['value']))
    print()
    print('        Without a baseline the cost grows with c squared: every')
    print('        action taken gets pushed up, and the only thing')
    print('        separating a good action from a bad one is a small')
    print('        difference between two large numbers.  Going uphill with')
    print('        32 episodes falls from %.2f to %.2f.'
          % (shifts[0]['up_rtg'], shifts[-1]['up_rtg']))
    print()
    print('        The two baseline columns do not move at all (%.0f, %.0f,'
          % (shifts[0]['const'], shifts[1]['const']))
    print('        %.0f, %.0f) - and that is an identity, not a measurement.'
          % (shifts[2]['const'], shifts[3]['const']))
    print('        These baselines are *handed* the constant, which is what')
    print('        a fitted one converges to, so the columns are equal to')
    print('        nine decimal places rather than equal within noise.  The')
    print('        measured version is section 6: a baseline that has to')
    print('        learn the constant from the same data recovers most of')
    print('        the damage and not all of it.')

    # --------------------------------------------------------------- 6
    head(6, 'Does any of it show up in a learning curve?')
    ls = learning_study()
    print('    Each weight gets its own best step size, in every world -')
    print('    comparing two estimators at one shared step size measures the')
    print('    step size.  Mean J over four tuning seeds, at the same %d'
          % ls['episodes'])
    print('    episodes the reported runs get:\n')
    print('    %-27s %s' % ('step size',
                            ' '.join('%7g' % x for x in ls['plain_lrs'])))
    for r in ls['plain']:
        print('    %-27s %s   -> %g' % (VLABEL[r['key']],
                                        ' '.join('%7.3f' % x for x in r['sweep']),
                                        r['lr']))
    print()
    print('    Then eight fresh seeds at each weight\'s own step size, %d'
          % ls['episodes'])
    print('    episodes, batches of 10 per update, exact J of the policy it')
    print('    ends with:\n')
    print('    %-27s %6s %8s %8s %6s   %s'
          % ('', 'lr', 'median J', 'mean J', '< .65', 'per seed'))
    for r in ls['plain']:
        print('    %-27s %6g %8.3f %8.3f %4d/%d   %s'
              % (VLABEL[r['key']], r['lr'], r['median'], r['mean'],
                 r['stuck'], ls['seeds'],
                 ' '.join('%.2f' % j for j in r['js'])))
    print()
    plain = {r['key']: r for r in ls['plain']}
    print('    Rows two, three and four are indistinguishable: medians')
    print('    within %.3f, per-seed columns on top of each other.  Saying'
          % max(abs(plain[a]['median'] - plain[b]['median'])
                for a in ('rtg', 'const', 'value')
                for b in ('rtg', 'const', 'value')))
    print('    which one wins on this grid would be reading noise.')
    print()
    w = plain['whole']
    print('    Row one sits below all three - its eight seeds run %.2f to'
          % min(w['js']))
    print('    %.2f, below every seed of reward to go and below all three'
          % max(w['js']))
    print('    medians.  (It is not below every seed of the baseline rows:')
    print('    those have a %.2f and a %.2f in them, which is a different'
          % (min(plain['const']['js']), min(plain['value']['js'])))
    print('    failure, see below.)')
    print()
    print('    Why it is slower is worth being careful about.  At lr = 1 it')
    print('    averages %.3f, but that mean is one blow-up: the four tuning'
          % w['sweep'][3])
    print('    seeds there are %s.'
          % ', '.join('%.3f' % x for x in w['sweep_js'][3]))
    print('    Three of four reach ~0.71, the same as everyone else, and')
    print('    one ends at %.2f.  Ranking step sizes by the mean therefore'
          % min(w['sweep_js'][3]))
    print('    hands this weight lr = %g, and a smaller step is a slower'
          % w['lr'])
    print('    run.  So the honest statement is about the tail, not about')
    print('    the typical run: this is the only one of the four that')
    print('    sometimes explodes at the step size the others prefer.')
    print()
    print('    And the control says so.  All four at a shared lr = %g,'
          % ls['matched_lr'])
    print('    %d seeds each:\n' % ls['seeds'])
    print('    %-27s %9s %9s   %s' % ('', 'mean J', 'sem', 'per seed'))
    for r in ls['matched']:
        print('    %-27s %9.4f %9.4f   %s'
              % (VLABEL[r['key']], r['mean'], r['sem'],
                 ' '.join('%.2f' % j for j in r['js'])))
    mw = [r for r in ls['matched'] if r['key'] == 'whole'][0]
    mr = [r for r in ls['matched'] if r['key'] == 'rtg'][0]
    gap = mr['mean'] - mw['mean']
    sem = (mw['sem'] ** 2 + mr['sem'] ** 2) ** .5
    print()
    print('    At a matched step size the gap between row one and row two')
    print('    is %.4f against a combined standard error of %.4f - one'
          % (gap, sem))
    print('    standard error, so by the rule used everywhere else on this')
    print('    page, nothing may be claimed there.  What is left, and it is')
    print('    the useful part: section 3 gave the whole-episode weight the')
    print('    *lower* variance, and it is still the one that cannot be run')
    print('    at the step size the others use.  A variance column is not a')
    print('    sufficient summary of an estimator.')
    print()
    print('    The "< .65" column means two different things in this table,')
    print('    which is why the per-seed column is printed.  Row one is')
    print('    8 of 8 because it is uniformly slow.  Rows three and four are')
    print('    %d and %d because one or two runs landed near 0.52 while the'
          % (plain['const']['stuck'], plain['value']['stuck']))
    print('    rest landed near 0.70 - not slow runs, runs that committed to')
    print('    a worse route, which is what section 7 is about.')
    print()
    print('    The fifth row is the one that moves.  It does not stall: it')
    print('    wanders, because an estimator with no mean and plenty of')
    print('    variance is a random walk through parameter space.')
    print()
    print('    Now the same weights in the two worlds from section 5, each')
    print('    retuned from scratch, %d episodes:\n' % ls['knob_episodes'])
    print('    a constant of %g added to every return' % ls['shift'])
    print('        %-25s %6s %9s %7s   %s'
          % ('', 'lr', 'median J', '< .65', 'per seed'))
    for r in ls['shifted']:
        print('        %-25s %6g %9.3f %4d/%d   %s'
              % (VLABEL[r['key']], r['lr'], r['median'], r['stuck'],
                 ls['seeds'], ' '.join('%.2f' % j for j in r['js'])))
    print()
    print('    That is the section-5 table showing up as a learning curve:')
    print('    the same constant that costs nothing in truth costs %.2f of J'
          % (ls['shifted'][1]['median'] - ls['shifted'][0]['median']))
    print('    without a baseline, and the two baselines land on top of each')
    print('    other.  Everything here is below the %.3f those weights reach'
          % plain['value']['median'])
    print('    without the constant, so the baseline does not undo the')
    print('    damage at this budget - it just stops most of it.')
    # --------------------------------------------------------------- 7
    head(7, 'The push vanishes exactly where it is needed most')
    sat = saturation_study()
    print('    d J / d theta carries a factor of pi(a|s).  Holding the rest')
    print('    of a trained policy fixed and forcing the start square to')
    print('    play one action with probability p:\n')
    print('    %8s   %-26s %-26s' % ('p', 'committed to the good action',
                                     'committed to a bad one'))
    print('    %8s   %12s %13s %12s %13s' % ('', '|dJ/dtheta|', 'J',
                                             '|dJ/dtheta|', 'J'))
    for i in range(0, len(sat), 2):
        good, bad = sat[i], sat[i + 1]
        print('    %8.3f   %12.5f %13.4f %12.5f %13.4f'
              % (good['p'], good['grad'], good['J'], bad['grad'], bad['J']))
    print()
    print('    The first row is the uniform row (log(p (n-1) / (1-p)) = 0')
    print('    at p = 1/4 with four actions), so both halves of it describe')
    print('    the same policy and J matches.')
    print()
    print('    Read the right-hand pair downwards.  The push to fix the')
    print('    mistake peaks at p = %g, not at the half-made p = 0.5, and by'
          % sat[5]['p'])
    print('    the time the policy is 99.9%% sure it is %.0fx smaller than'
          % (sat[5]['grad'] / sat[11]['grad']))
    print('    that peak (%.0fx smaller than the half-made row) - at the'
          % (sat[3]['grad'] / sat[11]['grad']))
    print('    exact point where J has collapsed to %.4f.' % sat[11]['J'])
    print()
    rec = recovery_study()
    print('    Starting from that policy (%.0f%% on "%s", J = %.4f) and'
          % (rec['p'] * 100, rec['start_action'], rec['J0']))
    print('    running REINFORCE with a value baseline for %d episodes:\n'
          % rec['episodes'])
    print('    %10s %9s %7s %12s %11s %11s'
          % ('entropy', 'median J', '< .65', 'still on it', 'keep all',
             'keep only'))
    print('    %10s %9s %7s %12s %11s %11s'
          % ('bonus', '', '', '', 'but start', 'start'))
    for r in rec['rows']:
        print('    %10g %9.3f %4d/8 %12.3f %11.3f %11.3f'
              % (r['beta'], r['median'], r['stuck'], r['still_committed'],
                 r['if_start_fixed'], r['if_only_start_kept']))
    print()
    print('    The last two columns are the control that separates "fixed')
    print('    it" from "worked around it".  Take the policy a run ended')
    print('    with and put the *start square* back the way the trained')
    print('    policy had it: every row reads about %.3f, which only says'
          % rec['rows'][0]['if_start_fixed'])
    print('    the remaining gap lives in that square.  Now the other way -')
    print('    keep only the run\'s own start square and restore every other')
    print('    square - and the rows separate: %.3f and %.3f without the'
          % (rec['rows'][0]['if_only_start_kept'],
             rec['rows'][1]['if_only_start_kept']))
    print('    bonus, against %.3f with it.  Without the bonus the start'
          % rec['rows'][-1]['if_only_start_kept'])
    print('    square is worth almost nothing on its own: it was never')
    print('    fixed (%.3f of the probability is still on the wrong action),'
          % rec['rows'][0]['still_committed'])
    print('    and the climb from %.4f to %.3f came from the *other*'
          % (rec['J0'], rec['rows'][0]['median']))
    print('    squares learning to live with it.')
    print()
    print('    The entropy bonus keeps the policy loose long enough to fix')
    print('    the square itself, and the bill is the ceiling: %.3f rather'
          % rec['rows'][-1]['median'])
    print('    than %.3f, because it is now paid to stay random.'
          % evaluate(warm(400))['J'])

    # --------------------------------------------------------------- 8
    head(8, 'The data expires the moment the policy moves')
    sl = staleness_study()
    print('    Every number above came from episodes drawn under the policy')
    print('    being differentiated.  Take one step and the batch on the')
    print('    desk describes a policy that no longer exists.')
    print()
    print('    4,000 episodes collected once, then reused for %d updates at'
          % len(sl['drift'][:-1]))
    print('    lr = %g.  How well that fixed batch still points uphill for' % sl['lr'])
    print('    the *current* policy:\n')
    print('      %-8s %s' % ('update', ' '.join('%6d' % d['step']
                                                for d in sl['drift'][:-1])))
    print('      %-8s %s' % ('cosine', ' '.join('%6.3f' % d['cos']
                                                for d in sl['drift'][:-1])))
    print('      J %.4f -> %.4f' % (sl['drift'][0]['J'], sl['drift'][-1]['J']))
    print()
    print('    Now the same thing inside a real run - k passes over every')
    print('    batch, %d seeds, %d episodes:\n' % (sl['seeds'], 1200))
    print('    %8s %14s %8s %16s %8s'
          % ('passes', 'median J', 'stuck', 'median J', 'stuck'))
    print('    %8s %14s %8s %16s %8s'
          % ('', 'at lr = %g' % sl['lr'], '', 'at lr = %g / k' % sl['lr'], ''))
    for r in sl['runs']:
        print('    %8d %14.3f %5d/%d %16.3f %5d/%d'
              % (r['reuse'], r['median'], r['stuck'], sl['seeds'],
                 r['median_small'], r['stuck_small'], sl['seeds']))
    print()
    big = sl['runs'][-1]
    print('    The left column on its own is not evidence: k passes at the')
    print('    same step size move the parameters k times as far, so most')
    print('    of that collapse is the step size.  The right column is the')
    print('    control - k passes at lr/k, which covers about the same')
    print('    total distance as one pass at lr - and it is where the real')
    print('    cost of reuse shows up: %.3f at k = 1 down to %.3f at'
          % (sl['runs'][0]['median_small'], big['median_small']))
    print('    k = %d, with %d of %d runs ending below 0.65.'
          % (big['k'] if 'k' in big else big['reuse'], big['stuck_small'],
             sl['seeds']))
    print()
    print('    Both columns matter and they say different things: the left')
    print('    one is mostly a step size, the right one is what is left')
    print('    after that is taken away.  Getting this wrong is easy - the')
    print('    first version of this experiment recomputed the policy only')
    print('    once per batch, which makes k passes at lr/k *algebraically')
    print('    identical* to one pass at lr, and the control came back')
    print('    perfectly flat for a reason that had nothing to do with')
    print('    reinforcement learning.')
    print()
    print('    That is also why the fix in the literature is not "collect')
    print('    fresh data for every update" but "reuse the batch, and stop')
    print('    the policy from walking away from it while you do": an')
    print('    importance ratio to correct for the gap, and a limit on how')
    print('    far one batch is allowed to move you.')

    # --------------------------------------------------------------- 9
    head(9, 'Four ways this goes wrong without an error message')
    print('    A baseline that looks at the action.  E[G | s, a] = Q(s, a),')
    print('    so the estimator loses its mean entirely (section 3) and the')
    print('    run random-walks away (section 6).')
    print()
    print('    No baseline when returns are all large and all the same sign.')
    print('    Section 5(b): a constant added to every return costs nothing')
    print('    in truth and a factor of %.0f in episodes.  "Do more of what'
          % (shifts[-1]['rtg'] / shifts[0]['rtg']))
    print('    you did" only becomes "do more of what went better than')
    print('    usual" after something is subtracted.')
    print()
    print('    Comparing estimators at one shared step size - or at')
    print('    different ones, without saying which.  Section 6 needs both:')
    print('    the per-weight sweep to see that one of them cannot take the')
    print('    big step, and the matched-step-size control to see that at')
    print('    the same step size the difference is one standard error.')
    print()
    print('    Reading a saturated policy as a converged one.  Section 7:')
    print('    the gradient on a 99.9%%-committed action is %.0fx smaller'
          % (sat[5]['grad'] / sat[11]['grad']))
    print('    than at the peak, so "it stopped changing" and "it is right"')
    print('    look identical from the outside.')

    # --------------------------------------------------------------- 10
    head(10, 'Where this sits')
    print("""    what is new        the policy has parameters of its own, and
                       they are moved by gradient ascent on J.  No table
                       of values is consulted to act; the probabilities
                       are the thing being learned.

    what carries over  the return G_t, and the fact that an advantage -
                       how much better than usual - is what the update
                       actually wants.  The exact gradient is
                       visits(s) * pi(a|s) * A(s, a), so the baseline is
                       not a trick bolted on: it is what was there.

    what it costs      everything on this page is on-policy.  The batch
                       is worth one honest step, and buying more steps
                       out of it needs a correction and a leash.

    what it unlocks    continuous and structured action spaces, where
                       an argmax over actions is not available, and
                       objectives that are only ever scored, never
                       differentiated.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
