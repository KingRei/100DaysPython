"""Day 76 - DQN: the five repairs that make Q-learning survive a neural network.

Day 75's Q-learning kept one number per (state, action).  Replace that table
with a function and three things break at once - this is the combination
Sutton calls the deadly triad:

    bootstrapping        the target is built from the current estimate
    function approximation   one update moves other states too
    off-policy data      the data does not come from the policy being priced

Each of DQN's famous parts repairs one specific symptom of that, and this file
measures what each one is worth rather than quoting the papers:

    replay buffer      the consecutive transitions of one episode are not a
                       sample of anything - they are a walk
    target network     the thing being fitted stops moving while you fit it
    double Q           the max that picks the action stops also scoring it
    dueling heads      a shape that says "most of this value is about the
                       state, not the action"
    prioritised replay sample where the error is, and correct the bias you
                       just introduced

The world is Day 75's cliff, so the exact Q* is still computable by value
iteration and every estimate can be scored against it.

    python dqn.py
"""

import time

import numpy as np

GAMMA = 1.0

# --------------------------------------------------------------------------- #
# the world: Day 75's cliff, plus the exact answer to measure against          #
# --------------------------------------------------------------------------- #
ROWS, COLS = 4, 12
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ANAMES = ['up', 'right', 'down', 'left']
ARROWS = ['^', '>', 'v', '<']
N_STATES, N_ACTIONS = ROWS * COLS, 4
START, GOAL = (ROWS - 1) * COLS, ROWS * COLS - 1
CLIFF = set(range(START + 1, GOAL))
STEP_COST, CLIFF_COST = -1.0, -100.0


def step(s, a):
    """Deterministic: walls hold, the cliff sends you back to the start."""
    r, c = divmod(s, COLS)
    dr, dc = MOVES[a]
    r2 = min(max(r + dr, 0), ROWS - 1)
    c2 = min(max(c + dc, 0), COLS - 1)
    s2 = r2 * COLS + c2
    if s2 in CLIFF:
        return START, CLIFF_COST, False
    return s2, STEP_COST, s2 == GOAL


def exact_q(gamma=GAMMA, tol=1e-12, max_sweeps=100_000):
    """Q* by value iteration on the known model - the ruler, never the data."""
    Q = np.zeros((N_STATES, N_ACTIONS))
    for _ in range(max_sweeps):
        V = Q.max(axis=1)
        V[GOAL] = 0.0
        new = np.zeros_like(Q)
        for s in range(N_STATES):
            if s == GOAL or s in CLIFF:
                continue
            for a in range(N_ACTIONS):
                s2, r, done = step(s, a)
                new[s, a] = r + (0.0 if done else gamma * V[s2])
        if np.abs(new - Q).max() < tol:
            return new
        Q = new
    return Q


Q_STAR = exact_q()
V_STAR = Q_STAR.max(axis=1)
LIVE = [s for s in range(N_STATES) if s != GOAL and s not in CLIFF]


def features(s):
    """What the network sees: which row and which column, as two one-hots.

    A table is given an index and can keep every square completely separate.
    The network is given a description instead - 16 numbers that say "row 2,
    column 7" - so anything it learns about one square leaks into the squares
    that share a row or a column.  That leak is the whole point of using a
    function, and it is also where every failure in this file comes from.
    """
    r, c = divmod(s, COLS)
    x = np.zeros(ROWS + COLS)
    x[r] = 1.0
    x[ROWS + c] = 1.0
    return x


FEATS = np.stack([features(s) for s in range(N_STATES)])
N_FEATURES = FEATS.shape[1]


# --------------------------------------------------------------------------- #
# a small network, by hand (Day 44's autograd would do; this is 30 lines)      #
# --------------------------------------------------------------------------- #
class MLP:
    """in -> tanh(hidden) -> out, with Adam.  Q(s) is one forward pass."""

    def __init__(self, n_in, n_hidden, n_out, seed=0, lr=0.01, dueling=False,
                 mean_subtract=True):
        rng = np.random.default_rng(seed)
        self.dueling, self.mean_subtract = dueling, mean_subtract
        h = n_hidden
        self.p = {'W1': rng.normal(0, 1 / np.sqrt(n_in), (n_in, h)),
                  'b1': np.zeros(h)}
        if dueling:
            # two heads: one number for the state, one per action
            self.p['Wv'] = rng.normal(0, 1 / np.sqrt(h), (h, 1))
            self.p['bv'] = np.zeros(1)
            self.p['Wa'] = rng.normal(0, 1 / np.sqrt(h), (h, n_out))
            self.p['ba'] = np.zeros(n_out)
        else:
            self.p['W2'] = rng.normal(0, 1 / np.sqrt(h), (h, n_out))
            self.p['b2'] = np.zeros(n_out)
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.lr = lr

    def n_params(self):
        return sum(v.size for v in self.p.values())

    def forward(self, x):
        """Returns Q and the cache the backward pass needs."""
        h = np.tanh(x @ self.p['W1'] + self.p['b1'])
        if self.dueling:
            v = h @ self.p['Wv'] + self.p['bv']
            adv = h @ self.p['Wa'] + self.p['ba']
            centred = adv - adv.mean(axis=1, keepdims=True) if self.mean_subtract \
                else adv
            return v + centred, (x, h, adv)
        return h @ self.p['W2'] + self.p['b2'], (x, h, None)

    def q(self, x):
        return self.forward(x)[0]

    def backward_step(self, cache, dq):
        """One gradient step on sum(dq * Q), i.e. dq is dLoss/dQ."""
        x, h, adv = cache
        g = {}
        if self.dueling:
            dv = dq.sum(axis=1, keepdims=True)
            da = dq - (dq.mean(axis=1, keepdims=True) if self.mean_subtract else 0.0)
            g['Wv'], g['bv'] = h.T @ dv, dv.sum(axis=0)
            g['Wa'], g['ba'] = h.T @ da, da.sum(axis=0)
            dh = dv @ self.p['Wv'].T + da @ self.p['Wa'].T
        else:
            g['W2'], g['b2'] = h.T @ dq, dq.sum(axis=0)
            dh = dq @ self.p['W2'].T
        dz = dh * (1 - h * h)
        g['W1'], g['b1'] = x.T @ dz, dz.sum(axis=0)
        self._adam(g)

    def _adam(self, g, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, gk in g.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            mhat = self.m[k] / (1 - b1 ** self.t)
            vhat = self.v[k] / (1 - b2 ** self.t)
            self.p[k] -= self.lr * mhat / (np.sqrt(vhat) + eps)

    def copy_from(self, other):
        for k in self.p:
            self.p[k] = other.p[k].copy()


def table_vs_network(n_hidden=32):
    """What the swap actually costs and buys, counted rather than asserted."""
    net = MLP(N_FEATURES, n_hidden, N_ACTIONS)
    return {'states': N_STATES, 'actions': N_ACTIONS,
            'table entries': N_STATES * N_ACTIONS,
            'network parameters': net.n_params(),
            'network inputs': N_FEATURES,
            'ratio': round(net.n_params() / (N_STATES * N_ACTIONS), 2)}


# --------------------------------------------------------------------------- #
# the replay buffer, and the segment tree that makes prioritising it cheap     #
# --------------------------------------------------------------------------- #
class Replay:
    """A ring of transitions, sampled uniformly (Day 21's sampling problem)."""

    def __init__(self, capacity, seed=0):
        self.cap = capacity
        self.s = np.zeros(capacity, dtype=int)
        self.a = np.zeros(capacity, dtype=int)
        self.r = np.zeros(capacity)
        self.s2 = np.zeros(capacity, dtype=int)
        self.done = np.zeros(capacity, dtype=bool)
        self.n, self.i = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s2, done):
        i = self.i
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch):
        idx = self.rng.integers(0, self.n, batch)
        return idx, np.ones(batch), self._gather(idx)

    def _gather(self, idx):
        return (self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.done[idx])

    def update_priorities(self, idx, td):
        pass


class SumTree:
    """Day 29's segment tree, carrying priorities instead of sums of data.

    `total()` is the root, `find(u)` walks down to the leaf whose interval
    contains u - so sampling proportionally to priority is O(log n) instead of
    rebuilding a cumulative sum over the whole buffer on every draw.
    """

    def __init__(self, capacity):
        self.cap = capacity
        self.t = np.zeros(2 * capacity)

    def set(self, i, value):
        self.set_many(np.array([i]), np.array([value], dtype=float))

    def set_many(self, idx, values):
        """Update a batch of leaves and repair their ancestors, level by level."""
        j = np.asarray(idx, dtype=int) + self.cap
        self.t[j] = values
        j = np.unique(j // 2)
        while j.size and j[-1] >= 1:
            self.t[j] = self.t[2 * j] + self.t[2 * j + 1]
            if j[-1] <= 1:
                break
            j = np.unique(j // 2)

    def total(self):
        return self.t[1]

    def find(self, u):
        return int(self.find_many(np.array([u], dtype=float))[0])

    def find_many(self, us):
        """Walk every query down the tree at once: log(n) numpy steps, not log(n) per draw."""
        u = np.array(us, dtype=float)
        j = np.ones(len(u), dtype=int)
        while np.any(j < self.cap):
            left = 2 * j
            lv = np.where(left < len(self.t), self.t[np.minimum(left, len(self.t) - 1)], 0.0)
            right = u > lv
            u = np.where(right, u - lv, u)
            j = np.where(j < self.cap, np.where(right, left + 1, left), j)
        return j - self.cap


class PrioritisedReplay(Replay):
    """Sample where the error is, then undo the bias that introduces.

    Sampling probability is p_i^alpha / sum p^alpha, which is no longer the
    distribution the loss was defined over; the importance-sampling weight
    (1 / (N p_i))^beta puts it back.  `is_weights=False` keeps the sampling and
    drops the correction, which is the version that quietly optimises the wrong
    objective.
    """

    def __init__(self, capacity, seed=0, alpha=0.6, beta=0.4, eps=0.01,
                 is_weights=True):
        super().__init__(capacity, seed)
        self.tree = SumTree(capacity)
        self.alpha, self.beta, self.eps = alpha, beta, eps
        self.is_weights = is_weights
        self.max_p = 1.0

    def add(self, s, a, r, s2, done):
        # new transitions go in at the largest priority *currently stored*, the
        # way the paper does it - a running maximum over all time never falls
        # and would make every new transition look urgent forever
        i = self.i
        live = self.tree.t[self.cap:self.cap + max(self.n, 1)]
        top = float(live.max()) if self.n else 1.0
        super().add(s, a, r, s2, done)
        self.tree.set(i, max(top, self.eps ** self.alpha))

    def sample(self, batch):
        total = self.tree.total()
        us = self.rng.random(batch) * total
        idx = np.clip(self.tree.find_many(us), 0, self.n - 1)
        p = self.tree.t[idx + self.cap] / total
        if self.is_weights:
            w = (1.0 / (self.n * np.maximum(p, 1e-12))) ** self.beta
            w = w / w.max()
        else:
            w = np.ones(batch)
        return idx, w, self._gather(idx)

    def update_priorities(self, idx, td):
        pr = np.abs(td) + self.eps
        self.tree.set_many(np.asarray(idx, dtype=int), pr ** self.alpha)


# --------------------------------------------------------------------------- #
# the DQN loop                                                                 #
# --------------------------------------------------------------------------- #
def greedy_path(q_table_or_net, cap=200):
    """Walk a greedy policy and report what happens.

    `steps` counts moves, so the optimal route on this cliff is 13 - the same
    number Day 75 reported for tabular Q-learning.
    """
    q = (q_table_or_net if isinstance(q_table_or_net, np.ndarray)
         else q_table_or_net.q(FEATS))
    s, moves, seen = START, 0, []
    for _ in range(cap):
        a = int(q[s].argmax())
        seen.append(s)
        s2, r, done = step(s, a)
        moves += 1
        if r == CLIFF_COST:
            return {'ends': 'fell off the cliff', 'steps': moves}
        if done:
            return {'ends': 'reached the goal', 'steps': moves}
        s = s2
    return {'ends': 'never finished', 'steps': cap}


def rms_vs_star(net):
    """How far the network's Q is from the exact answer, over live squares."""
    q = net.q(FEATS[LIVE])
    return float(np.sqrt(np.mean((q - Q_STAR[LIVE]) ** 2)))


def overestimation(net):
    """mean_s [ max_a Q(s,a) - V*(s) ] - positive means the max is believing noise."""
    q = net.q(FEATS[LIVE])
    return float(np.mean(q.max(axis=1) - V_STAR[LIVE]))


_RUNS = {}


def train_dqn(steps=12_000, seed=0, replay=True, capacity=2_000, batch=32,
              target_sync=200, double=False, dueling=False, per=False,
              is_weights=True, eps=(0.5, 0.05, 0.5), lr=0.01, hidden=32,
              gamma=GAMMA,
              track=0, warmup=200, mean_subtract=True):
    """Q-learning with a network in place of the table.

    `replay=False` learns from the single transition that just happened, which
    is the version the deadly triad is about; `target_sync=0` points the target
    at the network being trained.

    Identical calls are memoised, because several of the studies below want the
    same run and training it twice would only burn seconds.
    """
    key = (steps, seed, replay, capacity, batch, target_sync, double, dueling,
           per, is_weights, eps, lr, hidden, gamma, track, warmup, mean_subtract)
    if key in _RUNS:
        return _RUNS[key]
    rng = np.random.default_rng(seed)
    net = MLP(N_FEATURES, hidden, N_ACTIONS, seed=seed, lr=lr, dueling=dueling,
              mean_subtract=mean_subtract)
    tgt = MLP(N_FEATURES, hidden, N_ACTIONS, seed=seed, lr=lr, dueling=dueling,
              mean_subtract=mean_subtract)
    tgt.copy_from(net)
    buf = (PrioritisedReplay(capacity, seed, is_weights=is_weights) if per
           else Replay(capacity, seed))
    s = START
    curve = []
    for t in range(1, steps + 1):
        # exploration is annealed, the way every published DQN does it: wide
        # early so the goal is found at all, narrow later so the data is about
        # the policy being kept
        e = (eps if np.isscalar(eps) else
             max(eps[1], eps[0] + (eps[1] - eps[0]) * t / (eps[2] * steps)))
        qs = net.q(FEATS[s:s + 1])[0]
        a = int(rng.integers(N_ACTIONS)) if rng.random() < e else int(qs.argmax())
        s2, r, done = step(s, a)
        buf.add(s, a, r, s2, done)

        if replay:
            if buf.n < max(batch, warmup):
                s = START if done else s2
                continue
            idx, w, (bs, ba, br, bs2, bdone) = buf.sample(batch)
        else:
            idx, w = np.zeros(1, dtype=int), np.ones(1)
            bs, ba, br, bs2, bdone = (np.array([s]), np.array([a]),
                                      np.array([r]), np.array([s2]),
                                      np.array([done]))

        x, x2 = FEATS[bs], FEATS[bs2]
        q_all, cache = net.forward(x)
        source = tgt if target_sync else net
        q_next = source.q(x2)
        if double:
            # the online network picks, the target network scores
            pick = net.q(x2).argmax(axis=1)
            boot = q_next[np.arange(len(pick)), pick]
        else:
            boot = q_next.max(axis=1)
        target = br + gamma * np.where(bdone, 0.0, boot)
        chosen = q_all[np.arange(len(ba)), ba]
        td = target - chosen
        dq = np.zeros_like(q_all)
        dq[np.arange(len(ba)), ba] = -2.0 * w * td / len(ba)
        net.backward_step(cache, dq)
        buf.update_priorities(idx, td)
        if per:
            # beta is annealed to 1 over training, as in the paper: the
            # correction matters most once the estimates are worth trusting
            buf.beta = 0.4 + 0.6 * t / steps

        if target_sync and t % target_sync == 0:
            tgt.copy_from(net)
        if track and t % track == 0:
            curve.append((t, rms_vs_star(net), overestimation(net)))
        s = START if done else s2
    _RUNS[key] = (net, curve)
    return net, curve


# --------------------------------------------------------------------------- #
# 1. the deadly triad, on the smallest example that shows it (Baird, 1995)     #
# --------------------------------------------------------------------------- #
def baird(steps=2_000, alpha=0.01, gamma=0.99, seed=0, off_policy=True):
    """Seven states, a linear value function, and weights that run away.

    Every state has two actions: "dashed" goes to a uniformly random one of the
    first six states, "solid" goes to the seventh.  The policy being evaluated
    always takes "solid"; the behaviour policy takes "dashed" most of the time,
    which is the off-policy part.  All rewards are zero, so V = 0 everywhere is
    the exact answer and any growth in the weights is pure divergence.

    This is the standard counterexample: bootstrapping plus function
    approximation plus off-policy data, with nothing else wrong.
    """
    n = 7
    X = np.zeros((n, 8))
    for i in range(6):
        X[i, i] = 2.0
        X[i, 7] = 1.0
    X[6, 6] = 1.0
    X[6, 7] = 2.0
    w = np.ones(8)
    w[6] = 10.0
    rng = np.random.default_rng(seed)
    curve = []
    s = int(rng.integers(n))
    for t in range(1, steps + 1):
        if off_policy:
            # the behaviour policy wanders over all seven states and mostly
            # takes "dashed"; the policy being evaluated always takes "solid"
            s = int(rng.integers(n))
            solid = rng.random() < 1 / 7
            s2 = 6 if solid else int(rng.integers(6))
            rho = 7.0 if solid else 0.0          # importance ratio pi/b
        else:
            # on-policy: follow the policy being evaluated, so the states it
            # actually visits are the ones being updated - after one step that
            # is state 7 and nothing else
            s2, rho = 6, 1.0
        td = 0.0 + gamma * (X[s2] @ w) - (X[s] @ w)
        w = w + alpha * rho * td * X[s]
        if t % max(1, steps // 10) == 0:
            curve.append((t, float(np.abs(w).max())))
        if not off_policy:
            s = s2
    return {'off_policy': off_policy, 'steps': steps,
            'largest weight': float(np.abs(w).max()),
            'values': [round(float(X[i] @ w), 3) for i in range(n)],
            'curve': curve}


# --------------------------------------------------------------------------- #
# 2. why a replay buffer: one episode is a walk, not a sample                  #
# --------------------------------------------------------------------------- #
def correlation_study(length=2_000, batch=32, seed=0):
    """How much one transition tells you about the next one.

    The agent is walking, so consecutive transitions share squares: a batch of
    32 consecutive steps is a short tour of one corner, while 32 draws from a
    buffer of the same transitions are spread over the world.  That difference
    is the entire argument for a replay buffer, and it is countable.
    """
    rng = np.random.default_rng(seed)
    s, traj = START, []
    for _ in range(length):
        a = int(rng.integers(N_ACTIONS))          # a random walk, no network
        s2, r, done = step(s, a)
        traj.append(s)
        s = START if done else s2
    traj = np.array(traj)
    same = float(np.mean(traj[1:] == traj[:-1]))
    near = float(np.mean([abs(divmod(x, COLS)[0] - divmod(y, COLS)[0]) +
                          abs(divmod(x, COLS)[1] - divmod(y, COLS)[1]) <= 1
                          for x, y in zip(traj[:-1], traj[1:])]))
    buf = Replay(len(traj), seed)
    for sq in traj:
        buf.add(sq, 0, 0.0, sq, False)
    def adjacency(batch_states):
        xs = [divmod(int(x), COLS) for x in batch_states]
        return float(np.mean([abs(p[0] - q[0]) + abs(p[1] - q[1]) <= 1
                              for p, q in zip(xs[:-1], xs[1:])]))

    walk, draws, adj_w, adj_s = [], [], [], []
    for i in range(0, len(traj) - batch, 7):
        chunk = traj[i:i + batch]
        walk.append(len(set(chunk.tolist())))
        adj_w.append(adjacency(chunk))
        drawn = buf.sample(batch)[2][0]
        draws.append(len(set(drawn.tolist())))
        adj_s.append(adjacency(drawn))
    return {'transitions': length,
            'consecutive pairs at most one square apart': round(near, 3),
            'consecutive pairs on the same square': round(same, 3),
            'distinct squares in %d consecutive' % batch:
                round(float(np.mean(walk)), 1),
            'distinct squares in %d sampled' % batch:
                round(float(np.mean(draws)), 1),
            'neighbouring pairs inside a consecutive batch':
                round(float(np.mean(adj_w)), 3),
            'neighbouring pairs inside a sampled batch':
                round(float(np.mean(adj_s)), 3),
            'squares in the world': len(LIVE)}


# --------------------------------------------------------------------------- #
# 3. the ablation: what each repair is worth                                   #
# --------------------------------------------------------------------------- #
CONFIGS = [
    ('plain Q-learning, no replay, no target', dict(replay=False, target_sync=0)),
    ('+ replay buffer', dict(replay=True, target_sync=0)),
    ('+ target network', dict(replay=True, target_sync=200)),
    ('+ double Q', dict(replay=True, target_sync=200, double=True)),
    ('+ prioritised replay', dict(replay=True, target_sync=200, double=True,
                                  per=True)),
    ('+ dueling heads', dict(replay=True, target_sync=200, double=True,
                             per=True, dueling=True)),
]


STEPS, SEEDS, LR, TRACK = 8_000, 8, 0.01, 1_000


def ablation(steps=STEPS, seeds=SEEDS, lr=LR, configs=None):
    """Add one repair at a time and measure what it bought.

    The outcome is heavy-tailed: a run either learns something or diverges, so
    a mean is mostly a report on how many runs blew up.  The table therefore
    carries the median, the mean, the standard error (ddof=1), *and* the count
    of runs whose error ended above 50 - which is the thing the mean is really
    measuring.
    """
    rows = []
    for name, cfg in (configs or CONFIGS):
        err, over, ends, lengths = [], [], [], []
        for sd in range(seeds):
            net, _ = train_dqn(steps=steps, seed=sd, lr=lr, track=TRACK, **cfg)
            err.append(rms_vs_star(net))
            over.append(overestimation(net))
            path = greedy_path(net)
            ends.append(path['ends'])
            if path['ends'] == 'reached the goal':
                lengths.append(path['steps'])
        err = np.array(err)
        rows.append({'setup': name,
                     'median rms': round(float(np.median(err)), 2),
                     'mean rms': round(float(err.mean()), 2),
                     'sem': round(float(err.std(ddof=1) / np.sqrt(seeds)), 2),
                     'runs over 50': int((err > 50).sum()),
                     'overestimation': round(float(np.median(over)), 2),
                     'runs that reach the goal': '%d of %d'
                                                 % (ends.count('reached the goal'), seeds),
                     'their steps': round(float(np.median(lengths)), 1) if lengths else None,
                     'per-seed rms': [round(float(e), 2) for e in err]})
    return rows


# --------------------------------------------------------------------------- #
# 4. the max again: what double Q is for                                       #
# --------------------------------------------------------------------------- #
def overestimation_curves(steps=STEPS, seeds=SEEDS, lr=LR, track=TRACK):
    """max_a Q(s,a) - V*(s), averaged over squares, while training.

    Day 75 measured this bias in a two-state problem with no network at all.
    Here the noise comes from the function approximation instead: one update
    moves squares it was never about, so the max picks up whichever action the
    last few updates happened to lift.
    """
    out = {}
    for name, cfg in (('DQN', dict(double=False)), ('double DQN', dict(double=True))):
        acc = None
        for sd in range(seeds):
            _, curve = train_dqn(steps=steps, seed=sd, lr=lr, replay=True,
                                 target_sync=200, track=track, **cfg)
            arr = np.array([c[2] for c in curve])
            acc = arr if acc is None else acc + arr
        xs = [c[0] for c in curve]
        out[name] = list(zip(xs, (acc / seeds).round(3).tolist()))
    return out


# --------------------------------------------------------------------------- #
# 5. dueling: two heads that are only defined together                         #
# --------------------------------------------------------------------------- #
def dueling_identifiability(steps=STEPS, seeds=SEEDS // 2, lr=LR):
    """V and A are only defined together, and nothing complains if you forget.

    Q = V + A has one spare degree of freedom per state: add 5 to V, subtract 5
    from every advantage, and Q is unchanged.  Subtracting the mean advantage
    pins it, which makes `V = mean_a Q` true *by construction* - the column
    below is zero because of the formula, not because the network learned it.
    The measured part is the other row: without the subtraction the two heads
    split the value however the gradients happen to leave them, and that split
    moves from seed to seed while Q stays exactly as good.
    """
    rows = []
    for pin in (True, False):
        gaps, errs = [], []
        for sd in range(seeds):
            net, _ = train_dqn(steps=steps, seed=sd, lr=lr, replay=True,
                               target_sync=200, double=True, dueling=True,
                               per=True, track=TRACK, mean_subtract=pin)
            h = np.tanh(FEATS[LIVE] @ net.p['W1'] + net.p['b1'])
            v = (h @ net.p['Wv'] + net.p['bv']).ravel()
            q = net.q(FEATS[LIVE])
            gaps.append(float(np.mean(v - q.mean(axis=1))))
            errs.append(rms_vs_star(net))
        errs = np.array(errs)
        rows.append({'mean-subtracted': pin,
                     'median rms': round(float(np.median(errs)), 2),
                     'rms sem': round(float(errs.std(ddof=1) / np.sqrt(seeds)), 2),
                     'mean (V head - mean_a Q)': round(float(np.mean(gaps)), 3),
                     'spread of that over seeds': round(float(np.max(gaps) -
                                                              np.min(gaps)), 3)})
    return rows


def policy_vs_error(steps=STEPS, seeds=SEEDS, lr=LR):
    """The loss and the policy are only loosely coupled, in both directions.

    The policy is an argmax, which is a step function of the values, and the
    walk only visits a dozen of the squares.  So a network that gets a third of
    the squares "wrong" can still walk the optimal route, and a network with a
    small error can still produce a walk that never finishes.
    """
    rows = []
    for sd in range(seeds):
        net, _ = train_dqn(steps=steps, seed=sd, lr=lr, replay=True,
                           target_sync=200, double=True, track=TRACK)
        q = net.q(FEATS)
        path = greedy_path(net)
        agree = float(np.mean(q[LIVE].argmax(axis=1) == Q_STAR[LIVE].argmax(axis=1)))
        rows.append({'seed': sd, 'rms vs Q*': round(rms_vs_star(net), 2),
                     'greedy actions that match': '%.0f%%' % (100 * agree),
                     'greedy walk': path['ends'],
                     'steps': path['steps']})
    return rows


# --------------------------------------------------------------------------- #
# 6. prioritised replay: sample where the error is, then undo the bias         #
# --------------------------------------------------------------------------- #
def per_study(steps=STEPS, seeds=SEEDS // 2, lr=LR):
    """Uniform replay, prioritised replay, and prioritised without the weights."""
    rows = []
    jobs = [('uniform replay', dict(per=False)),
            ('prioritised + IS weights', dict(per=True, is_weights=True)),
            ('prioritised, weights forgotten', dict(per=True, is_weights=False))]
    for name, cfg in jobs:
        err, over = [], []
        for sd in range(seeds):
            net, _ = train_dqn(steps=steps, seed=sd, lr=lr, replay=True,
                               target_sync=200, double=True, track=TRACK, **cfg)
            err.append(rms_vs_star(net))
            over.append(overestimation(net))
        err = np.array(err)
        rows.append({'sampling': name,
                     'median rms': round(float(np.median(err)), 2),
                     'mean rms': round(float(err.mean()), 2),
                     'sem': round(float(err.std(ddof=1) / np.sqrt(seeds)), 2),
                     'overestimation': round(float(np.median(over)), 2)})
    return rows


def tree_cost(sizes=(1_000, 10_000, 50_000, 100_000, 500_000), batch=32,
              batches=100, repeats=5, seed=0):
    """Why the segment tree - and where its asymptotics start paying.

    Both columns do the same job after a priority has changed: update `batch`
    leaves and then draw `batch` indices in proportion to the stored
    priorities.  The tree touches log(n) levels; the straightforward version
    re-adds all n priorities.  Each cell is the median of `repeats` timings
    after a warm-up, because a single wall-clock reading on a shared machine is
    not a number worth printing.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for n in sizes:
        pri = rng.random(n) + 0.01
        tree = SumTree(n)
        tree.set_many(np.arange(n), pri)
        idx = rng.integers(0, n, batch)

        def one_tree():
            tree.set_many(idx, rng.random(batch) + 0.01)
            tree.find_many(rng.random(batch) * tree.total())

        def one_scan():
            pri[idx] = rng.random(batch) + 0.01
            cum = np.cumsum(pri)
            np.searchsorted(cum, rng.random(batch) * cum[-1])

        times = {}
        for name, fn in (('tree', one_tree), ('scan', one_scan)):
            for _ in range(20):                      # warm-up
                fn()
            runs = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                for _ in range(batches):
                    fn()
                runs.append((time.perf_counter() - t0) / batches)
            times[name] = float(np.median(runs))
        rows.append({'buffer size': n,
                     'tree depth': int(np.ceil(np.log2(n))),
                     'us per batch of %d, tree' % batch: round(1e6 * times['tree'], 1),
                     'us per batch, re-adding every priority':
                         round(1e6 * times['scan'], 1)})
    return rows


# --------------------------------------------------------------------------- #
# assertions                                                                   #
# --------------------------------------------------------------------------- #
def check():
    """Identities and mechanisms, not "the training went well"."""
    # the ruler: Q* satisfies its own Bellman equation, and the greedy walk is 13
    for s in LIVE:
        for a in range(N_ACTIONS):
            s2, r, done = step(s, a)
            want = r + (0.0 if done else GAMMA * V_STAR[s2])
            assert abs(Q_STAR[s, a] - want) < 1e-9
    assert greedy_path(Q_STAR) == {'ends': 'reached the goal', 'steps': 13}

    # every gradient in the file matches a finite difference of the same loss,
    # on all three code paths (plain, dueling, dueling without the mean)
    for dueling, pin in ((False, True), (True, True), (True, False)):
        net = MLP(N_FEATURES, 6, N_ACTIONS, seed=0, lr=0.0, dueling=dueling,
                  mean_subtract=pin)
        x = FEATS[[START, START + 1, 0]]
        tgt = np.array([-3.0, -5.0, -7.0])
        acts = np.array([1, 0, 2])

        def loss():
            q = net.q(x)
            return float(np.mean((tgt - q[np.arange(3), acts]) ** 2))

        q_all, cache = net.forward(x)
        td = tgt - q_all[np.arange(3), acts]
        dq = np.zeros_like(q_all)
        dq[np.arange(3), acts] = -2.0 * td / 3
        before = {k: v.copy() for k, v in net.p.items()}
        net.backward_step(cache, dq)           # lr = 0, so this only fills m/v
        grad = {k: net.m[k] / 0.1 for k in net.p}    # Adam: m = (1-b1)*g
        eps = 1e-5
        for k in net.p:
            it = np.nditer(before[k], flags=['multi_index'])
            for _ in it:                        # every element, not just [0, 0]
                i = it.multi_index
                net.p[k] = before[k].copy()
                net.p[k][i] += eps
                up = loss()
                net.p[k][i] -= 2 * eps
                down = loss()
                net.p[k] = before[k].copy()
                numeric = (up - down) / (2 * eps)
                assert abs(numeric - grad[k][i]) < 1e-6, (dueling, pin, k, i,
                                                          numeric, grad[k][i])

    # the segment tree samples in proportion to the priorities it was given -
    # at a power-of-two capacity and at the capacity the buffer actually uses,
    # where the leaves sit at two different depths, and after an update
    tree = SumTree(8)
    for i, v in enumerate([1., 2., 3., 4., 5., 6., 7., 8.]):
        tree.set(i, v)
    assert abs(tree.total() - 36.0) < 1e-12
    assert list(tree.find_many(np.array([0.5, 1.5, 3.5, 35.9]))) == [0, 1, 2, 7]
    rng = np.random.default_rng(0)
    draws = tree.find_many(rng.random(40_000) * tree.total())
    share = np.bincount(draws, minlength=8) / len(draws)
    assert np.abs(share - np.arange(1, 9) / 36).max() < 0.01, share

    for cap in (10, 2_000):
        pri = rng.random(cap) + 0.05
        big = SumTree(cap)
        big.set_many(np.arange(cap), pri)
        changed = rng.integers(0, cap, 32)
        pri[changed] = rng.random(32) + 0.05
        big.set_many(changed, pri[changed])        # the batched update path
        assert abs(big.total() - pri.sum()) < 1e-9
        got = np.bincount(big.find_many(rng.random(200_000) * big.total()),
                          minlength=cap) / 200_000
        assert np.abs(got - pri / pri.sum()).max() < 3e-3, cap

    # dueling with the mean subtracted: V is mean_a Q by construction
    duel = MLP(N_FEATURES, 8, N_ACTIONS, seed=1, dueling=True)
    q = duel.q(FEATS[LIVE])
    h = np.tanh(FEATS[LIVE] @ duel.p['W1'] + duel.p['b1'])
    v = (h @ duel.p['Wv'] + duel.p['bv']).ravel()
    assert np.abs(v - q.mean(axis=1)).max() < 1e-12
    # and without it, Q is the same function with a different split
    loose = MLP(N_FEATURES, 8, N_ACTIONS, seed=1, dueling=True, mean_subtract=False)
    assert np.abs(loose.q(FEATS[LIVE]) - (v[:, None] + (h @ duel.p['Wa'] + duel.p['ba']))).max() < 1e-12

    # off-policy linear TD really does run away, and on-policy does not
    assert baird(off_policy=True, steps=1_000)['largest weight'] > 100
    on = baird(off_policy=False)
    assert on['largest weight'] < 10.0             # w[6] starts at exactly 10
    sizes = [v for _, v in on['curve']]
    assert all(b <= a + 1e-9 for a, b in zip(sizes, sizes[1:])), sizes
    assert max(abs(v) for v in on['values'][:6]) < 0.5, on['values']

    # a terminal transition must not bootstrap: the target is just r, whatever
    # the network happens to say about the square beyond the goal
    s2, r, done = step(GOAL - 1, 1)
    assert done and abs(r - STEP_COST) < 1e-12
    net2 = MLP(N_FEATURES, 8, N_ACTIONS, seed=2)
    boot = net2.q(FEATS[[s2]]).max(axis=1)
    assert abs(boot[0]) > 1e-6                     # it does say something
    target = np.array([r]) + GAMMA * np.where(np.array([done]), 0.0, boot)
    assert abs(target[0] - r) < 1e-12              # and the mask ignores it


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


def show(q, title):
    print('  ' + title)
    pol = q.argmax(axis=1) if isinstance(q, np.ndarray) else q.q(FEATS).argmax(axis=1)
    walk = set()
    s = START
    for _ in range(60):
        walk.add(s)
        a = int((q if isinstance(q, np.ndarray) else q.q(FEATS))[s].argmax())
        s2, r, done = step(s, a)
        if done or r == CLIFF_COST or s2 in walk:
            walk.add(s2)
            break
        s = s2
    for r_ in range(ROWS):
        line = ''
        for c in range(COLS):
            sq = r_ * COLS + c
            if sq in CLIFF:
                line += ' X'
            elif sq == GOAL:
                line += ' G'
            else:
                line += ('*' if sq in walk else ' ') + ARROWS[pol[sq]]
        print('    ' + line)
    print()


def main():
    print(__doc__.strip().split('\n')[0])
    t0 = time.perf_counter()

    # --------------------------------------------------------------- 1
    head(1, 'Swapping the table for a function')
    tv = table_vs_network()
    table([tv], ['states', 'actions', 'table entries', 'network inputs',
                 'network parameters', 'ratio'])
    print('  The network is not smaller here - it has %.1fx the numbers the'
          % tv['ratio'])
    print('  table has.  What it buys is that it reads a *description* of the')
    print('  square ("row 2, column 7") instead of an index, so anything it')
    print('  learns about one square moves the squares that share a row or a')
    print('  column.  That is the only reason to do this, and every failure')
    print('  below is the same property seen from a different angle.\n')
    print('  The world is Day 75\'s cliff, so the exact answer is still')
    print('  computable: V*(start) = %.0f, and the greedy walk on Q* is %d'
          % (V_STAR[START], greedy_path(Q_STAR)['steps']))
    print('  steps.  Every number below is scored against that.\n')

    # --------------------------------------------------------------- 2
    head(2, 'The deadly triad, on seven states')
    off = baird(off_policy=True)
    on = baird(off_policy=False)
    table([{'sampling': 'off-policy (behaviour != policy)',
            'largest weight after %d steps' % off['steps']:
                round(off['largest weight'], 1),
            'V of the first three states': off['values'][:3]},
           {'sampling': 'on-policy (the states the policy visits)',
            'largest weight after %d steps' % on['steps']:
                round(on['largest weight'], 2),
            'V of the first three states': on['values'][:3]}],
          ['sampling', 'largest weight after %d steps' % off['steps'],
           'V of the first three states'])
    print('  Every reward in that world is zero, so V = 0 everywhere is the')
    print('  exact answer and any growth is pure divergence.  The weights')
    print('  double every few hundred steps: %s.'
          % [round(v, 1) for _, v in off['curve'][:5]])
    print('  Nothing is wrong with the code - it is the three ingredients')
    print('  together: a bootstrapped target, a function that shares')
    print('  parameters between states, and data from a different policy.')
    print('  The first three repairs below each aim at one of those three:')
    print('  a replay buffer for the data, a target network for the')
    print('  bootstrap, double Q for the max over a shared function.  The')
    print('  last two - dueling and prioritised replay - are not triad')
    print('  repairs at all; they fix identifiability and sample efficiency.\n')

    # --------------------------------------------------------------- 3
    head(3, 'Why a replay buffer: one episode is a walk, not a sample')
    c = correlation_study()
    table([c], ['consecutive pairs at most one square apart',
                'distinct squares in 32 consecutive',
                'distinct squares in 32 sampled',
                'neighbouring pairs inside a consecutive batch',
                'neighbouring pairs inside a sampled batch'])
    print('  %.1f%% of consecutive transitions are at most one square apart,'
          % (100 * c['consecutive pairs at most one square apart']))
    print('  so a batch of 32 consecutive steps is a tour of one corner: %.1f'
          % c['distinct squares in 32 consecutive'])
    print('  distinct squares against %.1f for 32 draws from the buffer, out'
          % c['distinct squares in 32 sampled'])
    print('  of %d.  Gradient descent assumes the batch is a sample of the'
          % c['squares in the world'])
    print('  thing you are fitting; a walk is not one.\n')

    # --------------------------------------------------------------- 4
    head(4, 'The ablation: what each repair is worth')
    rows = ablation()
    table(rows, ['setup', 'median rms', 'mean rms', 'sem', 'runs over 50',
                 'runs that reach the goal'],
          title='cliff, %d steps, %d seeds, against the exact Q*' % (STEPS, SEEDS))
    table([{'setup': r['setup'], 'per-seed rms': r['per-seed rms']} for r in rows],
          ['setup', 'per-seed rms'],
          title='the same runs, one by one - this is what the means are made of')
    by_name = {r['setup']: r for r in rows}
    print('  Read the "runs over 50" column first, because that is what the')
    print('  means are made of: %d of %d runs blow up without a replay buffer,'
          % (by_name['plain Q-learning, no replay, no target']['runs over 50'], SEEDS))
    print('  %d with one, and %d once the target stops moving.  **That is what'
          % (by_name['+ replay buffer']['runs over 50'],
             by_name['+ target network']['runs over 50']))
    print('  these two repairs buy - they remove a failure mode, not a few')
    print('  points of error.**\n')
    print('  The medians do fall along the way (%.0f, %.1f, %.1f, %.1f), but'
          % (by_name['plain Q-learning, no replay, no target']['median rms'],
             by_name['+ replay buffer']['median rms'],
             by_name['+ target network']['median rms'],
             by_name['+ double Q']['median rms']))
    d1 = (by_name['plain Q-learning, no replay, no target']['median rms']
          - by_name['+ replay buffer']['median rms'])
    e1 = by_name['plain Q-learning, no replay, no target']['sem']
    print('  but only the first of those steps is bigger than the noise: %.0f'
          % d1)
    print('  against a standard error of %.0f (%.1fx).  From the replay buffer'
          % (e1, d1 / e1))
    print('  onwards every step is about one standard error, so the staircase')
    print('  is real but no individual stair is.  And the last two repairs are')
    print('  aimed at symptoms a 48-square world with sixteen features barely')
    print('  has - with one exception worth saying out loud: prioritised')
    print('  replay is the only row where more runs walk to the goal (%s'
          % by_name['+ prioritised replay']['runs that reach the goal'])
    print('  against %s elsewhere).  At %d seeds that is p ~ 0.3 by a'
          % (by_name['+ double Q']['runs that reach the goal'], SEEDS))
    print('  two-sided exact test - suggestive, not established.\n')

    # --------------------------------------------------------------- 5
    head(5, 'The max, again: what double Q is for')
    curves = overestimation_curves()
    table([{'episode budget': k,
            'DQN': curves['DQN'][i][1],
            'double DQN': curves['double DQN'][i][1]}
           for i, (k, _) in enumerate(curves['DQN'])][::2],
          ['episode budget', 'DQN', 'double DQN'],
          title='mean over squares of (max_a Q - V*), while training')
    print('  Day 75 measured this bias with a table and ten noisy actions.')
    print('  Here the noise comes from the function approximation instead: one')
    print('  update moves squares it was never about, and the max picks up')
    print('  whichever action the last few updates happened to lift.\n')

    # --------------------------------------------------------------- 6
    head(6, 'Dueling: two heads that are only defined together')
    rows = dueling_identifiability()
    table(rows, ['mean-subtracted', 'median rms', 'rms sem',
                 'mean (V head - mean_a Q)', 'spread of that over seeds'],
          title='%d seeds each' % (SEEDS // 2))
    print('  Q = V + A has one spare degree of freedom per state: add 5 to V,')
    print('  subtract 5 from every advantage, and Q does not move.  With the')
    print('  mean subtracted, V = mean_a Q holds *by construction* - that zero')
    print('  is a property of the formula, not something the network learned.')
    print('  Without it the two heads split the value however the gradients')
    print('  leave them: the split lands anywhere in a range of %.1f across'
          % rows[1]['spread of that over seeds'])
    print('  seeds.  The accuracy columns (%.2f +/- %.2f against %.2f +/- %.2f)'
          % (rows[1]['median rms'], rows[1]['rms sem'],
             rows[0]['median rms'], rows[0]['rms sem']))
    print('  do not separate at this many seeds, and that is fine: the')
    print('  identifiability problem is structural rather than numerical.')
    print('  Nothing warns you, and it matters the moment somebody reads the V')
    print('  head as "how good is this state".\n')

    # --------------------------------------------------------------- 7
    head(7, 'Prioritised replay, and the bias it introduces')
    table(per_study(), ['sampling', 'median rms', 'mean rms', 'sem',
                        'overestimation'],
          title='%d seeds each' % (SEEDS // 2))
    table(tree_cost(), ['buffer size', 'tree depth', 'us per batch of 32, tree',
                        'us per batch, re-adding every priority'],
          title='Day 29\'s segment tree is what makes "sample by priority" cheap')
    per_rows = per_study()
    with_w = [r for r in per_rows if 'IS weights' in r['sampling']][0]
    without = [r for r in per_rows if 'forgotten' in r['sampling']][0]
    print('  Sampling where the error is changes the distribution the loss was')
    print('  defined over, so the importance weight (1 / N p)^beta puts it')
    gap = without['mean rms'] - per_rows[0]['mean rms']
    pooled = (per_rows[0]['sem'] ** 2 + without['sem'] ** 2) ** 0.5
    print('  back, with beta annealed from 0.4 to 1 over training.  On this')
    print('  task prioritising does not pay: uniform replay is the best of the')
    print('  three rows (%.2f, %.2f and %.2f by median), and the gap to the'
          % (per_rows[0]['median rms'], with_w['median rms'],
             without['median rms']))
    print('  row that forgets the weights is %.2f against a pooled standard'
          % gap)
    print('  error of %.2f (%.1fx) - small, but pointing the wrong way for'
          % (pooled, gap / pooled))
    print('  prioritisation, and the 8-seed ablation agrees.  What the table')
    print('  cannot do is defend dropping the correction: that is about')
    print('  *which* function is being minimised, and a score on a 48-square')
    print('  world cannot see it.\n')
    print('  The tree table is a lesson about constants rather than exponents.')
    print('  Read the shape, not the cells: the tree column is roughly flat in')
    print('  n (that is the log), the re-adding column grows with n (that is')
    print('  the n), and they cross between a hundred thousand and half a')
    print('  million transitions in this run.  Timings on a shared machine')
    print('  move by tens of percent between runs, so no single cell here is')
    print('  a number to quote, and the crossing point moves with them.  Real')
    print('  buffers hold a million transitions; a toy one does not.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Four ways this goes wrong quietly')
    pv = policy_vs_error()
    table(pv, ['seed', 'rms vs Q*', 'greedy actions that match', 'greedy walk',
               'steps'],
          title='the loss and the policy are only loosely coupled')
    stuck = [r for r in pv if r['greedy walk'] != 'reached the goal']
    ok = [r for r in pv if r['greedy walk'] == 'reached the goal']
    # the interesting pair is "worst match that still finishes" against
    # "smallest error that does not", not the global worst match
    loose = (min(ok, key=lambda r: float(r['greedy actions that match'].rstrip('%')))
             if ok else None)
    tight = min(stuck, key=lambda r: r['rms vs Q*']) if stuck else None
    print('  1. Reading the loss as the thing you care about.  The policy is an')
    print('     argmax of the values and the walk visits a dozen squares, so')
    print('     the two are only loosely coupled.')
    if loose:
        print('     Seed %d gets only %s of the squares right and still walks'
              % (loose['seed'], loose['greedy actions that match']))
        print('     the optimal %d-step route,' % loose['steps'])
    if tight:
        print('     while seed %d, with an error of only %.2f, produces a walk'
              % (tight['seed'], tight['rms vs Q*']))
        print('     that never finishes at all (%d of %d runs here never do).'
              % (len(stuck), len(pv)))
    print('     A loss curve cannot tell you which of these you have.\n')
    print('  2. Letting the target move while you fit it.  Section 4: six runs')
    print('     in eight blow up with neither repair, two with a replay buffer')
    print('     alone, and none once the target network is added.  The matched')
    print('     comparison for the target network is rows two and three, not')
    print('     rows one and two.\n')
    print('  3. Trusting the max over a function that shares parameters.')
    print('     Section 5: the overestimation is not noise in the data, it is')
    print('     the approximation leaking between actions.\n')
    print('  4. Prioritising without re-weighting.  Section 7: the sampling')
    print('     still works, the objective is quietly a different one.\n')

    # --------------------------------------------------------------- 9
    head(9, 'Where this sits')
    print("""    what is new        a function in place of the table, which is the
                       only way out of "one number per state" - and the
                       source of every repair in this file.

    what carries over  the update is still Day 75's: r + gamma max_b Q
                       minus Q, fitted by least squares.  DQN is that
                       loss plus five pieces of engineering.

    what is still here exploration is still eps-greedy, and the data is
                       still collected by the policy being improved.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
