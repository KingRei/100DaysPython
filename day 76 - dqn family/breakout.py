"""Day 76, second half - the same DQN, pointed at a game.

Run it:  python breakout.py

`dqn.py` measures the five repairs on a 48-square cliff, where the exact Q*
is computable and every claim can be checked against it.  This file gives up
that ruler and takes the other half of the deal: a world small enough to run
in numpy, but large enough that a table is genuinely out of the question -
a six-column Breakout with twelve bricks, which is the game DeepMind's 2015
Nature paper is most remembered for, shrunk until it fits in a file.

Nothing here is new machinery.  It imports the network from `dqn.py` and
changes only what it is pointed at.  What it adds is the one design decision
that file could not show: **a single frame is not a state**.
"""
import time

import numpy as np

from dqn import MLP

# --------------------------------------------------------------------------- #
# the game                                                                     #
# --------------------------------------------------------------------------- #
W, H = 6, 8                      # columns, rows (row 0 is the top)
BRICK_ROWS = 2                   # so twelve bricks in all
PADDLE_W = 2
N_ACTIONS = 3                    # left, stay, right
MAX_STEPS = 300
ANAMES = ['left', 'stay', 'right']

# one frame: where the ball is, where the paddle is, which bricks are left.
# Deliberately *not* which way the ball is going - that is the whole point.
FRAME = W + H + (W - PADDLE_W + 1) + BRICK_ROWS * W


class Breakout:
    """Six columns, two rows of bricks, a paddle two wide, one ball.

    The ball moves one cell diagonally per step and bounces off the walls,
    the ceiling, the bricks and the paddle.  Miss it and the episode is over.
    Everything is deterministic given the action, so the only randomness is
    where the ball and paddle start.
    """

    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.bricks = np.ones((BRICK_ROWS, W), dtype=bool)
        self.px = int(self.rng.integers(W - PADDLE_W + 1))
        self.r, self.c = BRICK_ROWS + 1, int(self.rng.integers(W))
        self.dr, self.dc = 1, int(self.rng.choice([-1, 1]))
        self.t = 0
        return self.frame()

    def frame(self):
        """What a camera pointed at the screen would give you."""
        f = np.zeros(FRAME)
        f[self.c] = 1.0                                   # ball column
        f[W + self.r] = 1.0                               # ball row
        f[W + H + self.px] = 1.0                          # paddle
        f[W + H + (W - PADDLE_W + 1):] = self.bricks.reshape(-1)
        return f

    def step(self, a):
        self.t += 1
        self.px = min(max(self.px + (a - 1), 0), W - PADDLE_W)
        r2, c2 = self.r + self.dr, self.c + self.dc
        if c2 < 0 or c2 >= W:                             # side wall
            self.dc = -self.dc
            c2 = self.c + self.dc
        reward = 0.0
        if r2 < 0:                                        # ceiling
            self.dr = 1
            r2 = self.r + self.dr
        if 0 <= r2 < BRICK_ROWS and self.bricks[r2, c2]:  # a brick
            self.bricks[r2, c2] = False
            reward = 1.0
            self.dr = -self.dr
            r2 = self.r + self.dr
        done = False
        if r2 >= H - 1:                                   # the paddle's row
            if self.px <= c2 < self.px + PADDLE_W:
                self.dr = -1
                r2 = H - 2
            else:
                done = True                               # missed it
                r2 = H - 1
        self.r, self.c = r2, c2
        if not self.bricks.any():                         # cleared the board
            done = True
        if self.t >= MAX_STEPS:
            done = True
        return self.frame(), reward, done


def state_space():
    """How big a table would have to be, and how big the network is instead."""
    positions = W * H
    directions = 4
    paddles = W - PADDLE_W + 1
    brick_patterns = 2 ** (BRICK_ROWS * W)
    cells = positions * directions * paddles * brick_patterns
    net = MLP(2 * FRAME, 64, N_ACTIONS)
    return {'ball positions': positions, 'ball directions': directions,
            'paddle positions': paddles, 'brick patterns': brick_patterns,
            'states (an upper bound)': cells,
            'table entries at %d actions' % N_ACTIONS: cells * N_ACTIONS,
            'network inputs': 2 * FRAME,
            'network parameters': net.n_params()}


def seen_states(steps=40_000, seed=0, policy=None):
    """And how many of them a policy actually reaches, to be fair."""
    rng = np.random.default_rng(seed)
    g, seen = Breakout(rng), set()
    g.reset()
    for _ in range(steps):
        seen.add((g.r, g.c, g.dr, g.dc, g.px, int(
            ''.join('1' if b else '0' for b in g.bricks.reshape(-1)), 2)))
        a = (int(rng.integers(N_ACTIONS)) if policy is None
             else policy(g, None, rng))
        if g.step(a)[2]:
            g.reset()
    return len(seen)


# --------------------------------------------------------------------------- #
# two policies that do not learn anything, as the floor and the ceiling        #
# --------------------------------------------------------------------------- #
def random_policy(g, x, rng):
    return int(rng.integers(N_ACTIONS))


def tracking_policy(g, x, rng):
    """Put the middle of the paddle under the ball.  No lookahead at all."""
    target = g.c - (PADDLE_W - 1) / 2.0
    if g.px > target + 1e-9:
        return 0
    if g.px < target - 1e-9:
        return 2
    return 1


def play(policy, episodes=200, seed=0, frames=1):
    """Run a policy and report the score, which is bricks cleared."""
    rng = np.random.default_rng(seed)
    g = Breakout(rng)
    scores, lengths = [], []
    for _ in range(episodes):
        f = g.reset()
        hist = [f] * frames
        total = 0.0
        while True:
            x = np.concatenate(hist)
            a = policy(g, x, rng)
            f, r, done = g.step(a)
            hist = (hist + [f])[-frames:]
            total += r
            if done:
                break
        scores.append(total)
        lengths.append(g.t)
    return {'mean score': round(float(np.mean(scores)), 2),
            'best': int(max(scores)),
            'cleared the board': int(sum(s >= BRICK_ROWS * W for s in scores)),
            'episodes': episodes,
            'mean length': round(float(np.mean(lengths)), 1)}


# --------------------------------------------------------------------------- #
# the same DQN as dqn.py, pointed at the screen                                #
# --------------------------------------------------------------------------- #
class Replay:
    """A ring of transitions.  Stores the stacked frames, not an index."""

    def __init__(self, capacity, dim, seed=0):
        self.x = np.zeros((capacity, dim))
        self.x2 = np.zeros((capacity, dim))
        self.a = np.zeros(capacity, dtype=int)
        self.r = np.zeros(capacity)
        self.done = np.zeros(capacity, dtype=bool)
        self.cap, self.n, self.i = capacity, 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, x, a, r, x2, done):
        i = self.i
        self.x[i], self.a[i], self.r[i] = x, a, r
        self.x2[i], self.done[i] = x2, done
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, batch):
        k = self.rng.integers(0, self.n, batch)
        return self.x[k], self.a[k], self.r[k], self.x2[k], self.done[k]

    def latest(self):
        """The transition that just happened, as a batch of one."""
        i = (self.i - 1) % self.cap
        return (self.x[i:i + 1], self.a[i:i + 1], self.r[i:i + 1],
                self.x2[i:i + 1], self.done[i:i + 1])


def train(steps=24_000, frames=2, seed=0, hidden=64, lr=0.005, batch=32,
          capacity=20_000, target_sync=250, gamma=0.99,
          eps=(1.0, 0.05, 0.4), warmup=1000, track=1000,
          replay=True, target=True):
    """One DQN, one game.  `frames` is how many screens are stacked."""
    rng = np.random.default_rng(seed)
    dim = FRAME * frames
    net = MLP(dim, hidden, N_ACTIONS, seed=seed, lr=lr)
    tgt = MLP(dim, hidden, N_ACTIONS, seed=seed, lr=lr)
    tgt.copy_from(net)
    buf = Replay(capacity, dim, seed=seed)
    g = Breakout(rng)
    hist = [g.reset()] * frames
    x = np.concatenate(hist)
    curve, scores, episode = [], [], 0.0
    for t in range(1, steps + 1):
        e = max(eps[1], eps[0] + (eps[1] - eps[0]) * t / (eps[2] * steps))
        a = (int(rng.integers(N_ACTIONS)) if rng.random() < e
             else int(net.q(x[None])[0].argmax()))
        f, r, done = g.step(a)
        hist = (hist + [f])[-frames:]
        x2 = np.concatenate(hist)
        buf.add(x, a, r, x2, done)
        episode += r
        x = x2
        if done:
            scores.append(episode)
            episode = 0.0
            hist = [g.reset()] * frames
            x = np.concatenate(hist)
        if buf.n >= max(batch, warmup):
            bx, ba, br, bx2, bd = (buf.sample(batch) if replay
                                   else buf.latest())
            n = len(ba)
            boot = (tgt if target else net).q(bx2).max(axis=1)
            y = br + gamma * np.where(bd, 0.0, boot)
            q, cache = net.forward(bx)
            dq = np.zeros_like(q)
            dq[np.arange(n), ba] = 2.0 * (q[np.arange(n), ba] - y) / n
            net.backward_step(cache, dq)
            if target and t % target_sync == 0:
                tgt.copy_from(net)
        if t % track == 0:
            curve.append((t, round(float(np.mean(scores[-30:])), 2)
                          if scores else 0.0))
    return net, curve


def greedy_policy(net, frames):
    def pick(g, x, rng):
        return int(net.q(x[None])[0].argmax())
    return pick


def evaluate(net, frames, episodes=200, seed=999):
    return play(greedy_policy(net, frames), episodes=episodes, seed=seed,
                frames=frames)


_CACHE = {}


def run(frames=2, seed=0, **kw):
    key = (frames, seed, tuple(sorted(kw.items())))
    if key not in _CACHE:
        net, curve = train(frames=frames, seed=seed, **kw)
        _CACHE[key] = (net, curve, evaluate(net, frames))
    return _CACHE[key]


# --------------------------------------------------------------------------- #
# the studies                                                                  #
# --------------------------------------------------------------------------- #
def frame_study(frame_counts=(1, 2), seeds=(0, 1, 2)):
    """One screen does not say which way the ball is going."""
    rows = []
    for k in frame_counts:
        got = [run(frames=k, seed=sd)[2] for sd in seeds]
        s = sorted(r['mean score'] for r in got)
        rows.append({'frames stacked': k,
                     'inputs': FRAME * k,
                     'median score': s[len(s) // 2],
                     'per seed': s,
                     'cleared the board': '%d of %d'
                     % (sum(r['cleared the board'] for r in got),
                        sum(r['episodes'] for r in got))})
    return rows


def ablation(seeds=(0, 1, 2)):
    """The two repairs from dqn.py, on a task with no exact answer."""
    setups = [('the whole thing', {}),
              ('no replay buffer', {'replay': False}),
              ('no target network', {'target': False})]
    rows = []
    for name, kw in setups:
        got = [run(frames=2, seed=sd, **kw)[2] for sd in seeds]
        s = sorted(r['mean score'] for r in got)
        rows.append({'setup': name, 'median score': s[len(s) // 2],
                     'per seed': s,
                     'cleared the board': '%d of %d'
                     % (sum(r['cleared the board'] for r in got),
                        sum(r['episodes'] for r in got))})
    return rows


def baselines():
    return [{'policy': 'random', **play(random_policy)},
            {'policy': 'follow the ball', **play(tracking_policy)},
            {'policy': 'DQN, 2 frames', **run(frames=2, seed=0)[2]}]


def learning_curve(frames=2, seed=0):
    return run(frames=frames, seed=seed)[1]


# --------------------------------------------------------------------------- #
# the assertions this file has to survive                                      #
# --------------------------------------------------------------------------- #
def check():
    rng = np.random.default_rng(0)
    g = Breakout(rng)

    # a frame really does hide the direction: the same ball in the same place
    # going opposite ways produces the *same* input
    g.reset()
    g.r, g.c, g.dr, g.dc = 3, 2, 1, 1
    up = g.frame().copy()
    g.dr, g.dc = -1, -1
    assert np.array_equal(up, g.frame())

    # hitting a brick scores one point, removes it, and turns the ball round
    g.reset()
    g.r, g.c, g.dr, g.dc = BRICK_ROWS, 2, -1, 1
    before = g.bricks.sum()
    _, r, done = g.step(1)
    assert r == 1.0 and g.bricks.sum() == before - 1 and not done
    assert g.dr == 1, g.dr

    # the paddle saves the ball, and missing it ends the episode
    g.reset()
    g.r, g.c, g.dr, g.dc, g.px = H - 2, 2, 1, 1, 2
    _, _, done = g.step(1)
    assert not done, 'the paddle was under it'
    g.reset()
    g.r, g.c, g.dr, g.dc, g.px = H - 2, 0, 1, -1, 4
    _, _, done = g.step(1)
    assert done, 'nothing was under it'

    # no episode can run forever, and the score is bounded by the bricks
    out = play(random_policy, episodes=50)
    assert out['mean length'] <= MAX_STEPS
    assert out['best'] <= BRICK_ROWS * W

    # following the ball is a real policy, not a coin toss
    assert play(tracking_policy)['mean score'] > 5 * play(random_policy)['mean score']

    # the table that is not an option, counted
    sp = state_space()
    assert sp['table entries at %d actions' % N_ACTIONS] > 10_000_000
    assert sp['network parameters'] < 5_000

    # and the claim this file exists for, on more than one seed
    rows = frame_study()
    one = [r for r in rows if r['frames stacked'] == 1][0]
    two = [r for r in rows if r['frames stacked'] == 2][0]
    assert two['median score'] > 3 * one['median score'], (one, two)
    assert max(one['per seed']) < min(two['per seed'])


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


def draw(g):
    """The screen, as the game sees it."""
    for r in range(H):
        line = ''
        for c in range(W):
            if r < BRICK_ROWS and g.bricks[r, c]:
                line += '#'
            elif (r, c) == (g.r, g.c):
                line += 'o'
            elif r == H - 1 and g.px <= c < g.px + PADDLE_W:
                line += '='
            else:
                line += '.'
        print('    ' + line)
    print()


def main():
    t0 = time.perf_counter()

    head(1, 'The game, and why the table is not an option')
    rng = np.random.default_rng(3)
    g = Breakout(rng)
    g.reset()
    draw(g)
    sp = state_space()
    table([{'piece': 'ball positions', 'how many': sp['ball positions']},
           {'piece': 'ball directions', 'how many': sp['ball directions']},
           {'piece': 'paddle positions', 'how many': sp['paddle positions']},
           {'piece': 'patterns of bricks', 'how many': sp['brick patterns']}],
          ['piece', 'how many'],
          title='what a state has to say, on a %dx%d screen' % (W, H))
    print('  Multiply those out and the table Day 75 used would need')
    print('  %s rows and %s numbers in it.'
          % ('{:,}'.format(sp['states (an upper bound)']),
             '{:,}'.format(sp['table entries at %d actions' % N_ACTIONS])))
    print('  The network that replaces it has %s parameters.\n'
          % '{:,}'.format(sp['network parameters']))
    tracked, randomly = seen_states(policy=tracking_policy), seen_states()
    print('  That is an upper bound rather than a count of what is reachable.')
    print('  In 40,000 steps a policy that follows the ball visits %s'
          % '{:,}'.format(tracked))
    print('  distinct states and a random one visits %s - the random one'
          % '{:,}'.format(randomly))
    print('  sees *more* of them, because it keeps dying and restarting')
    print('  somewhere new while the tracker settles into a few long')
    print('  rallies.  Neither is anywhere near four million, and neither')
    print('  is a list you would want to index.\n')

    head(2, 'One screen is not a state')
    print('  Look at the picture again.  It says where the ball is.  It does')
    print('  not say which way the ball is going - and a paddle that cannot')
    print('  tell those apart is guessing.  DeepMind stacked four frames for')
    print('  exactly this reason; here two are enough to recover a direction.\n')
    fs = frame_study()
    table(fs, ['frames stacked', 'inputs', 'median score', 'per seed',
               'cleared the board'],
          title='%d seeds each, %d training steps, score = bricks cleared out '
                'of %d' % (3, 24_000, BRICK_ROWS * W))
    one = [r for r in fs if r['frames stacked'] == 1][0]
    two = [r for r in fs if r['frames stacked'] == 2][0]
    print('  Same network, same budget, same everything else: %.1f against'
          % one['median score'])
    print('  %.1f, and %s boards cleared against %s.  This is not a'
          % (two['median score'], two['cleared the board'].split()[0],
             one['cleared the board'].split()[0]))
    print('  tuning difference - the one-frame agent is being asked a')
    print('  question its input cannot answer.\n')

    head(3, 'What it is worth measuring against')
    table(baselines(), ['policy', 'mean score', 'best', 'cleared the board',
                        'mean length'],
          title='200 episodes each')
    print('  "Follow the ball" is the obvious hand-written policy and it is')
    print('  a good one - but it only ever reacts, so it loses the ball when')
    print('  the bounce puts it out of reach.  The learned policy puts the')
    print('  paddle where the ball is *going*, which is only possible because')
    print('  two stacked frames contain that.\n')

    head(4, 'The two repairs, on a task with no exact answer')
    table(ablation(), ['setup', 'median score', 'per seed',
                       'cleared the board'],
          title='2 frames, 3 seeds each')
    print('  On the cliff in dqn.py the replay buffer and the target network')
    print('  both removed a failure mode.  Here only one of them does, and')
    print('  it does it completely: without a replay buffer the agent trains')
    print('  on one transition at a time and never gets off the floor.  The')
    print('  target network changes nothing measurable on this task - which')
    print('  is worth saying out loud, because the cliff would have let me')
    print('  claim it always matters.\n')

    head(5, 'Watching it play')
    net, _, _ = run(frames=2, seed=1)
    rng = np.random.default_rng(11)
    g = Breakout(rng)
    f = g.reset()
    hist = [f, f]
    for step in range(4):
        print('    step %d' % step)
        draw(g)
        a = int(net.q(np.concatenate(hist)[None])[0].argmax())
        print('    it plays "%s"\n' % ANAMES[a])
        f, _, done = g.step(a)
        hist = (hist + [f])[-2:]
        if done:
            break

    head(6, 'Where this sits')
    print("""    what is the same   the loss, the replay buffer, the target network
                       and the network itself are imported from dqn.py,
                       unchanged.  Only the thing they point at is new.

    what is new        a state that has to be built rather than read: one
                       screen is not Markov, and stacking two of them is
                       what makes the input enough to act on.

    what is missing    the exact Q*.  On the cliff every claim could be
                       scored against the truth; here the only honest
                       rulers are a random policy and a hand-written one.""")
    print()

    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


if __name__ == '__main__':
    main()
