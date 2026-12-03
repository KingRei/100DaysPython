"""Day 71 - the environment interface, and why a rollout is a batch.

Run it:  python environments.py

Before any learning algorithm, there is an interface: `reset()` gives a state,
`step(a)` gives back a reward and the next one, and two separate booleans say
*why* the episode stopped.  That fifth value is not bookkeeping - this file
measures what it costs to get it wrong, against a value function computed
exactly by linear algebra.

The other half is shape.  A policy on a GPU wants a batch, and an environment
hands out one observation at a time, so the rollout is where the batching
happens: N environments stepped together, one forward pass for all of them.
Everything that makes that awkward - autoreset, stragglers, seeding, the time
axis - shows up here and is measured in counts, not seconds.
"""
import math
import random
import time

import numpy as np

# --------------------------------------------------------------- the world
#  A 5x5 grid.  The goal terminates the episode; everything else costs a
#  little; the agent slips with probability `slip`.  Small enough that the
#  value of a policy can be solved for exactly, which is what makes the rest
#  of this file measurable.
SIZE = 5
GOAL = (4, 4)
WALLS = {(1, 1), (1, 2), (3, 2), (3, 3)}
ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]       # up, right, down, left
ANAMES = ['up', 'right', 'down', 'left']
STEP_COST = -0.04
GOAL_REWARD = 1.0
SLIP = 0.1
GAMMA = 0.95
TIME_LIMIT = 30


def states():
    return [(r, c) for r in range(SIZE) for c in range(SIZE) if (r, c) not in WALLS]


SID = {s: i for i, s in enumerate(states())}


def move(s, a):
    """Where action `a` lands from state `s` - walls and edges keep you put."""
    dr, dc = ACTIONS[a]
    nxt = (s[0] + dr, s[1] + dc)
    if not (0 <= nxt[0] < SIZE and 0 <= nxt[1] < SIZE) or nxt in WALLS:
        return s
    return nxt


def transition(s, a):
    """The real dynamics: (next_state, probability) pairs, slip included."""
    out = {}
    for b in range(4):
        p = (1 - SLIP) if b == a else SLIP / 3
        out[move(s, b)] = out.get(move(s, b), 0.0) + p
    return list(out.items())


class GridWorld:
    """The whole interface is five things: reset, step, and the three values
    step gives back about *why* it stopped.

    `terminated` means the MDP ended - the goal was reached and there is no
    future to speak of.  `truncated` means someone stopped the clock.  The
    state is unchanged by that decision, which is exactly why the two cannot
    share a flag.
    """

    def __init__(self, seed=0, time_limit=TIME_LIMIT):
        self.rng = random.Random(seed)
        self.time_limit = time_limit
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.s = (0, 0)
        self.t = 0
        return self.s, {}

    def step(self, a):
        self.t += 1
        nxts, ps = zip(*transition(self.s, a))
        self.s = self.rng.choices(nxts, weights=ps)[0]
        terminated = self.s == GOAL
        truncated = (not terminated) and self.t >= self.time_limit
        reward = GOAL_REWARD if terminated else STEP_COST
        return self.s, reward, terminated, truncated, {'t': self.t}


# ------------------------------------------------------- the policy we study
def policy_probs(s, greedy=0.7):
    """A fixed, mediocre policy: mostly walk towards the goal, sometimes not.

    Fixed on purpose - this day is about the interface, so nothing here learns
    a policy.  What gets estimated is the *value* of this one, which can also
    be computed exactly.
    """
    want = []
    if s[0] < GOAL[0]:
        want.append(2)
    if s[1] < GOAL[1]:
        want.append(1)
    if not want:                       # only the goal, which never acts
        return [0.25] * 4
    p = [(1 - greedy) / 4] * 4
    for a in want:
        p[a] += greedy / len(want)
    return p


def act(rng, s):
    return rng.choices(range(4), weights=policy_probs(s))[0]


def policy_rng(seed):
    """The policy gets its own stream, and it must not be the same stream the
    environment is using.

    `random.Random(0)` twice gives the same numbers twice, so if the action is
    drawn from one and the transition from the other, both read the *same*
    uniform at every step.  The two stop being independent and the world is no
    longer the MDP that was written down - quietly, with no error.  Section 3
    measures how far off it puts the answer.
    """
    return random.Random(seed * 1_000_003 + 17)


def exact_values():
    """V(s) for that policy, solved rather than sampled: (I - gamma P) V = r.

    This is the ruler for everything below.  It is the *infinite-horizon*
    value - there is no time limit in the MDP, the time limit is something
    the harness adds.
    """
    S = states()
    n = len(S)
    P = np.zeros((n, n))
    r = np.zeros(n)
    for s in S:
        i = SID[s]
        if s == GOAL:
            continue                                   # absorbing, V = 0
        probs = policy_probs(s)
        for a in range(4):
            for nxt, p in transition(s, a):
                w = probs[a] * p
                r[i] += w * (GOAL_REWARD if nxt == GOAL else STEP_COST)
                if nxt != GOAL:
                    P[i, SID[nxt]] += w
    V = np.linalg.solve(np.eye(n) - GAMMA * P, r)
    return {s: float(V[SID[s]]) for s in S}


# ------------------------------- what the fifth return value is actually for
def td_prediction(episodes=4000, alpha=0.05, bootstrap_on_truncation=True,
                  seed=0, time_limit=TIME_LIMIT, couple_rng=False):
    """TD(0) on the fixed policy, with one line switched.

    At the end of an episode the target is `r + gamma * V(s')`, and the only
    question is whether `V(s')` is there at all.  It should be dropped when the
    episode *terminated* - there is genuinely no future.  When it was merely
    *truncated*, the future is still there; the clock stopped, not the world.
    Setting `bootstrap_on_truncation=False` is the bug this measures.
    """
    rng = random.Random(seed) if couple_rng else policy_rng(seed)
    env = GridWorld(seed=seed, time_limit=time_limit)
    V = {s: 0.0 for s in states()}
    truncations = 0
    for ep in range(episodes):
        s, _ = env.reset()
        while True:
            a = act(rng, s)
            nxt, rew, terminated, truncated, _ = env.step(a)
            if terminated:
                target = rew
            elif truncated and not bootstrap_on_truncation:
                target = rew                            # the bug
            else:
                target = rew + GAMMA * V[nxt]
            V[s] += alpha * (target - V[s])
            s = nxt
            if terminated or truncated:
                truncations += truncated
                break
    return V, truncations / episodes


def value_error(V, exact):
    errs = [abs(V[s] - exact[s]) for s in states() if s != GOAL]
    return {'mean_abs': round(float(np.mean(errs)), 4),
            'max_abs': round(float(np.max(errs)), 4),
            'start_state': round(V[(0, 0)], 4),
            'start_exact': round(exact[(0, 0)], 4)}


def coupling_study(episodes=4000, seed=0):
    """What sharing one seed between the policy and the environment costs.

    Nothing about the code looks wrong: both objects are seeded, both runs are
    reproducible.  The only way to see it is to have an exact answer to check
    against.
    """
    exact = exact_values()
    rows = []
    for label, couple in (('separate streams', False),
                          ('policy and env share a seed', True)):
        V, _ = td_prediction(episodes, time_limit=200, couple_rng=couple,
                             seed=seed)
        e = value_error(V, exact)
        rows.append({'streams': label, 'mean_abs_err': e['mean_abs'],
                     'start_estimate': e['start_state'],
                     'start_exact': e['start_exact']})
    return rows


def truncation_study(time_limits=(10, 30, 100), episodes=4000):
    """How much the bug costs, as a function of how often the clock runs out."""
    exact = exact_values()
    rows = []
    for tl in time_limits:
        ok, rate = td_prediction(episodes, bootstrap_on_truncation=True,
                                 time_limit=tl)
        bad, _ = td_prediction(episodes, bootstrap_on_truncation=False,
                               time_limit=tl)
        a, b = value_error(ok, exact), value_error(bad, exact)
        rows.append({'time_limit': tl,
                     'truncated_share': round(rate, 3),
                     'err_correct': a['mean_abs'],
                     'err_bug': b['mean_abs'],
                     'start_correct': a['start_state'],
                     'start_bug': b['start_state'],
                     'start_exact': a['start_exact']})
    return rows


# ------------------------------------------------------------- the wrappers
class Wrapper:
    """A wrapper is a thin env that owns another env.  The stack is the point:
    every layer sees what the layer below it produced, so the order is part of
    the algorithm, not a detail of the plumbing."""

    def __init__(self, env):
        self.env = env

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, a):
        return self.env.step(a)


class ScaleReward(Wrapper):
    def __init__(self, env, scale=10.0):
        super().__init__(env)
        self.scale = scale

    def step(self, a):
        o, r, te, tr, i = self.env.step(a)
        return o, r * self.scale, te, tr, i


class ClipReward(Wrapper):
    def __init__(self, env, lo=-1.0, hi=1.0):
        super().__init__(env)
        self.lo, self.hi, self.clipped, self.seen = lo, hi, 0, 0

    def step(self, a):
        o, r, te, tr, i = self.env.step(a)
        self.seen += 1
        c = min(self.hi, max(self.lo, r))
        self.clipped += (c != r)
        return o, c, te, tr, i


def wrapper_study(episodes=300, seed=1):
    """Same two wrappers, two orders, and they are not the same function."""
    def scale(r):
        return r * 10.0

    def clip(r):
        return min(1.0, max(-1.0, r))

    rows = []
    for name, build, f in (
            ('scale(10) then clip to [-1, 1]',
             lambda e: ClipReward(ScaleReward(e, 10.0)),
             lambda r: clip(scale(r))),
            ('clip to [-1, 1] then scale(10)',
             lambda e: ScaleReward(ClipReward(e), 10.0),
             lambda r: scale(clip(r)))):
        env = build(GridWorld(seed=seed))
        clipper = env if isinstance(env, ClipReward) else env.env
        rng = policy_rng(seed)
        total = 0.0
        for _ in range(episodes):
            s, _ = env.reset()
            while True:
                s, r, te, tr, _ = env.step(act(rng, s))
                total += r
                if te or tr:
                    break
        rows.append({'order': name,
                     'goal_reward': round(f(GOAL_REWARD), 2),
                     'step_cost': round(f(STEP_COST), 2),
                     'reward_per_episode': round(total / episodes, 3),
                     'share_clipped': round(clipper.clipped / clipper.seen, 3)})
    return rows


# ------------------------------------------- N environments, one forward pass
class VectorEnv:
    """N copies stepped together, which is the only reason a GPU policy is
    worth having.  The awkward part is that they do not finish together, so a
    vector env *autoresets*: the observation it hands back after a terminal
    step already belongs to the next episode."""

    def __init__(self, n, seed=0, time_limit=TIME_LIMIT):
        self.envs = [GridWorld(seed=seed * 1000 + i, time_limit=time_limit)
                     for i in range(n)]
        self.n = n

    def reset(self):
        return [e.reset()[0] for e in self.envs], {}

    def step(self, actions):
        obs, rews, terms, truncs, infos = [], [], [], [], []
        for e, a in zip(self.envs, actions):
            o, r, te, tr, info = e.step(a)
            if te or tr:
                info = dict(info, final_observation=o,
                            terminated=te, truncated=tr)
                o = e.reset()[0]                 # autoreset: a new episode
            obs.append(o)
            rews.append(r)
            terms.append(te)
            truncs.append(tr)
            infos.append(info)
        return obs, rews, terms, truncs, infos


def batching_table(total_steps=10_000, sizes=(1, 4, 16, 64)):
    """How many times the policy has to run, for the same amount of experience."""
    rows = []
    for n in sizes:
        calls = math.ceil(total_steps / n)
        rows.append({'envs': n, 'policy_forward_passes': calls,
                     'obs_batch': '(%d, 2)' % n,
                     'env_steps_per_call': n})
    return rows


def autoreset_study(n=8, steps=400, seed=3, time_limit=12):
    """What a collector stores if it believes the observation it was handed.

    Every time a sub-environment finishes, the returned observation is the
    first state of the *next* episode.  The two endings are wrong in two
    different ways and are counted separately here, because averaging over
    them hides what is going on:

    - **terminated**: the honest target is 0, and the naive one bootstraps
      from the reset state.  Since `reset()` always returns the same square,
      every one of these is off by exactly `gamma * V(start)`.
    - **truncated**: the honest target bootstraps from `final_observation`,
      which is wherever the clock caught the agent, so the error varies.
    """
    venv = VectorEnv(n, seed=seed, time_limit=time_limit)
    obs, _ = venv.reset()
    rng = policy_rng(seed)
    exact = exact_values()
    total = 0
    term_err, trunc_err = [], []
    for _ in range(steps):
        actions = [act(rng, o) for o in obs]
        nxt, rews, terms, truncs, infos = venv.step(actions)
        for i in range(n):
            total += 1
            if terms[i] or truncs[i]:
                naive = exact[nxt[i]]                  # the fresh reset state
                if terms[i]:
                    term_err.append(abs(GAMMA * naive))
                else:
                    honest = exact[infos[i]['final_observation']]
                    trunc_err.append(abs(GAMMA * (naive - honest)))
    corrupted = len(term_err) + len(trunc_err)
    return {'transitions': total, 'corrupted': corrupted,
            'share': round(corrupted / total, 4),
            'terminated_cases': len(term_err),
            'truncated_cases': len(trunc_err),
            'terminated_error': round(float(np.mean(term_err)), 4),
            'truncated_error': round(float(np.mean(trunc_err)), 4),
            'worst_error': round(max(term_err + trunc_err), 4)}


# ------------------------------------------ stepping together has a tax
def straggler_study(sizes=(4, 16, 64), steps=2000, heavy=0.25, cost=(1, 3),
                    seed=5):
    """A synchronous vector env advances at the speed of its slowest member.

    Measured in work units rather than seconds, because a shared VM's clock is
    not a measurement.  `sync` is what lockstep costs: every step waits for the
    slowest of n.  `work` is the total that actually had to be done.

    The large-n limit here is arithmetic, not a discovery: expected work per
    step is `0.25*3 + 0.75*1 = 1.5` and the slowest of many copies is almost
    surely 3, so the idle share converges to `1 - 1.5/3`.  What the simulation
    adds is the *shape* - how few copies it takes to get there.
    """
    rng = random.Random(seed)
    rows = []
    for n in sizes:
        sync, work = 0, 0
        for _ in range(steps):
            cs = [cost[1] if rng.random() < heavy else cost[0] for _ in range(n)]
            sync += max(cs)
            work += sum(cs)
        rows.append({'envs': n, 'work_units': work,
                     'lockstep_units': sync * n,
                     'idle_share': round(1 - work / (sync * n), 3),
                     'slowest_per_step': round(sync / steps, 3)})
    return rows


# ------------------------------------------------------- seeds are the state
def seeding_study(n=8, steps=60, seed=7):
    """Two runs with one seed are the same run; n environments sharing a seed
    are one environment, n times over - and a batch of identical copies is not
    n times the data."""
    a = rollout_states(GridWorld(seed=seed), steps, seed)
    b = rollout_states(GridWorld(seed=seed), steps, seed)
    same = {'identical_replay': a == b, 'steps': steps,
            'states_recorded': len(a)}

    rows = []
    for label, shared in (('one seed for all %d envs' % n, True),
                          ('a different seed per env', False)):
        venv = VectorEnv(n, seed=seed)
        rngs = []
        for i, e in enumerate(venv.envs):
            e.rng = random.Random(seed if shared else seed + i)
            rngs.append(policy_rng(seed if shared else seed + i))
        obs, _ = venv.reset()
        seen = set()
        for _ in range(steps):
            actions = [act(rngs[i], obs[i]) for i in range(n)]
            obs, _, _, _, _ = venv.step(actions)
            seen.update(obs)
        rows.append({'seeding': label,
                     'distinct_states_visited': len(seen),
                     'identical_envs': len(set(map(tuple, obs))) == 1})
    return same, rows


def rollout_states(env, steps, seed):
    rng = policy_rng(seed)
    s, _ = env.reset(seed=seed)
    out = [s]
    for _ in range(steps):
        s, _, te, tr, _ = env.step(act(rng, s))
        out.append(s)
        if te or tr:
            s, _ = env.reset()
            out.append(s)
    return out


# ---------------------------------------------- what the collector hands over
def collect(n=8, horizon=32, seed=11):
    """One rollout, stored the way every RL framework stores it: time first,
    environment second.  The time axis has to survive, because everything
    downstream - returns, GAE, n-step targets - walks backwards along it."""
    venv = VectorEnv(n, seed=seed)
    obs, _ = venv.reset()
    rng = policy_rng(seed)
    R = np.zeros((horizon, n))
    D = np.zeros((horizon, n))
    for t in range(horizon):
        actions = [act(rng, o) for o in obs]
        obs, rews, terms, truncs, _ = venv.step(actions)
        R[t] = rews
        D[t] = [float(te or tr) for te, tr in zip(terms, truncs)]
    return R, D


def returns_study(n=8, horizon=32, seed=11):
    """The discounted return, with and without respecting the episode boundary.

    Dropping the mask is the single most common collector bug: the return of a
    step leaks backwards across a `done` and picks up rewards from an episode
    that step never saw.
    """
    R, D = collect(n, horizon, seed)
    masked = np.zeros_like(R)
    leaky = np.zeros_like(R)
    run_m = np.zeros(n)
    run_l = np.zeros(n)
    for t in reversed(range(horizon)):
        run_m = R[t] + GAMMA * run_m * (1.0 - D[t])
        run_l = R[t] + GAMMA * run_l
        masked[t] = run_m
        leaky[t] = run_l
    diff = np.abs(masked - leaky)
    return {'entries': R.size,
            'boundaries': int(D.sum()),
            'entries_wrong': int((diff > 1e-9).sum()),
            'share_wrong': round(float((diff > 1e-9).mean()), 3),
            'max_abs_diff': round(float(diff.max()), 4),
            'buffer_shape': '(%d, %d)' % (horizon, n),
            'flat_shape': '(%d,)' % (horizon * n)}


# --------------------------------------------------------------- printing
def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72 + '\n')


def table(rows, cols, title=None):
    if title:
        print('  ' + title)
    widths = [max(len(str(c)), max(len(str(r[c])) for r in rows)) + 2
              for c in cols]
    print('    ' + ''.join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print('    ' + ''.join(str(r[c]).rjust(w) for c, w in zip(cols, widths)))
    print()


def main():
    print(__doc__.strip().split('\n')[0])
    print('(a couple of seconds: a 5x5 MDP solved exactly, then counted rollouts)')
    t0 = time.perf_counter()

    # --------------------------------------------------------------- 1
    head(1, 'The interface is two functions and three answers')
    env = GridWorld(seed=2, time_limit=8)
    s, _ = env.reset()
    rng = policy_rng(2)
    print('  `reset()` hands back a state; `step(a)` hands back the next one,')
    print('  a reward, and **two separate booleans**:\n')
    print('    %-6s %-8s %-9s %-11s %s'
          % ('step', 'state', 'reward', 'terminated', 'truncated'))
    while True:
        a = act(rng, s)
        s, r, te, tr, info = env.step(a)
        print('    %-6d %-8s %-9.2f %-11s %s' % (info['t'], s, r, te, tr))
        if te or tr:
            break
    print('\n  That episode ended because the clock ran out, not because the')
    print('  world did.  Those are different facts, which is the entire reason')
    print('  the API returns two booleans instead of one `done`.\n')

    # --------------------------------------------------------------- 2
    head(2, 'terminated vs truncated, priced against the exact answer')
    exact = exact_values()
    print('  This MDP is small enough to solve rather than sample: %d states,'
          % len(states()))
    print('  one linear system, (I - %.2f P) V = r.  Every estimate below has'
          % GAMMA)
    print('  a ruler.  Under this policy the start state is worth **%.4f**'
          % exact[(0, 0)])
    print('  and the square immediately left of it, (4, 3), **%.4f**.\n'
          % exact[(4, 3)])
    rows = truncation_study(episodes=6000)
    table(rows, ['time_limit', 'truncated_share', 'err_correct', 'err_bug',
                 'start_correct', 'start_bug', 'start_exact'],
          title='TD(0), 6,000 episodes, one line changed')
    tight = rows[0]
    print('  The one line is the bootstrap at the end of an episode.  When the')
    print('  episode *terminated* the future is genuinely worth zero; when it')
    print('  was *truncated* the future is still there and `gamma * V(s\')`')
    print('  belongs in the target.  Dropping it because `done` was True:\n')
    print('    - %.0f%% of episodes hit the %d-step limit'
          % (100 * tight['truncated_share'], tight['time_limit']))
    print('    - value error %.4f instead of %.4f  (**%.0fx**)'
          % (tight['err_bug'], tight['err_correct'],
             tight['err_bug'] / tight['err_correct']))
    print('    - the start state reads %+.3f instead of %+.3f (exact %+.3f)'
          % (tight['start_bug'], tight['start_correct'], tight['start_exact']))
    print('\n  **The sign is the part that matters**: a policy that reaches the')
    print('  goal looks like a policy that loses, so anything ranking policies')
    print('  by this number ranks them backwards.\n')
    loose = rows[-1]
    print('  And the honest other half - at a %d-step limit %.1f%% of episodes'
          % (loose['time_limit'], 100 * loose['truncated_share']))
    print('  are truncated and the two columns are the same number to four')
    print('  decimals.  **The bug is invisible until the time limit bites**,')
    print('  which is how it survives code review and then appears the day')
    print('  someone shortens the episode.\n')

    # --------------------------------------------------------------- 3
    head(3, 'Randomness has more than one job, and they need separate streams')
    same, rows = seeding_study()
    print('  Same seed, same episode, to the state: replaying %d steps gives'
          % same['steps'])
    print('  an identical trajectory (%s), %d recorded states including the'
          % (same['identical_replay'], same['states_recorded']))
    print('  ones after a mid-rollout reset.  That is the easy half.\n')
    table(rows, ['seeding', 'distinct_states_visited', 'identical_envs'],
          title='8 environments stepped together for 60 steps')
    print('  Give every copy the same seed and they stay in lockstep: %d'
          % rows[0]['distinct_states_visited'])
    print('  distinct states instead of %d, and at the end all eight are in'
          % rows[1]['distinct_states_visited'])
    print('  the *same* square.  A batch of identical copies is not a batch.\n')
    crows = coupling_study(episodes=6000)
    table(crows, ['streams', 'mean_abs_err', 'start_estimate', 'start_exact'],
          title='the subtler one: the policy and the environment sharing a seed')
    good, bad = crows
    print('  `random.Random(0)` twice gives the same numbers twice, so if the')
    print('  action is drawn from one stream and the transition from the')
    print('  other, every step reads the *same* uniform twice.  The two stop')
    print('  being independent and the simulated world is no longer the MDP on')
    print('  paper: the start state comes out at %.3f against a true %.3f,'
          % (bad['start_estimate'], bad['start_exact']))
    print('  **%.1fx too high**, with no error and perfect reproducibility.'
          % (bad['start_estimate'] / bad['start_exact']))
    print('  Nothing but an exact answer catches this.  (It caught it here:')
    print('  the first version of this file had both seeded from `seed`.)\n')

    # --------------------------------------------------------------- 4
    head(4, 'A wrapper stack is a composition, so the order is the algorithm')
    rows = wrapper_study()
    table(rows, ['order', 'goal_reward', 'step_cost', 'reward_per_episode',
                 'share_clipped'],
          title='the same two wrappers, applied in both orders')
    print('  Same policy, same seed, same two wrappers.  Clipping *after*')
    print('  scaling throws the goal away - %+.0f becomes %+.0f, so the only'
          % (GOAL_REWARD * 10, rows[0]['goal_reward']))
    print('  reward worth having is flattened to %.1fx the step cost - and the'
          % (rows[0]['goal_reward'] / abs(rows[0]['step_cost'])))
    print('  episode return comes out **%+.2f**.  The other order leaves it at'
          % rows[0]['reward_per_episode'])
    print('  **%+.2f**.  Nothing about the agent changed; the two returns'
          % rows[1]['reward_per_episode'])
    print('  have opposite signs.\n')

    # --------------------------------------------------------------- 5
    head(5, 'A rollout is a batch: N environments, one forward pass')
    rows = batching_table()
    table(rows, ['envs', 'policy_forward_passes', 'obs_batch',
                 'env_steps_per_call'],
          title='%s environment steps, however they are collected'
                % f"{10_000:,}")
    print('  The environment hands out one observation at a time and a policy')
    print('  on an accelerator wants a batch, so the vector env is where those')
    print('  two meet: %s forward passes become %s for the same'
          % (f"{rows[0]['policy_forward_passes']:,}",
             f"{rows[-1]['policy_forward_passes']:,}"))
    print('  experience.  Day 43 called this work versus depth; Day 64 called')
    print('  it continuous batching.  Same move, three different hats.\n')

    # --------------------------------------------------------------- 6
    head(6, 'Autoreset: the observation you were handed is the next episode')
    a = autoreset_study()
    print('  A vector env cannot wait for the slow episodes, so when one copy')
    print('  finishes it resets immediately and returns the *new* first state')
    print('  in that slot.  Out of %s transitions, %d (%.2f%%) are handed back'
          % (f"{a['transitions']:,}", a['corrupted'], 100 * a['share']))
    print('  like that - and they are wrong in two different ways:\n')
    print('    %3d truncated steps   the honest target bootstraps from'
          % a['truncated_cases'])
    print('                          `final_observation`, so the error depends')
    print('                          on where the clock caught the agent:')
    print('                          **%.4f** on average, %.4f at worst'
          % (a['truncated_error'], a['worst_error']))
    print('    %3d terminated steps  the honest target is 0, so bootstrapping'
          % a['terminated_cases'])
    print('                          from the reset square is off by exactly')
    print('                          gamma * V(start) = **%.4f**, every time'
          % a['terminated_error'])
    print()
    print('  The truncated ones are what `info[\'final_observation\']` exists')
    print('  for; the terminated ones are section 2 again, wearing a different')
    print('  hat.  Both have the same shape: **the observation you were handed')
    print('  does not belong to the step you are storing.**\n')

    # --------------------------------------------------------------- 7
    head(7, 'Stepping in lockstep costs whatever the slowest copy costs')
    rows = straggler_study()
    table(rows, ['envs', 'work_units', 'lockstep_units', 'idle_share',
                 'slowest_per_step'],
          title='a quarter of steps cost 3 units, the rest cost 1')
    print('  A synchronous vector env advances one step at a time, so each')
    print('  step takes as long as the slowest of the N copies.  With one in')
    print('  four steps costing 3x, the expected slowest of %d copies is %.2f'
          % (rows[-1]['envs'], rows[-1]['slowest_per_step']))
    print('  - essentially always 3 - so **%.0f%% of the env slots sit idle**.'
          % (100 * rows[-1]['idle_share']))
    print('  That limit is arithmetic rather than a discovery (1.5 units of')
    print('  work against a slowest-of-many of 3); what the numbers add is how')
    print('  few copies it takes to get there - %d is already at %.0f%%.'
          % (rows[1]['envs'], 100 * rows[1]['idle_share']))
    print('  Measured in work units, not seconds, because a shared machine\'s')
    print('  clock is not a measurement.  The asynchronous answer (step the')
    print('  ones that are ready, pad the batch) is Day 43\'s straggler')
    print('  problem and Day 64\'s continuous batching, again.\n')

    # --------------------------------------------------------------- 8
    head(8, 'What the collector hands over, and the mask that has to survive')
    r = returns_study()
    print('  The buffer is %s - time first, environment second - and the time'
          % r['buffer_shape'])
    print('  axis is not decoration: returns, n-step targets and GAE all walk')
    print('  backwards along it.  Flattening to %s is the *last* step, not'
          % r['flat_shape'])
    print('  the first.\n')
    print('    discounted return, with the done mask:     G[t] = r + g*G[t+1]*(1-d)')
    print('    discounted return, without it:             G[t] = r + g*G[t+1]\n')
    print('  There are %d episode boundaries in the buffer, and dropping the'
          % r['boundaries'])
    print('  `(1 - d)` makes **%d of the %d returns (%.0f%%) wrong**, by up to'
          % (r['entries_wrong'], r['entries'], 100 * r['share_wrong']))
    print('  %.3f.  The reward leaks' % r['max_abs_diff'])
    print('  backwards across the boundary and credits one episode with')
    print('  another episode\'s outcome.\n')

    # --------------------------------------------------------------- 9
    head(9, 'Four ways this goes wrong quietly')
    print('  1. One `done` flag.  Section 2: merging terminated and truncated')
    print('     flips the sign of the value of the start state, and only when')
    print('     the time limit is short enough to bite.\n')
    print('  2. One seed for everything.  Section 3: shared between the')
    print('     environment and the policy it changes the dynamics; shared')
    print('     across copies it turns a batch into one trajectory.\n')
    print('  3. Trusting the observation after a terminal step.  Section 6:')
    print('     %.2f%% of transitions bootstrap from an episode that the'
          % (100 * a['share']))
    print('     transition never saw - by %.4f on a truncation and by a flat'
          % a['truncated_error'])
    print('     %.4f on a termination.\n' % a['terminated_error'])
    print('  4. Flattening before computing returns.  Section 8: the time')
    print('     axis is the only thing that knows where the episodes end.\n')
    print('  All four reproduce perfectly, every run, with no exception and no')
    print('  warning.  That is the shape of an interface bug.\n')

    # --------------------------------------------------------------- 10
    head(10, 'Where this lives outside a toy')
    print("""    the API            Gymnasium's `reset -> (obs, info)` and
                       `step -> (obs, reward, terminated, truncated, info)`.
                       The five-tuple exists because the four-tuple with one
                       `done` was ambiguous, and section 2 is the measurement
                       that justified changing it.

    vector envs        `SyncVectorEnv` / `AsyncVectorEnv`, EnvPool (the step
                       loop in C++), and the GPU simulators - Isaac Gym, Brax,
                       Madrona - where thousands of copies step inside the
                       accelerator and the observation never leaves it.

    the collector      TorchRL's collector and TensorDict, CleanRL's inline
                       `(T, N)` buffers, RLlib's SampleBatch.  Whatever the
                       name, it is the thing that owns the time axis.

    an LLM as the env  Day 91: the environment is an inference server, `step`
                       is a generation request, and the vector env is the
                       server's own continuous batching (Day 64).  The
                       interface in this file is the one that shows up there,
                       with tokens where the grid squares are.""")
    print()
    print('  The whole day is one idea: **the interface decides what the')
    print('  algorithm is even allowed to compute**.  Two booleans instead of')
    print('  one, a time axis kept instead of flattened, separate streams')
    print('  instead of one seed - none of it is learning, and all of it')
    print('  changes the answer.\n')

    # --------------------------------------------------------------- 11
    head(11, 'Assertions')
    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


def check():
    # the exact solve really is the fixed point of the Bellman operator
    exact = exact_values()
    for s in states():
        if s == GOAL:
            continue
        probs = policy_probs(s)
        rhs = 0.0
        for a in range(4):
            for nxt, p in transition(s, a):
                rew = GOAL_REWARD if nxt == GOAL else STEP_COST
                nv = 0.0 if nxt == GOAL else exact[nxt]
                rhs += probs[a] * p * (rew + GAMMA * nv)
        assert abs(rhs - exact[s]) < 1e-9, (s, rhs, exact[s])

    # the simulator samples the dynamics the solve assumes - every state and
    # every action, not one spot check
    env = GridWorld(seed=4)
    N = 1500
    for s in states():
        for a in range(4):
            counts = {}
            for _ in range(N):
                env.s, env.t = s, 0
                nxt, _, _, _, _ = env.step(a)
                counts[nxt] = counts.get(nxt, 0) + 1
            for nxt, p in transition(s, a):
                assert abs(counts.get(nxt, 0) / N - p) < 0.05, (s, a, nxt, p)

    # ...and `act` samples the policy the solve assumes
    rng = policy_rng(3)
    for s in ((0, 0), (2, 2), (4, 3)):
        hits = [0] * 4
        for _ in range(4000):
            hits[act(rng, s)] += 1
        for a, p in enumerate(policy_probs(s)):
            assert abs(hits[a] / 4000 - p) < 0.03, (s, a, hits, p)

    # probabilities are probabilities
    for s in states():
        assert abs(sum(policy_probs(s)) - 1) < 1e-9
        for a in range(4):
            assert abs(sum(p for _, p in transition(s, a)) - 1) < 1e-9

    # terminated and truncated are never both true, and the clock is honest
    env = GridWorld(seed=1, time_limit=5)
    rng = policy_rng(1)
    for _ in range(200):
        s, _ = env.reset()
        while True:
            s, _, te, tr, info = env.step(act(rng, s))
            assert not (te and tr)
            assert info['t'] <= 5
            if te:
                assert s == GOAL
            if tr:
                assert info['t'] == 5 and s != GOAL
            if te or tr:
                break

    # the same seed replays exactly; different seeds do not
    a = rollout_states(GridWorld(seed=9), 40, 9)
    b = rollout_states(GridWorld(seed=9), 40, 9)
    c = rollout_states(GridWorld(seed=10), 40, 10)
    assert a == b and a != c

    # bootstrapping on truncation is what gets close to the exact answer
    ok, _ = td_prediction(4000, time_limit=10, bootstrap_on_truncation=True)
    bad, _ = td_prediction(4000, time_limit=10, bootstrap_on_truncation=False)
    assert value_error(ok, exact)['mean_abs'] < value_error(bad, exact)['mean_abs']

    # a vector env is the same experience, in fewer calls
    rows = batching_table(10_000, (1, 50))
    assert rows[0]['policy_forward_passes'] == 50 * rows[1]['policy_forward_passes']

    # the mask only matters where episodes end
    r = returns_study()
    assert r['boundaries'] > 0 and r['entries_wrong'] > 0
    flat = returns_study(n=1, horizon=8, seed=2)
    assert flat['entries'] == 8


if __name__ == '__main__':
    main()
