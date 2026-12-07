"""Day 72 - multi-armed bandits: how much to try the thing you have not tried.

Run it:  python bandits.py

Ten slot machines, each paying 1 with a probability you do not know.  Every pull
is a choice between the arm that has looked best so far and an arm you barely
know anything about, and the whole day is about pricing that choice.

There is no state here - nothing you do changes the machines - which is exactly
why it is the right first algorithm: the only thing left is the exploration
decision, with nothing else to hide behind.  And because the payout
probabilities are known to *this file* (just not to the agent), the cost of
every decision can be measured exactly rather than estimated.
"""
import time

import numpy as np

# The ten arms.  The agent never sees these; the measurements do.
ARMS = np.array([0.50, 0.45, 0.42, 0.40, 0.38,
                 0.35, 0.32, 0.30, 0.25, 0.20])
BEST = int(np.argmax(ARMS))
MU_STAR = float(ARMS[BEST])
GAP = MU_STAR - ARMS                       # how much each arm costs per pull
RUNS = 2000
HORIZON = 2000


def _argmax(values, rng):
    """argmax with ties broken at random, vectorised over runs."""
    jitter = rng.random(values.shape) * 1e-9
    return np.argmax(values + jitter, axis=1)


def play(policy, runs=RUNS, horizon=HORIZON, seed=0, arms=ARMS, drift=0.0,
         **kw):
    """Run `runs` independent copies of the same policy, step by step.

    Everything is vectorised across runs: at every step all `runs` agents pick
    an arm, all of them are paid at once, and all of their estimates are
    updated at once.  One policy over 2,000 runs x 2,000 pulls is a few numpy
    calls per step rather than four million Python iterations.
    """
    rng = np.random.default_rng(seed)
    k = len(arms)
    q0 = kw.get('q0', 0.0)
    eps = kw.get('eps', 0.0)
    c = kw.get('c', 2.0)
    tau = kw.get('tau', 0.1)
    alpha = kw.get('alpha', None)           # None = sample average

    Q = np.full((runs, k), float(q0))
    N = np.zeros((runs, k))
    wins = np.ones((runs, k))               # Thompson: Beta(1, 1) prior
    losses = np.ones((runs, k))
    mu = np.tile(arms, (runs, 1)).astype(float)

    reward_at = np.zeros(horizon)
    optimal_at = np.zeros(horizon)
    regret_at = np.zeros(horizon)
    total_regret = np.zeros(runs)

    for t in range(horizon):
        if policy == 'random':
            a = rng.integers(0, k, size=runs)
        elif policy in ('greedy', 'optimistic'):
            a = _argmax(Q, rng)
        elif policy == 'eps-greedy':
            a = _argmax(Q, rng)
            explore = rng.random(runs) < eps
            a = np.where(explore, rng.integers(0, k, size=runs), a)
        elif policy == 'eps-decay':
            a = _argmax(Q, rng)
            explore = rng.random(runs) < min(1.0, eps / (t + 1) ** 0.5)
            a = np.where(explore, rng.integers(0, k, size=runs), a)
        elif policy == 'ucb':
            bonus = np.where(N > 0,
                             c * np.sqrt(np.log(t + 1) / np.maximum(N, 1)),
                             np.inf)
            a = _argmax(Q + bonus, rng)
        elif policy == 'thompson':
            a = _argmax(rng.beta(wins, losses), rng)
        elif policy == 'softmax':
            z = (Q - Q.max(axis=1, keepdims=True)) / tau
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            a = (p.cumsum(axis=1) < rng.random((runs, 1))).sum(axis=1)
            a = np.minimum(a, k - 1)
        else:
            raise ValueError(policy)

        rows = np.arange(runs)
        p_win = mu[rows, a]
        r = (rng.random(runs) < p_win).astype(float)

        N[rows, a] += 1
        step = alpha if alpha is not None else 1.0 / N[rows, a]
        Q[rows, a] += step * (r - Q[rows, a])
        wins[rows, a] += r
        losses[rows, a] += 1 - r

        total_regret += mu.max(axis=1) - p_win
        reward_at[t] = r.mean()
        optimal_at[t] = (a == np.argmax(mu, axis=1)).mean()
        regret_at[t] = total_regret.mean()

        if drift:                            # the world moves under the agent
            mu += rng.normal(0.0, drift, size=(runs, k))
            np.clip(mu, 0.02, 0.98, out=mu)

    return {'policy': policy, 'regret': float(total_regret.mean()),
            'regret_at': regret_at, 'reward_at': reward_at,
            'optimal_at': optimal_at,
            # the *last 200 pulls*, not the whole run: "where did it end up"
            # is a different question from "what did it cost", and for
            # anything that converges the two are far apart
            'optimal_end': float(optimal_at[-200:].mean()),
            'optimal_all': float(optimal_at.mean()),
            # the most-pulled arm is not the best one.  For greedy that really
            # is being stuck; for a policy that keeps exploring it only means
            # the best arm has not accumulated the most pulls yet
            'worse_on_top': float((N.argmax(axis=1) != BEST).mean()),
            'pulls_on_best': float(N[:, BEST].mean()),
            'N': N, 'Q': Q}


# ------------------------------------------------------------- the studies
TABLE = [('random', {}), ('greedy', {}),
         ('optimistic', {'q0': 1.0, 'alpha': 0.05}),
         ('eps-greedy', {'eps': 0.1}),
         ('eps-decay', {'eps': 1.0}),
         ('ucb', {'c': 0.3}),
         ('thompson', {})]


RUNS_TABLE = 800


def compare(runs=RUNS_TABLE, horizon=HORIZON, seed=1):
    """Every policy on the same problem, with the same number of pulls."""
    out = []
    for policy, kw in TABLE:
        r = play(policy, runs=runs, horizon=horizon, seed=seed, **kw)
        label = policy + (' q0=%.1f' % kw['q0'] if 'q0' in kw else '')
        label = label + (' eps=%.2f' % kw['eps'] if 'eps' in kw else '')
        label = label + (' c=%.1f' % kw['c'] if 'c' in kw else '')
        label = label + (' a=%.2f' % kw['alpha']
                         if kw.get('alpha') is not None else '')
        r['label'] = label
        out.append(r)
    return out


def rows(results):
    """The table, without the big arrays."""
    return [{'policy': r['label'],
             'regret': round(r['regret'], 1),
             'optimal_end': round(r['optimal_end'], 3),
             'worse_on_top': round(r['worse_on_top'], 3),
             'growth': round(r['regret_at'][-1] / r['regret_at'][len(r['regret_at']) // 2 - 1], 2)}
            for r in results]


def eps_sweep(values=(0.0, 0.02, 0.05, 0.1, 0.2, 0.5), runs=600,
              checkpoints=(200, 3000, 12000), seed=2):
    """The same six runs, read at three different horizons.

    One run per epsilon, long enough to cover the longest horizon, and the
    shorter answers are read off the same curves - so the comparison is not
    three separate experiments with three sets of noise.
    """
    out = []
    for e in values:
        r = play('eps-greedy', runs=runs, horizon=max(checkpoints), seed=seed,
                 eps=e)
        row = {'eps': e}
        for t in checkpoints:
            row['regret_%d' % t] = round(float(r['regret_at'][t - 1]), 1)
        row['optimal_end'] = round(r['optimal_end'], 3)
        out.append(row)
    return out


def best_eps(rows_, t, a=0.2, b=0.05):
    """Which epsilon was cheapest at that horizon, and what two fixed
    settings cost relative to it.

    The argmin on its own is not worth much here: the middle of the curve is
    flat, and which cell wins moves with the seed.  The ratio for a *fixed*
    pair of settings is what holds up, so both are reported.
    """
    key = 'regret_%d' % t
    best = min(rows_, key=lambda r: r[key])
    inner = [r for r in rows_ if 0.0 < r['eps'] < 0.5]
    spread = max(r[key] for r in inner) / min(r[key] for r in inner)

    def pick(e):
        return [r for r in rows_ if abs(r['eps'] - e) < 1e-9][0][key]

    return {'eps': best['eps'], 'regret': best[key],
            'spread_inside': round(spread, 2),
            'cost_of_%.2f' % a: round(pick(a) / best[key], 2),
            'cost_of_%.2f' % b: round(pick(b) / best[key], 2)}


def ucb_sweep(values=(0.2, 0.3, 0.5, 1.0, 1.41, 2.0), runs=500,
              horizon=HORIZON, seed=3):
    """UCB has a knob too, and the textbook constant is not the best one here."""
    return [{'c': c, **{k: v for k, v in
                        (('regret', round(play('ucb', runs=runs, horizon=horizon,
                                               seed=seed, c=c)['regret'], 1)),)}}
            for c in values]


def ucb_bounds(t=120, runs=400, c=0.3, seed=11):
    """What the ten upper bounds look like after `t` pulls.

    Two spreads, because they answer different questions: `spread_of_means`
    is how equal the bounds look once 400 runs are averaged (the picture),
    and `spread_in_a_run` is how equal they are inside one run (what an
    actual agent sees).  The first is always the tidier number.
    """
    r = play('ucb', runs=runs, horizon=t, c=c, seed=seed)
    n, q = r['N'], r['Q']
    bounds = q + c * np.sqrt(np.log(t) / np.maximum(n, 1))
    per_run = bounds.max(axis=1) - bounds.min(axis=1)
    mean_bounds = bounds.mean(axis=0)
    return {'t': t, 'runs': runs,
            'n': [round(float(x), 1) for x in n.mean(axis=0)],
            'q': [round(float(x), 3) for x in q.mean(axis=0)],
            'bonus': [round(float(x), 3) for x in
                      (mean_bounds - q.mean(axis=0))],
            'bounds': [round(float(x), 3) for x in mean_bounds],
            'spread_of_means': round(float(mean_bounds.max()
                                           - mean_bounds.min()), 3),
            'spread_in_a_run': round(float(per_run.mean()), 3)}


def temperature_sweep(values=(0.02, 0.05, 0.1, 0.3, 1.0), runs=500,
                      horizon=HORIZON, seed=4):
    """Softmax action selection: the same temperature knob as Day 59.

    Low temperature is greedy, high temperature is uniform, and in between is
    an exploration rate that is weighted by how good each arm looks - which is
    exactly what a sampler does to logits.
    """
    out = []
    for tau in values:
        r = play('softmax', runs=runs, horizon=horizon, seed=seed, tau=tau)
        out.append({'temperature': tau, 'regret': round(r['regret'], 1),
                    'optimal_end': round(r['optimal_end'], 3)})
    return out


def drift_study(runs=500, horizon=HORIZON, seed=5, drift=0.003):
    """When the machines change while you play.

    A sample average weights every pull it has ever seen equally, so the older
    the run gets the slower it reacts.  A constant step size forgets on
    purpose, which is the whole point.
    """
    out = []
    for label, kw in (('sample average (1/n)', {}),
                      ('constant step alpha=0.1', {'alpha': 0.1})):
        for moving, d in (('stationary', 0.0), ('drifting', drift)):
            r = play('eps-greedy', runs=runs, horizon=horizon, seed=seed,
                     eps=0.1, drift=d, **kw)
            out.append({'estimate': label, 'world': moving,
                        'reward_last_500': round(float(r['reward_at'][-500:].mean()), 4),
                        'optimal_end': round(r['optimal_end'], 3)})
    return out


def crossover(a, b):
    """The step after which `a` is never cheaper than `b` again."""
    d = np.asarray(a['regret_at']) - np.asarray(b['regret_at'])
    after = np.minimum.accumulate(d[::-1])[::-1] > 0
    return int(np.argmax(after)) + 1 if after.any() else None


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


def main():
    print(__doc__.strip().split('\n')[0])
    print('(about half a minute: every policy is run thousands of times at once)')
    t0 = time.perf_counter()
    horizon = 3000

    # --------------------------------------------------------------- 1
    head(1, 'Ten machines, one number back, and an exact ruler')
    print('  The arms, which the agent never sees:\n')
    print('    ' + '  '.join('%.2f' % a for a in ARMS))
    print('\n  The best one pays **%.2f**.  That makes the cost of a pull'
          % MU_STAR)
    print('  exactly known - arm 2 costs %.2f of expected reward every time it'
          % GAP[1])
    print('  is chosen, the worst arm costs %.2f - and the total cost of a'
          % GAP[-1])
    print('  policy is its **regret**: what the best arm would have paid over')
    print('  the same pulls, minus what the policy actually collected.\n')
    print('  Regret is the honest metric here.  Average reward looks fine for')
    print('  everything (the arms are not that different); regret is what')
    print('  separates them, and it is only computable because this file knows')
    print('  the answer and the agent does not.\n')

    # --------------------------------------------------------------- 2
    results = compare(horizon=horizon)
    by = {r['policy']: r for r in results}
    head(2, 'Pure greedy: the first few pulls decide the rest of the run')
    g = by['greedy']
    print('  Greedy always takes the arm with the best estimate so far.  With')
    print('  estimates starting at zero, the first arm that pays anything')
    print('  becomes the best arm, and greedy never looks anywhere else:\n')
    print('    runs whose most-pulled arm is not the best   **%.1f%%**'
          % (100 * g['worse_on_top']))
    print('    share of the last 200 pulls on the best arm   %.1f%%'
          % (100 * g['optimal_end']))
    print('    regret over %s pulls                        %.0f\n'
          % (f"{horizon:,}", g['regret']))
    print('  For greedy that first row really is being stuck: the most-pulled')
    print('  arm is the first arm that ever paid, in every single run.  (For a')
    print('  policy that keeps exploring the same column means something much')
    print('  weaker, so there it is the regret column that matters.)\n')
    print('  Nothing is broken.  Every one of those runs is doing exactly what')
    print('  it was told - **the failure is that it was never told to check**.\n')

    # --------------------------------------------------------------- 3
    head(3, 'The cheapest fix, and the knob it comes with')
    rowsx = eps_sweep()
    checks = (200, 3000, 12000)
    table(rowsx, ['eps'] + ['regret_%d' % t for t in checks] + ['optimal_end'],
          title='epsilon-greedy: explore at random on an epsilon of the pulls')
    bs = [best_eps(rowsx, t) for t in checks]
    print('  Both ends are bad for different reasons: at eps=0 you are greedy')
    print('  again, and at eps=0.5 half of every pull is thrown away forever.')
    print('  In between the minimum sits at eps=%.2f, %.2f and %.2f for the'
          % (bs[0]['eps'], bs[1]['eps'], bs[2]['eps']))
    print('  three horizons - but the argmin alone is not worth much, because')
    print('  the middle of this curve is flat and which cell wins moves with')
    print('  the seed.  The robust version is a fixed pair:\n')
    print('    eps = 0.20 costs %.2fx the best at %d pulls, %.2fx at %s'
          % (bs[0]['cost_of_0.20'], checks[0], bs[2]['cost_of_0.20'],
             f"{checks[2]:,}"))
    print('    eps = 0.05 costs %.2fx the best at %d pulls, %.2fx at %s\n'
          % (bs[0]['cost_of_0.05'], checks[0], bs[2]['cost_of_0.05'],
             f"{checks[2]:,}"))
    print('  **They swap.**  Exploring twice as hard is free when the run is')
    print('  short and costs half as much again when it is long, because by')
    print('  then there is much more left to lose by still exploring.\n')
    print('  The other reading of the table is the more useful one.  Ignore')
    print('  the two extremes and look at how much the choice matters at all:')
    print('  at %d pulls the best and worst sensible epsilon are %.2fx apart,'
          % (checks[0], bs[0]['spread_inside']))
    print('  at %s it is %.2fx and at %s %.2fx.  **A short pilot run cannot'
          % (f"{checks[1]:,}", bs[1]['spread_inside'], f"{checks[2]:,}",
             bs[2]['spread_inside']))
    print('  tune this**: early on every setting looks the same, and by the')
    print('  time the difference shows up you have already paid for it.\n')
    print('  That is the first real lesson of the day: **an exploration rate')
    print('  is not a property of the problem, it is a property of the')
    print('  problem and your horizon together.**\n')

    # --------------------------------------------------------------- 4
    head(4, 'Optimism: exploring on purpose instead of at random')
    o = by['optimistic']
    print('  Start every estimate at %.1f - higher than anything the arms can'
          % 1.0)
    print('  actually pay on average - and greedy explores by itself: every')
    print('  arm it tries disappoints, so it moves on to one it has not tried')
    print('  yet.  There is no exploration rule at all - no epsilon, no')
    print('  sampling - and %.1f%% of its last 200 pulls still land on the best'
          % (100 * o['optimal_end']))
    print('  arm against greedy\'s %.1f%%.  (Ties are broken at random, which'
          % (100 * by['greedy']['optimal_end']))
    print('  decides the order the arms get burned through, not whether.)\n')
    naive = play('optimistic', runs=RUNS_TABLE, horizon=horizon, q0=1.0,
                 seed=1)
    print('  **The catch is the step size.**  With a sample average the first')
    print('  pull overwrites the optimism completely (one Bernoulli payout is')
    print('  0 or 1, so Q jumps straight to it) and the whole thing collapses')
    print('  back to greedy: %.0f regret instead of %.0f.  Optimism needs a'
          % (naive['regret'], o['regret']))
    print('  step size that forgets slowly - here alpha=0.05.\n')
    srows = ucb_sweep(horizon=horizon)
    table(srows, ['c', 'regret'],
          title='UCB1: pick argmax of Q + c * sqrt(ln t / n)')
    best_c = min(srows, key=lambda r: r['regret'])
    theory = [r for r in srows if abs(r['c'] - 1.41) < 1e-6][0]
    ub = ucb_bounds()
    print('  The bonus is the width of a confidence interval: an arm pulled')
    print('  rarely has a wide one, so it gets tried even when its estimate is')
    print('  mediocre - **optimism in the face of uncertainty**, and it shrinks')
    print('  on its own as n grows.  No epsilon, no temperature.\n')
    print('  What that does is level the upper bounds.  After %d pulls the best'
          % ub['t'])
    print('  arm has been tried %.0f times and the worst %.0f, and the ten'
          % (ub['n'][BEST], ub['n'][-1]))
    print('  bounds sit within **%.3f** of each other - averaged over %d runs.'
          % (ub['spread_of_means'], ub['runs']))
    print('  Inside a single run they are further apart, %.3f on average,'
          % ub['spread_in_a_run'])
    print('  because one run\'s estimates are noisy; the levelling is what the')
    print('  rule does in expectation, not a guarantee per run.\n')
    print('  But look at the column: c=%.1f costs %.0f, and the textbook'
          % (best_c['c'], best_c['regret']))
    print('  constant for rewards in [0, 1] - c = sqrt(2) = 1.41 - costs %.0f,'
          % theory['regret'])
    print('  **%.1fx more**.  The theory picks a constant that is safe in'
          % (theory['regret'] / best_c['regret']))
    print('  the worst case; this problem is not the worst case.  UCB has a')
    print('  knob too, it is just better hidden than epsilon.\n')

    # --------------------------------------------------------------- 5
    head(5, 'Thompson sampling: act on a sample, not on an average')
    ts = by['thompson']
    print('  Keep a Beta posterior per arm - wins and losses, literally - and')
    print('  at every step draw one sample from each and play the argmax.  An')
    print('  arm with two wins out of two has a wide posterior and will often')
    print('  draw high; an arm with 200 pulls has a narrow one and draws near')
    print('  its mean.  Exploration falls out of the uncertainty, and the only')
    print('  parameter is the prior.\n')
    print('    last 200 pulls on the best arm  %.1f%%'
          % (100 * ts['optimal_end']))
    print('    runs with a worse arm on top    %.1f%%  (greedy: %.1f%%)'
          % (100 * ts['worse_on_top'], 100 * by['greedy']['worse_on_top']))
    print('    regret                  %.0f\n' % ts['regret'])

    # --------------------------------------------------------------- 6
    head(6, 'The table, and the only column that matters in the long run')
    table(rows(results), ['policy', 'regret', 'optimal_end', 'worse_on_top',
                          'growth'],
          title='%s runs of %s pulls each'
                % (f"{RUNS_TABLE:,}", f"{horizon:,}"))
    eg = by['eps-greedy']
    grow = lambda r: r['regret_at'][-1] / r['regret_at'][horizon // 2 - 1]
    print('  `growth` is regret at %s divided by regret at %s.  **A policy'
          % (f"{horizon:,}", f"{horizon // 2:,}"))
    print('  that keeps paying the same price per pull doubles its regret when')
    print('  the run doubles**: random sits at %.2f, which is arithmetic rather'
          % grow(by['random']))
    print('  than a finding (by construction it pays the mean gap on every')
    print('  pull), and greedy lands at %.2f, which is not - that is what'
          % grow(by['greedy']))
    print('  locking in looks like.  UCB and Thompson are at %.2f and %.2f:'
          % (grow(by['ucb']), grow(by['thompson'])))
    print('  **they stop paying once they are confident**, which is what')
    print('  sub-linear regret looks like on a graph rather than in a')
    print('  theorem.\n')

    cross = crossover(eg, ts)
    print('  Which also means the ranking depends on when you look.  At pull')
    print('  1,000 eps-greedy is cheaper than Thompson (%.0f against %.0f);'
          % (eg['regret_at'][999], ts['regret_at'][999]))
    print('  **Thompson overtakes it for good at around pull %s** - the exact'
          % f"{cross:,}")
    print('  step moves by a couple of hundred with the seed - and from there')
    print('  the gap only widens: %.0f against %.0f at the end.\n'
          % (ts['regret'], eg['regret']))

    # --------------------------------------------------------------- 7
    head(7, 'Temperature is the same knob, wearing a sampler\'s hat')
    trows = temperature_sweep(horizon=horizon)
    table(trows, ['temperature', 'regret', 'optimal_end'],
          title='softmax action selection: p ~ exp(Q / tau)')
    best_t = min(trows, key=lambda r: r['regret'])
    print('  This is Day 59\'s sampling temperature, applied to arms instead')
    print('  of tokens.  Low temperature is greedy and gets stuck; high')
    print('  temperature is uniform and never commits; the best here is')
    print('  tau=%.2f at %.0f regret - worse than plain epsilon-greedy, and'
          % (best_t['temperature'], best_t['regret']))
    print('  the reason is the point: **tau is measured against the gaps')
    print('  between the values**, and these gaps are about %.2f, so anything'
          % GAP[1])
    print('  much above that is noise and anything below is greedy.  The')
    print('  useful range is narrow and set by the scale of the rewards.\n')
    print('  Whenever a temperature is set on a model that will be *trained')
    print('  on its own samples*, that number is doing the job of epsilon')
    print('  here: it is an exploration rate, not a style setting.\n')

    # --------------------------------------------------------------- 8
    head(8, 'When the machines change while you play')
    drows = drift_study(horizon=horizon)
    table(drows, ['estimate', 'world', 'optimal_end', 'reward_last_500'],
          title='the same eps-greedy, two ways of averaging, two worlds')
    print('  A sample average weights the first pull and the ten-thousandth')
    print('  equally, which is exactly right when nothing moves and exactly')
    print('  wrong when something does.  A constant step size keeps a moving')
    print('  average instead: it forgets on purpose.\n')
    print('  Read the `optimal_end` column, not the reward one - under drift')
    print('  the arms wander, so the achievable reward is not the same number')
    print('  in the two worlds and only the share of best-arm pulls compares.')
    print('  Stationary: sample average %.1f%% against %.1f%%.  Drifting: it'
          % (100 * drows[0]['optimal_end'], 100 * drows[2]['optimal_end']))
    print('  reverses, %.1f%% against %.1f%%.  **Neither estimator is right;'
          % (100 * drows[1]['optimal_end'], 100 * drows[3]['optimal_end']))
    print('  they encode different beliefs about whether the world holds')
    print('  still**, and that belief is a modelling decision, not a detail.\n')

    # --------------------------------------------------------------- 9
    head(9, 'Four ways this goes wrong quietly')
    print('  1. Tuning the exploration rate on a horizon you will not run.')
    print('     Section 3: eps=0.20 is free over 200 pulls and costs %.2fx the'
          % bs[2]['cost_of_0.20'])
    print('     best over %s, and nothing warns you.\n' % f"{checks[2]:,}")
    print('  2. Judging a policy by average reward.  All seven policies here')
    print('     collect between %.2f and %.2f per pull; regret separates them'
          % (min(r['reward_at'][-500:].mean() for r in results),
             max(r['reward_at'][-500:].mean() for r in results)))
    print('     by a factor of %.0f.\n'
          % (max(r['regret'] for r in results)
             / min(r['regret'] for r in results)))
    print('  3. Comparing on one run.  Greedy is *optimal* in %.0f%% of runs'
          % (100 * (1 - by['greedy']['worse_on_top'])))
    print('     - it got lucky early and never needed to explore.  A single')
    print('     seed can show anything; these numbers are means over 800.\n')
    print('  4. Assuming the world holds still.  Section 8: the estimator that')
    print('     wins when it does loses when it does not, and the symptom is')
    print('     a slow decline that looks like a bad hyperparameter.\n')

    # --------------------------------------------------------------- 10
    head(10, 'Where this lives outside a toy')
    print("""    A/B testing            a fixed-split test is `random`: it keeps sending
                           half the traffic to the losing variant until the
                           test ends.  Bandit allocation moves traffic as
                           evidence arrives, which is the same regret
                           argument with money attached.

    ranking and ads        Thompson sampling is the default in production
                           recommenders precisely because it needs no knob
                           and degrades gracefully - the posterior does the
                           tuning that epsilon would need.

    hyperparameter search  successive halving and Hyperband are bandits over
                           configurations, where a pull is a few epochs of
                           training and the arms are the runs you have not
                           killed yet.

    inside a tree          UCB is the U in PUCT, which is how AlphaZero
                           decides which move to look at next: the same
                           bonus, applied to the children of a node, with a
                           policy network supplying the prior.

    inside a sampler       the temperature in section 7 is the one set on
                           every LLM sampler.  When samples are used for
                           training rather than just shown to a user, it is
                           an exploration rate - and the same trade-off""")
    print('                           applies: too low collapses onto one mode,')
    print('                           too high never commits.\n')
    print('  The whole day in one line: **the cost of finding out is')
    print('  measurable, and the right amount to spend depends on how long')
    print('  you are going to be here.**\n')

    # --------------------------------------------------------------- 11
    head(11, 'Assertions')
    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


def check():
    # regret is what it says: the best arm's expected total minus the policy's
    r = play('eps-greedy', runs=300, horizon=400, eps=0.1, seed=7)
    assert abs(r['regret_at'][-1] - r['regret']) < 1e-9
    assert r['regret'] > 0

    # a policy that only ever explores is the worst, and greedy is not far off
    rand = play('random', runs=300, horizon=400, seed=7)
    assert rand['regret'] > r['regret']
    assert abs(rand['optimal_end'] - 1.0 / len(ARMS)) < 0.05

    # random regret is the mean gap, every pull, with no learning at all
    expected = 400 * float(GAP.mean())
    assert abs(rand['regret'] - expected) < 0.05 * expected, (rand['regret'],
                                                              expected)

    # Thompson concentrates on the best arm, and far faster than greedy does
    ts = play('thompson', runs=300, horizon=1500, seed=7)
    gr = play('greedy', runs=300, horizon=1500, seed=7)
    assert ts['worse_on_top'] < gr['worse_on_top'] / 3, (ts['worse_on_top'], gr['worse_on_top'])
    assert ts['pulls_on_best'] > 1500 / 2

    # UCB never starves an arm: the infinite bonus on n=0 pulls each one once,
    # and the worst arm keeps getting the occasional look
    u = play('ucb', runs=200, horizon=len(ARMS), c=0.3, seed=7)
    assert u['N'].min() == 1, u['N'].min()
    u = play('ucb', runs=200, horizon=1000, c=0.3, seed=7)
    assert u['N'][:, -1].mean() > 1, u['N'][:, -1].mean()
    assert u['N'][:, BEST].mean() > 10 * u['N'][:, -1].mean()

    # exploring forever costs forever: with a fixed epsilon the regret of the
    # second half is as big as the regret of the first, and it never improves
    long_ = play('eps-greedy', runs=200, horizon=1600, eps=0.3, seed=7)
    def rate(r, lo, hi):
        return (r['regret_at'][hi - 1] - r['regret_at'][lo - 1]) / (hi - lo)

    assert rate(long_, 800, 1600) > 0.8 * rate(long_, 400, 800)

    # ...and uncertainty-driven exploration slows down instead
    ucb = play('ucb', runs=200, horizon=1600, c=0.3, seed=7)
    assert rate(ucb, 800, 1600) < 0.7 * rate(ucb, 400, 800)
    assert ucb['regret'] < long_['regret']

    # the drift experiment really does move the arms
    moved = play('eps-greedy', runs=50, horizon=300, eps=0.1, drift=0.01, seed=7)
    still = play('eps-greedy', runs=50, horizon=300, eps=0.1, drift=0.0, seed=7)
    assert moved['optimal_end'] < still['optimal_end']


if __name__ == '__main__':
    main()
