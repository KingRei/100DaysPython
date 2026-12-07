"""Figures for Day 72 - every number comes from importing bandits.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import bandits as B                    # noqa: E402

HORIZON = 3000
RESULTS = B.compare(horizon=HORIZON)
BY = {r['policy']: r for r in RESULTS}
ROWS = B.rows(RESULTS)
EPS = B.eps_sweep()
CHECKS = (200, 3000, 12000)
BEST = [B.best_eps(EPS, t) for t in CHECKS]
UCB = B.ucb_sweep(horizon=HORIZON)
DRIFT = B.drift_study(horizon=HORIZON)
CROSS = B.crossover(BY['eps-greedy'], BY['thompson'])


def overview():
    """The algorithm at a glance: one loop, and the one line that differs."""
    fig, ax = canvas(12.6, 7.2, xlim=(0, 12.6), ylim=(0.35, 7.6))
    text(ax, 6.3, 7.25, 'a bandit is one loop, and every algorithm of the day '
         'changes exactly one line of it', size=14)

    # ---- the loop itself
    box(ax, 0.60, 5.35, 2.75, 1.05, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 1.97, 6.08, 'pick an arm', size=12, color=AMBER, glowing=False)
    text(ax, 1.97, 5.70, 'a = rule(Q, N, t)', size=10.5, color=GREY_L,
         glowing=False)

    box(ax, 4.95, 5.35, 2.75, 1.05, label=None, fill=NAVY, edge=TEAL, lw=1.8)
    text(ax, 6.32, 6.08, 'the %d machines' % len(B.ARMS), size=12, color=TEAL_L,
         glowing=False)
    text(ax, 6.32, 5.70, 'pays 1 with p = ARMS[a]', size=10.5, color=GREY_L,
         glowing=False)

    box(ax, 9.30, 5.35, 2.75, 1.05, label=None, fill=NAVY, edge=CYAN, lw=1.8)
    text(ax, 10.67, 6.08, 'update that arm', size=12, color=CYAN,
         glowing=False)
    text(ax, 10.67, 5.70, 'Q[a] += step * (r - Q[a])', size=10.5, color=GREY_L,
         glowing=False)

    arrow(ax, (3.45, 5.88), (4.85, 5.88), lw=1.6, color=TEAL_L, ms=9)
    text(ax, 4.15, 6.12, 'a', size=10, color=TEAL_L, glowing=False)
    arrow(ax, (7.80, 5.88), (9.20, 5.88), lw=1.6, color=CYAN, ms=9)
    text(ax, 8.50, 6.12, 'r = 0 or 1', size=10, color=CYAN, glowing=False)
    ax.plot([10.67, 10.67, 1.97, 1.97], [5.35, 4.85, 4.85, 5.35], '-',
            color=GREY, lw=1.4)
    arrow(ax, (1.97, 5.05), (1.97, 5.30), lw=1.4, color=GREY, ms=8)
    text(ax, 6.32, 4.62, 'no state, no transitions: nothing you do changes the '
         'machines, so the only decision left is which arm', size=10.5,
         color=GREY_L, glowing=False)

    # ---- the one line that differs
    text(ax, 6.3, 4.05, 'and `rule` is the whole day', size=12.5, color=AMBER,
         glowing=False)
    regret = {r['policy'].split()[0]: r['regret'] for r in ROWS}
    rules = [('greedy', 'argmax  Q', 'takes the best estimate, never checks',
              RED),
             ('eps-greedy', 'argmax  Q,  but random on an eps of the pulls',
              'explores blindly, and keeps paying for it', AMBER),
             ('optimistic', 'argmax  Q,  started at %.1f instead of 0' % 1.0,
              'disappointment does the exploring, no randomness', AMBER),
             ('ucb', 'argmax  Q + c * sqrt(ln t / n)',
              'the bonus is how little it knows, and it shrinks', TEAL_L),
             ('thompson', 'argmax  sample from Beta(wins, losses)',
              'exploration falls out of the posterior width', TEAL_L)]
    for i, (key, rule, why, col) in enumerate(rules):
        y = 3.35 - i * 0.62
        text(ax, 2.30, y + 0.20, key, size=11, color=col, ha='right',
             glowing=False)
        box(ax, 2.45, y, 4.5, 0.44, label=None, fill=NAVY, edge=col, lw=1.3)
        text(ax, 2.62, y + 0.22, rule, size=10, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 7.10, y + 0.22, why, size=9.6, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 12.05, y + 0.22, 'regret %.0f' % regret[key], size=10,
             color=col, ha='right', glowing=False)
    text(ax, 6.3, 0.55, 'same loop, same %s pulls, same machines - and the '
         'cheapest rule costs %.0f while the greedy one costs %.0f'
         % (f"{HORIZON:,}", min(regret.values()), regret['greedy']),
         size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day72_overview.png'))


def fig0():
    """The algorithm in one picture: what the UCB bonus does at one step."""
    t = 120
    r = B.play('ucb', runs=400, horizon=t, c=0.3, seed=11)
    N = r['N'].mean(axis=0)
    q = r['Q'].mean(axis=0)
    bonus = 0.3 * np.sqrt(np.log(t) / np.maximum(N, 1))
    fig, ax = canvas(11.4, 5.8, xlim=(0, 11.4), ylim=(0.25, 5.9))
    text(ax, 5.7, 5.55, 'the UCB bonus is the width of what you do not know',
         size=14)
    x0, base, h = 0.9, 1.45, 2.4
    scale = h / (q + bonus).max()
    for i in range(len(B.ARMS)):
        x = x0 + i * 1.0
        box(ax, x, base, 0.62, q[i] * scale, label=None, fill=NAVY, edge=TEAL,
            lw=1.5)
        box(ax, x, base + q[i] * scale, 0.62, bonus[i] * scale, label=None,
            fill=NAVY, edge=AMBER, lw=1.5)
        text(ax, x + 0.31, base + (q[i] + bonus[i]) * scale + 0.20,
             '%.2f' % (q[i] + bonus[i]), size=9,
             color=CYAN if i == int(np.argmax(q + bonus)) else GREY_L,
             glowing=False)
        text(ax, x + 0.31, base - 0.26, 'pays %.2f' % B.ARMS[i], size=9,
             color=GREY_L, glowing=False)
        text(ax, x + 0.31, base - 0.54, 'n=%.0f' % N[i], size=9,
             color=GREY_L, glowing=False)
    text(ax, 5.7, base + h + 0.75, 'teal = what the arm has paid so far,  '
         'amber = the bonus it gets for being uncertain', size=11,
         color=GREY_L, glowing=False)
    tot = q + bonus
    text(ax, 5.7, 0.55, 'after %d pulls the best arm has been tried %.0f times '
         'and the worst %.0f, yet every sum sits within %.2f of the others - '
         'that is UCB working' % (t, N[B.BEST], N[-1], tot.max() - tot.min()),
         size=10.5, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day72_0.png'))


def fig1():
    """The regret curves - the headline picture."""
    fig, ax = canvas(11.0, 6.0, xlim=(0, 11.0), ylim=(0.25, 6.1))
    text(ax, 5.5, 5.75, 'regret over time: who keeps paying and who stops',
         size=14)
    x0, y0, w, h = 1.15, 1.15, 7.3, 3.9
    top = max(r['regret_at'][-1] for r in RESULTS)
    cols = {'random': GREY_L, 'greedy': RED, 'optimistic': AMBER,
            'eps-greedy': '#ffbe6b', 'eps-decay': '#9d6bff', 'ucb': TEAL_L,
            'thompson': CYAN}
    ends = []
    for r in RESULTS:
        c = cols[r['policy']]
        ys = r['regret_at']
        xs = [x0 + w * i / (len(ys) - 1) for i in range(0, len(ys), 10)]
        pts = [y0 + h * ys[i] / top for i in range(0, len(ys), 10)]
        ax.plot(xs, pts, '-', color=c, lw=2.0)
        ends.append([y0 + h * ys[-1] / top, r['label'], c])
    ends.sort()
    for i in range(1, len(ends)):              # keep the labels legible
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.30)
    for y, lab, c in ends:
        text(ax, x0 + w + 0.12, y, lab, size=9.5, color=c, ha='left',
             glowing=False)
    ax.plot([x0, x0 + w], [y0, y0], '-', color=GREY, lw=1.0)
    text(ax, x0, y0 - 0.28, '0', size=9.5, color=GREY_L, glowing=False)
    text(ax, x0 + w, y0 - 0.28, '%s pulls' % f"{HORIZON:,}", size=9.5,
         color=GREY_L, glowing=False)
    text(ax, x0 - 0.15, y0 + h, '%.0f' % top, size=9.5, color=GREY_L,
         ha='right', glowing=False)
    text(ax, 5.5, 0.55, 'a straight line means the policy is still paying the '
         'same price per pull at the end', size=11, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day72_1.png'))


def fig2():
    """The epsilon curve, read at three horizons, normalised to each best."""
    fig, ax = canvas(11.0, 5.8, xlim=(0, 11.0), ylim=(0.25, 5.9))
    text(ax, 5.5, 5.55, 'the best exploration rate moves as the run gets '
         'longer', size=14)
    x0, y0, w, h = 1.3, 1.25, 7.0, 3.3
    xs = [r['eps'] for r in EPS]
    cols = [CYAN, TEAL_L, AMBER]
    for k, t in enumerate(CHECKS):
        key = 'regret_%d' % t
        vals = [r[key] for r in EPS]
        best = min(vals)
        ys = [v / best for v in vals]
        px = [x0 + w * i / (len(xs) - 1) for i in range(len(xs))]
        py = [y0 + h * min(1.0, (v - 1) / 2.2) for v in ys]
        py = [min(max(p, y0), y0 + h) for p in py]
        ax.plot(px, py, '-', color=cols[k], lw=2.0)
        j = int(np.argmin(vals))
        ax.plot([px[j]], [py[j]], 'o', color=cols[k], ms=7)
        text(ax, px[j], py[j] + 0.30 + 0.26 * k, 'eps=%.2f' % xs[j], size=10,
             color=cols[k], glowing=False)
        text(ax, x0 + w + 0.15, py[-1], '%s pulls' % f"{t:,}", size=10,
             color=cols[k], ha='left', glowing=False)
    for i, e in enumerate(xs):
        text(ax, x0 + w * i / (len(xs) - 1), y0 - 0.28, '%.2f' % e, size=9.5,
             color=GREY_L, glowing=False)
    text(ax, x0 + w / 2, y0 - 0.66, 'epsilon', size=10.5, color=GREY_L,
         glowing=False)
    text(ax, x0 - 0.2, y0, 'cheapest', size=10, color=GREY_L, ha='right',
         glowing=False)
    text(ax, x0 - 0.2, y0 + h, 'worse', size=10, color=GREY_L, ha='right',
         glowing=False)
    text(ax, 5.5, 0.40, 'each curve is divided by its own best, so the only '
         'question is *where* the minimum sits', size=11, color=CYAN,
         glowing=False)
    save(fig, os.path.join(HERE, 'day72_2.png'))


def fig3():
    """UCB's own knob, and where the textbook constant lands."""
    fig, ax = canvas(10.4, 5.4, xlim=(0, 10.4), ylim=(0.3, 5.5))
    text(ax, 5.2, 5.15, 'UCB has a knob too, and the safe constant is not the '
         'cheap one', size=14)
    top = max(r['regret'] for r in UCB)
    best = min(UCB, key=lambda r: r['regret'])
    for i, r in enumerate(UCB):
        y = 3.95 - i * 0.62
        is_best = r['c'] == best['c']
        theory = abs(r['c'] - 1.41) < 1e-6
        text(ax, 2.35, y + 0.20, 'c = %.2f' % r['c'], size=10.5,
             color=TEAL_L if is_best else GREY_L, ha='right', glowing=False)
        bw = max(0.08, 5.2 * r['regret'] / top)
        box(ax, 2.5, y, bw, 0.42, label=None, fill=NAVY,
            edge=TEAL_L if is_best else (RED if theory else GREY), lw=1.8)
        tag = '  <- cheapest here' if is_best else (
            '  <- sqrt(2), the textbook constant' if theory else '')
        text(ax, 2.62 + bw, y + 0.20, '%.0f%s' % (r['regret'], tag), size=10,
             color=TEAL_L if is_best else (RED if theory else GREY_L),
             ha='left', glowing=False)
    text(ax, 5.2, 0.60, 'the theory picks a constant that is safe on the worst '
         'problem; this one is not the worst problem', size=11, color=CYAN,
         glowing=False)
    save(fig, os.path.join(HERE, 'day72_3.png'))


def fig4():
    """Drift: the estimator that wins when nothing moves loses when it does."""
    fig, ax = canvas(10.4, 5.0, xlim=(0, 10.4), ylim=(0.25, 5.1))
    text(ax, 5.2, 4.78, 'a sample average assumes the world holds still',
         size=14)
    groups = [('stationary', DRIFT[0], DRIFT[2]), ('drifting', DRIFT[1],
                                                   DRIFT[3])]
    base, h = 1.55, 2.5
    for g, (name, sa, const) in enumerate(groups):
        x = 1.5 + g * 4.3
        for k, (lab, r, col) in enumerate((('sample average', sa, TEAL_L),
                                           ('constant step', const, AMBER))):
            bx = x + k * 1.5
            hb = h * r['optimal_end']
            box(ax, bx, base, 1.1, hb, label=None, fill=NAVY, edge=col, lw=1.8)
            text(ax, bx + 0.55, base + hb + 0.22, '%.0f%%'
                 % (100 * r['optimal_end']), size=11, color=col, glowing=False)
            text(ax, bx + 0.55, base - 0.30, lab, size=9.8, color=col,
                 glowing=False)
        text(ax, x + 1.55, base - 0.72, name, size=11.5, color=TEAL,
             glowing=False)
    text(ax, 5.2, 0.42, 'share of pulls that landed on the best arm; the two '
         'worlds are not comparable in reward, only in this', size=10.8,
         color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day72_4.png'))


if __name__ == '__main__':
    overview(); fig0(); fig1(); fig2(); fig3(); fig4()
    print('wrote 6 figures')
