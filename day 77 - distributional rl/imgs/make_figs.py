"""Figures for Day 77 - every number comes from importing distributional.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import distributional as D             # noqa: E402

FAST = D.Z_ACTION[(D.START, 0)]
SLOW = D.Z_ACTION[(D.START, 1)]
TIE = D.the_tie()
LOSS = D.loss_study()
PROJ = D.projection_study()
NARROW = D.narrow_support_study()
KAPPA = D.kappa_study()
LEARN = D.learning_study()
RES = D.resolution_study()
RISK = D.risk_study()
MEANQ = D.mean_quality()


def dist_bars(ax, dist, x0, y0, w, h, col, lo=None, hi=None, label_fs=8.6,
              show_values=True):
    """A distribution drawn as bars over the value axis."""
    lo = D.V_MIN if lo is None else lo
    hi = D.V_MAX if hi is None else hi
    top = max(dist.values())
    ax.plot([x0, x0 + w], [y0, y0], '-', color=GREY_L, lw=1.0)
    last_x, drop = -99.0, 0.0
    for v, p in sorted(dist.items()):
        x = x0 + w * (v - lo) / (hi - lo)
        bh = h * p / top
        box(ax, x - 0.055, y0, 0.11, max(bh, 0.015), label=None, fill=NAVY,
            edge=col, lw=1.2)
        if show_values:
            # atoms this close together would print their labels on top of
            # each other, so every second one drops a line
            drop = 0.24 if x - last_x < 0.55 else 0.0
            last_x = x
            text(ax, x, y0 + bh + 0.17 + drop, '%.2f' % p, size=label_fs,
                 color=col, glowing=False)
            text(ax, x, y0 - 0.20 - drop, '%.0f' % v, size=label_fs,
                 color=GREY_L, glowing=False)
    return y0 + h


def algorithm():
    """The lead figure: what each method stores, and the one update."""
    fig, ax = canvas(13.0, 11.8, xlim=(0, 13.0), ylim=(0.15, 12.15))
    text(ax, 6.5, 12.05, 'the same Bellman update, and three different things '
         'to keep on the left of it', size=14.5)

    def band(y, n, label):
        text(ax, 0.42, y, '%d' % n, size=13, color=AMBER, ha='left')
        text(ax, 0.95, y, label, size=12, color=AMBER, ha='left',
             glowing=False)

    # ---------------------------------------------- 1. what is stored
    band(11.45, 1, 'what the table holds for one (state, action)')
    cols = [(2.40, 'Q-learning (Day 76)', TEAL,
             'one number: the mean', 'Q(s,a) <- Q(s,a) + alpha ( y - Q(s,a) )'),
            (6.50, 'C51', CYAN,
             'fixed values, learned probabilities',
             'the heights move, the positions never do (21 ticks drawn)'),
            (10.60, 'QR-DQN', TEAL_L,
             'fixed probabilities, %d learned values' % 11,
             'the positions move, the heights never do')]
    for cx, name, col, what, how in cols:
        text(ax, cx, 11.05, name, size=11.8, color=col, glowing=False)
        text(ax, cx, 10.73, what, size=9.6, color=GREY_L, glowing=False)
        text(ax, cx, 8.45, how, size=9.2, color=col, glowing=False)

    lo, hi = D.V_MIN, D.V_MAX
    base, height, wide = 9.00, 1.30, 3.30
    # one number
    cx = cols[0][0]
    ax.plot([cx - wide / 2, cx + wide / 2], [base, base], '-', color=GREY_L,
            lw=1.0)
    mx = cx - wide / 2 + wide * (D.mean(FAST) - lo) / (hi - lo)
    box(ax, mx - 0.06, base, 0.12, height, label=None, fill=NAVY, edge=TEAL,
        lw=1.6)
    text(ax, mx, base + height + 0.20, '%.0f' % D.mean(FAST), size=9.6,
         color=TEAL, glowing=False)
    # c51: fixed grid, learned heights
    cx = cols[1][0]
    z21 = D.support(21)
    p21 = D.project(FAST, z21)
    ax.plot([cx - wide / 2, cx + wide / 2], [base, base], '-', color=GREY_L,
            lw=1.0)
    for zi, pi in zip(z21, p21):
        x = cx - wide / 2 + wide * (zi - lo) / (hi - lo)
        ax.plot([x, x], [base - 0.10, base], '-', color=GREY_L, lw=0.8)
        if pi > 1e-6:
            box(ax, x - 0.045, base, 0.09, height * pi / max(p21), label=None,
                fill=NAVY, edge=CYAN, lw=1.2)
    # qr: fixed heights, learned positions
    cx = cols[2][0]
    theta = np.sort(np.array([D.quantile(FAST, (i + 0.5) / 11)
                              for i in range(11)]))
    ax.plot([cx - wide / 2, cx + wide / 2], [base, base], '-', color=GREY_L,
            lw=1.0)
    for v in theta:
        x = cx - wide / 2 + wide * (v - lo) / (hi - lo)
        box(ax, x - 0.045, base, 0.09, height * 0.55, label=None, fill=NAVY,
            edge=TEAL_L, lw=1.2)

    # ---------------------------------------------- 2. the update
    band(8.05, 2, 'the update, which is Day 74\'s with a distribution in it')
    box(ax, 0.90, 7.00, 11.2, 0.72, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 6.5, 7.36, "Z(s, a)   <-   r  +  gamma * Z(s', a')", size=13,
         color=AMBER, glowing=False)
    text(ax, 6.5, 7.14, 'read the whole next distribution, scale it by gamma, '
         'slide it along by the reward', size=9.6, color=GREY_L,
         glowing=False)

    steps = [(1.30, "Z(s', a')", 'what you believe about next'),
             (4.30, 'x gamma', 'squeeze it towards zero'),
             (7.00, '+ r', 'slide it by the reward'),
             (9.90, 'fit it', 'project (C51) or regress (QR)')]
    for i, (x, big, small) in enumerate(steps):
        col = AMBER if i in (1, 2) else TEAL_L
        box(ax, x, 5.90, 2.30, 0.72, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, x + 1.15, 6.44, big, size=11, color=col, glowing=False)
        text(ax, x + 1.15, 6.14, small, size=8.8, color=GREY_L, glowing=False)
        if i < 3:
            arrow(ax, (x + 2.35, 6.26), (steps[i + 1][0] - 0.05, 6.26),
                  color=TEAL, lw=1.5)
    text(ax, 6.5, 5.52, 'C51 has to put the result back on its own grid, and '
         'anything past the end of that grid is clamped onto the end;',
         size=9.8, color=GREY_L, glowing=False)
    text(ax, 6.5, 5.22, 'QR has no grid, so instead it has to fit %d numbers '
         'with a loss that is not a squared error' % 11, size=9.8,
         color=TEAL_L, glowing=False)

    # ---------------------------------------------- 3. what it is for
    band(4.65, 3, 'what the extra numbers are for')
    for i, (dist, name, col) in enumerate(((FAST, 'the fast road', AMBER),
                                           (SLOW, 'the slow road', CYAN))):
        y = 3.05 - i * 1.35
        text(ax, 1.05, y + 0.62, name, size=10.8, color=col, ha='left',
             glowing=False)
        text(ax, 1.05, y + 0.30, 'mean %.1f' % D.mean(dist), size=9.6,
             color=GREY_L, ha='left', glowing=False)
        text(ax, 1.05, y + 0.02, 'CVaR 20%% %.1f' % D.cvar(dist, 0.2),
             size=9.6, color=col, ha='left', glowing=False)
        dist_bars(ax, dist, 3.60, y, 6.40, 0.78, col)
    text(ax, 11.30, 3.30, 'the same average,', size=10.2, color=GREY_L,
         glowing=False)
    text(ax, 11.30, 3.00, 'and the two worst', size=10.2, color=GREY_L,
         glowing=False)
    text(ax, 11.30, 2.70, 'cases %.0f apart'
         % abs(D.cvar(FAST, 0.2) - D.cvar(SLOW, 0.2)), size=10.2, color=AMBER,
         glowing=False)
    text(ax, 6.5, 0.42, 'one number cannot tell these two apart, and the '
         'difference is the whole reason to drive one of them', size=12,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day77_algorithm.png'))


def frame(ax, x0, y0, w, h, xlim, ylim, xlab=None, ylab=None):
    """A little plotting box with its own data coordinates."""
    ax.plot([x0, x0 + w], [y0, y0], '-', color=GREY_L, lw=1.0)
    ax.plot([x0, x0], [y0, y0 + h], '-', color=GREY_L, lw=1.0)
    if xlab:
        text(ax, x0 + w / 2, y0 - 0.60, xlab, size=9.6, color=GREY_L,
             glowing=False)
    if ylab:
        text(ax, x0 - 0.12, y0 + h + 0.26, ylab, size=9.6, color=GREY_L,
             ha='left', glowing=False)
    (a, b), (c, d) = xlim, ylim
    return (lambda v: x0 + w * (v - a) / (b - a),
            lambda v: y0 + h * (v - c) / (d - c))


def fig0():
    """The two routes, as distributions and as cumulative distributions."""
    fig, ax = canvas(12.0, 6.0, xlim=(0, 12.0), ylim=(0.25, 6.40))
    text(ax, 6.0, 6.28, 'the same average, and two completely different '
         'mornings', size=14)
    px, py = frame(ax, 1.30, 1.45, 7.00, 4.00, (D.V_MIN - 2, D.V_MAX + 2),
                   (0, 1.05), xlab='the return of one trip home',
                   ylab='P(return <= v)')
    for dist, name, col in ((FAST, 'the fast road', AMBER),
                            (SLOW, 'the slow road', CYAN)):
        xs, ys, acc = [], [], 0.0
        prev = D.V_MIN - 2
        for v, p in sorted(dist.items()):
            xs += [prev, v]
            ys += [acc, acc]
            acc += p
            xs += [v]
            ys += [acc]
            prev = v
        xs += [D.V_MAX + 2]
        ys += [acc]
        ax.plot([px(v) for v in xs], [py(v) for v in ys], '-', color=col,
                lw=2.0)
    text(ax, px(-39), py(0.10) + 0.34, 'the fast road', size=10.5,
         color=AMBER, glowing=False)
    text(ax, px(-16) - 0.16, py(0.72), 'the slow road', size=10.5,
         color=CYAN, ha='right', glowing=False)
    for v in (-43, -35, -16, -14, -10, -8):
        ax.plot([px(v), px(v)], [py(0), py(0) - 0.10], '-', color=GREY_L,
                lw=0.9)
        text(ax, px(v), py(0) - 0.26, '%d' % v, size=8.8, color=GREY_L,
             glowing=False)
    for al, col in ((0.2, AMBER),):
        ax.plot([px(D.V_MIN - 2), px(D.V_MAX + 2)], [py(al), py(al)], '--',
                color=GREY_L, lw=1.0)
        text(ax, px(D.V_MIN - 2) + 0.10, py(al) + 0.16, 'the worst 20%',
             size=9.4, color=GREY_L, ha='left', glowing=False)
    rows = [('mean', '%.1f' % D.mean(FAST), '%.1f' % D.mean(SLOW)),
            ('worst case', '%.0f' % min(FAST), '%.0f' % min(SLOW)),
            ('P(worse than -20)', '%.2f' % TIE[0]['P(worse than -20)'],
             '%.2f' % TIE[1]['P(worse than -20)']),
            ('CVaR at 20%', '%.1f' % D.cvar(FAST, 0.2),
             '%.1f' % D.cvar(SLOW, 0.2))]
    text(ax, 9.00, 5.20, 'fast', size=10.5, color=AMBER, glowing=False)
    text(ax, 10.60, 5.20, 'slow', size=10.5, color=CYAN, glowing=False)
    for i, (name, a, b) in enumerate(rows):
        y = 4.72 - i * 0.50
        col = AMBER if i == 3 else GREY_L
        text(ax, 8.55, y, name, size=9.8, color=col, ha='right',
             glowing=False)
        text(ax, 9.00, y, a, size=9.8, color=AMBER, glowing=False)
        text(ax, 10.60, y, b, size=9.8, color=CYAN, glowing=False)
    text(ax, 6.0, 0.42, 'the two curves start and end together and are '
         'furthest apart in the middle - and an average cannot see any of it',
         size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_0.png'))


def fig1():
    """The loss shapes, and what each one fits."""
    fig, ax = canvas(12.0, 6.2, xlim=(0, 12.0), ylim=(0.25, 6.55))
    text(ax, 6.0, 6.42, 'what you get back is decided by the shape of the '
         'loss, not by what you asked for', size=14)
    px, py = frame(ax, 1.10, 1.50, 4.60, 3.70, (-6, 6), (0, 5.6),
                   xlab='how wrong the guess is', ylab='the penalty')
    us = np.linspace(-6, 6, 241)
    ax.plot([px(u) for u in us], [py(min(u * u / 7.0, 5.6)) for u in us],
            '-', color=GREY_L, lw=1.8)
    text(ax, px(2.9), py(1.0), 'squared error', size=9.6, color=GREY_L,
         ha='left', glowing=False)
    for tau, col in ((0.1, CYAN), (0.5, TEAL_L), (0.9, AMBER)):
        ax.plot([px(u) for u in us], [py(D.pinball(u, tau)) for u in us], '-',
                color=col, lw=1.8)
        text(ax, px(-5.9) + 0.10, py(D.pinball(-5.9, tau)) + 0.16,
             'tau = %.1f' % tau, size=9.4, color=col, ha='left',
             glowing=False)
    text(ax, px(0), py(0) - 0.80, 'the kink sits at zero either way; what '
         'differs is the tilt either side of it', size=9.4, color=GREY_L,
         glowing=False)

    text(ax, 6.60, 5.20, 'one number fitted to the same %d returns'
         % LOSS['samples'], size=10.8, color=TEAL_L, ha='left', glowing=False)
    heads = ['tau', 'squared error', 'pinball', 'the truth']
    xs = [7.00, 8.40, 9.80, 11.20]
    for x, h in zip(xs, heads):
        text(ax, x, 4.78, h, size=9.6, color=GREY_L, glowing=False)
    for i, r in enumerate(LOSS['rows']):
        y = 4.32 - i * 0.48
        vals = ['%.2f' % r['tau'], '%.2f' % r['squared error fits'],
                '%.2f' % r['pinball fits'], '%.2f' % r['the true quantile']]
        cols = [GREY_L, GREY_L, CYAN, AMBER]
        for x, v, c in zip(xs, vals, cols):
            text(ax, x, y, v, size=9.6, color=c, glowing=False)
    text(ax, 9.10, 1.78, 'the squared error column never moves: it is the '
         'sample mean', size=9.8, color=GREY_L, glowing=False)
    text(ax, 9.10, 1.46, '(%.2f) on every row, whatever tau was asked for'
         % LOSS['sample mean'], size=9.8, color=GREY_L, glowing=False)
    text(ax, 6.0, 0.42, 'the asymmetry is the whole mechanism: charge tau for '
         'being under and 1 - tau for being over', size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_1.png'))


def fig2():
    """C51: the grid blurs the shape, and a short grid breaks the answer."""
    fig, ax = canvas(12.6, 7.2, xlim=(0, 12.6), ylim=(0.65, 8.05))
    text(ax, 6.3, 7.95, 'C51: the mean survives every resolution, and dies '
         'the moment the support is too short', size=14)
    text(ax, 3.20, 7.35, 'the exact distribution, put on a grid of n atoms',
         size=11, color=CYAN, glowing=False)
    for i, r in enumerate(PROJ):
        y = 6.35 - i * 1.20
        z = D.support(r['atoms'])
        got = D.as_dist(D.project(FAST, z), z)
        text(ax, 1.05, y + 0.46, 'n = %d' % r['atoms'], size=10, color=CYAN,
             ha='right', glowing=False)
        text(ax, 1.05, y + 0.16, 'W1 %.2f' % r['Wasserstein-1 error'],
             size=9.4, color=GREY_L, ha='right', glowing=False)
        for zi in z:
            x = 1.35 + 4.40 * (zi - D.V_MIN) / (D.V_MAX - D.V_MIN)
            ax.plot([x, x], [y - 0.08, y], '-', color=GREY_L, lw=0.8)
        top = max(got.values())
        for v, p in sorted(got.items()):
            x = 1.35 + 4.40 * (v - D.V_MIN) / (D.V_MAX - D.V_MIN)
            box(ax, x - 0.035, y, 0.07, max(0.72 * p / top, 0.02), label=None,
                fill=NAVY, edge=CYAN, lw=1.1)
        text(ax, 6.05, y + 0.30, 'mean %.1f' % r['mean it reports'], size=9.4,
             color=AMBER, ha='left', glowing=False)
    text(ax, 3.55, 2.00, 'the mean is exact on every row because each atom is '
         'split between its two', size=9.6, color=GREY_L, glowing=False)
    text(ax, 3.55, 1.70, 'neighbours in the proportion that keeps it there',
         size=9.6, color=GREY_L, glowing=False)

    text(ax, 9.60, 7.35, 'and what a support that stops too early does',
         size=11, color=RED, glowing=False)
    heads = ['lowest atom', 'fast looks', 'slow looks', 'it picks']
    xs = [7.65, 9.20, 10.45, 11.90]
    for x, h in zip(xs, heads):
        text(ax, x, 6.80, h, size=9.4, color=GREY_L, glowing=False)
    for i, r in enumerate(NARROW):
        y = 6.30 - i * 0.62
        ok = r['reaches the real worst case']
        col = CYAN if ok else RED
        vals = ['%.0f' % r['lowest atom'],
                '%.1f' % r['fast road appears to be worth'],
                '%.1f' % r['slow road appears to be worth'],
                r['it would now pick']]
        for x, v in zip(xs, vals):
            text(ax, x, y, v, size=9.4, color=col, glowing=False)
    text(ax, 9.60, 3.40, 'the real worst morning is %.0f.  Clamp it to %.0f'
         % (D.V_MIN, NARROW[2]['lowest atom']), size=9.8, color=GREY_L,
         glowing=False)
    text(ax, 9.60, 3.10, 'and the fast road gains %.1f it never earned,'
         % abs(NARROW[2]['fast road appears to be worth'] - D.mean(FAST)),
         size=9.8, color=GREY_L, glowing=False)
    text(ax, 9.60, 2.80, 'the tie turns into a preference for it,', size=9.8,
         color=RED, glowing=False)
    text(ax, 9.60, 2.50, 'and the histogram still sums to one.', size=9.8,
         color=RED, glowing=False)
    text(ax, 6.3, 0.95, 'nothing in the output says the support was too '
         'short - you have to have chosen it right', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_2.png'))


def fig3():
    """QR: no support to get wrong, and a Huber width that blurs instead."""
    fig, ax = canvas(12.6, 6.8, xlim=(0, 12.6), ylim=(0.25, 7.25))
    text(ax, 6.3, 7.15, 'QR-DQN: nothing to clamp, but the Huber width is a '
         'bias knob of its own', size=14)
    lo, hi = D.V_MIN - 1, D.V_MAX + 1
    px = lambda v: 1.60 + 7.40 * (v - lo) / (hi - lo)
    rows = [('the truth', [D.quantile(FAST, (i + 0.5) / 11) for i in range(11)],
             AMBER, None)]
    for r in KAPPA['rows']:
        theta, _ = D.quantile_td(episodes=12000, n_quantiles=11,
                                 kappa=r['kappa'], seed=0)
        rows.append(('kappa = %.2f' % r['kappa'], list(theta[D.START, 0]),
                     CYAN if r['kappa'] <= 0.25 else
                     (TEAL_L if r['kappa'] <= 1.0 else RED),
                     r['Wasserstein-1']))
    for i, (name, vals, col, err) in enumerate(rows):
        y = 5.80 - i * 0.92
        text(ax, 1.40, y, name, size=10.2, color=col, ha='right',
             glowing=False)
        ax.plot([px(lo), px(hi)], [y, y], '-', color=GREY_L, lw=0.8)
        for v in vals:
            box(ax, px(v) - 0.035, y - 0.26, 0.07, 0.52, label=None,
                fill=NAVY, edge=col, lw=1.2)
        if err is not None:
            text(ax, 9.25, y, 'W1 %.2f' % err, size=9.6, color=col,
                 ha='left', glowing=False)
    for v in (-43, -35, -10, -8):
        text(ax, px(v), 5.80 + 0.46, '%d' % v, size=8.8, color=GREY_L,
             glowing=False)
    text(ax, 6.3, 1.32, 'inside a band of width kappa the loss is a squared '
         'error, and a squared error returns a mean - so each quantile',
         size=10, color=GREY_L, glowing=False)
    text(ax, 6.3, 1.00, 'settles between the outcomes instead of on one: the '
         '%d that belong on the two good mornings sit %.2f from the nearer '
         'of them, against %.2f at kappa = 0.1'
         % (KAPPA['quantiles that should sit on the two good outcomes'],
            KAPPA['rows'][-1]['how far they sit from either outcome'],
            KAPPA['rows'][0]['how far they sit from either outcome']),
         size=10, color=RED, glowing=False)
    text(ax, 6.3, 0.42, 'robustness is not free: it is paid for in the '
         'resolution of the thing you came for', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_3.png'))


def fig4():
    """Risk is a slice of the same row, not a different algorithm."""
    fig, ax = canvas(13.2, 6.4, xlim=(0, 13.2), ylim=(0.25, 6.85))
    text(ax, 6.6, 6.75, 'how cautious to be is a choice about which part of '
         'the row to read', size=14)
    px, py = frame(ax, 1.30, 1.60, 6.40, 3.80, (0, 1.02), (-45, -5),
                   xlab='alpha: how much of the bad end to average over',
                   ylab='CVaR at alpha')
    als = np.linspace(0.02, 1.0, 120)
    for dist, name, col in ((FAST, 'the fast road', AMBER),
                            (SLOW, 'the slow road', CYAN)):
        ax.plot([px(a) for a in als], [py(D.cvar(dist, float(a))) for a in als],
                '-', color=col, lw=2.0)
    text(ax, px(0.62), py(D.cvar(FAST, 0.62)) - 0.42, 'the fast road',
         size=10.5, color=AMBER, glowing=False)
    text(ax, px(0.42), py(D.cvar(SLOW, 0.42)) + 0.52, 'the slow road',
         size=10.5, color=CYAN, glowing=False)
    for v in (-45, -35, -25, -15, -5):
        text(ax, px(0) - 0.22, py(v), '%d' % v, size=8.8, color=GREY_L,
             ha='right', glowing=False)
    for a in (0.2, 0.5, 1.0):
        ax.plot([px(a), px(a)], [py(-45), py(-5)], '--', color=GREY_L, lw=0.8)
        text(ax, px(a), py(-45) - 0.26, '%.1f' % a, size=8.8, color=GREY_L,
             glowing=False)
    text(ax, px(1.0) - 0.08, py(-9.0), 'they only meet here,', size=9.4,
         color=GREY_L, ha='right', glowing=False)
    text(ax, px(1.0) - 0.08, py(-11.2), 'at the mean', size=9.4,
         color=GREY_L, ha='right', glowing=False)

    text(ax, 8.35, 5.05, 'the same call, off a learned table', size=10.8,
         color=TEAL_L, ha='left', glowing=False)
    xs = [8.45, 9.55, 10.70]
    for x, h in zip(xs, ['alpha', 'fast', 'slow']):
        text(ax, x, 4.62, h, size=9.4, color=GREY_L, ha='left',
             glowing=False)
    for i, r in enumerate(RISK):
        y = 4.18 - i * 0.46
        for x, v, c in zip(xs, ['%.2f' % r['alpha'],
                                '%.1f' % r['learned, fast road'],
                                '%.1f' % r['learned, slow road']],
                           [GREY_L, AMBER, CYAN]):
            text(ax, x, y, v, size=9.4, color=c, ha='left', glowing=False)
        text(ax, 11.85, y, r['the learned choice'], size=9.4,
             color=CYAN if 'slow' in r['the learned choice'] else AMBER,
             ha='left', glowing=False)
    text(ax, 8.35, 1.72, 'nothing is retrained between those rows:', size=9.6,
         color=GREY_L, ha='left', glowing=False)
    text(ax, 8.35, 1.42, 'they are five readings of one table.', size=9.6,
         color=GREY_L, ha='left', glowing=False)
    text(ax, 6.6, 0.42, 'the fast road is never the better bet - at best, at '
         'the very top, it ties', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_4.png'))


def fig5():
    """The honest negative: it is not a better estimator of the mean."""
    fig, ax = canvas(11.0, 5.4, xlim=(0, 11.0), ylim=(0.25, 5.85))
    text(ax, 5.5, 5.75, 'what it does not buy: a better average', size=14)
    rows = MEANQ['rows']
    worst = max(r['mean |error|'] + r['sem'] for r in rows)
    x0, w = 3.30, 5.40
    for i, r in enumerate(rows):
        y = 4.35 - i * 0.95
        col = (TEAL if 'one number' in r['table'] else
               (CYAN if r['table'] == 'C51' else TEAL_L))
        text(ax, x0 - 0.25, y + 0.22, r['table'], size=10.8, color=col,
             ha='right', glowing=False)
        bw = w * r['mean |error|'] / worst
        box(ax, x0, y, bw, 0.44, label=None, fill=NAVY, edge=col, lw=1.4)
        lo = w * (r['mean |error|'] - r['sem']) / worst
        hi = w * (r['mean |error|'] + r['sem']) / worst
        ax.plot([x0 + lo, x0 + hi], [y + 0.22, y + 0.22], '-', color=AMBER,
                lw=1.6)
        for e in (lo, hi):
            ax.plot([x0 + e, x0 + e], [y + 0.10, y + 0.34], '-', color=AMBER,
                    lw=1.6)
        text(ax, x0 + hi + 0.34, y + 0.22, '%.3f  (sem %.3f)'
             % (r['mean |error|'], r['sem']), size=9.8, color=col,
             ha='left', glowing=False)
    text(ax, 5.5, 1.45, '|error| in the mean at the start, over %d seeds and '
         'both routes' % MEANQ['seeds'], size=10, color=GREY_L,
         glowing=False)
    text(ax, 5.5, 1.10, 'C51 is indistinguishable from plain TD; QR is '
         'worse, and all %d of its errors have the same sign -'
         % (2 * MEANQ['seeds']), size=9.8, color=GREY_L, glowing=False)
    text(ax, 5.5, 0.80, 'a bias, not noise, because the mean of a row of '
         'Huber-fitted quantiles is not an unbiased mean', size=9.8,
         color=RED, glowing=False)
    text(ax, 5.5, 0.38, 'on a table a distribution is extra information, not '
         'a better estimator', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_5.png'))


def overview():
    """The whole day on one page."""
    fig, ax = canvas(12.8, 7.6, xlim=(0, 12.8), ylim=(0.25, 8.05))
    text(ax, 6.4, 7.95, 'one update, three things to keep, and the question '
         'only the third kind can answer', size=14)

    box(ax, 0.55, 6.55, 11.7, 0.82, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 6.4, 7.08, "Z(s, a)   <-   r  +  gamma * Z(s', a')", size=12.5,
         color=AMBER, glowing=False)
    text(ax, 6.4, 6.78, 'the same Bellman update as Day 74, with a whole '
         'distribution where the number used to be', size=10.2, color=GREY_L,
         glowing=False)

    fast_row = [r for r in LEARN['rows'] if 'fast' in r['from the start']][0]
    ways = [('one number: Q(s, a)',
             'the mean of the return, and nothing else',
             '|error| in the mean %.3f - the thing to beat'
             % MEANQ['rows'][0]['mean |error|'], TEAL),
            ('C51: fixed values, learned probabilities',
             'a histogram on a grid you have to choose in advance',
             'W1 %.2f at %d atoms, and a support that stops %.0f short of '
             'the worst case moves the mean by %.1f'
             % (fast_row['C51 Wasserstein-1'], LEARN['n'],
                abs(NARROW[2]['lowest atom'] - D.V_MIN),
                abs(NARROW[2]['fast road appears to be worth'] -
                    D.mean(FAST))), CYAN),
            ('QR-DQN: fixed probabilities, learned values',
             'a row of quantiles, fitted with an asymmetric loss',
             'W1 %.2f at %d quantiles, and kappa = 4 leaves the quantiles '
             '%.2f from the outcomes they belong on'
             % (fast_row['QR Wasserstein-1'], LEARN['n'],
                KAPPA['rows'][-1]['how far they sit from either outcome']),
             TEAL_L)]
    for i, (name, what, measured, col) in enumerate(ways):
        y = 5.25 - i * 0.98
        box(ax, 0.55, y, 11.7, 0.82, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 0.80, y + 0.54, name, size=11, color=col, ha='left',
             glowing=False)
        text(ax, 5.30, y + 0.54, what, size=9.8, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 0.80, y + 0.20, measured, size=9.8, color=col, ha='left',
             glowing=False)

    text(ax, 0.80, 2.10, 'and the question that started it:', size=10.8,
         color=AMBER, ha='left', glowing=False)
    for i, (dist, name, col) in enumerate(((FAST, 'the fast road', AMBER),
                                           (SLOW, 'the slow road', CYAN))):
        y = 1.62 - i * 0.42
        text(ax, 1.00, y, name, size=10, color=col, ha='left', glowing=False)
        text(ax, 3.40, y, 'mean %.1f' % D.mean(dist), size=10, color=GREY_L,
             ha='left', glowing=False)
        text(ax, 5.40, y, 'worst case %.0f' % min(dist), size=10,
             color=GREY_L, ha='left', glowing=False)
        text(ax, 7.80, y, 'CVaR at 20%%  %.1f' % D.cvar(dist, 0.2), size=10,
             color=col, ha='left', glowing=False)
    text(ax, 6.4, 0.42, 'the averages are identical; one of the two strands '
         'you one morning in five', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day77_overview.png'))


if __name__ == '__main__':
    algorithm()
    overview()
    fig0()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print('wrote 8 figures')
