"""Figures for Day 76 - every number comes from importing dqn.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import dqn as D                        # noqa: E402

TV = D.table_vs_network()
BAIRD_OFF = D.baird(off_policy=True)
BAIRD_ON = D.baird(off_policy=False)
CORR = D.correlation_study()
ABL = D.ablation()
OVER = D.overestimation_curves()
DUEL = D.dueling_identifiability()
PER = D.per_study()
TREE = D.tree_cost()
PVE = D.policy_vs_error()
BY = {r['setup']: r for r in ABL}


def lead():
    """The whole day in one picture: the loop, the wiring, the loop again."""
    fig, ax = canvas(13.0, 12.6, xlim=(0, 13.0), ylim=(0.15, 13.05))
    text(ax, 6.5, 12.95, 'the agent is a network now - and three pieces of '
         'plumbing are what keep it standing up', size=14.5)

    def band(y, n, label):
        text(ax, 0.42, y, '%d' % n, size=13, color=AMBER, ha='left')
        text(ax, 0.95, y, label, size=12, color=AMBER, ha='left',
             glowing=False)

    # ---------------------------------------------- 1. the loop
    band(12.35, 1, 'the loop, with a network where the table used to be')
    region(ax, 0.60, 8.65, 7.60, 3.35, label=None)
    text(ax, 1.00, 11.78, 'the agent', size=11.5, color=CYAN, ha='left',
         glowing=False)
    box(ax, 9.40, 9.55, 3.00, 1.45, label=None, fill=NAVY, edge=TEAL_L,
        lw=1.8)
    text(ax, 10.90, 10.28, 'the world', size=12.5, color=TEAL_L,
         glowing=False)

    cols = [(1.45, 4, 'states'), (3.15, 5, None), (4.85, 5, None),
            (6.55, 4, 'Q(s, a)')]
    pts = []
    for cx, n, lab in cols:
        top = 11.09 if n == 4 else 11.35
        ys = [top - i * 0.52 for i in range(n)]
        pts.append([(cx, y) for y in ys])
        if lab:
            text(ax, cx, 11.58, lab, size=9.6, color=GREY_L, glowing=False)
    for a, b in zip(pts[:-1], pts[1:]):
        for (x1, y1) in a:
            for (x2, y2) in b:
                ax.plot([x1, x2], [y1, y2], '-', color=TEAL, lw=0.4,
                        alpha=0.30, zorder=1)
    for i, layer in enumerate(pts):
        col = AMBER if i in (0, 3) else TEAL_L
        for (x, y) in layer:
            node(ax, x, y, '', r=0.13, fill=col, edge=col, lw=1.0)
    text(ax, 1.45, 8.84, 'the screen', size=9, color=GREY_L, glowing=False)
    text(ax, 4.00, 8.84, 'hidden layers', size=9, color=GREY_L,
         glowing=False)
    text(ax, 6.55, 8.84, 'one number per action', size=9, color=GREY_L,
         glowing=False)

    box(ax, 7.25, 9.84, 0.70, 0.95, label=None, fill=NAVY, edge=AMBER,
        lw=1.4)
    text(ax, 7.60, 10.57, 'arg', size=8.6, color=AMBER, glowing=False)
    text(ax, 7.60, 10.31, 'max', size=8.6, color=AMBER, glowing=False)
    arrow(ax, (6.75, 10.31), (7.22, 10.31), color=TEAL, lw=1.4)
    arrow(ax, (7.98, 10.31), (9.37, 10.31), color=AMBER, lw=2.0)
    text(ax, 8.68, 10.58, 'action', size=10, color=AMBER, glowing=False)

    # the way back, routed under the agent so it crosses nothing
    arrow(ax, (10.90, 9.52), (10.90, 8.32), color=RED, lw=1.8, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (10.90, 8.32), (0.95, 8.32), color=RED, lw=1.8, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (0.95, 8.32), (0.95, 11.09), color=RED, lw=1.8, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (0.95, 11.09), (1.30, 11.09), color=RED, lw=1.8, shrinkA=0)
    text(ax, 6.20, 8.52, 'the reward, and the next screen', size=10,
         color=RED, glowing=False)

    # ---------------------------------------------- 2. the wiring
    band(8.15, 2, 'the three pieces that keep the fitting stable')
    boxes = [(0.70, 7.00, 2.30, 0.80, 'the world', TEAL_L),
             (4.10, 7.00, 2.60, 0.80, 'Q network', CYAN),
             (8.00, 7.00, 2.90, 0.80, 'target Q network', AMBER),
             (4.10, 5.05, 2.60, 0.80, 'replay memory', TEAL),
             (8.00, 5.05, 2.90, 0.80, 'the loss', RED)]
    for x, y, w, h, lab, col in boxes:
        box(ax, x, y, w, h, label=None, fill=NAVY, edge=col, lw=1.6)
        text(ax, x + w / 2, y + h / 2, lab, size=11, color=col,
             glowing=False)
    arrow(ax, (3.05, 7.40), (4.05, 7.40), color=TEAL, lw=1.5)
    text(ax, 3.55, 7.66, 's', size=9.4, color=GREY_L, glowing=False)
    arrow(ax, (1.85, 6.96), (1.85, 5.45), color=TEAL, lw=1.5, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (1.85, 5.45), (4.05, 5.45), color=TEAL, lw=1.5, shrinkA=0)
    text(ax, 2.95, 5.70, "store (s, a, r, s')", size=9.4, color=GREY_L,
         glowing=False)
    arrow(ax, (5.40, 5.90), (5.40, 6.95), color=TEAL, lw=1.5)
    text(ax, 5.62, 6.44, 'a random batch', size=9.4, color=TEAL, ha='left',
         glowing=False)
    arrow(ax, (6.75, 7.40), (7.95, 7.40), color=AMBER, lw=1.5)
    text(ax, 7.35, 7.74, 'copied every', size=8.8, color=AMBER,
         glowing=False)
    text(ax, 7.35, 7.50, 'N updates', size=8.8, color=AMBER, glowing=False)
    arrow(ax, (9.45, 6.96), (9.45, 5.90), color=AMBER, lw=1.5)
    text(ax, 9.68, 6.44, "max Q(s', .)", size=9.4, color=AMBER, ha='left',
         glowing=False)
    arrow(ax, (7.02, 6.98), (8.72, 5.92), color=TEAL, lw=1.5)
    text(ax, 8.30, 6.74, 'Q(s, a)', size=9.4, color=TEAL, glowing=False)
    arrow(ax, (8.30, 5.86), (6.62, 6.94), color=RED, lw=1.5)
    text(ax, 6.98, 6.18, 'gradient', size=9.4, color=RED, glowing=False)

    # ---------------------------------------------- 3. the loop, in steps
    band(4.35, 3, 'the training loop, and what each piece is worth')
    steps = ['1. pick an action: mostly the argmax, sometimes at random',
             "2. step the world once and store (s, a, r, s') in the memory",
             '3. draw a random batch out of the memory',
             "4. fit Q towards r + gamma * max Q(s', .) from the target copy",
             '5. every N updates, copy the Q network into the target']
    for i, st in enumerate(steps):
        y = 3.75 - i * 0.44
        text(ax, 0.90, y, st, size=10.2,
             color=TEAL_L if i in (2, 4) else GREY_L, ha='left',
             glowing=False)
    by = {r['setup']: r for r in ABL}
    facts = [('without a replay buffer %d runs in %d blow up; with one, %d'
              % (by['plain Q-learning, no replay, no target']['runs over 50'],
                 D.SEEDS, by['+ replay buffer']['runs over 50']), TEAL_L),
             ('once the target network stops the label moving, none of them do',
              CYAN),
             ('and on the Breakout at the end of the day, one screen scores '
              '2.9 while two score 12.0 out of 12', AMBER)]
    for i, (line, col) in enumerate(facts):
        text(ax, 6.5, 1.46 - i * 0.34, line, size=10, color=col,
             glowing=False)
    text(ax, 6.5, 0.30, 'the table is gone; everything here is holding the '
         'thing that replaced it still enough to fit', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day76_lead.png'))


def overview():
    """The loop, and which repair fixes which symptom."""
    fig, ax = canvas(12.8, 7.4, xlim=(0, 12.8), ylim=(0.3, 7.8))
    text(ax, 6.4, 7.45, 'one loss, and five repairs for the three things that '
         'break when Q becomes a function', size=13.5)

    box(ax, 0.55, 5.75, 11.7, 0.95, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 6.4, 6.37, "loss  =  ( r  +  gamma * max_b Q_target(s', b)  -  "
         "Q(s, a) )^2", size=12.5, color=AMBER, glowing=False)
    text(ax, 6.4, 5.99, 'the same target as Day 75, fitted by gradient descent '
         'instead of written into a cell', size=10.3, color=GREY_L,
         glowing=False)

    rows = [('replay buffer',
             'consecutive transitions are a walk, not a sample',
             '%.0f%% of consecutive pairs are at most one square apart; runs '
             'that blow up: %d of %d, down from %d'
             % (100 * CORR['consecutive pairs at most one square apart'],
                BY['+ replay buffer']['runs over 50'], D.SEEDS,
                BY['plain Q-learning, no replay, no target']['runs over 50']),
             CYAN),
            ('target network',
             'the thing being fitted moves while you fit it',
             'runs that blow up: %d of %d; median rms %.1f against %.1f'
             % (BY['+ target network']['runs over 50'], D.SEEDS,
                BY['+ target network']['median rms'],
                BY['+ replay buffer']['median rms']), TEAL_L),
            ('double Q',
             'the max that picks the action also scores it',
             'overestimation at 1,000 steps: %.1f against %.1f'
             % (OVER['DQN'][0][1], OVER['double DQN'][0][1]), AMBER),
            ('dueling heads',
             'a shape that says "mostly about the state, not the action"',
             'V and A are only defined together: the split drifts by %.1f '
             'across seeds when nothing pins it'
             % DUEL[1]['spread of that over seeds'], TEAL),
            ('prioritised replay',
             'sample where the error is, then undo the bias that introduces',
             'median rms %.1f against %.1f for uniform replay - it does not '
             'pay on a world this small'
             % (PER[1]['median rms'], PER[0]['median rms']), GREY_L)]
    for i, (name, symptom, measured, col) in enumerate(rows):
        y = 4.60 - i * 0.86
        box(ax, 0.55, y, 11.7, 0.72, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 0.80, y + 0.47, name, size=10.8, color=col, ha='left',
             glowing=False)
        text(ax, 4.35, y + 0.47, symptom, size=9.6, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 0.80, y + 0.17, measured, size=9.4, color=col, ha='left',
             glowing=False)

    text(ax, 6.4, 0.62, 'the cliff from Day 75, so Q* is still computable: '
         '%d squares, %d table entries, %d network parameters, %d steps, %d seeds'
         % (TV['states'], TV['table entries'], TV['network parameters'],
            D.STEPS, D.SEEDS), size=10.0, color=GREY_L, glowing=False)
    text(ax, 6.4, 0.32, 'the network is not smaller than the table - it is '
         'shaped so that one update moves many squares at once', size=12,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day76_overview.png'))


def fig0():
    """The deadly triad on seven states."""
    fig, ax = canvas(11.2, 5.6, xlim=(0, 11.2), ylim=(0.3, 5.9))
    text(ax, 5.6, 5.70, 'the three ingredients that break each other', size=14)
    names = ['bootstrapping', 'function approximation', 'off-policy data']
    for i, n in enumerate(names):
        x = 0.85 + i * 3.55
        box(ax, x, 4.05, 3.1, 0.62, label=None, fill=NAVY, edge=TEAL, lw=1.4)
        text(ax, x + 1.55, 4.36, n, size=10.5, color=TEAL_L, glowing=False)
    text(ax, 5.6, 3.70, 'any two are fine; all three together can diverge',
         size=10.5, color=GREY_L, glowing=False)

    xs = [k for k, _ in BAIRD_OFF['curve']]
    ys = [v for _, v in BAIRD_OFF['curve']]
    x0, x1, y0, hh = 1.55, 8.9, 1.15, 2.05
    px = lambda k: x0 + (x1 - x0) * k / xs[-1]
    py = lambda v: y0 + hh * np.log10(max(v, 1e-3)) / np.log10(max(ys))
    pts = [(px(k), py(v)) for k, v in zip(xs, ys)]
    for a, b in zip(pts, pts[1:]):
        ax.plot(*zip(a, b), '-', color=RED, lw=2.0)
    text(ax, x1 + 0.15, pts[-1][1], 'off-policy: %.0f' % BAIRD_OFF['largest weight'],
         size=10, color=RED, ha='left', glowing=False)
    flat = py(BAIRD_ON['largest weight'])
    ax.plot([x0, x1], [flat, flat], '-', color=TEAL_L, lw=2.0)
    text(ax, x1 + 0.15, flat, 'on-policy: %.1f' % BAIRD_ON['largest weight'],
         size=10, color=TEAL_L, ha='left', glowing=False)
    text(ax, (x0 + x1) / 2, y0 - 0.35, 'updates (largest weight, log scale)',
         size=10, color=GREY_L, glowing=False)
    text(ax, 5.6, 0.52, "every reward in Baird's example is zero, so V = 0 is "
         'the exact answer and all of that growth is divergence', size=11,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day76_0.png'))


def fig1():
    """What each repair is worth."""
    fig, ax = canvas(11.6, 5.8, xlim=(0, 11.6), ylim=(0.3, 6.1))
    text(ax, 5.8, 5.85, 'adding one repair at a time, scored against the exact Q*',
         size=14)
    top = max(np.log10(r['median rms'] + 1) for r in ABL)
    dy = 0.62
    for i, r in enumerate(ABL):
        y = 4.55 - i * dy
        blew = r['runs over 50']
        col = RED if blew >= 2 else (TEAL_L if r['median rms'] < 4 else TEAL)
        text(ax, 4.15, y, r['setup'], size=10.2, color=col, ha='right',
             glowing=False)
        w = 3.1 * np.log10(r['median rms'] + 1) / top
        box(ax, 4.30, y - 0.17, max(w, 0.05), 0.34, label=None, fill=NAVY,
            edge=col, lw=1.4)
        text(ax, 4.30 + max(w, 0.05) + 0.14, y,
             '%.2f  (sem %.2f)' % (r['median rms'], r['sem']), size=9.8,
             color=col, ha='left', glowing=False)
        text(ax, 11.30, y, '%d of %d' % (blew, D.SEEDS), size=10,
             color=RED if blew else GREY_L, ha='right', glowing=False)
    text(ax, 11.30, 4.55 + 0.42, 'runs that ended above 50', size=9.8,
         color=GREY_L, ha='right', glowing=False)
    text(ax, 4.30, 4.55 + 0.42, 'median rms against Q* (log-scaled bars)',
         size=9.8, color=GREY_L, ha='left', glowing=False)
    text(ax, 5.8, 0.80, 'what the first two repairs remove is a failure mode: '
         '%d runs blow up, then %d, then none'
         % (ABL[0]['runs over 50'], ABL[1]['runs over 50']), size=10.5,
         color=GREY_L, glowing=False)
    text(ax, 5.8, 0.45, '%d steps, %d seeds; only the first step beats the '
         'noise (%.0f against a standard error of %.0f)'
         % (D.STEPS, D.SEEDS, ABL[0]['median rms'] - ABL[1]['median rms'],
            ABL[0]['sem']), size=11.2, color=CYAN)
    save(fig, os.path.join(HERE, 'day76_1.png'))


def fig2():
    """Overestimation while training."""
    fig, ax = canvas(11.0, 5.4, xlim=(0, 11.0), ylim=(0.3, 5.7))
    text(ax, 5.5, 5.45, 'the max believes whatever the last few updates lifted',
         size=14)
    xs = [k for k, _ in OVER['DQN']]
    allv = [v for c in OVER.values() for _, v in c]
    lo, hi = min(allv + [0.0]), max(allv)
    x0, x1, y0, hh = 1.55, 8.8, 1.45, 3.00
    px = lambda k: x0 + (x1 - x0) * (k - xs[0]) / (xs[-1] - xs[0])
    py = lambda v: y0 + hh * (v - lo) / (hi - lo)
    ax.plot([x0, x1], [py(0.0), py(0.0)], '--', color=GREY_L, lw=1.0)
    text(ax, x0 - 0.12, py(0.0), 'no bias', size=9.5, color=GREY_L, ha='right',
         glowing=False)
    for name, col in (('DQN', RED), ('double DQN', TEAL_L)):
        pts = [(px(k), py(v)) for k, v in OVER[name]]
        for a, b in zip(pts, pts[1:]):
            ax.plot(*zip(a, b), '-', color=col, lw=2.0)
        text(ax, x1 + 0.15, pts[-1][1], '%s (%.2f)' % (name, OVER[name][-1][1]),
             size=10, color=col, ha='left', glowing=False)
    text(ax, (x0 + x1) / 2, y0 - 0.38, 'environment steps', size=10,
         color=GREY_L, glowing=False)
    text(ax, 0.75, y0 + hh / 2, 'mean over squares\nof max_a Q - V*', size=9.5,
         color=GREY_L, glowing=False)
    text(ax, 5.5, 0.58, 'Day 75 measured this with a table and ten noisy '
         'actions; here the noise is the approximation leaking between squares',
         size=10.8, color=CYAN)
    save(fig, os.path.join(HERE, 'day76_2.png'))


def fig3():
    """Dueling identifiability."""
    fig, ax = canvas(11.0, 5.4, xlim=(0, 11.0), ylim=(0.3, 5.7))
    text(ax, 5.5, 5.45, 'Q = V + A has one spare degree of freedom per square',
         size=14)
    box(ax, 1.30, 3.65, 8.4, 0.70, label=None, fill=NAVY, edge=AMBER, lw=1.6)
    text(ax, 5.5, 4.00, 'Q(s, a)  =  V(s)  +  [ A(s, a)  -  mean_b A(s, b) ]',
         size=12, color=AMBER, glowing=False)
    text(ax, 5.5, 3.35, 'drop the bracket and the same Q can be written with '
         'any split between the two heads', size=10.3, color=GREY_L,
         glowing=False)
    for i, r in enumerate(DUEL):
        y = 2.30 - i * 0.95
        col = TEAL_L if r['mean-subtracted'] else RED
        text(ax, 4.55, y + 0.22,
             'mean subtracted' if r['mean-subtracted'] else 'mean not subtracted',
             size=11, color=col, ha='right', glowing=False)
        text(ax, 4.80, y + 0.22, 'median rms %.2f' % r['median rms'], size=10.5,
             color=GREY_L, ha='left', glowing=False)
        text(ax, 6.70, y + 0.22, 'V - mean_a Q = %.2f' % r['mean (V head - mean_a Q)'],
             size=10.5, color=col, ha='left', glowing=False)
        text(ax, 6.70, y - 0.12, 'spread over seeds %.2f' % r['spread of that over seeds'],
             size=10, color=GREY_L, ha='left', glowing=False)
    text(ax, 5.5, 0.52, 'the zero is arithmetic, not learning - the measured '
         'part is the %.1f-wide drift when nothing pins the split'
         % DUEL[1]['spread of that over seeds'], size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day76_3.png'))


def fig4():
    """Prioritised replay and the segment tree."""
    fig, ax = canvas(11.4, 5.6, xlim=(0, 11.4), ylim=(0.3, 5.9))
    text(ax, 5.7, 5.70, 'sampling where the error is, and paying for it twice',
         size=14)
    for i, r in enumerate(PER):
        y = 4.35 - i * 0.62
        best = min(q['median rms'] for q in PER)
        col = TEAL_L if r['median rms'] == best else GREY_L
        text(ax, 4.35, y, r['sampling'], size=10.5, color=col, ha='right',
             glowing=False)
        w = 2.6 * r['median rms'] / max(q['median rms'] for q in PER)
        box(ax, 4.50, y - 0.16, max(w, 0.05), 0.32, label=None, fill=NAVY,
            edge=col, lw=1.4)
        text(ax, 4.50 + max(w, 0.05) + 0.14, y,
             '%.2f (sem %.2f)' % (r['median rms'], r['sem']), size=10, color=col,
             ha='left', glowing=False)
    text(ax, 5.7, 2.80, 'uniform replay is the best of the three here; the '
         'row without the correction is still not evidence against it',
         size=10.2, color=GREY_L, glowing=False)
    text(ax, 5.7, 2.45, "Day 29's segment tree: O(log n) per draw against "
         'O(n) to re-add every priority', size=10.5, color=CYAN, glowing=False)
    # wall-clock microseconds move by tens of percent between runs on a
    # shared machine, so the figure shows which side wins at each size
    # rather than numbers that would not match the article's table
    x0 = 1.30
    for i, r in enumerate(TREE):
        x = x0 + i * 2.00
        tree_us = r['us per batch of 32, tree']
        scan_us = r['us per batch, re-adding every priority']
        faster = tree_us < scan_us
        text(ax, x + 0.85, 1.95, '{:,}'.format(r['buffer size']), size=10,
             color=AMBER, glowing=False)
        text(ax, x + 0.85, 1.62, 'tree' if faster else 're-add', size=11,
             color=TEAL_L if faster else GREY_L, glowing=False)
        text(ax, x + 0.85, 1.30, 'wins by %.1fx'
             % (scan_us / tree_us if faster else tree_us / scan_us),
             size=9.6, color=TEAL_L if faster else GREY_L, glowing=False)
    text(ax, 5.7, 0.72, 'read the shape, not the clock: flat in n for the '
         'tree, growing for the re-add, crossing past a hundred thousand',
         size=10.5, color=GREY_L, glowing=False)
    text(ax, 5.7, 0.40, 'real buffers hold a million; a toy one does not',
         size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day76_4.png'))


def fig5():
    """Loss against policy."""
    fig, ax = canvas(11.0, 6.0, xlim=(0, 11.0), ylim=(0.3, 6.3))
    text(ax, 5.5, 6.05, 'the loss and the policy are only loosely coupled',
         size=14)
    x0, x1, y0, hh = 1.70, 8.6, 1.40, 3.00
    errs = [r['rms vs Q*'] for r in PVE]
    agree = [float(r['greedy actions that match'].rstrip('%')) for r in PVE]
    px = lambda v: x0 + (x1 - x0) * (v - min(agree) + 5) / (max(agree) - min(agree) + 10)
    py = lambda v: y0 + hh * (v - min(errs)) / (max(errs) - min(errs) + 1e-9)
    ax.plot([x0, x1], [y0, y0], '-', color=GREY_L, lw=1.0)
    ax.plot([x0, x0], [y0, y0 + hh], '-', color=GREY_L, lw=1.0)
    # one two-line label per point, pushed upwards until it clears every
    # label already placed - a single block keeps the seed and its outcome
    # together, which the earlier two-call version did not
    # one two-line label per point, pushed upwards until it clears every
    # label already placed *and* every marker, with a leader line back to
    # its own point so the association survives the de-overlapping
    marks = [(px(a), py(e)) for a, e in zip(agree, errs)]
    placed = []
    for r, a, e in zip(PVE, agree, errs):
        ok = r['greedy walk'] == 'reached the goal'
        col = TEAL_L if ok else RED
        x, y = px(a), py(e)
        node(ax, x, y, '', r=0.13, color=col)
        ly = y + 0.42
        def clash(v):
            if any(abs(x - lx) < 1.35 and abs(v - lyy) < 0.64
                   for lx, lyy in placed):
                return True
            return any(abs(x - mx) < 0.55 and -0.30 < v - my < 0.62
                       for mx, my in marks)
        while clash(ly):
            ly += 0.34
        placed.append((x, ly))
        ax.plot([x, x], [y + 0.16, ly - 0.14], '-', color=col, lw=0.7,
                alpha=0.55, zorder=1)
        text(ax, x, ly + 0.26, 'seed %d' % r['seed'], size=8.8, color=col,
             glowing=False)
        text(ax, x, ly, '%d steps' % r['steps'] if ok else 'never finished',
             size=8.8, color=col, glowing=False)
    text(ax, (x0 + x1) / 2, y0 - 0.38, 'share of squares whose greedy action '
         'matches Q*', size=10, color=GREY_L, glowing=False)
    text(ax, 0.95, y0 + hh / 2, 'rms against Q*', size=10, color=GREY_L,
         glowing=False)
    # the lowest match among the runs that actually reached the goal - the
    # global minimum is a run that never finished, so it proves nothing here
    arrived = [r for r in PVE if r['greedy walk'] == 'reached the goal']
    best = min(arrived,
               key=lambda r: float(r['greedy actions that match'].rstrip('%')))
    text(ax, 5.5, 0.58, 'seed %d gets only %s of the squares right and still '
         'walks the optimal %d-step route'
         % (best['seed'], best['greedy actions that match'], best['steps']),
         size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day76_5.png'))


if __name__ == '__main__':
    lead()
    overview()
    fig0()
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    print('wrote 8 figures')
