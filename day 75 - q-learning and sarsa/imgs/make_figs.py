"""Figures for Day 75 - every number comes from importing control.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import control as C                    # noqa: E402

WORLD = C.cliff_world()
Q_TABLE = C.train(WORLD, 'q', 500, 0.5, 0.1, seed=1)[0]
S_TABLE = C.train(WORLD, 'sarsa', 500, 0.5, 0.1, seed=1)[0]
CLIFF = C.cliff_study(runs=30)
EPS = C.eps_study(runs=12)
DEPLOY = C.deploy_study(runs=30)
STUCK = C.stuck_study()
BIAS = C.bias_study()
BIAS_CURVES = C.bias_curves()
CURVES = C.learning_curves(runs=30)
GRID = C.grid_study()

CELL = 0.46


def cliff_grid(ax, x0, y0, q, cell=CELL, path=True, mark=None):
    """The 4x12 cliff with a greedy policy drawn on it."""
    pol = C.greedy_policy(q)
    walked = set(C.path_of(WORLD, q)) if path else set()
    for r in range(C.CLIFF_ROWS):
        for c in range(C.CLIFF_COLS):
            s = r * C.CLIFF_COLS + c
            x, y = x0 + c * cell, y0 + (C.CLIFF_ROWS - 1 - r) * cell
            if s in WORLD.cliff:
                box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=RED, lw=1.2)
                continue
            if s == WORLD.goal:
                box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=CYAN, lw=1.6)
                text(ax, x + cell / 2, y + cell / 2, 'G', size=9, color=CYAN,
                     glowing=False)
                continue
            hot = mark is not None and s == mark
            box(ax, x, y, cell, cell, label=None, fill=NAVY,
                edge=AMBER if hot else (TEAL_L if s in walked else GREY),
                lw=1.8 if hot else (1.4 if s in walked else 0.8))
            text(ax, x + cell / 2, y + cell / 2, C.ARROWS[pol[s]], size=9,
                 color=AMBER if hot else (TEAL_L if s in walked else GREY_L),
                 glowing=False)
    return x0 + C.CLIFF_COLS * cell


def algorithm():
    """The lead figure: the backup diagram for each rule, then the three
    lines both of them are made of."""
    fig, ax = canvas(13.0, 12.2, xlim=(0, 13.0), ylim=(0.15, 12.55))
    text(ax, 6.5, 12.45, 'the same three lines twice - the only disagreement '
         'is which next action the target believes in', size=14.5)

    def band(y, n, label):
        text(ax, 0.42, y, '%d' % n, size=13, color=AMBER, ha='left')
        text(ax, 0.95, y, label, size=12, color=AMBER, ha='left',
             glowing=False)

    # ================================================= 1. backup diagrams
    band(11.95, 1, 'the backup diagram: where the target comes from')

    def spine(cx, col):
        """s_t -> a_t -> r -> s_t+1, the part both rules share."""
        ys = [11.00, 10.05, 8.85]
        node(ax, cx, ys[0], '', r=0.22, fill='none', edge=col, lw=1.8)
        node(ax, cx, ys[1], '', r=0.22, fill=col, edge=col, lw=1.8)
        node(ax, cx, ys[2], '', r=0.22, fill='none', edge=col, lw=1.8)
        arrow(ax, (cx, ys[0] - 0.22), (cx, ys[1] + 0.22), color=col, lw=1.6,
              shrinkA=0, shrinkB=0)
        arrow(ax, (cx, ys[1] - 0.22), (cx, ys[2] + 0.22), color=col, lw=1.6,
              shrinkA=0, shrinkB=0)
        text(ax, cx - 0.42, (ys[0] + ys[1]) / 2, 's_t', size=10.5, color=col,
             ha='right', glowing=False)
        text(ax, cx - 0.42, ys[1], 'a_t', size=10.5, color=col, ha='right',
             glowing=False)
        text(ax, cx + 0.38, ys[1], 'Q(s_t, a_t)', size=10.5, color=col,
             ha='left', glowing=False)
        text(ax, cx - 0.42, (ys[1] + ys[2]) / 2, 'r_(t+1)', size=10.5,
             color=AMBER, ha='right', glowing=False)
        text(ax, cx - 0.42, ys[2], "s_(t+1)", size=10.5, color=col,
             ha='right', glowing=False)
        return ys

    # ---- SARSA: one sampled next action
    cx = 3.00
    ys = spine(cx, CYAN)
    node(ax, cx, 7.85, '', r=0.22, fill=CYAN, edge=CYAN, lw=1.8)
    arrow(ax, (cx, ys[2] - 0.22), (cx, 7.85 + 0.22), color=CYAN, lw=1.6,
          shrinkA=0, shrinkB=0)
    text(ax, cx - 0.42, 7.85, 'a_(t+1)', size=10.5, color=CYAN, ha='right',
         glowing=False)
    text(ax, cx + 0.38, 7.85, 'Q(s_(t+1), a_(t+1))', size=10.5, color=CYAN,
         ha='left', glowing=False)
    arrow(ax, (cx + 2.75, 8.05), (cx + 2.75, 9.95), color=AMBER, lw=1.8)
    text(ax, cx + 2.90, 9.00, 'backed up\ninto Q(s_t, a_t)', size=9.6,
         color=AMBER, ha='left', glowing=False)
    text(ax, cx, 11.50, 'SARSA', size=12.5, color=CYAN, glowing=False)
    text(ax, cx + 0.45, 7.30, 'one filled dot: the action the agent is really '
         'about to take,', size=9.8, color=GREY_L, glowing=False)
    text(ax, cx + 0.45, 6.98, 'exploration and all - so this prices the '
         'policy being followed', size=9.8, color=CYAN, glowing=False)

    # ---- Q-learning: every next action, then the largest
    cx = 9.40
    ys = spine(cx, TEAL_L)
    for dx in (-0.85, 0.0, 0.85):
        node(ax, cx + dx, 7.85, '', r=0.22, fill=TEAL_L, edge=TEAL_L, lw=1.8)
        arrow(ax, (cx, ys[2] - 0.22), (cx + dx, 7.85 + 0.22), color=TEAL_L,
              lw=1.6, shrinkA=0, shrinkB=2)
    text(ax, cx + 1.25, 7.85, 'max_a  Q(s_(t+1), a)', size=10.5,
         color=TEAL_L, ha='left', glowing=False)
    arrow(ax, (cx - 1.70, 8.25), (cx - 1.70, 9.95), color=AMBER, lw=1.8)
    text(ax, cx, 11.50, 'Q-learning', size=12.5, color=TEAL_L, glowing=False)
    text(ax, cx - 1.15, 7.30, 'every dot in the row is read and none of them '
         'is taken:', size=9.8, color=GREY_L, ha='left', glowing=False)
    text(ax, cx - 1.15, 6.98, 'the largest goes into the target, so this '
         'prices the greedy policy', size=9.8, color=TEAL_L, ha='left',
         glowing=False)

    # ================================================= 2. the three lines
    band(6.40, 2, 'the three lines, written out')
    heads = [(6.00, 'SARSA', CYAN), (10.50, 'Q-learning', TEAL_L)]
    for x, name, col in heads:
        text(ax, x, 5.98, name, size=11.5, color=col, glowing=False)
    rows = [('1. the TD target',
             'what you now think this move was worth',
             'y_t  =  r_(t+1)  +  gamma * Q(s_(t+1), a_(t+1))',
             'y_t  =  r_(t+1)  +  gamma * max_a Q(s_(t+1), a)'),
            ('2. the TD error',
             'how far the old number was from that',
             'delta_t  =  y_t  -  Q(s_t, a_t)',
             'delta_t  =  y_t  -  Q(s_t, a_t)'),
            ('3. the update',
             'step that fraction of the way across',
             'Q(s_t, a_t)  <-  Q(s_t, a_t)  +  alpha * delta_t',
             'Q(s_t, a_t)  <-  Q(s_t, a_t)  +  alpha * delta_t')]
    for i, (name, gloss, left, right) in enumerate(rows):
        y = 5.40 - i * 0.84
        text(ax, 0.60, y + 0.17, name, size=10.5, color=AMBER, ha='left',
             glowing=False)
        text(ax, 0.60, y - 0.15, gloss, size=9.4, color=GREY_L, ha='left',
             glowing=False)
        for x0, w, formula, col in ((3.85, 4.30, left, CYAN),
                                    (8.35, 4.30, right, TEAL_L)):
            box(ax, x0, y - 0.28, w, 0.60, label=None, fill=NAVY, edge=col,
                lw=1.4)
            text(ax, x0 + w / 2, y + 0.02, formula, size=9.2, color=col,
                 glowing=False)
    text(ax, 6.5, 2.90, 'the sign is a plus: delta already points from the '
         'number you have towards the number you want, so adding alpha * '
         'delta moves you part of the way there', size=10.2, color=GREY_L,
         glowing=False)
    text(ax, 6.5, 2.56, 'and when s_(t+1) is terminal the whole gamma term '
         'is dropped - there is no future to discount, whatever the table '
         'still holds for that row', size=10.2, color=GREY_L, glowing=False)

    # ================================================= 3. what it buys
    band(2.00, 3, 'what that one difference costs on the cliff')
    by = {r['rule']: r for r in CLIFF}
    cols = [('SARSA', 'sarsa', CYAN), ('Q-learning', 'q', TEAL_L),
            ('expected SARSA', 'expected', AMBER)]
    for i, (name, key, col) in enumerate(cols):
        r = by[key]
        x = 1.10 + i * 4.00
        box(ax, x, 0.80, 3.70, 0.90, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, x + 0.20, 1.44, name, size=10.8, color=col, ha='left',
             glowing=False)
        text(ax, x + 0.20, 1.14, 'while learning %s, greedy %s steps'
             % (r['online return while learning'], r['their steps']),
             size=9.4, color=GREY_L, ha='left', glowing=False)
        text(ax, x + 0.20, 0.92, 'greedy reaches the goal in %s runs'
             % r['greedy runs that reach the goal'], size=9.4, color=col,
             ha='left', glowing=False)
    text(ax, 6.5, 0.42, 'the safest route while you are still falling off and '
         'the shortest route once you have stopped are two different '
         'questions', size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day75_algorithm.png'))


def overview():
    """One update rule, and the only question is where the next value comes from."""
    fig, ax = canvas(12.6, 7.2, xlim=(0, 12.6), ylim=(0.3, 7.6))
    text(ax, 6.3, 7.25, 'one update rule; the only question is which next '
         'action it believes in', size=14)

    box(ax, 0.55, 5.60, 11.5, 0.95, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 6.3, 6.22, 'Q(s, a)   <-   Q(s, a)   +   alpha * (   r  +  gamma '
         '* [ ? ]   -   Q(s, a) )', size=12.5, color=AMBER, glowing=False)
    text(ax, 6.3, 5.84, 'the table is Q, not V, because without a model an '
         'argmax over a row is the only way to act', size=10.3, color=GREY_L,
         glowing=False)

    q_row = [r for r in CLIFF if r['rule'] == 'q'][0]
    s_row = [r for r in CLIFF if r['rule'] == 'sarsa'][0]
    e_row = [r for r in CLIFF if r['rule'] == 'expected'][0]
    ways = [('SARSA', "[ ? ] = Q(s', a')      the action actually taken next",
             'on-policy: prices the exploring policy. Online %s, and the greedy '
             'readout reaches the goal in %s runs'
             % (s_row['online return while learning'],
                s_row['greedy runs that reach the goal']), CYAN),
            ('Q-learning', "[ ? ] = max_b Q(s', b)   the best action available",
             'off-policy: prices the greedy policy while behaving otherwise. '
             'Online %s, greedy path %s steps'
             % (q_row['online return while learning'], q_row['their steps']),
             TEAL_L),
            ('expected SARSA', "[ ? ] = E_pi[ Q(s', .) ]   the average under the policy",
             'the same target with the sampling noise removed. Online %s, greedy '
             'path %s steps' % (e_row['online return while learning'],
                                e_row['their steps']), AMBER)]
    for i, (name, form, measured, col) in enumerate(ways):
        y = 3.80 - i * 1.02
        box(ax, 0.55, y, 11.5, 0.86, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 0.80, y + 0.57, name, size=11.5, color=col, ha='left',
             glowing=False)
        text(ax, 3.95, y + 0.57, form, size=10, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 0.80, y + 0.22, measured, size=9.8, color=col, ha='left',
             glowing=False)

    text(ax, 6.3, 0.62, 'cliff walking, 500 episodes, eps = 0.1: the same '
         'experience, three different things to call "the value of this move"',
         size=10.6, color=GREY_L, glowing=False)
    text(ax, 6.3, 0.32, 'on-policy prices what you do; off-policy prices what '
         'you would do', size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day75_overview.png'))


def fig0():
    """The cliff itself, and the two routes."""
    fig, ax = canvas(11.6, 5.8, xlim=(0, 11.6), ylim=(0.3, 6.1))
    text(ax, 5.8, 5.85, 'the same world, two different ideas of a good route',
         size=14)
    q_row = [r for r in CLIFF if r['rule'] == 'q'][0]
    s_row = [r for r in CLIFF if r['rule'] == 'sarsa'][0]
    for i, (q, name, col, row) in enumerate([
            (Q_TABLE, 'Q-learning', TEAL_L, q_row),
            (S_TABLE, 'SARSA', CYAN, s_row)]):
        y0 = 3.30 - i * 2.20
        cliff_grid(ax, 1.55, y0, q)
        text(ax, 1.35, y0 + 2 * CELL - 0.05, name, size=11.5, color=col,
             ha='right', glowing=False)
        text(ax, 7.45, y0 + 2 * CELL + 0.20,
             'greedy path: %s steps' % row['their steps'], size=10,
             color=col, ha='left', glowing=False)
        text(ax, 7.45, y0 + 2 * CELL - 0.15,
             'while learning: %s per episode' % row['online return while learning'],
             size=10, color=GREY_L, ha='left', glowing=False)
        text(ax, 7.45, y0 + 2 * CELL - 0.50,
             'greedy readout works in %s runs' % row['greedy runs that reach the goal'],
             size=10, color=GREY_L, ha='left', glowing=False)
    text(ax, 5.8, 0.95, 'red = the cliff (-100 and back to the start); '
         'highlighted arrows = the route a greedy run takes', size=10.3,
         color=GREY_L, glowing=False)
    text(ax, 5.8, 0.52, 'SARSA is not being timid for its own sake: while eps '
         'is on, the edge really is more expensive', size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day75_0.png'))


def fig1():
    """Online return while learning."""
    fig, ax = canvas(11.0, 5.4, xlim=(0, 11.0), ylim=(0.3, 5.7))
    text(ax, 5.5, 5.35, 'what it collects while it is still learning', size=14)
    x0, x1, y0, hh = 1.75, 8.4, 1.30, 3.20
    # the first few episodes run to several hundred; the chart is about the
    # steady state, so it is clipped and the clipping is stated on the figure
    lo, floor = -100.0, min(v for c in CURVES.values() for _, v in c)
    hi = max(v for c in CURVES.values() for _, v in c)
    xs = [k for k, _ in list(CURVES.values())[0]]
    px = lambda k: x0 + (x1 - x0) * (k - xs[0]) / (xs[-1] - xs[0])
    py = lambda v: y0 + hh * (max(v, lo) - lo) / (hi - lo)
    ax.plot([x0, x1], [y0, y0], '-', color=GREY_L, lw=1.0)
    ax.plot([x0, x0], [y0, y0 + hh], '-', color=GREY_L, lw=1.0)
    cols = {'sarsa': CYAN, 'q': TEAL_L}
    shown = {'sarsa': 'SARSA', 'q': 'Q-learning'}
    for name, curve in CURVES.items():
        pts = [(px(k), py(v)) for k, v in curve]
        for a, b in zip(pts, pts[1:]):
            ax.plot(*zip(a, b), '-', color=cols[name], lw=1.8)
        last = [r for r in CLIFF if r['rule'] == name][0]
        text(ax, x1 + 0.15, pts[-1][1],
             '%s (last 100 episodes: %s)'
             % (shown[name], last['online return while learning']), size=10,
             color=cols[name], ha='left', glowing=False)
    text(ax, x0 - 0.15, y0 + hh, '%.0f' % hi, size=9.5, color=GREY_L,
         ha='right', glowing=False)
    text(ax, x0 - 0.15, y0, '%.0f and below' % lo, size=9.5, color=GREY_L,
         ha='right', glowing=False)
    text(ax, (x0 + x1) / 2, y0 - 0.38, 'episode (smoothed over 10 and averaged '
         'over 30 runs; the first episodes average %.0f and are clipped)' % floor,
         size=10, color=GREY_L, glowing=False)
    text(ax, 0.55, y0 + hh / 2, 'return', size=10, color=GREY_L, glowing=False)
    text(ax, 5.5, 0.58, 'the algorithm with the better final policy is the one '
         'collecting less along the way', size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day75_1.png'))


def fig2():
    """Deploying greedy what was learned on-policy."""
    fig, ax = canvas(11.2, 5.6, xlim=(0, 11.2), ylim=(0.3, 5.9))
    text(ax, 5.6, 5.65, 'turning the exploration off is a change of policy',
         size=14)
    rows = DEPLOY
    dy = 0.52
    text(ax, 2.95, 4.80, 'trained with eps = 0.1, deployed with', size=10.5,
         color=GREY_L, ha='right', glowing=False)
    text(ax, 7.30, 4.80, 'runs that reach the goal', size=10.5, color=GREY_L,
         ha='right', glowing=False)
    text(ax, 9.90, 4.80, 'steps when they do', size=10.5, color=GREY_L,
         ha='right', glowing=False)
    for i, r in enumerate(rows):
        y = 4.35 - i * dy
        ok = r['runs that reach the goal'].startswith(
            r['runs that reach the goal'].split(' of ')[1])
        col = TEAL_L if ok else RED
        name = 'Q-learning' if r['rule'] == 'q' else 'SARSA'
        text(ax, 2.95, y, '%s,  eps %.2f' % (name, r['deployed with eps']),
             size=10.5, color=col, ha='right', glowing=False)
        n, total = [int(x) for x in r['runs that reach the goal'].split(' of ')]
        w = 2.2 * n / total
        box(ax, 3.15, y - 0.15, w, 0.30, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 7.30, y, r['runs that reach the goal'], size=10.5, color=col,
             ha='right', glowing=False)
        text(ax, 9.90, y, str(r['steps when they do']), size=10.5,
             color=GREY_L, ha='right', glowing=False)
    ex = STUCK['example']
    text(ax, 5.6, 1.15, 'the %d SARSA runs that fail at eps = 0 all get stuck '
         'on one square whose best action walks into the edge'
         % STUCK['failures'], size=10.5, color=GREY_L, glowing=False)
    text(ax, 5.6, 0.75, 'seed %d, stuck at %s, Q row %s'
         % (ex['seed'], tuple(ex['stuck']), ex['q_row']), size=10,
         color=AMBER, glowing=False)
    text(ax, 5.6, 0.40, 'SARSA never evaluated the greedy policy - it '
         'evaluated the one that keeps exploring', size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day75_2.png'))


def fig3():
    """Maximisation bias."""
    fig, ax = canvas(11.0, 5.6, xlim=(0, 11.0), ylim=(0.3, 5.9))
    text(ax, 5.5, 5.65, 'the maximum of noisy estimates is not the estimate of '
         'the maximum', size=13.5)
    x0, x1, y0, hh = 1.45, 9.4, 1.55, 3.00
    xs = [k for k, _ in BIAS_CURVES['Q-learning']]
    px = lambda k: x0 + (x1 - x0) * (k - xs[0]) / (xs[-1] - xs[0])
    py = lambda v: y0 + hh * v
    ax.plot([x0, x1], [y0, y0], '-', color=GREY_L, lw=1.0)
    ax.plot([x0, x0], [y0, y0 + hh], '-', color=GREY_L, lw=1.0)
    floor = BIAS[2]['left@300']
    ax.plot([x0, x1], [py(floor), py(floor)], '--', color=AMBER, lw=1.2)
    text(ax, x1 + 0.12, py(floor), 'eps-greedy floor %.0f%%' % (100 * floor),
         size=9.5, color=AMBER, ha='left', glowing=False)
    tips = []
    for name, col in (('Q-learning', RED), ('double Q-learning', TEAL_L)):
        pts = [(px(k), py(v)) for k, v in BIAS_CURVES[name]]
        for a, b in zip(pts, pts[1:]):
            ax.plot(*zip(a, b), '-', color=col, lw=1.8)
        # label where the two curves are furthest apart, not where they meet
        if col == RED:
            i = max(range(len(pts)), key=lambda k: pts[k][1])
            tips.append((pts[i][0] + 0.25, pts[i][1] - 0.05, name, col))
        else:
            i = 8
            tips.append((pts[i][0] + 0.25, pts[i][1] + 0.18, name, col))
    for x, y, name, col in tips:
        text(ax, x, y, name, size=9.8, color=col, ha='left', glowing=False)
    text(ax, x0 - 0.15, y0 + hh, '100%', size=9.5, color=GREY_L, ha='right',
         glowing=False)
    text(ax, x0 - 0.15, y0, '0', size=9.5, color=GREY_L, ha='right',
         glowing=False)
    text(ax, (x0 + x1) / 2, y0 - 0.38, 'episode', size=10, color=GREY_L,
         glowing=False)
    text(ax, 0.60, y0 + hh / 2, 'share taking\nthe wrong action', size=9.5,
         color=GREY_L, glowing=False)
    text(ax, 5.5, 0.92, 'from A: "right" ends the episode with 0, "left" leads '
         'to ten actions each paying N(-0.1, 1) - so left is worth %.1f'
         % BIAS[0]['true value'], size=10.3, color=GREY_L, glowing=False)
    text(ax, 5.5, 0.52, 'at episode 10, %.0f%% of Q-learning runs take the wrong '
         'action against %.0f%% of double Q-learning runs'
         % (100 * BIAS[0]['left@10'], 100 * BIAS[1]['left@10']), size=11.5,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day75_3.png'))


def fig4():
    """Back to Day 73's grid."""
    fig, ax = canvas(11.0, 5.4, xlim=(0, 11.0), ylim=(0.3, 5.7))
    text(ax, 5.5, 5.35, "acting your way back to an answer Day 73 solved for",
         size=14)
    base, h = 1.70, 2.70
    for i, r in enumerate(GRID):
        x = 1.15 + i * 2.35
        share = float(r['1 / n^0.7: policy'].rstrip('%')) / 100
        hb = h * share
        box(ax, x, base, 1.55, hb, label=None, fill=NAVY,
            edge=TEAL_L if share > 0.9 else TEAL, lw=1.6)
        text(ax, x + 0.78, base + hb + 0.22, r['1 / n^0.7: policy'], size=10.5,
             color=TEAL_L, glowing=False)
        text(ax, x + 0.78, base - 0.32, '%s episodes' % r['episodes'], size=10,
             color=AMBER, glowing=False)
        text(ax, x + 0.78, base - 0.64, 'worst V error %.3f'
             % r['1 / n^0.7: worst V error'], size=9.5, color=GREY_L,
             glowing=False)
    text(ax, 5.5, 4.85, 'share of squares where the learned greedy action is '
         "Day 73's optimal action (step size 1/n^0.7)", size=10.5, color=GREY_L,
         glowing=False)
    text(ax, 5.5, 0.62, 'Day 73 got this in 46 value-iteration sweeps with the '
         'rules in hand; here it is rebuilt from episodes', size=11.5,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day75_4.png'))


if __name__ == '__main__':
    algorithm()
    overview()
    fig0()
    fig1()
    fig2()
    fig3()
    fig4()
    print('wrote 7 figures')
