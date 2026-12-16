"""Figures for Day 73 - every number comes from importing mdp.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import mdp as M                        # noqa: E402

CONV = M.convergence_study()
METHODS = M.method_study()
COSTS = M.cost_study()
GAMMAS = M.gamma_study()
DAWDLE = M.dawdle_study()
V_STAR = CONV['V']
PI_STAR = M.greedy(V_STAR)
OUT = M.outcomes(PI_STAR)

CELL = 0.86
# where the world comes from - it is not invented here
CREDIT = ("Russell & Norvig's 4x3 world (AIMA figure 17.1); the step cost "
          "here is charged on the square you land on, so every value sits "
          "0.04 above the book's")


def grid(ax, x0, y0, pi=None, V=None, cell=CELL, fs=11):
    """The 3x4 world, optionally with arrows or values in it."""
    for r in range(M.ROWS):
        for c in range(M.COLS):
            s = (r, c)
            x, y = x0 + c * cell, y0 + (M.ROWS - 1 - r) * cell
            if s in M.WALLS:
                box(ax, x, y, cell, cell, label=None, fill=GREY, edge=GREY_L,
                    lw=1.0)
                continue
            edge = CYAN if s == M.GOAL else (RED if s == M.TRAP else TEAL)
            box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=edge,
                lw=1.8 if s in M.TERMINAL else 1.0)
            if s == M.GOAL or s == M.TRAP:
                text(ax, x + cell / 2, y + cell / 2,
                     '+1' if s == M.GOAL else '-1', size=fs,
                     color=edge, glowing=False)
            elif pi is not None:
                text(ax, x + cell / 2, y + cell / 2,
                     M.ARROWS[pi[M.SID[s]]], size=fs + 2, color=AMBER,
                     glowing=False)
            elif V is not None:
                text(ax, x + cell / 2, y + cell / 2, '%.2f' % V[M.SID[s]],
                     size=fs - 2, color=GREY_L, glowing=False)
    return x0 + M.COLS * cell


def intro():
    """The high-level picture: the three different things an agent can keep
    about a world, and which of them today hands you."""
    fig, ax = canvas(13.0, 7.6, xlim=(0, 13.0), ylim=(0.20, 7.70))
    text(ax, 6.5, 7.58, 'the same world written three ways, and which one you '
         'are handed', size=14)
    text(ax, 6.5, 7.14, 'the agent-world loop itself was Day 71; what is new '
         'here is that the observation is the whole state, with nothing '
         'hidden -', size=10.4, color=GREY_L, glowing=False)
    text(ax, 6.5, 6.82, 'which is what makes the loop a Markov decision '
         'process: this square and this action are enough to say what happens '
         'next, and the route here adds nothing', size=10.4, color=TEAL_L,
         glowing=False)
    text(ax, 6.5, 6.54, "%s" % CREDIT, size=9.4, color=GREY_L, glowing=False)

    def band(y, n, label):
        text(ax, 0.42, y, '%d' % n, size=13, color=AMBER, ha='left')
        text(ax, 0.95, y, label, size=12, color=AMBER, ha='left',
             glowing=False)

    # ================================================= 1. policy/value/model
    band(6.30, 1, 'three different things an agent can keep about the same '
         'world')
    cell = 0.62
    xs = [0.95, 4.05, 7.15, 10.25]
    gy = 3.30
    panels = [('(a) the world itself', 'walls, one trap, one goal',
               None, None, GREY_L,
               '%d squares, one wall, two terminals' % len(M.S)),
              ('(b) a policy', 'one action per square, nothing else',
               PI_STAR, None, AMBER,
               'the optimal one, %.1f steps on average' % OUT['steps']),
              ('(c) a value function', 'one number per square',
               None, V_STAR, CYAN,
               'V*(start) = %.4f' % V_STAR[M.SID[M.START]]),
              ('(d) a model', "P(s'|s, a) and R, written down",
               None, None, TEAL_L,
               '%d%% / %d%% / %d%%, and %.2f a step'
               % (round(100 * (1 - M.SLIP)), round(50 * M.SLIP),
                  round(50 * M.SLIP), M.STEP_COST))]
    for (title, gloss, pi, V, col, caption), x in zip(panels, xs):
        text(ax, x, 5.85, title, size=11, color=col, ha='left', glowing=False)
        text(ax, x, 5.57, gloss, size=9.2, color=GREY_L, ha='left',
             glowing=False)
        grid(ax, x, gy, pi=pi, V=V, cell=cell, fs=9)
        text(ax, x + 2 * cell, gy - 0.30, caption, size=9, color=col,
             glowing=False)
    # the model panel shows what P actually predicts, as arrows
    mx = xs[3]
    src = M.START
    sx = mx + src[1] * cell + cell / 2
    sy = gy + (M.ROWS - 1 - src[0]) * cell + cell / 2
    for (nxt, prob) in M.transition(src, 0):
        if nxt == src:
            continue
        nx = mx + nxt[1] * cell + cell / 2
        ny = gy + (M.ROWS - 1 - nxt[0]) * cell + cell / 2
        arrow(ax, (sx, sy), (nx, ny), color=AMBER if prob > 0.5 else TEAL,
              lw=1.6, shrinkA=10, shrinkB=10)

    # ================================================= 2. which you are given
    band(2.35, 2, 'which of the three you are handed decides which algorithm '
         'you can run')
    rows = [('today, Day 73', 'you are handed the model (d)',
             'so the policy (b) and the values (c) are computed, not learned',
             CYAN),
            ('from tomorrow on', 'the model is taken away',
             'values and policies have to be estimated from episodes instead',
             AMBER)]
    for i, (when, given, consequence, col) in enumerate(rows):
        y = 1.60 - i * 0.62
        box(ax, 0.90, y, 11.2, 0.50, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 1.15, y + 0.25, when, size=10.5, color=col, ha='left',
             glowing=False)
        text(ax, 3.35, y + 0.25, given, size=10, color=col, ha='left',
             glowing=False)
        text(ax, 6.40, y + 0.25, consequence, size=10, color=GREY_L,
             ha='left', glowing=False)
    save(fig, os.path.join(HERE, 'day73_intro.png'))


def overview():
    """The whole day in one picture: how a state becomes the next one, and
    how that single rule turns into a plan."""
    fig, ax = canvas(13.0, 13.1, xlim=(0, 13.0), ylim=(0.10, 13.35))
    text(ax, 6.5, 13.05, 'how one state becomes the next, and how that single '
         'rule becomes a plan', size=14.5)

    def band(y, n, label):
        text(ax, 0.42, y, '%d' % n, size=13, color=AMBER, ha='left')
        text(ax, 0.95, y, label, size=12, color=AMBER, ha='left',
             glowing=False)

    # ================================================= 1. the loop
    band(12.50, 1, 'the loop: one step of a Markov decision process')
    chain = [(0.55, 2.00, 'state', 's', TEAL_L),
             (3.05, 2.60, 'the policy picks', 'a = pi(s)', TEAL_L),
             (6.25, 2.50, 'the slippery floor', "P(s' | s, a)", AMBER),
             (9.35, 3.10, 'what comes back', "R(s, a)  and  s'", CYAN)]
    for x, w, top, bottom, col in chain:
        box(ax, x, 11.35, w, 0.85, label=None, fill=NAVY, edge=col, lw=1.6)
        text(ax, x + w / 2, 11.98, top, size=9.6, color=GREY_L, glowing=False)
        text(ax, x + w / 2, 11.63, bottom, size=11.5, color=col, glowing=False)
    for i in range(3):
        arrow(ax, (chain[i][0] + chain[i][1] + 0.05, 11.77),
              (chain[i + 1][0] - 0.05, 11.77), color=TEAL, lw=1.6)
    # the feedback edge, routed underneath so it crosses nothing
    arrow(ax, (10.90, 11.32), (10.90, 11.00), color=TEAL, lw=1.6, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (10.90, 11.00), (1.55, 11.00), color=TEAL, lw=1.6, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (1.55, 11.00), (1.55, 11.32), color=TEAL, lw=1.6, shrinkA=0,
          shrinkB=0)
    text(ax, 6.3, 10.72, "s' becomes the next s, and round again, until a "
         'terminal square ends the episode', size=10, color=GREY_L,
         glowing=False)
    text(ax, 6.3, 10.38, 'the Markov part: where you land depends on this '
         'square and this action only - never on how you got here',
         size=10.5, color=TEAL_L, glowing=False)

    # ================================================= 2. the transition
    band(9.90, 2, 'the transition, on the actual world')
    text(ax, 12.55, 9.90, "Russell & Norvig's 4x3 world, AIMA figure 17.1",
         size=10, color=GREY_L, ha='right', glowing=False)
    cell, gx, gy = 1.00, 1.00, 6.55
    grid(ax, gx, gy, cell=cell, fs=10)
    src = M.START
    sx = gx + src[1] * cell + cell / 2
    sy = gy + (M.ROWS - 1 - src[0]) * cell + cell / 2
    box(ax, gx + src[1] * cell, gy + (M.ROWS - 1 - src[0]) * cell, cell, cell,
        label=None, fill='none', edge=AMBER, lw=2.6)
    for (nxt, prob) in M.transition(src, 0):
        pct = '%d%%' % round(100 * prob)
        if nxt == src:                  # the slip into the edge: you stay put
            arrow(ax, (sx - 0.18, sy), (sx - cell / 2 - 0.30, sy), color=RED,
                  lw=1.6, shrinkA=0, shrinkB=2)
            cross(ax, sx - cell / 2 - 0.46, sy, r=0.13, color=RED)
            text(ax, sx - cell / 2 - 0.46, sy - 0.34, pct, size=9.4,
                 color=RED, glowing=False)
            continue
        nx = gx + nxt[1] * cell + cell / 2
        ny = gy + (M.ROWS - 1 - nxt[0]) * cell + cell / 2
        col = AMBER if prob > 0.5 else TEAL
        arrow(ax, (sx, sy), (nx, ny), color=col, lw=2.0, shrinkA=16,
              shrinkB=16)
        # the label goes inside the square the arrow points at, which is
        # empty and a whole cell wide - anywhere nearer the arrow straddles
        # a border and becomes unreadable
        text(ax, nx, ny + 0.28, pct, size=9.8, color=col, glowing=False)
    text(ax, 3.60, gy - 0.44, 'standing here, choosing "up": %d%% up, '
         '%d%% right, %d%% into the left edge'
         % (round(100 * (1 - M.SLIP)), round(50 * M.SLIP), round(50 * M.SLIP)),
         size=10, color=AMBER, glowing=False)
    text(ax, 3.60, gy - 0.80, 'into the edge means you stay where you '
         'were - the step still costs you', size=9.8, color=GREY_L,
         glowing=False)

    tx = 5.55
    text(ax, tx, 9.52, 'what the table actually says', size=11.5,
         color=TEAL_L, ha='left', glowing=False)
    rows = [("P[s, a, s'] - %d%% where you meant to go, %d%% to each side"
             % (round(100 * (1 - M.SLIP)), round(50 * M.SLIP)), TEAL),
            ('a move into a wall or off the edge leaves you where you were',
             TEAL),
            ('R - %+.2f every step, %+.0f in the goal, %+.0f in the trap'
             % (M.STEP_COST, M.GOAL_REWARD, M.TRAP_REWARD), TEAL),
            ('gamma = %.0f - episodes end, so later is worth the same as now'
             % M.GAMMA, TEAL),
            ('nothing is sampled: both arrays are handed to you', AMBER)]
    for i, (line, col) in enumerate(rows):
        y = 9.05 - i * 0.40
        text(ax, tx, y, '-', size=10, color=col, ha='left', glowing=False)
        text(ax, tx + 0.26, y, line, size=10.2, color=col, ha='left',
             glowing=False)
    box(ax, tx - 0.05, 6.45, 7.25, 0.72, label=None, fill=NAVY, edge=AMBER,
        lw=1.8)
    text(ax, tx + 3.55, 6.81, "V(s)  <-  max over a of  [ R(s, a)  +  gamma * "
         "sum over s' of P(s'|s, a) V(s') ]", size=10.8, color=AMBER,
         glowing=False)

    # ================================================= 3. the two plans
    band(5.42, 3, 'turning that one line into a plan')

    def flow(x0, w, col, title, steps, decision, exit_label, measured):
        text(ax, x0 + w / 2, 4.98, title, size=11.5, color=col, glowing=False)
        tops = []
        y = 4.10
        for i, st in enumerate(steps):
            box(ax, x0, y, w, 0.56, label=None, fill=NAVY, edge=col, lw=1.4)
            text(ax, x0 + w / 2, y + 0.28, st, size=9.8, color=col,
                 glowing=False)
            tops.append(y)
            arrow(ax, (x0 + w / 2, y - 0.02), (x0 + w / 2, y - 0.22),
                  color=col, lw=1.4)
            y -= 0.80
        box(ax, x0 + 0.50, y, w - 1.00, 0.56, label=None, fill=NAVY,
            edge=AMBER, lw=1.6)
        text(ax, x0 + w / 2, y + 0.28, decision, size=9.8, color=AMBER,
             glowing=False)
        # "yes" loops back to the step that repeats (the second box)
        back = tops[1] if len(tops) > 1 else tops[0]
        arrow(ax, (x0 + 0.48, y + 0.28), (x0 - 0.32, y + 0.28), color=col,
              lw=1.4, style='-', shrinkA=2, shrinkB=0)
        arrow(ax, (x0 - 0.32, y + 0.28), (x0 - 0.32, back + 0.28), color=col,
              lw=1.4, style='-', shrinkA=0, shrinkB=0)
        arrow(ax, (x0 - 0.32, back + 0.28), (x0 - 0.02, back + 0.28),
              color=col, lw=1.4, shrinkA=0)
        text(ax, x0 - 0.46, (y + back) / 2 + 0.28, 'yes', size=9.4, color=col,
             ha='right', glowing=False)
        arrow(ax, (x0 + w / 2, y - 0.02), (x0 + w / 2, y - 0.44), color=col,
              lw=1.4)
        text(ax, x0 + w / 2 + 0.18, y - 0.23, exit_label, size=9.4,
             color=AMBER, ha='left', glowing=False)
        text(ax, x0 + w / 2, y - 0.68, measured, size=10.2, color=col,
             glowing=False)

    flow(1.35, 4.60, TEAL_L, 'value iteration - apply the line everywhere',
         ['V = 0 everywhere',
          "sweep every square: V(s) <- max_a [ ... ]"],
         'still moving more than the tolerance?',
         'no -> pi = greedy(V)',
         '%d sweeps - but the policy was final after %d'
         % (CONV['sweeps'], CONV['policy_stable_at']))

    flow(7.25, 4.60, CYAN, 'policy iteration - solve, then act greedily',
         ['pi = any policy at all (here: all "%s")' % M.ANAMES[0],
          'evaluate: solve (I - gamma P_pi) V = R_pi',
          'improve: pi <- greedy(V)'],
         'did any square change its action?',
         'no -> done, exactly optimal',
         '%d rounds, %d exact solves'
         % (METHODS[-1]['rounds'], METHODS[-1]['evaluations']))

    text(ax, 6.5, 0.72, 'modified policy iteration is the right-hand loop with '
         'the solve replaced by k sweeps: k=1 stops after %d rounds on a '
         'policy %.4f worse at its worst square'
         % (METHODS[1]['rounds'], METHODS[1]['worst_gap']), size=10,
         color=RED, glowing=False)
    text(ax, 6.5, 0.32, 'with the rules in hand the answer is exact: '
         'V*(start) = %.4f, %.1f steps, %.1f%% of walks end in the trap'
         % (V_STAR[M.SID[M.START]], OUT['steps'], 100 * OUT['p_trap']),
         size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day73_overview.png'))


def fig0():
    """The algorithm in one picture: one slippery step and its backup."""
    fig, ax = canvas(11.6, 5.6, xlim=(0, 11.6), ylim=(0.02, 5.8))
    text(ax, 5.8, 5.45, 'one square, one action, and the number it produces',
         size=14)
    text(ax, 5.8, 0.18, "%s" % CREDIT, size=9.4, color=GREY_L, glowing=False)
    s, a = (1, 2), 0
    end = grid(ax, 0.6, 1.35, pi=None, V=V_STAR)
    x = 0.6 + s[1] * CELL
    y = 1.35 + (M.ROWS - 1 - s[0]) * CELL
    box(ax, x, y, CELL, CELL, label=None, fill=NAVY, edge=AMBER, lw=2.4)
    text(ax, 0.6 + 2 * CELL, 1.05, 'standing here, choosing "%s"'
         % M.ANAMES[a], size=10.5, color=AMBER, glowing=False)
    rows = []
    for nxt, p in sorted(M.transition(s, a), key=lambda z: -z[1]):
        r = M.reward(nxt)
        v = 0.0 if nxt in M.TERMINAL else V_STAR[M.SID[nxt]]
        rows.append((nxt, p, r, v, p * (r + M.GAMMA * v)))
    total = sum(z[-1] for z in rows)
    text(ax, 5.6, 4.75, 'where it actually lands, and what each outcome '
         'contributes', size=11, color=GREY_L, ha='left', glowing=False)
    for i, (nxt, p, r, v, contrib) in enumerate(rows):
        yy = 4.25 - i * 0.55
        col = RED if nxt == M.TRAP else (CYAN if nxt == M.GOAL else TEAL_L)
        text(ax, 5.6, yy, '%3.0f%%  ->  %-7s' % (100 * p, nxt), size=10.5,
             color=col, ha='left', glowing=False)
        text(ax, 8.0, yy, '%.2f x (%+.2f  +  %.2f x %.4f)  =  %+.4f'
             % (p, r, M.GAMMA, v, contrib), size=10, color=GREY_L, ha='left',
             glowing=False)
    text(ax, 5.6, 2.25, 'Q(s, "%s")  =  %+.4f' % (M.ANAMES[a], total),
         size=12, color=AMBER, ha='left', glowing=False)
    best = int(np.argmax([sum(p * (M.reward(n) + M.GAMMA *
                                   (0.0 if n in M.TERMINAL
                                    else V_STAR[M.SID[n]]))
                              for n, p in M.transition(s, b))
                          for b in range(4)]))
    text(ax, 5.6, 1.85, 'and V(s) is the best of the four: "%s"'
         % M.ANAMES[best], size=11, color=CYAN, ha='left', glowing=False)
    text(ax, 5.8, 0.55, 'the numbers in the grid are V*; the backup is this '
         'sum, applied to every square until nothing moves', size=10.5,
         color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day73_0.png'))


def fig1():
    """Convergence: the values keep moving long after the policy stops."""
    track = {}
    M.value_iteration(track=track)
    h = track['history']
    final = h[-1]['policy']
    fig, ax = canvas(11.0, 5.6, xlim=(0, 11.0), ylim=(0.3, 5.8))
    text(ax, 5.5, 5.45, 'the policy stops changing long before the numbers do',
         size=14)
    x0, y0, w, hh = 1.25, 1.35, 8.0, 3.3
    ax.plot([x0, x0 + w], [y0, y0], '-', color=GREY, lw=1.0)
    lo = np.log10(max(h[-1]['delta'], 1e-13))
    hi = np.log10(h[0]['delta'])
    px = lambda k: x0 + w * (k - 1) / (len(h) - 1)
    py = lambda d: y0 + hh * (np.log10(max(d, 1e-13)) - lo) / (hi - lo)
    pts = [(px(x['sweep']), py(x['delta'])) for x in h]
    for a, b in zip(pts, pts[1:]):
        ax.plot(*zip(a, b), '-', color=TEAL_L, lw=2.0)
    k = CONV['policy_stable_at']
    ax.plot([px(k), px(k)], [y0, y0 + hh], '--', color=AMBER, lw=1.6)
    text(ax, px(k), y0 + hh + 0.25, 'policy final: sweep %d' % k, size=11,
         color=AMBER, glowing=False)
    text(ax, px(len(h)), y0 + hh + 0.25, 'values final: sweep %d' % len(h),
         size=11, color=TEAL_L, ha='right', glowing=False)
    region(ax, px(k), y0, px(len(h)) - px(k), hh, label=None)
    text(ax, (px(k) + px(len(h))) / 2, y0 + hh - 0.32,
         '%d sweeps that changed no decision' % (len(h) - k), size=11.5,
         color=GREY_L, glowing=False)
    text(ax, x0 - 0.15, y0 + hh, '%.1f' % h[0]['delta'], size=9.5,
         color=GREY_L, ha='right', glowing=False)
    text(ax, x0 - 0.15, y0, '1e-12', size=9.5, color=GREY_L, ha='right',
         glowing=False)
    text(ax, x0 + w / 2, y0 - 0.35, 'sweeps (largest change in V, log scale)',
         size=10.5, color=GREY_L, glowing=False)
    text(ax, 5.5, 0.55, 'stopping at a value tolerance is the wrong test when '
         'what you want is the policy', size=11, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day73_1.png'))


def fig2():
    """One number - the step cost - and the plan changes shape."""
    shown = [COSTS[0], COSTS[1], COSTS[2], COSTS[4]]      # -0.40 repeats -0.10
    fig, ax = canvas(12.0, 5.2, xlim=(0, 12.0), ylim=(0.3, 5.4))
    text(ax, 6.0, 5.05, 'the same MDP, four of the five step costs, four '
         'different plans', size=14)
    for i, r in enumerate(shown):
        x0 = 0.45 + i * 2.95
        pi = M.greedy(M.value_iteration(step_cost=r['step_cost'])[0],
                      step_cost=r['step_cost'])
        grid(ax, x0, 2.05, pi=pi, cell=0.62, fs=10)
        text(ax, x0 + 1.24, 4.25, 'step cost %+.2f' % r['step_cost'], size=11.5,
             color=AMBER, glowing=False)
        text(ax, x0 + 1.24, 1.65, '%.1f steps' % r['steps'], size=10.5,
             color=GREY_L, glowing=False)
        col = RED if r['p_trap'] > 0.5 else (TEAL_L if r['p_trap'] < 0.02
                                             else GREY_L)
        text(ax, x0 + 1.24, 1.30, 'trap %.1f%%' % (100 * r['p_trap']),
             size=10.5, color=col, glowing=False)
    text(ax, 6.0, 0.60, 'at -0.01 it hides from the trap by walking into the '
         'edge of the grid; at -2.00 it dives into the trap on purpose',
         size=11, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day73_2.png'))


def fig3():
    """How much work each method does, and whether it got the right answer."""
    fig, ax = canvas(11.2, 5.2, xlim=(0, 11.2), ylim=(0.3, 5.4))
    text(ax, 5.6, 5.05, 'value iteration and policy iteration are two ends of '
         'one knob', size=14)
    text(ax, 5.6, 4.62, 'bar = evaluation sweeps or solves', size=9.8,
         color=GREY_L, glowing=False)
    top = max(r['evaluations'] for r in METHODS)
    for i, r in enumerate(METHODS):
        y = 4.10 - i * 0.62
        ok = r['worst_gap'] <= 1e-9
        text(ax, 4.30, y + 0.20, r['method'], size=10, ha='right',
             color=TEAL_L if ok else RED, glowing=False)
        w = max(0.08, 2.6 * r['evaluations'] / top)
        box(ax, 4.45, y, w, 0.42, label=None, fill=NAVY,
            edge=TEAL_L if ok else RED, lw=1.5)
        text(ax, 4.57 + w, y + 0.20, '%d' % r['evaluations'],
             size=9.6, color=GREY_L, ha='left', glowing=False)
        text(ax, 11.0, y + 0.20, 'start %.4f   worst gap %.4f'
             % (r['at_start'], r['worst_gap']), size=9.4,
             color=TEAL_L if ok else RED, ha='right', glowing=False)
    text(ax, 5.6, 0.60, 'red = stopped early on a worse policy and said '
         'nothing - and at the start square it looks almost fine',
         size=10.8, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day73_3.png'))


def fig4():
    """Gamma as a deadline."""
    fig, ax = canvas(10.6, 5.2, xlim=(0, 10.6), ylim=(0.1, 5.4))
    text(ax, 5.3, 5.05, 'the discount sets the horizon; how fast the chain '
         'absorbs sets the work', size=14)
    base, h = 1.80, 2.6
    top = max(r['sweeps'] for r in GAMMAS)
    for i, r in enumerate(GAMMAS):
        x = 1.3 + i * 2.1
        hb = h * r['sweeps'] / top
        box(ax, x, base, 1.3, hb, label=None, fill=NAVY, edge=TEAL_L, lw=1.6)
        text(ax, x + 0.65, base + hb + 0.22, '%d sweeps' % r['sweeps'],
             size=10.5, color=TEAL_L, glowing=False)
        text(ax, x + 0.65, base - 0.30, 'gamma %.2f' % r['gamma'], size=11,
             color=AMBER, glowing=False)
        horizon = ('no deadline' if r['horizon_1_over'] is None
                   else '~%.0f steps ahead' % r['horizon_1_over'])
        text(ax, x + 0.65, base - 0.62, horizon, size=9.8, color=GREY_L,
             glowing=False)
        text(ax, x + 0.65, base - 0.94, 'trap %.1f%%' % (100 * r['p_trap']),
             size=9.8, color=GREY_L, glowing=False)
    text(ax, 5.3, 0.58, 'with gamma=1 and no step cost the four actions tie '
         'to within float noise in %d of the %d non-terminal squares,'
         % (DAWDLE['tied_states'], DAWDLE['live_states']),
         size=10.4, color=CYAN, glowing=False)
    text(ax, 5.3, 0.28, 'so the tie-break alone decides the "optimal" '
         '%.1f-step policy' % DAWDLE['steps'], size=10.4, color=CYAN,
         glowing=False)
    save(fig, os.path.join(HERE, 'day73_4.png'))


if __name__ == '__main__':
    intro()
    overview(); fig0(); fig1(); fig2(); fig3(); fig4()
    print('wrote 7 figures')


def rules():
    """day73_rules: the whole game in one picture - every number from mdp.py."""
    fig, ax = canvas(12.8, 7.6, xlim=(0, 12.8), ylim=(0.10, 7.70))
    text(ax, 6.4, 7.55, 'the rules, in full', size=15)
    text(ax, 6.4, 7.17, CREDIT, size=9.4, color=GREY_L, glowing=False)

    # ---------------------------------------------------------------- map
    cell = 1.02
    gx, gy = 0.70, 2.85
    grid(ax, gx, gy, cell=cell, fs=13)
    sx = gx + M.START[1] * cell + cell / 2
    sy = gy + (M.ROWS - 1 - M.START[0]) * cell + cell / 2
    text(ax, sx, sy, 'start', size=10.5, color=AMBER, glowing=False)
    # the wall
    wx = gx + 1 * cell + cell / 2
    text(ax, wx, 2.50, 'the middle square of the second row is a wall - '
         'you cannot stand there', size=9.8, color=GREY_L, glowing=False)
    # the two terminals
    text(ax, gx + 2.05 * cell, gy + 3 * cell + 0.28,
         'the +1 ends the episode, and so does the -1', size=10,
         color=CYAN, ha='left', glowing=False)
    arrow(ax, (gx + 3.0 * cell, gy + 3 * cell + 0.18),
          (gx + 3.4 * cell, gy + 3 * cell - 0.08), color=CYAN, lw=1.3)
    text(ax, gx + 2 * cell, 1.62,
         '%d squares, %d you can stand on, %d of those are decided in'
         % (M.ROWS * M.COLS, len(M.S), len(M.S) - len(M.TERMINAL)),
         size=10.2, color=TEAL_L, glowing=False)

    # ------------------------------------------------------ the slip, big
    pc = 0.80
    cx, cy = 6.55, 5.05                      # the square you are standing on
    text(ax, cx + pc / 2, 6.95, 'you choose "%s" - this is what happens'
         % M.ANAMES[0], size=11.5, color=TEAL_L, glowing=False)
    box(ax, cx, cy, pc, pc, label=None, fill=NAVY, edge=AMBER, lw=2.2)
    dests = [(cx, cy + pc, round(100 * (1 - M.SLIP)), AMBER, '-'),
             (cx - pc, cy, round(50 * M.SLIP), TEAL, ':'),
             (cx + pc, cy, round(50 * M.SLIP), TEAL, ':')]
    for bx, by, pct, col, ls in dests:
        box(ax, bx, by, pc, pc, label=None, fill='none', edge=col, lw=1.4,
            ls=ls)
        arrow(ax, (cx + pc / 2, cy + pc / 2), (bx + pc / 2, by + pc / 2),
              color=col, lw=1.9, shrinkA=14, shrinkB=14)
        text(ax, bx + pc / 2, by + pc / 2, '%d%%' % pct, size=12.5, color=col,
             glowing=False)
    arrow(ax, (cx + pc / 2, cy - 0.04), (cx + pc / 2, cy - 0.42), color=RED,
          lw=1.6)
    cross(ax, cx + pc / 2, cy - 0.60, r=0.15, color=RED)
    text(ax, cx + pc / 2, cy - 0.94, 'never backwards', size=10,
         color=RED, glowing=False)

    # -------------------------------------------------------- the bump
    bx0, by0 = 9.95, 5.05
    text(ax, bx0 + pc / 2 + 0.60, 6.95, 'and if that walks you into a wall',
         size=11.5, color=TEAL_L, glowing=False)
    box(ax, bx0, by0 + pc, pc, pc, label=None, fill=GREY, edge=GREY_L, lw=1.2)
    box(ax, bx0, by0, pc, pc, label=None, fill=NAVY, edge=AMBER, lw=2.2)
    arrow(ax, (bx0 + pc / 2, by0 + pc - 0.10), (bx0 + pc / 2, by0 + pc + 0.04),
          color=RED, lw=1.8)
    cross(ax, bx0 + pc / 2, by0 + pc + 0.20, r=0.14, color=RED)
    for k, line in enumerate(['you stay exactly where',
                              'you were - and the step',
                              'still costs you %.2f' % M.STEP_COST]):
        text(ax, bx0 + pc + 0.24, by0 + pc - 0.10 - k * 0.34, line, size=10,
             color=RED, ha='left', glowing=False)
    text(ax, bx0 + pc / 2 + 0.60, by0 - 0.60,
         'the outer edge works the same way', size=9.8, color=GREY_L,
         glowing=False)

    # ------------------------------------------------------- the ledger
    region(ax, 5.30, 2.52, 7.20, 1.42)
    lines = [('what a step pays',
              'landing on any ordinary square  %+.2f' % M.STEP_COST, TEAL_L),
             ('', 'landing on the goal  %+.0f      landing on the trap  %+.0f'
              % (M.GOAL_REWARD, M.TRAP_REWARD), TEAL_L),
             ('the discount', 'gamma = %g - episodes end on their own, so '
              'none is needed' % M.GAMMA, GREY_L)]
    for i, (lab, body, col) in enumerate(lines):
        y = 3.62 - i * 0.42
        if lab:
            text(ax, 5.55, y, lab, size=10, color=AMBER, ha='left',
                 glowing=False)
        text(ax, 7.35, y, body, size=10.2, color=col, ha='left',
             glowing=False)

    text(ax, 6.4, 1.14, 'and "knowing the rules" means exactly this: all of '
         'it fits in two arrays, P[s, a, s\'] and R[s, a]', size=11,
         color=CYAN, glowing=False)
    text(ax, 6.4, 0.72, 'which is %d x %d x %d = %d numbers here, and more '
         'than there are atoms in the universe for 19x19 Go'
         % (len(M.S), 4, len(M.S), len(M.S) * 4 * len(M.S)), size=10,
         color=GREY_L, glowing=False)
    text(ax, 6.4, 0.28, 'one difference from the book: the step cost is '
         'charged on the square you land on, so the last step into a terminal '
         'is free', size=9.6, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day73_rules.png'))
