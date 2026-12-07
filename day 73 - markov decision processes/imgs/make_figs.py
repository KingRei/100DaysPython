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


def overview():
    """The algorithm at a glance: one backup, and who applies it how."""
    fig, ax = canvas(12.6, 7.0, xlim=(0, 12.6), ylim=(0.35, 7.4))
    text(ax, 6.3, 7.05, 'one backup equation, and three ways to turn it into '
         'a plan', size=14)

    # ---- the backup itself
    box(ax, 0.55, 5.25, 11.5, 1.05, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 6.3, 5.98, 'V(s)  <-  max over a of  [  R(s, a)  +  gamma * sum '
         'over s\' of P(s\'|s, a) V(s\')  ]', size=12.5, color=AMBER,
         glowing=False)
    text(ax, 6.3, 5.57, 'what this move pays now, plus what the square it '
         'lands on is worth later', size=10.5, color=GREY_L, glowing=False)

    text(ax, 2.2, 5.00, 'the rules are a table', size=11, color=TEAL_L,
         glowing=False)
    text(ax, 2.2, 4.70, 'P[s, a, s\'] and R[s, a] - no sampling anywhere',
         size=9.8, color=GREY_L, glowing=False)
    text(ax, 9.3, 5.00, 'the answer is exact', size=11, color=CYAN,
         glowing=False)
    text(ax, 9.3, 4.70, 'V*(start) = %.4f, %.1f steps, %.1f%% into the trap'
         % (V_STAR[M.SID[M.START]], OUT['steps'], 100 * OUT['p_trap']),
         size=9.8, color=GREY_L, glowing=False)

    # ---- the three ways
    ways = [('value iteration',
             'apply it to every square, over and over',
             '%d sweeps - and the policy was final after %d'
             % (CONV['sweeps'], CONV['policy_stable_at']), TEAL_L),
            ('policy iteration',
             'solve for the current policy exactly, then act greedily',
             '%d rounds, %d linear solves, exact'
             % (METHODS[-1]['rounds'], METHODS[-1]['evaluations']), CYAN),
            ('modified policy iteration',
             'the same, but only k sweeps instead of a solve',
             'k=1 stops after %d rounds on a policy that is %.4f worse at its '
             'worst square' % (METHODS[1]['rounds'], METHODS[1]['worst_gap']),
             RED)]
    for i, (name, how, measured, col) in enumerate(ways):
        y = 3.55 - i * 0.95
        box(ax, 0.55, y, 11.5, 0.80, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 0.80, y + 0.52, name, size=11.5, color=col, ha='left',
             glowing=False)
        text(ax, 3.55, y + 0.52, how, size=10, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 0.80, y + 0.20, measured, size=10, color=col, ha='left',
             glowing=False)
    text(ax, 6.3, 0.55, 'with the rules in hand the best plan is linear '
         'algebra; everything harder comes from not having them',
         size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day73_overview.png'))


def fig0():
    """The algorithm in one picture: one slippery step and its backup."""
    fig, ax = canvas(11.6, 5.6, xlim=(0, 11.6), ylim=(0.3, 5.8))
    text(ax, 5.8, 5.45, 'one square, one action, and the number it produces',
         size=14)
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
    overview(); fig0(); fig1(); fig2(); fig3(); fig4()
    print('wrote 6 figures')
