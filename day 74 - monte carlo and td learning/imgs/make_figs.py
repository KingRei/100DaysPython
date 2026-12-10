"""Figures for Day 74 - every number comes from importing td_learning.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import td_learning as T                # noqa: E402

SPREAD_GRID = T.target_spread(T.GRID)
SPREAD_WALK = T.target_spread(T.WALK)
BV = T.bias_variance()
RULES_GRID = T.step_rule_study(T.GRID)
RULES_WALK = T.step_rule_study(T.WALK, episodes=100, runs=20)
NSTEP_EPISODES = 100
NSTEP = T.nstep_study(episodes=NSTEP_EPISODES)
LAMS = T.lambda_study(episodes=NSTEP_EPISODES)
AB = T.batch_answers()
TRUNC = T.truncation_study()
CURVES = T.learning_curves()


def best_cell(rows, key):
    return min(r[key] for r in rows)


def algorithm():
    """The algorithm itself: what the learner is handed, the two control
    flows it can run over the same episodes, and the knob between them."""
    fig, ax = canvas(13.0, 12.0, xlim=(0, 13.0), ylim=(0.15, 12.35))
    text(ax, 6.5, 12.25, 'what the learner is handed, and the two ways it '
         'turns an episode into a number', size=14.5)

    def band(y, n, label):
        text(ax, 0.42, y, '%d' % n, size=13, color=AMBER, ha='left')
        text(ax, 0.95, y, label, size=12, color=AMBER, ha='left',
             glowing=False)

    # ================================================= 1. the setting
    band(11.70, 1, 'the setting: a fixed policy in, one number per state out')
    chain = [(0.55, 2.45, 'you are given', 'a fixed policy  pi', TEAL_L),
             (3.35, 2.85, 'the rules are hidden', 'you may only step()',
              AMBER),
             (6.65, 3.05, 'what comes out', "s0, r1, s1, ... , sT", TEAL_L),
             (10.05, 2.40, 'what you want', 'V(s)', CYAN)]
    for x, w, top, bottom, col in chain:
        box(ax, x, 10.60, w, 0.85, label=None, fill=NAVY, edge=col, lw=1.6)
        text(ax, x + w / 2, 11.23, top, size=9.6, color=GREY_L, glowing=False)
        text(ax, x + w / 2, 10.88, bottom, size=11.5, color=col,
             glowing=False)
    for i in range(3):
        arrow(ax, (chain[i][0] + chain[i][1] + 0.05, 11.02),
              (chain[i + 1][0] - 0.05, 11.02), color=TEAL, lw=1.6)
    arrow(ax, (11.25, 10.57), (11.25, 10.25), color=TEAL, lw=1.6, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (11.25, 10.25), (1.78, 10.25), color=TEAL, lw=1.6, style='-',
          shrinkA=0, shrinkB=0)
    arrow(ax, (1.78, 10.25), (1.78, 10.57), color=TEAL, lw=1.6, shrinkA=0,
          shrinkB=0)
    text(ax, 6.4, 9.97, 'another episode, and another - they average %.2f '
         'steps on the grid and %.0f on the walk'
         % (T.GRID.mean_episode_length(), T.WALK.mean_episode_length()),
         size=10, color=GREY_L, glowing=False)
    text(ax, 6.4, 9.63, 'this is prediction, not control: pi never changes, '
         'and the only question is what it is worth', size=10.5, color=TEAL_L,
         glowing=False)

    # ================================================= 2. the two loops
    band(9.05, 2, 'two control flows over exactly the same episodes')

    def flow(x0, w, col, title, steps, decision, loop_label, exit_label,
             notes):
        text(ax, x0 + w / 2, 8.60, title, size=11.5, color=col, glowing=False)
        tops = []
        y = 7.90
        for st in steps:
            box(ax, x0, y, w, 0.56, label=None, fill=NAVY, edge=col, lw=1.4)
            text(ax, x0 + w / 2, y + 0.28, st, size=9.6, color=col,
                 glowing=False)
            tops.append(y)
            arrow(ax, (x0 + w / 2, y - 0.02), (x0 + w / 2, y - 0.22),
                  color=col, lw=1.4)
            y -= 0.78
        box(ax, x0 + 0.50, y, w - 1.00, 0.56, label=None, fill=NAVY,
            edge=AMBER, lw=1.6)
        text(ax, x0 + w / 2, y + 0.28, decision, size=9.6, color=AMBER,
             glowing=False)
        back = tops[1]
        arrow(ax, (x0 + 0.48, y + 0.28), (x0 - 0.32, y + 0.28), color=col,
              lw=1.4, style='-', shrinkA=2, shrinkB=0)
        arrow(ax, (x0 - 0.32, y + 0.28), (x0 - 0.32, back + 0.28), color=col,
              lw=1.4, style='-', shrinkA=0, shrinkB=0)
        arrow(ax, (x0 - 0.32, back + 0.28), (x0 - 0.02, back + 0.28),
              color=col, lw=1.4, shrinkA=0)
        text(ax, x0 - 0.46, (y + back) / 2 + 0.28, loop_label, size=9.4,
             color=col, ha='right', glowing=False)
        arrow(ax, (x0 + w / 2, y - 0.02), (x0 + w / 2, y - 0.42), color=col,
              lw=1.4)
        text(ax, x0 + w / 2 + 0.18, y - 0.22, exit_label, size=9.4,
             color=AMBER, ha='left', glowing=False)
        for i, nt in enumerate(notes):
            text(ax, x0 + w / 2, y - 0.68 - i * 0.32, nt, size=9.8,
                 color=col if i == 0 else GREY_L, glowing=False)

    flow(1.35, 4.60, CYAN, 'Monte Carlo - wait, then use what happened',
         ['V = 0 everywhere',
          'run one whole episode with pi',
          'walk it backwards:  G <- r + gamma G',
          'V(s) <- V(s) + alpha ( G - V(s) )'],
         'another episode?', 'yes', 'no -> done',
         ['nothing moves until the episode ends',
          'the target is measured, never guessed'])

    flow(7.25, 4.60, TEAL_L, 'TD(0) - take one step, then lean on yourself',
         ['V = 0 everywhere',
          "take one step with pi:  s --r--> s'",
          "V(s) <- V(s) + alpha ( r + gamma V(s') - V(s) )",
          "s <- s'"],
         "is s' terminal?", 'no', 'yes -> reset to the start and keep going',
         ['it updates before the episode is over',
          'the target contains its own current guess'])

    # ================================================= 3. the knob
    band(3.25, 3, 'the knob between them: how many real rewards go in')
    by_n = {r['n']: r['rms'] for r in NSTEP}
    best_n = min((r for r in NSTEP if r['n'] != 'whole episode'),
                 key=lambda r: r['rms'])
    best_lam = min(LAMS, key=lambda r: r['rms'])
    rows = [('TD(0)', "r1  +  gamma V(s1)", by_n[1], TEAL_L),
            ('2-step', "r1  +  gamma r2  +  gamma^2 V(s2)", by_n[2], AMBER),
            ('n-step', "r1  +  ...  +  gamma^n V(sn)", None, TEAL),
            ('Monte Carlo', "r1  +  gamma r2  +  ...  +  gamma^(T-1) rT   "
             "- no V anywhere", by_n['whole episode'], CYAN)]
    for i, (name, formula, rms, col) in enumerate(rows):
        y = 2.78 - i * 0.42
        text(ax, 0.95, y, name, size=10.5, color=col, ha='left',
             glowing=False)
        text(ax, 3.10, y, formula, size=10.2, color=GREY_L, ha='left',
             glowing=False)
        if rms is not None:
            text(ax, 12.45, y, 'rms %.4f' % rms, size=10, color=col,
                 ha='right', glowing=False)
    text(ax, 6.5, 0.90, 'TD(lambda) is a weighted average over every n at '
         'once, weight (1-lambda) lambda^(n-1): lambda = 0 is TD(0) and '
         'lambda = 1 is Monte Carlo', size=10, color=GREY_L, glowing=False)
    text(ax, 6.5, 0.52, 'on the %d-state walk over %d episodes the best of '
         'both is in the middle: n = %d at %.4f and lambda = %.1f at %.4f'
         % (len(T.WALK.live), NSTEP_EPISODES, best_n['n'], best_n['rms'],
            best_lam['lambda'], best_lam['rms']), size=11.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day74_algorithm.png'))


def overview():
    """One update rule, three choices of target, and what each costs."""
    fig, ax = canvas(12.6, 7.2, xlim=(0, 12.6), ylim=(0.3, 7.6))
    text(ax, 6.3, 7.25, 'one update rule; the only choice is what to put in '
         'the target', size=14)

    box(ax, 0.55, 5.55, 11.5, 1.00, label=None, fill=NAVY, edge=AMBER, lw=1.8)
    text(ax, 6.3, 6.22, 'V(s)   <-   V(s)   +   alpha * (   target   -   V(s) )',
         size=13, color=AMBER, glowing=False)
    text(ax, 6.3, 5.83, 'move the current guess a fraction of the way towards '
         'something that was measured', size=10.5, color=GREY_L, glowing=False)

    arrow(ax, (6.3, 5.50), (6.3, 5.15))
    text(ax, 6.3, 4.95, 'and the target is the whole argument', size=11,
         color=CYAN, glowing=False)

    g_mc = [r for r in RULES_GRID if r['step rule'] == '1 / n'][0]['mc_rms']
    g_td = best_cell(RULES_GRID, 'td_rms')
    w_mc = best_cell(RULES_WALK, 'mc_rms')
    w_td = best_cell(RULES_WALK, 'td_rms')
    ways = [('Monte Carlo',
             'target = G_t          (every reward until the episode ends)',
             'unbiased, and %.1fx noisier per update; needs the episode to end'
             % SPREAD_GRID['std_ratio'], CYAN),
            ('TD(0)',
             "target = r + gamma V(s')   (one real reward, then its own guess)",
             'biased while V is wrong, quiet, and updates after every single step',
             TEAL_L),
            ('n-step / TD(lambda)',
             'target = n real rewards, then V   (lambda averages over all n)',
             'best n = %s and best lambda = %s on the walk, beating both ends'
             % (NSTEP[1]['n'], LAMS[1]['lambda']), AMBER)]
    for i, (name, form, measured, col) in enumerate(ways):
        y = 3.75 - i * 1.02
        box(ax, 0.55, y, 11.5, 0.86, label=None, fill=NAVY, edge=col, lw=1.4)
        text(ax, 0.80, y + 0.57, name, size=11.5, color=col, ha='left',
             glowing=False)
        text(ax, 3.70, y + 0.57, form, size=10, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 0.80, y + 0.22, measured, size=10, color=col, ha='left',
             glowing=False)

    text(ax, 6.3, 0.62, 'short episodes favour the average over returns (grid: '
         '%.4f vs %.4f); long ones favour bootstrapping (walk: %.4f vs %.4f)'
         % (g_mc, g_td, w_td, w_mc), size=10.6, color=GREY_L, glowing=False)
    text(ax, 6.3, 0.32, 'the bias-variance trade-off, with a knob on it',
         size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day74_overview.png'))


def fig0():
    """The two targets, on one episode."""
    fig, ax = canvas(11.6, 5.8, xlim=(0, 11.6), ylim=(0.3, 6.1))
    text(ax, 5.8, 5.75, 'the same episode, read two different ways', size=14)

    states, rewards, nexts, _ = T.example_episode()
    n = len(states)
    x0, dx, y = 1.35, 1.58, 3.05
    for t in range(n):
        s = T.S[states[t]]
        box(ax, x0 + t * dx - 0.40, y, 0.80, 0.60, label=None, fill=NAVY,
            edge=TEAL, lw=1.4)
        text(ax, x0 + t * dx, y + 0.30, str(s), size=10, color=TEAL_L,
             glowing=False)
        arrow(ax, (x0 + t * dx + 0.44, y + 0.30),
              (x0 + (t + 1) * dx - 0.44, y + 0.30))
        text(ax, x0 + t * dx + dx / 2, y + 0.78, '%+.2f' % rewards[t], size=9.5,
             color=GREY_L, glowing=False)
    last = T.S[nexts[n - 1]]
    box(ax, x0 + n * dx - 0.40, y, 0.80, 0.60, label=None,
        fill=NAVY, edge=CYAN if last == T.GOAL else RED, lw=1.8)
    text(ax, x0 + n * dx, y + 0.30, '+1' if last == T.GOAL else '-1', size=11,
         color=CYAN if last == T.GOAL else RED, glowing=False)

    # the one-step target, over the first arrow only
    v_next = T.GRID.V[nexts[0]] if nexts[0] not in T.GRID.terminal else 0.0
    region(ax, x0 - 0.52, y + 1.02, 2 * dx + 2.05, 0.72, label=None)
    text(ax, x0 - 0.38, y + 1.38, 'TD(0) stops here:', size=10.5, color=TEAL_L,
         ha='left', glowing=False)
    text(ax, x0 + dx + 0.50, y + 1.38,
         "r + V(s') = %.2f + %.3f = %.3f" % (rewards[0], v_next,
                                             rewards[0] + v_next),
         size=11, color=TEAL_L, ha='left', glowing=False)

    # the full return, under the whole chain
    G = T.returns_from(rewards)
    region(ax, x0 - 0.52, y - 1.00, n * dx + 0.08, 0.72, label=None)
    text(ax, x0 - 0.38, y - 0.64, 'Monte Carlo waits for all of it:', size=10.5,
         color=CYAN, ha='left', glowing=False)
    text(ax, x0 + n * dx - 0.60, y - 0.64, 'G = %+.3f' % G[0], size=11,
         color=CYAN, ha='right', glowing=False)

    text(ax, 5.8, 1.35, 'both are estimates of the same number, V(%s) = %.4f'
         % (str(T.S[T.GRID.start]), T.GRID.V[T.GRID.start]), size=11.5,
         color=AMBER, glowing=False)
    text(ax, 5.8, 0.88, 'the Monte Carlo target carries every reward in the '
         'episode, so it carries every accident too; the TD target carries one '
         'reward and a guess', size=10.5, color=GREY_L, glowing=False)
    text(ax, 5.8, 0.45, 'measured over %d episodes from this square: std %.4f '
         'against %.4f (%.1fx)' % (SPREAD_GRID['samples'],
                                   SPREAD_GRID['mc_target_std'],
                                   SPREAD_GRID['td_target_std'],
                                   SPREAD_GRID['std_ratio']),
         size=11, color=CYAN)
    save(fig, os.path.join(HERE, 'day74_0.png'))


def fig1():
    """Learning curves on the grid."""
    fig, ax = canvas(11.0, 5.6, xlim=(0, 11.0), ylim=(0.3, 5.9))
    text(ax, 5.5, 5.45, 'the step size decides more than the update rule does',
         size=14)
    x0, x1, y0, hh = 1.35, 10.2, 1.25, 3.35
    top = max(e[1] for c in CURVES.values() for e in c)
    xs = [e[0] for e in list(CURVES.values())[0]]
    px = lambda k: x0 + (x1 - x0) * k / xs[-1]
    py = lambda e: y0 + hh * e / top
    ax.plot([x0, x1], [y0, y0], '-', color=GREY_L, lw=1.0)
    ax.plot([x0, x0], [y0, y0 + hh], '-', color=GREY_L, lw=1.0)
    cols = {0: CYAN, 1: TEAL_L, 2: RED, 3: AMBER}
    ends = []
    for i, (name, curve) in enumerate(CURVES.items()):
        pts = [(px(k), py(e)) for k, e in curve]
        for a, b in zip(pts, pts[1:]):
            ax.plot(*zip(a, b), '-', color=cols[i], lw=2.0)
        ends.append([pts[-1][1], name, cols[i], curve[-1][1]])
    # keep the end labels from landing on top of each other
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.34)
    for yy, name, col, val in ends:
        text(ax, x1 + 0.12, yy, '%s  (%.4f)' % (name, val), size=9.8,
             color=col, ha='left', glowing=False)
    text(ax, x0 - 0.15, y0 + hh, '%.2f' % top, size=9.5, color=GREY_L,
         ha='right', glowing=False)
    text(ax, x0 - 0.15, y0, '0', size=9.5, color=GREY_L, ha='right',
         glowing=False)
    text(ax, (x0 + x1) / 2, y0 - 0.38, 'episodes (0 to %d)' % xs[-1], size=10,
         color=GREY_L, glowing=False)
    text(ax, 0.55, y0 + hh / 2, 'error', size=10, color=GREY_L, glowing=False)
    text(ax, 5.5, 0.60, 'the same update rule is the best and the worst line on '
         'this chart, depending only on how the step size shrinks', size=11.5,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day74_1.png'))


def fig2():
    """Bias and spread, on their own scales - they are not the same size."""
    fig, ax = canvas(11.4, 5.6, xlim=(0, 11.4), ylim=(0.3, 5.9))
    text(ax, 5.7, 5.60, 'where the error lives after 200 episodes', size=14)
    names = [r['method'].replace('Monte Carlo', 'MC').replace(' (', '\n(')
             for r in BV]
    stds = [float(np.sqrt(r['variance'])) for r in BV]

    def panel(x0, w, title, vals, colour, fmt, zero_line):
        text(ax, x0 + w / 2, 4.95, title, size=11.5, color=CYAN, glowing=False)
        top = max(abs(v) for v in vals) * 1.25
        bw = w / (len(vals) + 1.2)
        base = 1.70
        height = 2.75
        if zero_line:
            ax.plot([x0, x0 + w], [base + height / 2, base + height / 2], '-',
                    color=GREY_L, lw=1.0)
        for i, v in enumerate(vals):
            x = x0 + 0.35 + i * (bw + 0.22)
            if zero_line:
                h = (height / 2) * abs(v) / top
                y = base + height / 2 - (h if v < 0 else 0)
            else:
                h = height * abs(v) / top
                y = base
            box(ax, x, y, bw, max(h, 0.02), label=None, fill=NAVY, edge=colour,
                lw=1.6)
            label_y = y - 0.26 if (zero_line and v < 0) else y + h + 0.20
            text(ax, x + bw / 2, label_y, fmt % v, size=10, color=colour,
                 glowing=False)
        for i in range(len(vals)):
            x = x0 + 0.35 + i * (bw + 0.22)
            text(ax, x + bw / 2, 1.30, names[i].split('\n')[0], size=10.5,
                 color=AMBER, glowing=False)
            text(ax, x + bw / 2, 1.00, names[i].split('\n')[1], size=9.3,
                 color=GREY_L, glowing=False)

    panel(0.45, 5.0, 'bias of the estimate', [r['bias'] for r in BV], RED,
          '%+.4f', True)
    panel(6.05, 5.0, 'spread of the estimate (std)', stds, TEAL_L, '%.4f', False)

    text(ax, 5.7, 0.62, 'the two Monte Carlo columns are within %.4f of the '
         'true value on average and TD(0) is %.3f below it, while all three '
         'spreads sit between %.4f and %.4f'
         % (max(abs(r['bias']) for r in BV[:2]), abs(BV[2]['bias']),
            min(stds), max(stds)), size=10.6, color=GREY_L, glowing=False)
    text(ax, 5.7, 0.32, "TD(0)'s bias here is a budget, not a limit: it is "
         'bootstrapping off a V that is still mostly zeros', size=11.5,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day74_2.png'))


def fig3():
    """The n-step curve, with both ends marked."""
    fig, ax = canvas(11.0, 5.6, xlim=(0, 11.0), ylim=(0.2, 5.8))
    text(ax, 5.5, 5.45, 'how far ahead to look before trusting your own guess',
         size=14)
    rows = [r for r in NSTEP if r['n'] != 'whole episode']
    mc = [r for r in NSTEP if r['n'] == 'whole episode'][0]
    top = max(max(r['rms'] for r in rows), mc['rms']) * 1.12
    base, h = 1.45, 2.95
    for i, r in enumerate(rows):
        x = 0.95 + i * 1.28
        hb = h * r['rms'] / top
        best = r['rms'] == min(q['rms'] for q in rows)
        box(ax, x, base, 0.95, hb, label=None, fill=NAVY,
            edge=AMBER if best else TEAL, lw=2.0 if best else 1.4)
        text(ax, x + 0.47, base + hb + 0.20, '%.4f' % r['rms'], size=9.3,
             color=AMBER if best else GREY_L, glowing=False)
        text(ax, x + 0.47, base - 0.32, 'n = %d' % r['n'], size=10,
             color=TEAL_L, glowing=False)
        text(ax, x + 0.47, base - 0.62, 'alpha %.2f' % r['best_alpha'], size=9,
             color=GREY_L, glowing=False)
    x = 0.95 + len(rows) * 1.28
    hb = h * mc['rms'] / top
    box(ax, x, base, 0.95, hb, label=None, fill=NAVY, edge=CYAN, lw=1.4)
    text(ax, x + 0.47, base + hb + 0.20, '%.4f' % mc['rms'], size=9.3,
         color=GREY_L, glowing=False)
    text(ax, x + 0.47, base - 0.32, 'all of it', size=10, color=CYAN,
         glowing=False)
    text(ax, x + 0.47, base - 0.62, '(MC, alpha %.2f)' % mc['best_alpha'],
         size=9, color=GREY_L, glowing=False)
    text(ax, 5.5, 0.38, 'walk, %d episodes, each column given its own best step '
         'size; standard error per column runs %.4f to %.4f'
         % (NSTEP_EPISODES, min(r['sem'] for r in NSTEP),
            max(r['sem'] for r in NSTEP)), size=10.8, color=CYAN)
    save(fig, os.path.join(HERE, 'day74_3.png'))


def fig4():
    """The lambda sweep, with the unstable end marked."""
    fig, ax = canvas(11.0, 5.8, xlim=(0, 11.0), ylim=(0.05, 5.9))
    text(ax, 5.5, 5.55, 'lambda: every n-step return at once, weighted',
         size=14)
    top = max(r['rms'] for r in LAMS) * 1.12
    base, h = 1.55, 2.80
    for i, r in enumerate(LAMS):
        x = 0.95 + i * 1.40
        hb = h * r['rms'] / top
        bad = r['step sizes that diverged'][0] != '0'
        best = r['rms'] == min(q['rms'] for q in LAMS)
        box(ax, x, base, 1.05, hb, label=None, fill=NAVY,
            edge=RED if bad else (AMBER if best else TEAL),
            lw=2.0 if (best or bad) else 1.4)
        text(ax, x + 0.52, base + hb + 0.20, '%.4f' % r['rms'], size=9.3,
             color=AMBER if best else GREY_L, glowing=False)
        text(ax, x + 0.52, base - 0.32, 'lambda %.2f' % r['lambda'], size=9.6,
             color=TEAL_L, glowing=False)
        if bad:
            text(ax, x + 0.52, base - 0.64, r['step sizes that diverged'],
                 size=9, color=RED, glowing=False)
            text(ax, x + 0.52, base - 0.92, 'diverged', size=9, color=RED,
                 glowing=False)
    text(ax, 5.5, 0.48, 'lambda = 0 is TD(0); offline, lambda = 1 is exactly '
         'Monte Carlo - but online accumulating traces make it unstable',
         size=10.6, color=CYAN)
    text(ax, 5.5, 0.18, 'walk, %d episodes; standard error of each column is '
         'between %.4f and %.4f' % (NSTEP_EPISODES, min(r['sem'] for r in LAMS),
                                    max(r['sem'] for r in LAMS)),
         size=10.2, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day74_4.png'))


def fig5():
    """The A/B batch: same eight episodes, two answers."""
    fig, ax = canvas(11.0, 5.6, xlim=(0, 11.0), ylim=(0.3, 5.9))
    text(ax, 5.5, 5.45, 'the same eight episodes, two different answers',
         size=14)
    lines = ['A, 0  ->  B, 0'] + ['B, 1'] * 6 + ['B, 0']
    for i, ln in enumerate(lines):
        y = 4.55 - i * 0.44
        col = AMBER if i == 0 else GREY_L
        text(ax, 2.35, y, ln, size=10.5, color=col, glowing=False)
    region(ax, 1.15, 1.20, 2.4, 3.75, label=None)
    text(ax, 2.35, 0.95, 'the data', size=10, color=GREY_L, glowing=False)

    rows = [('batch Monte Carlo', 'fit the returns that were seen',
             'V(A) = %.2f' % AB['mc']['A'], 'V(B) = %.2f' % AB['mc']['B'], RED),
            ('batch TD(0)', 'fit the transitions that were seen',
             'V(A) = %.2f' % AB['td']['A'], 'V(B) = %.2f' % AB['td']['B'], TEAL_L)]
    for i, (name, how, va, vb, col) in enumerate(rows):
        y = 3.35 - i * 1.35
        box(ax, 4.25, y, 6.3, 1.05, label=None, fill=NAVY, edge=col, lw=1.5)
        text(ax, 4.50, y + 0.72, name, size=11.5, color=col, ha='left',
             glowing=False)
        text(ax, 4.50, y + 0.38, how, size=10, color=GREY_L, ha='left',
             glowing=False)
        text(ax, 8.60, y + 0.72, va, size=11, color=col, ha='left', glowing=False)
        text(ax, 8.60, y + 0.38, vb, size=11, color=GREY_L, ha='left',
             glowing=False)
    text(ax, 5.5, 0.55, 'A was seen once and that episode paid 0; A always went '
         'to B, and B pays %.2f on average' % AB['td']['B'], size=11.5,
         color=CYAN)
    save(fig, os.path.join(HERE, 'day74_5.png'))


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
