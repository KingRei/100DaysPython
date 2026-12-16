"""Figures for Day 79.  Every number is read from actor_critic.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))
from diagram_style import *            # noqa: E402,F403
import actor_critic as D               # noqa: E402

OUT = lambda name: os.path.join(HERE, name)   # noqa: E731

TH = D.warm(10)
EX = D.evaluate(TH)
VSTAR = float(D.value_iteration()[D.START_ID])
VMID = D.critic(TH, err=0.05, seed=0)
BIAS = D.bias_study(TH)
TR = D.tradeoff(TH, VMID, D.LAMS, n=30_000, seed=1)
# Day 78's own two rows, recomputed here so the overview figure quotes the
# right number against the right weight: plain G_t is the expensive one.
RTG_EPISODES = D.tradeoff(TH, np.zeros(D.N_S), (1.0,), n=30_000,
                          seed=1)['rows'][0]['episodes']
MC_EPISODES = TR['rows'][-1]['episodes']          # the lambda = 1 column


def lead():
    """day79_lead: actor, critic, and the dial between them."""
    fig, ax = canvas(11.8, 7.6, xlim=(0, 11.8), ylim=(0, 7.6))
    text(ax, 5.9, 7.26, 'A2C: an actor pushed by a number the critic helps '
         'build', color=TEAL_L, size=16)

    # the loop
    box(ax, 0.35, 5.35, 2.15, 1.05, label='actor\n$\\pi_\\theta(a\\,|\\,s)$')
    box(ax, 3.20, 5.35, 2.15, 1.05, label='run N episodes')
    box(ax, 6.05, 5.35, 2.15, 1.05, label='critic\n$V_\\phi(s)$')
    box(ax, 8.90, 5.35, 2.55, 1.05,
        label='$\\theta \\leftarrow \\theta + \\alpha\\,\\hat A_t\\,'
              '\\nabla\\log\\pi$')
    for x0, x1 in ((2.55, 3.15), (5.40, 6.00), (8.25, 8.85)):
        arrow(ax, (x0, 5.875), (x1, 5.875))
    ax.plot([10.175, 10.175, 1.425], [5.30, 4.88, 4.88], color=TEAL, lw=1.6,
            zorder=2)
    arrow(ax, (1.425, 4.88), (1.425, 5.32))
    text(ax, 5.8, 4.60, 'and the critic is fitted towards the same number it '
         'just helped produce', color=GREY_L, size=11.5)

    region(ax, 0.35, 2.55, 11.10, 1.75)
    text(ax, 5.9, 3.86,
         r'$\delta_t \;=\; r_t + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$'
         r'$\qquad\qquad$'
         r'$\hat A_t \;=\; \delta_t + \gamma\lambda\,\hat A_{t+1}$',
         color=TEAL_L, size=16)
    text(ax, 5.9, 3.12, 'one line of arithmetic, and one dial', color=TEAL,
         size=12.5)
    text(ax, 5.9, 2.74, 'Day 78 is the right-hand end of it: at $\\lambda=1$ '
         'the recursion collapses to $G_t - V_\\phi(s_t)$', color=GREY_L,
         size=11.5)

    # the dial
    y = 1.55
    ax.plot([1.30, 10.50], [y, y], color=GREY_L, lw=2.0, zorder=2)
    for x, lam, lab, col in ((1.30, '0', 'one step', AMBER),
                             (5.90, '0.9', 'a weighted blend', TEAL),
                             (10.50, '1', 'the whole return', TEAL_L)):
        node(ax, x, y, '', r=0.13, fill=col, edge=col)
        text(ax, x, y + 0.42, '$\\lambda = %s$' % lam, color=col, size=13)
        text(ax, x, y - 0.40, lab, color=col, size=11.5)
    text(ax, 2.40, 0.78, 'cheap, and biased by however\nwrong the critic is',
         color=AMBER, size=11)
    text(ax, 9.40, 0.78, 'unbiased however wrong\nthe critic is, and noisy',
         color=TEAL_L, size=11)
    text(ax, 5.90, 0.20, 'the dial is the trade, and where it should sit is a '
         'property of the critic, not of the algorithm', color=RED, size=11.5)
    save(fig, OUT('day79_lead.png'))


def overview():
    """day79_overview: what the weight has been, three days running."""
    fig, ax = canvas(11.2, 5.35, xlim=(0, 11.2), ylim=(0.55, 5.9))
    text(ax, 5.6, 5.62, 'the same gradient, three choices of weight',
         color=TEAL_L, size=16)
    text(ax, 5.6, 5.18, r'$\hat g \;=\; \sum_t\; w_t\; '
         r'\nabla_\theta \log \pi_\theta(a_t\,|\,s_t)$', color=TEAL, size=15)

    rows = [('Day 78', '$w_t = G_t$',
             'the return actually collected', GREY_L,
             'unbiased, and it took %.0f episodes' % RTG_EPISODES),
            ('Day 78', '$w_t = G_t - b(s_t)$',
             'minus what that square is usually worth', TEAL,
             'the same answer in %.0f' % MC_EPISODES),
            ('today', '$w_t = \\hat A_t$',
             'built from what the critic predicts', AMBER,
             'less spread again - and now it can be wrong')]
    for i, (day, formula, gloss, col, note) in enumerate(rows):
        y = 3.95 - i * 1.30
        text(ax, 0.95, y + 0.33, day, color=GREY_L, size=11, ha='left')
        box(ax, 1.95, y, 3.05, 0.80, label=None, edge=col, lw=1.8)
        text(ax, 3.475, y + 0.40, formula, color=col, size=14, glowing=False)
        text(ax, 5.25, y + 0.52, gloss, color=TEAL, size=11.5, ha='left')
        text(ax, 5.25, y + 0.18, note, color=GREY_L, size=11, ha='left')
    text(ax, 5.6, 0.85, 'every row is the same line of code with a '
         'different number in w', color=GREY_L, size=11.5)
    save(fig, OUT('day79_overview.png'))


def bias_fig():
    """day79_0: the exact bias, as a function of lambda, for three critics."""
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor('none')
    for sp in ax.spines.values():
        sp.set_color(TEAL)
    ax.tick_params(colors=TEAL, labelsize=9)
    lams = BIAS['lams']
    x = np.arange(len(lams))
    cols = [TEAL_L, AMBER, RED]
    for r, c in zip(BIAS['rows'], cols):
        ax.plot(x, r['rel'], 'o-', color=c, lw=1.8,
                label='critic rms error %.2f' % r['critic_rms'])
        for i, v in enumerate(r['rel']):
            if v > 0.02:
                ax.text(i, v + 0.04, '%.2f' % v, ha='center', color=c,
                        fontsize=8.5)
    ax.axhline(1.0, color=GREY_L, lw=1.0, ls='--')
    ax.text(1.05, 1.04, 'as big as the gradient itself', ha='left',
            color=GREY_L, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(['%g' % l for l in lams], color=TEAL)
    ax.set_xlabel('lambda', color=TEAL, fontsize=10)
    ax.set_ylabel('how far the expected gradient moves\n(as a fraction of '
                  '|grad J|)', color=TEAL, fontsize=9)
    ax.set_title('the bias, computed rather than sampled', color=TEAL_L,
                 fontsize=11)
    ax.set_ylim(-0.06, 1.22)
    leg = ax.legend(fontsize=8.5, frameon=False, loc='center right')
    for t in leg.get_texts():
        t.set_color(TEAL)
    ax.annotate('exactly zero for every critic', xy=(len(lams) - 1, 0.0),
                xytext=(len(lams) - 1.9, 0.30), color=TEAL_L, fontsize=9,
                arrowprops=dict(arrowstyle='-|>', color=TEAL_L, lw=1.2))
    fig.tight_layout()
    save(fig, OUT('day79_0.png'))


def tradeoff_fig():
    """day79_1: bias against spread, and what the pair costs."""
    rows = TR['rows']
    x = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)

    a1.plot(x, [r['rel_bias'] for r in rows], 'o-', color=RED, lw=1.8,
            label='bias / |grad J|  (exact)')
    a1.set_ylabel('bias / |grad J|', color=RED, fontsize=9)
    a1.tick_params(axis='y', colors=RED)
    b1 = a1.twinx()
    b1.set_facecolor('none')
    b1.plot(x, [r['rel_sd'] for r in rows], 's--', color=TEAL_L, lw=1.6,
            label='spread / |grad J|  (sampled)')
    b1.set_ylabel('spread / |grad J|', color=TEAL_L, fontsize=9)
    b1.tick_params(axis='y', colors=TEAL_L)
    for sp in b1.spines.values():
        sp.set_color(TEAL)
    a1.set_xticks(x)
    a1.set_xticklabels(['%g' % r['lam'] for r in rows], color=TEAL)
    a1.set_xlabel('lambda', color=TEAL, fontsize=10)
    a1.set_title('the two halves move opposite ways', color=TEAL_L,
                 fontsize=10.5)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = b1.get_legend_handles_labels()
    leg = a1.legend(h1 + h2, l1 + l2, fontsize=8, frameon=False,
                    loc='upper center')
    for t in leg.get_texts():
        t.set_color(TEAL)

    eps = [r['episodes'] for r in rows]
    a2.bar(x, eps, color=[AMBER if e == min(eps) else TEAL for e in eps],
           width=0.62)
    for i, e in enumerate(eps):
        a2.text(i, e + 4, '%.0f' % e, ha='center', color=TEAL, fontsize=9)
    a2.set_xticks(x)
    a2.set_xticklabels(['%g' % r['lam'] for r in rows], color=TEAL)
    a2.set_xlabel('lambda', color=TEAL, fontsize=10)
    a2.set_ylabel('episodes before the estimate is\nwithin one gradient-length',
                  color=TEAL, fontsize=9)
    a2.set_ylim(0, max(eps) * 1.22)
    a2.set_title('what the pair costs, at this critic', color=TEAL_L,
                 fontsize=10.5)
    fig.tight_layout()
    save(fig, OUT('day79_1.png'))


def learning_fig():
    """day79_2: A2C with a critic it has to learn as it goes."""
    ls = D.learning_study()
    rows = ls['rows']
    x = np.arange(len(rows))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)

    for r in rows:
        col = RED if r['lam'] == 1.0 else TEAL
        a1.plot(ls['lrs'], r['sweep'], 'o-', color=col, lw=1.4, alpha=0.9,
                label=('lambda = 1' if r['lam'] == 1.0
                       else ('lambda < 1' if r['lam'] == 0.0 else None)))
    a1.set_xscale('log')
    a1.set_ylim(-0.45, 0.85)
    a1.set_xlabel('step size', color=TEAL, fontsize=9)
    a1.set_ylabel('mean J, 4 tuning seeds', color=TEAL, fontsize=9)
    a1.set_title('each lambda picks its own step', color=TEAL_L, fontsize=10.5)
    leg = a1.legend(fontsize=8.5, frameon=False, loc='lower left')
    for t in leg.get_texts():
        t.set_color(TEAL)

    for i, r in enumerate(rows):
        col = RED if r['lam'] == 1.0 else TEAL
        a2.scatter([i] * len(r['js']), r['js'], color=col, s=22, zorder=3)
        a2.plot([i - 0.25, i + 0.25], [r['median']] * 2, color=col, lw=2.4)
        a2.text(i, 0.318, 'lr %g' % r['lr'], ha='center', color=GREY_L,
                fontsize=8)
    a2.axhline(VSTAR, color=GREY_L, lw=1.0, ls='--')
    a2.text(len(rows) - 1, VSTAR + 0.008, 'the ceiling, %.4f' % VSTAR,
            ha='right', color=GREY_L, fontsize=8.5)
    a2.set_xticks(x)
    a2.set_xticklabels(['%g' % r['lam'] for r in rows], color=TEAL)
    a2.set_xlabel('lambda', color=TEAL, fontsize=10)
    a2.set_ylabel('exact J after %d episodes' % ls['episodes'], color=TEAL,
                  fontsize=9)
    a2.set_ylim(0.300, 0.780)
    a2.set_title('8 fresh seeds, at its own step size', color=TEAL_L,
                 fontsize=10.5)
    fig.tight_layout()
    save(fig, OUT('day79_2.png'))


def truncation_fig():
    """day79_3: a clock is not the world ending."""
    tcs = D.truncation_study(TH, VMID, n=12_000)
    rows = tcs['rows']
    labels = ['none' if r['limit'] is None else str(r['limit']) for r in rows]
    x = np.arange(len(rows))
    g = tcs['gnorm']
    fig, ax = plt.subplots(figsize=(8.8, 4.0), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor('none')
    for sp in ax.spines.values():
        sp.set_color(TEAL)
    ax.tick_params(colors=TEAL, labelsize=9)
    ok = [r['bias_ok'] / g for r in rows]
    bug = [r['bias_bug'] / g for r in rows]
    ax.bar(x - 0.19, ok, width=0.36, color=TEAL,
           label='the value of the cut-off added back')
    ax.bar(x + 0.19, bug, width=0.36, color=RED,
           label='treated as if the world had ended')
    for i in range(len(rows)):
        ax.text(i - 0.19, ok[i] + 0.02, '%.2f' % ok[i], ha='center',
                color=TEAL, fontsize=9)
        ax.text(i + 0.19, bug[i] + 0.02, '%.2f' % bug[i], ha='center',
                color=RED, fontsize=9)
    floor = [r for r in rows if r['limit'] is None][0]['bias_ok'] / g
    ax.axhline(floor, color=GREY_L, lw=1.0, ls='--')
    ax.text(len(rows) - 0.52, floor + 0.03, 'the floor of the measurement',
            ha='right', color=GREY_L, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(['%s\n%.0f%% cut off' % (l, 100 * r['cut'])
                        for l, r in zip(labels, rows)], color=TEAL,
                       fontsize=8.5)
    ax.set_xlabel('the clock', color=TEAL, fontsize=10)
    ax.set_ylabel('bias / |grad J|', color=TEAL, fontsize=9)
    ax.set_ylim(0, max(bug) * 1.30)
    ax.set_title('cutting an episode on a clock, with and without the one '
                 'missing term', color=TEAL_L, fontsize=10.5)
    leg = ax.legend(fontsize=8.5, frameon=False, loc='upper right')
    for t in leg.get_texts():
        t.set_color(TEAL)
    fig.tight_layout()
    save(fig, OUT('day79_3.png'))


def dials_fig():
    """day79_4: one dial changes the estimator, the other the question."""
    gl = D.gamma_vs_lambda(TH)
    fig, ax = canvas(11.0, 5.3, xlim=(0, 11.0), ylim=(0.15, 5.45))
    text(ax, 5.5, 5.28, 'two dials that look alike and are not', color=TEAL_L,
         size=15)

    region(ax, 0.30, 3.05, 10.4, 1.75)
    text(ax, 0.62, 4.52, 'lambda', color=AMBER, size=13, ha='left')
    text(ax, 5.6, 4.52, 'a property of the estimator', color=GREY_L, size=11)
    text(ax, 5.5, 3.95, 'with a correct critic every value from 0 to 1 gives '
         'the same expected gradient', color=TEAL, size=12)
    text(ax, 5.5, 3.45, 'largest disagreement over lambda = 0, 0.3, 0.6, 0.9, '
         '1:   %.1e' % gl['lam_gap'], color=TEAL_L, size=12.5)

    region(ax, 0.30, 0.45, 10.4, 2.30)
    text(ax, 0.62, 2.47, 'gamma', color=AMBER, size=13, ha='left')
    text(ax, 5.6, 2.47, 'a property of the question', color=GREY_L, size=11)
    for i, r in enumerate(gl['rows']):
        y = 1.90 - i * 0.40
        text(ax, 1.70, y, 'gamma = %-5g' % r['gamma'], color=TEAL, size=11.5,
             ha='left', glowing=False)
        text(ax, 4.10, y, 'V*(start) = %+.4f' % r['V_start'], color=TEAL,
             size=11.5, ha='left', glowing=False)
        text(ax, 7.00, y, '  '.join(r['policy']), color=AMBER, size=12.5,
             ha='left', glowing=False)
    text(ax, 5.5, 0.22, '%d different optimal policies in %d rows - an '
         'impatient discount answers a different question'
         % (gl['distinct_policies'], len(gl['rows'])), color=RED, size=11.5)
    save(fig, OUT('day79_4.png'))


def mixture_fig():
    """day79_5: what lambda is actually weighting."""
    fig, ax = plt.subplots(figsize=(8.6, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor('none')
    for sp in ax.spines.values():
        sp.set_color(TEAL)
    ax.tick_params(colors=TEAL, labelsize=9)
    ns = np.arange(1, 16)
    for lam, col in ((0.5, AMBER), (0.9, TEAL), (0.95, TEAL_L)):
        w = (1 - lam) * lam ** (ns - 1)
        ax.plot(ns, w, 'o-', color=col, lw=1.6,
                label='lambda = %g' % lam)
    ax.set_xlabel('n, the number of real rewards in the estimate', color=TEAL,
                  fontsize=10)
    ax.set_ylabel('weight on the n-step advantage', color=TEAL, fontsize=9)
    ax.set_title('GAE is a weighted average over every n-step estimator at '
                 'once', color=TEAL_L, fontsize=10.5)
    gap = max(float(np.abs(D.lambda_advantage(TH, VMID, l)
                           - D.gae_is_a_mixture(TH, VMID, l)).max())
              for l in (0.5, 0.9))
    ax.text(0.97, 0.72, 'checked against the recursion:\nlargest disagreement '
            '%.0e' % gap, transform=ax.transAxes, ha='right', color=GREY_L,
            fontsize=8.5)
    leg = ax.legend(fontsize=8.5, frameon=False, loc='upper right')
    for t in leg.get_texts():
        t.set_color(TEAL)
    fig.tight_layout()
    save(fig, OUT('day79_5.png'))


if __name__ == '__main__':
    lead()
    overview()
    bias_fig()
    tradeoff_fig()
    learning_fig()
    truncation_fig()
    dials_fig()
    mixture_fig()
    print('figures written')
