"""Figures for Day 78.  Every number is read from policy_gradient.py."""
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                             '..', 'tools'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from diagram_style import *            # noqa: E402,F403
import policy_gradient as D            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = lambda name: os.path.join(HERE, name)   # noqa: E731

TH = D.warm(10)
EX = D.evaluate(TH)
STATS = D.grad_stats(TH, n=30_000, seed=1)
VSTAR = D.value_iteration()[D.START_ID]


def lead():
    """day78_lead: one pass of REINFORCE, and the three choices of weight."""
    fig, ax = canvas(11.6, 7.4, xlim=(0, 11.6), ylim=(0, 7.4))

    text(ax, 5.8, 7.00, 'REINFORCE: one pass', color=TEAL_L, size=17)

    # --- the loop ----------------------------------------------------
    box(ax, 0.25, 5.05, 2.05, 1.05, label='policy\n$\\pi_\\theta(a\\,|\\,s)$')
    box(ax, 3.05, 5.05, 2.05, 1.05, label='run N episodes')
    box(ax, 5.85, 5.05, 2.25, 1.05, label='weight each step')
    box(ax, 8.85, 5.05, 2.45, 1.05, label='ascend\n$\\theta \\leftarrow \\theta + \\alpha\\,\\hat g$')
    for x0, x1 in ((2.35, 3.0), (5.15, 5.8), (8.15, 8.8)):
        arrow(ax, (x0, 5.575), (x1, 5.575))
    # feedback edge, routed under the row
    ax.plot([10.075, 10.075, 1.275], [5.05, 4.58, 4.58], color=TEAL, lw=1.6,
            solid_capstyle='butt', zorder=2)
    arrow(ax, (1.275, 4.58), (1.275, 5.02))
    text(ax, 5.675, 4.30, 'the next batch comes from the new policy - '
                          'the old one is spent', color=GREY_L, size=12)

    text(ax, 3.05 + 1.025, 6.32,
         '$s_0, a_0, r_1, \\dots, s_{T-1}, a_{T-1}, r_T$', color=TEAL,
         size=12, va='bottom')

    # --- the estimator ----------------------------------------------
    region(ax, 0.25, 2.30, 11.05, 1.85, label=None)
    text(ax, 5.775, 3.84,
         r'$\hat g \;=\; \frac{1}{N}\sum_{\mathrm{episodes}}\;\sum_t\;'
         r'w_t \; \nabla_\theta \log \pi_\theta(a_t\,|\,s_t)$',
         color=TEAL_L, size=17)
    text(ax, 5.775, 3.05,
         'the weight $w_t$ says how good that step was;  '
         r'$\nabla \log \pi$ says which way to push',
         color=TEAL, size=12.5)
    text(ax, 5.775, 2.63,
         'nothing inside the environment is ever differentiated - '
         'the reward is only ever read', color=GREY_L, size=12)

    # --- the three weights ------------------------------------------
    opts = [
        (0.25, '$w_t = G_0$', 'the whole episode', 'every step gets the\nsame number', GREY_L),
        (4.05, '$w_t = G_t$', 'reward to go', 'drops what happened\nbefore step t', TEAL),
        (7.85, '$w_t = G_t - b(s_t)$', 'with a baseline',
         'better than usual,\nnot just positive', AMBER),
    ]
    for x, formula, name, note, col in opts:
        box(ax, x, 0.95, 3.45, 1.08, label=None, edge=col, lw=2.0)
        text(ax, x + 1.725, 1.72, formula, color=col, size=15,
             glowing=False)
        text(ax, x + 1.725, 1.26, name, color=col, size=13, glowing=False)
        text(ax, x + 1.725, 0.52, note, color=GREY_L, size=11.5)
        arrow(ax, (x + 1.725, 2.28), (x + 1.725, 2.09), color=col, lw=1.5)

    text(ax, 5.775, 0.12,
         'all three are unbiased; subtract anything that looks at $a_t$ '
         'and the estimate loses its mean entirely', color=RED, size=11.5)
    save(fig, OUT('day78_lead.png'))


def overview():
    """day78_overview: what changed, in one picture."""
    fig, ax = canvas(11.0, 6.0, xlim=(0, 11.0), ylim=(0, 6.0))
    text(ax, 5.5, 5.72, 'two ways to end up with a policy', color=TEAL_L,
         size=16)

    xs = [1.5, 4.6, 7.7]
    # value route
    region(ax, 0.3, 3.55, 10.4, 1.70)
    text(ax, 0.62, 4.98, 'Day 73 - 77', color=GREY_L, size=12, ha='left')
    for x, lab in zip(xs, ['learn $Q(s,a)$', '$\\arg\\max_a$', 'a policy']):
        box(ax, x, 3.85, 2.2, 0.92, label=lab)
    for x in xs[:2]:
        arrow(ax, (x + 2.25, 4.31), (x + 3.05, 4.31))
    text(ax, 5.5, 3.30,
         'the policy is a by-product: it exists only where an argmax over '
         'actions can be taken', color=GREY_L, size=11.5)

    # policy route
    region(ax, 0.3, 1.15, 10.4, 1.70)
    text(ax, 0.62, 2.58, 'today', color=GREY_L, size=12, ha='left')
    for x, lab in zip(xs, ['a policy\n$\\pi_\\theta$', 'score it:  $J(\\theta)$',
                           '$\\theta + \\alpha\\,\\nabla J$']):
        box(ax, x, 1.45, 2.2, 0.92, label=lab)
    for x in xs[:2]:
        arrow(ax, (x + 2.25, 1.91), (x + 3.05, 1.91))
    ax.plot([8.8, 8.8, 2.6], [1.42, 1.22, 1.22], color=TEAL, lw=1.6,
            zorder=2)
    arrow(ax, (2.6, 1.22), (2.6, 1.42))
    text(ax, 5.5, 0.88,
         'the policy is the thing being optimised, and a score is all it '
         'ever needs', color=AMBER, size=11.5)
    save(fig, OUT('day78_overview.png'))


def staircase():
    """day78_0: why the derivative has to move onto the log-probability."""
    sf = D.score_function_study(n=4000, seed=0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)
    fig.patch.set_alpha(0.0)

    # left: the sampled average as theta_0 moves, dice held fixed.
    # A narrow window, because that is the only way to see that the curve
    # is flat between jumps rather than smooth.
    rng = np.random.default_rng(0)
    u = rng.random(4000)
    centre = D.LOGITS[0]
    grid = np.linspace(centre - 0.0025, centre + 0.0025, 1200)
    vals = []
    for t0 in grid:
        th = D.LOGITS.copy()
        th[0] = t0
        e = np.exp(th - th.max())
        p = e / e.sum()
        a = np.searchsorted(np.cumsum(p), u)
        vals.append(D.PAYOFF[a].mean())
    a1.step(grid, vals, where='post', color=TEAL, lw=1.4)
    a1.axvline(centre, color=AMBER, lw=1.1, ls='--')
    a1.set_title('the sampled average, dice held fixed', color=TEAL_L,
                 fontsize=11)
    a1.set_xlabel(r'$\theta_0$  (a window of 0.005)', color=TEAL, fontsize=10)
    a1.set_ylabel('mean of f(a) over 4,000 draws', color=TEAL, fontsize=9)
    a1.text(0.03, 0.90, 'flat between jumps:\nthe derivative is 0 here,\n'
            'and undefined at the steps',
            transform=a1.transAxes, color=RED, fontsize=9.5, va='top')
    a1.ticklabel_format(useOffset=False)

    # right: the three answers
    labs = [r'$\theta_0$', r'$\theta_1$', r'$\theta_2$']
    x = np.arange(3)
    a2.bar(x - 0.26, sf['exact'], width=0.25, color=TEAL, label='exact')
    a2.bar(x, sf['est'], width=0.25, color=AMBER,
           label='score function, 4k draws')
    a2.bar(x + 0.26, sf['pathwise'], width=0.25, color=RED,
           label='differentiating the samples')
    a2.axhline(0.0, color=GREY_L, lw=0.8)
    for i in range(3):
        a2.annotate('0.0000', xy=(i + 0.26, 0.0), xytext=(i + 0.30, 0.09),
                    color=RED, fontsize=8,
                    arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.0))
    a2.set_xticks(x)
    a2.set_xticklabels(labs, color=TEAL)
    a2.set_ylim(-0.55, 0.62)
    a2.set_title(r'$dE[f]/d\theta$, three ways', color=TEAL_L, fontsize=11)
    leg = a2.legend(fontsize=8, frameon=False, loc='lower left')
    for t in leg.get_texts():
        t.set_color(TEAL)
    fig.tight_layout()
    save(fig, OUT('day78_0.png'))


def weights_fig():
    """day78_1: the five weights, as two bars each."""
    rows = STATS['rows']
    names = ['whole\nepisode', 'reward\nto go', '+ constant\nbaseline',
             '+ value\nbaseline', '+ action\nbaseline']
    n_star = [r['episodes_to_match'] for r in rows]
    up = [r['uphill_batch'] for r in rows]
    cols = [GREY_L, TEAL, AMBER, TEAL_L, RED]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)

    x = np.arange(5)
    a1.bar(x, n_star, color=cols, width=0.62)
    for i, v in enumerate(n_star):
        a1.text(i, v + 6, '%.0f' % v, ha='center', color=TEAL, fontsize=9)
    a1.set_xticks(x)
    a1.set_xticklabels(names, color=TEAL, fontsize=8)
    a1.set_title('episodes before the noise is as big as the gradient',
                 color=TEAL_L, fontsize=10)
    a1.set_ylim(0, max(n_star) * 1.18)
    a1.text(4, n_star[4] + 40, 'meaningless here:\nthis one has no mean',
            ha='center', color=RED, fontsize=8.5)

    a2.bar(x, up, color=cols, width=0.62)
    a2.axhline(0.5, color=GREY_L, lw=1.0, ls='--')
    for i, v in enumerate(up):
        a2.text(i, v + 0.02, '%.2f' % v, ha='center', color=TEAL, fontsize=9)
    a2.set_xticks(x)
    a2.set_xticklabels(names, color=TEAL, fontsize=8)
    a2.set_ylim(0, 1.12)
    a2.set_title('32 episodes: how often the estimate points uphill',
                 color=TEAL_L, fontsize=10)
    a2.text(0.985, 0.49, 'a coin', transform=a2.transAxes, color=GREY_L,
            fontsize=8.5, ha='right', va='top')
    fig.tight_layout()
    save(fig, OUT('day78_1.png'))


def knobs_fig():
    """day78_2: two knobs that change no answer."""
    toll = D.toll_study(TH, n=15_000)
    shifts = D.shift_study(TH, n=15_000)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)
        ax.set_yscale('log')
        ax.set_ylabel('episodes to match', color=TEAL, fontsize=9)

    c = [r['toll'] for r in toll]
    a1.plot(c, [r['whole'] for r in toll], 'o-', color=GREY_L, lw=1.6,
            label='whole episode')
    a1.plot(c, [r['rtg'] for r in toll], 'o-', color=TEAL, lw=1.6,
            label='reward to go')
    a1.plot(c, [r['base'] for r in toll], 'o--', color=AMBER, lw=1.6,
            label='+ value baseline')
    a1.set_xlabel('size of the coin flip paid at the start', color=TEAL,
                  fontsize=9)
    a1.set_title('noise that lands before the decision', color=TEAL_L,
                 fontsize=10)

    c2 = [r['shift'] for r in shifts]
    a2.plot(c2, [r['rtg'] for r in shifts], 'o-', color=TEAL, lw=1.6,
            label='reward to go')
    a2.plot(c2, [r['const'] for r in shifts], 'o-', color=AMBER, lw=1.6,
            label='+ constant baseline')
    a2.plot(c2, [r['value'] for r in shifts], 'o--', color=TEAL_L, lw=1.6,
            label='+ value baseline')
    a2.set_xlabel('constant added to every return', color=TEAL, fontsize=9)
    a2.set_title('a number that is the same for everyone', color=TEAL_L,
                 fontsize=10)
    for ax in (a1, a2):
        leg = ax.legend(fontsize=8, frameon=False, loc='upper left')
        for t in leg.get_texts():
            t.set_color(TEAL)
    fig.tight_layout()
    save(fig, OUT('day78_2.png'))


def saturation_fig():
    """day78_3: the push dies where it is needed."""
    rows = D.saturation_study()
    bad = [r for r in rows if r['which'] == 'on a bad action']
    good = [r for r in rows if r['which'] == 'on the good action']
    p = [r['p'] for r in bad]
    xi = np.arange(len(p))

    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor('none')
    for sp in ax.spines.values():
        sp.set_color(TEAL)
    ax.tick_params(colors=TEAL, labelsize=9)
    ax.plot(xi, [r['grad'] for r in bad], 'o-', color=RED, lw=1.8,
            label=r'$|dJ/d\theta|$ on the bad action')
    ax.plot(xi, [r['grad'] for r in good], 'o--', color=TEAL, lw=1.6,
            label=r'$|dJ/d\theta|$ on the good action')
    ax.set_xticks(xi)
    ax.set_xticklabels(['%g' % v for v in p], color=TEAL)
    ax.set_xlabel('probability the start square puts on that action',
                  color=TEAL, fontsize=10)
    ax.set_ylabel('size of the push', color=TEAL, fontsize=10)
    ax.set_ylim(0, 0.205)

    ax2 = ax.twinx()
    ax2.set_facecolor('none')
    ax2.plot(xi, [r['J'] for r in bad], 's:', color=AMBER, lw=1.5,
             label='J, committed to the bad action')
    ax2.set_ylabel('J', color=AMBER, fontsize=10)
    ax2.set_ylim(0, 0.84)
    ax2.tick_params(colors=AMBER, labelsize=9)
    for sp in ax2.spines.values():
        sp.set_color(TEAL)

    i = p.index(0.8)
    j = p.index(0.999)
    ax.annotate('%.0fx smaller push,\nand J has fallen to %.3f'
                % (bad[i]['grad'] / bad[j]['grad'], bad[j]['J']),
                xy=(xi[j], bad[j]['grad']), xytext=(0.30, 0.45),
                textcoords='axes fraction', color=RED, fontsize=9.5,
                arrowprops=dict(arrowstyle='-|>', color=RED, lw=1.2))
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    leg = ax.legend(h1 + h2, l1 + l2, fontsize=8.5, frameon=False,
                    loc='upper center', ncol=3, columnspacing=1.1)
    for t in leg.get_texts():
        t.set_color(TEAL)
    fig.tight_layout()
    save(fig, OUT('day78_3.png'))


def recovery_fig():
    """day78_4: re-routing around a mistake instead of fixing it."""
    rec = D.recovery_study()
    trained = D.evaluate(D.warm(400))['J']
    fig, ax = plt.subplots(figsize=(8.8, 4.1), dpi=140)
    fig.patch.set_alpha(0.0)
    ax.set_facecolor('none')
    for sp in ax.spines.values():
        sp.set_color(TEAL)
    ax.tick_params(colors=TEAL, labelsize=9)

    x = np.arange(3)
    med = [r['median'] for r in rec['rows']]
    fixed = [r['if_start_fixed'] for r in rec['rows']]
    only = [r['if_only_start_kept'] for r in rec['rows']]
    ax.bar(x - 0.18, med, width=0.34, color=TEAL, label='J it reached')
    ax.bar(x + 0.18, only, width=0.34, color=AMBER,
           label='J of this run\'s start square alone, everything else restored')
    for i in range(3):
        ax.text(i - 0.18, med[i] + 0.014, '%.3f' % med[i], ha='center',
                color=TEAL, fontsize=9)
        ax.text(i + 0.18, only[i] + 0.014, '%.3f' % only[i], ha='center',
                color=AMBER, fontsize=9)
    ax.axhline(trained, color=GREY_L, lw=1.1, ls='--')
    ax.text(-0.46, trained + 0.013, 'the trained policy (%.3f)' % trained,
            ha='left', color=GREY_L, fontsize=8.5)
    ax.text(0.5, 0.80, 'putting the start square back instead reads %.3f on '
            'every bar -\nthat column cannot tell the three apart'
            % rec['rows'][0]['if_start_fixed'],
            transform=ax.transAxes, ha='center', va='top', color=GREY_L,
            fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(['%s\n%.0f%% still on the wrong action'
                        % (lab, 100 * r['still_committed'])
                        for lab, r in zip(['no entropy bonus', 'bonus 0.01',
                                           'bonus 0.05'], rec['rows'])],
                       color=TEAL, fontsize=8.5)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel('exact J', color=TEAL, fontsize=9)
    ax.set_title('starting 99%% committed to the wrong action (J = %.4f)'
                 % rec['J0'], color=TEAL_L, fontsize=10.5)
    leg = ax.legend(fontsize=8.5, frameon=False, loc='upper left')
    for t in leg.get_texts():
        t.set_color(TEAL)
    fig.tight_layout()
    save(fig, OUT('day78_4.png'))


def staleness_fig():
    """day78_5: reuse looks fatal until the step size is controlled."""
    sl = D.staleness_study()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)

    d = sl['drift'][:-1]
    a1.plot([x['step'] for x in d], [x['cos'] for x in d], 'o-', color=TEAL,
            lw=1.6)
    a1.set_ylim(0.9, 1.0)
    a1.set_xlabel('updates taken on the same 4,000 episodes', color=TEAL,
                  fontsize=9)
    a1.set_ylabel('cosine with the true gradient', color=TEAL, fontsize=9)
    a1.set_title('the batch going stale: %.3f -> %.3f'
                 % (d[0]['cos'], d[-1]['cos']), color=TEAL_L, fontsize=10)

    x = np.arange(len(sl['runs']))
    a2.bar(x - 0.19, [max(0, r['median']) for r in sl['runs']], width=0.36,
           color=RED, label='lr held at %g' % sl['lr'])
    a2.bar(x + 0.19, [r['median_small'] for r in sl['runs']], width=0.36,
           color=TEAL, label='lr divided by k')
    a2.set_xticks(x)
    a2.set_xticklabels(['k = %d' % r['reuse'] for r in sl['runs']],
                       color=TEAL, fontsize=9)
    a2.set_ylabel('median J after 1,200 episodes', color=TEAL, fontsize=9)
    a2.set_ylim(0, 1.04)
    a2.set_title('k passes over every batch', color=TEAL_L, fontsize=10)
    leg = a2.legend(fontsize=8.5, frameon=False, loc='upper left', ncol=2,
                    columnspacing=1.0)
    for t in leg.get_texts():
        t.set_color(TEAL)
    a2.text(0.5, 0.80, 'at the same total distance, reuse\nstill costs '
            '%.3f by k = %d' % (sl['runs'][0]['median_small']
                                - sl['runs'][-1]['median_small'],
                                sl['runs'][-1]['reuse']),
            transform=a2.transAxes, ha='center', va='top', color=AMBER,
            fontsize=8.5)
    fig.tight_layout()
    save(fig, OUT('day78_5.png'))


def learning_fig():
    """day78_6: what it looks like as a learning curve."""
    ls = D.learning_study()
    plain = {r['key']: r for r in ls['plain']}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=140)
    fig.patch.set_alpha(0.0)
    for ax in (a1, a2):
        ax.set_facecolor('none')
        for sp in ax.spines.values():
            sp.set_color(TEAL)
        ax.tick_params(colors=TEAL, labelsize=9)

    cols = dict(whole=GREY_L, rtg=TEAL, const=AMBER, value=TEAL_L, action=RED)
    for k in D.VKEYS:
        a1.plot(ls['plain_lrs'], plain[k]['sweep'], 'o-', color=cols[k],
                lw=1.5, label=D.VLABEL[k].replace('+ ', ''))
    a1.set_xscale('log')
    a1.set_xlabel('step size', color=TEAL, fontsize=9)
    a1.set_ylabel('mean J, 4 tuning seeds', color=TEAL, fontsize=9)
    a1.set_title('each weight tolerates a different step', color=TEAL_L,
                 fontsize=10)
    a1.set_ylim(-2.6, 2.6)
    leg = a1.legend(fontsize=7.5, frameon=False, loc='upper center', ncol=2,
                    columnspacing=1.0)
    for t in leg.get_texts():
        t.set_color(TEAL)

    order = ['whole', 'rtg', 'const', 'value']
    for i, k in enumerate(order):
        js = plain[k]['js']
        a2.scatter([i] * len(js), js, color=cols[k], s=22, zorder=3)
        a2.plot([i - 0.25, i + 0.25], [plain[k]['median']] * 2,
                color=cols[k], lw=2.2)
    a2.set_xticks(range(4))
    a2.set_xticklabels(['whole\nepisode', 'reward\nto go', '+ const\nbaseline',
                        '+ value\nbaseline'], color=TEAL, fontsize=8)
    a2.set_ylabel('exact J after 1,200 episodes', color=TEAL, fontsize=9)
    a2.set_title('8 seeds each, at its own best step size', color=TEAL_L,
                 fontsize=10)
    a2.set_ylim(0.45, 0.78)
    a2.text(0.02, 0.05, 'column one is uniformly slower;\nthe low dots in '
            'columns three and four\nare a different failure',
            transform=a2.transAxes, color=GREY_L, fontsize=8)
    fig.tight_layout()
    save(fig, OUT('day78_6.png'))


def grid_fig():
    """day78_7: the world, and what a policy looks like on it."""
    fig, ax = canvas(10.0, 5.65, xlim=(0, 10.0), ylim=(0, 5.65))
    ex = D.evaluate(D.warm(400))
    text(ax, 2.35, 4.76, 'the grid', color=TEAL_L, size=14)
    text(ax, 7.3, 4.76, 'what the policy stores', color=TEAL_L, size=14)
    text(ax, 5.0, 5.42, "Russell & Norvig's 4x3 world, AIMA figure 17.1",
         color=GREY_L, size=11.5)
    text(ax, 5.0, 5.10, 'one difference: the step cost is charged on the '
         'square you land on, so every value here sits 0.04 above the book',
         color=GREY_L, size=10)

    cw = 1.05
    for r in range(D.ROWS):
        for c in range(D.COLS):
            x = 0.4 + c * cw
            y = 3.25 - r * cw
            sq = (r, c)
            if sq in D.WALLS:
                box(ax, x, y, cw * 0.92, cw * 0.92, fill=GREY, edge=GREY_L)
                continue
            if sq == D.GOAL:
                box(ax, x, y, cw * 0.92, cw * 0.92, label='+1', edge=AMBER)
                continue
            if sq == D.TRAP:
                box(ax, x, y, cw * 0.92, cw * 0.92, label='-1', edge=RED)
                continue
            i = D.SID[sq]
            a = int(ex['pi'][i].argmax())
            box(ax, x, y, cw * 0.92, cw * 0.92,
                label=D.ARROWS[a], edge=TEAL,
                color=WHITE, size=17)
            if sq == D.START:
                text(ax, x + cw * 0.46, y - 0.17, 'start', color=TEAL,
                     size=10)
    text(ax, 2.35, 0.22, 'every step -0.04; the floor sends you sideways '
         '20% of the time (80/10/10)', color=GREY_L, size=10.5)

    # the parameter table
    x0, y0 = 5.4, 3.3
    labs = ['up', 'right', 'down', 'left']
    for j, lab in enumerate(labs):
        text(ax, x0 + 0.95 + j * 0.95, y0 + 0.28, lab, color=TEAL, size=10)
    rows_shown = [D.START, (1, 0), (0, 0)]
    for k, sq in enumerate(rows_shown):
        i = D.SID[sq]
        y = y0 - k * 0.72
        text(ax, x0 + 0.35, y - 0.3, str(sq), color=TEAL, size=10)
        for j in range(4):
            v = ex['pi'][i, j]
            box(ax, x0 + 0.55 + j * 0.95, y - 0.6, 0.8, 0.6,
                label='%.2f' % v, size=11,
                edge=AMBER if v > 0.5 else TEAL)
    text(ax, 7.3, 0.82, '%d squares x %d actions = %d numbers,'
         % (D.N_S, D.N_A, D.N_S * D.N_A), color=TEAL, size=11)
    text(ax, 7.3, 0.47, 'and J(theta) = %.4f against a best possible %.4f'
         % (ex['J'], VSTAR), color=GREY_L, size=11)
    save(fig, OUT('day78_7.png'))


if __name__ == '__main__':
    lead()
    overview()
    staircase()
    weights_fig()
    knobs_fig()
    saturation_fig()
    recovery_fig()
    staleness_fig()
    learning_fig()
    grid_fig()
    print('figures written')
