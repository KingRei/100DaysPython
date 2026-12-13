"""Figures for Day 71 - every number comes from importing environments.py."""
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import environments as E               # noqa: E402

EXACT = E.exact_values()
TRUNC = E.truncation_study(episodes=6000)
COUP = E.coupling_study(episodes=6000)
WRAP = E.wrapper_study()
BATCH = E.batching_table()
AUTO = E.autoreset_study()
STRAG = E.straggler_study()
RET = E.returns_study()


def episode(seed, time_limit):
    """One real episode, as a list of states, plus how it ended."""
    env = E.GridWorld(seed=seed, time_limit=time_limit)
    rng = E.policy_rng(seed)
    s, _ = env.reset()
    path = [s]
    while True:
        s, _, te, tr, _ = env.step(E.act(rng, s))
        path.append(s)
        if te or tr:
            return path, ('terminated' if te else 'truncated')


def find(kind, time_limit, want_len=None):
    for seed in range(400):
        p, how = episode(seed, time_limit)
        if how == kind and (want_len is None or len(p) <= want_len):
            return p
    raise RuntimeError(kind)


def grid(ax, x0, y0, cell=0.62, label_goal=True):
    """The 5x5 world, drawn once."""
    for r in range(E.SIZE):
        for c in range(E.SIZE):
            x = x0 + c * cell
            y = y0 + (E.SIZE - 1 - r) * cell
            if (r, c) in E.WALLS:
                box(ax, x, y, cell, cell, label=None, fill=GREY, edge=GREY_L,
                    lw=1.0)
            elif (r, c) == E.GOAL:
                box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=CYAN,
                    lw=2.0)
                if label_goal:
                    text(ax, x + cell / 2, y + cell * 0.78, 'goal', size=9.5,
                         color=CYAN, glowing=False)
            else:
                box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=TEAL,
                    lw=1.0)
    return lambda rc: (x0 + rc[1] * cell + cell / 2,
                       y0 + (E.SIZE - 1 - rc[0]) * cell + cell / 2)


def draw_path(ax, to_xy, path, color, lw=2.0):
    for a, b in zip(path, path[1:]):
        if a == b:
            continue
        ax.plot(*zip(to_xy(a), to_xy(b)), '-', color=color, lw=lw,
                solid_capstyle='round', zorder=5)
    ax.plot(*to_xy(path[0]), 'o', color=color, ms=5, zorder=6)


def loop():
    """The lead figure: the one loop everything in this part of the series
    sits in, with the wires labelled as the interface that carries them."""
    fig, ax = canvas(13.0, 7.5, xlim=(0, 13.0), ylim=(0.55, 8.05))
    text(ax, 6.5, 7.95, 'one action out, five things back - and that is the '
         'entire interface between an algorithm and a world', size=14)

    # the two boxes
    box(ax, 1.15, 5.95, 3.60, 1.10, label=None, fill=NAVY, edge=CYAN, lw=1.8)
    text(ax, 2.95, 6.69, 'the agent', size=12.5, color=CYAN, glowing=False)
    text(ax, 2.95, 6.33, 'a policy, and later a learner', size=9.6,
         color=GREY_L, glowing=False)
    box(ax, 8.25, 5.95, 3.60, 1.10, label=None, fill=NAVY, edge=TEAL_L,
        lw=1.8)
    text(ax, 10.05, 6.69, 'the world', size=12.5, color=TEAL_L,
         glowing=False)
    text(ax, 10.05, 6.33, 'env.step(action)', size=9.6, color=GREY_L,
         glowing=False)

    # action, across the top
    arrow(ax, (4.75, 6.82), (8.23, 6.82), color=AMBER, lw=2.0)
    text(ax, 6.50, 7.08, 'action', size=11, color=AMBER, glowing=False)
    text(ax, 6.50, 7.36, 'the one thing the agent controls', size=9.6,
         color=GREY_L, glowing=False)

    # the five-tuple, back along the bottom
    arrow(ax, (8.25, 6.20), (4.77, 6.20), color=TEAL, lw=2.0)
    text(ax, 6.50, 5.90, 'obs, reward, terminated, truncated, info', size=11,
         color=TEAL, glowing=False)

    rows = [('obs', 'what the policy is allowed to see next', CYAN),
            ('reward', 'one number, and the only definition of "better" '
             'there is', RED),
            ('terminated', 'the world itself ended the episode - there is no '
             'future to value', TEAL_L),
            ('truncated', 'the clock ended it instead - the future is still '
             'there, unmeasured', AMBER),
            ('info', 'everything that is not part of the decision problem', GREY_L)]
    for i, (name, gloss, col) in enumerate(rows):
        y = 5.10 - i * 0.52
        box(ax, 1.15, y - 0.20, 2.30, 0.44, label=None, fill=NAVY, edge=col,
            lw=1.3)
        text(ax, 2.30, y, name, size=10.2, color=col, glowing=False)
        text(ax, 3.65, y, gloss, size=10, color=GREY_L, ha='left',
             glowing=False)

    text(ax, 6.5, 2.14, 'those last two are one line apart and mean opposite '
         'things: merging them into a single `done` costs %.0fx the value '
         'error here' % (TRUNC[0]['err_bug'] / TRUNC[0]['err_correct']),
         size=10.4, color=AMBER, glowing=False)
    text(ax, 6.5, 1.78, 'when the observation is the whole state of the world '
         '- nothing hidden - this loop is a Markov decision process, and '
         'everything that follows assumes it', size=10.4, color=TEAL_L,
         glowing=False)
    text(ax, 6.5, 1.14, 'none of this is learning, and all of it changes the '
         'answer the learning arrives at', size=12.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day71_loop.png'))


def overview():
    """One picture for the whole article: what comes out, and what goes in."""
    fig, ax = canvas(12.6, 6.9, xlim=(0, 12.6), ylim=(0.95, 7.6))
    text(ax, 6.3, 7.25, 'the interface decides what the algorithm is even '
         'allowed to compute', size=14.5)

    # ---- left: the five-tuple
    text(ax, 3.1, 6.6, 'ONE STEP  -  what the environment answers', size=12.5,
         color=AMBER, glowing=False)
    box(ax, 0.45, 5.75, 5.3, 0.65, label=None, fill=NAVY, edge=AMBER, lw=1.6)
    text(ax, 3.1, 6.08, 'obs,  reward,  terminated,  truncated,  info',
         size=11.5, color=GREY_L, glowing=False)
    rows = [('two booleans, not one `done`',
             'terminated = the world ended;  truncated = the clock did'),
            ('%.0fx the value error if you merge them'
             % (TRUNC[0]['err_bug'] / TRUNC[0]['err_correct']),
             'and the start state flips sign: %+.3f against a true %+.3f'
             % (TRUNC[0]['start_bug'], TRUNC[0]['start_exact'])),
            ('wrappers compose, so their order is the algorithm',
             'clip after scale: return %+.2f;  before: %+.2f'
             % (WRAP[0]['reward_per_episode'], WRAP[1]['reward_per_episode'])),
            ('one seed for the policy and the world is not one seed',
             'the MDP quietly changes: %.3f against a true %.3f'
             % (COUP[1]['start_estimate'], COUP[1]['start_exact']))]
    for i, (big, small) in enumerate(rows):
        y = 4.95 - i * 0.82
        box(ax, 0.45, y, 5.3, 0.70, label=None, fill=NAVY, edge=AMBER, lw=1.3)
        text(ax, 0.68, y + 0.46, big, size=10.8, color=CYAN, ha='left',
             glowing=False)
        text(ax, 0.68, y + 0.17, small, size=9.3, color=GREY_L, ha='left',
             glowing=False)

    # ---- right: the rollout
    text(ax, 9.4, 6.6, 'ONE ROLLOUT  -  N copies stepped together', size=12.5,
         color=TEAL_L, glowing=False)
    n = BATCH[-1]['envs']
    for i in range(6):
        y = 5.95 - i * 0.26
        box(ax, 6.6, y, 1.5, 0.20, label=None, fill=NAVY,
            edge=TEAL if i < 5 else GREY, lw=1.2)
    text(ax, 7.35, 4.45, 'N = %d environments' % n, size=10.5, color=TEAL_L,
         glowing=False)
    arrow(ax, (8.25, 5.3), (9.15, 5.3), lw=1.6, color=TEAL_L, ms=9)
    box(ax, 9.2, 4.95, 2.9, 0.72, label=None, fill=NAVY, edge=CYAN, lw=1.8)
    text(ax, 10.65, 5.46, 'one forward pass', size=11, color=CYAN,
         glowing=False)
    text(ax, 10.65, 5.14, 'obs batch %s' % BATCH[-1]['obs_batch'], size=10,
         color=GREY_L, glowing=False)
    text(ax, 10.65, 4.45, '%s steps: %s calls become %s'
         % (f"{10000:,}", f"{BATCH[0]['policy_forward_passes']:,}",
            f"{BATCH[-1]['policy_forward_passes']:,}"), size=10.8, color=CYAN,
         glowing=False)
    costs = [('autoreset hands back the next episode',
              '%.1f%% of transitions bootstrap from the wrong state, by %.3f'
              % (100 * AUTO['share'], AUTO['truncated_error'])),
             ('lockstep waits for the slowest copy',
              '%.0f%% of the env slots idle at N = %d, %.0f%% at N = %d'
              % (100 * STRAG[-1]['idle_share'], STRAG[-1]['envs'],
                 100 * STRAG[1]['idle_share'], STRAG[1]['envs'])),
             ('the time axis is what knows where episodes end',
              'drop the done mask and %.0f%% of the returns are wrong'
              % (100 * RET['share_wrong']))]
    for i, (big, small) in enumerate(costs):
        y = 3.35 - i * 0.78
        box(ax, 6.6, y, 5.5, 0.66, label=None, fill=NAVY, edge=TEAL_L, lw=1.3)
        text(ax, 6.82, y + 0.44, big, size=10.6, color=TEAL_L, ha='left',
             glowing=False)
        text(ax, 6.82, y + 0.16, small, size=9.3, color=GREY_L, ha='left',
             glowing=False)
    text(ax, 6.3, 1.25, 'none of this is learning, and all of it changes the '
         'answer', size=12.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day71_overview.png'))


def fig0():
    """The idea in one picture: two endings, two different targets."""
    fig, ax = canvas(11.4, 5.2, xlim=(0, 11.4), ylim=(0.35, 5.6))
    text(ax, 5.7, 5.25, 'the same episode can end two ways, and the target '
         'is not the same', size=14)

    term = find('terminated', 100, want_len=14)
    trunc = find('truncated', 8)

    to_xy = grid(ax, 0.6, 1.0)
    draw_path(ax, to_xy, term, CYAN)
    text(ax, 2.15, 0.62, 'reached the goal: **terminated**'.replace('**', ''),
         size=11, color=CYAN, glowing=False)
    text(ax, 2.15, 4.55, 'target = r', size=11.5, color=CYAN, glowing=False)

    to_xy2 = grid(ax, 6.5, 1.0)
    draw_path(ax, to_xy2, trunc, AMBER)
    last = trunc[-1]
    text(ax, 8.05, 0.62, 'clock ran out at step %d: truncated' % (len(trunc) - 1),
         size=11, color=AMBER, glowing=False)
    text(ax, 8.05, 4.55, 'target = r + %.2f x V(%d,%d) = r + %.2f x %.3f'
         % (E.GAMMA, last[0], last[1], E.GAMMA, EXACT[last]), size=11.5,
         color=AMBER, glowing=False)
    cross(ax, to_xy2(last)[0], to_xy2(last)[1], r=0.20, color=RED)
    save(fig, os.path.join(HERE, 'day71_0.png'))


def fig1():
    """What merging the two booleans costs, against the exact answer."""
    fig, ax = canvas(11.0, 5.9, xlim=(0, 11.0), ylim=(0, 5.9))
    text(ax, 5.5, 5.55, 'one `done` flag, priced against a value function '
         'solved exactly', size=14)

    # left: value error, two bars per time limit
    x0, base, h = 0.9, 1.75, 2.6
    top = max(r['err_bug'] for r in TRUNC)
    for i, r in enumerate(TRUNC):
        x = x0 + i * 1.55
        for j, (key, col) in enumerate((('err_correct', TEAL_L),
                                        ('err_bug', RED))):
            hb = h * r[key] / top
            box(ax, x + j * 0.52, base, 0.46, max(0.03, hb), label=None,
                fill=NAVY, edge=col, lw=1.6)
            text(ax, x + j * 0.52 + 0.23, base + hb + 0.22, '%.3f' % r[key],
                 size=9.5, color=col, glowing=False)
        text(ax, x + 0.5, base - 0.28, 'limit %d' % r['time_limit'], size=10.5,
             color=GREY_L, glowing=False)
        text(ax, x + 0.5, base - 0.60, '%.0f%% truncated'
             % (100 * r['truncated_share']), size=9.5, color=GREY_L,
             glowing=False)
    text(ax, 2.5, 4.85, 'mean error in V', size=11.5, color=GREY_L,
         glowing=False)
    legend(ax, 0.9, 0.72, [(TEAL_L, 'bootstrap on truncation'),
                           (RED, 'treat it as the end of the world')], size=10)

    # right: the sign flip at the start state
    text(ax, 8.2, 4.85, 'the value of the start state', size=11.5,
         color=GREY_L, glowing=False)
    zero = 2.45
    scale = 4.0
    ax.plot([6.4, 10.4], [zero, zero], '-', color=GREY, lw=1.2)
    tight = TRUNC[0]
    bars = [('exact', tight['start_exact'], CYAN),
            ('bootstrapped', tight['start_correct'], TEAL_L),
            ('merged', tight['start_bug'], RED)]
    for i, (lab, v, col) in enumerate(bars):
        x = 6.75 + i * 1.25
        hb = scale * v
        box(ax, x, min(zero, zero + hb), 0.6, abs(hb), label=None, fill=NAVY,
            edge=col, lw=1.8)
        text(ax, x + 0.3, zero + hb + (0.22 if v > 0 else -0.22), '%+.3f' % v,
             size=10.5, color=col, glowing=False)
        text(ax, x + 0.3, 1.05, lab, size=9.8, color=col, glowing=False)
    text(ax, 8.2, 0.45, 'the policy does reach the goal; one of these three '
         'says it loses', size=11, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day71_1.png'))


def fig2():
    """The batch: far fewer calls, but the slowest copy sets the pace."""
    fig, ax = canvas(11.2, 5.1, xlim=(0, 11.2), ylim=(0.55, 5.6))
    text(ax, 5.6, 5.25, 'a rollout is a batch, and the batch moves at the '
         'speed of its slowest copy', size=14)

    text(ax, 2.7, 4.75, 'policy forward passes for %s env steps' % f"{10000:,}",
         size=11.5, color=GREY_L, glowing=False)
    text(ax, 2.7, 4.42, 'the observation batch the policy sees is (N, 2)',
         size=9.8, color=GREY_L, glowing=False)
    top = BATCH[0]['policy_forward_passes']
    for i, r in enumerate(BATCH):
        y = 3.65 - i * 0.78
        w = max(0.08, 3.0 * r['policy_forward_passes'] / top)
        text(ax, 1.15, y + 0.22, 'N = %d' % r['envs'], size=10.5, color=TEAL_L,
             ha='right', glowing=False)
        box(ax, 1.25, y, w, 0.44, label=None, fill=NAVY, edge=TEAL, lw=1.5)
        text(ax, 1.37 + w, y + 0.22, '%s calls'
             % f"{r['policy_forward_passes']:,}", size=10,
             color=CYAN, ha='left', glowing=False)

    text(ax, 8.9, 4.75, 'and what lockstep wastes while waiting', size=11.5,
         color=GREY_L, glowing=False)
    text(ax, 8.9, 4.42, 'a quarter of the steps cost three units, the rest one',
         size=9.8, color=GREY_L, glowing=False)
    for i, r in enumerate(STRAG):
        y = 3.65 - i * 1.00
        used = 3.0 * (1 - r['idle_share'])
        box(ax, 7.2, y, 3.0, 0.52, label=None, fill=NAVY, edge=GREY, lw=1.3)
        box(ax, 7.2, y, used, 0.52, label=None, fill=NAVY, edge=AMBER, lw=1.8)
        text(ax, 7.1, y + 0.26, 'N = %d' % r['envs'], size=10.5, color=TEAL_L,
             ha='right', glowing=False)
        text(ax, 10.32, y + 0.26, '%.0f%% idle' % (100 * r['idle_share']),
             size=10, color=AMBER, ha='left', glowing=False)
    text(ax, 5.6, 0.95, 'amber = work actually done, grey = env slots waiting '
         'for the slowest step', size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day71_2.png'))


def fig3():
    """Autoreset, drawn: where the observation stops belonging to the step."""
    n, steps = 6, 26
    venv = E.VectorEnv(n, seed=3, time_limit=12)
    obs, _ = venv.reset()
    rng = E.policy_rng(3)
    ends = []
    for t in range(steps):
        actions = [E.act(rng, o) for o in obs]
        obs, _, terms, truncs, _ = venv.step(actions)
        for i in range(n):
            if terms[i] or truncs[i]:
                ends.append((i, t, 'terminated' if terms[i] else 'truncated'))

    fig, ax = canvas(11.6, 6.0, xlim=(0, 11.6), ylim=(0.12, 6.2))
    text(ax, 5.8, 5.95, 'the vector env resets a slot the moment it finishes, '
         'mid-batch', size=14)
    cw, ch = 0.37, 0.52
    x0, y0 = 1.25, 0.95
    for i in range(n):
        y = y0 + (n - 1 - i) * (ch + 0.06)
        text(ax, x0 - 0.15, y + ch / 2, 'env %d' % i, size=10, color=TEAL_L,
             ha='right', glowing=False)
        for t in range(steps):
            box(ax, x0 + t * cw, y, cw - 0.05, ch, label=None, fill=NAVY,
                edge=TEAL, lw=0.8)
    for i, t, how in ends:
        y = y0 + (n - 1 - i) * (ch + 0.06)
        box(ax, x0 + t * cw, y, cw - 0.05, ch, label=None, fill=NAVY,
            edge=AMBER if how == 'truncated' else CYAN, lw=2.0)
        if t + 1 < steps:
            box(ax, x0 + (t + 1) * cw, y, cw - 0.05, ch, label=None, fill=NAVY,
                edge=RED, lw=2.0)
    text(ax, x0 + steps * cw / 2, y0 - 0.35, 'step  ->', size=10,
         color=GREY_L, glowing=False)
    items = [(CYAN, 'reached the goal (terminated)')]
    if any(how == 'truncated' for _, _, how in ends):
        items.append((AMBER, 'clock ran out (truncated)'))
    items.append((RED, 'the next observation is already a new episode'))
    legend(ax, 1.25, 5.45, items, size=10)
    text(ax, 5.8, 0.28, '%d of the %d transitions drawn here end an episode; '
         'over the full 8 x 400 rollout it is %.1f%%, off by %.3f on a '
         'truncation and a flat %.4f on a termination'
         % (len(ends), n * steps, 100 * AUTO['share'],
            AUTO['truncated_error'], AUTO['terminated_error']),
         size=10.2, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day71_3.png'))


def fig4():
    """The time axis, and what leaks across a boundary without the mask."""
    R, D = E.collect(n=8, horizon=32, seed=11)
    col = int(np.argmax(D.sum(axis=0)))          # the busiest environment
    T = R.shape[0]
    masked = np.zeros(T)
    leaky = np.zeros(T)
    m, l = 0.0, 0.0
    for t in reversed(range(T)):
        m = R[t, col] + E.GAMMA * m * (1 - D[t, col])
        l = R[t, col] + E.GAMMA * l
        masked[t], leaky[t] = m, l

    fig, ax = canvas(11.0, 5.4, xlim=(0, 11.0), ylim=(0.2, 5.5))
    text(ax, 5.5, 5.15, 'the discounted return, with and without the episode '
         'boundary', size=14)
    x0, w, y0, h = 1.1, 8.9, 1.25, 2.9
    lo = min(masked.min(), leaky.min())
    hi = max(masked.max(), leaky.max())

    def px(t):
        return x0 + w * t / (T - 1)

    def py(v):
        return y0 + h * (v - lo) / (hi - lo)

    for t in range(T):
        if D[t, col]:
            ax.plot([px(t), px(t)], [y0, y0 + h], '--', color=AMBER, lw=1.2)
            text(ax, px(t), y0 + h + 0.22, 'episode ends', size=9,
                 color=AMBER, glowing=False)
    ax.plot([px(t) for t in range(T)], [py(v) for v in masked], '-',
            color=TEAL_L, lw=2.2)
    ax.plot([px(t) for t in range(T)], [py(v) for v in leaky], '-',
            color=RED, lw=2.2)
    text(ax, px(2), py(masked[2]) - 0.26, 'with the mask', size=11,
         color=TEAL_L, ha='left', glowing=False)
    text(ax, px(2), py(leaky[2]) + 0.26, 'without it', size=11, color=RED,
         ha='left', glowing=False)
    text(ax, 5.5, 0.85, 'buffer %s, one column drawn; across the whole buffer '
         '%d of %d returns differ (%.0f%%), by up to %.3f'
         % (RET['buffer_shape'], RET['entries_wrong'], RET['entries'],
            100 * RET['share_wrong'], RET['max_abs_diff']),
         size=11, color=CYAN, glowing=False)
    text(ax, 5.5, 0.45, 'the reward of the next episode leaks backwards into '
         'the one that already ended', size=10.5, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day71_4.png'))


if __name__ == '__main__':
    loop()
    overview(); fig0(); fig1(); fig2(); fig3(); fig4()
    print('wrote 7 figures')
