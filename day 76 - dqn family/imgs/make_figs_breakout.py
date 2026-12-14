"""The Breakout figure for Day 76 - every number comes from breakout.py.

Kept out of make_figs.py because it has to train several agents, which takes
a couple of minutes on its own.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import breakout as B                   # noqa: E402

SP = B.state_space()
SEEN_R = B.seen_states()
SEEN_T = B.seen_states(policy=B.tracking_policy)
FRAMES = B.frame_study()
ABL = B.ablation()
BASE = B.baselines()
CURVE = B.learning_curve()


def screen(ax, x0, y0, cell, bricks, ball, paddle, arrows=()):
    """The game, drawn the way the module prints it."""
    for r in range(B.H):
        for c in range(B.W):
            x, y = x0 + c * cell, y0 + (B.H - 1 - r) * cell
            if r < B.BRICK_ROWS and bricks[r][c]:
                box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=TEAL_L,
                    lw=1.2)
            elif r == B.H - 1 and paddle <= c < paddle + B.PADDLE_W:
                box(ax, x, y, cell, cell, label=None, fill=NAVY, edge=CYAN,
                    lw=1.8)
            else:
                box(ax, x, y, cell, cell, label=None, fill='none',
                    edge=GREY, lw=0.6)
    bx = x0 + ball[1] * cell + cell / 2
    by = y0 + (B.H - 1 - ball[0]) * cell + cell / 2
    node(ax, bx, by, '', r=cell * 0.26, fill=AMBER, edge=AMBER, lw=1.0)
    for dr, dc, col in arrows:
        arrow(ax, (bx, by), (bx + dc * cell * 0.95, by - dr * cell * 0.95),
              color=col, lw=1.8, shrinkA=6, shrinkB=2)
    return bx, by


def fig():
    fig_, ax = canvas(13.0, 8.0, xlim=(0, 13.0), ylim=(0.25, 8.45))
    text(ax, 6.5, 8.35, 'the same DQN, pointed at a game: one screen is not a '
         'state', size=14.5)

    # ---- the screen, and what a single frame leaves out
    cell = 0.34
    bricks = [[True] * B.W for _ in range(B.BRICK_ROWS)]
    screen(ax, 0.90, 4.70, cell, bricks, (4, 2), 1,
           arrows=[(-1, 1, RED), (1, -1, RED)])
    text(ax, 0.90 + B.W * cell / 2, 4.38, 'one frame', size=10.5, color=AMBER,
         glowing=False)
    text(ax, 0.90 + B.W * cell / 2, 4.08, 'says where the ball is', size=9.2,
         color=GREY_L, glowing=False)
    text(ax, 0.90 + B.W * cell / 2, 3.80, 'and not which way it goes',
         size=9.2, color=RED, glowing=False)

    screen(ax, 3.60, 4.70, cell, bricks, (3, 1), 1)
    screen(ax, 6.00, 4.70, cell, bricks, (4, 2), 1, arrows=[(1, 1, CYAN)])
    arrow(ax, (5.72, 6.06), (5.94, 6.06), color=GREY_L, lw=1.4)
    text(ax, 5.82, 4.38, 'two frames', size=10.5, color=CYAN, glowing=False)
    text(ax, 5.82, 4.08, 'the difference between them is the direction',
         size=9.2, color=GREY_L, glowing=False)

    # ---- what that is worth
    text(ax, 9.00, 7.55, 'score out of %d bricks, 3 seeds each'
         % (B.BRICK_ROWS * B.W), size=11, color=TEAL_L, ha='left',
         glowing=False)
    heads = ['frames', 'inputs', 'median score', 'boards cleared']
    xs = [9.05, 9.95, 10.85, 12.85]
    for x, h in zip(xs, heads):
        text(ax, x, 7.15, h, size=9.2, color=GREY_L,
             ha='right' if x > 12 else 'left', glowing=False)
    for i, r in enumerate(FRAMES):
        y = 6.70 - i * 0.46
        col = RED if r['frames stacked'] == 1 else CYAN
        vals = [str(r['frames stacked']), str(r['inputs']),
                '%.2f' % r['median score']]
        for x, v in zip(xs[:-1], vals):
            text(ax, x, y, v, size=9.4, color=col, ha='left', glowing=False)
        text(ax, xs[-1], y, r['cleared the board'], size=9.4, color=col,
             ha='right', glowing=False)
    text(ax, 9.05, 5.74, 'per seed: %s against %s'
         % (', '.join('%.2f' % v for v in FRAMES[0]['per seed']),
            ', '.join('%.2f' % v for v in FRAMES[1]['per seed'])),
         size=9.0, color=GREY_L, ha='left', glowing=False)

    # ---- the learning curve
    px, py = 9.05, 2.10
    pw, ph = 3.70, 2.30
    top = max(v for _, v in CURVE)
    ax.plot([px, px + pw], [py, py], '-', color=GREY_L, lw=1.0)
    ax.plot([px, px], [py, py + ph], '-', color=GREY_L, lw=1.0)
    xs_ = [px + pw * t / CURVE[-1][0] for t, _ in CURVE]
    ys_ = [py + ph * v / (B.BRICK_ROWS * B.W) for _, v in CURVE]
    ax.plot(xs_, ys_, '-', color=CYAN, lw=2.0)
    ax.plot([px, px + pw], [py + ph, py + ph], '--', color=GREY_L, lw=0.9)
    text(ax, px + pw, py + ph + 0.20, 'all %d bricks' % (B.BRICK_ROWS * B.W),
         size=9, color=GREY_L, ha='right', glowing=False)
    text(ax, px + pw / 2, py - 0.34, 'training steps (%s)'
         % '{:,}'.format(CURVE[-1][0]), size=9.4, color=GREY_L,
         glowing=False)
    text(ax, px - 0.10, py + ph / 2, 'score', size=9.4, color=GREY_L,
         ha='right', glowing=False)

    # ---- the table that is not an option, and the baselines
    text(ax, 0.90, 3.20, 'the table Day 75 used would need %s numbers here; '
         'the network has %s'
         % ('{:,}'.format(SP['table entries at %d actions' % B.N_ACTIONS]),
            '{:,}'.format(SP['network parameters'])), size=10,
         color=GREY_L, ha='left', glowing=False)
    text(ax, 0.90, 2.88, 'and that is an upper bound: a ball-following policy '
         'visits %s distinct states in 40,000 steps, a random one %s'
         % ('{:,}'.format(SEEN_T), '{:,}'.format(SEEN_R)), size=10,
         color=GREY_L, ha='left', glowing=False)

    worst = max(r['mean score'] for r in BASE)
    for i, r in enumerate(BASE):
        y = 2.05 - i * 0.56
        col = (GREY_L if 'random' in r['policy'] else
               (AMBER if 'follow' in r['policy'] else CYAN))
        text(ax, 3.05, y + 0.18, r['policy'], size=10.2, color=col,
             ha='right', glowing=False)
        w = 4.40 * r['mean score'] / worst
        box(ax, 3.25, y, max(w, 0.06), 0.36, label=None, fill=NAVY, edge=col,
            lw=1.4)
        text(ax, 3.25 + w + 0.22, y + 0.18, '%.2f' % r['mean score'],
             size=10, color=col, ha='left', glowing=False)
    text(ax, 1.90, 0.42, '200 episodes each', size=9.4, color=GREY_L,
         glowing=False)
    text(ax, 8.40, 0.42, 'the learned policy puts the paddle where the ball '
         'is going; "follow the ball" only ever reacts', size=11, color=CYAN)
    save(fig_, os.path.join(HERE, 'day76_6.png'))


if __name__ == '__main__':
    fig()
    print('wrote day76_6.png')
