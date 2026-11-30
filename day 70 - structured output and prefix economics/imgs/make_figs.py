"""Figures for Day 70 - every number comes from importing structured.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import structured as S                 # noqa: E402

FORCED = S.forced_table()
DECODE = S.decoding_table()
MASKROWS, MASKINFO = S.mask_distortion()
BASE = S.run_session()
HARNESS = S.harness_table()
COMPACT = S.compaction_table()
H = {r['harness']: r for r in HARNESS}
MESSAGES = (S.HARNESS['turn_user'] + S.HARNESS['turn_assistant']
            + S.HARNESS['tool_result']) * S.HARNESS['turns']


def overview():
    """One picture for the whole article: tokens out, and tokens in."""
    fig, ax = canvas(12.6, 7.4, xlim=(0, 12.6), ylim=(0, 7.4))
    text(ax, 6.3, 7.05, 'two constraints on the same agent: what it may emit, '
         'and what it must re-send', size=14.5)

    # ---- left: tokens out
    text(ax, 3.15, 6.35, 'TOKENS OUT  -  constrained decoding', size=12.5,
         color=AMBER, glowing=False)
    box(ax, 0.45, 4.95, 5.4, 1.05, label=None, edge=AMBER, lw=1.6)
    text(ax, 3.15, 5.70, 'a JSON schema is a state machine', size=11.5,
         color=GREY_L, glowing=False)
    text(ax, 3.15, 5.28, 'state so far  ->  which tokens are legal next',
         size=11, color=GREY_L, glowing=False)
    arrow(ax, (3.15, 4.85), (3.15, 4.45), lw=1.5, color=AMBER, ms=9)
    rows = [('%.0f%% of the tokens were forced' % (100 * FORCED[0]['share_forced']),
             'one legal continuation, so no forward pass is needed'),
            ('%.0f%% of the mass is masked away' % (100 * MASKINFO['mass_moved']),
             'ratios between survivors untouched, like top-p'),
            ('%.1f%% -> 100%% valid documents' % (100 * DECODE[-1]['valid_unconstrained']),
             'per-token accuracy compounds over a few dozen decisions')]
    for i, (big, small) in enumerate(rows):
        y = 3.95 - i * 0.95
        box(ax, 0.45, y, 5.4, 0.78, label=None, fill=NAVY, edge=AMBER, lw=1.4)
        text(ax, 0.70, y + 0.52, big, size=11.5, color=CYAN, ha='left', glowing=False)
        text(ax, 0.70, y + 0.20, small, size=9.8, color=GREY_L, ha='left',
             glowing=False)

    # ---- right: tokens in
    text(ax, 9.45, 6.35, 'TOKENS IN  -  the prefix you re-send', size=12.5,
         color=TEAL_L, glowing=False)
    stack = [('static system prompt', S.HARNESS['static'], TEAL, True),
             ('tool definitions', S.HARNESS['tools'], TEAL, True),
             ('project file (CLAUDE.md)', S.HARNESS['project'], TEAL, True),
             ('session data', S.HARNESS['session'], TEAL, True),
             ('the messages, growing', MESSAGES, AMBER, False)]
    bx, bw, bh = 6.55, 4.4, 0.60
    for i, (name, size_, col, cached_) in enumerate(stack):
        y = 5.45 - i * (bh + 0.10)
        box(ax, bx, y, bw, bh, label=None, fill=NAVY, edge=col, lw=1.6)
        text(ax, bx + 0.22, y + bh / 2, name, size=10.5, color=GREY_L, ha='left',
             glowing=False)
        text(ax, bx + bw - 0.22, y + bh / 2, '%s tok' % f"{size_:,}", size=10,
             color=col, ha='right', glowing=False)
    bracket_top = 5.45 + bh
    bracket_bot = 5.45 - 2 * (bh + 0.10)
    ax.plot([bx - 0.18, bx - 0.18], [bracket_bot, bracket_top], color=TEAL_L, lw=1.6)
    text(ax, bx - 0.32, (bracket_top + bracket_bot) / 2, 'never changes',
         size=10, color=TEAL_L, ha='right', rotation=90, glowing=False)
    hit = BASE['hit_rate']
    text(ax, 9.45, 2.30, '%.0f%% of what an agent sends has been sent before'
         % (100 * hit), size=12, color=CYAN, glowing=False)
    b0 = HARNESS[0]['billed']
    costs = [('a clock in the system prompt',
              H['the system prompt carries the clock']['billed'] / b0),
             ('two models in one loop',
              H['plan on one model, execute on another']['billed'] / b0),
             ('the whole MCP catalogue',
              H['the whole MCP catalogue in the prefix']['billed'] / b0),
             ('swapping tools mid-session',
              [r for r in HARNESS if r['harness'].startswith('tools swapped')
               ][0]['billed'] / b0)]
    for i, (name, mult) in enumerate(costs):
        y = 1.80 - i * 0.40
        text(ax, 9.30, y, name, size=10.5, color=GREY_L, ha='right', glowing=False)
        text(ax, 9.50, y, '%.2fx the bill' % mult, size=10.5, color=RED,
             ha='left', glowing=False)
    text(ax, 6.3, 0.30, 'a schema constrains what comes out; the harness '
         'constrains what goes in - both are cheaper than the model',
         size=12, color=CYAN)
    save(fig, os.path.join(HERE, 'day70_overview.png'))


def fig0():
    """The algorithm: one step of masked decoding, with real numbers."""
    m = S.SchemaMachine(S.SCHEMA).reset()
    for t in ['{', '"', 'severity', '"', ':', '"']:
        m.step(t)
    legal = set(m.allowed())
    shown = [r['token'] for r in MASKROWS][:8]

    fig, ax = canvas(11.8, 6.2, xlim=(0, 11.8), ylim=(0, 6.2))
    text(ax, 5.9, 5.85, 'one decoding step: the schema says which tokens are '
         'even allowed', size=14.5)
    text(ax, 0.45, 5.25, 'emitted so far:   %s' % ''.join(m.out), size=12,
         color=CYAN, ha='left', glowing=False)
    text(ax, 0.45, 4.85, 'state: %s   ->   legal: %s' % (m.state, sorted(legal)),
         size=11, color=GREY_L, ha='left', glowing=False)

    base, h = 1.05, 2.6
    for i, r in enumerate(MASKROWS[:8]):
        x = 0.75 + i * 1.33
        hb = h * r['p_before'] / max(x_['p_before'] for x_ in MASKROWS[:8])
        box(ax, x, base, 0.48, max(0.04, hb), label=None, fill=NAVY, edge=GREY, lw=1.2)
        ha = h * r['p_after'] / max(x_['p_after'] for x_ in MASKROWS[:8])
        box(ax, x + 0.55, base, 0.48, max(0.04, ha), label=None, fill=NAVY,
            edge=AMBER if r['legal'] else RED, lw=1.8)
        text(ax, x + 0.52, base - 0.30, r['token'], size=10.5,
             color=AMBER if r['legal'] else RED, glowing=False)
        if r['p_after'] > 0.01:
            text(ax, x + 0.79, base + ha + 0.20, '%.2f' % r['p_after'], size=10,
                 color=AMBER, glowing=False)
    text(ax, 0.75, base + h + 0.45, 'grey = before the mask      amber = after, '
         'renormalised      red = removed      (each column is scaled to its '
         'own maximum)', size=11, color=GREY_L, ha='left', glowing=False)
    text(ax, 5.9, 0.35, '%.0f%% of the probability mass was removed and the ratios '
         'between the survivors are unchanged - the same operation as top-p'
         % (100 * MASKINFO['mass_moved']), size=11.5, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day70_0.png'))


def fig1():
    """How much of a structured answer was never a choice."""
    fig, ax = canvas(9.8, 5.0, xlim=(0, 9.8), ylim=(0, 5.0))
    text(ax, 4.9, 4.65, 'most of a structured answer was never a decision', size=15)
    top = max(r['tokens'] for r in FORCED)
    for i, r in enumerate(FORCED):
        y = 3.25 - i * 1.0
        text(ax, 3.95, y + 0.24, r['schema'], size=11, color=TEAL_L, ha='right',
             glowing=False)
        wf = 4.4 * r['forced'] / top
        wt = 4.4 * r['tokens'] / top
        box(ax, 4.1, y, wt, 0.48, label=None, fill=NAVY, edge=GREY, lw=1.2)
        box(ax, 4.1, y, wf, 0.48, label=None, fill=NAVY, edge=AMBER, lw=1.8)
        text(ax, 4.22 + wt, y + 0.24, '%.0f of %.0f forced (%.1f%%)'
             % (r['forced'], r['tokens'], 100 * r['share_forced']), size=10.5,
             color=AMBER, ha='left', glowing=False)
    text(ax, 4.9, 0.55, 'amber = tokens with exactly one legal continuation, '
         'which a serving engine can emit without a forward pass',
         size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day70_1.png'))


def fig2():
    """Validity compounds."""
    fig, ax = canvas(9.8, 5.4, xlim=(0, 9.8), ylim=(0, 5.4))
    text(ax, 4.9, 5.05, 'per-token accuracy compounds into per-document validity',
         size=14.5)
    x0, y0, w, h = 1.45, 1.35, 6.4, 3.0
    box(ax, x0, y0, w, h, label=None, edge=GREY, lw=1.0)
    for i, r in enumerate(DECODE):
        x = x0 + w * i / (len(DECODE) - 1)
        ax.plot([x], [y0 + h * r['valid_unconstrained']], 'o', color=RED, ms=8)
        ax.plot([x], [y0 + h * r['valid_constrained']], 'o', color=TEAL_L, ms=8)
        text(ax, x, y0 - 0.32, '%.0f%%' % (100 * r['fidelity']), size=11,
             color=GREY_L, glowing=False)
    xs = [x0 + w * i / (len(DECODE) - 1) for i in range(len(DECODE))]
    ax.plot(xs, [y0 + h * r['valid_unconstrained'] for r in DECODE], '-',
            color=RED, lw=2.0)
    ax.plot(xs, [y0 + h * r['valid_constrained'] for r in DECODE], '-',
            color=TEAL_L, lw=2.0)
    text(ax, x0 + 0.15, y0 + h - 0.28, 'with the mask: 100% by construction',
         size=11.5, color=TEAL_L, ha='left', glowing=False)
    text(ax, x0 + w - 0.15, y0 + h * DECODE[-1]['valid_unconstrained'] + 0.30,
         'without it', size=11.5, color=RED, ha='right', glowing=False)
    text(ax, x0 + w / 2, y0 - 0.72, 'chance the model\'s favourite token is legal '
         'at each step', size=11.5, color=GREY_L, glowing=False)
    text(ax, 4.9, 0.32, 'a document is a few dozen decisions, and they all have '
         'to be right', size=11.5, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day70_2.png'))


def fig3():
    """The harness checklist, priced."""
    fig, ax = canvas(10.6, 6.9, xlim=(0, 10.6), ylim=(0, 6.9))
    text(ax, 5.3, 6.55, 'the same session, assembled eight different ways',
         size=15)
    top = max(r['billed'] for r in HARNESS)
    for i, r in enumerate(HARNESS):
        y = 5.55 - i * 0.68
        text(ax, 4.35, y + 0.20, r['harness'], size=10.5, color=TEAL_L, ha='right',
             glowing=False)
        wb = max(0.06, 4.4 * r['billed'] / top)
        good = r['billed'] <= HARNESS[0]['billed'] * 1.05
        box(ax, 4.5, y, wb, 0.42, label=None, fill=NAVY,
            edge=TEAL_L if good else RED, lw=1.6)
        text(ax, 4.62 + wb, y + 0.20, '%s billed  ·  %.0f%% hit'
             % (f"{r['billed']:,}", 100 * r['hit_rate']), size=10,
             color=TEAL_L if good else RED, ha='left', glowing=False)
    text(ax, 5.3, 0.30, 'billed = tokens re-read at full price plus cached tokens '
         'at a tenth; teal = within 5% of the baseline layout',
         size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day70_3.png'))


def fig4():
    """Day 69's three compactions, priced."""
    fig, ax = canvas(10.2, 5.4, xlim=(0, 10.2), ylim=(0, 5.4))
    text(ax, 5.1, 5.05, 'one compaction is cheap; the question is what it '
         'destroys', size=14.5)
    top = max(r['billed'] for r in COMPACT)
    ctop = max(r['final_context'] for r in COMPACT)
    for i, r in enumerate(COMPACT):
        y = 3.85 - i * 1.0
        text(ax, 3.35, y + 0.42, r['strategy'], size=11, color=TEAL_L, ha='right',
             glowing=False)
        wb = 3.2 * r['billed'] / top
        box(ax, 3.5, y + 0.30, wb, 0.30, label=None, fill=NAVY, edge=AMBER, lw=1.5)
        text(ax, 3.62 + wb, y + 0.45, '%s billed' % f"{r['billed']:,}", size=10,
             color=AMBER, ha='left', glowing=False)
        wc = 3.2 * r['final_context'] / ctop
        box(ax, 3.5, y - 0.06, wc, 0.30, label=None, fill=NAVY, edge=TEAL, lw=1.5)
        text(ax, 3.62 + wc, y + 0.09, '%s left in the window'
             % f"{r['final_context']:,}", size=10, color=TEAL_L, ha='left',
             glowing=False)
        text(ax, 10.0, y + 0.26, r['recoverable'], size=10,
             color=RED if r['recoverable'] == 'no' else GREY_L, ha='right',
             glowing=False)
    text(ax, 5.1, 0.30, 'amber = what the session costs, teal = what is still in '
         'the window at the end, right = can you get the content back',
         size=10.5, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day70_4.png'))


if __name__ == '__main__':
    overview(); fig0(); fig1(); fig2(); fig3(); fig4()
    print('wrote 6 figures')
