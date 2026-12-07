"""Figures for Day 69 - every number comes from importing context.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import context as C                    # noqa: E402

W = C.make_trace()
ITEMS = W['items']
BUDGET = 40_000
SQUEEZED, PIPE = C.run_pipeline(list(ITEMS), W['cfg']['turns'], BUDGET)
COMP = C.composition(ITEMS)


def fig0():
    """The algorithm: one window, five layers, cheapest first."""
    fig, ax = canvas(12.4, 6.6, xlim=(0, 12.4), ylim=(0, 6.6))
    text(ax, 6.2, 6.25, 'the five layers run cheapest first, and the moment the '
         'context fits, the rest are no-ops', size=14)
    total = C.total_tokens(ITEMS)
    x0, w, top, bot = 0.55, 1.5, 5.45, 1.35
    h = top - bot

    def column(x, items, label, colour, note):
        t = C.total_tokens(items)
        hh = h * t / total
        box(ax, x, bot, w, hh, label=None, fill=NAVY, edge=colour, lw=1.8)
        text(ax, x + w / 2, bot + hh + 0.26, '%s' % f"{t:,}", size=11.5,
             color=colour, glowing=False)
        text(ax, x + w / 2, bot - 0.32, label, size=10.5, color=GREY_L, glowing=False)
        if note:
            text(ax, x + w / 2, bot - 0.68, note, size=9.5, color=colour, glowing=False)
        return hh

    column(x0, ITEMS, 'as it arrives', TEAL_L, '%d turns' % W['cfg']['turns'])
    cur = list(ITEMS)
    for i, (name, fn) in enumerate(C.LAYERS):
        x = x0 + (i + 1) * (w + 0.52)
        before = C.total_tokens(cur)
        if before > BUDGET:
            cur, saved = fn(cur, W['cfg']['turns'])
            note = '-%s' % f"{saved:,}"
            colour = AMBER
        else:
            note = 'no-op'
            colour = GREY
        column(x, cur, name, colour, note)
    ax.plot([x0 - 0.1, 12.0], [bot + h * BUDGET / total] * 2, '--', color=CYAN, lw=1.3)
    text(ax, 12.0, bot + h * BUDGET / total + 0.2, 'budget %s' % f"{BUDGET:,}",
         size=11, color=CYAN, ha='right', glowing=False)
    text(ax, 6.2, 0.35, 'the first two layers never call a model and never ask '
         'what matters - and on this trace they are the whole job',
         size=11.5, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day69_0.png'))


def fig1():
    """Where the window actually goes."""
    fig, ax = canvas(9.8, 5.0, xlim=(0, 9.8), ylim=(0, 5.0))
    text(ax, 4.9, 4.65, 'the window is not full of your prompt', size=15)
    x, y, w = 0.7, 2.35, 8.4
    for r in COMP:
        seg = w * r['share']
        hot = r['part'] == 'tool_result'
        box(ax, x, y, seg, 0.85, label=None, fill=NAVY,
            edge=AMBER if hot else TEAL, lw=2.0 if hot else 1.2)
        if r['share'] > 0.04:
            text(ax, x + seg / 2, y + 0.42, '%.0f%%' % (100 * r['share']), size=12,
                 color=AMBER if hot else TEAL_L, glowing=False)
            text(ax, x + seg / 2, y - 0.30, r['part'], size=10.5, color=GREY_L,
                 glowing=False)
            text(ax, x + seg / 2, y - 0.64, f"{r['tokens']:,}", size=9.5,
                 color=GREY, glowing=False)
        x += seg
    text(ax, 4.9, 3.55, '%s tokens after %d turns' % (f"{C.total_tokens(ITEMS):,}",
         W['cfg']['turns']), size=12, color=CYAN, glowing=False)
    text(ax, 4.9, 0.85, 'the system prompt - the part prompt engineering '
         'rewrites all day - is the %.0f%% on the right'
         % (100 * COMP[-1]['share']), size=11.5, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day69_1.png'))


def fig2():
    """What a summary loses, round after round."""
    plain = C.loss_curve(W)
    aware = C.loss_curve(W, type_aware=True)
    fig, ax = canvas(9.8, 5.8, xlim=(0, 9.8), ylim=(0, 5.8))
    text(ax, 4.9, 5.45, 'the token count improves every round; the answers do not',
         size=14.5)
    x0, y0, w, h = 1.45, 1.35, 6.6, 3.3
    box(ax, x0, y0, w, h, label=None, edge=GREY, lw=1.0)
    for rows, col, lab in ((aware, TEAL_L, 'told which lines are rules'),
                           (plain, RED, 'generic summary')):
        pts = [(x0 + w * (r['round'] - 1) / (len(rows) - 1), y0 + h * r['share'])
               for r in rows]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=col, lw=2.2,
                ms=6, zorder=4)
        text(ax, pts[0][0] + 0.12, pts[0][1] + 0.30, lab, size=11.5, color=col,
             ha='left', glowing=False)
    for r in plain:
        x = x0 + w * (r['round'] - 1) / (len(plain) - 1)
        text(ax, x, y0 - 0.32, 'round %d' % r['round'], size=10.5, color=GREY_L,
             glowing=False)
        text(ax, x, y0 - 0.66, '%s tok' % f"{r['tokens']:,}", size=9.5, color=GREY,
             glowing=False)
    for v in (0.25, 0.5, 0.75, 1.0):
        text(ax, x0 - 0.2, y0 + h * v, '%.0f%%' % (100 * v), size=10.5, color=GREY_L,
             ha='right', glowing=False)
    text(ax, x0 - 0.95, y0 + h / 2, 'facts still there', size=11, color=GREY_L,
         rotation=90, glowing=False)
    text(ax, 4.9, 0.35, 'same %d facts, same pipeline - the only difference is '
         'whether the summariser was told what not to compress' % len(W['facts']),
         size=11.5, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day69_2.png'))


def fig3():
    """The prefix-cache bill."""
    rows = C.cache_study(W, budget=BUDGET)
    fig, ax = canvas(10.2, 5.4, xlim=(0, 10.2), ylim=(0, 5.4))
    text(ax, 5.1, 5.05, 'compaction is paid for twice: once in tokens, once in '
         'prefill', size=14.5)
    top = max(r['prefill'] for r in rows)
    for i, r in enumerate(rows):
        y = 3.75 - i * 1.15
        text(ax, 3.55, y + 0.42, r['name'], size=11.5, color=TEAL_L, ha='right',
             glowing=False)
        wp = 4.6 * r['prefill'] / top
        box(ax, 3.7, y + 0.28, wp, 0.34, label=None, fill=NAVY, edge=AMBER, lw=1.6)
        text(ax, 3.82 + wp, y + 0.45, '%s prefill' % f"{r['prefill']:,}", size=10.5,
             color=AMBER, ha='left', glowing=False)
        wk = 4.6 * r['peak'] / top
        box(ax, 3.7, y - 0.12, wk, 0.34, label=None, fill=NAVY, edge=TEAL, lw=1.6)
        text(ax, 3.82 + wk, y + 0.05, '%s peak window' % f"{r['peak']:,}", size=10.5,
             color=TEAL_L, ha='left', glowing=False)
    text(ax, 5.1, 0.35, 'amber = tokens the provider re-reads over the session, '
         'teal = the largest the window ever gets', size=11, color=GREY_L,
         glowing=False)
    save(fig, os.path.join(HERE, 'day69_3.png'))


def fig4():
    """Write it down instead."""
    rows, info, mem = C.memory_table(W, budget=30_000)
    fig, ax = canvas(9.8, 5.2, xlim=(0, 9.8), ylim=(0, 5.2))
    text(ax, 4.9, 4.85, 'the context is a working set, not a log', size=15)
    top = max(r['context'] for r in rows)
    for i, r in enumerate(rows):
        y = 3.45 - i * 1.0
        text(ax, 3.45, y + 0.24, r['strategy'], size=11.5, color=TEAL_L, ha='right',
             glowing=False)
        wbar = max(0.06, 3.6 * r['context'] / top)
        colour = CYAN if i == 2 else (RED if i == 1 else GREY)
        box(ax, 3.6, y, wbar, 0.48, label=None, fill=NAVY, edge=colour, lw=1.8)
        text(ax, 3.72 + wbar, y + 0.24, '%s tokens' % f"{r['context']:,}", size=11,
             color=colour, ha='left', glowing=False)
        text(ax, 9.6, y + 0.24, 'answers %.0f%%' % (100 * r['answerable']), size=11.5,
             color=colour, ha='right', glowing=False)
    text(ax, 4.9, 0.45, '%d facts extracted into %d files, an index of %d tokens in '
         'the context, about %d tokens to read one back'
         % (info['before'], info['after'], info['bytes_in_context'], info['per_read']),
         size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day69_4.png'))


def fig5():
    """Isolation, and what consolidation does to the blast radius."""
    sub = C.subagent_study(W)
    rows, info, mem = C.memory_table(W, budget=30_000)
    blast = C.blast_radius(W, mem)
    poison = C.poisoned_memory(W, mem)
    fig, ax = canvas(10.4, 5.6, xlim=(0, 10.4), ylim=(0, 5.6))
    text(ax, 5.2, 5.25, 'isolate what the parent never needed to see', size=15)
    box(ax, 0.6, 3.15, 3.9, 1.35, label=None, edge=RED, lw=1.8)
    text(ax, 2.55, 4.15, 'done inline', size=12, color=RED, glowing=False)
    text(ax, 2.55, 3.72, '%s tokens' % f"{sub['inline_tokens']:,}", size=14,
         color=RED, glowing=False)
    text(ax, 2.55, 3.38, '%d tool results, for ever' % sub['tool_calls'], size=10,
         color=GREY_L, glowing=False)
    arrow(ax, (4.7, 3.82), (5.5, 3.82), lw=1.8, color=GREY)
    box(ax, 5.7, 3.15, 3.9, 1.35, label=None, edge=CYAN, lw=1.8)
    text(ax, 7.65, 4.15, 'done by a sub-agent', size=12, color=CYAN, glowing=False)
    text(ax, 7.65, 3.72, '%d tokens' % sub['subagent_tokens'], size=14, color=CYAN,
         glowing=False)
    text(ax, 7.65, 3.38, 'one summary comes back', size=10, color=GREY_L,
         glowing=False)
    text(ax, 5.2, 2.70, '%.0fx less, and the parent never saw a tool result'
         % sub['ratio'], size=12, color=CYAN, glowing=False)
    text(ax, 5.2, 1.95, 'the other side of writing things down:', size=12,
         color=AMBER, glowing=False)
    text(ax, 5.2, 1.50, 'consolidation merged %d files into %d, so one poisoned '
         'line now sits in a file' % (blast['before']['files'], blast['after']['files']),
         size=11, color=GREY_L, glowing=False)
    text(ax, 5.2, 1.12, 'that %d facts depend on - %.1fx the blast radius it had '
         'before' % (blast['after']['worst_file'], blast['concentration']),
         size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day69_5.png'))


def overview():
    """One picture for the whole article: the window, and the four moves."""
    rows, info, mem = C.memory_table(W, budget=30_000)
    cache = C.cache_study(W, budget=BUDGET)
    sub = C.subagent_study(W)
    plain = C.loss_curve(W)
    aware = C.loss_curve(W, type_aware=True)

    fig, ax = canvas(12.6, 7.9, xlim=(0, 12.6), ylim=(0, 7.9))
    text(ax, 6.3, 7.55, 'one agent turn, and the four things you can do about '
         'the window', size=15)

    # ---- the window itself, on the left
    x0, y0, w = 0.45, 1.95, 2.35
    h = 4.75
    box(ax, x0, y0, w, h, label=None, edge=GREY, lw=1.2)
    parts = [(r['part'], r['share']) for r in COMP]
    yy = y0
    for part, share in reversed(parts):
        hh = h * share
        hot = part == 'tool_result'
        box(ax, x0 + 0.06, yy + 0.02, w - 0.12, max(0.06, hh - 0.04), label=None,
            fill=NAVY, edge=AMBER if hot else TEAL, lw=1.8 if hot else 1.0)
        if share > 0.08:
            text(ax, x0 + w / 2, yy + hh / 2, '%s  %.0f%%' % (part, 100 * share),
                 size=10, color=AMBER if hot else GREY_L, glowing=False)
        yy += hh
    text(ax, x0 + w / 2, y0 + h + 0.30, 'the context window', size=12.5,
         color=TEAL_L, glowing=False)
    text(ax, x0 + w / 2, y0 - 0.38, '%s tokens after %d turns'
         % (f"{C.total_tokens(ITEMS):,}", W['cfg']['turns']), size=10.5,
         color=GREY_L, glowing=False)
    text(ax, x0 + w / 2, y0 - 0.76, 'compaction must fire at %s'
         % f"{W['cfg']['window'] - W['cfg']['reserve']:,}", size=10,
         color=CYAN, glowing=False)

    # ---- the four moves, on the right
    moves = [
        ('COMPRESS', 'five layers, cheapest first',
         '%s -> %s tokens' % (f"{C.total_tokens(ITEMS):,}", f"{PIPE[4]['after']:,}"),
         'but prefill x%.1f if you rewrite the prefix'
         % (cache[1]['prefill'] / cache[0]['prefill']), AMBER),
        ('WRITE', 'facts to files, an index in the window',
         '%s tokens, answers %.0f%%' % (f"{rows[2]['context']:,}",
                                        100 * rows[2]['answerable']),
         'against %.0f%% for compacting alone' % (100 * rows[1]['answerable']), CYAN),
        ('SELECT', 'read a file back only when a turn needs it',
         '%d-token index, ~%d per read' % (info['bytes_in_context'], info['per_read']),
         'this is a retrieval problem, not a storage one', TEAL_L),
        ('ISOLATE', 'hand the sub-task to a sub-agent',
         '%s -> %d tokens' % (f"{sub['inline_tokens']:,}", sub['subagent_tokens']),
         'the parent never sees a tool result', TEAL_L),
    ]
    bx, by, bw, bh = 3.45, 5.62, 8.7, 1.08
    for i, (name, what, number, note, col) in enumerate(moves):
        y = by - i * (bh + 0.15)
        box(ax, bx, y, bw, bh, label=None, fill=NAVY, edge=col, lw=1.8)
        text(ax, bx + 0.22, y + bh - 0.30, name, size=12.5, color=col, ha='left',
             glowing=False)
        text(ax, bx + 1.85, y + bh - 0.30, what, size=11, color=GREY_L, ha='left',
             glowing=False)
        text(ax, bx + 0.22, y + 0.30, number, size=12, color=CYAN, ha='left',
             glowing=False)
        text(ax, bx + bw - 0.22, y + 0.30, note, size=10.5, color=GREY_L,
             ha='right', glowing=False)
        arrow(ax, (x0 + w + 0.12, y + bh / 2), (bx - 0.12, y + bh / 2), lw=1.4,
              color=col, ms=9)

    text(ax, 6.3, 0.78, 'the move that is not on this list: a plain summary keeps '
         'only %.0f%% of what later turns need after five rounds  (%.0f%% if it is '
         'told which lines are rules)'
         % (100 * plain[-1]['share'], 100 * aware[-1]['share']),
         size=11, color=RED, glowing=False)
    text(ax, 6.3, 0.32, 'the context window is a working set, not a log',
         size=13.5, color=CYAN)
    save(fig, os.path.join(HERE, 'day69_overview.png'))


if __name__ == '__main__':
    overview(); fig0(); fig1(); fig2(); fig3(); fig4(); fig5()
    print('wrote 7 figures')
