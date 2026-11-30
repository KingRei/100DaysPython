"""Figures for Day 68 - every number comes from importing retrieval.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import retrieval as T                  # noqa: E402

W = T.make_world()
BM = T.BM25(W['docs'])
DN = T.Dense(W['docs'], W['vocab'])
RR = T.Reranker(BM, W['docs'])
FAM = T.family_table(W, BM, DN)
ORACLE = T.recall_at_k(T.oracle(W), [q['gold'] for q in W['queries']])


def fig0():
    """The algorithm: an inverted index, and one BM25 score taken apart."""
    # a word that is specific (seen in a few dozen documents) and that one
    # document really leans on - otherwise the saturation row has nothing to say
    cands = [t for t in BM.df if 20 <= BM.df[t] <= 90]
    term = max(cands, key=lambda t: BM.postings[t][1].max())
    ids, tfs = BM.postings[term]
    pick = int(np.argmax(tfs))
    doc, tf = int(ids[pick]), float(tfs[pick])
    dl = float(BM.lengths[doc])
    idf = BM.idf(term)
    denom = tf + BM.k1 * (1 - BM.b + BM.b * dl / BM.avgdl)
    contrib = idf * (tf * (BM.k1 + 1)) / denom

    fig, ax = canvas(12.2, 6.4, xlim=(0, 12.2), ylim=(0, 6.4))
    text(ax, 6.1, 6.05, 'the index is a dictionary from word to documents, '
         'and the score is three corrections to "count the words"', size=14)

    # ---- left: the postings list
    text(ax, 0.35, 5.35, 'inverted index', size=13, color=TEAL_L, ha='left',
         glowing=False)
    box(ax, 0.35, 4.55, 2.0, 0.62, label='word %d' % term, edge=CYAN, lw=2.0, size=12)
    arrow(ax, (2.45, 4.86), (3.05, 4.86), lw=1.6, color=TEAL)
    order = [pick] + [j for j in range(len(ids)) if j != pick][:4]
    for j_i, j in enumerate(order):
        x = 3.15 + j_i * 1.18
        d, f = int(ids[j]), int(tfs[j])
        hot = d == doc
        box(ax, x, 4.55, 1.05, 0.62, label='doc %d' % d, edge=AMBER if hot else TEAL,
            lw=2.0 if hot else 1.4, size=10.5)
        text(ax, x + 0.52, 4.30, 'seen %dx' % f, size=9.5,
             color=AMBER if hot else GREY_L, glowing=False)
    text(ax, 9.25, 4.86, '... %d documents in all' % BM.df[term], size=11,
         color=GREY_L, ha='left', glowing=False)
    text(ax, 0.35, 4.05, 'only these documents are ever touched - everything '
         'else is never scored at all', size=11, color=GREY_L, ha='left',
         glowing=False)

    # ---- right: the score, taken apart
    y = 3.05
    text(ax, 0.35, y + 0.42, 'what document %d scores for that one word' % doc,
         size=13, color=TEAL_L, ha='left', glowing=False)
    parts = [
        ('idf', 'the word is in %d of %s documents' % (BM.df[term], f"{BM.N:,}"),
         '%.2f' % idf, CYAN),
        ('tf, saturated', 'it appears %d times here; counting them linearly '
         'would give %d, k1 = %.1f gives' % (int(tf), int(tf), BM.k1),
         '%.2f' % (tf * (BM.k1 + 1) / denom), AMBER),
        ('length', 'this document is %d words against an average of %d'
         % (int(dl), int(BM.avgdl)), 'b = %.2f' % BM.b, TEAL_L),
    ]
    for i, (name, why, value, col) in enumerate(parts):
        yy = y - i * 0.72
        box(ax, 0.35, yy - 0.26, 2.3, 0.56, label=name, edge=col, lw=1.6, size=11.5)
        text(ax, 2.85, yy, why, size=11, color=GREY_L, ha='left', glowing=False)
        text(ax, 11.85, yy, value, size=12, color=col, ha='right', glowing=False)
    text(ax, 0.35, y - 2.42, 'their product is this word\'s contribution: %.2f.  '
         'A query is the sum over its words.' % contrib, size=11.5, color=CYAN,
         ha='left', glowing=False)
    text(ax, 0.35, y - 2.92, 'on the real corpus: %s documents, %s postings, '
         '%.1f MB of index, recall@10 %.3f on questions asked in the '
         "corpus's own words" % (f"{BM.N:,}", f"{sum(len(v[0]) for v in BM.postings.values()):,}",
                        BM.posting_bytes() / 1e6, FAM[0]['bm25']),
         size=11, color=AMBER, ha='left', glowing=False)
    save(fig, os.path.join(HERE, 'day68_0.png'))


def fig1():
    """Three ways of asking, three different winners."""
    fig, ax = canvas(10.2, 6.0, xlim=(0, 10.2), ylim=(0, 6.0))
    text(ax, 5.1, 5.65, 'which retriever is better is a property of the question',
         size=15)
    base, h = 1.35, 3.1
    names = [('bm25', 'BM25', AMBER), ('dense', 'embedding', TEAL_L),
             ('grep', 'exact match', RED)]
    for g, row in enumerate(FAM):
        x0 = 1.15 + g * 3.0
        for j, (key, label, col) in enumerate(names):
            x = x0 + j * 0.62
            hgt = max(0.03, h * row[key])
            box(ax, x, base, 0.52, hgt, label=None, fill=NAVY, edge=col, lw=1.8)
            inside = row[key] > 0.85                     # keep clear of the ceiling
            text(ax, x + 0.26, base + hgt + (-0.26 if inside else 0.22),
                 '%.2f' % row[key], size=10.5, color=col, glowing=False)
        text(ax, x0 + 0.85, base - 0.32, row['family'], size=12.5, color=CYAN,
             glowing=False)
        text(ax, x0 + 0.85, base - 0.66, row['what'], size=9.5, color=GREY_L,
             glowing=False)
    ax.plot([0.9, 9.9], [base + h * ORACLE] * 2, '--', color=GREY, lw=1.2)
    text(ax, 9.85, base + h * ORACLE + 0.2, 'ceiling %.2f' % ORACLE, size=10.5,
         color=GREY_L, ha='right', glowing=False)
    text(ax, 5.1, 0.35, 'amber = BM25   teal = embedding   red = exact matching '
         '(which returns nothing at all on %.0f%% of the middle column)'
         % (100 * FAM[1]['empty']), size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day68_1.png'))


def fig2():
    """Fusion: no weight is right for every question."""
    rows = T.fusion_table(W, BM, DN)
    fig, ax = canvas(9.8, 6.0, xlim=(0, 9.8), ylim=(0, 6.0))
    text(ax, 4.9, 5.65, 'the fusion weight you ship is a bet on which questions '
         'get asked', size=14.5)
    x0, y0, w, h = 1.35, 1.45, 6.6, 3.4
    box(ax, x0, y0, w, h, label=None, edge=GREY, lw=1.0)
    cols = ['w0', 'w0.25', 'w0.5', 'w0.75', 'w1']
    colours = [TEAL_L, AMBER, RED]
    for row, col in zip(rows, colours):
        pts = [(x0 + w * i / (len(cols) - 1), y0 + h * row[c])
               for i, c in enumerate(cols)]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], '-o', color=col,
                lw=2.0, ms=5, zorder=4)
        text(ax, pts[-1][0] + 0.12, pts[-1][1], row['family'], size=11.5,
             color=col, ha='left', glowing=False)
        ax.plot([x0 + w + 0.95], [y0 + h * row['rrf']], 'D', color=col, ms=6)
    text(ax, x0 + w + 0.95, y0 - 0.32, 'RRF', size=11, color=GREY_L, glowing=False)
    for i, c in enumerate(cols):
        text(ax, x0 + w * i / (len(cols) - 1), y0 - 0.32,
             c.replace('w', ''), size=11, color=GREY_L, glowing=False)
    for v in (0.2, 0.4, 0.6, 0.8, 1.0):
        text(ax, x0 - 0.22, y0 + h * v, '%.1f' % v, size=10, color=GREY_L,
             ha='right', glowing=False)
    text(ax, x0 - 0.95, y0 + h / 2, 'recall@10', size=11, color=GREY_L,
         rotation=90, glowing=False)
    text(ax, x0 + w / 2, y0 - 0.72, 'weight on BM25  (0 = embedding only, '
         '1 = BM25 only)', size=11.5, color=GREY_L, glowing=False)
    text(ax, 4.9, 0.35, 'the diamonds are reciprocal rank fusion: best of all '
         'for one family, worst of all for another', size=11, color=GREY_L,
         glowing=False)
    save(fig, os.path.join(HERE, 'day68_2.png'))


def fig3():
    """Reranking: the ceiling, and the direction it can run."""
    rows = T.rerank_table(W, BM, DN, family='paraphrase')
    fig, ax = canvas(9.8, 5.8, xlim=(0, 9.8), ylim=(0, 5.8))
    text(ax, 4.9, 5.45, 'a reranker can only reorder what it was handed', size=15)
    x0, y0, w, h = 1.45, 1.45, 6.3, 3.1
    top = max(r['ceiling'] for r in rows) * 1.15
    for i, r in enumerate(rows):
        x = x0 + w * i / (len(rows) - 1)
        ax.plot([x, x], [y0, y0 + h * r['ceiling'] / top], color=GREY, lw=1.0)
        ax.plot([x], [y0 + h * r['ceiling'] / top], 'o', color=GREY_L, ms=6)
        ax.plot([x], [y0 + h * r['reranked'] / top], 'o', color=AMBER, ms=7)
        text(ax, x, y0 - 0.32, str(r['shortlist']), size=11, color=GREY_L,
             glowing=False)
    ax.plot([x0 + w * i / (len(rows) - 1) for i in range(len(rows))],
            [y0 + h * r['reranked'] / top for r in rows], '-', color=AMBER, lw=2.0)
    ax.plot([x0, x0 + w], [y0 + h * rows[0]['first_stage'] / top] * 2, '--',
            color=TEAL_L, lw=1.6)
    text(ax, x0 + 0.1, y0 + h * rows[0]['first_stage'] / top - 0.30,
         'first stage alone %.3f' % rows[0]['first_stage'], size=11,
         color=TEAL_L, ha='left', glowing=False)
    text(ax, x0 + 0.1, y0 + h * rows[-1]['ceiling'] / top + 0.22,
         'ceiling: the recall of the shortlist itself', size=11, color=GREY_L,
         ha='left', glowing=False)
    text(ax, x0 + w / 2, y0 - 0.74, 'shortlist size (and model calls per query)',
         size=11.5, color=GREY_L, glowing=False)
    text(ax, 4.9, 0.35, 'amber = after reranking.  It rises with the shortlist, '
         'never reaches the ceiling, and costs one pair at a time.',
         size=11, color=AMBER, glowing=False)
    save(fig, os.path.join(HERE, 'day68_3.png'))


def fig4():
    """The context budget: fewer, smaller, same answer."""
    rows = T.context_budget(W, BM, DN, RR)
    fig, ax = canvas(9.8, 4.3, xlim=(0, 9.8), ylim=(0, 4.3))
    text(ax, 4.9, 3.95, 'what a reranker is really for: making it safe to paste '
         'less', size=14.5)
    top = max(r['tokens'] for r in rows)
    for i, r in enumerate(rows):
        y = 2.75 - i * 0.95
        text(ax, 3.35, y + 0.24, r['what'], size=12, color=TEAL_L, ha='right',
             glowing=False)
        wbar = max(0.06, 3.5 * r['tokens'] / top)
        box(ax, 3.5, y, wbar, 0.48, label=None, fill=NAVY,
            edge=AMBER if i else GREY, lw=1.8)
        text(ax, 3.62 + wbar, y + 0.24, '%s tokens' % f"{r['tokens']:,}", size=11.5,
             color=AMBER if i else GREY_L, ha='left', glowing=False)
        text(ax, 9.65, y + 0.24, 'recall %.3f' % r['recall'], size=11.5,
             color=CYAN, ha='right', glowing=False)
    save(fig, os.path.join(HERE, 'day68_4.png'))


def fig5():
    """The agent: three branches, one measurement."""
    rows = T.agentic_table(W, BM, DN)
    fig, ax = canvas(10.4, 6.8, xlim=(0, 10.4), ylim=(0, 6.8))
    text(ax, 5.2, 6.45, 'the agent is not a new retriever - it is a choice '
         'between the old ones', size=14.5)
    branches = [('the question names something specific',
                 'grep it, then rank the hits', AMBER),
                ('its words are in the corpus', 'BM25, read 5, ask again', TEAL_L),
                ('they are not', 'embedding, read 5, ask again', CYAN)]
    for i, (cond, act, col) in enumerate(branches):
        y = 5.65 - i * 0.78
        text(ax, 3.55, y, cond, size=11.5, color=GREY_L,
             ha='right', glowing=False)
        arrow(ax, (3.7, y), (4.4, y), lw=1.5, color=col, ms=9)
        box(ax, 4.5, y - 0.26, 3.6, 0.52, label=act, edge=col, lw=1.6, size=11)
    base, h = 1.05, 2.45
    for g, row in enumerate(rows):
        x0 = 1.3 + g * 3.0
        for j, (key, col) in enumerate((('bm25', AMBER), ('dense', TEAL_L),
                                        ('agent', CYAN))):
            x = x0 + j * 0.6
            hgt = max(0.03, h * row[key])
            box(ax, x, base, 0.5, hgt, label=None, fill=NAVY, edge=col, lw=1.8)
            text(ax, x + 0.25, base + hgt + (-0.24 if row[key] > 0.85 else 0.2),
                 '%.2f' % row[key], size=10, color=col, glowing=False)
        text(ax, x0 + 0.85, base - 0.32, row['family'], size=12, color=GREY_L,
             glowing=False)
    text(ax, 5.2, 0.35, 'amber = BM25   teal = embedding   cyan = the loop above',
         size=11, color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day68_5.png'))


if __name__ == '__main__':
    fig0(); fig1(); fig2(); fig3(); fig4(); fig5()
    print('wrote 6 figures')
