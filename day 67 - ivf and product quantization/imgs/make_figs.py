"""Figures for Day 67 - every number comes from importing ivf_pq.py."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', '..', 'tools'))
sys.path.append(os.path.join(HERE, '..'))

from diagram_style import *            # noqa: E402
import ivf_pq as Q                     # noqa: E402

W = Q.make_vectors()
P, QS = W['points'], W['queries']
GOLD = Q.brute_force(P, QS, 10)
IVF = Q.IVF(nlist=256).train(P).add(P)
IX = Q.IVFPQ(nlist=256, m=8, nbits=8).build(P)
CURVE = Q.nprobe_curve(IVF, P, QS, GOLD)
AT16 = [r for r in CURVE if r['nprobe'] == 16][0]


def fig0():
    """The algorithm, drawn on a real two-dimensional index."""
    rng = np.random.default_rng(5)
    n, nlist, nprobe = 420, 16, 3
    pts = rng.random((n, 2)).astype(np.float32)
    small = Q.IVF(nlist=nlist, seed=2).train(pts, iters=20).add(pts)
    q = np.array([0.56, 0.52], dtype=np.float32)
    probed = small.probe_order(q)[:nprobe]
    scanned = int(sum(len(small.lists[c]) for c in probed))

    fig, ax = canvas(12.4, 6.6, xlim=(0, 12.4), ylim=(0, 6.6))
    text(ax, 6.2, 6.25, 'one index, two decisions: which cells to open, '
         'and how much of each vector to keep', size=14.5)

    # ---- left panel: the coarse quantizer
    size, ox, oy = 4.5, 0.45, 1.05
    place = lambda v: (ox + float(v[0]) * size, oy + float(v[1]) * size)
    cent = small.centroids
    for j in range(nlist):
        members = small.lists[j]
        on = j in probed
        for i in members:
            px, py = place(pts[i])
            ax.plot([px], [py], 'o', ms=4.2 if on else 3.0,
                    color=AMBER if on else TEAL, alpha=0.95 if on else 0.40, zorder=3)
        cx, cy = place(cent[j])
        ax.plot([cx], [cy], 'x', ms=9, mew=2.0,
                color=CYAN if on else TEAL_L, alpha=1.0 if on else 0.5, zorder=5)
        for i in members:                      # each vector tied to its centroid
            if not on:
                continue
            px, py = place(pts[i])
            ax.plot([cx, px], [cy, py], color=AMBER, lw=0.45, alpha=0.30, zorder=2)
    qx, qy = place(q)
    ax.plot([qx], [qy], '*', ms=17, color=RED, zorder=7)
    text(ax, ox + size / 2, oy + size + 0.36,
         '%d cells, the query opens %d' % (nlist, nprobe), size=12.5,
         color=TEAL_L, glowing=False)
    text(ax, ox + size / 2, oy - 0.42,
         'red star = the query   |   x = a cell centroid', size=11,
         color=GREY_L, glowing=False)
    text(ax, ox + size / 2, oy - 0.78,
         'amber = the %d vectors actually scanned, out of %d' % (scanned, n),
         size=11, color=AMBER, glowing=False)

    # ---- right panel: what one vector is stored as
    bx, by = 6.35, 4.35
    dims, m = 16, 4
    cell_w = 0.33
    text(ax, bx + dims * cell_w / 2, by + 1.25, 'and inside the cell, '
         'the vector itself is not kept', size=12.5, color=TEAL_L, glowing=False)
    for d in range(dims):
        box(ax, bx + d * cell_w, by, cell_w, 0.46, label=None, edge=TEAL, lw=1.0)
    for j in range(m):
        x0 = bx + j * (dims // m) * cell_w
        region(ax, x0 - 0.03, by - 0.10, (dims // m) * cell_w + 0.06, 0.66,
               label=None, alpha=0.18)
        text(ax, x0 + (dims // m) * cell_w / 2, by - 0.52, 'slice %d' % (j + 1),
             size=10.5, color=GREY_L, glowing=False)
        arrow(ax, (x0 + (dims // m) * cell_w / 2, by - 0.78),
              (x0 + (dims // m) * cell_w / 2, by - 1.30), lw=1.4, color=AMBER, ms=9)
        box(ax, x0 + 0.06, by - 1.92, (dims // m) * cell_w - 0.12, 0.56,
            label='%d' % [37, 201, 6, 148][j], fill=NAVY, edge=AMBER, lw=1.8, size=12)
        text(ax, x0 + (dims // m) * cell_w / 2, by - 2.28, '1 byte',
             size=10, color=AMBER, glowing=False)
    text(ax, bx + dims * cell_w / 2, by + 0.80,
         'one float per dimension  -  %d dims, %d bytes'
         % (W['cfg']['dims'], W['cfg']['dims'] * 4), size=11.5, color=GREY_L,
         glowing=False)
    text(ax, bx + dims * cell_w / 2, by - 2.74,
         'one codebook index per slice  -  %d slices, %d bytes'
         % (IX.pq.m, IX.pq.bytes_per_vector()), size=11.5, color=AMBER,
         glowing=False)
    text(ax, bx + dims * cell_w / 2, by - 3.58,
         '(drawn: 4 of the %d slices, 16 of the %d dimensions)'
         % (IX.pq.m, W['cfg']['dims']), size=10, color=GREY, glowing=False)
    text(ax, bx + dims * cell_w / 2, by - 3.20,
         'on the real corpus: %s of %s vectors scanned, %d bytes each, recall %.2f'
         % (f"{AT16['scanned']:,}", f"{len(P):,}", IX.pq.bytes_per_vector(),
            Q.pq_curve(IX, P, QS, GOLD, probes=(16,))[0]['recall']),
         size=11, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day67_0.png'))


def fig1():
    """nprobe: the recall-for-work curve, and where PQ stops following it."""
    pq = Q.pq_curve(IX, P, QS, GOLD, probes=(1, 2, 4, 8, 16, 32))
    fig, ax = canvas(9.6, 6.6, xlim=(0, 9.6), ylim=(0, 6.6))
    text(ax, 4.8, 6.25, 'more cells buys recall - until the bytes are the limit',
         size=15)
    x0, y0, w, h = 1.25, 1.70, 7.0, 3.70
    box(ax, x0, y0, w, h, label=None, edge=GREY, lw=1.0)
    xs = [np.log2(r['nprobe']) / 5.0 for r in CURVE]
    for ys, col, lab in ((([r['recall'] for r in CURVE]), TEAL_L, 'IVF-Flat'),
                         (([r['recall'] for r in pq]), AMBER, 'IVF-PQ, 8 bytes')):
        pxs = [x0 + w * t for t in xs]
        pys = [y0 + h * v for v in ys]
        ax.plot(pxs, pys, '-o', color=col, lw=2.0, ms=5.5, zorder=4)
        text(ax, pxs[-1] - 0.05, pys[-1] + 0.30, lab, size=12, color=col,
             ha='right', glowing=False)
    for r, t in zip(CURVE, xs):
        text(ax, x0 + w * t, y0 - 0.30, str(r['nprobe']), size=11, color=GREY_L,
             glowing=False)
        text(ax, x0 + w * t, y0 - 0.66, '%s' % f"{r['scanned']:,}", size=9.5,
             color=TEAL, glowing=False)
    text(ax, x0 + w / 2, y0 - 1.02, 'nprobe (and vectors scanned per query)',
         size=11.5, color=GREY_L, glowing=False)
    for v in (0.4, 0.6, 0.8, 1.0):
        text(ax, x0 - 0.22, y0 + h * v, '%.1f' % v, size=10.5, color=GREY_L,
             ha='right', glowing=False)
    text(ax, x0 - 0.95, y0 + h / 2, 'recall@10', size=11.5, color=GREY_L,
         rotation=90, glowing=False)
    text(ax, 4.8, 0.30, 'the gap is quantization error, and no amount of probing '
         'closes it', size=11.5, color=AMBER, glowing=False)
    save(fig, os.path.join(HERE, 'day67_1.png'))


def fig2():
    """Rescoring: the shortlist is cheap, the decision is exact."""
    rows = Q.rescore_curve(IX, P, QS, GOLD, nprobe=16)
    fig, ax = canvas(9.6, 5.4, xlim=(0, 9.6), ylim=(0, 5.4))
    text(ax, 4.8, 5.05, 'search with the 8-byte codes, decide with the real vectors',
         size=15)
    top = max(r['recall'] for r in rows)
    for i, r in enumerate(rows):
        y = 4.05 - i * 0.72
        lab = 'no rescoring' if r['shortlist'] == 0 else 'top %d rescored' % r['shortlist']
        text(ax, 2.55, y + 0.22, lab, size=12, color=TEAL_L, ha='right', glowing=False)
        bw = 5.0 * r['recall'] / top
        box(ax, 2.70, y, bw, 0.44, label=None,
            fill=NAVY, edge=AMBER if r['shortlist'] else GREY, lw=1.8)
        text(ax, 2.82 + bw, y + 0.22, '%.3f' % r['recall'], size=12,
             color=AMBER if r['shortlist'] else GREY_L, ha='left', glowing=False)
    text(ax, 4.8, 0.45, '%d exact dot products is %.2f%% of the corpus - '
         'the cheapest recall in this article'
         % (100, 100 * 100 / len(P)), size=11.5, color=CYAN, glowing=False)
    save(fig, os.path.join(HERE, 'day67_2.png'))


def fig3():
    """Bytes per vector against recall, with int8 for scale."""
    rows = Q.budget_table(P, QS, GOLD, W['cfg']['dims'], nprobe=16)
    sq = Q.sq_vs_pq(P, QS, GOLD, W['cfg']['dims'])
    fig, ax = canvas(9.6, 6.1, xlim=(0, 9.6), ylim=(0, 6.1))
    text(ax, 4.8, 5.75, 'what a vector is worth, in bytes', size=15)
    base = 1.45
    for i, r in enumerate(rows):
        x = 1.30 + i * 1.35
        hgt = 3.1 * r['recall']
        box(ax, x, base, 0.85, hgt, label=None, fill=NAVY, edge=AMBER, lw=1.8)
        text(ax, x + 0.42, base + hgt + 0.26, '%.3f' % r['recall'], size=11.5,
             color=AMBER, glowing=False)
        text(ax, x + 0.42, base - 0.30, '%d B' % r['bytes'], size=11.5,
             color=TEAL_L, glowing=False)
        text(ax, x + 0.42, base - 0.64, '%gx' % r['ratio'], size=10,
             color=GREY_L, glowing=False)
    x = 1.30 + len(rows) * 1.35 + 0.55
    hgt = 3.1 * sq[1]['recall']
    box(ax, x, base, 0.85, hgt, label=None, fill=NAVY, edge=TEAL_L, lw=1.8)
    text(ax, x + 0.42, base + hgt + 0.26, '%.3f' % sq[1]['recall'], size=11.5,
         color=TEAL_L, glowing=False)
    text(ax, x + 0.42, base - 0.30, '%d B' % sq[1]['bytes'], size=11.5,
         color=TEAL_L, glowing=False)
    text(ax, x + 0.42, base - 0.64, 'int8', size=10, color=GREY_L, glowing=False)
    text(ax, 4.8, 0.28, 'PQ codes (amber) at nprobe 16; int8 scalar quantization '
         '(teal) with no index at all - neither rescored', size=11.5,
         color=GREY_L, glowing=False)
    save(fig, os.path.join(HERE, 'day67_3.png'))


def fig4():
    """Filtering: four ways to answer the same WHERE clause."""
    rows = Q.filter_table(IVF, P, QS, nprobe=16)
    fig, ax = canvas(10.4, 7.0, xlim=(0, 10.4), ylim=(0, 7.0))
    text(ax, 5.2, 6.65, 'the same filtered query, four ways', size=15)
    blocks = [0.01, 0.10, 0.50]
    for b, sel in enumerate(blocks):
        y0 = 5.60 - b * 1.72
        text(ax, 0.30, y0 + 0.30, '%g%% of rows allowed' % (100 * sel), size=12,
             color=CYAN, ha='left', glowing=False)
        sub = [r for r in rows if r['selectivity'] == sel]
        for i, r in enumerate(sub):
            y = y0 - 0.16 - i * 0.32
            name = r['method']
            colour = RED if r['short'] > 0.1 else (AMBER if 'scan' not in name else TEAL_L)
            text(ax, 3.85, y, name, size=10.5, color=colour, ha='right', glowing=False)
            bw = max(0.05, 3.1 * r['recall'])
            ax.plot([3.95, 3.95 + bw], [y, y], color=colour, lw=5.0,
                    solid_capstyle='butt', zorder=3)
            text(ax, 7.20, y, '%.3f' % r['recall'], size=10.5, color=colour,
                 ha='left', glowing=False)
            text(ax, 9.95, y, '%s scanned' % f"{r['scanned']:,}", size=10.5,
                 color=GREY_L, ha='right', glowing=False)
    text(ax, 5.2, 0.42, 'red = returns fewer than k rows and says nothing about it',
         size=11.5, color=RED, glowing=False)
    save(fig, os.path.join(HERE, 'day67_4.png'))


def fig5():
    """Drift: the centroids are a model of the data you had that day."""
    d = Q.drift_table(W, nprobe=16)
    fig, ax = canvas(9.6, 5.4, xlim=(0, 9.6), ylim=(0, 5.4))
    text(ax, 4.8, 5.05, 'the centroids are a model of the data you had that day',
         size=15)
    pairs = [('biggest list', d['before']['max'], d['after']['max']),
             ('imbalance (max / mean)', round(d['before']['imbalance'], 2),
              round(d['after']['imbalance'], 2)),
             ('recall, new region', d['retrained_recall'], d['stale_recall']),
             ('vectors scanned', d['retrained_scanned'], d['stale_scanned'])]
    text(ax, 5.55, 4.35, 'retrained on all of it', size=12, color=TEAL_L,
         glowing=False)
    text(ax, 7.95, 4.35, 'same centroids', size=12, color=RED, glowing=False)
    for i, (name, before, after) in enumerate(pairs):
        y = 3.80 - i * 0.78
        text(ax, 4.55, y, name, size=12, color=GREY_L, ha='right', glowing=False)
        box(ax, 5.00, y - 0.26, 1.10, 0.52, label=str(before), edge=TEAL_L,
            lw=1.6, size=12)
        arrow(ax, (6.25, y), (6.95, y), lw=1.5, color=GREY, ms=9)
        box(ax, 7.40, y - 0.26, 1.10, 0.52, label=str(after), edge=RED,
            lw=1.6, size=12)
    text(ax, 4.8, 0.40, '%s new vectors from %d unseen clusters, '
         'nothing retrained, no error raised'
         % (f"{d['new_docs']:,}", 12), size=11.5, color=AMBER, glowing=False)
    save(fig, os.path.join(HERE, 'day67_5.png'))


if __name__ == '__main__':
    fig0(); fig1(); fig2(); fig3(); fig4(); fig5()
    print('wrote 6 figures')
