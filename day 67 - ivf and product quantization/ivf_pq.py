"""Day 67 - IVF + Product Quantization, and what an index still is not.

Day 66's graph index skipped most of the corpus but kept every vector in
memory at full precision.  This module builds the other family: cut the space
into cells, look inside a few of them, and store what is inside as a handful
of bytes instead of a float vector.  Then it measures the part nobody puts in
the README - what happens when you filter by metadata, delete things, or add
data the codebooks have never seen.

Run it:  python ivf_pq.py
"""

import time

import numpy as np

CORPUS = {'docs': 50_000, 'dims': 64, 'clusters': 200, 'queries': 200, 'k': 10,
          'spread': 1.4, 'decay': 0.3}


# ------------------------------------------------------------------- data
def make_vectors(seed=0, **kw):
    """A corpus shaped like a real embedding set, not like random noise.

    Two properties matter for this day and neither is an accident: the points
    sit in overlapping clusters (so cutting the space into cells is worth
    doing), and the variance is spread unevenly over the dimensions (so where
    the subspace boundaries fall is worth arguing about).
    """
    cfg = dict(CORPUS, **kw)
    rng = np.random.default_rng(seed)
    dims, sigma = cfg['dims'], cfg['spread']
    spectrum = 1.0 / np.power(np.arange(1, dims + 1), cfg['decay'])

    centres = rng.standard_normal((cfg['clusters'], dims)) * spectrum
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)

    def draw(n):
        who = rng.integers(0, cfg['clusters'], size=n)
        noise = rng.standard_normal((n, dims)) * spectrum
        noise *= sigma / np.linalg.norm(noise, axis=1, keepdims=True)
        x = centres[who] + noise
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x.astype(np.float32), who

    pts, members = draw(cfg['docs'])
    qs, _ = draw(cfg['queries'])
    return {'cfg': cfg, 'points': pts, 'queries': qs, 'members': members,
            'centres': centres.astype(np.float32)}


def brute_force(points, queries, k=10):
    """The exact answer: every query against every vector."""
    sims = queries @ points.T
    idx = np.argpartition(-sims, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(sims, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def recall_at_k(found, gold, k=10):
    return float(np.mean([len(set(f[:k]) & set(g[:k])) for f, g in zip(found, gold)])) / k


def kmeans(x, n_clusters, iters=12, seed=0, minit=None):
    """Plain Lloyd's algorithm - the coarse quantizer and every PQ codebook."""
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), size=min(n_clusters, len(x)), replace=False)].copy()
    for _ in range(iters):
        d = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
        a = np.argmin(d, axis=1)
        for j in range(len(c)):
            m = a == j
            if m.any():
                c[j] = x[m].mean(0)
            else:                                   # an empty cell steals a point
                c[j] = x[rng.integers(0, len(x))]
    return c.astype(np.float32), a


# ------------------------------------------------------------------- IVF
class IVF:
    """Inverted file: one list per cell, a query only reads nprobe of them."""

    def __init__(self, nlist=256, seed=0):
        self.nlist = nlist
        self.seed = seed
        self.scanned = 0
        self.deleted = set()

    def train(self, points, iters=12):
        t0 = time.perf_counter()
        self.centroids, _ = kmeans(points, self.nlist, iters=iters, seed=self.seed)
        self.train_seconds = time.perf_counter() - t0
        return self

    def add(self, points):
        self.points = points
        self.assign = self._nearest_cell(points)
        order = np.argsort(self.assign, kind='stable')
        self.ids = order                                  # ids grouped by cell
        starts = np.searchsorted(self.assign[order], np.arange(self.nlist + 1))
        self.lists = [order[starts[j]:starts[j + 1]] for j in range(self.nlist)]
        return self

    def _nearest_cell(self, x):
        d = -2 * x @ self.centroids.T + (self.centroids ** 2).sum(1)[None, :]
        return np.argmin(d, axis=1)

    def probe_order(self, q):
        """Which cells to look in, nearest centroid first."""
        d = -2 * q @ self.centroids.T + (self.centroids ** 2).sum(1)
        return np.argsort(d)

    def candidates(self, q, nprobe):
        cells = self.probe_order(q)[:nprobe]
        ids = np.concatenate([self.lists[c] for c in cells]) if nprobe else np.array([], int)
        if self.deleted:
            ids = np.array([i for i in ids if i not in self.deleted], dtype=int)
        return ids

    def search(self, q, k=10, nprobe=8, allowed=None):
        ids = self.candidates(q, nprobe)
        if allowed is not None:
            ids = ids[allowed[ids]]                       # the bitmap pre-filter
        self.scanned += len(ids)
        if len(ids) == 0:
            return np.array([], dtype=int)
        sims = self.points[ids] @ q
        top = np.argsort(-sims)[:k]
        return ids[top]

    def list_stats(self):
        n = np.array([len(l) for l in self.lists])
        return {'mean': float(n.mean()), 'max': int(n.max()), 'min': int(n.min()),
                'empty': int((n == 0).sum()),
                'imbalance': float(n.max() / max(n.mean(), 1e-9))}


# -------------------------------------------------------------------- PQ
class PQ:
    """Product quantization: split the vector, keep one codebook per piece."""

    def __init__(self, m=8, nbits=8, seed=0):
        self.m, self.nbits, self.seed = m, nbits, seed
        self.ksub = 2 ** nbits

    def train(self, x, iters=10, sample=20_000):
        """Codebooks are trained on a sample, exactly as FAISS does it - what
        matters is how many points each centroid sees, not the corpus size."""
        d = x.shape[1]
        assert d % self.m == 0, 'dims must divide into m subspaces'
        self.dsub = d // self.m
        if sample and len(x) > sample:
            rng = np.random.default_rng(self.seed)
            x = x[rng.choice(len(x), size=sample, replace=False)]
        self.train_points = len(x)
        self.codebooks = np.zeros((self.m, self.ksub, self.dsub), dtype=np.float32)
        for j in range(self.m):
            sub = x[:, j * self.dsub:(j + 1) * self.dsub]
            self.codebooks[j], _ = kmeans(sub, self.ksub, iters=iters, seed=self.seed + j)
        return self

    def encode(self, x):
        codes = np.zeros((len(x), self.m), dtype=np.uint8 if self.nbits <= 8 else np.uint16)
        for j in range(self.m):
            sub = x[:, j * self.dsub:(j + 1) * self.dsub]
            c = self.codebooks[j]
            d = (sub ** 2).sum(1)[:, None] - 2 * sub @ c.T + (c ** 2).sum(1)[None, :]
            codes[:, j] = np.argmin(d, axis=1)
        return codes

    def decode(self, codes):
        out = np.zeros((len(codes), self.m * self.dsub), dtype=np.float32)
        for j in range(self.m):
            out[:, j * self.dsub:(j + 1) * self.dsub] = self.codebooks[j][codes[:, j]]
        return out

    def adc_table(self, q):
        """One (m x ksub) table per query: the distance from each piece of the
        query to each entry of that piece's codebook.  After this the scan is
        m table lookups per vector - no vector arithmetic at all."""
        t = np.zeros((self.m, self.ksub), dtype=np.float32)
        for j in range(self.m):
            qs = q[j * self.dsub:(j + 1) * self.dsub]
            t[j] = ((self.codebooks[j] - qs) ** 2).sum(1)
        return t

    def bytes_per_vector(self):
        return self.m * (1 if self.nbits <= 8 else 2)


class IVFPQ:
    """IVF for where to look, PQ for what is stored there - the FAISS default."""

    def __init__(self, nlist=256, m=8, nbits=8, residual=True, rotation=None, seed=0):
        self.ivf = IVF(nlist=nlist, seed=seed)
        self.pq = PQ(m=m, nbits=nbits, seed=seed)
        self.residual = residual
        self.rotation = rotation
        self.scanned = 0
        self.deleted = set()

    def _rot(self, x):
        return x if self.rotation is None else x @ self.rotation

    def build(self, points, train_iters=12):
        t0 = time.perf_counter()
        self.ivf.train(points, iters=train_iters).add(points)
        base = self._rot(points)
        if self.residual:
            base = base - self._rot(self.ivf.centroids)[self.ivf.assign]
        self.pq.train(base)
        self.codes = self.pq.encode(base)
        self.build_seconds = time.perf_counter() - t0
        return self

    def search(self, q, k=10, nprobe=8, rescore=0, points=None, allowed=None):
        cells = self.ivf.probe_order(q)[:nprobe]
        qr = self._rot(q)
        out_ids, out_dists = [], []
        for c in cells:
            ids = self.ivf.lists[c]
            if len(ids) == 0:
                continue
            # with residuals the query is re-centred on this cell, which is why
            # the same codebook can serve every cell in the index
            qc = qr - self._rot(self.ivf.centroids[c:c + 1])[0] if self.residual else qr
            table = self.pq.adc_table(qc)
            d = np.zeros(len(ids), dtype=np.float32)
            codes = self.codes[ids]
            for j in range(self.pq.m):
                d += table[j][codes[:, j]]            # one table lookup per piece
            out_ids.append(ids)
            out_dists.append(d)
        if not out_ids:
            return np.array([], dtype=int)
        ids = np.concatenate(out_ids)
        dists = np.concatenate(out_dists)
        if self.deleted:
            keep = np.array([i not in self.deleted for i in ids])
            ids, dists = ids[keep], dists[keep]
        if allowed is not None:
            keep = allowed[ids]
            ids, dists = ids[keep], dists[keep]
        self.scanned += len(ids)
        if len(ids) == 0:
            return np.array([], dtype=int)
        if rescore:
            short = ids[np.argsort(dists)[:rescore]]
            exact = points[short] @ q                 # the raw vectors, once
            return short[np.argsort(-exact)[:k]]
        return ids[np.argsort(dists)[:k]]

    def bytes_per_vector(self, dims, dtype_bytes=4):
        return {'raw': dims * dtype_bytes, 'codes': self.pq.bytes_per_vector(),
                'ratio': dims * dtype_bytes / self.pq.bytes_per_vector()}


# -------------------------------------------------------------- rotations
def pca_rotation(points, m, seed=0):
    """The cheap OPQ: rotate onto the principal axes, then deal the dimensions
    out so every subspace gets a similar share of the variance.

    PQ gives each subspace the same number of bits.  If the variance is not
    spread evenly, those bits are spent describing directions that barely
    move - which is exactly what an embedding looks like.
    """
    x = points - points.mean(0, keepdims=True)
    cov = (x.T @ x) / len(x)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(-vals)
    vals, vecs = vals[order], vecs[:, order]
    dsub = points.shape[1] // m
    buckets = [[] for _ in range(m)]
    load = np.zeros(m)
    for d in range(points.shape[1]):                 # greedy balanced dealing
        j = int(np.argmin(np.where([len(b) < dsub for b in buckets], load, np.inf)))
        buckets[j].append(d)
        load[j] += vals[d]
    perm = [d for b in buckets for d in b]
    return vecs[:, perm].astype(np.float32), vals, load


def random_rotation(dims, seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((dims, dims)))
    return q.astype(np.float32)


def subspace_energy(points, m, rotation=None):
    x = points if rotation is None else points @ rotation
    dsub = points.shape[1] // m
    e = [float(x[:, j * dsub:(j + 1) * dsub].var(0).sum()) for j in range(m)]
    return [round(v / sum(e), 4) for v in e]


# ------------------------------------------------------------ experiments
def nprobe_curve(ivf, points, queries, gold, probes=(1, 2, 4, 8, 16, 32), k=10):
    rows = []
    for n in probes:
        ivf.scanned = 0
        found = [ivf.search(q, k, nprobe=n) for q in queries]
        rows.append({'nprobe': n, 'recall': round(recall_at_k(found, gold, k), 3),
                     'scanned': int(ivf.scanned / len(queries)),
                     'fraction': round(ivf.scanned / len(queries) / len(points), 4)})
    return rows


def pq_curve(index, points, queries, gold, probes=(4, 8, 16, 32), k=10):
    rows = []
    for n in probes:
        index.scanned = 0
        found = [index.search(q, k, nprobe=n) for q in queries]
        rows.append({'nprobe': n, 'recall': round(recall_at_k(found, gold, k), 3),
                     'scanned': int(index.scanned / len(queries))})
    return rows


def rescore_curve(index, points, queries, gold, widths=(0, 20, 50, 100, 200),
                  nprobe=16, k=10):
    rows = []
    for w in widths:
        found = [index.search(q, k, nprobe=nprobe, rescore=w, points=points)
                 for q in queries]
        rows.append({'shortlist': w, 'recall': round(recall_at_k(found, gold, k), 3),
                     'exact_dots': w})
    return rows


def budget_table(points, queries, gold, dims, configs=((4, 8), (8, 8), (16, 8), (32, 8)),
                 nlist=256, nprobe=16, k=10, rescore=0, seed=0):
    rows = []
    for m, nbits in configs:
        ix = IVFPQ(nlist=nlist, m=m, nbits=nbits, seed=seed).build(points)
        found = [ix.search(q, k, nprobe=nprobe, rescore=rescore, points=points)
                 for q in queries]
        b = ix.bytes_per_vector(dims)
        rows.append({'m': m, 'nbits': nbits, 'bytes': b['codes'], 'raw': b['raw'],
                     'ratio': round(b['ratio'], 1),
                     'recall': round(recall_at_k(found, gold, k), 3),
                     'build': round(ix.build_seconds, 1)})
    return rows


def scalar_quantize(points):
    """Day 65's int8 again: one scale for the whole corpus, 4x smaller."""
    scale = float(np.abs(points).max())
    codes = np.round(points / scale * 127).astype(np.int8)
    return codes, scale


def sq_vs_pq(points, queries, gold, dims, k=10, nlist=256, nprobe=16, m=8, seed=0):
    rows = []
    exact = [np.argsort(-(points @ q))[:k] for q in queries]
    rows.append({'name': 'float32, exact', 'bytes': dims * 4,
                 'recall': round(recall_at_k(exact, gold, k), 3)})
    codes, scale = scalar_quantize(points)
    approx = codes.astype(np.float32) * (scale / 127)
    sq = [np.argsort(-(approx @ q))[:k] for q in queries]
    rows.append({'name': 'int8 per dimension (SQ)', 'bytes': dims,
                 'recall': round(recall_at_k(sq, gold, k), 3)})
    pq = PQ(m=m, nbits=8, seed=seed).train(points)
    pcodes = pq.encode(points)
    out = []
    for q in queries:
        t = pq.adc_table(q)
        d = np.zeros(len(points), dtype=np.float32)
        for j in range(m):
            d += t[j][pcodes[:, j]]
        out.append(np.argsort(d)[:k])
    rows.append({'name': 'PQ, %d codebooks' % m, 'bytes': m,
                 'recall': round(recall_at_k(out, gold, k), 3)})
    return rows


def residual_compare(points, queries, gold, dims, nlist=256, m=8, nprobe=16, k=10, seed=0):
    rows = []
    for residual in (False, True):
        ix = IVFPQ(nlist=nlist, m=m, residual=residual, seed=seed).build(points)
        found = [ix.search(q, k, nprobe=nprobe) for q in queries]
        err = float(np.linalg.norm(
            points - (ix.pq.decode(ix.codes) +
                      (ix.ivf.centroids[ix.ivf.assign] if residual else 0)),
            axis=1).mean())
        rows.append({'name': 'residual' if residual else 'raw vector',
                     'recall': round(recall_at_k(found, gold, k), 3),
                     'error': round(err, 4)})
    return rows


def rotation_compare(points, queries, gold, dims, nlist=256, m=8, nprobe=16, k=10, seed=0):
    rot, vals, load = pca_rotation(points, m, seed=seed)
    rows = []
    for name, R in (('none (axis aligned)', None),
                    ('a random rotation', random_rotation(dims, seed=seed)),
                    ('PCA + balanced split (OPQ-ish)', rot)):
        ix = IVFPQ(nlist=nlist, m=m, rotation=R, seed=seed).build(points)
        found = [ix.search(q, k, nprobe=nprobe) for q in queries]
        e = subspace_energy(points, m, R)
        rows.append({'name': name, 'recall': round(recall_at_k(found, gold, k), 3),
                     'max_share': round(max(e), 3), 'min_share': round(min(e), 3)})
    return rows


# ------------------------------------------------- the database half: filters
def filtered_gold(points, queries, allowed, k=10):
    """The exact answer *within* the allowed set - what a filter really asks."""
    ids = np.flatnonzero(allowed)
    sims = queries @ points[ids].T
    take = min(k, len(ids))
    idx = np.argsort(-sims, axis=1)[:, :take]
    return [ids[row] for row in idx]


def filter_table(ivf, points, queries, k=10, nprobe=16,
                 selectivities=(0.01, 0.10, 0.50), seed=0):
    """pre-filter, post-filter, oversample - and the scan nobody wants to admit."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in selectivities:
        allowed = rng.random(len(points)) < s
        gold = filtered_gold(points, queries, allowed, k)
        n_allowed = int(allowed.sum())

        short = 0
        post = []
        ivf.scanned = 0
        for q in queries:
            got = ivf.search(q, k, nprobe=nprobe)
            kept = [i for i in got if allowed[i]]
            short += len(kept) < k
            post.append(kept)
        rows.append({'selectivity': s, 'method': 'post-filter',
                     'recall': round(recall_at_k(post, gold, k), 3),
                     'scanned': int(ivf.scanned / len(queries)),
                     'short': round(short / len(queries), 3)})

        over = []
        prev_scan = rows[-1]['scanned']
        wide = int(min(len(points), k / max(s, 1e-9)))
        for q in queries:
            got = ivf.search(q, wide, nprobe=nprobe)
            over.append([i for i in got if allowed[i]][:k])
        rows.append({'selectivity': s, 'method': 'oversample x %d' % (wide // k),
                     'recall': round(recall_at_k(over, gold, k), 3),
                     'scanned': prev_scan,
                     'short': round(float(np.mean([len(o) < k for o in over])), 3)})

        ivf.scanned = 0
        pre = [ivf.search(q, k, nprobe=nprobe, allowed=allowed) for q in queries]
        rows.append({'selectivity': s, 'method': 'pre-filter (bitmap)',
                     'recall': round(recall_at_k(pre, gold, k), 3),
                     'scanned': int(ivf.scanned / len(queries)),
                     'short': round(float(np.mean([len(p) < k for p in pre])), 3)})

        ids = np.flatnonzero(allowed)
        scan = [ids[np.argsort(-(points[ids] @ q))[:k]] for q in queries]
        rows.append({'selectivity': s, 'method': 'just scan the allowed set',
                     'recall': round(recall_at_k(scan, gold, k), 3),
                     'scanned': n_allowed, 'short': 0.0})
    return rows


def correlated_filter(ivf, points, queries, members, k=10, nprobe=16, n_clusters=4):
    """The same 1% filter, but the allowed rows sit in a handful of clusters."""
    allowed = np.isin(members, np.arange(n_clusters))
    gold = filtered_gold(points, queries, allowed, k)
    ivf.scanned = 0
    pre = [ivf.search(q, k, nprobe=nprobe, allowed=allowed) for q in queries]
    return {'share': round(float(allowed.mean()), 4),
            'recall': round(recall_at_k(pre, gold, k), 3),
            'scanned': int(ivf.scanned / len(queries)),
            'empty': round(float(np.mean([len(p) == 0 for p in pre])), 3)}


# ------------------------------------------- the database half: writes
def deletion_table(points, queries, gold, k=10, nprobe=16, nlist=256,
                   fraction=0.10, seed=0):
    rng = np.random.default_rng(seed)
    ivf = IVF(nlist=nlist, seed=seed).train(points).add(points)
    dead = set(rng.choice(len(points), size=int(fraction * len(points)), replace=False).tolist())
    keep = np.ones(len(points), dtype=bool)
    keep[list(dead)] = False
    fresh_gold = filtered_gold(points, queries, keep, k)

    rows = []
    ivf.scanned = 0
    stale = [ivf.search(q, k, nprobe=nprobe) for q in queries]
    rows.append({'name': 'index untouched (deleted rows still returned)',
                 'recall': round(recall_at_k(stale, fresh_gold, k), 3),
                 'scanned': int(ivf.scanned / len(queries)),
                 'wasted': round(fraction, 3)})
    ivf.deleted = dead
    ivf.scanned = 0
    tomb = [ivf.search(q, k, nprobe=nprobe) for q in queries]
    rows.append({'name': 'tombstones filtered at query time',
                 'recall': round(recall_at_k(tomb, fresh_gold, k), 3),
                 'scanned': int(ivf.scanned / len(queries)),
                 'wasted': round(fraction, 3)})
    ivf.deleted = set()
    rebuilt = IVF(nlist=nlist, seed=seed).train(points[keep]).add(points[keep])
    rebuilt.scanned = 0
    back = np.flatnonzero(keep)
    reb = [back[rebuilt.search(q, k, nprobe=nprobe)] for q in queries]
    rows.append({'name': 'rebuilt on the survivors',
                 'recall': round(recall_at_k(reb, fresh_gold, k), 3),
                 'scanned': int(rebuilt.scanned / len(queries)), 'wasted': 0.0})
    return rows


def drift_table(world, k=10, nprobe=16, nlist=256, newcomers=0.25, seed=7):
    """New data arrives from somewhere the codebooks have never been."""
    points, dims = world['points'], world['cfg']['dims']
    base = IVF(nlist=nlist, seed=0).train(points).add(points)
    before = base.list_stats()                             # the index as it was

    extra = make_vectors(seed=seed, docs=int(newcomers * len(points)),
                         queries=120, clusters=12)
    merged = np.vstack([points, extra['points']])
    grown = IVF(nlist=nlist, seed=0)
    grown.centroids = base.centroids                       # no retraining
    grown.train_seconds = 0.0
    grown.add(merged)
    after = grown.list_stats()

    gold = brute_force(merged, extra['queries'], k)
    grown.scanned = 0
    found = [grown.search(q, k, nprobe=nprobe) for q in extra['queries']]
    stale_recall = recall_at_k(found, gold, k)

    retrained = IVF(nlist=nlist, seed=0).train(merged).add(merged)
    retrained.scanned = 0
    found2 = [retrained.search(q, k, nprobe=nprobe) for q in extra['queries']]
    return {'original': before, 'before': retrained.list_stats(), 'after': after,
            'stale_recall': round(stale_recall, 3),
            'stale_scanned': int(grown.scanned / len(extra['queries'])),
            'retrained_recall': round(recall_at_k(found2, gold, k), 3),
            'retrained_scanned': int(retrained.scanned / len(extra['queries'])),
            'new_docs': len(extra['points'])}


def training_sample(points, queries, gold, k=10, nprobe=16, nlist=256,
                    samples=(1_000, 5_000, 50_000), seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    for n in samples:
        sub = points[rng.choice(len(points), size=min(n, len(points)), replace=False)]
        ivf = IVF(nlist=nlist, seed=seed)
        ivf.centroids, _ = kmeans(sub, nlist, iters=12, seed=seed)
        ivf.train_seconds = 0.0
        ivf.add(points)
        ivf.scanned = 0
        found = [ivf.search(q, k, nprobe=nprobe) for q in queries]
        st = ivf.list_stats()
        rows.append({'sample': n, 'recall': round(recall_at_k(found, gold, k), 3),
                     'imbalance': round(st['imbalance'], 2), 'empty': st['empty'],
                     'per_centroid': round(min(n, len(points)) / nlist, 1)})
    return rows


def memory_table(index, points, dims, rescore=100):
    n = len(points)
    raw = n * dims * 4
    codes = n * index.pq.bytes_per_vector()
    centroids = index.ivf.nlist * dims * 4
    ids = n * 8                                     # the id in each inverted list
    return {'raw_mb': round(raw / 1e6, 1), 'codes_mb': round(codes / 1e6, 1),
            'centroids_mb': round(centroids / 1e6, 2), 'ids_mb': round(ids / 1e6, 1),
            'index_mb': round((codes + centroids + ids) / 1e6, 1),
            'ratio_without_raw': round(raw / (codes + centroids + ids), 1),
            'ratio_with_raw': round(raw / (raw + codes + centroids + ids), 2),
            'per_100m_gb': round((codes + centroids + ids) / n * 100e6 / 1e9, 1),
            'raw_100m_gb': round(dims * 4 * 100e6 / 1e9, 1)}


# ------------------------------------------------------------- quiet failures
def circular_baseline(ivf, index, points, queries, gold, k=10, nprobe=16):
    """Grading the compressed index against the uncompressed one."""
    flat = [ivf.search(q, k, nprobe=nprobe) for q in queries]
    pq = [index.search(q, k, nprobe=nprobe) for q in queries]
    return {'vs_brute_force': round(recall_at_k(pq, gold, k), 3),
            'vs_ivf_flat': round(recall_at_k(pq, flat, k), 3),
            'flat_vs_brute': round(recall_at_k(flat, gold, k), 3)}


def unnormalised_pq(world, k=10, nlist=256, m=8, nprobe=16, seed=0, share=0.25, scale=3.0):
    """PQ codebooks are trained on lengths as well as directions."""
    points = world['points'].copy()
    rng = np.random.default_rng(seed)
    big = rng.random(len(points)) < share
    points[big] *= scale
    gold = brute_force(world['points'], world['queries'], k)        # the honest answer
    ix = IVFPQ(nlist=nlist, m=m, seed=seed).build(points)
    found = [ix.search(q, k, nprobe=nprobe) for q in world['queries']]
    hits = np.mean([np.mean(big[f]) if len(f) else 0.0 for f in found])
    return {'recall': round(recall_at_k(found, gold, k), 3),
            'share': share, 'from_scaled': round(float(hits), 3)}


# --------------------------------------------------------------- printing
def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72 + '\n')


def table(rows, cols, widths=None, title=None):
    if title:
        print('  ' + title)
    widths = widths or [max(len(str(c)), max(len(str(r[c])) for r in rows)) + 2
                        for c in cols]
    print('    ' + ''.join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print('    ' + ''.join(str(r[c]).rjust(w) for c, w in zip(cols, widths)))
    print()


def main():
    cfg = CORPUS
    print(__doc__.strip().split('\n')[0])
    print('(about two minutes: it trains a coarse quantizer, eight codebooks,'
          ' and then seven more indexes)')
    world = make_vectors()
    points, queries = world['points'], world['queries']
    dims, k = cfg['dims'], cfg['k']
    gold = brute_force(points, queries, k)

    ivf = IVF(nlist=256).train(points).add(points)
    index = IVFPQ(nlist=256, m=8, nbits=8).build(points)

    # --------------------------------------------------------------- 1
    head(1, 'The short version')
    flat16 = nprobe_curve(ivf, points, queries, gold, probes=(16,), k=k)[0]
    pq16 = pq_curve(index, points, queries, gold, probes=(16,), k=k)[0]
    resc = rescore_curve(index, points, queries, gold, widths=(100,), nprobe=16, k=k)[0]
    mem = memory_table(index, points, dims)
    rows = [
        {'search': 'brute force', 'scanned': len(points), 'bytes/vector': dims * 4,
         'recall@10': 1.0},
        {'search': 'IVF-Flat, nprobe 16', 'scanned': flat16['scanned'],
         'bytes/vector': dims * 4, 'recall@10': flat16['recall']},
        {'search': 'IVF-PQ, 8 bytes', 'scanned': pq16['scanned'],
         'bytes/vector': index.pq.bytes_per_vector(), 'recall@10': pq16['recall']},
        {'search': 'IVF-PQ + rescore 100', 'scanned': pq16['scanned'],
         'bytes/vector': index.pq.bytes_per_vector(), 'recall@10': resc['recall']},
    ]
    table(rows, ['search', 'scanned', 'bytes/vector', 'recall@10'],
          title='%s vectors of %d dimensions, %d queries, k = %d'
                % (f"{len(points):,}", dims, len(queries), k))
    print('  Two separate decisions are hiding in that table.  **Where to look**')
    print('  is the inverted file: %s cells, and a query opens 16 of them, so it'
          % index.ivf.nlist)
    print('  scans %s vectors instead of %s.  **What to store** is product'
          % (f"{pq16['scanned']:,}", f"{len(points):,}"))
    print('  quantization: %d bytes per vector instead of %d, which is %dx less'
          % (index.pq.bytes_per_vector(), dims * 4,
             dims * 4 // index.pq.bytes_per_vector()))
    print('  memory for the vectors themselves - and it costs %.3f of the recall,'
          % (flat16['recall'] - pq16['recall']))
    print('  until the last line buys almost all of it back with 100 exact dot')
    print('  products.\n')

    # --------------------------------------------------------------- 2
    head(2, 'Where to look: the inverted file')
    rows = nprobe_curve(ivf, points, queries, gold, k=k)
    table(rows, ['nprobe', 'scanned', 'fraction', 'recall'])
    st = ivf.list_stats()
    print('  k-means on the corpus gives %d cells of %.0f vectors on average'
          % (ivf.nlist, st['mean']))
    print('  (the rule of thumb is sqrt(N) = %d cells).  The lists are not equal:'
          % int(np.sqrt(len(points))))
    print('  the biggest holds %d and the smallest %d, which is %.1fx imbalance -'
          % (st['max'], st['min'], st['imbalance']))
    print('  so **nprobe is not a fixed amount of work**, it is a fixed number of')
    print('  cells whose size nobody promised.\n')
    print('  Note what the first column is really buying: nprobe is the only')
    print('  query-time knob here, exactly like ef in a graph index, and the')
    print('  curve has the same shape - steep, then flat.\n')

    # --------------------------------------------------------------- 3
    head(3, 'What to store: one codebook per slice of the vector')
    print('  A %d-dimensional vector is cut into %d slices of %d dimensions.'
          % (dims, index.pq.m, index.pq.dsub))
    print('  Each slice gets its own codebook of %d centroids, so a vector becomes'
          % index.pq.ksub)
    print('  %d bytes: one codebook index per slice.  The query never decompresses'
          % index.pq.m)
    print('  anything - it builds a %d x %d table of distances once and then the'
          % (index.pq.m, index.pq.ksub))
    print('  scan is %d table lookups per vector.\n' % index.pq.m)
    rows = residual_compare(points, queries, gold, dims, k=k)
    table(rows, ['name', 'error', 'recall'],
          title='quantizing the vector itself, or what is left after the cell centre')
    print('  Quantizing the **residual** - the vector minus its cell centre -')
    print('  means every cell reuses the same codebooks on data that has already')
    print('  been centred, so the same %d bytes describe a smaller spread:'
          % index.pq.m)
    print('  reconstruction error %.4f against %.4f, recall %.3f against %.3f.\n'
          % (rows[1]['error'], rows[0]['error'], rows[1]['recall'], rows[0]['recall']))

    # --------------------------------------------------------------- 4
    head(4, 'The ceiling is the compression, not the probing')
    rows = pq_curve(index, points, queries, gold, k=k)
    table(rows, ['nprobe', 'scanned', 'recall'])
    print('  Compare that with section 2: IVF-Flat went %.3f -> %.3f over the same'
          % (nprobe_curve(ivf, points, queries, gold, probes=(4,), k=k)[0]['recall'],
             nprobe_curve(ivf, points, queries, gold, probes=(32,), k=k)[0]['recall']))
    print('  range, while IVF-PQ barely moves (%.3f -> %.3f) for 8x the work.'
          % (rows[0]['recall'], rows[-1]['recall']))
    print('  **Once the quantization error dominates, probing more cells finds')
    print('  more candidates it then ranks wrongly.**  Turning nprobe up is the')
    print('  most common way to spend money on nothing.\n')
    rows = rescore_curve(index, points, queries, gold, nprobe=16, k=k)
    table(rows, ['shortlist', 'exact_dots', 'recall'],
          title='the fix: rank the shortlist again with the real vectors')
    print('  %d exact dot products - %.2f%% of the corpus - take recall from %.3f'
          % (rows[3]['shortlist'], 100 * rows[3]['shortlist'] / len(points),
             rows[0]['recall'], ))
    print('  to %.3f.  This is Day 65\'s rule in a different costume: **search with'
          % rows[3]['recall'])
    print('  the cheap representation, decide with the expensive one**.  It also')
    print('  means the raw vectors have to be somewhere - which is the whole')
    print('  argument of section 7.\n')

    # --------------------------------------------------------------- 5
    head(5, 'How many bytes is a vector worth')
    rows = budget_table(points, queries, gold, dims, nprobe=16, k=k)
    table(rows, ['m', 'bytes', 'ratio', 'recall', 'build'],
          title='m codebooks of 8 bits each, no rescoring')
    print('  The curve is not linear in either direction: going from %d to %d bytes'
          % (rows[0]['bytes'], rows[1]['bytes']))
    print('  buys %.3f of recall, and the next doubling buys %.3f.  Past that the'
          % (rows[1]['recall'] - rows[0]['recall'],
             rows[2]['recall'] - rows[1]['recall']))
    print('  codes are big enough that you may as well ask what they are for.\n')
    rows = sq_vs_pq(points, queries, gold, dims, k=k)
    table(rows, ['name', 'bytes', 'recall'],
          title='the same three representations with no index at all '
                '(every vector, every query)')
    print('  Scalar quantization (Day 65\'s int8) keeps every dimension and rounds')
    print('  it: %d bytes, and the ranking barely notices.  PQ throws the'
          % rows[1]['bytes'])
    print('  dimensions away and keeps **a codebook index per slice**: %d bytes,'
          % rows[2]['bytes'])
    print('  %dx smaller than int8, and that is where the recall goes.  The two'
          % (rows[1]['bytes'] // rows[2]['bytes']))
    print('  are not competing - SQ is what you use when memory is merely')
    print('  annoying, PQ is what you use when it is the binding constraint.\n')

    # --------------------------------------------------------------- 6
    head(6, 'Where the slice boundaries fall (OPQ)')
    rows = rotation_compare(points, queries, gold, dims, k=k)
    table(rows, ['name', 'max_share', 'min_share', 'recall'],
          title='share of the variance held by the fattest and thinnest slice')
    print('  PQ gives every slice the same number of bits.  On this corpus the')
    print('  raw dimensions are not equal - the fattest slice holds %.1f%% of the'
          % (100 * rows[0]['max_share']))
    print('  variance and the thinnest %.1f%% - so a quarter of the code is spent'
          % (100 * rows[0]['min_share']))
    print('  describing directions that hardly move.  Rotating first evens that')
    print('  out (%.3f -> %.3f with a *random* rotation, %.3f once the rotation is'
          % (rows[0]['recall'], rows[1]['recall'], rows[2]['recall']))
    print('  PCA and the dimensions are dealt out to balance the slices).')
    print('  That is OPQ in one sentence, and it is worth %.3f of recall for one'
          % (rows[2]['recall'] - rows[0]['recall']))
    print('  matrix multiply per query.  **It is also a measurement, not a law:**')
    print('  on a corpus whose dimensions are already balanced it does nothing.\n')

    # --------------------------------------------------------------- 7
    head(7, 'What the index costs, and the catch')
    print('  %s vectors x %d dims x 4 bytes = %.1f MB of raw vectors.'
          % (f"{len(points):,}", dims, mem['raw_mb']))
    print('    codes      %6.1f MB   (%d bytes x %s vectors)'
          % (mem['codes_mb'], index.pq.bytes_per_vector(), f"{len(points):,}"))
    print('    ids        %6.1f MB   (which vector is in which list)' % mem['ids_mb'])
    print('    centroids  %6.2f MB   (%d x %d floats)'
          % (mem['centroids_mb'], index.ivf.nlist, dims))
    print('    index      %6.1f MB   = %sx smaller than the vectors\n'
          % (mem['index_mb'], mem['ratio_without_raw']))
    print('  At 100 million vectors that is %.1f GB of index against %.1f GB of'
          % (mem['per_100m_gb'], mem['raw_100m_gb']))
    print('  raw vectors - the difference between one machine and a fleet.')
    print('  **But section 4 rescores**, and rescoring reads the raw vectors.')
    print('  Keep them in memory and the compression bought nothing; put them on')
    print('  disk and every query ends with a few hundred random reads.  That is')
    print('  the whole design brief of the disk-resident indexes (DiskANN keeps a')
    print('  compressed copy in memory for the walk and the full vectors on SSD,')
    print('  which is this same split with a graph instead of an inverted file).\n')
    # --------------------------------------------------------------- 8
    head(8, 'The first thing a database adds: a WHERE clause')
    rows = filter_table(ivf, points, queries, k=k, nprobe=16)
    table(rows, ['selectivity', 'method', 'scanned', 'short', 'recall'],
          title='"where tenant = x" at three selectivities, nprobe 16')
    one = [r for r in rows if r['selectivity'] == 0.01]
    print('  Read the 1% block first.  **Post-filtering returns almost nothing**:')
    print('  the top 10 of the whole corpus contains %.1f%% of what the filtered'
          % (100 * one[0]['recall']))
    print('  query wanted, and %.0f%% of queries come back with fewer than k rows -'
          % (100 * one[0]['short']))
    over_k = int(one[1]['method'].split('x ')[-1]) * k
    print('  silently, because there is no error to raise.  Asking for %d results'
          % over_k)
    print('  and then filtering helps (%.3f) but still returns short on %.0f%% of'
          % (one[1]['recall'], 100 * one[1]['short']))
    print('  queries, and it does not read any less.')
    print('  Pre-filtering - restricting the scan to allowed rows inside the cells')
    print('  it was going to open anyway - reaches the same recall (%.3f) far'
          % (one[2]['recall']))
    print('  more cheaply (%d vectors scanned).  And then the last row: **scanning'
          % one[2]['scanned'])
    print('  the allowed set exactly reads %s vectors, fewer than the'
          % f"{one[3]['scanned']:,}")
    print('  %s the index would have read.**  Under some selectivity the right'
          % f"{one[0]['scanned']:,}")
    print('  thing to do with the index is not to use it.\n')
    half = [r for r in rows if r['selectivity'] == 0.50]
    print('  By 50%% selectivity the ordering has reversed: pre-filter %.3f for %s'
          % (half[2]['recall'], f"{half[2]['scanned']:,}"))
    print('  vectors against an exact scan of %s.  The crossover is the number'
          % f"{half[3]['scanned']:,}")
    print('  your query planner needs, and almost no vector database exposes it.\n')
    corr = correlated_filter(ivf, points, queries, world['members'], k=k, nprobe=16)
    print('  One more, because random filters are the easy case.  When the allowed')
    print('  rows are %.1f%% of the corpus but sit in a handful of clusters -'
          % (100 * corr['share']))
    print('  one customer, one language, one month - pre-filtering inside the')
    print('  probed cells gives recall %.3f and %.0f%% of queries come back empty:'
          % (corr['recall'], 100 * corr['empty']))
    print('  **the cells the query wants to open and the cells the filter allows')
    print('  are not the same cells.**  This is why filtered search is a feature')
    print('  of a database and not a property of an index.\n')

    # --------------------------------------------------------------- 9
    head(9, 'The second thing: things change after you built it')
    rows = deletion_table(points, queries, gold, k=k, nprobe=16)
    table(rows, ['name', 'scanned', 'recall'], title='deleting 10% of the corpus')
    print('  An inverted list is a much friendlier place to delete than a graph:')
    print('  a tombstone here is a skipped row (%.3f recall, the same as a full'
          % rows[1]['recall'])
    print('  rebuild), while in a proximity graph the dead point is still a')
    print('  stepping stone the walk has to pay for.  What rebuilding actually')
    print('  buys is the next section, not this one.\n')
    d = drift_table(world, k=k, nprobe=16)
    print('  Now add %s vectors from %d clusters the index has never seen, without'
          % (f"{d['new_docs']:,}", 12))
    print('  retraining the coarse quantizer:\n')
    rows = [{'': 'biggest list', 'before': d['before']['max'], 'after': d['after']['max']},  # noqa
            {'': 'imbalance (max/mean)', 'before': round(d['before']['imbalance'], 2),
             'after': round(d['after']['imbalance'], 2)},
            {'': 'recall on the new region', 'before': d['retrained_recall'],
             'after': d['stale_recall']},
            {'': 'vectors scanned', 'before': d['retrained_scanned'],
             'after': d['stale_scanned']}]
    table(rows, ['', 'before', 'after'],
          title='("before" is an index retrained on all %s vectors; "after" is '
                'the same old centroids' % f"{d['new_docs'] + len(points):,}")
    print('  The centroids are a **model of the data as it was on the day you')
    print('  trained them**.  New data does not spread itself across the old')
    print('  cells; it piles into whichever ones were nearest, the biggest list')
    print('  goes %d -> %d, and every query that lands there scans more to find'
          % (d['before']['max'], d['after']['max']))
    print('  less (%.3f against %.3f).  Nothing errors.  This is what a vector'
          % (d['stale_recall'], d['retrained_recall']))
    print('  database means by compaction, and it is the reason managed services')
    print('  talk about "index rebuilds" at all.\n')
    rows = training_sample(points, queries, gold, k=k, nprobe=16)
    table(rows, ['sample', 'per_centroid', 'imbalance', 'recall'],
          title='how many points the k-means saw, for the same %d cells' % 256)
    print('  Same index, same data, same nprobe - only the training sample')
    print('  differs.  %d points for %d centroids is %.1f points each, and it'
          % (rows[0]['sample'], 256, rows[0]['per_centroid']))
    print('  costs %.3f of recall.  (FAISS prints a warning about exactly this'
          % (rows[-1]['recall'] - rows[0]['recall']))
    print('  ratio, and it is the one warning worth reading.)\n')
    # --------------------------------------------------------------- 10
    head(10, 'Four ways this goes wrong quietly')
    circ = circular_baseline(ivf, index, points, queries, gold, k=k, nprobe=16)
    bad = unnormalised_pq(world, k=k, nprobe=16)
    print('  1. Grading the compressed index against the uncompressed one.')
    print('     IVF-PQ scores %.3f against brute force and %.3f against IVF-Flat,'
          % (circ['vs_brute_force'], circ['vs_ivf_flat']))
    print('     which is itself only %.3f.  Two approximations in a row, and the'
          % circ['flat_vs_brute'])
    print('     second one is invisible.\n')
    print('  2. Turning nprobe up to fix a recall problem that is quantization.')
    print('     Section 4: 8x the work for %.3f of recall.  The knob that moves'
          % (pq_curve(index, points, queries, gold, probes=(32,), k=k)[0]['recall']
             - pq_curve(index, points, queries, gold, probes=(4,), k=k)[0]['recall']))
    print('     is the shortlist, not the probe count.\n')
    print('  3. Training the codebooks on vectors whose lengths vary.  Scale %.0f%%'
          % (100 * bad['share']))
    print('     of the corpus by 3 and recall against the true answer falls from')
    print('     %.3f to %.3f - and only %.0f%% of the results come from the scaled'
          % (pq16['recall'], bad['recall'], 100 * bad['from_scaled']))
    print('     group, so the damage is not that the long vectors won.  k-means')
    print('     minimises squared error, so **the long vectors captured the')
    print('     codebooks** and everything else is now described badly.  (Day 65')
    print('     had the mirror image: with a dot product the long vectors win the')
    print('     ranking.  Same missing normalisation, opposite symptom.)\n')
    print('  4. Treating the index as a database.  Sections 8 and 9: a filter')
    print('     that returns fewer than k rows, and a corpus that grew.\n')

    # --------------------------------------------------------------- 11
    head(11, 'The same three decisions, in five products')
    print("""    FAISS      index = faiss.index_factory(d, "IVF256,PQ8")
               index.nprobe = 16
               faiss.IndexRefineFlat(index)         # section 4's rescore

    Milvus     index_params = {"index_type": "IVF_PQ",
                               "params": {"nlist": 256, "m": 8, "nbits": 8}}
               search_params = {"params": {"nprobe": 16}}
               client.search(..., filter='tenant == "acme"')

    pgvector   CREATE INDEX ON docs USING ivfflat (v vector_cosine_ops)
                 WITH (lists = 256);
               SET ivfflat.probes = 16;             -- and ANALYZE, or the
                                                    -- planner may ignore it

    Qdrant     quantization_config: {product: {compression: x16}}
               search_params: {quantization: {rescore: true, oversampling: 2.0}}

    Chroma     collection.query(query_embeddings=..., n_results=10,
                                where={"tenant": "acme"})   # HNSW underneath

    Pinecone   index.query(vector=..., top_k=10, filter={"tenant": "acme"},
                           namespace="acme")        # no index parameters at all
""")
    print('  Every one of those is nlist, nprobe, and how many bytes a vector is')
    print('  worth - plus a decision about rescoring, which Qdrant is unusually')
    print('  honest about exposing.  What you are buying from the managed ones is')
    print('  sections 8 and 9: filtered search that works, and somebody else')
    print('  running the rebuild.\n')

    # --------------------------------------------------------------- 12
    head(12, 'Assertions')
    check()
    print('all assertions passed')


def check():
    world = make_vectors(seed=3, docs=6_000, queries=60, clusters=40)
    points, queries, k = world['points'], world['queries'], 10
    gold = brute_force(points, queries, k)

    ivf = IVF(nlist=64, seed=1).train(points).add(points)
    assert sum(len(l) for l in ivf.lists) == len(points), 'every vector in exactly one list'
    assert ivf.list_stats()['max'] >= ivf.list_stats()['mean']

    # probing every cell is a full scan, and a full scan is exact
    full = [ivf.search(q, k, nprobe=ivf.nlist) for q in queries]
    assert recall_at_k(full, gold, k) == 1.0, 'nprobe = nlist must be exact'

    # recall is monotone in nprobe
    curve = nprobe_curve(ivf, points, queries, gold, probes=(1, 4, 16, 64), k=k)
    r = [row['recall'] for row in curve]
    assert all(b >= a - 1e-9 for a, b in zip(r, r[1:])), r

    # PQ: decoding a code must be the codebook entry it names
    pq = PQ(m=4, nbits=8, seed=0).train(points)
    codes = pq.encode(points[:50])
    dec = pq.decode(codes)
    for j in range(pq.m):
        want = pq.codebooks[j][codes[:, j]]
        assert np.allclose(dec[:, j * pq.dsub:(j + 1) * pq.dsub], want)

    # the ADC table must agree with decompressing and measuring directly
    q = queries[0]
    t = pq.adc_table(q)
    approx = np.array([sum(t[j][codes[i, j]] for j in range(pq.m)) for i in range(20)])
    exact = ((dec[:20] - q) ** 2).sum(1)
    assert np.allclose(approx, exact, atol=1e-4), (approx[:3], exact[:3])

    # residual coding must beat coding the raw vector at the same budget
    rows = residual_compare(points, queries, gold, world['cfg']['dims'],
                            nlist=64, m=4, nprobe=8, k=k)
    assert rows[1]['error'] < rows[0]['error'], rows

    # rescoring can only help, and rescoring the whole shortlist is IVF-Flat
    ix = IVFPQ(nlist=64, m=4, seed=1).build(points)
    plain = [ix.search(q, k, nprobe=8) for q in queries]
    resc = [ix.search(q, k, nprobe=8, rescore=200, points=points) for q in queries]
    assert recall_at_k(resc, gold, k) >= recall_at_k(plain, gold, k)

    # a filter must never invent a row outside the allowed set
    rng = np.random.default_rng(0)
    allowed = rng.random(len(points)) < 0.2
    got = ivf.search(queries[0], k, nprobe=8, allowed=allowed)
    assert all(allowed[i] for i in got), 'pre-filter leaked a forbidden row'

    # tombstoned rows must never come back
    ivf.deleted = set(range(0, 500))
    got = np.concatenate([ivf.search(q, k, nprobe=16) for q in queries[:20]])
    assert not any(i in ivf.deleted for i in got), 'a deleted row was returned'
    ivf.deleted = set()

    # the balanced rotation really does balance the slices
    rot, _, _ = pca_rotation(points, 4)
    before = subspace_energy(points, 4)
    after = subspace_energy(points, 4, rot)
    assert max(after) - min(after) < max(before) - min(before), (before, after)


if __name__ == '__main__':
    main()
