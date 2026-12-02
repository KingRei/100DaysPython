# IVF and product quantization: fitting a billion vectors in memory, and what an index still needs to be a database

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the inverted file,
nprobe, what a codebook actually stores, why rescoring exists, the OPQ rotation, four
ways to answer a filtered query, what happens to an index after the data keeps arriving,
and two failures that never raise.

A graph index skips most of the corpus but keeps every vector in memory at full
precision. The other family of indexes makes two decisions that have nothing to do with
each other: **where to look** - cut the space into cells and open a few of them - and
**what to store** - keep a handful of bytes per vector instead of a float array. This
day builds both from scratch, measures them separately, and then measures the half
nobody puts in the README: metadata filters, deletes, and data that arrives after the
index was trained.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2067%20-%20ivf%20and%20product%20quantization/imgs/day67_0.png?raw=true)

On the real corpus in `ivf_pq.py` - 50,000 vectors of 64 dimensions, 200 queries, k = 10:

| search | scanned | bytes/vector | recall@10 |
|---|---|---|---|
| brute force | 50,000 | 256 | 1.000 |
| IVF-Flat, nprobe 16 | 3,071 | 256 | 0.948 |
| IVF-PQ, 8 bytes | 3,071 | 8 | 0.403 |
| IVF-PQ + rescore 100 | 3,071 | 8 | 0.891 |

## Where to look: the inverted file

k-means over the corpus produces `nlist` centroids; every vector is filed under its
nearest one, and the index is literally the list of ids in each cell.

```python
def add(self, points):
    self.assign = self._nearest_cell(points)      # one cell per vector
    order = np.argsort(self.assign, kind='stable')
    starts = np.searchsorted(self.assign[order], np.arange(self.nlist + 1))
    self.lists = [order[starts[j]:starts[j + 1]] for j in range(self.nlist)]

def probe_order(self, q):
    """Which cells to look in, nearest centroid first."""
    d = -2 * q @ self.centroids.T + (self.centroids ** 2).sum(1)
    return np.argsort(d)
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2067%20-%20ivf%20and%20product%20quantization/imgs/day67_1.png?raw=true)

| nprobe | scanned | fraction of corpus | recall@10 |
|---|---|---|---|
| 1 | 207 | 0.41% | 0.674 |
| 2 | 390 | 0.78% | 0.769 |
| 4 | 766 | 1.53% | 0.849 |
| 8 | 1,531 | 3.06% | 0.899 |
| 16 | 3,071 | 6.14% | 0.948 |
| 32 | 6,206 | 12.41% | 0.980 |

256 cells hold 195 vectors on average (the rule of thumb is `sqrt(N)` = 223), but the
biggest holds 355 and the smallest 68 - a 1.8x imbalance. **nprobe is a fixed number of
cells, not a fixed amount of work.**

## What to store: one codebook per slice

The vector is cut into `m` slices; each slice gets its own k-means codebook of 256
centroids, so the whole vector becomes `m` bytes - one centroid number per slice.

```python
def train(self, x, iters=10, sample=20_000):
    self.dsub = d // self.m                  # 64 dims -> 8 slices of 8
    for j in range(self.m):
        sub = x[:, j * self.dsub:(j + 1) * self.dsub]
        self.codebooks[j], _ = kmeans(sub, self.ksub, iters=iters,
                                      seed=self.seed + j)

# and in IVFPQ.build, what gets encoded is not the vector but the residual:
base = self._rot(points)
base = base - self._rot(self.ivf.centroids)[self.ivf.assign]
```

| | reconstruction error | recall@10 |
|---|---|---|
| quantizing the vector | 0.5492 | 0.330 |
| quantizing the residual | 0.4516 | 0.403 |

The residual is the vector minus its cell centre. Because the data has already been
centred, one set of codebooks works in every cell and the same 8 bytes describe a
smaller spread.

## The ceiling is the compression, not the probing

The query never decompresses anything. It builds one table of distances from each slice
of the query to each codebook entry, and after that every vector costs `m` lookups:

```python
def adc_table(self, q):
    for j in range(self.m):
        qs = q[j * self.dsub:(j + 1) * self.dsub]
        t[j] = ((self.codebooks[j] - qs) ** 2).sum(1)
    return t

table = self.pq.adc_table(qc)
codes = self.codes[ids]
for j in range(self.pq.m):
    d += table[j][codes[:, j]]            # one table lookup per piece
```

| nprobe | IVF-Flat | IVF-PQ, 8 bytes |
|---|---|---|
| 4 | 0.849 | 0.397 |
| 16 | 0.948 | 0.403 |
| 32 | 0.980 | 0.401 |

Eight times the work buys IVF-PQ 0.004 of recall. **Once quantization error dominates,
probing more cells just finds more candidates to rank wrongly.**

## Rescoring is the knob that actually moves

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2067%20-%20ivf%20and%20product%20quantization/imgs/day67_2.png?raw=true)

```python
if rescore:
    short = ids[np.argsort(dists)[:rescore]]   # the PQ shortlist
    exact = points[short] @ q                  # the raw vectors, once
    return short[np.argsort(-exact)[:k]]
```

| shortlist rescored | recall@10 |
|---|---|
| 0 | 0.403 |
| 20 | 0.573 |
| 50 | 0.785 |
| 100 | 0.891 |
| 200 | 0.931 |

100 exact dot products - 0.20% of the corpus - take recall from 0.403 to 0.891. It also
means **the raw vectors have to be somewhere**: keep them in memory and the compression
bought nothing; put them on disk and every query ends in a few hundred random reads,
which is the design brief of the disk-resident indexes.

## How many bytes is a vector worth

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2067%20-%20ivf%20and%20product%20quantization/imgs/day67_3.png?raw=true)

| codes | bytes | vs float32 | recall@10, nprobe 16 |
|---|---|---|---|
| m = 4 | 4 | 64x | 0.275 |
| m = 8 | 8 | 32x | 0.403 |
| m = 16 | 16 | 16x | 0.624 |
| m = 32 | 32 | 8x | 0.836 |

Scalar quantization belongs next to that, but it has to be measured the same way to be
comparable. With no index at all - every vector, every query:

| representation | bytes | recall@10, exhaustive |
|---|---|---|
| float32 | 256 | 1.000 |
| int8, one scale for the corpus (SQ) | 64 | 0.972 |
| PQ, 8 codebooks | 8 | 0.311 |

SQ keeps every dimension and rounds it; PQ replaces the dimensions with codebook indexes,
eight times smaller again, and that is where the recall goes. They are not competing:
**SQ is for when memory is annoying, PQ is for when memory is the binding constraint.**

## Where the slice boundaries fall (OPQ)

| rotation | fattest slice | thinnest slice | recall@10 |
|---|---|---|---|
| none (axis aligned) | 32.8% | 6.3% | 0.403 |
| a random rotation | 13.5% | 11.4% | 0.429 |
| PCA + balanced dealing | 13.7% | 12.1% | 0.432 |

Every slice gets the same number of bits, so a corpus whose variance sits in a few
dimensions spends part of its code describing directions that hardly move. Rotating
first evens it out, for one matrix multiply per query. It is a measurement, not a law -
on a corpus that is already balanced it gives nothing.

## What the index costs

| | |
|---|---|
| raw vectors | 12.8 MB |
| codes (8 B x 50,000) | 0.4 MB |
| ids | 0.4 MB |
| centroids (256 x 64 floats) | 0.07 MB |
| index total | 0.9 MB, 14.8x smaller than the vectors |

At 100 million vectors that is 1.7 GB of index against 25.6 GB of raw vectors - the
difference between one machine and a fleet, except that rescoring reads the raw vectors.

## The first thing a database adds: a WHERE clause

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2067%20-%20ivf%20and%20product%20quantization/imgs/day67_4.png?raw=true)

| allowed | method | scanned | returned < k | recall@10 |
|---|---|---|---|---|
| 1% | post-filter | 3,071 | 100% | 0.013 |
| 1% | oversample x100 | 3,071 | 48% | 0.503 |
| 1% | pre-filter (bitmap) | 31 | 0% | 0.503 |
| 1% | just scan the allowed set | 509 | 0% | 1.000 |
| 10% | pre-filter (bitmap) | 312 | 0% | 0.804 |
| 10% | just scan the allowed set | 5,080 | 0% | 1.000 |
| 50% | pre-filter (bitmap) | 1,540 | 0% | 0.919 |
| 50% | just scan the allowed set | 25,086 | 0% | 1.000 |

At 1% selectivity, **scanning the allowed 509 vectors exactly is cheaper than the 3,071
the index would have read** - under some selectivity the right thing to do with an index
is not to use it. By 50% the ordering has reversed. The crossover is the number a query
planner needs, and almost no vector database exposes it.

Random filters are the easy case. When the allowed rows are 2% of the corpus but sit in
a handful of clusters - one customer, one language, one month - pre-filtering inside the
probed cells gives recall 0.212 and 6% of queries come back empty: **the cells the query
wants to open and the cells the filter allows are not the same cells.**

## The second thing: the data keeps moving

| deleting 10% | scanned | recall@10 |
|---|---|---|
| index untouched (deleted rows still returned) | 3,071 | 0.868 |
| tombstones filtered at query time | 2,764 | 0.943 |
| rebuilt on the survivors | 2,727 | 0.943 |

An inverted list is a far kinder place to delete than a graph: a tombstone here is a
skipped row, while in a proximity graph the dead point is still a stepping stone every
walk pays for. What a rebuild actually buys is the next table.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2067%20-%20ivf%20and%20product%20quantization/imgs/day67_5.png?raw=true)

Adding 12,500 vectors from 12 clusters the centroids have never seen, without retraining.
The left column is an index retrained on all 62,500 vectors, so both columns describe the
same data:

| | retrained on all of it | same old centroids |
|---|---|---|
| biggest list | 591 | 697 |
| imbalance (max / mean) | 2.42 | 2.85 |
| recall on the new region | 0.988 | 0.743 |
| vectors scanned | 4,124 | 4,485 |

The centroids are a model of the data as it was on the day they were trained. New data
piles into whichever cells happened to be nearest, and queries that land there scan more
to find less. Nothing errors. This is what a vector database means by compaction.

| k-means training sample | per centroid | imbalance | recall@10 |
|---|---|---|---|
| 1,000 | 3.9 | 5.98 | 0.793 |
| 5,000 | 19.5 | 2.57 | 0.836 |
| 50,000 | 195.3 | 1.38 | 0.940 |

Same data, same nprobe - only the training sample differs. FAISS prints a warning about
exactly this ratio.

## Two ways this goes wrong quietly

**Grading the compressed index against the uncompressed one.** IVF-PQ scores 0.403
against brute force and 0.414 against IVF-Flat, which is itself only 0.948. Two
approximations in a row, and the second one is invisible.

**Codebooks trained on vectors whose lengths vary.** Scale 25% of the corpus by three and
recall falls from 0.403 to 0.254 - while only 0% of the results come from the scaled
group. The damage is not that the long vectors won: k-means minimises squared error, so
**the long vectors captured the codebooks** and everything else is now described badly.
Day 65 had the mirror image, where a dot product let the long vectors win the ranking.

## The same three decisions, in five products

```python
# FAISS
index = faiss.index_factory(d, "IVF256,PQ8");  index.nprobe = 16
faiss.IndexRefineFlat(index)                      # the rescore above

# Milvus
index_params = {"index_type": "IVF_PQ", "params": {"nlist": 256, "m": 8, "nbits": 8}}
search_params = {"params": {"nprobe": 16}}
client.search(..., filter='tenant == "acme"')

# pgvector
CREATE INDEX ON docs USING ivfflat (v vector_cosine_ops) WITH (lists = 256);
SET ivfflat.probes = 16;        -- and ANALYZE, or the planner may ignore it

# Qdrant
quantization_config = {"product": {"compression": "x16"}}
search_params = {"quantization": {"rescore": True, "oversampling": 2.0}}

# Chroma / Pinecone
collection.query(query_embeddings=..., n_results=10, where={"tenant": "acme"})
index.query(vector=..., top_k=10, filter={"tenant": "acme"}, namespace="acme")
```

Every one of those is `nlist`, `nprobe`, and how many bytes a vector is worth, plus a
decision about rescoring that Qdrant is unusually honest about exposing. What the managed
services take off your hands is the second half of this article: filtered search that
works, and somebody else running the rebuild.

## Complexity

| Operation | Time | Space |
|---|---|---|
| train | O(iters · N · nlist · d) for the cells, plus m codebooks | O(nlist · d) |
| add | O(N · nlist · d) to assign, O(N · m · 256 · d/m) to encode | O(N · m) codes |
| search | O(nlist · d) to rank cells + O(nprobe · N/nlist · m) lookups | O(m · 256) table |
| rescore | O(shortlist · d) exact, needs the raw vectors | - |
| delete | O(1) tombstone | O(1) |

## References

- [Jégou, Douze & Schmid, *Product quantization for nearest neighbor search*](https://inria.hal.science/inria-00514462/document)
- [Ge, He, Ke & Sun, *Optimized Product Quantization*](https://ieeexplore.ieee.org/document/6678503)
- [FAISS wiki - guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index)
- [Subramanya et al., *DiskANN*](https://suhasjs.github.io/files/diskann_neurips19.pdf)
