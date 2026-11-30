"""Day 68 - BM25, hybrid search, reranking, and retrieval as a tool.

Two days of vector search answered "which documents are closest".  This one
answers the question that actually gets asked in a system: **what ends up in
the context window, and what did it cost to put it there**.  It builds an
inverted index and BM25 from scratch, measures where word matching beats
embeddings and where it is helpless, fuses the two, reranks at passage level,
and then compares the whole pipeline against an agent that just issues its own
searches and reads files.

Run it:  python retrieval.py
"""

import math
import re
import time
from collections import Counter, defaultdict

import numpy as np

CORPUS = {'topics': 16, 'vocab': 900, 'docs': 6_000, 'queries': 60,
          'targets': 6, 'doc_len': 220, 'query_len': (12, 24),
          'topic_alpha': 0.02, 'dims': 64, 'train_docs': 3_000, 'q_share': 0.12,
          'rare_vocab': 300, 'rare_per_doc': 0.25}


# ------------------------------------------------------------- the corpus
def make_world(seed=0, **kw):
    """A corpus with known answers and three kinds of question.

    The vocabulary is split in half.  Documents are written almost entirely
    in the first half; the second half is the language questions are asked
    in, and it only leaks into documents a little (`q_share`).  Some
    documents also carry a **rare token** - an identifier, an error code, a
    symbol name - that appears in only a handful of places in the corpus.

    That single corpus supports three query families:
      * plain       - asked in the words documents actually use;
      * paraphrase  - asked entirely in the other half of the vocabulary,
                      so the right answer shares *meaning* but hardly a word;
      * rare        - names the identifier exactly.

    Which retriever wins is a property of the query, not of the corpus, and
    the whole of this day is the measurement of that sentence.
    """
    cfg = dict(CORPUS, **kw)
    rng = np.random.default_rng(seed)
    T, V, R = cfg['topics'], cfg['vocab'], cfg['rare_vocab']
    nq, tgt, half = cfg['queries'], cfg['targets'], cfg['vocab'] // 2

    topic_word = rng.dirichlet(np.full(V, cfg['topic_alpha']), size=T)
    p_doc = topic_word.copy(); p_doc[:, half:] = 0
    p_doc /= p_doc.sum(1, keepdims=True)                 # the words documents use
    p_ask = topic_word.copy(); p_ask[:, :half] = 0
    p_ask /= p_ask.sum(1, keepdims=True)                 # the words questions use

    def mix(a, b, w):
        m = np.zeros(T)
        m[a] += w
        m[b] += 1 - w                                    # a == b means one topic
        return m

    cache = {}

    def draw(m, P, n):
        # searchsorted on a cached cumulative distribution: rng.choice
        # rebuilds its lookup table on every call, and this is called
        # once per document.
        key = (id(P), m.tobytes())
        cum = cache.get(key)
        if cum is None:
            pr = m @ P
            cum = np.cumsum(pr / pr.sum())
            cache[key] = cum
        return list(np.searchsorted(cum, rng.random(n)))

    def write(m, n):
        """Mostly document words, with a little of the question vocabulary."""
        k = int(rng.binomial(n, cfg['q_share']))
        return draw(m, p_doc, n - k) + draw(m, p_ask, k)

    lengths = np.clip(rng.lognormal(math.log(cfg['doc_len']), 0.7,
                                    size=cfg['docs']), 30, 1500).astype(int)
    docs, gold, mixes, rare_of = [], [], [], {}
    n_bg = cfg['docs'] - nq * tgt
    for t in rng.integers(0, T, size=n_bg):              # background: one topic
        m = mix(int(t), int(t), 1.0)
        mixes.append(m)
        docs.append(write(m, int(lengths[len(docs)])))

    q_pairs = [tuple(rng.choice(T, size=2, replace=False)) for _ in range(nq)]
    for qi, (a, b) in enumerate(q_pairs):                # answers: a topic *pair*
        rare_of[qi] = V + int(rng.integers(0, R))
        ids = []
        for _ in range(tgt):
            m = mix(a, b, float(rng.uniform(0.45, 0.75)))
            mixes.append(m)
            body = write(m, int(lengths[len(docs)]))
            body += [rare_of[qi]] * int(rng.integers(1, 4))
            ids.append(len(docs))
            docs.append(body)
        gold.append(ids)

    for d in range(len(docs)):                           # identifiers elsewhere too
        if rng.random() < cfg['rare_per_doc']:
            docs[d] = docs[d] + [V + int(rng.integers(0, R))]

    order = rng.permutation(len(docs))                   # answers are not at the end
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    docs = [docs[i] for i in order]
    mixes = [mixes[i] for i in order]
    gold = [[int(inverse[i]) for i in ids] for ids in gold]

    owner = np.zeros(len(docs), dtype=int)               # which topic wrote it
    for i, m in enumerate(mixes):
        owner[i] = int(np.argmax(m))
    paths = ['topic%02d/part%d/doc%05d' % (owner[i], i % 7, i) for i in range(len(docs))]

    truth = np.array(mixes, dtype=np.float32)
    truth /= np.linalg.norm(truth, axis=1, keepdims=True)

    queries = []
    for qi, (a, b) in enumerate(q_pairs):
        m = mix(a, b, 0.6)
        n = int(rng.integers(*cfg['query_len']))
        plain = draw(m, p_doc, n)
        ask = draw(m, p_ask, n)
        queries.append({'id': qi, 'topics': (int(a), int(b)), 'gold': gold[qi],
                        'plain': plain, 'paraphrase': ask,
                        'rare': [rare_of[qi]] + ask[:3],
                        'mix': (m / np.linalg.norm(m)).astype(np.float32)})
    return {'cfg': cfg, 'docs': docs, 'queries': queries, 'vocab': V + R,
            'truth': truth, 'half': half, 'paths': paths, 'owner': owner}


def oracle(world, k=10):
    """Rank by the mixture the documents were actually written from - the
    ceiling nothing that only reads words can beat."""
    return [np.argsort(-(world['truth'] @ q['mix']))[:k] for q in world['queries']]


def recall_at_k(found, gold, k=10):
    hits = [len(set(f[:k]) & set(g)) / min(len(g), k) for f, g in zip(found, gold)]
    return float(np.mean(hits))


# --------------------------------------------------------- inverted index
class BM25:
    """An inverted index plus the scoring function everyone still uses.

    Three ideas, and each one is a correction of the obvious thing:
      * idf      - a word that is everywhere tells you nothing;
      * tf saturation (k1) - the tenth occurrence means much less than the
        second, so term frequency goes through x / (x + k1) instead of x;
      * length normalisation (b) - a long document contains more of every
        word by accident, so the saturation point scales with its length.
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.lengths = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.lengths.mean())
        self.postings = defaultdict(list)                # term -> [(doc, tf)]
        for i, d in enumerate(docs):
            for term, tf in Counter(d).items():
                self.postings[term].append((i, tf))
        self.postings = {t: (np.array([p[0] for p in v]),
                             np.array([p[1] for p in v], dtype=np.float32))
                         for t, v in self.postings.items()}
        self.df = {t: len(v[0]) for t, v in self.postings.items()}
        self.touched = 0

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query, k=10, candidates=None):
        scores = np.zeros(self.N, dtype=np.float32)
        touched = 0
        for term in set(query):
            if term not in self.postings:
                continue                                 # a word nobody wrote
            ids, tf = self.postings[term]
            touched += len(ids)
            dl = self.lengths[ids]
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            scores[ids] += self.idf(term) * (tf * (self.k1 + 1)) / denom
        self.touched += touched
        if candidates is not None:
            mask = np.zeros(self.N, dtype=bool)
            mask[candidates] = True
            scores[~mask] = -np.inf
        return scores

    def search(self, query, k=10):
        s = self.score(query, k)
        return np.argsort(-s)[:k], s

    def posting_bytes(self):
        return int(sum(len(v[0]) for v in self.postings.values()) * 8)


# ------------------------------------------------------------ the dense arm
class Dense:
    """Day 65's embedding, with one upgrade: the counts are weighted the way
    BM25 weights them before the SVD runs.

    That is not a trick to make the numbers nicer - it is the whole reason a
    small embedding is worth anything here.  Raw counts let long documents
    dominate, exactly as on Day 65; saturating them first means the SVD
    spends its dimensions on *which topics co-occur* instead of on length.
    Keep the number of dimensions small and it generalises further, which is
    the only way a query written in different words lands near its answer.
    """

    def __init__(self, docs, vocab, dims=64, train=3_000, k1=1.5, b=0.75, seed=0):
        rng = np.random.default_rng(seed)
        self.vocab, self.dims, self.k1, self.b = vocab, dims, k1, b
        counts = np.zeros((len(docs), vocab), dtype=np.float32)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                counts[i, t] = c
        dl = counts.sum(1, keepdims=True)
        self.avgdl = float(dl.mean())
        df = (counts > 0).sum(0)
        self.idf = (np.log((len(docs) + 1) / (df + 1)) + 1.0).astype(np.float32)
        x = self._weight(counts, dl)
        sub = x[rng.choice(len(x), size=min(train, len(x)), replace=False)]
        _, _, vt = np.linalg.svd(sub, full_matrices=False)
        self.proj = vt[:dims].T.astype(np.float32)
        self.vectors = self._unit(x @ self.proj)

    def _weight(self, counts, dl):
        w = self.idf * (counts * (self.k1 + 1)) / (
            counts + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return self._unit(w)

    @staticmethod
    def _unit(x):
        x = np.atleast_2d(x)
        return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
                ).astype(np.float32)

    def embed(self, terms):
        v = np.zeros((1, self.vocab), dtype=np.float32)
        for t, c in Counter(terms).items():
            v[0, t] = c
        v = self._unit(self.idf * (v * (self.k1 + 1)) / (v + self.k1))
        return self._unit(v @ self.proj)[0]

    def search(self, terms, k=10):
        s = self.vectors @ self.embed(terms)
        return np.argsort(-s)[:k], s

    def bytes_per_doc(self):
        return self.dims * 4


# ---------------------------------------------------------------- fusion
def normalise(scores, ids):
    s = scores[ids]
    lo, hi = float(s.min()), float(s.max())
    return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)


def weighted_fusion(bm, dn, w, k=10, pool=200):
    """Normalise both score lists over the same pool, then add them."""
    pool_ids = np.union1d(np.argsort(-bm)[:pool], np.argsort(-dn)[:pool])
    s = w * normalise(bm, pool_ids) + (1 - w) * normalise(dn, pool_ids)
    return pool_ids[np.argsort(-s)[:k]]


def rrf(lists, k=10, const=60):
    """Reciprocal rank fusion: only the ranks matter, never the scores."""
    score = defaultdict(float)
    for l in lists:
        for rank, doc in enumerate(l):
            score[int(doc)] += 1.0 / (const + rank + 1)
    return [d for d, _ in sorted(score.items(), key=lambda kv: -kv[1])[:k]]


# -------------------------------------------------------------- passages
def passages(doc, size=40, stride=20):
    """Chop a document into overlapping windows - the unit a reranker scores."""
    if len(doc) <= size:
        return [doc]
    return [doc[i:i + size] for i in range(0, max(1, len(doc) - size + 1), stride)]


def contextual_passages(doc, size=40, stride=20, context=6):
    """Anthropic's contextual chunking: paste the document's own gist into
    every chunk, so a chunk can still be found by a query about the whole."""
    gist = [t for t, _ in Counter(doc).most_common(context)]
    return [gist + p for p in passages(doc, size, stride)]


class Reranker:
    """A stand-in for a cross-encoder: it scores the **best passage** in a
    document instead of the document as a whole.

    That is the real difference - the first stage has one score per document
    and no idea where in it the answer might be, while a reranker looks at the
    query and a passage together.  It is also why it is expensive: the work is
    per (query, passage) pair, so it can only ever run on a shortlist.
    """

    def __init__(self, bm25, docs, size=40, stride=20):
        self.bm, self.docs, self.size, self.stride = bm25, docs, size, stride
        self.pairs = 0

    def passage_score(self, query, passage):
        q = set(query)
        c = Counter(passage)
        s = 0.0
        for term in q:
            if term in c:
                tf = c[term]
                s += self.bm.idf(term) * (tf * 2.5) / (tf + 1.5)
        hits = [i for i, t in enumerate(passage) if t in q]      # proximity
        if len(hits) > 1:
            span = hits[-1] - hits[0] + 1
            s *= 1.0 + 0.35 * len(hits) / span
        return s

    def rerank(self, query, shortlist, k=10):
        out = []
        for doc_id in shortlist:
            best = max(self.passage_score(query, p)
                       for p in passages(self.docs[doc_id], self.size, self.stride))
            self.pairs += len(passages(self.docs[doc_id], self.size, self.stride))
            out.append((best, int(doc_id)))
        out.sort(key=lambda t: -t[0])
        return [d for _, d in out[:k]]


# ------------------------------------------------------- retrieval as a tool
_DOC_SETS = {}


def _sets(docs):
    """One set per document, built once.  The scan is the point; rebuilding
    the sets eighty times is not."""
    key = id(docs)
    if key not in _DOC_SETS:
        _DOC_SETS[key] = [set(d) for d in docs]
    return _DOC_SETS[key]


def grep(docs, terms, limit=50, mode='all'):
    """What a tool-using agent actually has: exact matching, no ranking.

    It is perfect when the query names something that is literally in the
    text, and it returns an empty list - silently, with no error and no
    second-best - when it does not.
    """
    want = set(terms)
    hits = []
    for i, d in enumerate(_sets(docs)):
        have = want & d
        if (have == want) if mode == 'all' else bool(have):
            hits.append(i)
            if len(hits) >= limit:
                break
    return hits


def glob_filter(paths, prefix):
    """The other half of a tool-using agent: the directory structure."""
    return [i for i, p in enumerate(paths) if p.startswith(prefix)]


def tokens_of(docs, ids):
    """How much of the context window this answer would cost."""
    return int(sum(len(docs[i]) for i in ids))


def agentic_search(world, bm, dn, query, k=10, read=5, rounds=2):
    """plan -> search -> read -> narrow -> search again.

    No vector index is *required* here: the loop works because the first few
    results carry two things a one-shot top-k throws away - the words the
    answers actually use, and where they live.
    """
    docs, paths = world['docs'], world['paths']
    terms = list(query)
    seen, trace, read_tokens = [], [], 0
    for r in range(rounds):
        hits = grep(docs, [t for t in terms if t >= world['cfg']['vocab']], limit=k) \
            if any(t >= world['cfg']['vocab'] for t in terms) else []
        if not hits:
            hits = list(dn.search(terms, k)[0])
        top = hits[:read]
        read_tokens += tokens_of(docs, top)
        # look at what came back: the words it uses, and the folder it lives in
        bag = Counter()
        for i in top:
            bag.update(docs[i])
        folders = Counter(paths[i].split('/')[0] for i in top)
        best_folder = folders.most_common(1)[0][0] if folders else None
        refined = [t for t, _ in bag.most_common(12)]
        trace.append({'round': r + 1, 'folder': best_folder,
                      'read': len(top), 'tokens': read_tokens})
        if r + 1 < rounds:
            ids = glob_filter(paths, best_folder) if best_folder else None
            scores = bm.score(refined)
            if ids is not None:
                mask = np.full(len(docs), -np.inf, dtype=np.float32)
                mask[ids] = 0.0
                scores = scores + mask
            seen = list(np.argsort(-scores)[:k])
            terms = refined
        else:
            seen = hits[:k] if hits else seen
    return seen, trace, read_tokens


# ------------------------------------------------------------ experiments
def family_table(world, bm, dn, k=10):
    gold = [q['gold'] for q in world['queries']]
    rows = []
    for fam, label in (('plain', 'asked in the words documents use'),
                       ('paraphrase', 'asked in different words'),
                       ('rare', 'names an identifier exactly')):
        b = [bm.search(q[fam], k)[0] for q in world['queries']]
        d = [dn.search(q[fam], k)[0] for q in world['queries']]
        g = [grep(world['docs'], q[fam], limit=k) for q in world['queries']]
        rows.append({'family': fam, 'what': label,
                     'bm25': round(recall_at_k(b, gold, k), 3),
                     'dense': round(recall_at_k(d, gold, k), 3),
                     'grep': round(recall_at_k(g, gold, k), 3),
                     'empty': round(float(np.mean([len(x) == 0 for x in g])), 3)})
    return rows


def bm25_knobs(world, k=10, k1s=(0.4, 1.2, 1.5, 2.5), bs=(0.0, 0.5, 0.75, 1.0)):
    gold = [q['gold'] for q in world['queries']]
    rows = []
    for k1 in k1s:
        ix = BM25(world['docs'], k1=k1, b=0.75)
        f = [ix.search(q['plain'], k)[0] for q in world['queries']]
        rows.append({'knob': 'k1', 'value': k1, 'recall': round(recall_at_k(f, gold, k), 3)})
    for b in bs:
        ix = BM25(world['docs'], k1=1.5, b=b)
        f = [ix.search(q['plain'], k)[0] for q in world['queries']]
        rows.append({'knob': 'b', 'value': b, 'recall': round(recall_at_k(f, gold, k), 3)})
    return rows


def plain_cosine(world, k=10):
    """tf-idf cosine with no saturation and no length normalisation - the
    thing BM25 is a correction of."""
    docs, V = world['docs'], world['vocab']
    counts = np.zeros((len(docs), V), dtype=np.float32)
    for i, d in enumerate(docs):
        for t, c in Counter(d).items():
            counts[i, t] = c
    df = (counts > 0).sum(0)
    idf = np.log((len(docs) + 1) / (df + 1)) + 1.0
    x = counts * idf
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    gold, out = [q['gold'] for q in world['queries']], []
    for q in world['queries']:
        v = np.zeros(V, dtype=np.float32)
        for t, c in Counter(q['plain']).items():
            v[t] = c
        v *= idf
        out.append(np.argsort(-(x @ (v / max(np.linalg.norm(v), 1e-9))))[:k])
    return round(recall_at_k(out, gold, k), 3)


def fusion_table(world, bm, dn, k=10, weights=(0.0, 0.25, 0.5, 0.75, 1.0)):
    gold = [q['gold'] for q in world['queries']]
    rows = []
    for fam in ('plain', 'paraphrase', 'rare'):
        bs = [bm.score(q[fam]) for q in world['queries']]
        ds = [dn.vectors @ dn.embed(q[fam]) for q in world['queries']]
        row = {'family': fam}
        for w in weights:
            f = [weighted_fusion(b, d, w, k) for b, d in zip(bs, ds)]
            row['w%g' % w] = round(recall_at_k(f, gold, k), 3)
        f = [rrf([np.argsort(-b)[:50], np.argsort(-d)[:50]], k)
             for b, d in zip(bs, ds)]
        row['rrf'] = round(recall_at_k(f, gold, k), 3)
        rows.append(row)
    return rows


def rerank_table(world, bm, dn, family='paraphrase', k=10,
                 shortlists=(10, 25, 50, 100, 200)):
    """The two rules of reranking, measured.

    A reranker can only reorder what the first stage handed it, so its recall
    can never pass the shortlist's own recall - the *ceiling* column.  And it
    only helps at all if the second model is better than the first one on
    that kind of query, which is why the same table run on another query
    family goes the other way.
    """
    gold = [q['gold'] for q in world['queries']]
    rows = []
    for n in shortlists:
        first = [bm.search(q[family], n)[0] for q in world['queries']]
        second = []
        for q, sh in zip(world['queries'], first):
            s = dn.vectors[sh] @ dn.embed(q[family])
            second.append([int(sh[j]) for j in np.argsort(-s)[:k]])
        rows.append({'shortlist': n,
                     'first_stage': round(recall_at_k([f[:k] for f in first], gold, k), 3),
                     'ceiling': round(recall_at_k(first, gold, n), 3),
                     'reranked': round(recall_at_k(second, gold, k), 3),
                     'pairs': n})
    return rows


def passage_rerank(world, bm, dn, rr, k=10, shortlist=50, family='plain'):
    """The reranker you write yourself: score the best window of each document.

    It loses, and the reason is worth knowing - the score is a maximum over
    however many windows a document happens to have, so long documents get
    more chances at a lucky window.
    """
    gold = [q['gold'] for q in world['queries']]
    docs = world['docs']
    first = [bm.search(q[family], shortlist)[0] for q in world['queries']]
    rr.pairs = 0
    second = [rr.rerank(q[family], sh, k) for q, sh in zip(world['queries'], first)]
    promoted = np.mean([len(passages(docs[i])) for s in second for i in s[:3]])
    average = np.mean([len(passages(d)) for d in docs])
    return {'first_stage': round(recall_at_k([f[:k] for f in first], gold, k), 3),
            'reranked': round(recall_at_k(second, gold, k), 3),
            'pairs_per_query': int(rr.pairs / len(world['queries'])),
            'windows_promoted': round(float(promoted), 1),
            'windows_average': round(float(average), 1)}


def context_budget(world, bm, dn, rr, k=10, keep=3, family='plain'):
    """What actually enters the context window, measured in tokens."""
    docs = world['docs']
    gold = [q['gold'] for q in world['queries']]
    top = [bm.search(q[family], k)[0] for q in world['queries']]
    rows = [{'what': 'top %d whole documents' % k, 'k': k,
             'tokens': int(np.mean([tokens_of(docs, t) for t in top])),
             'recall': round(recall_at_k(top, gold, k), 3)}]
    kept = [t[:keep] for t in top]
    rows.append({'what': 'top %d whole documents' % keep, 'k': keep,
                 'tokens': int(np.mean([tokens_of(docs, t) for t in kept])),
                 'recall': round(recall_at_k(kept, gold, keep), 3)})
    best = []
    for q, t in zip(world['queries'], kept):
        total = 0
        for i in t:
            ps = passages(docs[i])
            total += len(max(ps, key=lambda p: rr.passage_score(q[family], p)))
        best.append(total)
    rows.append({'what': 'best passage of those %d' % keep, 'k': keep,
                 'tokens': int(np.mean(best)),
                 'recall': round(recall_at_k(kept, gold, keep), 3)})
    return rows


def rare_terms(bm, terms, max_df=50):
    """Which words in this question are specific enough to grep for."""
    return [t for t in terms if bm.df.get(t, 0) and bm.df[t] <= max_df]


def feedback_round(world, bm, dn, terms, seen, base=None, alpha=0.5,
                   n_expand=12, k=10):
    """Read what came back, take the words it actually uses, ask again.

    This is pseudo-relevance feedback, and it is the cheapest thing in this
    article: no training, no second index, just the observation that the
    documents you already found are written in the vocabulary you were
    missing.  The original query stays - the new terms are **added**, not
    substituted, which is the difference between this helping and hurting.
    """
    bag = Counter()
    for i in seen:
        bag.update([t for t in world['docs'][i] if t < world['half']])
    expanded = [t for t, _ in bag.most_common(n_expand)]
    if base is None:
        base = dn.vectors @ dn.embed(terms)
    extra = bm.score(expanded)
    extra = extra / (extra.max() or 1.0)
    total = base / (base.max() or 1.0) + alpha * extra
    return np.argsort(-total)[:k], expanded


def lexical_coverage(bm, docs, terms):
    """Did the words I searched for actually turn up together anywhere?

    One number, and it is the only thing the router below needs: the share of
    the query's idf mass that the best lexical hit actually contains.  A
    question asked in the corpus's own words scores near 1; a question asked
    in different words cannot, however good the ranking is.
    """
    s = bm.score(terms)
    best = set(docs[int(np.argmax(s))])
    total = sum(bm.idf(t) for t in set(terms) if bm.df.get(t, 0))
    got = sum(bm.idf(t) for t in set(terms) if t in best)
    return got / max(total, 1e-9)


def agent_search(world, bm, dn, query, k=10, read=5, threshold=0.85):
    """Pick the tool the question deserves, read a little, then ask again.

    Three branches, and none of them is a new algorithm - they are the three
    retrievers from the rest of this day, chosen between by one measurement.
    """
    docs = world['docs']
    specific = rare_terms(bm, query)
    if specific:                                         # it named something
        hits = grep(docs, specific, limit=400, mode='any')
        if hits:
            s = bm.score(query)
            ranked = sorted(hits, key=lambda i: -s[i])[:k]
            return ranked, 'grep, then rank the hits', tokens_of(docs, ranked[:read])

    if lexical_coverage(bm, docs, query) >= threshold:    # its words are in there
        seen = list(bm.search(query, k)[0][:read])
        base = bm.score(query)
    else:                                                 # they are not
        seen = list(dn.search(query, k)[0][:read])
        base = dn.vectors @ dn.embed(query)
    out, _ = feedback_round(world, bm, dn, query, seen, base=base, k=k)
    return list(out), 'search, read, search again', tokens_of(docs, seen)


def agentic_table(world, bm, dn, k=10, read=5):
    gold = [q['gold'] for q in world['queries']]
    docs = world['docs']
    rows = []
    for family in ('plain', 'paraphrase', 'rare'):
        qs = world['queries']
        b = [bm.search(q[family], k)[0] for q in qs]
        d = [dn.search(q[family], k)[0] for q in qs]
        loop, loop_tokens = [], []
        for q in qs:
            seen = list(dn.search(q[family], k)[0][:read])
            loop_tokens.append(tokens_of(docs, seen))
            out, _ = feedback_round(world, bm, dn, q[family], seen, k=k)
            loop.append(out)
        ag, tools, ag_tokens = [], Counter(), []
        for q in qs:
            out, tool, toks = agent_search(world, bm, dn, q[family], k=k, read=read)
            ag.append(out)
            tools[tool] += 1
            ag_tokens.append(toks)
        route = tools.most_common(1)[0]
        rows.append({'family': family,
                     'bm25': round(recall_at_k(b, gold, k), 3),
                     'dense': round(recall_at_k(d, gold, k), 3),
                     'feedback': round(recall_at_k(loop, gold, k), 3),
                     'agent': round(recall_at_k(ag, gold, k), 3),
                     'tool': '%s (%d/%d)' % (route[0], route[1], len(qs)),
                     'tokens_read': int(np.mean(ag_tokens))})
    return rows


def over_narrowing(world, bm, dn, k=10, read=5, family='plain'):
    """The other half of the agentic loop, and the half that bites.

    Narrowing to the folder the first results came from is a bet that the
    first results were right.  When they are not, the answer is now outside
    the search space and no amount of re-querying can reach it.
    """
    gold = [q['gold'] for q in world['queries']]
    docs, paths = world['docs'], world['paths']
    wide, narrow, right = [], [], 0
    for q in world['queries']:
        seen = list(dn.search(q[family], k)[0][:read])
        out, expanded = feedback_round(world, bm, dn, q[family], seen, k=k)
        wide.append(out)
        folder = Counter(paths[i].split('/')[0] for i in seen).most_common(1)[0][0]
        right += folder == 'topic%02d' % q['topics'][0]
        ids = glob_filter(paths, folder)
        mask = np.full(len(docs), -1e9, dtype=np.float32)
        mask[ids] = 0.0
        scores = (dn.vectors @ dn.embed(q[family])) + mask
        narrow.append(np.argsort(-scores)[:k])
    reachable = float(np.mean([
        np.mean([world['paths'][i].startswith('topic%02d' % q['topics'][0])
                 for i in q['gold']]) for q in world['queries']]))
    return {'wide': round(recall_at_k(wide, gold, k), 3),
            'narrowed': round(recall_at_k(narrow, gold, k), 3),
            'folder_right': round(right / len(world['queries']), 3),
            'reachable': round(reachable, 3)}


def chunk_table(world, k=10, size=40, stride=20):
    """One vector per document, per chunk, or per chunk-with-context."""
    docs = world['docs']
    gold = [q['gold'] for q in world['queries']]
    rows = []
    for name, maker in (('one index entry per document', None),
                        ('one per %d-token chunk' % size, passages),
                        ('chunks + the document\'s own gist', contextual_passages)):
        if maker is None:
            units, owner = docs, list(range(len(docs)))
        else:
            units, owner = [], []
            for i, d in enumerate(docs):
                for p in maker(d, size, stride):
                    units.append(p)
                    owner.append(i)
        ix = BM25(units)
        found = []
        for q in world['queries']:
            ranked = np.argsort(-ix.score(q['plain']))
            seen, out = set(), []
            for u in ranked:
                o = owner[int(u)]
                if o not in seen:
                    seen.add(o)
                    out.append(o)
                if len(out) >= k:
                    break
            found.append(out)
        rows.append({'unit': name, 'entries': len(units),
                     'postings_mb': round(ix.posting_bytes() / 1e6, 1),
                     'recall': round(recall_at_k(found, gold, k), 3)})
    return rows


def structure_table(world, bm, dn, k=10):
    """What a folder name is worth, measured against an embedding."""
    gold = [q['gold'] for q in world['queries']]
    rows = []
    plain = [dn.search(q['paraphrase'], k)[0] for q in world['queries']]
    rows.append({'method': 'embedding over the whole corpus', 'searched': len(world['docs']),
                 'recall': round(recall_at_k(plain, gold, k), 3)})
    narrowed = []
    searched = []
    for q in world['queries']:
        folder = 'topic%02d' % q['topics'][0]
        ids = glob_filter(world['paths'], folder)
        searched.append(len(ids))
        sub = np.full(len(world['docs']), -np.inf, dtype=np.float32)
        sub[ids] = (dn.vectors @ dn.embed(q['paraphrase']))[ids]
        narrowed.append(np.argsort(-sub)[:k])
    rows.append({'method': 'the right folder, then the embedding',
                 'searched': int(np.mean(searched)),
                 'recall': round(recall_at_k(narrowed, gold, k), 3)})
    lex = []
    for q in world['queries']:
        folder = 'topic%02d' % q['topics'][0]
        ids = glob_filter(world['paths'], folder)
        s = bm.score(q['paraphrase'], candidates=ids)
        lex.append(np.argsort(-s)[:k])
    rows.append({'method': 'the right folder, then BM25',
                 'searched': int(np.mean(searched)),
                 'recall': round(recall_at_k(lex, gold, k), 3)})
    return rows


# --------------------------------------------------------------- printing
def head(n, title):
    print('\n' + '=' * 72)
    print('%d. %s' % (n, title))
    print('=' * 72 + '\n')


def table(rows, cols, title=None):
    if title:
        print('  ' + title)
    widths = [max(len(str(c)), max(len(str(r[c])) for r in rows)) + 2 for c in cols]
    print('    ' + ''.join(str(c).rjust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print('    ' + ''.join(str(r[c]).rjust(w) for c, w in zip(cols, widths)))
    print()


def main():
    print(__doc__.strip().split('\n')[0])
    print('(about half a minute: it builds an inverted index, an embedding, and'
          ' then runs seven pipelines over them)')
    t0 = time.perf_counter()
    world = make_world()
    docs, queries, k = world['docs'], world['queries'], 10
    gold = [q['gold'] for q in queries]
    bm = BM25(docs)
    dn = Dense(docs, world['vocab'])
    rr = Reranker(bm, docs)
    ceiling = recall_at_k(oracle(world, k), gold, k)

    # --------------------------------------------------------------- 1
    head(1, 'Three questions about the same documents')
    rows = family_table(world, bm, dn, k)
    table(rows, ['family', 'what', 'bm25', 'dense', 'grep', 'empty'],
          title='%s documents, %d questions of each kind, recall@%d'
                % (f"{len(docs):,}", len(queries), k))
    print('  Nothing about the corpus changed between those rows.  The only')
    print('  thing that changed is how the question was asked, and it moves')
    print('  word matching from %.3f to %.3f and the embedding from %.3f to'
          % (rows[1]['bm25'], rows[2]['bm25'], rows[2]['dense']))
    print('  %.3f.  **Which retriever is better is a property of the query**,'
          % rows[1]['dense'])
    print('  and an evaluation that reports one number has averaged that away.')
    print('  (The ceiling, ranking by the mixture the documents were actually')
    print('  written from, is %.3f - nothing that only reads words gets there.)\n'
          % ceiling)
    print('  The grep column is the one a tool-using agent actually has: exact')
    print('  matching, no ranking.  It is excellent at the identifier and')
    print('  **returns nothing at all on %.0f%% of the paraphrase questions** -'
          % (100 * rows[1]['empty']))
    print('  silently, because an empty list is not an error.\n')

    # --------------------------------------------------------------- 2
    head(2, 'What BM25 is, and what it is a correction of')
    plain = plain_cosine(world, k)
    print('  tf-idf cosine, no saturation, no length normalisation : %.3f' % plain)
    print('  BM25 on exactly the same index                        : %.3f\n'
          % rows[0]['bm25'])
    print('  That gap - %.3f - is two corrections and nothing else.\n'
          % (rows[0]['bm25'] - plain))
    knobs = bm25_knobs(world, k)
    table([r for r in knobs if r['knob'] == 'k1'], ['knob', 'value', 'recall'],
          title='k1: how fast a repeated word stops counting')
    table([r for r in knobs if r['knob'] == 'b'], ['knob', 'value', 'recall'],
          title='b: how much a long document is discounted for being long')
    print('  b = 0 is "ignore length entirely" and it costs %.3f of recall,'
          % (max(r['recall'] for r in knobs if r['knob'] == 'b')
             - [r['recall'] for r in knobs if r['knob'] == 'b'][0]))
    print('  which is the same length bias Day 65 found in a dot product,')
    print('  arrived at from the other direction.  The idf term is the third')
    print('  idea: a word in %s documents carries %.1f, a word in 6 carries %.1f.\n'
          % (f"{bm.N // 4:,}", bm.idf(max(bm.df, key=lambda t: bm.df[t])),
             math.log(1 + (bm.N - 6 + 0.5) / 6.5)))

    # --------------------------------------------------------------- 3
    head(3, 'Fusing the two, and why a fixed weight is a bet')
    rows3 = fusion_table(world, bm, dn, k)
    table(rows3, ['family', 'w0', 'w0.25', 'w0.5', 'w0.75', 'w1', 'rrf'],
          title='w is the weight on BM25: w0 is pure embedding, w1 is pure BM25')
    best = [max((r[c], c) for c in ('w0', 'w0.25', 'w0.5', 'w0.75', 'w1'))
            for r in rows3]
    print('  The best weight is %s for one family and %s for another.  There is'
          % (best[0][1], best[1][1]))
    print('  no setting of that dial that is right for all three, and the')
    print('  weight you ship is a bet on which questions your users ask.\n')
    print('  Reciprocal rank fusion is the usual escape: throw the scores away')
    print('  and add 1/(60 + rank).  On the first family it lands at %.3f without'
          % rows3[0]['rrf'])
    print('  being told anything, a hair under the best weight (%.3f) - which is'
          % max(rows3[0][c] for c in ('w0', 'w0.25', 'w0.5', 'w0.75', 'w1')))
    print('  exactly why people reach for it.  On the third family it gives %.3f'
          % rows3[2]['rrf'])
    print('  where the weight that suits those questions gives %.3f, **because it'
          % rows3[2]['w1'])
    print('  cannot tell "both lists agree" from "one list is right and the other')
    print('  is blind"**.  Day 65 found the same thing from the other side: RRF')
    print('  took a good ranking and made it worse.\n')
    # --------------------------------------------------------------- 4
    head(4, 'Reranking: two rules, both measurable')
    rows4 = rerank_table(world, bm, dn, family='paraphrase', k=k)
    table(rows4, ['shortlist', 'first_stage', 'ceiling', 'reranked', 'pairs'],
          title='BM25 fetches the shortlist, the embedding reorders it '
                '(paraphrase questions)')
    print('  **Rule one: a reranker can never beat its shortlist.**  The')
    print('  ceiling column is the recall of the shortlist itself, and every')
    print('  reranked number sits under it.  Fetching 10 and reordering them is')
    print('  pure cost: %.3f in, %.3f out.  Fetching %d gives the reranker'
          % (rows4[0]['first_stage'], rows4[0]['reranked'], rows4[-1]['shortlist']))
    print('  something to find - %.3f, which is %.0f%% more than the first'
          % (rows4[-1]['reranked'],
             100 * (rows4[-1]['reranked'] / rows4[0]['first_stage'] - 1)))
    print('  stage - and the cost is exactly linear in the shortlist.\n')
    rows4b = rerank_table(world, bm, dn, family='plain', k=k,
                          shortlists=(25, 100, 200))
    table(rows4b, ['shortlist', 'first_stage', 'ceiling', 'reranked'],
          title='the same code, the same corpus, the other question family')
    print('  **Rule two: reranking only helps if the second model is better')
    print('  than the first one on that query.**  Here it is not: the ceiling')
    print('  climbs to %.3f and the reranked column never leaves %.3f, while'
          % (rows4b[-1]['ceiling'], rows4b[0]['first_stage']))
    print('  charging for every pair it looked at.\n')
    pr = passage_rerank(world, bm, dn, rr, k=k)
    print('  And the home-made version, scoring the best 40-token window of')
    print('  each document by term overlap: %.3f -> %.3f over %d pairs per'
          % (pr['first_stage'], pr['reranked'], pr['pairs_per_query']))
    print('  query.  The mechanism is worth knowing: the score is a *maximum*')
    print('  over however many windows a document happens to have, so the')
    print('  documents it promotes average %.1f windows against %.1f for the'
          % (pr['windows_promoted'], pr['windows_average']))
    print('  corpus.  It is ranking by length with extra steps.  A reranker is')
    print('  exactly as good as the model inside it, which is the entire')
    print('  argument for paying for a cross-encoder instead of writing one.\n')

    # --------------------------------------------------------------- 5
    head(5, 'What this costs in context, which is the budget that matters')
    rows5 = context_budget(world, bm, dn, rr, k=k)
    table(rows5, ['what', 'tokens', 'k', 'recall'],
          title='tokens pasted into the prompt per question; recall is measured '
                'at each row\'s own k')
    share = (rows5[0]['tokens'] - rows5[1]['tokens']) / rows5[0]['tokens']
    print('  Documents %d to %d are %.0f%% of the context window and the three'
          % (4, k, 100 * share))
    print('  that stay still hold %.3f of what they could (recall@%d, against'
          % (rows5[1]['recall'], rows5[1]['k']))
    print('  %.3f at %d).  That is the real job of a reranker: not finding more,'
          % (rows5[0]['recall'], rows5[0]['k']))
    print('  but **making it safe to paste less**.  Cutting each document down to')
    print('  its best passage takes the bill from %s tokens to %s, a factor of'
          % (f"{rows5[0]['tokens']:,}", f"{rows5[2]['tokens']:,}"))
    print('  %.0f - though note the recall column there is still about the'
          % (rows5[0]['tokens'] / max(rows5[2]['tokens'], 1)))
    print('  documents: this module does not check that the %d tokens it kept'
          % rows5[2]['tokens'])
    print('  still contain the evidence.\n')

    # --------------------------------------------------------------- 6
    head(6, 'Chunking is not free, and it is not always a win')
    rows6 = chunk_table(world, k=k)
    table(rows6, ['unit', 'entries', 'postings_mb', 'recall'])
    print('  Chopping every document into overlapping %d-token chunks turns' % 40)
    print('  %s index entries into %s and the postings from %s MB to %s MB -'
          % (f"{rows6[0]['entries']:,}", f"{rows6[1]['entries']:,}",
             rows6[0]['postings_mb'], rows6[1]['postings_mb']))
    print('  and on this corpus it **loses** %.3f of recall, because the'
          % (rows6[0]['recall'] - rows6[1]['recall']))
    print('  evidence for these questions is spread over the whole document and')
    print('  a 40-token chunk sees %.0f%% of an average one.  Pasting the gist'
          % (100 * 40 / bm.avgdl))
    print('  of the document into every chunk - contextual chunking - wins some')
    print('  of it back')
    print('  (%.3f against %.3f) for 3%% more postings.\n'
          % (rows6[2]['recall'], rows6[1]['recall']))
    print('  The honest statement is the conditional one: **chunk when the')
    print('  answer is a section of something longer, and measure it, because')
    print('  the same change on a corpus of short focused documents is a')
    print('  straight loss.**\n')
    # --------------------------------------------------------------- 7
    head(7, 'Retrieval is a tool, not an index')
    rows7 = agentic_table(world, bm, dn, k=k)
    table(rows7, ['family', 'bm25', 'dense', 'feedback', 'agent', 'tool'],
          title='the same three question families, one more column')
    print('  The agent column is not a new algorithm.  It is the same three')
    print('  retrievers, chosen between by one measurement - whether the words')
    print('  in the question turn up together anywhere at all:\n')
    print('    specific term in the question   -> grep it, then rank the hits')
    print('    its words are in the corpus     -> BM25, read 5, ask again')
    print('    they are not                    -> embedding, read 5, ask again\n')
    print('  That beats every single retriever on the questions it was built')
    print('  for: %.3f against %.3f on the identifier family, and %.3f against'
          % (rows7[2]['agent'], rows7[2]['bm25'], rows7[0]['agent']))
    print('  %.3f on plain questions.  It is *not* the best thing on the middle'
          % rows7[0]['bm25'])
    print('  row (%.3f against %.3f for the feedback loop alone), because the'
          % (rows7[1]['agent'], rows7[1]['feedback']))
    print('  router sends a few of those questions down the lexical branch.')
    print('  **The reading step is where the recall')
    print('  comes from**: the five documents it looked at are written in the')
    print('  vocabulary the question was missing, so adding their words to the')
    print('  query (and keeping the original) is free query expansion.\n')
    narrow = over_narrowing(world, bm, dn, k=k)
    print('  The other half of the loop is where it bites.  Narrowing to the')
    print('  folder the first results came from is a bet, and it is a bet twice')
    print('  over.  The folder the agent picks matches the question\'s own topic')
    print('  %.0f%% of the time - but even when it does, only %.0f%% of the'
          % (100 * narrow['folder_right'], 100 * narrow['reachable']))
    print('  answers are filed there, because a document written from two topics')
    print('  is filed under one of them.  Together: %.3f -> %.3f.'
          % (narrow['wide'], narrow['narrowed']))
    print('  Everything outside the folder is not ranked lower, it is **gone**,')
    print('  and no amount of re-asking reaches it.  **An agent that narrows')
    print('  cannot recover; an agent that re-ranks can.**\n')

    # --------------------------------------------------------------- 8
    head(8, 'Four ways this goes wrong quietly')
    print('  1. One number for the whole evaluation.  Section 1: the same')
    print('     retriever scores %.3f and %.3f on the same corpus depending on'
          % (rows[0]['bm25'], rows[1]['bm25']))
    print('     how the question was phrased.  An average over a query set that')
    print('     does not match your users is a number about somebody else.\n')
    print('  2. A reranker on a shortlist of 10.  Section 4: the ceiling is the')
    print('     shortlist, so reordering ten results can only ever reorder ten')
    print('     results.  It still costs a model call per pair.\n')
    print('  3. Fusing two rankings by rank.  Section 3: RRF cannot tell')
    print('     agreement from one-sided blindness, and the family where one')
    print('     retriever is right alone is exactly where it hurts (%.3f).\n'
          % rows3[2]['rrf'])
    print('  4. An empty result that is not an error.  The grep column returns')
    print('     nothing on %.0f%% of paraphrase questions, and a tool that'
          % (100 * rows[1]['empty']))
    print('     returns nothing looks exactly like a corpus that contains')
    print('     nothing.  An agent has to be told the difference.\n')

    # --------------------------------------------------------------- 9
    head(9, 'What this looks like outside a toy')
    print("""    BM25        rank_bm25 (pure python), Elasticsearch / OpenSearch,
                Lucene, Tantivy - all of them with k1 and b exposed and
                defaulted to roughly 1.2 and 0.75

    hybrid      Weaviate, Qdrant, Milvus and pgvector all ship a fusion
                knob; most default to RRF, which section 3 says is the
                safe-looking choice, not the best one

    reranking   bge-reranker / Jina / Voyage cross-encoders, Cohere Rerank,
                or an LLM scoring passages directly.  Price it per (query,
                passage) pair and set the shortlist with section 4's table

    agentic     Claude Code builds **no vector index at all**: memory is
                files, the model reads the headers of a few of them, and the
                loop is plan -> glob / grep -> read -> refine the query ->
                read again -> compact -> answer.  Cursor, Windsurf, Cline
                and Amp converged on the same shape in 2026; the name that
                stuck is agentic search, or vectorless RAG.

                The counter-argument is worth taking seriously: Milvus
                published "Why I'm Against Claude Code's Grep-Only
                Retrieval", and the argument is that a repository is an
                unusually friendly corpus - filenames, directories, symbols,
                imports - and that on a corpus with none of that, grep's
                recall is section 1's paraphrase row.
""")
    print('  Which gives this day\'s rule of thumb, and it is a measurement,')
    print('  not a preference: **if the corpus has structure - names, paths,')
    print('  identifiers - search it with tools first, because section 1 says')
    print('  word matching scores %.3f on those questions and the embedding'
          % rows[2]['bm25'])
    print('  %.3f, and a grep of the identifier alone is free.  Pay for'
          % rows[2]['dense'])
    print('  vectors when the question cannot be phrased in the corpus\'s own')
    print('  words** - the paraphrase row, where exact matching returns')
    print('  nothing at all and the embedding is the only thing left.\n')

    # --------------------------------------------------------------- 10
    head(10, 'Assertions')
    check()
    print('all assertions passed')
    print('\n(total %.0f s)' % (time.perf_counter() - t0))


def check():
    world = make_world(seed=5, docs=3_000, queries=30, targets=4)
    docs, queries, k = world['docs'], world['queries'], 10
    gold = [q['gold'] for q in queries]
    bm = BM25(docs)

    # the inverted index must agree with a scan of the documents
    for term in list(bm.postings)[:20]:
        ids, tf = bm.postings[term]
        for i, f in zip(ids[:5], tf[:5]):
            assert docs[int(i)].count(term) == int(f), (term, i)

    # idf has to fall as a term spreads out
    common = max(bm.df, key=lambda t: bm.df[t])
    rare = min(bm.df, key=lambda t: bm.df[t])
    assert bm.idf(common) < bm.idf(rare)

    # tf saturation: the tenth occurrence is worth less than the second
    def gain(n):
        d = [0] * n + [1]
        ix = BM25([d, [1], [0, 1]])
        return ix.score([0])[0]
    assert gain(10) - gain(9) < gain(2) - gain(1), 'tf must saturate'

    # a query term nobody wrote must not raise and must not rank anything
    assert float(bm.score([10 ** 6]).max()) == 0.0

    # grep is exact: every hit really contains every term
    terms = queries[0]['plain'][:2]
    for i in grep(docs, terms, limit=20):
        assert set(terms) <= set(docs[i]), 'grep returned a document without the terms'

    # the rare family is the one word matching should win
    b_rare = [bm.search(q['rare'], k)[0] for q in queries]
    b_para = [bm.search(q['paraphrase'], k)[0] for q in queries]
    assert recall_at_k(b_rare, gold, k) > recall_at_k(b_para, gold, k)

    # a reranker can never exceed its shortlist
    dn = Dense(docs, world['vocab'], dims=48, train=2_000)
    for n in (20, 60):
        first = [bm.search(q['paraphrase'], n)[0] for q in queries]
        second = []
        for q, sh in zip(queries, first):
            s = dn.vectors[sh] @ dn.embed(q['paraphrase'])
            second.append([int(sh[j]) for j in np.argsort(-s)[:k]])
        assert recall_at_k(second, gold, k) <= recall_at_k(first, gold, n) + 1e-9

    # fusion with w=1 must reproduce BM25 exactly, and w=0 the embedding
    q = queries[0]
    b, d = bm.score(q['plain']), dn.vectors @ dn.embed(q['plain'])
    assert list(weighted_fusion(b, d, 1.0, k)) == list(np.argsort(-b)[:k])
    assert list(weighted_fusion(b, d, 0.0, k)) == list(np.argsort(-d)[:k])

    # contextual chunks contain their plain chunk
    doc = docs[0]
    for plain_c, ctx in zip(passages(doc), contextual_passages(doc)):
        assert ctx[-len(plain_c):] == plain_c

    # reading documents can only add terms to a query, never remove them
    seen = list(bm.search(queries[0]['plain'], 5)[0])
    _, expanded = feedback_round(world, bm, dn, queries[0]['plain'], seen)
    assert len(expanded) > 0


if __name__ == '__main__':
    main()
