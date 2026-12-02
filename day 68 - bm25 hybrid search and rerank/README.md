# BM25, hybrid search and reranking: finding the right documents when the question does not use their words

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the inverted index,
the two corrections BM25 makes to counting words, the three query families, fusion,
the two rules of reranking, the context budget, what chunking costs, and an agent loop
that picks its own tool.

Two days of vector search answered "which documents are closest". This one answers the
question a system actually asks: **what ends up in the context window, and what did it
cost to put it there**. It builds an inverted index and BM25 from scratch, measures where
word matching beats embeddings and where it is helpless, fuses the two, reranks, and then
compares the whole pipeline against an agent that just issues its own searches and reads
a few documents.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2068%20-%20bm25%20hybrid%20search%20and%20rerank/imgs/day68_0.png?raw=true)

## Three questions about the same documents

The corpus is one set of 6,000 documents with three kinds of question asked about it.
Nothing about the documents changes between the rows:

| question family | BM25 | embedding | grep | returns nothing |
|---|---|---|---|---|
| asked in the words documents use | 0.828 | 0.792 | 0.239 | 23% |
| asked in different words | 0.233 | 0.364 | 0.008 | 92% |
| names an identifier exactly | 0.906 | 0.267 | 0.356 | 12% |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2068%20-%20bm25%20hybrid%20search%20and%20rerank/imgs/day68_1.png?raw=true)

**Which retriever is better is a property of the query**, and an evaluation that reports
one number has averaged that away. The ceiling - ranking by the topic mixture the
documents were actually written from - is 0.967.

The `grep` column is what a tool-using agent actually has: exact matching, no ranking. It
is excellent at the identifier and returns nothing at all on 92% of the paraphrase
questions - silently, because an empty list is not an error.

## What BM25 is a correction of

```python
def idf(self, term):
    df = self.df.get(term, 0)
    return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

def score(self, query, k=10, candidates=None):
    for term in set(query):
        if term not in self.postings:
            continue                                 # a word nobody wrote
        ids, tf = self.postings[term]
        dl = self.lengths[ids]
        denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        scores[ids] += self.idf(term) * (tf * (self.k1 + 1)) / denom
```

| scoring | recall@10 |
|---|---|
| tf-idf cosine, no saturation, no length normalisation | 0.453 |
| BM25 on exactly the same index | 0.828 |

Three ideas, each a correction of the obvious thing: a word that is everywhere tells you
nothing (idf), the tenth occurrence means much less than the second (`k1`), and a long
document contains more of every word by accident (`b`).

| b | recall@10 | | k1 | recall@10 |
|---|---|---|---|---|
| 0.0 | 0.653 | | 0.4 | 0.833 |
| 0.5 | 0.792 | | 1.2 | 0.828 |
| 0.75 | 0.828 | | 1.5 | 0.828 |
| 1.0 | 0.842 | | 2.5 | 0.808 |

`b = 0` means "ignore length entirely" and costs 0.189 - the same length bias Day 65
found in a dot product, arrived at from the other direction. Of the two knobs that were
swept, `k1` is much the less sensitive.

## Fusing the two, and why a fixed weight is a bet

```python
def weighted_fusion(bm, dn, w, k=10, pool=200):
    """Normalise both score lists over the same pool, then add them."""
    pool_ids = np.union1d(np.argsort(-bm)[:pool], np.argsort(-dn)[:pool])
    s = w * normalise(bm, pool_ids) + (1 - w) * normalise(dn, pool_ids)
    return pool_ids[np.argsort(-s)[:k]]

def rrf(lists, k=10, const=60):
    """Reciprocal rank fusion: only the ranks matter, never the scores."""
    for l in lists:
        for rank, doc in enumerate(l):
            score[int(doc)] += 1.0 / (const + rank + 1)
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2068%20-%20bm25%20hybrid%20search%20and%20rerank/imgs/day68_2.png?raw=true)

| family | w=0 | w=0.25 | w=0.5 | w=0.75 | w=1 | RRF |
|---|---|---|---|---|---|---|
| plain | 0.792 | 0.869 | **0.897** | 0.875 | 0.828 | 0.889 |
| paraphrase | **0.364** | 0.350 | 0.328 | 0.289 | 0.233 | 0.300 |
| rare | 0.267 | 0.422 | 0.639 | 0.842 | **0.906** | 0.386 |

The best weight is 0.5 for one family, 0 for another and 1 for the third. Reciprocal rank
fusion is the usual escape, and on the first family it lands at 0.889 without being told
anything - a hair under the best weight, which is exactly why people reach for it. On the
third it gives 0.386 where the weight that suits those questions gives 0.906, **because it
cannot tell "both lists agree" from "one list is right and the other is blind"**.

## Reranking: two rules, both measurable

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2068%20-%20bm25%20hybrid%20search%20and%20rerank/imgs/day68_3.png?raw=true)

```python
for n in shortlists:
    first = [bm.search(q[family], n)[0] for q in world['queries']]
    second = []
    for q, sh in zip(world['queries'], first):
        s = dn.vectors[sh] @ dn.embed(q[family])      # the second model
        second.append([int(sh[j]) for j in np.argsort(-s)[:k]])
```

| shortlist | first stage | ceiling | reranked | model calls |
|---|---|---|---|---|
| 10 | 0.233 | 0.233 | 0.233 | 10 |
| 25 | 0.233 | 0.314 | 0.253 | 25 |
| 50 | 0.233 | 0.367 | 0.264 | 50 |
| 100 | 0.233 | 0.453 | 0.281 | 100 |
| 200 | 0.233 | 0.636 | 0.333 | 200 |

**Rule one: a reranker can never beat its shortlist.** Reordering ten results is pure
cost. Fetching 200 gives it something to find - 43% more than the first stage - and the
cost is exactly linear.

| shortlist (plain questions) | first stage | ceiling | reranked |
|---|---|---|---|
| 25 | 0.828 | 0.894 | 0.847 |
| 100 | 0.828 | 0.928 | 0.825 |
| 200 | 0.828 | 0.956 | 0.828 |

**Rule two: reranking only helps if the second model is better than the first one on that
query.** Here it is not: the ceiling climbs to 0.956 and the reranked column never leaves
0.828, while every pair is still billed.

And the home-made version - scoring the best 40-token window of each document by term
overlap - takes 0.828 down to 0.631 over 1,073 pairs per query. The mechanism is worth
knowing: the score is a *maximum* over however many windows a document happens to have,
so the documents it promotes average 20.5 windows against 12.6 for the corpus. It is
ranking by length with extra steps. **A reranker is exactly as good as the model inside
it.**

## The budget that actually binds

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2068%20-%20bm25%20hybrid%20search%20and%20rerank/imgs/day68_4.png?raw=true)

| what gets pasted | tokens | k | recall@k |
|---|---|---|---|
| top 10 whole documents | 3,576 | 10 | 0.828 |
| top 3 whole documents | 1,345 | 3 | 0.728 |
| best passage of those 3 | 120 | 3 | 0.728 |

Results four to ten are 62% of the context window, and the three that stay still hold
0.728 of what they could. **That is a reranker's real job: not finding more, but making
it safe to paste less.** Cutting each document to its best passage takes the bill from
3,576 tokens to 120 - though that last recall figure is still about the documents: the
module does not check that the 120 tokens it kept still contain the evidence.

## Chunking is not free, and not always a win

```python
def contextual_passages(doc, size=40, stride=20, context=6):
    """Anthropic's contextual chunking: paste the document's own gist into
    every chunk, so a chunk can still be found by a query about the whole."""
    gist = [t for t, _ in Counter(doc).most_common(context)]
    return [gist + p for p in passages(doc, size, stride)]
```

| index unit | entries | postings | recall@10 |
|---|---|---|---|
| one per document | 6,000 | 2.0 MB | 0.828 |
| one per 40-token chunk | 75,328 | 9.5 MB | 0.625 |
| chunks + the document's own gist | 75,328 | 9.8 MB | 0.636 |

Twelve times the index entries and a loss of 0.203, because the evidence for these
questions is spread over the whole document and a 40-token chunk sees 14% of an average
one. Contextual
chunking wins part of it back for 3% more postings. The honest statement is conditional:
**chunk when the answer is a section of something longer, and measure it.**

## Retrieval as a tool

```python
def agent_search(world, bm, dn, query, k=10, read=5, threshold=0.85):
    specific = rare_terms(bm, query)                  # df <= 50
    if specific:                                      # it named something
        hits = grep(docs, specific, limit=400, mode='any')
        if hits:
            s = bm.score(query)
            ranked = sorted(hits, key=lambda i: -s[i])[:k]
            return ranked, 'grep, then rank the hits', tokens_of(docs, ranked[:read])

    if lexical_coverage(bm, docs, query) >= threshold:  # its words are in there
        seen = list(bm.search(query, k)[0][:read])
        base = bm.score(query)
    else:                                               # they are not
        seen = list(dn.search(query, k)[0][:read])
        base = dn.vectors @ dn.embed(query)
    out, _ = feedback_round(world, bm, dn, query, seen, base=base, k=k)
    return list(out), 'search, read, search again', tokens_of(docs, seen)
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2068%20-%20bm25%20hybrid%20search%20and%20rerank/imgs/day68_5.png?raw=true)

| family | BM25 | embedding | feedback only | the agent |
|---|---|---|---|---|
| plain | 0.828 | 0.792 | 0.833 | **0.833** |
| paraphrase | 0.233 | 0.364 | **0.464** | 0.400 |
| rare | 0.906 | 0.267 | 0.319 | **0.997** |

The agent is not a new algorithm. It is the same three retrievers, chosen between by one
measurement - whether the words in the question turn up together anywhere - followed by
reading five documents and asking again. **The reading step is where the recall comes
from**: the documents it looked at are written in the vocabulary the question was missing,
so adding their words to the query (and keeping the original) is free query expansion. It
is not the best thing on the middle row, because the router sends a few of those questions
down the lexical branch.

| | recall@10 |
|---|---|
| re-rank after reading, no narrowing | 0.833 |
| narrow to the folder the first hits came from | 0.697 |

Narrowing is a bet twice over. The folder the agent picks matches the question's own topic
92% of the time - and even when it does, only 85% of the answers are filed there, because
a document written from two topics is filed under one of them. Everything outside the
folder is not ranked lower, it is **gone**. **An agent that narrows cannot recover; an
agent that re-ranks can.**

## Four ways this goes wrong quietly

1. **One number for the whole evaluation.** The same retriever scores 0.828 and 0.233 on
   the same corpus depending on how the question was phrased.
2. **A reranker on a shortlist of 10.** The ceiling is the shortlist, so reordering ten
   results can only ever reorder ten results - and it still costs a model call per pair.
3. **Fusing two rankings by rank.** RRF cannot tell agreement from one-sided blindness.
4. **An empty result that is not an error.** A tool that returns nothing looks exactly
   like a corpus that contains nothing. An agent has to be told the difference.

## What this looks like outside a toy

**BM25**: `rank_bm25`, Elasticsearch / OpenSearch, Lucene, Tantivy - all with `k1` and `b`
exposed and defaulted to roughly 1.2 and 0.75. **Hybrid**: Weaviate, Qdrant, Milvus and
pgvector all ship a fusion knob, and most default to RRF - which the table above says is
the safe-looking choice, not the best one. **Reranking**: bge-reranker / Jina / Voyage
cross-encoders, Cohere Rerank, or an LLM scoring passages; price it per (query, passage)
pair and set the shortlist from the ceiling column.

**Agentic retrieval**: Claude Code builds no vector index at all. Memory is files, the
model reads the headers of a few of them, and the loop is plan → glob/grep → read → refine
the query → read again → compact → answer. Cursor, Windsurf, Cline and Amp converged on
the same shape in 2026; the name that stuck is agentic search, or vectorless RAG.

The counter-argument is worth taking seriously: Milvus published *Why I'm Against Claude
Code's Grep-Only Retrieval*, and the argument is that a repository is an unusually
friendly corpus - filenames, directories, symbols, imports - and that on a corpus with
none of that, grep's recall is the paraphrase row above.

Which gives the day's rule of thumb, and it is a measurement rather than a preference:
**if the corpus has structure - names, paths, identifiers - search it with tools first.
Pay for vectors when the question cannot be phrased in the corpus's own words.**

## Complexity

| Operation | Time | Space |
|---|---|---|
| build the index | O(total tokens) | O(postings), 2.0 MB for 6,000 documents |
| BM25 query | O(Σ df of the query's terms) | O(N) score array |
| dense query | O(N · dims) | O(N · dims), 64 floats per document |
| fusion | O(pool log pool) | O(pool) |
| rerank | O(shortlist) model calls | O(shortlist) |
| agent loop | one search + 5 reads + one search | the documents it read |

## References

- [Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond*](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- [Cormack, Clarke & Buettcher, *Reciprocal Rank Fusion*](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- [Anthropic, *Introducing Contextual Retrieval*](https://www.anthropic.com/news/contextual-retrieval)
- [rank_bm25](https://github.com/dorianbrown/rank_bm25)
