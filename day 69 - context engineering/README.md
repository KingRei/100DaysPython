# Context engineering: write, select, compress, isolate

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates where the window
actually goes, the five-layer compaction pipeline, the prefix-cache bill, what a summary
loses round after round, file-based memory, sub-agent isolation, dilution, and why
consolidating memory multiplies the blast radius.

A long-running agent does not fail because the model is bad. It fails because by turn
forty the context window is mostly old tool output, the one line that mattered was
summarised away three compactions ago, and every compaction threw the prefix cache out
with it. This day measures the four answers separately: **compress** what is merely old,
**write** what must survive to a file, **select** only what this turn needs, and
**isolate** what the parent never needed to see.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_overview.png?raw=true)

## Where the window actually goes

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_1.png?raw=true)

| part | tokens | share |
|---|---|---|
| tool_result | 38,913 | 68.1% |
| user | 5,693 | 10.0% |
| assistant | 5,495 | 9.6% |
| tool_call | 3,079 | 5.4% |
| tool definitions | 2,600 | 4.5% |
| system prompt | 1,400 | 2.4% |

**68% of this window is tool output** and almost none of it will be read again. The system
prompt - the part prompt engineering spends all its effort rewriting - is 2.4%. The trigger people quote is the same arithmetic:
a 200,000-token window with 13,000 reserved for the reply and the next few tool calls
means compaction has to fire at 187,000 - not when the window is full, but 13,000 tokens
before it.

## Compaction is a pipeline, and the order is the whole design

```python
def run_pipeline(items, turn, budget, layers=LAYERS, **kw):
    """Cheapest first, and stop as soon as it fits."""
    rows, cur = [], list(items)
    for name, fn in layers:
        before = total_tokens(cur)
        if before <= budget:
            rows.append({'layer': name, 'ran': False, 'before': before,
                         'after': before, 'saved': 0})
            continue
        cur, saved = fn(cur, turn, **kw)
        rows.append({'layer': name, 'ran': True, 'before': before,
                     'after': total_tokens(cur), 'saved': saved})
    return cur, rows
```

| layer | ran | before | after | saved |
|---|---|---|---|---|
| trim tool output | yes | 57,180 | 45,987 | 11,193 |
| time-depth snip | yes | 45,987 | 32,074 | 13,913 |
| micro-compact | no-op | 32,074 | 32,074 | 0 |
| context collapse | no-op | 32,074 | 32,074 | 0 |
| semantic auto-compact | no-op | 32,074 | 32,074 | 0 |

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_0.png?raw=true)

Two layers ran and three did not. That is the design: **the layers are sorted by what
they cost, and the moment the context fits, everything below stops being needed.** Neither
of the two that ran calls a model or asks anybody what matters.

Layer three deserves its own sentence. **micro-compact is not a summary, it is
defragmentation**: it clears the bodies of old tool results in place, with no model call.
In this module every in-place edit still breaks the cached prefix at the item it touched;
what a real harness adds is an explicit cache-edit path so the provider can keep the rest.

## The bill nobody puts in the slide

```python
def prefill_cost(prev_items, items, cached=True):
    """A provider caches a *prefix*: the longest run of items identical to
    last time, from the beginning."""
    if not cached:
        return total_tokens(items)
    shared = 0
    for a, b in zip(prev_items, items):
        if a['kind'] == b['kind'] and a['tokens'] == b['tokens'] and a['text'] == b['text']:
            shared += a['tokens']
        else:
            break
    return total_tokens(items) - shared
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_3.png?raw=true)

| strategy | prefill over 60 turns | peak window | final |
|---|---|---|---|
| append only, never compact | 57,180 | 57,180 | 57,180 |
| rewrite the prefix every turn | 171,201 | 39,997 | 32,074 |
| compact once, then append | 112,214 | 39,997 | 35,561 |

Appending costs each token exactly one prefill, because the cached prefix covers
everything before it - and the price is the peak. Compacting caps the window and **triples
the prefill, because every edit to the front invalidates the cache behind it** (Day 57
built that cache; Day 64 priced the prefill). The middle row is the practical answer:
compact only when the budget is actually breached, then go back to appending - same peak,
34% less prefill.

## What a summary actually loses

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_2.png?raw=true)

| round | tokens | facts kept | if told which lines are rules |
|---|---|---|---|
| 1 | 8,254 | 58.3% | 100% |
| 2 | 4,340 | 41.7% | 100% |
| 3 | 4,060 | 33.3% | 100% |
| 4 | 4,060 | 16.7% | 100% |
| 5 | 4,060 | 8.3% | 100% |

24 facts that later turns genuinely need. A generic "summarise the conversation so far"
keeps 58% after one round and 8% after five, and nothing errors - the summary reads
beautifully, it just no longer contains the timeout the customer agreed to. The right
column changes one thing: the summariser is told which lines are decisions, rules and
numbers. **Type-aware compaction is not a better model, it is a schema.**

Be clear about what that table is: the summariser here is a coin flip with a fixed
survival chance per fact per round, and the type-aware column is 100% **by construction**.
What is being measured is not the level but the **shape** - loss compounds, because round
two summarises round one's summary.

## Write it down instead

```python
def extract(self, items):
    """pull a durable fact out of the conversation"""

def consolidate(self, facts):
    """merge what is really the same fact, and leave a pointer behind"""
    for name, f in merged.items():          # where did the old file go
        for fid in f['ids']:
            self.pointers['fact-%02d' % fid] = name

def read(self, fact_id):
    """only when a turn actually needs it - and follow the pointer if the
    file it used to live in was merged into another one"""
    name = self.pointers.get('fact-%02d' % fact_id)
```

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_4.png?raw=true)

| strategy | context | answerable | reads |
|---|---|---|---|
| keep the whole transcript | 57,180 | 100% | 0 |
| compact it and hope | 11,488 | 45.8% | 0 |
| write to files, keep an index | 11,548 | 100% | 24 |

The last row carries essentially the same context as compaction and answers everything,
because nothing was lost - it was moved. Extraction turned the transcript into 24 little
files; **consolidation merged them into 5, leaving 24 pointers behind**, which is what
stops the index growing without limit. The index costs 60 tokens of context and reading
one file back costs about 156.
That is the whole MEMORY.md pattern: an index in the context, the content on disk, and a
pointer wherever something was evicted - so a later turn can tell "we never knew" from
"we moved it". It is also Day 68 wearing a different hat: choosing which files to read is
a retrieval problem.

## Isolate

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2069%20-%20context%20engineering/imgs/day69_5.png?raw=true)

A sub-task with 20 tool calls costs **11,501 tokens** inline, permanently, in the parent
context - or **180 tokens**, the size of summary you ask for, if a sub-agent does it. 64x, and the parent
never sees a tool result. This is the one technique here that loses nothing from the
parent's point of view, because the parent never had it. What it costs is that the child
cannot ask the parent a question; what it risks is the summary leaving out what the
parent needed.

## A bigger window changes the failure, it does not remove it

| window | needle share | competing passages | odds of picking it |
|---|---|---|---|
| 8,000 | 0.5% | 32 | 0.030 |
| 32,000 | 0.125% | 128 | 0.008 |
| 128,000 | 0.031% | 512 | 0.002 |
| 512,000 | 0.008% | 2,048 | 0.0005 |

This table is arithmetic, not an experiment: it assumes a fixed density of things that
look relevant, which is what a long agent transcript is made of. The point is the shape -
the needle is never truncated, it is **diluted**, and the failure stops looking like "it
was cut off" and starts looking like "it was in there and the model used the wrong one".
**Truncation is loud. Dilution is not.**

## Memory is an attack surface, and consolidation concentrates it

| | files | facts per file |
|---|---|---|
| before consolidation | 24 | 1.0 |
| after consolidation | 5 | 4.8 (worst 5) |

Consolidation is the right thing to do and it multiplies the blast radius by 4.8. A line
hidden in `rule.md` is now read by every turn that needs any of the 5 facts in it - 5
turns here, 8% of the session - and a memory file is not a document the model reads
sceptically, it is **context it treats as its own notes**. Anything that can write to
memory can steer every later turn that reads it, and the fix is not cleverness, it is
provenance: who wrote this line, and were they allowed to say that.

## Four ways this goes wrong quietly

1. **Measuring compaction by tokens saved.** The token count is the one number that always
   improves; the answerable rate fell to 8.3% while the context looked healthier each round.
2. **Compacting on a timer.** 171,201 prefill tokens against 112,214 for compacting only
   when the budget is breached - same window, 53% more money.
3. **Evicting without leaving a pointer.** A later turn cannot tell "we never knew that"
   from "that was moved to a file".
4. **Treating the memory file as data.** It is read as the agent's own notes.

## What this looks like in a real harness

Claude Code runs a version of the pipeline before **every** model call: tool-output
trimming, a time-depth snip, micro-compact, context collapse, and semantic auto-compact,
in that order - with the auto-compact firing near the end of the window and a reserve held
back for the reply and the next few tool calls. Each earlier layer that succeeds makes the
ones below it a no-op, which is why most turns never summarise anything at all.
micro-compact is the interesting one: no API call, it clears old tool results in place and
deliberately avoids disturbing the cached prefix; past about an hour the cache has expired
anyway, so the same operation becomes free to do bluntly. Sub-agents keep the child's whole
transcript in the child and return only a summary, and background agents go further by
summarising only what is new. Memory is files on disk with an index in the context - not a
vector database.

## Complexity

| Operation | Cost |
|---|---|
| trim / snip / micro-compact | O(items), no model call |
| context collapse | O(items), no model call |
| semantic auto-compact | one model call over the discarded span |
| prefill after an append | O(new tokens) |
| prefill after editing the front | O(everything after the edit) |
| read a memory file | O(file), paid only when the turn needs it |
| sub-agent | the child's tokens, charged to the child |

## References

- [Anthropic, *Effective context engineering for AI agents*](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)
- [Anthropic, *Managing context on the Claude Developer Platform*](https://www.anthropic.com/news/context-management)
- [Anthropic, *How we built our multi-agent research system*](https://www.anthropic.com/engineering/built-multi-agent-research-system)
- [Anthropic, *Prompt caching*](https://docs.claude.com/en/docs/build-with-claude/prompt-caching)
