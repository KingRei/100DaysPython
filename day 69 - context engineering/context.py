"""Day 69 - context engineering: write, select, compress, isolate.

A long-running agent does not fail because the model is bad.  It fails because
by turn forty the context window is mostly old tool output, the one line that
mattered was summarised away three compactions ago, and every compaction threw
the prefix cache out with it.

This module builds a synthetic but honest agent trace - turns, tool calls,
tool outputs, and a set of facts that later turns genuinely need - and then
measures the four things you can do about it: **write** (put it in a file),
**select** (read back only what this turn needs), **compress** (the five-layer
compaction pipeline), and **isolate** (give the work to a sub-agent).

Run it:  python context.py
"""

import math
import random
import re
import time
from collections import Counter, defaultdict

TRACE = {'turns': 60, 'tools_per_turn': (0, 3), 'tool_tokens': (120, 900),
         'msg_tokens': (30, 160), 'facts': 24, 'fact_turns': 40,
         'system_tokens': 1_400, 'tool_defs_tokens': 2_600,
         'window': 200_000, 'reserve': 13_000}


def tokens(text):
    """Four characters to a token, which is close enough for English and is
    the number every provider's cost estimator is built on."""
    return max(1, len(text) // 4)


# ----------------------------------------------------------------- the trace
def make_trace(seed=0, **kw):
    """One agent session: a system prompt, tool definitions, and sixty turns.

    Scattered through it are `facts` - a decision, a path, a credential name,
    a number someone gave in passing.  Each one is needed again later, which
    is what makes "did this survive compaction" a question with an answer
    instead of a matter of taste.
    """
    cfg = dict(TRACE, **kw)
    rng = random.Random(seed)
    kinds = ['decision', 'path', 'number', 'rule', 'name']
    facts = []
    for i in range(cfg['facts']):
        kind = kinds[i % len(kinds)]
        facts.append({'id': i, 'kind': kind,
                      'text': 'FACT-%02d %s: %s' % (i, kind, _fact_body(kind, i, rng)),
                      'born': None, 'needed': None})

    items, fact_slots = [], sorted(rng.sample(range(2, cfg['fact_turns']), cfg['facts']))
    items.append({'role': 'system', 'turn': 0, 'kind': 'system',
                  'tokens': cfg['system_tokens'], 'text': 'you are a coding agent',
                  'facts': []})
    items.append({'role': 'system', 'turn': 0, 'kind': 'tools',
                  'tokens': cfg['tool_defs_tokens'], 'text': 'tool definitions',
                  'facts': []})
    for t in range(1, cfg['turns'] + 1):
        born = [f for f, slot in zip(facts, fact_slots) if slot == t]
        for f in born:
            f['born'] = t
        items.append({'role': 'user', 'turn': t, 'kind': 'user',
                      'tokens': rng.randint(*cfg['msg_tokens']),
                      'text': 'user turn %d' % t, 'facts': []})
        items.append({'role': 'assistant', 'turn': t, 'kind': 'assistant',
                      'tokens': rng.randint(*cfg['msg_tokens']),
                      'text': ' '.join(f['text'] for f in born) or 'assistant turn %d' % t,
                      'facts': [f['id'] for f in born]})
        for _ in range(rng.randint(*cfg['tools_per_turn'])):
            items.append({'role': 'tool', 'turn': t, 'kind': 'tool_call',
                          'tokens': rng.randint(20, 60), 'text': 'read(...)',
                          'facts': []})
            items.append({'role': 'tool', 'turn': t, 'kind': 'tool_result',
                          'tokens': rng.randint(*cfg['tool_tokens']),
                          'text': 'tool output', 'facts': []})
    for f in facts:
        f['needed'] = rng.randint(min(f['born'] + 5, cfg['turns']), cfg['turns'])
    return {'cfg': cfg, 'items': items, 'facts': facts}


def _fact_body(kind, i, rng):
    if kind == 'decision':
        return 'we are keeping the old schema until the migration lands'
    if kind == 'path':
        return 'the config lives in services/api/conf/%02d.yaml' % i
    if kind == 'number':
        return 'the timeout the customer agreed to is %d ms' % (250 + 37 * i)
    if kind == 'rule':
        return 'never retry a write without an idempotency key'
    return 'the on-call for this service is person-%02d' % i


def total_tokens(items):
    return sum(i['tokens'] for i in items)


def composition(items):
    out = defaultdict(int)
    for i in items:
        out[i['kind']] += i['tokens']
    total = sum(out.values())
    return [{'part': k, 'tokens': v, 'share': round(v / total, 3)}
            for k, v in sorted(out.items(), key=lambda kv: -kv[1])]


def facts_alive(items, facts):
    """Which facts are still somewhere in the context, in any form."""
    present = set()
    for i in items:
        present.update(i['facts'])
    return present


# ------------------------------------------------------- the five layers
def trim_tool_output(items, turn, cap=400, **kw):
    """Layer 1 - cap every tool result.  Costs nothing, runs always."""
    out, saved = [], 0
    for i in items:
        if i['kind'] == 'tool_result' and i['tokens'] > cap:
            saved += i['tokens'] - cap
            i = dict(i, tokens=cap, text=i['text'] + ' [trimmed]')
        out.append(i)
    return out, saved


def time_depth_snip(items, turn, keep_turns=12, floor=120, **kw):
    """Layer 2 - old tool output is almost never read again, so shrink it
    harder the further back it is.  Still no model call."""
    out, saved = [], 0
    for i in items:
        age = turn - i['turn']
        if i['kind'] == 'tool_result' and age > keep_turns and i['tokens'] > floor:
            saved += i['tokens'] - floor
            i = dict(i, tokens=floor, text='[old tool output, snipped]')
        out.append(i)
    return out, saved


def micro_compact(items, turn, keep_turns=25, **kw):
    """Layer 3 - drop the *bodies* of old tool results entirely, in place.

    This is the layer people miss.  It is not a summary and it does not call
    a model: it is defragmentation for the prefix cache, editing the oldest
    part of the context while leaving everything after it byte-identical.
    """
    out, saved = [], 0
    for i in items:
        age = turn - i['turn']
        if i['kind'] == 'tool_result' and age > keep_turns:
            saved += i['tokens'] - 12
            i = dict(i, tokens=12, text='[tool output cleared]')
        out.append(i)
    return out, saved


def context_collapse(items, turn, keep_turns=35, **kw):
    """Layer 4 - throw away whole early turns, tool calls and all."""
    out, saved = [], 0
    for i in items:
        if i['kind'] in ('system', 'tools') or turn - i['turn'] <= keep_turns:
            out.append(i)
        else:
            saved += i['tokens']
    return out, saved


def auto_compact(items, turn, keep_turns=8, ratio=0.08, keep_prob=0.55,
                 type_aware=False, **kw):
    """Layer 5 - the expensive one: ask a model to summarise everything older
    than the last few turns, and replace it with the summary.

    The simulation of "a model summarised it" is deliberately crude and
    deliberately lossy: the summary keeps `ratio` of the tokens, and it keeps
    a fact only if the fact happened to survive the squeeze - unless the
    summariser is told which lines are rules and decisions, which is the
    whole point of the `type_aware` flag.
    """
    rng = random.Random(len(items) + turn)
    old = [i for i in items if i['kind'] not in ('system', 'tools')
           and turn - i['turn'] > keep_turns]
    rest = [i for i in items if i not in old]
    if not old:
        return items, 0
    kept_facts = []
    for i in old:
        for fid in i['facts']:
            # a summary of a summary is summarised again: every round each
            # fact gets another chance to fall out
            if type_aware or rng.random() < keep_prob:
                kept_facts.append(fid)
    summary_tokens = max(60, int(sum(i['tokens'] for i in old) * ratio))
    summary = {'role': 'assistant', 'turn': turn, 'kind': 'summary',
               'tokens': summary_tokens, 'text': '[summary of %d items]' % len(old),
               'facts': kept_facts}
    head = [i for i in items if i['kind'] in ('system', 'tools')]
    tail = [i for i in rest if i['kind'] not in ('system', 'tools')]
    saved = sum(i['tokens'] for i in old) - summary_tokens
    return head + [summary] + tail, saved


LAYERS = [('trim tool output', trim_tool_output),
          ('time-depth snip', time_depth_snip),
          ('micro-compact', micro_compact),
          ('context collapse', context_collapse),
          ('semantic auto-compact', auto_compact)]


def run_pipeline(items, turn, budget, layers=LAYERS, **kw):
    """Cheapest first, and stop as soon as it fits.

    That ordering is the entire design: every layer below the one that
    succeeded is a model call you did not make and a cache you did not throw
    away.
    """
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


# ------------------------------------------------------------ the prefix cache
def prefill_cost(prev_items, items, cached=True):
    """How many tokens this turn has to re-read.

    A provider caches a *prefix*: the longest run of items identical to last
    time, from the beginning.  Append to the end and almost everything is
    cached.  Rewrite anything early - which is exactly what a summary does -
    and every token after the edit is new again.
    """
    if not cached:
        return total_tokens(items)
    shared = 0
    for a, b in zip(prev_items, items):
        if a['kind'] == b['kind'] and a['tokens'] == b['tokens'] and a['text'] == b['text']:
            shared += a['tokens']
        else:
            break
    return total_tokens(items) - shared


def cache_study(world, budget=40_000, turns=None):
    """Three ways to stay under a budget, priced in prefill tokens."""
    cfg = world['cfg']
    turns = turns or cfg['turns']
    strategies = {}

    def walk(name, keeper):
        prev, prefill, context = [], 0, []
        broke = 0
        for t in range(1, turns + 1):
            items = [i for i in world['items'] if i['turn'] <= t]
            items = keeper(items, t)
            cost = prefill_cost(prev, items)
            if prev and cost > total_tokens(items) * 0.5:
                broke += 1
            prefill += cost
            prev = items
            context.append(total_tokens(items))
        strategies[name] = {'prefill': prefill, 'peak': max(context),
                            'final': context[-1], 'cache_breaks': broke}

    walk('append only, never compact', lambda it, t: it)
    walk('rewrite the prefix every turn',
         lambda it, t: run_pipeline(it, t, budget)[0])
    state = {'items': None, 'at': 0}

    def once(it, t):
        """Compact only when what we are about to send breaches the budget,
        then go back to appending - one cache break instead of one per turn."""
        if state['items'] is None:
            state['items'], state['at'] = list(it), t
            return state['items']
        candidate = state['items'] + [i for i in it if i['turn'] > state['at']]
        if total_tokens(candidate) > budget:
            state['items'], _ = run_pipeline(candidate, t, budget)
            state['at'] = t
            return state['items']
        return candidate
    walk('compact once, then append', once)
    return [dict(name=k, **v) for k, v in strategies.items()]


def _append_only_compact(items, turn, budget):
    """The cheap trick: never edit what is already there.  If the window is
    tight, stop *sending* the old tool bodies but keep the earlier text
    untouched, so the cached prefix survives."""
    if total_tokens(items) <= budget:
        return items
    out, dropped = [], 0
    for i in items:
        if i['kind'] == 'tool_result' and turn - i['turn'] > 6 and total_tokens(out) + dropped > budget // 2:
            dropped += i['tokens']
            continue
        out.append(i)
    if dropped:
        out.append({'role': 'assistant', 'turn': turn, 'kind': 'summary',
                    'tokens': max(60, dropped // 20),
                    'text': '[appended summary]', 'facts': []})
    return out


# ------------------------------------------------------------ information loss
def loss_curve(world, rounds=5, budget=30_000, type_aware=False):
    """Compact repeatedly, the way a long session actually does, and count
    which of the planted facts can still be found afterwards."""
    items = list(world['items'])
    alive = []
    for r in range(1, rounds + 1):
        # the session keeps going, so last round's summary is itself old now
        turn = world['cfg']['turns'] + 10 * r
        items, _ = auto_compact(items, turn, keep_turns=8,
                                type_aware=type_aware)
        items, _ = run_pipeline(items, turn, budget)
        present = facts_alive(items, world['facts'])
        alive.append({'round': r, 'facts_left': len(present),
                      'share': round(len(present) / len(world['facts']), 3),
                      'tokens': total_tokens(items)})
    return alive


def answerable(world, items):
    """A fact only counts if it is still there *when it is needed*."""
    present = facts_alive(items, world['facts'])
    need = [f for f in world['facts'] if f['needed'] >= f['born']]
    return round(sum(f['id'] in present for f in need) / max(len(need), 1), 3)


# ------------------------------------------------------------- file memory
class FileMemory:
    """The MEMORY.md pattern: facts live on disk, the context holds an index.

    Two phases, and the second one is the one people skip.  **Extraction**
    pulls a durable fact out of the conversation.  **Consolidation** merges
    what is really the same fact, drops what is now wrong, and leaves a
    pointer where something was evicted - so a later turn can tell the
    difference between "we never knew" and "we moved it".
    """

    def __init__(self, header_tokens=12):
        self.files = {}
        self.pointers = {}
        self.header_tokens = header_tokens
        self.reads = 0
        self.read_tokens = 0

    def extract(self, items):
        """pull a durable fact out of the conversation"""
        for i in items:
            for fid in i['facts']:
                key = 'fact-%02d' % fid
                self.files.setdefault(key, {'ids': set(), 'tokens': 0})
                self.files[key]['ids'].add(fid)
                self.files[key]['tokens'] = max(self.files[key]['tokens'], 80)
        return len(self.files)

    def consolidate(self, facts):
        """merge what is really the same fact, and leave a pointer behind"""
        by_kind = defaultdict(list)
        for f in facts:
            if 'fact-%02d' % f['id'] in self.files:
                by_kind[f['kind']].append(f['id'])
        merged = {}
        for kind, ids in by_kind.items():
            merged['%s.md' % kind] = {'ids': set(ids),
                                      'tokens': 40 + 24 * len(ids)}
        before = len(self.files)
        for name, f in merged.items():          # where did the old file go
            for fid in f['ids']:
                self.pointers['fact-%02d' % fid] = name
        self.files = merged
        return {'before': before, 'after': len(self.files),
                'pointers': len(self.pointers),
                'bytes_in_context': self.index_tokens()}

    def index_tokens(self):
        return self.header_tokens * len(self.files)

    def read(self, fact_id):
        """only when a turn actually needs it - and follow the pointer if the
        file it used to live in was merged into another one"""
        name = self.pointers.get('fact-%02d' % fact_id)
        for key, f in self.files.items():
            if key == name or fact_id in f['ids']:
                self.reads += 1
                self.read_tokens += f['tokens']
                return True
        return False


def memory_table(world, budget=30_000):
    """Everything in context, versus an index plus reads on demand."""
    facts = world['facts']
    rows = []
    items = list(world['items'])
    rows.append({'strategy': 'keep the whole transcript', 'context': total_tokens(items),
                 'answerable': answerable(world, items), 'reads': 0})

    squeezed, _ = run_pipeline(list(world['items']), world['cfg']['turns'], budget)
    squeezed, _ = auto_compact(squeezed, world['cfg']['turns'])
    rows.append({'strategy': 'compact it and hope', 'context': total_tokens(squeezed),
                 'answerable': answerable(world, squeezed), 'reads': 0})

    mem = FileMemory()
    mem.extract(world['items'])
    info = mem.consolidate(facts)
    found = sum(mem.read(f['id']) for f in facts)
    rows.append({'strategy': 'write to files, keep an index',
                 'context': total_tokens(squeezed) + info['bytes_in_context'],
                 'answerable': round(found / len(facts), 3),
                 'reads': mem.reads})
    rows[0]['reads'] = rows[1]['reads'] = 0
    info['read_tokens'] = mem.read_tokens
    info['per_read'] = round(mem.read_tokens / max(mem.reads, 1))
    return rows, info, mem


# ----------------------------------------------------------------- isolation
def subagent_study(world, calls=20, out_tokens=(200, 900), summary=180, seed=1):
    """The same work, done inline or handed to a sub-agent."""
    rng = random.Random(seed)
    outs = [rng.randint(*out_tokens) for _ in range(calls)]
    inline = sum(outs) + 40 * calls
    return {'tool_calls': calls, 'inline_tokens': inline,
            'subagent_tokens': summary,
            'ratio': round(inline / summary, 1),
            'parent_sees': 'one summary',
            'what_is_lost': 'anything the summary did not mention'}


# ------------------------------------------------------------- dilution
def dilution(world, needle_tokens=40, windows=(8_000, 32_000, 128_000, 512_000),
             distractor_rate=0.004):
    """A bigger window does not truncate - it dilutes.

    The proxy here is deliberately simple and deliberately honest: how many
    *other* passages in the window look similar enough to compete with the
    one that matters.  Nothing is thrown away; the needle just stops being
    distinctive, and the failure changes shape from "it was cut" to "it was
    there and the model used the wrong one".
    """
    rows = []
    for w in windows:
        competitors = max(0, int(w * distractor_rate))
        rows.append({'window': w, 'needle_share': round(needle_tokens / w, 6),
                     'competitors': competitors,
                     'odds_of_picking_it': round(1 / (1 + competitors), 4)})
    return rows


# -------------------------------------------------------- memory as a target
def blast_radius(world, mem):
    """Consolidation is good for the index and bad for the blast radius.

    Before it, one fact lives in one file and a poisoned file is read once.
    After it, one file serves every fact of that kind - so a line hidden in
    it gets a vote in every turn that reads any of them.
    """
    before = {'files': len(world['facts']), 'facts_per_file': 1.0}
    sizes = [len(f['ids']) for f in mem.files.values()]
    after = {'files': len(mem.files),
             'facts_per_file': round(sum(sizes) / max(len(sizes), 1), 1),
             'worst_file': max(sizes) if sizes else 0}
    return {'before': before, 'after': after,
            'concentration': round(after['facts_per_file'] / before['facts_per_file'], 1)}


def poisoned_memory(world, mem, turns=None, poisoned='rule.md'):
    """One bad line in a file that every later turn reads.

    Nothing here is clever: the point is the blast radius.  A fact that is
    read on demand is read by whatever fraction of turns needs that kind of
    fact, and an instruction hidden in it gets a vote in every one of them.
    """
    cfg = world['cfg']
    turns = turns or cfg['turns']
    ids = mem.files.get(poisoned, {'ids': set()})['ids']
    touched = sum(1 for f in world['facts'] if f['id'] in ids)
    reach = sum(1 for f in world['facts'] if f['id'] in ids and f['needed'] <= turns)
    return {'file': poisoned, 'facts_in_file': touched,
            'turns_that_read_it': reach,
            'share_of_turns': round(reach / turns, 3)}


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
    print('(a few seconds: everything here is token bookkeeping, not inference)')
    t0 = time.perf_counter()
    world = make_trace()
    cfg = world['cfg']
    items = world['items']
    budget = 40_000

    # --------------------------------------------------------------- 1
    head(1, 'Where the context actually goes')
    rows = composition(items)
    table(rows, ['part', 'tokens', 'share'],
          title='%d turns, %s tokens in total' % (cfg['turns'], f"{total_tokens(items):,}"))
    tool = [r for r in rows if r['part'] == 'tool_result'][0]
    print('  **%.0f%% of this window is tool output**, and almost none of it will'
          % (100 * tool['share']))
    print('  ever be read again.  The system prompt - the part that prompt')
    print('  engineering spends almost all of its effort on, rewriting the')
    print('  wording, the role and the rules - is %.0f%%.  Before optimising a'
          % (100 * [r for r in rows if r['part'] == 'system'][0]['share']))
    print('  single word of it, notice that what actually fills the window is')
    print('  the transcript of what the agent already did.\n')
    print('  The trigger people quote comes from the same arithmetic: with a')
    print('  %s-token window and %s reserved for the reply and the next few'
          % (f"{cfg['window']:,}", f"{cfg['reserve']:,}"))
    print('  tool calls, the compactor has to fire at %s - not when the window'
          % f"{cfg['window'] - cfg['reserve']:,}")
    print('  is full, but %s tokens before it.\n' % f"{cfg['reserve']:,}")

    # --------------------------------------------------------------- 2
    head(2, 'Compaction is a pipeline, and the order is the whole design')
    squeezed, pipe = run_pipeline(list(items), cfg['turns'], budget)
    table(pipe, ['layer', 'ran', 'before', 'after', 'saved'],
          title='budget %s tokens, cheapest layer first' % f"{budget:,}")
    ran = [r for r in pipe if r['ran']]
    print('  Two layers ran and three did not.  That is not an accident, it is')
    print('  the design: **the layers are sorted by what they cost, and the')
    print('  moment the context fits, everything below stops being needed.**')
    print('  Capping tool output saved %s tokens and shrinking old tool output'
          % f"{ran[0]['saved']:,}")
    print('  saved another %s - neither one calls a model, neither one asks'
          % f"{ran[1]['saved']:,}")
    print('  anybody what matters, and together they did the whole job.\n')
    print('  Only the last layer summarises, and it is the only one that can')
    print('  lose something nobody notices.  The cheapest way to keep a summary')
    print('  honest is to never need one.\n')
    print('  Layer 3 deserves its own sentence.  **micro-compact is not a')
    print('  summary - it is defragmentation.**  It clears the bodies of old')
    print('  tool results in place, without a model call.  In this module every')
    print('  in-place edit still breaks the cached prefix at the item it')
    print('  touched - what a real harness adds is an explicit cache-edit path')
    print('  so the provider can keep the rest.  Section 3 is why anyone')
    print('  bothers.\n')

    # --------------------------------------------------------------- 3
    head(3, 'The bill nobody puts in the slide: the prefix cache')
    rows = cache_study(world, budget=budget)
    table(rows, ['name', 'prefill', 'peak', 'final', 'cache_breaks'],
          title='%d turns, tokens the provider has to actually read' % cfg['turns'])
    base, rewrite, once = rows[0], rows[1], rows[2]
    print('  Appending and never compacting costs %s prefill tokens over the'
          % f"{base['prefill']:,}")
    print('  session - every token is read exactly once, because the cached')
    print('  prefix covers everything that came before.  The price is the peak:')
    print('  %s tokens in the window at the end.\n' % f"{base['peak']:,}")
    print('  Compacting caps the window at %s - and triples the prefill to %s,'
          % (f"{rewrite['peak']:,}", f"{rewrite['prefill']:,}"))
    print('  because **every edit to the front of the context invalidates the')
    print('  cache behind it**.  Saving tokens and keeping the cache are the')
    print('  same trade-off seen from two sides (Day 57 built that cache; Day 64')
    print('  priced the prefill).\n')
    print('  The middle row is the practical answer: compact only when the')
    print('  budget is actually breached, then go back to appending.  Same peak')
    print('  (%s), %s prefill instead of %s - %.0f%% less - for one line of'
          % (f"{once['peak']:,}", f"{once['prefill']:,}", f"{rewrite['prefill']:,}",
             100 * (1 - once['prefill'] / rewrite['prefill'])))
    print('  bookkeeping.  **Do not rewrite the prefix on a schedule.**\n')
    # --------------------------------------------------------------- 4
    head(4, 'What a summary actually loses')
    plain = loss_curve(world)
    aware = loss_curve(world, type_aware=True)
    rows = [{'round': p['round'], 'tokens': p['tokens'],
             'facts kept': p['share'], 'if told what matters': a['share']}
            for p, a in zip(plain, aware)]
    table(rows, ['round', 'tokens', 'facts kept', 'if told what matters'],
          title='%d planted facts, each needed again later - a simulated '
                'summariser, see below' % len(world['facts']))
    print('  The left column is what a generic "summarise the conversation so')
    print('  far" does to %d facts that later turns genuinely need: %.0f%% after'
          % (len(world['facts']), 100 * plain[0]['share']))
    print('  one round, %.0f%% after five.  Nothing errors.  The summary reads'
          % (100 * plain[-1]['share']))
    print('  beautifully - it just no longer contains the timeout the customer')
    print('  agreed to.\n')
    print('  The right column is the same pipeline with one change: the')
    print('  summariser is told which lines are decisions, rules and numbers,')
    print('  and that those are not prose to be compressed.  **Type-aware')
    print('  compaction is not a better model, it is a schema** - and it is the')
    print('  difference between %.0f%% and %.0f%%.\n'
          % (100 * plain[-1]['share'], 100 * aware[-1]['share']))
    print('  Be clear about what that table is: the summariser here is a coin')
    print('  flip with a fixed survival chance per fact per round, and the')
    print('  type-aware column is 100% **by construction**.  The measurement is')
    print('  not the level, it is the **shape** - loss compounds, because round')
    print('  two summarises round one\'s summary - and the argument that')
    print('  follows from it is a schema, not a percentage.  Published')
    print('  measurements of real summarisers show the same compounding.\n')

    # --------------------------------------------------------------- 5
    head(5, 'Write it down instead')
    rows, info, mem = memory_table(world, budget=30_000)
    table(rows, ['strategy', 'context', 'answerable', 'reads'],
          title='can the agent still answer, and what is it carrying')
    print('  Three rows, and the middle one is what most agents do.  Keeping')
    print('  the transcript answers everything and carries %s tokens.'
          % f"{rows[0]['context']:,}")
    print('  Compacting carries %s and answers %.0f%%.  Writing the facts to'
          % (f"{rows[1]['context']:,}", 100 * rows[1]['answerable']))
    print('  files and keeping only an index carries %s - essentially the same'
          % f"{rows[2]['context']:,}")
    print('  as compacting - and answers %.0f%%, because nothing was lost, it'
          % (100 * rows[2]['answerable']))
    print('  was moved.\n')
    print('  The second phase is the one people skip.  **Extraction** turned')
    print('  the transcript into %d little files; **consolidation** merged them'
          % info['before'])
    print('  into %d - leaving %d pointers behind - which is what keeps the'
          % (info['after'], info['pointers']))
    print('  index at %d tokens instead of' % info['bytes_in_context'])
    print('  growing without limit.  Reading one back costs about %d tokens,'
          % info['per_read'])
    print('  and the agent only pays that when it actually needs the fact.')
    print('  That is the whole MEMORY.md pattern: **an index in the context, the')
    print('  content on disk, and a pointer wherever something was evicted** -')
    print('  so a later turn can tell "we never knew" from "we moved it".\n')
    print('  It is also Day 68 wearing a different hat: the index is a')
    print('  retrieval problem, and reading five files because their headers')
    print('  matched is exactly the agentic search loop from that day.\n')

    # --------------------------------------------------------------- 6
    head(6, 'Isolate: give the work to someone whose context you throw away')
    sub = subagent_study(world)
    print('  A sub-task with %d tool calls, handing back a summary you decide'
          % sub['tool_calls'])
    print('  the size of (%d tokens here):\n' % sub['subagent_tokens'])
    print('    done inline     %s tokens, permanently, in the parent context'
          % f"{sub['inline_tokens']:,}")
    print('    done by a sub-agent     %d tokens - the summary it returns\n'
          % sub['subagent_tokens'])
    print('  %.0fx, and the parent never sees a single tool result.  This is the'
          % sub['ratio'])
    print('  one technique on this page that **does not lose information from')
    print('  the parent\'s point of view, because the parent never had it**.')
    print('  What it costs is that the sub-agent cannot ask the parent a')
    print('  question, and what it risks is the summary leaving out the thing')
    print('  the parent needed - the same risk as section 4, in a smaller box.\n')

    # --------------------------------------------------------------- 7
    head(7, 'A bigger window does not fix this, it changes the failure')
    rows = dilution(world)
    table(rows, ['window', 'needle_share', 'competitors', 'odds_of_picking_it'],
          title='a model, not a measurement: how many passages compete with '
                'the one that matters')
    print('  This table is arithmetic, not an experiment - it assumes a fixed')
    print('  density of things that look relevant, which is what a long agent')
    print('  transcript is made of.  The point is the shape: as the window')
    print('  grows the needle is never truncated, it is **diluted**, and the')
    print('  failure stops looking like "it was cut off" and starts looking')
    print('  like "it was in there and the model used the wrong one".')
    print('  Truncation is loud.  Dilution is not.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Memory is an attack surface, and consolidation concentrates it')
    blast = blast_radius(world, mem)
    print('    before consolidation  %d files, %.1f facts each'
          % (blast['before']['files'], blast['before']['facts_per_file']))
    print('    after consolidation   %d files, %.1f facts each (worst %d)\n'
          % (blast['after']['files'], blast['after']['facts_per_file'],
             blast['after']['worst_file']))
    poison = poisoned_memory(world, mem)
    print('  Consolidation is the right thing to do and it multiplies the blast')
    print('  radius by %.1f.  A line hidden in %s is now read by every turn that'
          % (blast['concentration'], poison['file']))
    print('  needs any of the %d facts in it - %d turns here, %.0f%% of the'
          % (poison['facts_in_file'], poison['turns_that_read_it'],
             100 * poison['share_of_turns']))
    print('  session - and a memory file is not a document the model reads')
    print('  sceptically, it is **context it treats as its own notes**.')
    print('  Anything that can write to memory can steer every later turn that')
    print('  reads it, and the fix is not cleverness, it is provenance: who')
    print('  wrote this line, and is it allowed to say that.\n')
    # --------------------------------------------------------------- 9
    head(9, 'Four ways this goes wrong quietly')
    print('  1. Measuring compaction by tokens saved.  Section 4: the token')
    print('     count is the one number that always improves.  The number that')
    print('     matters - can the agent still answer - fell to %.0f%% while the'
          % (100 * plain[-1]['share']))
    print('     context looked healthier every round.\n')
    print('  2. Compacting on a timer.  Section 3: %s prefill tokens against'
          % f"{rewrite['prefill']:,}")
    print('     %s for compacting only when the budget is breached.  Same'
          % f"{once['prefill']:,}")
    print('     window, %.0f%% more money.\n'
          % (100 * (rewrite['prefill'] / once['prefill'] - 1)))
    print('  3. Evicting without leaving a pointer.  A later turn cannot tell')
    print('     "we never knew that" from "that was moved to a file", and the')
    print('     second one is recoverable only if something says where.\n')
    print('  4. Treating the memory file as data.  Section 8: it is read as')
    print('     the agent\'s own notes, by %.0f%% of the turns here.\n'
          % (100 * poison['share_of_turns']))

    # --------------------------------------------------------------- 10
    head(10, 'What this looks like in a real harness')
    print("""    Claude Code runs a version of section 2 before **every** model call:
    tool-output trimming, a time-depth snip, micro-compact, context
    collapse, and semantic auto-compact, in that order - and the auto-
    compact only fires near the end of the window, with a reserve held
    back for the reply and the next few tool calls.  Each earlier layer
    that succeeds makes the ones below it a no-op, which is why most
    turns never summarise anything at all.

    micro-compact is the interesting one: no API call, it clears old tool
    results in place and deliberately avoids disturbing the cached prefix
    (there is an explicit cache-edit path for this).  Past about an hour
    the prefix cache has expired anyway, so the same operation becomes
    free to do bluntly.

    Sub-agents are section 6: the child's whole transcript stays in the
    child, and only its summary comes back.  Background agents go further
    and summarise only what is new since last time.

    Memory is section 5: files on disk, an index in the context, and the
    model choosing a handful of them to read.  Not a vector database -
    the same agentic-search loop as Day 68.
""")
    print('  The pattern underneath all four is the same: **the context window')
    print('  is a working set, not a log.**  Write what must survive, select')
    print('  what this turn needs, compress what is merely old, and isolate')
    print('  what the parent never needed to see.\n')

    # --------------------------------------------------------------- 11
    head(11, 'Assertions')
    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


def check():
    world = make_trace(seed=3, turns=30, facts=12, fact_turns=20)
    items, cfg = world['items'], world['cfg']
    budget = 20_000

    # every layer must shrink the context, never grow it
    for name, fn in LAYERS:
        out, saved = fn(list(items), cfg['turns'])
        assert total_tokens(out) <= total_tokens(items), name
        assert saved >= 0, name

    # the pipeline stops as soon as it fits: no layer runs after it is under
    out, rows = run_pipeline(list(items), cfg['turns'], budget)
    ran = [r['ran'] for r in rows]
    assert not any(ran[i] and not ran[i - 1] for i in range(1, len(ran))), ran
    for r in rows:
        if not r['ran']:
            assert r['before'] == r['after'] and r['saved'] == 0

    # a layer that did run must have been facing a context over budget
    for r in rows:
        if r['ran']:
            assert r['before'] > budget

    # the system prompt and the tool definitions are never collapsed away
    kinds = {i['kind'] for i in context_collapse(list(items), cfg['turns'])[0]}
    assert 'system' in kinds and 'tools' in kinds

    # appending cannot invalidate the cache; editing the front must
    base = list(items)
    appended = base + [{'role': 'user', 'turn': cfg['turns'] + 1, 'kind': 'user',
                        'tokens': 50, 'text': 'new', 'facts': []}]
    assert prefill_cost(base, appended) == 50
    edited = [dict(base[0], tokens=base[0]['tokens'] - 10)] + base[1:]
    assert prefill_cost(base, edited) == total_tokens(edited)

    # type-aware compaction keeps every fact; the generic one does not
    plain = loss_curve(world, rounds=3)
    aware = loss_curve(world, rounds=3, type_aware=True)
    assert aware[-1]['share'] == 1.0, aware
    assert plain[-1]['share'] < aware[-1]['share'], (plain, aware)
    assert plain[0]['share'] >= plain[-1]['share'], 'loss must not recover'

    # writing to files must not lose anything the transcript had
    rows, info, mem = memory_table(world, budget=budget)
    assert rows[2]['answerable'] >= rows[1]['answerable']
    assert info['after'] <= info['before'], info
    assert mem.index_tokens() < total_tokens(items)

    # a sub-agent must hand back less than the work it did
    sub = subagent_study(world)
    assert sub['subagent_tokens'] < sub['inline_tokens']

    # consolidation concentrates the blast radius, by construction
    blast = blast_radius(world, mem)
    assert blast['after']['facts_per_file'] >= blast['before']['facts_per_file']


if __name__ == '__main__':
    main()
