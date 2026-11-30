"""Day 70 - structured output, and the prefix economics of an agent.

Two halves that look unrelated and are not.  **Constrained decoding** makes a
model emit JSON that parses, by masking the tokens that cannot come next -
and the interesting measurement is not that it parses, it is how many of the
tokens were never a choice at all.  **Prefix caching** decides what an agent
costs, because every turn re-sends almost the same prefix - and the
interesting measurement is what each harness mistake does to the hit rate.

The link between them is the same one as always: both are about the shape of
the tokens you send, not about the model.

Run it:  python structured.py
"""

import json
import math
import random
import re
import time
from collections import Counter, defaultdict

VOCAB = ['{', '}', '[', ']', ':', ',', '"', 'true', 'false', 'null',
         'name', 'severity', 'confidence', 'tags', 'summary', 'id',
         'low', 'medium', 'high', '0', '1', '2', '3', '4', '5', '6', '7',
         '8', '9', '.', ' ', 'the', 'a', 'service', 'timeout', 'retry',
         'cache', 'index', 'latency', 'error', 'ok', 'fail', '\n', 'END']
TOK = {t: i for i, t in enumerate(VOCAB)}

SCHEMA = {
    'type': 'object',
    'required': ['id', 'severity', 'confidence', 'tags', 'summary'],
    'properties': {
        'id': {'type': 'integer'},
        'severity': {'type': 'enum', 'values': ['low', 'medium', 'high']},
        'confidence': {'type': 'number'},
        'tags': {'type': 'array', 'items': {'type': 'string'}},
        'summary': {'type': 'string'},
    },
}


# ------------------------------------------------------ the automaton
class SchemaMachine:
    """A JSON schema, compiled into the only thing decoding actually needs:
    *given what has been emitted so far, which tokens are legal next*.

    This schema is flat, so a plain state machine is enough: one `state`
    variable and a few counters.  A schema with nested objects needs a stack
    of states to remember what to return to when a `}` closes - which is why
    the general form is a pushdown automaton, and why real grammar backends
    (xgrammar, llguidance) compile to one.  Either way the whole of
    constrained decoding is this function plus one line in the sampler.
    Day 24 built the trie that makes the lookup cheap; Day 59 sampled from
    the logits this mask is applied to.
    """

    def __init__(self, schema, vocab=VOCAB):
        self.schema = schema
        self.vocab = vocab
        self.reset()

    def reset(self):
        self.out = []
        self.digits = 0
        self.items = 0
        self.words = 0
        self.keys_left = list(self.schema['required'])
        self.state = 'start'
        self.key = None
        return self

    def allowed(self):
        """The set of tokens that can legally come next."""
        s, sch = self.state, self.schema['properties']
        if s == 'start':
            return ['{']
        if s == 'want_key':
            return ['"'] if self.keys_left else ['}']
        if s == 'in_key':
            return list(self.keys_left)
        if s == 'close_key':
            return ['"']
        if s == 'colon':
            return [':']
        if s == 'value':
            kind = sch[self.key]['type']
            if kind == 'integer':
                return [t for t in self.vocab if t.isdigit()]
            if kind == 'number':
                return ['0']
            if kind == 'enum':
                return ['"']
            if kind == 'array':
                return ['[']
            return ['"']
        if s == 'enum_value':
            return list(sch[self.key]['values'])
        if s == 'int_more':
            digits = [t for t in self.vocab if t.isdigit()]
            if self.digits >= 3:                 # an id is not infinitely long
                return [','] if self.keys_left else ['}']
            return digits + ([','] if self.keys_left else ['}'])
        if s == 'num_point':
            return ['.']
        if s == 'num_frac':
            return [t for t in self.vocab if t.isdigit()]
        if s == 'string_body':
            if self.words >= 8:                  # a summary is not a novel
                return ['"']
            return [t for t in self.vocab
                    if (t.isalpha() or t == ' ')
                    and t not in ('true', 'false', 'null')] + ['"']
        if s == 'array_item':
            return ['"']
        if s == 'array_body':
            return [t for t in self.vocab
                    if t.isalpha() and t not in ('true', 'false', 'null')]
        if s == 'array_close':
            return ['"']
        if s == 'array_more':
            return [']'] if self.items >= 3 else [',', ']']
        if s == 'close_string':
            return ['"']
        if s == 'after_value':
            return [','] if self.keys_left else ['}']
        if s == 'done':
            return ['END']
        raise AssertionError(s)

    def step(self, token):
        """Advance the machine.  Illegal tokens are not handled - they cannot
        happen, because the mask removed them before sampling."""
        s, sch = self.state, self.schema['properties']
        self.out.append(token)
        if s == 'start':
            self.state = 'want_key'
        elif s == 'want_key':
            self.state = 'in_key' if token == '"' else 'done'
        elif s == 'in_key':
            self.key = token
            self.keys_left.remove(token)
            self.state = 'close_key'
        elif s == 'close_key':
            self.state = 'colon'
        elif s == 'colon':
            self.state = 'value'
        elif s == 'value':
            self.digits = 1 if sch[self.key]['type'] == 'integer' else 0
            self.items = 0
            self.words = 0
            kind = sch[self.key]['type']
            self.state = {'integer': 'int_more', 'number': 'num_point',
                          'enum': 'enum_value', 'array': 'array_item',
                          'string': 'string_body'}[kind]
        elif s == 'enum_value':
            self.state = 'close_string'
        elif s == 'int_more':
            if token.isdigit():
                self.digits += 1
                self.state = 'int_more'
            else:
                self.state = 'want_key' if token == ',' else 'done'
        elif s == 'num_point':
            self.state = 'num_frac'
        elif s == 'num_frac':
            self.state = 'after_value'
        elif s == 'string_body':
            if token == '"':
                self.state = 'after_value'
            else:
                self.words += 1
                self.state = 'string_body'
        elif s == 'array_item':
            self.items += 1
            self.state = 'array_body'
        elif s == 'array_body':
            self.state = 'array_close'
        elif s == 'array_close':
            self.state = 'array_more'
        elif s == 'array_more':
            self.state = 'array_item' if token == ',' else 'after_value'
        elif s == 'close_string':
            self.state = 'after_value'
        elif s == 'after_value':
            self.state = 'want_key' if token == ',' else 'done'
        return self

    def mask(self):
        """The vector the sampler actually multiplies by - one bit per token."""
        ok = set(self.allowed())
        return [1 if t in ok else 0 for t in self.vocab]


# ------------------------------------------------------------- the model
class ToyModel:
    """A stand-in for the thing that produces logits.

    It knows the shape of JSON roughly - the way a small model does - and it
    is wrong often enough to be worth constraining.  `fidelity` is how often
    its highest-scoring token is actually legal here.
    """

    def __init__(self, fidelity=0.72, seed=0):
        self.fidelity = fidelity
        self.rng = random.Random(seed)

    def logits(self, machine):
        """Roughly the right shape, the way a small model is: legal tokens
        score higher on average, but not reliably."""
        legal = set(machine.allowed())
        out = []
        for t in machine.vocab:
            base = self.rng.random()
            if t in legal:
                base += 0.6
            out.append(base)
        return out

    def sample(self, machine, mask=None, temperature=0.0):
        """With the mask, the illegal tokens are gone before the argmax.

        Without it, `fidelity` is exactly what it says: the chance that the
        token this model likes best happens to be one the grammar allows.
        """
        z = self.logits(machine)
        if mask is not None:
            z = [v if m else -1e9 for v, m in zip(z, mask)]
        else:
            legal = set(machine.allowed())
            keep_legal = self.rng.random() < self.fidelity
            z = [v if ((t in legal) == keep_legal) else -1e9
                 for v, t in zip(z, machine.vocab)]
            if all(v < -1e8 for v in z):                 # nothing to pick from
                z = self.logits(machine)
        if temperature <= 0:
            best = max(range(len(z)), key=lambda i: z[i])
        else:
            weights = [math.exp(v / temperature) for v in z]
            best = self.rng.choices(range(len(z)), weights=weights)[0]
        return machine.vocab[best], z


def generate(model, schema=SCHEMA, constrained=True, limit=120):
    """One document, with the mask on or off.

    With the mask off the machine still *tracks* what would have been legal,
    which is how the violation is detected - exactly what a parser would tell
    you afterwards, except here it is per token instead of per document.
    """
    m = SchemaMachine(schema).reset()
    free, forced, violations = 0, 0, 0
    for _ in range(limit):
        allowed = m.allowed()
        if len(allowed) == 1:                      # nothing to decide
            forced += 1
            tok = allowed[0]
        else:
            free += 1
            tok, _ = model.sample(m, m.mask() if constrained else None)
            if tok not in allowed:
                violations += 1
                tok = allowed[0]                   # a parser would stop here
        m.step(tok)
        if m.state == 'done':
            break
    return {'tokens': len(m.out), 'free': free, 'forced': forced,
            'violations': violations, 'text': ''.join(m.out)}


def decoding_table(fidelities=(0.3, 0.5, 0.72, 0.9), runs=200):
    rows = []
    for f in fidelities:
        con = [generate(ToyModel(f, seed=i), constrained=True) for i in range(runs)]
        un = [generate(ToyModel(f, seed=i), constrained=False) for i in range(runs)]
        rows.append({
            'fidelity': f,
            'valid_unconstrained': round(sum(r['violations'] == 0 for r in un) / runs, 3),
            'valid_constrained': round(sum(r['violations'] == 0 for r in con) / runs, 3),
            'bad_tokens': round(sum(r['violations'] for r in un) / runs, 2),
        })
    return rows


def forced_table(runs=200, fidelity=0.72):
    """How much of a structured answer was never a decision at all."""
    rows = []
    for name, schema in (('the schema above', SCHEMA),
                         ('same, without the free-text summary', _no_summary()),
                         ('only the enum and the id', _small())):
        out = [generate(ToyModel(fidelity, seed=i), schema=schema) for i in range(runs)]
        tot = sum(r['tokens'] for r in out)
        forced = sum(r['forced'] for r in out)
        rows.append({'schema': name, 'tokens': round(tot / runs, 1),
                     'forced': round(forced / runs, 1),
                     'share_forced': round(forced / tot, 3)})
    return rows


def _no_summary():
    s = json.loads(json.dumps(SCHEMA))
    s['required'] = [k for k in s['required'] if k != 'summary']
    return s


def _small():
    s = json.loads(json.dumps(SCHEMA))
    s['required'] = ['id', 'severity']
    return s


def mask_distortion(fidelity=0.72, seed=3, temperature=0.8, runs=400):
    """What the mask does to the distribution, not just to the output.

    Renormalising over the legal tokens is the same operation Day 59's top-p
    performs over the surviving tail: the ratios between the survivors are
    untouched, and everything else is moved onto them.
    """
    model = ToyModel(fidelity, seed=seed)
    m = SchemaMachine(SCHEMA).reset()
    for t in ['{', '"', 'severity', '"', ':', '"']:
        m.step(t)
    z = model.logits(m)
    legal = set(m.allowed())
    full = _softmax(z, temperature)
    masked = _softmax([v if t in legal else -1e9 for v, t in zip(z, m.vocab)], temperature)
    rows = []
    for t, p, q in zip(m.vocab, full, masked):
        if q > 1e-6 or p > 0.02:
            rows.append({'token': t, 'legal': t in legal,
                         'p_before': round(p, 4), 'p_after': round(q, 4)})
    rows.sort(key=lambda r: -r['p_after'])
    kept = sum(p for t, p in zip(m.vocab, full) if t in legal)
    ratios_kept = _ratios_preserved(m.vocab, full, masked, legal)
    return rows[:8], {'mass_kept': round(kept, 4),
                      'mass_moved': round(1 - kept, 4),
                      'ratios_preserved': ratios_kept}


def _softmax(z, temperature=1.0):
    mx = max(z)
    e = [math.exp((v - mx) / max(temperature, 1e-6)) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _ratios_preserved(vocab, full, masked, legal, tol=1e-6):
    legals = [(t, p, q) for t, p, q in zip(vocab, full, masked) if t in legal]
    if len(legals) < 2:
        return True
    base = legals[0][2] / max(legals[0][1], 1e-12)
    return all(abs(q / max(p, 1e-12) - base) < 1e-6 for _, p, q in legals)


# ================================================== part two: the prefix
HARNESS = {'static': 1_800, 'tools': 3_400, 'project': 900, 'session': 160,
           'turn_user': 90, 'turn_assistant': 120, 'tool_result': 420,
           'turns': 40, 'mcp_catalogue': 38_000, 'mcp_stub': 2_300,
           'cached_discount': 0.1}


def request_blocks(cfg, turn, history, *, system_extra=0, tools=None,
                   session_first=False, volatile_session=False, model='main'):
    """One request, as the list of blocks the provider sees in order.

    The order is the whole point: everything that never changes has to come
    first, or the cache has nothing to hold on to.
    """
    session = ('session', 'turn-%d' % turn if volatile_session else 'session',
               cfg['session'])
    blocks = [('model', model, 0)]
    if session_first:
        blocks.append(session)
    blocks += [('static', 'system', cfg['static'] + system_extra),
               ('tools', tools if tools is not None else 'default', cfg['tools']),
               ('project', 'CLAUDE.md', cfg['project'])]
    if not session_first:
        blocks.append(session)
    blocks.extend(history)
    return blocks


def shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += x[2]
        else:
            break
    return n


def run_session(cfg=None, turns=None, **kw):
    """Walk a session turn by turn and add up what has to be re-read."""
    cfg = dict(HARNESS, **(cfg or {}))
    turns = turns or cfg['turns']
    history, prev = [], None
    prefill, cached, breaks = 0, 0, 0
    for t in range(1, turns + 1):
        history.append(('user', 'u%d' % t, cfg['turn_user']))
        history.append(('assistant', 'a%d' % t, cfg['turn_assistant']))
        history.append(('tool', 'r%d' % t, cfg['tool_result']))
        blocks = request_blocks(cfg, t, list(history), **_at(kw, t))
        total = sum(b[2] for b in blocks)
        hit = shared_prefix(prev, blocks) if prev else 0
        if prev and hit < sum(b[2] for b in prev) * 0.5:
            breaks += 1
        prefill += total - hit
        cached += hit
        prev = blocks
    billed = prefill + cached * cfg['cached_discount']
    return {'prefill': prefill, 'cached': cached,
            'hit_rate': round(cached / max(prefill + cached, 1), 3),
            'billed': int(billed), 'breaks': breaks,
            'final_context': sum(b[2] for b in prev)}


def _at(kw, turn):
    """Let a caller pass callables that depend on the turn number."""
    out = {}
    for k, v in kw.items():
        out[k] = v(turn) if callable(v) else v
    return out


def harness_table(cfg=None, turns=40):
    """The checklist, one broken rule at a time, priced in tokens."""
    cfg = dict(HARNESS, **(cfg or {}))
    base = run_session(cfg, turns)
    rows = [{'harness': 'everything in the right order', **base}]

    rows.append({'harness': 'the system prompt carries the clock',
                 **run_session(cfg, turns, system_extra=lambda t: t)})
    # Position and volatility are two different mistakes, so measure them
    # apart.  Moving a *stable* block to the front costs exactly nothing
    # (asserted in check()); what costs is a block whose bytes change every
    # turn, and where you put it decides how much of the prefix it takes
    # down with it.
    rows.append({'harness': 'volatile session block, kept last',
                 **run_session(cfg, turns, volatile_session=True)})
    rows.append({'harness': 'volatile session block, put first',
                 **run_session(cfg, turns, session_first=True,
                               volatile_session=True)})
    rows.append({'harness': 'tools swapped at turn %d' % (turns // 2 + 1),
                 **run_session(cfg, turns,
                               tools=lambda t: 'readonly' if t > turns // 2 else 'default')})
    # One cache entry per run, so a model switch costs the whole prefix on
    # the way back too.  A provider that keeps a tree per model (Day 57)
    # would recover some of this - but only what is still resident.
    rows.append({'harness': 'plan on one model, execute on another',
                 **run_session(cfg, turns,
                               model=lambda t: 'opus' if t % 4 == 0 else 'main')})
    big = dict(cfg, tools=cfg['mcp_catalogue'])
    rows.append({'harness': 'the whole MCP catalogue in the prefix',
                 **run_session(big, turns)})
    stub = dict(cfg, tools=cfg['mcp_stub'])
    rows.append({'harness': 'MCP stubs, loaded on demand',
                 **run_session(stub, turns)})
    return rows


def compaction_table(cfg=None, turns=40, compact_at=24, keep=6):
    """Day 69's three ways of getting the context down, priced in prefill.

    Each one happens **once**, at `compact_at`, and then the session carries
    on appending - which is what a real harness does, and which is why the
    interesting column is not the one-off break but what you are left with.
    """
    cfg = dict(HARNESS, **(cfg or {}))

    def walk(name, surgery, note):
        history, prev = [], None
        prefill, cached, breaks = 0, 0, 0
        frozen = None
        for t in range(1, turns + 1):
            history.append(('user', 'u%d' % t, cfg['turn_user']))
            history.append(('assistant', 'a%d' % t, cfg['turn_assistant']))
            history.append(('tool', 'r%d' % t, cfg['tool_result']))
            if surgery is not None and t == compact_at:
                frozen = surgery(list(history))          # done once, then kept
                cut = t
            if frozen is None:
                hist = list(history)
            else:
                fresh = [b for b in history
                         if b[0] in ('user', 'assistant', 'tool')
                         and int(b[1][1:]) > cut]
                hist = frozen + fresh
            blocks = request_blocks(cfg, t, hist)
            total = sum(b[2] for b in blocks)
            hit = shared_prefix(prev, blocks) if prev else 0
            if prev and hit < sum(b[2] for b in prev) * 0.5:
                breaks += 1
            prefill += total - hit
            cached += hit
            prev = blocks
        # `recoverable` is a property of the surgery, not something measured
        # here: it is whether the bytes still exist anywhere after the cut.
        return {'strategy': name, 'prefill': prefill,
                'billed': int(prefill + cached * cfg['cached_discount']),
                'breaks': breaks, 'final_context': sum(b[2] for b in prev),
                'recoverable': note}

    def rewrite(hist):
        """(a) replace the old turns with a summary - the prefix moves"""
        old, new_ = hist[:-keep * 3], hist[-keep * 3:]
        return [('summary', 'compacted', max(200, sum(b[2] for b in old) // 12))] + new_

    def append(hist):
        """(b) leave every existing block exactly where it is, add at the end"""
        return hist + [('summary', 'appended', 240)]

    def offload(hist):
        """(c) swap old tool output for pointers to files - the prefix moves
        once, and nothing is actually lost"""
        out = []
        for b in hist:
            if b[0] == 'tool' and int(b[1][1:]) <= len(hist) // 3 - keep:
                out.append(('pointer', b[1], 12))
            else:
                out.append(b)
        return out

    return [walk('never compact', None, 'yes - it is all still there'),
            walk('(a) rewrite the history', rewrite, 'no'),
            walk('(b) append a summary, touch nothing', append, 'yes'),
            walk('(c) offload to files, keep pointers', offload, 'yes - read the file')]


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
    print('(a second or two: a schema machine over a 44-token vocabulary, and'
          ' then some token arithmetic)')
    t0 = time.perf_counter()

    # --------------------------------------------------------------- 1
    head(1, 'A schema is a machine that answers one question')
    m = SchemaMachine(SCHEMA).reset()
    print('  The only thing decoding needs from a schema is: **given what has**')
    print('  **been emitted so far, which tokens are legal next**.  At the very')
    print('  start of an object that is one token:\n')
    print('    state %-12s allowed %s' % (m.state, m.allowed()))
    for tok in ['{', '"']:
        m.step(tok)
        print('    state %-12s allowed %s' % (m.state, _short(m.allowed())))
    m.step('severity')
    for tok in ['"', ':']:
        m.step(tok)
        print('    state %-12s allowed %s' % (m.state, _short(m.allowed())))
    m.step('"')
    print('    state %-12s allowed %s\n' % (m.state, _short(m.allowed())))
    print('  That is the whole of constrained decoding: a state machine over')
    print('  the schema, and one line in the sampler that multiplies the logits')
    print('  by this mask.  This schema is flat so a single state variable is')
    print('  enough; nested objects need a stack of states to know what a `}`')
    print('  returns to, which is the pushdown automaton real grammar backends')
    print('  compile to.  Day 24 built the trie that makes the lookup cheap;')
    print('  Day 59 sampled from exactly the logits this mask is applied to.\n')
    demo = generate(ToyModel(0.72, seed=4))
    print('  One document from the toy model, with the mask on:\n')
    print('    %s\n' % demo['text'])

    # --------------------------------------------------------------- 2
    head(2, 'Most of a structured answer was never a decision')
    rows = forced_table()
    table(rows, ['schema', 'tokens', 'forced', 'share_forced'],
          title='tokens where only one continuation was legal')
    print('  **%.1f%% of the tokens in these documents had exactly one legal'
          % (100 * rows[0]['share_forced']))
    print('  continuation**, so the model was never asked.  Braces, quotes,')
    print('  colons, the closing bracket after the last array item: all of it')
    print('  is bookkeeping the grammar already knows.  Emitting those without')
    print('  a forward pass is what the fast-forward / jump-ahead optimisations')
    print('  in the serving engines do, and the table says what it is worth -')
    print('  more on a tight schema (%.1f%%) than on one with a free-text field'
          % (100 * rows[2]['share_forced']))
    print('  in it (%.1f%%), because prose is where the model actually chooses.\n'
          % (100 * rows[0]['share_forced']))
    print('  Read the level with one eye closed: this vocabulary spends a token')
    print('  each on `"` and `:`, where a real BPE tokeniser (Day 51) merges')
    print('  `":"` and `","` into single tokens and would report a smaller')
    print('  share.  The ordering across the three schemas is the robust part,')
    print('  and so is the fact that the share is large.\n')

    # --------------------------------------------------------------- 3
    head(3, 'What the mask does to the distribution')
    rows, info = mask_distortion()
    table(rows, ['token', 'legal', 'p_before', 'p_after'],
          title='after `"severity": "` - the enum leaves three legal tokens')
    print('  The mask moved %.0f%% of the probability mass onto the three legal'
          % (100 * info['mass_moved']))
    print('  tokens, and - the part that matters - **the ratios between the')
    print('  survivors are unchanged** (%s).  That is the same operation'
          % info['ratios_preserved'])
    print('  top-p performs on Day 59: zero out, renormalise, keep the shape of')
    print('  what is left.\n')
    print('  Which is also the warning.  If the model wanted to say something')
    print('  the schema cannot express, the mask does not tell you - it quietly')
    print('  renormalises over the options you allowed and returns the best of')
    print('  a bad set, with no signal that %.0f%% of the mass it put on the'
          % (100 * info['mass_moved']))
    print('  other 41 tokens went into the bin.  **When the mass you are')
    print('  throwing away is most of the mass, that is a retry, not a')
    print('  sample.**  (The level is a property of this toy: three legal')
    print('  tokens out of forty-four.  What generalises is that nothing in')
    print('  the API tells you how much was dropped.)\n')

    # --------------------------------------------------------------- 4
    head(4, 'Validity compounds, which is why this is not optional')
    rows = decoding_table()
    table(rows, ['fidelity', 'valid_unconstrained', 'valid_constrained',
                 'bad_tokens'],
          title='fidelity = the chance the model\'s favourite token is legal here')
    best = rows[-1]
    print('  `fidelity` is a dial on the toy model, not a measurement of any')
    print('  real one - it is set, and the table measures what it compounds to.')
    print('  Read the last row.  A model that picks a legal token %.0f%% of the'
          % (100 * best['fidelity']))
    print('  time produces a document that parses **%.1f%% of the time**, because'
          % (100 * best['valid_unconstrained']))
    print('  a document is a few dozen decisions in a row and they all have to')
    print('  be right.  With the mask it is 100% by construction, and the')
    print('  comparison is not "nicer output" - it is the difference between a')
    print('  tool call that runs and one that throws.\n')
    # --------------------------------------------------------------- 5
    head(5, 'The other half: an agent pays for its prefix, every turn')
    base = run_session()
    cfg = HARNESS
    print('  A %d-turn session with a %s-token system prompt, %s tokens of tool'
          % (cfg['turns'], f"{cfg['static']:,}", f"{cfg['tools']:,}"))
    print('  definitions and a %s-token project file.  Every turn re-sends all'
          % f"{cfg['project']:,}")
    print('  of it plus the history:\n')
    print('    tokens the provider reads again   %s' % f"{base['prefill']:,}")
    print('    tokens served from the prefix     %s' % f"{base['cached']:,}")
    print('    prefix hit rate                   %.1f%%' % (100 * base['hit_rate']))
    print('    billed, at %.0fx discount on cached %s\n'
          % (1 / cfg['cached_discount'], f"{base['billed']:,}"))
    print('  **%.0f%% of everything an agent sends has been sent before.**  That'
          % (100 * base['hit_rate']))
    print('  is not a tuning detail, it is the cost model: Day 57 built the')
    print('  radix tree that makes the hit possible and Day 64 priced the')
    print('  prefill it avoids.  What is left is to not break it.\n')

    # --------------------------------------------------------------- 6
    head(6, 'The cache-safe harness, one broken rule at a time')
    rows = rows6 = harness_table()
    table(rows, ['harness', 'hit_rate', 'prefill', 'billed', 'breaks'],
          title='same work, same %d turns' % cfg['turns'])
    good, clock, last, first, swap, models, mcp, stub = rows
    still = run_session(cfg, cfg['turns'], session_first=True)
    print('  Every row runs the same forty turns and does the same work, but')
    print('  only some of them send the same bytes.  The two-model row is')
    print('  byte-identical to the baseline - the only thing that moves is')
    print('  which model it is addressed to.  The two session rows send the')
    print('  same %d-token block as each other and differ only in where it'
          % cfg['session'])
    print('  sits.  The clock row adds a timestamp, the tool-swap row replaces')
    print('  the tool block halfway through, and the MCP rows change its size.\n')
    print('  **Position is free; volatility is what costs - and position sets')
    print('  the blast radius.**  Moving a *stable* block to the front bills')
    print('  %s, to the token the same as leaving it last.  Make that same'
          % f"{still['billed']:,}")
    print('  block change every turn and it is %s at %.0f%% hit; move the'
          % (f"{last['billed']:,}", 100 * last['hit_rate']))
    print('  changing block in front of the system prompt and it is %s at'
          % f"{first['billed']:,}")
    print('  %.0f%%.  Same bytes, same edit, %.1fx apart - because a changed'
          % (100 * first['hit_rate'], first['billed'] / last['billed']))
    print('  block invalidates everything *after* it.  So: static system prompt')
    print('  and tools first, then the project file, then session data, then')
    print('  the messages.')
    print('  **Never edit the system prompt to say something new.**  A clock in')
    print('  it costs %.1fx (%s billed) - the update belongs in the next user'
          % (clock['billed'] / good['billed'], f"{clock['billed']:,}"))
    print('  message, in a tag the model is told to read, where it lands after')
    print('  the cached part instead of in front of it.')
    print('  **Do not swap the tool set mid-session.**  One swap at turn %d is'
          % (cfg['turns'] // 2 + 1))
    print('  %s billed against %s (%.1f%% more) - which is why a plan'
          % (f"{swap['billed']:,}", f"{good['billed']:,}",
             100 * (swap['billed'] / good['billed'] - 1)))
    print('  mode is implemented as two extra tools plus a system message,')
    print('  not as a different toolset.')
    print('  **Keep the tool catalogue small.**  Registering a whole MCP')
    print('  directory is %s tokens of prefix and %s billed; stubs that load on'
          % (f"{cfg['mcp_catalogue']:,}", f"{mcp['billed']:,}"))
    print('  demand are %s.  The hit rate even goes *up* (%.1f%%) - it is the'
          % (f"{stub['billed']:,}", 100 * mcp['hit_rate']))
    print('  *size* of what you are re-reading that got you.')
    print('  **Fork the cached prefix for sub-tasks.**  Summaries, skills and')
    print('  sub-agents should start from the parent prefix, not from a fresh')
    print('  system prompt.  This is the one rule with no row of its own;')
    print('  section 7 is the same arithmetic applied to a summary.')
    print('  **One model per loop.**  Alternating models is %s billed against'
          % f"{models['billed']:,}")
    print('  %s: %.0f%% hit instead of %.0f%%, because the prefix is held per'
          % (f"{good['billed']:,}", 100 * models['hit_rate'],
             100 * good['hit_rate']))
    print('  model.  (This run keeps one entry, so the switch back misses too;')
    print('  a provider holding a tree per model recovers whatever is still')
    print('  resident, which is a scheduling question, not a guarantee.)')
    print('  Cheap work goes to a sub-agent, not to a cheaper model halfway')
    print('  through the same conversation.\n')

    # --------------------------------------------------------------- 7
    head(7, 'Day 69\'s three compactions, with the price filled in')
    rows = compaction_table()
    table(rows, ['strategy', 'billed', 'final_context', 'breaks', 'recoverable'],
          title='one compaction at turn 24 of %d' % cfg['turns'])
    never, a, b, c = rows
    print('  This is the table Day 69 left half-finished.  **Compacting once is')
    print('  cheap**: rewriting the history breaks the cache a single time and')
    print('  still comes out ahead on the bill (%s against %s), because every'
          % (f"{a['billed']:,}", f"{never['billed']:,}"))
    print('  later turn carries %s fewer tokens.  What was expensive on Day 69'
          % f"{never['final_context'] - a['final_context']:,}")
    print('  was doing it *on a schedule*, where the prefix moves every turn.\n')
    print('  Option (b) - append a summary and touch nothing - keeps the cache')
    print('  perfect (%d breaks) and saves nothing: the context is still %s'
          % (b['breaks'], f"{b['final_context']:,}"))
    print('  tokens, because you cannot shrink a prefix by adding to the end.')
    print('  It is the right move only when the window is not the problem.\n')
    print('  Option (c) - swap the old tool output for pointers to files -')
    print('  costs one break like (a) and lands at %s tokens.  (b) keeps the'
          % f"{c['final_context']:,}")
    print('  content too, but does not shrink anything; (a) shrinks the most')
    print('  and is the only one where the bytes are gone.  (c) is the one that')
    print('  does both, for %.1f%% more than (a) on the bill (%s against %s).'
          % (100 * (c['billed'] / a['billed'] - 1), f"{c['billed']:,}",
             f"{a['billed']:,}"))
    print('  The `recoverable` column is a property of the surgery, not a')
    print('  measurement: it says whether the bytes still exist somewhere.\n')

    # --------------------------------------------------------------- 8
    head(8, 'Four ways this goes wrong quietly')
    print('  1. Shipping a schema the model cannot satisfy.  Section 3: the')
    print('     mask renormalises over whatever you allowed, so an impossible')
    print('     schema returns confident nonsense instead of an error.\n')
    print('  2. Judging constrained decoding by whether the JSON parses.  It')
    print('     always parses.  The question is whether the content survived')
    print('     the constraint.\n')
    print('  3. A "small" prompt change in the wrong place.  Section 6: the')
    print('     same per-turn value costs %s at the end of the prefix and'
          % f"{rows6[2]['billed']:,}")
    print('     %s in front of it, without changing a single word of what'
          % f"{rows6[3]['billed']:,}")
    print('     the model reads.\n')
    mcp = [r for r in rows6 if 'catalogue' in r['harness']][0]
    print('  4. Measuring the cache by hit rate alone.  The MCP row keeps a')
    print('     %.0f%% hit rate and still bills %.1fx, because a cached token is'
          % (100 * mcp['hit_rate'], mcp['billed'] / base['billed']))
    print('     cheaper, not free.\n')
    # --------------------------------------------------------------- 9
    head(9, 'Where this lives outside a toy')
    print("""    constrained decoding   outlines, xgrammar, llguidance, lm-format-enforcer;
                           built into vLLM (`guided_json`) and SGLang
                           (`response_format`), and behind the provider APIs
                           sold as "structured outputs" / "JSON mode".  The
                           fast path everyone implements is section 2: when
                           the automaton leaves one legal token, emit it
                           without a forward pass.

    prefix caching         Day 57's radix tree on the serving side; on the
                           client side it is an ordering discipline, and the
                           scheduler can help (Day 64's longest-prefix-match
                           policy puts requests that share a prefix together).

    the harness rules      the six in section 6 are how the Claude Code team
                           describe building around prompt caching: static
                           system prompt and tools first, project memory next,
                           session data after that, messages last; updates go
                           into the next message as a tagged reminder rather
                           than into the system prompt; plan mode is two extra
                           tools instead of a different tool set; large MCP
                           catalogues are registered as stubs and loaded on
                           demand; compaction, skills and sub-agents fork the
                           parent's cached prefix; and the main loop stays on
                           one model because each model has its own cache.
""")
    print('  The two halves of this day are the same discipline.  A schema is')
    print('  a constraint on the tokens coming **out**; a cache-safe harness is')
    print('  a constraint on the tokens going **in**.  Both are cheaper than')
    print('  the model, and both are invisible until you measure them.\n')

    # --------------------------------------------------------------- 10
    head(10, 'Assertions')
    check()
    print('all assertions passed')
    print('\n(total %.1f s)' % (time.perf_counter() - t0))


def _short(xs, n=6):
    xs = list(xs)
    return xs if len(xs) <= n else xs[:n] + ['... %d more' % (len(xs) - n)]


def check():
    # the machine only ever offers tokens that are in the vocabulary
    m = SchemaMachine(SCHEMA).reset()
    steps = 0
    while m.state != 'done' and steps < 200:
        allowed = m.allowed()
        assert allowed, m.state
        assert all(t in TOK for t in allowed), (m.state, allowed)
        m.step(allowed[0])
        steps += 1
    assert m.out[0] == '{' and m.out[-1] == '}', m.out[:3]

    # a constrained run can never violate the grammar, whatever the model does
    for f in (0.1, 0.5, 0.9):
        for seed in range(5):
            r = generate(ToyModel(f, seed=seed), constrained=True)
            assert r['violations'] == 0, (f, seed)
            assert r['text'].startswith('{') and r['text'].endswith('}')

    # ...and an unconstrained one can, which is the whole point
    bad = sum(generate(ToyModel(0.5, seed=s), constrained=False)['violations']
              for s in range(20))
    assert bad > 0

    # masking must preserve the ratios between the surviving tokens
    rows, info = mask_distortion()
    assert info['ratios_preserved'] is True
    assert abs(sum(r['p_after'] for r in rows) - 1.0) < 0.05, rows

    # every required key appears exactly once in a finished document
    text = generate(ToyModel(0.72, seed=9))['text']
    for key in SCHEMA['required']:
        assert text.count('"%s"' % key) == 1, (key, text)

    # prefix accounting: appending cannot cost more than what was appended
    cfg = dict(HARNESS, turns=6)
    base = run_session(cfg, 6)
    assert 0 < base['hit_rate'] < 1
    one_turn = cfg['turn_user'] + cfg['turn_assistant'] + cfg['tool_result']
    first = cfg['static'] + cfg['tools'] + cfg['project'] + cfg['session'] + one_turn
    assert base['prefill'] == first + 5 * one_turn, base['prefill']

    # moving a *stable* block to the front changes nothing at all - the
    # order only matters for blocks whose bytes change
    assert run_session(cfg, 6, session_first=True) == base

    # ...and once it does change every turn, where it sits is the whole cost
    last = run_session(cfg, 6, volatile_session=True)
    front = run_session(cfg, 6, volatile_session=True, session_first=True)
    assert front['billed'] > last['billed'] > base['billed']

    # breaking the prefix must cost more than not breaking it
    broken = run_session(cfg, 6, system_extra=lambda t: t)
    assert broken['prefill'] > base['prefill']
    assert broken['hit_rate'] < base['hit_rate']

    # a one-off compaction breaks the cache once, not once per turn
    rows = compaction_table(turns=30, compact_at=18)
    assert rows[1]['breaks'] <= 1, rows[1]
    assert rows[2]['breaks'] == 0, rows[2]
    assert rows[1]['final_context'] < rows[0]['final_context']
    assert rows[3]['final_context'] < rows[0]['final_context']


if __name__ == '__main__':
    main()
