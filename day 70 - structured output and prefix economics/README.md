# Structured output and prefix economics: what an agent may emit, and what it must re-send

More details in:
https://medium.com/100-days-of-python

Interactive walkthrough: [demo.html](demo.html) - a single self-contained page
(no build step, works offline, 中文 / English toggle) that animates the schema automaton,
the tokens that were never a choice, what the mask does to the probabilities, how validity
compounds, the prefix bill, the harness checklist, and Day 69's three compactions
with the price filled in.

Two constraints that look unrelated and are the same discipline. **Constrained decoding**
compiles a schema into a machine that says which tokens may come next, and masks the rest
before sampling. **Prefix caching** decides what an agent costs, because every turn
re-sends almost the same opening. One constrains the tokens coming out, the other the
tokens going in, and both are cheaper than the model.

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2070%20-%20structured%20output%20and%20prefix%20economics/imgs/day70_overview.png?raw=true)

## A schema is a machine that answers one question

```python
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
    ...

def mask(self):
    """The vector the sampler actually multiplies by - one bit per token."""
    ok = set(self.allowed())
    return [1 if t in ok else 0 for t in self.vocab]
```

```
state start        allowed ['{']
state want_key     allowed ['"']
state in_key       allowed ['id', 'severity', 'confidence', 'tags', 'summary']
state colon        allowed [':']
state value        allowed ['"']
state enum_value   allowed ['low', 'medium', 'high']
```

A state machine over the schema, and one line in the sampler. This schema is flat, so one
state variable is enough; nested objects need a stack of states to know what a closing
brace returns to, which is the pushdown automaton real grammar backends compile to.
Day 24 built the trie that makes the lookup cheap; Day 59 sampled from exactly the logits
this mask is applied to.

## Most of a structured answer was never a decision

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2070%20-%20structured%20output%20and%20prefix%20economics/imgs/day70_1.png?raw=true)

| schema | tokens | forced | share |
|---|---|---|---|
| the schema above | 50.9 | 32.1 | 63.0% |
| same, without the free-text summary | 37.7 | 26.6 | 70.5% |
| only the enum and the id | 16.7 | 11.8 | 70.8% |

**63% of the tokens had exactly one legal continuation**, so the model was never asked.
Emitting those without a forward pass is the fast-forward / jump-ahead optimisation the
serving engines implement, and the table says what it is worth - more on a tight schema,
less when there is a free-text field, because prose is where the model actually chooses.
Read the level with one eye closed: this toy vocabulary spends a token each on `"` and
`:`, where a real BPE tokeniser (Day 51) merges `":"` and `","` and would report a smaller
share. The ordering across the three schemas is the robust part.

## What the mask does to the distribution

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2070%20-%20structured%20output%20and%20prefix%20economics/imgs/day70_0.png?raw=true)

| token | legal | p before | p after |
|---|---|---|---|
| medium | yes | 0.0634 | 0.4172 |
| low | yes | 0.0474 | 0.3117 |
| high | yes | 0.0412 | 0.2711 |
| `]` | no | 0.0215 | 0 |
| `:` | no | 0.0221 | 0 |

The mask moved **85% of the probability mass** onto the three legal tokens and left the
ratios between them untouched - the same operation top-p performs on Day 59. Which is
also the warning: if the model wanted to say something the schema cannot express, the
mask does not tell you. It renormalises over the options you allowed and returns the best
of a bad set. **When the mass you are throwing away is most of the mass, that is a retry,
not a sample.** The 85% is a property of this toy - three legal tokens out of forty-four;
what generalises is that no API tells you how much was dropped.

## Validity compounds

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2070%20-%20structured%20output%20and%20prefix%20economics/imgs/day70_2.png?raw=true)

| chance the favourite token is legal | valid, unconstrained | valid, constrained |
|---|---|---|
| 30% | 0.0 | 1.0 |
| 50% | 0.0 | 1.0 |
| 72% | 0.0 | 1.0 |
| 90% | 0.175 | 1.0 |

The first column is a dial on the toy model rather than a measurement of a real one; what
the table measures is what it compounds to. A model that is right 90% of the time *per
token* produces a document that parses **17.5% of the time**, because a document is a few dozen decisions in a row. With the mask it is
100% by construction, and the difference is not nicer output - it is a tool call that
runs against one that throws.

## The other half: an agent pays for its prefix, every turn

```python
def shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x == y:
            n += x[2]
        else:
            break
    return n
```

A 40-turn session with a 1,800-token system prompt, 3,400 tokens of tool definitions and
a 900-token project file:

| | |
|---|---|
| tokens the provider reads again | 31,460 |
| tokens served from the prefix | 735,540 |
| prefix hit rate | 95.9% |
| billed, cached tokens at a tenth | 105,014 |

**96% of everything this agent sends has been sent before.** Day 57 built the radix tree
that makes the hit possible and Day 64 priced the prefill it avoids; what is left is not
to break it - and breaking it does not take a content change, only an ordering one.

## The cache-safe harness, one broken rule at a time

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2070%20-%20structured%20output%20and%20prefix%20economics/imgs/day70_3.png?raw=true)

| how the request was assembled | hit rate | billed |
|---|---|---|
| everything in the right order | 95.9% | 105,014 |
| the system prompt carries the clock | 0% | 767,820 |
| volatile session block, kept last | 31.0% | 552,890 |
| volatile session block, put first | 0% | 767,000 |
| tools swapped at turn 21 | 93.7% | 120,368 |
| plan on one model, execute on another | 48.4% | 433,190 |
| the whole MCP catalogue in the prefix | 96.9% | 274,554 |
| MCP stubs, loaded on demand | 95.8% | 99,624 |

Same work, same forty turns, but only some rows send the same bytes. The two-model row is
byte-identical to the baseline - only the model it is addressed to moves. The two session
rows send the same 160-token block as each other and differ only in where it sits. The
clock row adds a timestamp, the tool-swap row replaces the tool block halfway through, and
the MCP rows resize it. Six rules, five of them with a row:

1. **Position is free; volatility is what costs, and position sets the blast radius.**
   Moving a *stable* block to the front bills 105,014 - identical to leaving it last. Make
   that block change every turn and it is 552,890; move the change in front of the system
   prompt and it is 767,000, because a changed block invalidates everything after it. So:
   static system prompt and tools, then the project file, then session data, then the
   messages.
2. **Never edit the system prompt to say something new.** A clock in it costs 7.3x; the
   update belongs in the next user message, behind a tag the model is told to read.
3. **Do not swap the tool set mid-session.** One swap at turn 21 costs 14.6% more; a plan mode is two
   extra tools plus a system message, not a different tool set.
4. **Keep the tool catalogue small.** A whole MCP directory is 38,000 tokens of prefix and
   2.6x the bill while the hit rate goes *up* to 96.9% - a cached token is cheaper, not
   free. Stubs
   that load on demand cost less than the baseline.
5. **Fork the cached prefix for sub-tasks** - summaries, skills and sub-agents should start
   from the parent's prefix, not from a fresh system prompt. This is the rule without a row
   of its own; the next section is the same arithmetic applied to a summary.
6. **One model per loop.** Alternating models is 4.1x, because the prefix is held per
   model. This run keeps one cache entry, so the switch back misses too; a provider with a
   tree per model recovers whatever is still resident. Cheap work goes to a sub-agent, not
   to a cheaper model mid-conversation.

## Day 69's three compactions, with the price filled in

![img](https://github.com/KingRei/100DaysPython/blob/master/day%2070%20-%20structured%20output%20and%20prefix%20economics/imgs/day70_4.png?raw=true)

| one compaction at turn 24 of 40 | billed | left in the window | breaks | recoverable |
|---|---|---|---|---|
| never compact | 105,014 | 31,460 | 0 | yes |
| (a) rewrite the history | 91,028 | 21,065 | 1 | no |
| (b) append a summary, touch nothing | 105,638 | 31,700 | 0 | yes |
| (c) offload to files, keep pointers | 98,771 | 24,116 | 1 | yes |

**Compacting once is cheap**: rewriting breaks the cache a single time and still comes out
ahead, because every later turn carries 10,395 fewer tokens. What was expensive on Day 69
was doing it *on a schedule*, where the prefix moves every turn. Appending a summary keeps
the cache perfect and saves nothing - you cannot shrink a prefix by adding to the end.
Pointers to files cost one break like (a) and land at 24,116 tokens: appending keeps the
content too but shrinks nothing, rewriting shrinks the most and is the only one where the
bytes are gone, and pointers are the one option that does both, for 8.5% more than rewriting
(98,771 against 91,028). The `recoverable` column is a property of the surgery rather than
a measurement - it says whether the bytes still exist anywhere.

## Four ways this goes wrong quietly

1. **Shipping a schema the model cannot satisfy.** The mask renormalises over whatever you
   allowed, so an impossible schema returns confident nonsense instead of an error.
2. **Judging constrained decoding by whether the JSON parses.** It always parses.
3. **A "small" prompt change in the wrong place.** The same per-turn value costs 552,890
   at the end of the prefix and 767,000 in front of it, without changing what the model
   reads.
4. **Measuring the cache by hit rate alone.** The MCP row keeps a 97% hit rate and still
   bills 2.6x.

## Where this lives outside a toy

**Constrained decoding**: outlines, xgrammar, llguidance, lm-format-enforcer; built into
vLLM (`guided_json`) and SGLang (`response_format`), and behind the provider APIs sold as
structured outputs or JSON mode. **Prefix caching**: Day 57's radix tree on the serving
side, an ordering discipline on the client side, and Day 64's longest-prefix-match
scheduling policy in between. **The harness rules** above are how the Claude Code team
describe building around prompt caching: static parts first, updates as tagged reminders
in the next message, plan mode as extra tools, large MCP catalogues as stubs, sub-tasks
forking the parent prefix, and one model per loop.

## Complexity

| Operation | Cost |
|---|---|
| `allowed()` per step | O(1) states, O(keys) for an object |
| mask | O(vocabulary), reusable across the batch |
| forced token | no forward pass at all |
| prefill after an append | O(new tokens) |
| prefill after editing the prefix | O(everything after the edit) |
| a cached token | charged, at a fraction |

## References

- [Willard & Louf, *Efficient Guided Generation for Large Language Models*](https://arxiv.org/abs/2307.09702)
- [outlines](https://github.com/dottxt-ai/outlines) and [xgrammar](https://github.com/mlc-ai/xgrammar)
- [Anthropic, *Prompt caching*](https://docs.claude.com/en/docs/build-with-claude/prompt-caching)
- [SGLang, *RadixAttention*](https://lmsys.org/blog/2024-01-17-sglang/)
