// DAY: 69
// TITLE_ZH: Context engineering：寫下來、選出來、壓縮、隔離
// TITLE_EN: Context engineering: write, select, compress, isolate
// SUB_ZH: 長時間跑的 agent 不是因為模型爛才失敗，是因為到第四十輪時 context 裡大半是沒人會再看的工具輸出、真正重要的那一行三次壓縮前就被摘要掉了、而每次壓縮又把前綴快取一起丟掉。這一天把四件事分開量：壓縮（五層管線，便宜的先跑）、寫下來（檔案型記憶）、選出來（用到才讀）、隔離（交給 sub-agent）。
// SUB_EN: A long-running agent does not fail because the model is bad. It fails because by turn forty the window is mostly tool output nobody will read again, the one line that mattered was summarised away three compactions ago, and every compaction threw the prefix cache out with it. This day measures the four answers separately: compress (a five-layer pipeline, cheapest first), write (file-based memory), select (read it back on demand), and isolate (hand it to a sub-agent).
// FOLDER: day%2069%20-%20context%20engineering
// MEDIUM: https://medium.com/100-days-of-python
const VIEW = [9.8, 6.4];
function chip(t, cls){ return {t:t, cls:cls || ''}; }
const curV = () => (typeof varIx !== 'undefined' ? varIx : 0);

const isCJK = ch => { const c = ch.codePointAt(0);
  return (c >= 0x2e80 && c <= 0x9fff) || (c >= 0xff00 && c <= 0xff60) || (c >= 0x3000 && c <= 0x303f); };
function tw(str, fs){ let w = 0;
  for (const ch of String(str)) w += isCJK(ch) ? 1.0 : .55;
  return w * fs; }
function fitT(x, y, s, opt){
  opt = Object.assign({}, opt || {});
  const fs = opt.fs || .32, a = opt.anchor || 'middle', pad = .20;
  const room = a === 'start' ? VIEW[0] - pad - x
             : a === 'end'   ? x - pad
             : 2 * Math.min(x - pad, VIEW[0] - pad - x);
  const strs = (typeof s === 'string') ? [s] : [s.zh, s.en].filter(t => t != null);
  const w = Math.max.apply(null, strs.map(t => tw(t, fs)));
  if (w > room) opt.fs = fs * room / w;
  return S.t(x, y, s, opt);
}
function fitFs(lab, w, fs){
  const strs = (typeof lab === 'string') ? [lab] : [lab.zh, lab.en];
  const need = Math.max.apply(null, strs.map(t => tw(t, fs)));
  return need > w - .08 ? fs * (w - .08) / need : fs;
}
const box = (x, y, w, h, s, lab, fs) => S.r(x, y, w, h, s, lab, {fs:fitFs(lab, w, fs || h * .5)});
function caps(sh, o){
  if (o.cap) sh.push(fitT(4.9, 5.62, o.cap, {c:o.capc || COL.pale, fs:.30}));
  if (o.cap2) sh.push(fitT(4.9, 6.06, o.cap2, {c:COL.grey, fs:.26}));
  return sh;
}
const side = (sh, x, y0, lines, dy) => (lines || []).forEach((l, k) =>
  sh.push(fitT(x, y0 + k * (dy || .5), l[0], {anchor:'start', c:l[1] || COL.pale, fs:l[2] || .30})));
const fmtN = x => x == null ? 'nan' : String(Math.round(x * 1e4) / 1e4);
const PURPLE = '#b45cff';

function barRow(sh, x0, base, bw, gap, vals, sts, labs, maxh, top){
  const hi = top || Math.max.apply(null, vals.map(Math.abs));
  vals.forEach((v, i) => {
    const hgt = Math.max(.05, maxh * Math.abs(v) / hi), x = x0 + i * (bw + gap);
    sh.push(S.r(x, base - hgt, bw, hgt, sts[i] || 'ok', null));
    if (labs && labs[i] != null) sh.push(fitT(x + bw / 2, base - hgt - .20, labs[i], {c:COL.pale, fs:.24}));
  });
  return sh;
}
// a 0..1 x 0..1 plot box; data y grows upward, SVG y grows downward
function Panel(x0, y0, w, h){ this.x0 = x0; this.y0 = y0; this.w = w; this.h = h; }
Panel.prototype.px = function(p){
  return [this.x0 + this.w * p[0], this.y0 + this.h * (1 - p[1])];
};
Panel.prototype.frame = function(sh){
  sh.push(S.r(this.x0, this.y0, this.w, this.h, 'ghost', null));
  return sh;
};
function polyline(sh, panel, pts, st, w){
  for (let i = 1; i < pts.length; i++){
    const a = panel.px(pts[i - 1]), b = panel.px(pts[i]);
    sh.push(S.e(a[0], a[1], b[0], b[1], {s:st, arrow:false, w:w || .055}));
  }
  return sh;
}

/* ---- shared formatting for this day */
const R3 = x => Number(x).toFixed(3);
const PCT = x => Math.round(x * 100 - 1e-9) + '%';
const NUM = x => Number(x).toLocaleString('en-US');
function rowBars(sh, rows, o){
  const x0 = o.x0 || 3.30, w = o.w || 3.6, y0 = o.y0 || 1.60, dy = o.dy || 0.95;
  const top = o.top || Math.max.apply(null, rows.map(r => r.value));
  rows.forEach((r, i) => {
    const y = y0 + i * dy;
    sh.push(fitT(x0 - .15, y + .32, r.label, {anchor:'end', c:COL.tealL, fs:o.fs || .26}));
    const bw = Math.max(.10, w * r.value / top);
    sh.push(S.r(x0, y, bw, .58, r.sty || 'ok', null));
    sh.push(fitT(x0 + bw + .14, y + .32, r.right, {anchor:'start',
            c:r.sty === 'bad' ? COL.red : COL.tealL, fs:o.fs || .26}));
    if (r.far) sh.push(fitT(9.5, y + .32, r.far, {anchor:'end', c:COL.grey, fs:.25}));
  });
  return sh;
}
const CFG = {"turns": 60, "total": 57180, "window": 200000, "reserve": 13000, "trigger": 187000, "budget": 40000, "facts": 24};
const COMP = [{"part": "tool_result", "tokens": 38913, "share": 0.681}, {"part": "user", "tokens": 5693, "share": 0.1}, {"part": "assistant", "tokens": 5495, "share": 0.096}, {"part": "tool_call", "tokens": 3079, "share": 0.054}, {"part": "tools", "tokens": 2600, "share": 0.045}, {"part": "system", "tokens": 1400, "share": 0.024}];
const PIPE = [{"layer": "trim tool output", "ran": true, "before": 57180, "after": 45987, "saved": 11193}, {"layer": "time-depth snip", "ran": true, "before": 45987, "after": 32074, "saved": 13913}, {"layer": "micro-compact", "ran": false, "before": 32074, "after": 32074, "saved": 0}, {"layer": "context collapse", "ran": false, "before": 32074, "after": 32074, "saved": 0}, {"layer": "semantic auto-compact", "ran": false, "before": 32074, "after": 32074, "saved": 0}];
const CACHE = [{"name": "append only, never compact", "prefill": 57180, "peak": 57180, "final": 57180, "cache_breaks": 0}, {"name": "rewrite the prefix every turn", "prefill": 171201, "peak": 39997, "final": 32074, "cache_breaks": 2}, {"name": "compact once, then append", "prefill": 112214, "peak": 39997, "final": 35561, "cache_breaks": 2}];
const LOSS = [{"round": 1, "facts_left": 14, "share": 0.583, "tokens": 8254}, {"round": 2, "facts_left": 10, "share": 0.417, "tokens": 4340}, {"round": 3, "facts_left": 8, "share": 0.333, "tokens": 4060}, {"round": 4, "facts_left": 4, "share": 0.167, "tokens": 4060}, {"round": 5, "facts_left": 2, "share": 0.083, "tokens": 4060}];
const AWARE = [{"round": 1, "facts_left": 24, "share": 1.0, "tokens": 8254}, {"round": 2, "facts_left": 24, "share": 1.0, "tokens": 4340}, {"round": 3, "facts_left": 24, "share": 1.0, "tokens": 4060}, {"round": 4, "facts_left": 24, "share": 1.0, "tokens": 4060}, {"round": 5, "facts_left": 24, "share": 1.0, "tokens": 4060}];
const MEM = [{"strategy": "keep the whole transcript", "context": 57180, "answerable": 1.0, "reads": 0}, {"strategy": "compact it and hope", "context": 11488, "answerable": 0.458, "reads": 0}, {"strategy": "write to files, keep an index", "context": 11548, "answerable": 1.0, "reads": 24}];
const MEMINFO = {"before": 24, "after": 5, "bytes_in_context": 60, "read_tokens": 3744, "per_read": 156, "pointers": 24};
const SUB = {"tool_calls": 20, "inline_tokens": 11501, "subagent_tokens": 180, "ratio": 63.9, "parent_sees": "one summary", "what_is_lost": "anything the summary did not mention"};
const DILUTE = [{"window": 8000, "needle_share": 0.005, "competitors": 32, "odds_of_picking_it": 0.0303}, {"window": 32000, "needle_share": 0.00125, "competitors": 128, "odds_of_picking_it": 0.0078}, {"window": 128000, "needle_share": 0.000313, "competitors": 512, "odds_of_picking_it": 0.0019}, {"window": 512000, "needle_share": 7.8e-05, "competitors": 2048, "odds_of_picking_it": 0.0005}];
const BLAST = {"before": {"files": 24, "facts_per_file": 1.0}, "after": {"files": 5, "facts_per_file": 4.8, "worst_file": 5}, "concentration": 4.8};
const POISON = {"file": "rule.md", "facts_in_file": 5, "turns_that_read_it": 5, "share_of_turns": 0.083};

/* ===================================================== tab 1: where it goes */
const CODE_WHERE = [
  'def make_trace(seed=0, **kw):',
  '    for t in range(1, cfg[\'turns\'] + 1):',
  '        items.append({\'kind\': \'user\',      \'tokens\': rng.randint(30, 160)})',
  '        items.append({\'kind\': \'assistant\', \'tokens\': rng.randint(30, 160)})',
  '        for _ in range(rng.randint(0, 3)):',
  '            items.append({\'kind\': \'tool_call\',   \'tokens\': rng.randint(20, 60)})',
  '            items.append({\'kind\': \'tool_result\', \'tokens\': rng.randint(120, 900)})',
  '',
  '# the trigger is arithmetic, not a vibe:',
  '#   window - reserve = when the compactor has to fire'
];
function whereFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'window 裡裝的不是你的 prompt',
                          en:'the window is not full of your prompt'},
               {c:COL.tealL, fs:.31}));
  let x = .55; const w = 8.7;
  COMP.forEach(r => {
    const seg = w * r.share, hot = r.part === 'tool_result';
    sh.push(S.r(x, 2.05, Math.max(.05, seg), .80, hot ? 'hot' : 'idle', null));
    if (r.share > .04){
      sh.push(fitT(x + seg / 2, 2.45, PCT(r.share), {c:hot ? COL.orangeL : COL.tealL, fs:.26}));
      sh.push(fitT(x + seg / 2, 3.10, r.part, {c:COL.grey, fs:.23}));
      sh.push(fitT(x + seg / 2, 3.45, NUM(r.tokens), {c:COL.grey, fs:.21}));
    }
    x += seg;
  });
  sh.push(fitT(4.9, 1.70, NUM(CFG.total) + ' tokens / ' + CFG.turns + ' turns',
               {c:COL.tealL, fs:.27}));
  side(sh, .55, 4.25, [
    [{zh:'window ' + NUM(CFG.window) + '、保留 ' + NUM(CFG.reserve) + ' 給回覆與接下來幾個工具呼叫',
      en:'a ' + NUM(CFG.window) + '-token window, ' + NUM(CFG.reserve) + ' reserved for the reply and the next few tool calls'}, COL.grey, .26],
    [{zh:'⇒ 壓縮必須在 ' + NUM(CFG.trigger) + ' 就觸發，不是等到滿',
      en:'so the compactor fires at ' + NUM(CFG.trigger) + ', not when the window is full'}, COL.orangeL, .27]
  ], .55);
  F.push({shapes:caps(sh, {cap:{zh:'橘色那段是工具輸出', en:'the amber block is tool output'}}),
          line:6, view:VIEW,
          panels:[{lbl:'tool output', chips:[chip(PCT(COMP[0].share), 'hot')]},
                  {lbl:'system prompt', chips:[chip(PCT(COMP[5].share), 'dim')]},
                  {lbl:'total', chips:[chip(NUM(CFG.total), 'ok')]}],
          msg:{zh:'**' + PCT(COMP[0].share) + ' 的 window 是工具輸出**，而且幾乎不會再被讀第二次。而寫 prompt 的人幾乎所有力氣都花在上面的 system prompt，只佔 ' + PCT(COMP[5].share) + '。在動那段文字的一個字之前，先看清楚：把 window 塞滿的是「agent 自己做過的事的逐字稿」。而那個常被引用的觸發點就是這個算術——' + NUM(CFG.window) + ' 的 window 扣掉 ' + NUM(CFG.reserve) + ' 的保留，壓縮必須在 ' + NUM(CFG.trigger) + ' 觸發。',
               en:'**' + PCT(COMP[0].share) + ' of this window is tool output**, and almost none of it will be read again. The system prompt - the part prompt engineering rewrites all day - is ' + PCT(COMP[5].share) + '. Before editing a single word of it, notice what is actually filling the window: the transcript of what the agent already did. And the trigger people quote is just arithmetic - a ' + NUM(CFG.window) + '-token window minus a ' + NUM(CFG.reserve) + '-token reserve means compaction has to start at ' + NUM(CFG.trigger) + '.'}});
  return F.list;
}

/* ====================================================== tab 2: the pipeline */
const CODE_PIPE = [
  'def run_pipeline(items, turn, budget, layers=LAYERS, **kw):',
  '    """Cheapest first, and stop as soon as it fits."""',
  '    rows, cur = [], list(items)',
  '    for name, fn in layers:',
  '        before = total_tokens(cur)',
  '        if before <= budget:',
  '            rows.append({\'layer\': name, \'ran\': False})   # everything below',
  '            continue                                      # is now a no-op',
  '        cur, saved = fn(cur, turn, **kw)',
  '        rows.append({\'layer\': name, \'ran\': True, \'saved\': saved})',
  '    return cur, rows'
];
function pipeStage(upto){
  const sh = [];
  sh.push(fitT(4.9, .88, {zh:'便宜的先跑，一旦塞得下，後面全部 no-op',
                          en:'cheapest first, and once it fits the rest are no-ops'},
               {c:COL.tealL, fs:.29}));
  const base = 5.35, h = 3.5, w = 1.18;
  const cols = [{t:CFG.total, lab:{zh:'剛進來', en:'as it arrives'}, sty:'ok', note:null}]
    .concat(PIPE.map(r => ({t:r.after, lab:r.layer.replace('semantic auto-compact', 'auto-compact'), sty:r.ran ? 'hot' : 'idle',
                            note:r.ran ? '-' + NUM(r.saved) : 'no-op'})));
  cols.forEach((c, i) => {
    if (i > upto) return;
    const x = .55 + i * (w + .35), hh = h * c.t / CFG.total;
    sh.push(S.r(x, base - hh, w, hh, c.sty, null));
    sh.push(fitT(x + w / 2, base - hh - .22, NUM(c.t),
                 {c:c.sty === 'hot' ? COL.orangeL : COL.tealL, fs:.23}));
    sh.push(fitT(x + w / 2, base + .26, c.lab, {c:COL.grey, fs:.21}));
    if (c.note) sh.push(fitT(x + w / 2, base + .58, c.note,
                             {c:c.sty === 'hot' ? COL.orangeL : COL.grey, fs:.21}));
  });
  const by = base - h * CFG.budget / CFG.total;
  sh.push(S.e(.45, by, 9.45, by, {s:'act', arrow:false, w:.04, dash:'.14 .10'}));
  sh.push(fitT(9.45, by - .24, 'budget ' + NUM(CFG.budget), {anchor:'end', c:COL.purpleL, fs:.24}));
  return sh;
}
function pipeFrames(){
  const F = new Frames();
  [1, 2, 5].forEach((u, i) => {
    F.push({shapes:caps(pipeStage(u), {cap:{zh:'橘色＝這一層真的跑了', en:'amber = this layer actually ran'}}),
            line:[8, 8, 5][i], view:VIEW,
            panels:[{lbl:'ran', chips:[chip(String(PIPE.filter(r => r.ran).length), 'hot')]},
                    {lbl:'no-op', chips:[chip(String(PIPE.filter(r => !r.ran).length), 'dim')]},
                    {lbl:'final', chips:[chip(NUM(PIPE[4].after), 'ok')]}],
            msg:[
              {zh:'第一層只做一件事：**把每個工具輸出截到上限**。不呼叫模型、不問任何人什麼重要，省下 ' + NUM(PIPE[0].saved) + ' 個 token。',
               en:'The first layer does one thing: **cap every tool result**. No model call, nobody asked what matters, ' + NUM(PIPE[0].saved) + ' tokens gone.'},
              {zh:'第二層是**時間深度**：越舊的工具輸出砍越兇，因為幾乎沒人會回頭看。再省 ' + NUM(PIPE[1].saved) + '，到這裡已經塞得下了。',
               en:'The second is **time depth**: the older a tool result, the harder it is squeezed, because almost nothing reads it again. Another ' + NUM(PIPE[1].saved) + ' tokens, and now it fits.'},
              {zh:'**後面三層全部 no-op。**這不是巧合，這就是設計：層按「多貴」排序，一旦塞得下，下面每一層都是你沒打的模型呼叫、沒丟掉的快取。只有最後一層會摘要，也只有它會悄悄弄丟東西——**讓摘要誠實最便宜的方法，是讓它根本不必跑**。第三層 micro-compact 值得單獨一句：它不是摘要，是**替前綴快取做碎片整理**，就地清掉舊工具輸出的內容、不呼叫模型，在這個模組裡它一樣會讓被改到的那一項之後的快取失效，真實 harness 多的是一條 cache-edit 路徑讓供應商保住其餘部分。',
               en:'**The last three layers are no-ops.** Not an accident - that is the design: the layers are sorted by what they cost, and the moment it fits, each one below is a model call you did not make and a cache you did not throw away. Only the last layer summarises, and only it can quietly lose something - **the cheapest way to keep a summary honest is to never need one**. Layer three deserves its own line: micro-compact is not a summary, it is **defragmentation for the prefix cache** - it clears old tool bodies in place, with no model call, in this module it still breaks the cache at the item it touched; what a real harness adds is a cache-edit path so the provider keeps the rest.'}
            ][i]});
  });
  return F.list;
}

/* ======================================================== tab 3: the cache */
const CODE_CACHE = [
  'def prefill_cost(prev_items, items, cached=True):',
  '    """A provider caches a *prefix*: the longest run of items identical',
  '    to last time, from the beginning."""',
  '    shared = 0',
  '    for a, b in zip(prev_items, items):',
  '        if a[\'kind\'] == b[\'kind\'] and a[\'tokens\'] == b[\'tokens\'] \\',
  '                and a[\'text\'] == b[\'text\']:',
  '            shared += a[\'tokens\']',
  '        else:',
  '            break                       # everything after an edit is new again',
  '    return total_tokens(items) - shared'
];
function cacheFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'壓縮要付兩次錢：token 一次，prefill 一次',
                          en:'compaction is paid for twice: in tokens, and in prefill'},
               {c:COL.tealL, fs:.29}));
  const top = Math.max.apply(null, CACHE.map(r => r.prefill));
  CACHE.forEach((r, i) => {
    const y = 1.55 + i * 1.35;
    sh.push(fitT(3.35, y + .28, r.name, {anchor:'end', c:COL.tealL, fs:.25}));
    const wp = 4.3 * r.prefill / top;
    sh.push(S.r(3.50, y, wp, .34, i === 1 ? 'bad' : 'hot', null));
    sh.push(fitT(3.62 + wp, y + .17, NUM(r.prefill) + ' prefill',
                 {anchor:'start', c:i === 1 ? COL.red : COL.orangeL, fs:.24}));
    const wk = 4.3 * r.peak / top;
    sh.push(S.r(3.50, y + .42, wk, .34, 'ok', null));
    sh.push(fitT(3.62 + wk, y + .59, NUM(r.peak) + ' peak window',
                 {anchor:'start', c:COL.tealL, fs:.24}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'橘／紅＝整段 session 供應商真的要讀的 token，藍＝window 的最高點',
                                en:'amber = tokens the provider re-reads over the session, teal = the peak window'}}),
          line:9, view:VIEW,
          panels:[{lbl:'append only', chips:[chip(NUM(CACHE[0].prefill), 'ok')]},
                  {lbl:'rewrite every turn', chips:[chip(NUM(CACHE[1].prefill), 'bad')]},
                  {lbl:'compact once', chips:[chip(NUM(CACHE[2].prefill), 'hot')]}],
          msg:{zh:'一直 append 不壓縮：整段 session 只花 ' + NUM(CACHE[0].prefill) + ' 的 prefill（每個 token 只被讀一次，因為前綴全中），代價是 window 最後漲到 ' + NUM(CACHE[0].peak) + '。壓縮把 window 壓在 ' + NUM(CACHE[1].peak) + '，但 prefill 變成 ' + NUM(CACHE[1].prefill) + '——**因為動到前面就讓後面的快取全失效**（Day 57 蓋的就是這個快取，Day 64 算的就是這筆 prefill）。中間那條是實務解：**只有真的超出預算才壓一次，然後回去 append**——同樣的 peak，prefill 少 ' + PCT(1 - CACHE[2].prefill / CACHE[1].prefill) + '。',
               en:'Appending and never compacting costs ' + NUM(CACHE[0].prefill) + ' prefill tokens for the whole session - every token read exactly once, because the cached prefix covers everything before it - and the price is a window that ends at ' + NUM(CACHE[0].peak) + '. Compacting caps the window at ' + NUM(CACHE[1].peak) + ' and triples the prefill to ' + NUM(CACHE[1].prefill) + ', **because every edit to the front invalidates the cache behind it** (Day 57 built that cache, Day 64 priced the prefill). The middle row is the practical answer: **compact only when the budget is actually breached, then go back to appending** - same peak, ' + PCT(1 - CACHE[2].prefill / CACHE[1].prefill) + ' less prefill.'}});
  return F.list;
}

/* ========================================================= tab 4: the loss */
const CODE_LOSS = [
  'def auto_compact(items, turn, keep_turns=8, ratio=0.08, keep_prob=0.55,',
  '                 type_aware=False, **kw):',
  '    kept_facts = []',
  '    for i in old:',
  '        for fid in i[\'facts\']:',
  '            # a summary of a summary is summarised again: every round',
  '            # each fact gets another chance to fall out',
  '            if type_aware or rng.random() < keep_prob:',
  '                kept_facts.append(fid)',
  '    summary = {\'kind\': \'summary\', \'tokens\': max(60, old_tokens * ratio),',
  '               \'facts\': kept_facts}'
];
function lossFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'token 數每一輪都變好看，答得出來的事不是',
                          en:'the token count improves every round; the answers do not'},
               {c:COL.tealL, fs:.29}));
  const x0 = 1.65, y0 = 1.50, w = 6.2, h = 3.2;
  sh.push(S.r(x0, y0, w, h, 'ghost', null));
  [[AWARE, 'ok', {zh:'有告訴它哪幾行是規則', en:'told which lines are rules'}],
   [LOSS, 'bad', {zh:'一般的摘要', en:'a generic summary'}]].forEach(spec => {
    const rows = spec[0];
    rows.forEach((r, i) => {
      const px = x0 + w * i / (rows.length - 1), py = y0 + h * (1 - r.share);
      if (i) sh.push(S.e(x0 + w * (i - 1) / (rows.length - 1),
                         y0 + h * (1 - rows[i - 1].share), px, py,
                         {s:spec[1], arrow:false, w:.06}));
      sh.push(S.c(px, py, .085, spec[1], null));
    });
    sh.push(fitT(x0 + .15, y0 + h * (1 - rows[0].share) - .28, spec[2],
                 {anchor:'start', c:spec[1] === 'ok' ? COL.tealL : COL.red, fs:.25}));
  });
  LOSS.forEach((r, i) => {
    const px = x0 + w * i / (LOSS.length - 1);
    sh.push(fitT(px, y0 + h + .30, 'round ' + r.round, {c:COL.grey, fs:.23}));
    sh.push(fitT(px, y0 + h + .62, NUM(r.tokens) + ' tok', {c:COL.grey, fs:.21}));
  });
  F.push({shapes:caps(sh, {cap:{zh:CFG.facts + ' 個之後真的會再用到的事實',
                                en:CFG.facts + ' planted facts, each one needed again later'}}),
          line:7, view:VIEW,
          panels:[{lbl:'after 1', chips:[chip(PCT(LOSS[0].share), 'bad')]},
                  {lbl:'after 5', chips:[chip(PCT(LOSS[4].share), 'bad')]},
                  {lbl:'type-aware', chips:[chip(PCT(AWARE[4].share), 'ok')]}],
          msg:{zh:'左邊那條是「幫我摘要前面的對話」對 ' + CFG.facts + ' 個之後真的會用到的事實做的事：一輪之後剩 ' + PCT(LOSS[0].share) + '，五輪之後剩 ' + PCT(LOSS[4].share) + '。**沒有任何錯誤**，摘要讀起來還很漂亮——它只是不再包含客戶同意的那個 timeout。右邊那條只改了一件事：告訴摘要器「哪幾行是決定、規則、數字，那些不是拿來壓的散文」。**type-aware 不是更好的模型，是一個 schema**，而它就是 ' + PCT(LOSS[4].share) + ' 與 ' + PCT(AWARE[4].share) + ' 的差別。（這裡的摘要器是「每個事實每輪有固定存活機率」的擲硬幣，右邊那條 100% 是由構造保證的——被量到的是**形狀**：損失會複利，因為第二輪摘要的是第一輪的摘要。）',
               en:'The left line is what a generic "summarise the conversation so far" does to ' + CFG.facts + ' facts that later turns genuinely need: ' + PCT(LOSS[0].share) + ' after one round, ' + PCT(LOSS[4].share) + ' after five. **Nothing errors.** The summary still reads beautifully - it just no longer contains the timeout the customer agreed to. The right line changes one thing: the summariser is told which lines are decisions, rules and numbers, and that those are not prose to be compressed. **Type-aware compaction is not a better model, it is a schema**, and it is the difference between ' + PCT(LOSS[4].share) + ' and ' + PCT(AWARE[4].share) + '. (The summariser here is a coin flip with a fixed survival chance per fact per round and the right-hand line is 100% by construction - what is measured is the **shape**: loss compounds, because round two summarises round one\'s summary.)'}});
  return F.list;
}

/* ======================================================== tab 5: write it */
const CODE_WRITE = [
  'class FileMemory:',
  '    def extract(self, items):',
  '        """pull a durable fact out of the conversation"""',
  '        for i in items:',
  '            for fid in i[\'facts\']:',
  '                self.files.setdefault(\'fact-%02d\' % fid, {...})',
  '',
  '    def consolidate(self, facts):',
  '        """merge what is really the same fact, drop what is now wrong,',
  '        and leave a pointer where something was evicted"""',
  '        for kind, ids in by_kind.items():',
  '            merged[\'%s.md\' % kind] = {\'ids\': set(ids)}',
  '',
  '    def read(self, fact_id):          # only when a turn actually needs it',
  '        self.reads += 1'
];
function writeFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'context 是工作集，不是 log',
                          en:'the context is a working set, not a log'},
               {c:COL.tealL, fs:.31}));
  const top = Math.max.apply(null, MEM.map(r => r.context));
  rowBars(sh, MEM.map((r, i) => ({label:r.strategy, value:r.context,
          right:NUM(r.context) + ' tokens',
          far:'answers ' + PCT(r.answerable) + (r.reads ? '  ·  ' + r.reads + ' reads' : ''),
          sty:i === 2 ? 'ok' : (i === 1 ? 'bad' : 'idle')})),
          {y0:1.80, dy:1.20, x0:3.55, w:2.6, top:top, fs:.25});
  side(sh, .45, 5.15, [
    [{zh:'extraction 把逐字稿變成 ' + MEMINFO.before + ' 個小檔，consolidation 併成 ' + MEMINFO.after + ' 個',
      en:'extraction made ' + MEMINFO.before + ' little files, consolidation merged them into ' + MEMINFO.after}, COL.grey, .25],
    [{zh:'context 裡只留 ' + MEMINFO.bytes_in_context + ' 個 token 的索引，讀回來一次約 ' + MEMINFO.per_read + ' 個 token',
      en:'the index in context is ' + MEMINFO.bytes_in_context + ' tokens; reading one back costs about ' + MEMINFO.per_read}, COL.tealL, .25]
  ], .50);
  F.push({shapes:caps(sh, {cap:{zh:'同一段 session，三種拿法', en:'the same session, three ways of carrying it'}}),
          line:7, view:VIEW,
          panels:[{lbl:'transcript', chips:[chip(PCT(MEM[0].answerable), 'dim')]},
                  {lbl:'compacted', chips:[chip(PCT(MEM[1].answerable), 'bad')]},
                  {lbl:'files + index', chips:[chip(PCT(MEM[2].answerable), 'ok')]}],
          msg:{zh:'中間那條是大部分 agent 在做的事：壓縮之後帶 ' + NUM(MEM[1].context) + ' 個 token，答得出 ' + PCT(MEM[1].answerable) + '。最後一條帶 ' + NUM(MEM[2].context) + '（幾乎一樣多），卻答得出 ' + PCT(MEM[2].answerable) + '——因為沒有東西被弄丟，只是**被搬走了**。第二個階段才是大家會跳過的：extraction 把逐字稿變成 ' + MEMINFO.before + ' 個小檔，**consolidation 把它們併成 ' + MEMINFO.after + ' 個、並留下 ' + MEMINFO.pointers + ' 個指標**，索引才不會無限長大。這就是 MEMORY.md 模式：**索引在 context、內容在磁碟、搬走的地方留一個指標**——後面的 turn 才分得出「我們沒知道過」跟「我們把它搬走了」。',
               en:'The middle bar is what most agents do: after compaction it carries ' + NUM(MEM[1].context) + ' tokens and can answer ' + PCT(MEM[1].answerable) + '. The last one carries ' + NUM(MEM[2].context) + ' - essentially the same - and answers ' + PCT(MEM[2].answerable) + ', because nothing was lost, it was **moved**. The second phase is the one people skip: extraction turned the transcript into ' + MEMINFO.before + ' little files and **consolidation merged them into ' + MEMINFO.after + ', leaving ' + MEMINFO.pointers + ' pointers behind**, which is what stops the index growing without limit. That is the whole MEMORY.md pattern: **an index in the context, the content on disk, and a pointer wherever something was evicted** - so a later turn can tell "we never knew" from "we moved it".'}});
  return F.list;
}

/* ====================================================== tab 6: isolate */
const CODE_SUB = [
  'def subagent_study(world, calls=20, out_tokens=(200, 900), summary=180):',
  '    """The same work, done inline or handed to a sub-agent."""',
  '    outs = [rng.randint(*out_tokens) for _ in range(calls)]',
  '    inline = sum(outs) + 40 * calls      # every tool result, for ever',
  '    return {\'inline_tokens\': inline,',
  '            \'subagent_tokens\': summary,  # only the summary comes back',
  '            \'what_is_lost\': \'anything the summary did not mention\'}'
];
function subFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'把父層本來就不需要看的東西隔離出去',
                          en:'isolate what the parent never needed to see'},
               {c:COL.tealL, fs:.30}));
  sh.push(S.r(.70, 2.00, 3.70, 1.35, 'bad', null));
  sh.push(fitT(2.55, 2.42, {zh:'直接做', en:'done inline'}, {c:COL.red, fs:.27}));
  sh.push(fitT(2.55, 2.85, NUM(SUB.inline_tokens) + ' tokens', {c:COL.red, fs:.32}));
  sh.push(fitT(2.55, 3.18, SUB.tool_calls + ' tool results, for ever', {c:COL.grey, fs:.22}));
  sh.push(S.e(4.55, 2.68, 5.30, 2.68, {s:'soft', arrow:true, w:.05}));
  sh.push(S.r(5.45, 2.00, 3.70, 1.35, 'ok', null));
  sh.push(fitT(7.30, 2.42, {zh:'交給 sub-agent', en:'done by a sub-agent'}, {c:COL.tealL, fs:.27}));
  sh.push(fitT(7.30, 2.85, SUB.subagent_tokens + ' tokens', {c:COL.tealL, fs:.32}));
  sh.push(fitT(7.30, 3.18, {zh:'只有一份摘要回來', en:'one summary comes back'}, {c:COL.grey, fs:.22}));
  sh.push(fitT(4.9, 3.95, SUB.ratio + 'x', {c:COL.tealL, fs:.40}));
  F.push({shapes:caps(sh, {cap:{zh:'父層從頭到尾沒看到任何一筆工具輸出',
                                en:'the parent never saw a single tool result'}}),
          line:3, view:VIEW,
          panels:[{lbl:'inline', chips:[chip(NUM(SUB.inline_tokens), 'bad')]},
                  {lbl:'sub-agent', chips:[chip(String(SUB.subagent_tokens), 'ok')]}],
          msg:{zh:'一個有 ' + SUB.tool_calls + ' 次工具呼叫的子任務：直接做會在父層 context 裡永久留下 ' + NUM(SUB.inline_tokens) + ' 個 token；交給 sub-agent 只回來你指定大小的 ' + SUB.subagent_tokens + ' 個。' + SUB.ratio + ' 倍，而且**這是這一頁上唯一一個「從父層的角度沒有損失」的手法——因為父層本來就沒有過那些東西**。代價是 sub-agent 沒辦法回頭問父層問題，風險則是摘要漏掉父層真正需要的那一句（跟上一個分頁同一個風險，只是裝在小一點的盒子裡）。',
               en:'A sub-task with ' + SUB.tool_calls + ' tool calls: done inline it leaves ' + NUM(SUB.inline_tokens) + ' tokens in the parent context for ever; handed to a sub-agent, ' + SUB.subagent_tokens + ' come back - the size of summary you asked for. ' + SUB.ratio + 'x - and **this is the one technique on this page that loses nothing from the parent\'s point of view, because the parent never had it**. What it costs is that the child cannot ask the parent a question, and what it risks is the summary leaving out the thing the parent needed: the previous tab\'s risk, in a smaller box.'}});
  return F.list;
}

/* ===================================================== tab 7: dilution */
const CODE_DIL = [
  'def dilution(world, needle_tokens=40, windows=(8_000, 32_000, 128_000, 512_000),',
  '             distractor_rate=0.004):',
  '    """A bigger window does not truncate - it dilutes.',
  '',
  '    The proxy is deliberately simple and deliberately honest: how many',
  '    *other* passages in the window look similar enough to compete with',
  '    the one that matters."""',
  '    for w in windows:',
  '        competitors = max(0, int(w * distractor_rate))',
  '        rows.append({\'window\': w, \'competitors\': competitors,',
  '                     \'odds_of_picking_it\': 1 / (1 + competitors)})'
];
function dilFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'更大的 window 不會修好這件事，只是換一種壞法',
                          en:'a bigger window does not fix this, it changes the failure'},
               {c:COL.tealL, fs:.29}));
  const top = DILUTE[DILUTE.length - 1].competitors;
  DILUTE.forEach((r, i) => {
    const y = 1.70 + i * 1.00;
    sh.push(fitT(2.60, y + .30, NUM(r.window) + ' window', {anchor:'end', c:COL.tealL, fs:.26}));
    const w = Math.max(.08, 4.3 * r.competitors / top);
    sh.push(S.r(2.75, y, w, .58, i === 0 ? 'ok' : 'bad', null));
    sh.push(fitT(2.87 + w, y + .30, r.competitors + ' competitors',
                 {anchor:'start', c:COL.grey, fs:.25}));
    sh.push(fitT(9.55, y + .30, 'needle is ' + (100 * r.needle_share).toFixed(3) + '%',
                 {anchor:'end', c:COL.grey, fs:.24}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'這張是算術不是實驗：假設「看起來相關的東西」密度固定',
                                en:'arithmetic, not an experiment: it assumes a fixed density of things that look relevant'}}),
          line:8, view:VIEW,
          panels:[{lbl:'8k', chips:[chip(String(DILUTE[0].competitors), 'ok')]},
                  {lbl:'512k', chips:[chip(String(DILUTE[3].competitors), 'bad')]}],
          msg:{zh:'這張表是**算術不是實驗**，前提是「長 agent 逐字稿裡看起來相關的東西密度固定」——而那正是長逐字稿的樣子。重點在形狀：window 變大，那根針不會被截掉，它是**被稀釋**：8k 的時候有 ' + DILUTE[0].competitors + ' 個東西在跟它競爭，512k 的時候是 ' + DILUTE[3].competitors + ' 個。失敗的樣子從「被切掉了」變成「它就在裡面，但模型用錯了那一個」。**截斷很大聲，稀釋不會。**',
               en:'This table is **arithmetic, not an experiment**: it assumes a fixed density of things that look relevant, which is exactly what a long agent transcript is made of. The point is the shape: as the window grows the needle is never truncated, it is **diluted** - ' + DILUTE[0].competitors + ' things competing with it at 8k, ' + DILUTE[3].competitors + ' at 512k. The failure stops looking like "it was cut off" and starts looking like "it was in there and the model used the wrong one". **Truncation is loud. Dilution is not.**'}});
  return F.list;
}

/* =================================================== tab 8: attack surface */
const CODE_BLAST = [
  'def blast_radius(world, mem):',
  '    """Consolidation is good for the index and bad for the blast radius.',
  '',
  '    Before it, one fact lives in one file and a poisoned file is read',
  '    once.  After it, one file serves every fact of that kind - so a line',
  '    hidden in it gets a vote in every turn that reads any of them."""',
  '    before = {\'files\': len(world[\'facts\']), \'facts_per_file\': 1.0}',
  '    sizes = [len(f[\'ids\']) for f in mem.files.values()]',
  '    after = {\'files\': len(mem.files),',
  '             \'facts_per_file\': sum(sizes) / len(sizes),',
  '             \'worst_file\': max(sizes)}'
];
function blastFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'記憶是攻擊面，而整併會把它集中起來',
                          en:'memory is an attack surface, and consolidation concentrates it'},
               {c:COL.tealL, fs:.29}));
  const draw = (x, n, per, lab, sty) => {
    const cols = Math.min(n, 8);
    for (let i = 0; i < cols; i++){
      const w = .34 + .10 * (per - 1);
      sh.push(S.r(x + i * (w + .12), 2.30, w, .55 + .12 * (per - 1), sty, null));
    }
    sh.push(fitT(x + 1.75, 1.95, lab, {c:sty === 'bad' ? COL.red : COL.tealL, fs:.26}));
    sh.push(fitT(x + 1.75, 3.35, n + ' files · ' + per + ' facts each',
                 {c:COL.grey, fs:.24}));
  };
  draw(.70, BLAST.before.files, BLAST.before.facts_per_file,
       {zh:'整併之前', en:'before consolidation'}, 'ok');
  draw(5.45, BLAST.after.files, BLAST.after.facts_per_file,
       {zh:'整併之後', en:'after consolidation'}, 'bad');
  sh.push(fitT(4.9, 4.30, {zh:'一行被污染的字現在躺在一個有 ' + BLAST.after.worst_file + ' 個事實依賴它的檔案裡',
                           en:'one poisoned line now sits in a file that ' + BLAST.after.worst_file + ' facts depend on'},
               {c:COL.orangeL, fs:.27}));
  sh.push(fitT(4.9, 4.78, {zh:'爆炸半徑 ' + BLAST.concentration + ' 倍；這一段 session 裡 ' + PCT(POISON.share_of_turns) + ' 的 turn 會讀到它',
                           en:'blast radius ' + BLAST.concentration + 'x; ' + PCT(POISON.share_of_turns) + ' of the turns in this session read it'},
               {c:COL.grey, fs:.26}));
  F.push({shapes:caps(sh, {cap:{zh:'整併是對的事，而它同時把風險集中',
                                en:'consolidation is the right thing to do, and it concentrates the risk'}}),
          line:7, view:VIEW,
          panels:[{lbl:'files', chips:[chip(BLAST.before.files + ' → ' + BLAST.after.files, 'hot')]},
                  {lbl:'blast radius', chips:[chip(BLAST.concentration + 'x', 'bad')]}],
          msg:{zh:'整併把 ' + BLAST.before.files + ' 個檔併成 ' + BLAST.after.files + ' 個，是對的事——索引才不會爆炸。代價是**爆炸半徑乘以 ' + BLAST.concentration + '**：藏在 ' + POISON.file + ' 裡的一行字，現在每一個需要那一類事實的 turn 都會讀到（這裡是 ' + POISON.turns_that_read_it + ' 個 turn、' + PCT(POISON.share_of_turns) + ' 的 session）。而記憶檔不是模型會懷疑地讀的文件，**它是模型當成自己筆記的 context**。能寫記憶的人就能操縱之後每一個讀到它的 turn，而解法不是更聰明，是**來源**：這行字是誰寫的，他有沒有資格那樣說。',
               en:'Consolidation merges ' + BLAST.before.files + ' files into ' + BLAST.after.files + ', which is the right thing to do - otherwise the index explodes. The price is that it **multiplies the blast radius by ' + BLAST.concentration + '**: a line hidden in ' + POISON.file + ' is now read by every turn that needs any of that kind of fact (' + POISON.turns_that_read_it + ' turns here, ' + PCT(POISON.share_of_turns) + ' of the session). And a memory file is not a document the model reads sceptically - **it is context it treats as its own notes**. Anything that can write to memory can steer every later turn that reads it, and the fix is not cleverness, it is provenance: who wrote this line, and were they allowed to say that.'}});
  return F.list;
}

/* ================================================================ meta */
const DAY_META = {
  title: {zh:'Context engineering', en:'Context engineering'},
  sub: {zh:'寫下來、選出來、壓縮、隔離　·　右邊的程式碼就是 context.py／Context.ipynb 裡實際在跑的那一份',
        en:'write, select, compress, isolate  ·  the code on the right is what context.py / Context.ipynb actually runs'},
  tabs: [
    {id:'where', label:{zh:'window 裡是什麼', en:'where it goes'},
     stage:{zh:'塞滿 window 的是 agent 自己做過的事',
            en:'what fills the window is the transcript of what the agent did'},
     view:VIEW, code:CODE_WHERE, build:whereFrames,
     idea:{zh:CFG.turns + ' 輪、' + NUM(CFG.total) + ' 個 token，其中 **' + PCT(COMP[0].share) + ' 是工具輸出**、system prompt 只有 ' + PCT(COMP[5].share) + '。壓縮的觸發點是 window − 保留 ＝ ' + NUM(CFG.trigger) + '。',
           en:CFG.turns + ' turns, ' + NUM(CFG.total) + ' tokens, of which **' + PCT(COMP[0].share) + ' is tool output** and ' + PCT(COMP[5].share) + ' is the system prompt. The compaction trigger is window minus reserve: ' + NUM(CFG.trigger) + '.'},
     legend:[['#ff9736', {zh:'工具輸出', en:'tool output'}],
             ['#0a6b74', {zh:'其他全部', en:'everything else'}]]},
    {id:'pipe', label:{zh:'五層管線', en:'the five layers'},
     stage:{zh:'便宜的先跑，塞得下之後其餘全是 no-op',
            en:'cheapest first; once it fits, the rest are no-ops'},
     view:VIEW, code:CODE_PIPE, build:pipeFrames,
     idea:{zh:'兩層就把 ' + NUM(CFG.total) + ' 壓到 ' + NUM(PIPE[4].after) + '（省 ' + NUM(PIPE[0].saved) + ' ＋ ' + NUM(PIPE[1].saved) + '），**後三層完全沒跑**。只有最後一層會摘要，也只有它會弄丟東西。',
           en:'Two layers take ' + NUM(CFG.total) + ' down to ' + NUM(PIPE[4].after) + ' (' + NUM(PIPE[0].saved) + ' plus ' + NUM(PIPE[1].saved) + '), and **the last three never run**. Only the final layer summarises, and only it can lose something.'},
     legend:[['#ff9736', {zh:'真的跑了的層', en:'the layers that ran'}],
             ['#0a6b74', {zh:'no-op', en:'no-ops'}],
             ['#9d6bff', {zh:'預算', en:'the budget'}]]},
    {id:'cache', label:{zh:'前綴快取的帳', en:'the prefix-cache bill'},
     stage:{zh:'動到前面＝後面的快取全部作廢',
            en:'edit the front and everything behind it is new again'},
     view:VIEW, code:CODE_CACHE, build:cacheFrames,
     idea:{zh:'一直 append ' + NUM(CACHE[0].prefill) + ' prefill（但 window 漲到 ' + NUM(CACHE[0].peak) + '）；每輪重寫前綴 ' + NUM(CACHE[1].prefill) + '；**只在超預算時壓一次再 append ' + NUM(CACHE[2].prefill) + '**（少 ' + PCT(1 - CACHE[2].prefill / CACHE[1].prefill) + '）。',
           en:'Appending costs ' + NUM(CACHE[0].prefill) + ' prefill but the window reaches ' + NUM(CACHE[0].peak) + '; rewriting the prefix every turn costs ' + NUM(CACHE[1].prefill) + '; **compacting once and then appending costs ' + NUM(CACHE[2].prefill) + '** - ' + PCT(1 - CACHE[2].prefill / CACHE[1].prefill) + ' less.'},
     legend:[['#ff9736', {zh:'prefill token', en:'prefill tokens'}],
             ['#3fe0dd', {zh:'window 最高點', en:'the peak window'}]]},
    {id:'loss', label:{zh:'摘要弄丟什麼', en:'what a summary loses'},
     stage:{zh:'token 每輪都變好看，答得出來的事不是',
            en:'the token count improves; the answers do not'},
     view:VIEW, code:CODE_LOSS, build:lossFrames,
     idea:{zh:CFG.facts + ' 個之後要用到的事實：一般摘要一輪剩 ' + PCT(LOSS[0].share) + '、五輪剩 ' + PCT(LOSS[4].share) + '；告訴它哪幾行是規則就是 ' + PCT(AWARE[4].share) + '。**type-aware 不是更好的模型，是一個 schema。**',
           en:'Of ' + CFG.facts + ' facts needed later, a generic summary keeps ' + PCT(LOSS[0].share) + ' after one round and ' + PCT(LOSS[4].share) + ' after five; telling it which lines are rules keeps ' + PCT(AWARE[4].share) + '. **Type-aware compaction is not a better model, it is a schema.**'},
     legend:[['#ff5c5c', {zh:'一般摘要', en:'a generic summary'}],
             ['#3fe0dd', {zh:'有 schema 的摘要', en:'with a schema'}]]},
    {id:'write', label:{zh:'寫下來', en:'write it down'},
     stage:{zh:'索引在 context、內容在磁碟、要用才讀',
            en:'an index in the context, the content on disk, read on demand'},
     view:VIEW, code:CODE_WRITE, build:writeFrames,
     idea:{zh:'壓縮帶 ' + NUM(MEM[1].context) + ' 個 token 答 ' + PCT(MEM[1].answerable) + '；寫成檔案＋索引帶 ' + NUM(MEM[2].context) + ' 卻答 ' + PCT(MEM[2].answerable) + '。索引只佔 ' + MEMINFO.bytes_in_context + ' 個 token，讀回來一次約 ' + MEMINFO.per_read + '。',
           en:'Compaction carries ' + NUM(MEM[1].context) + ' tokens and answers ' + PCT(MEM[1].answerable) + '; files plus an index carry ' + NUM(MEM[2].context) + ' and answer ' + PCT(MEM[2].answerable) + '. The index is ' + MEMINFO.bytes_in_context + ' tokens and one read back costs about ' + MEMINFO.per_read + '.'},
     legend:[['#ff5c5c', {zh:'壓縮完就算了', en:'compact it and hope'}],
             ['#3fe0dd', {zh:'檔案＋索引', en:'files plus an index'}]]},
    {id:'sub', label:{zh:'隔離', en:'isolate'},
     stage:{zh:'父層看不到的東西，就不會佔父層的 context',
            en:'what the parent never sees cannot fill the parent\'s context'},
     view:VIEW, code:CODE_SUB, build:subFrames,
     idea:{zh:SUB.tool_calls + ' 次工具呼叫：直接做在父層留 ' + NUM(SUB.inline_tokens) + ' 個 token，交給 sub-agent 只回 ' + SUB.subagent_tokens + ' 個（' + SUB.ratio + ' 倍）。**唯一從父層角度沒有損失的手法。**',
           en:SUB.tool_calls + ' tool calls: inline they leave ' + NUM(SUB.inline_tokens) + ' tokens in the parent for ever; a sub-agent returns ' + SUB.subagent_tokens + ' (' + SUB.ratio + 'x). **The one technique that loses nothing from the parent\'s point of view.**'},
     legend:[['#ff5c5c', {zh:'直接做', en:'done inline'}],
             ['#3fe0dd', {zh:'交給 sub-agent', en:'handed to a sub-agent'}]]},
    {id:'dilute', label:{zh:'稀釋', en:'dilution'},
     stage:{zh:'window 變大，針不會被切掉，只是被稀釋',
            en:'a bigger window does not cut the needle, it dilutes it'},
     view:VIEW, code:CODE_DIL, build:dilFrames,
     idea:{zh:'8k 有 ' + DILUTE[0].competitors + ' 個東西在競爭，512k 有 ' + DILUTE[3].competitors + ' 個。**這是算術不是實驗**，重點是形狀：截斷很大聲，稀釋不會。',
           en:DILUTE[0].competitors + ' things compete with the needle at 8k, ' + DILUTE[3].competitors + ' at 512k. **This is arithmetic, not an experiment** - the point is the shape: truncation is loud, dilution is not.'},
     legend:[['#3fe0dd', {zh:'小 window', en:'a small window'}],
             ['#ff5c5c', {zh:'大 window', en:'a big one'}]]},
    {id:'blast', label:{zh:'記憶是攻擊面', en:'memory is a target'},
     stage:{zh:'整併對索引是好事，對爆炸半徑不是',
            en:'consolidation is good for the index and bad for the blast radius'},
     view:VIEW, code:CODE_BLAST, build:blastFrames,
     idea:{zh:BLAST.before.files + ' 個檔併成 ' + BLAST.after.files + ' 個，爆炸半徑 ' + BLAST.concentration + ' 倍；' + POISON.file + ' 裡的一行字會被 ' + PCT(POISON.share_of_turns) + ' 的 turn 讀到。解法是**來源**不是聰明。',
           en:BLAST.before.files + ' files become ' + BLAST.after.files + ' and the blast radius multiplies by ' + BLAST.concentration + '; a line in ' + POISON.file + ' is read by ' + PCT(POISON.share_of_turns) + ' of the turns. The fix is **provenance**, not cleverness.'},
     legend:[['#3fe0dd', {zh:'整併前', en:'before consolidation'}],
             ['#ff5c5c', {zh:'整併後', en:'after'}]]}
  ]
};

/* =========================================================================
   100 Days of Python - shared demo engine
   palette: teal/blue-green base, purple pointers, orange "current step"
   ========================================================================= */
const T = {
  title:{zh:DAY_META.title.zh, en:DAY_META.title.en},
  sub:{zh:DAY_META.sub.zh, en:DAY_META.sub.en},
  play:{zh:'▶ 播放', en:'▶ Play'}, pause:{zh:'❚❚ 暫停', en:'❚❚ Pause'},
  speed:{zh:'速度', en:'Speed'}, state:{zh:'演算法狀態', en:'Algorithm state'},
  code:{zh:'程式碼', en:'Code'}, idea:{zh:'重點', en:'The idea'}
};
let LANG = 'zh';
const tr = o => (o == null ? '' : (typeof o === 'string' ? o : (o[LANG] != null ? o[LANG] : o.en)));
const $ = id => document.getElementById(id);

function setLang(l){
  LANG = l;
  document.documentElement.lang = l === 'zh' ? 'zh-Hant' : 'en';
  $('btn-zh').classList.toggle('on', l === 'zh');
  $('btn-en').classList.toggle('on', l === 'en');
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const k = el.getAttribute('data-i18n');
    if (T[k]) el.textContent = tr(T[k]);
  });
  buildTabs(); render();
}

/* --------------------------------------------------------------- palette */
const STY = {
  idle :{fill:'#07293a', stroke:'#0a6b74', text:'#dff2f5', w:.045, glow:0},
  soft :{fill:'#052330', stroke:'#0a6b74', text:'#a8c8d0', w:.035, glow:0},
  hot  :{fill:'#3a2109', stroke:'#ff9736', text:'#ffbe6b', w:.075, glow:.65},
  act  :{fill:'#241542', stroke:'#9d6bff', text:'#c7a6ff', w:.070, glow:.55},
  ok   :{fill:'#08414a', stroke:'#3fe0dd', text:'#d9ffff', w:.070, glow:.5},
  done :{fill:'#062430', stroke:'#2f5661', text:'#7f9aa3', w:.035, glow:0},
  bad  :{fill:'#3a0d0d', stroke:'#ff5c5c', text:'#ff9a9a', w:.070, glow:.4},
  ghost:{fill:'none',    stroke:'#2f5661', text:'#7f9aa3', w:.035, glow:0, dash:'.12 .10'}
};
const COL = {teal:'#12b3b8', tealL:'#3fe0dd', purple:'#9d6bff', purpleL:'#c7a6ff',
             orange:'#ff9736', orangeL:'#ffbe6b', red:'#ff5c5c', grey:'#8fa3ac',
             pale:'#dff2f5', white:'#ffffff'};
const LEGEND = {
  hot:[COL.orange, {zh:'目前這一步', en:'current step'}],
  act:[COL.purple, {zh:'指標 / 走訪位置', en:'pointer / cursor'}],
  ok:[COL.tealL,  {zh:'完成 / 結果', en:'done / result'}],
  bad:[COL.red,   {zh:'失敗 / 要避開的寫法', en:'failure / the wrong way'}],
  done:['#2f5661', {zh:'已處理完', en:'already done'}],
  soft:['#0a6b74', {zh:'其他元素', en:'other items'}],
  idle:['#0a6b74', {zh:'尚未處理', en:'untouched'}],
  ghost:['#123f4d', {zh:'尚未處理', en:'not yet reached'}]
};
const leg = (...keys) => keys.map(k => LEGEND[k]);

/* ---------------------------------------------------------- frame buffer */
function Frames(){
  this.list = [];
  this.push = (o) => this.list.push({
    shapes:JSON.parse(JSON.stringify(o.shapes || [])),
    panels:JSON.parse(JSON.stringify(o.panels || [])),
    view:(o.view || null), line:(o.line == null ? 0 : o.line), msg:o.msg
  });
}
/* shape helpers - engines call these, the renderer just draws */
const S = {
  r:(x, y, w, h, s, lab, o) => Object.assign({t:'r', x:x, y:y, w:w, h:h, s:s || 'idle', lab:lab}, o || {}),
  c:(x, y, r, s, lab, o) => Object.assign({t:'c', x:x, y:y, r:r, s:s || 'idle', lab:lab}, o || {}),
  e:(x1, y1, x2, y2, o) => Object.assign({t:'e', x1:x1, y1:y1, x2:x2, y2:y2}, o || {}),
  t:(x, y, s, o) => Object.assign({t:'t', x:x, y:y, s:s}, o || {})
};
/* a labelled row of array cells; returns shapes */
function cellRow(vals, x0, y, w, h, opt){
  opt = opt || {};
  const out = [], st = opt.states || {};
  vals.forEach((v, i) => {
    out.push(S.r(x0 + i * w, y, w - (opt.gap == null ? .06 : opt.gap), h, st[i] || 'idle',
                 v == null ? '' : String(v), {fs:opt.fs || h * .52}));
    if (opt.index !== false)
      out.push(S.t(x0 + i * w + (w - .06) / 2, y + h + (opt.ilift || .34),
                   opt.labels ? opt.labels[i] : String(i),
                   {c:st[i] && st[i] !== 'idle' ? COL.orangeL : COL.grey, fs:opt.ifs || .30}));
  });
  if (opt.title) out.push(S.t(x0 - .22, y + h * .62, opt.title, {c:COL.tealL, fs:.32, anchor:'end'}));
  return out;
}
/* binary-tree layout from a heap-style array (index 0 = root, 2i+1 / 2i+2) */
function heapTreeShapes(arr, x0, y0, w, rowH, states, opt){
  opt = opt || {};
  const n = arr.length, out = [], R = opt.r || .34;
  const depth = i => Math.floor(Math.log2(i + 1));
  const maxD = n ? depth(n - 1) : 0;
  const px = i => {
    const d = depth(i), first = Math.pow(2, d) - 1, k = i - first;
    const slots = Math.pow(2, d), span = w;
    return x0 + span * (k + .5) / slots;
  };
  const py = i => y0 + depth(i) * rowH;
  for (let i = 1; i < n; i++){
    if (arr[i] == null) continue;
    const p = Math.floor((i - 1) / 2);
    out.push(S.e(px(p), py(p), px(i), py(i), {pad:R + .04,
      s:(states && (states[i] === 'hot' || states[i] === 'act')) ? states[i] : 'idle'}));
  }
  for (let i = 0; i < n; i++){
    if (arr[i] == null) continue;
    out.push(S.c(px(i), py(i), R, (states && states[i]) || 'idle', String(arr[i]), {fs:R * .95}));
    if (opt.showIndex)
      out.push(S.t(px(i), py(i) + R + .34, String(i), {c:COL.grey, fs:.26}));
  }
  return out;
}

/* -------------------------------------------------------------- renderer */
const svgNS = 'http://www.w3.org/2000/svg';
const mk = (tag, a) => { const e = document.createElementNS(svgNS, tag);
  for (const k in a) e.setAttribute(k, a[k]); return e; };
const clear = svg => { while (svg.firstChild) svg.removeChild(svg.firstChild); };

function defs(svg){
  const d = mk('defs', {});
  const f = mk('filter', {id:'glow', x:'-70%', y:'-70%', width:'240%', height:'240%'});
  f.appendChild(mk('feGaussianBlur', {stdDeviation:'.055', result:'b'}));
  const m = mk('feMerge', {});
  m.appendChild(mk('feMergeNode', {in:'b'}));
  m.appendChild(mk('feMergeNode', {in:'SourceGraphic'}));
  f.appendChild(m); d.appendChild(f);
  Object.keys(STY).forEach(k => {
    const mk2 = mk('marker', {id:'ar-' + k, viewBox:'0 0 10 10', refX:'8.5', refY:'5',
      markerWidth:'5.2', markerHeight:'5.2', orient:'auto-start-reverse'});
    mk2.appendChild(mk('path', {d:'M 0 1 L 9 5 L 0 9 z', fill:STY[k].stroke}));
    d.appendChild(mk2);
  });
  svg.appendChild(d);
}

function drawShape(svg, sh){
  const st = STY[sh.s || 'idle'];
  if (sh.t === 'e'){
    let {x1, y1, x2, y2} = sh;
    if (sh.pad){
      const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1;
      x1 += dx / L * sh.pad; y1 += dy / L * sh.pad;
      x2 -= dx / L * sh.pad; y2 -= dy / L * sh.pad;
    }
    const a = {x1:x1.toFixed(3), y1:y1.toFixed(3), x2:x2.toFixed(3), y2:y2.toFixed(3),
      stroke:st.stroke, 'stroke-width':(sh.w || st.w || .05), 'stroke-linecap':'round',
      opacity:(sh.o == null ? (sh.s && sh.s !== 'idle' ? 1 : .75) : sh.o)};
    if (sh.dash || st.dash) a['stroke-dasharray'] = sh.dash || st.dash;
    if (sh.arrow !== false) a['marker-end'] = 'url(#ar-' + (sh.s || 'idle') + ')';
    svg.appendChild(mk('line', a));
    if (sh.lab != null)
      svg.appendChild(txt((x1 + x2) / 2 + (sh.lx || 0), (y1 + y2) / 2 + (sh.ly || -.16),
        tr(sh.lab), st.stroke, sh.fs || .30, 'middle'));
    return;
  }
  if (sh.t === 't'){
    svg.appendChild(txt(sh.x, sh.y, tr(sh.s), sh.c || COL.pale, sh.fs || .32,
      sh.anchor || 'middle', sh.o));
    return;
  }
  let node;
  if (sh.t === 'c'){
    node = mk('circle', {cx:sh.x.toFixed(3), cy:sh.y.toFixed(3), r:sh.r.toFixed(3),
      fill:st.fill, stroke:st.stroke, 'stroke-width':st.w});
  } else {
    node = mk('rect', {x:sh.x.toFixed(3), y:sh.y.toFixed(3), width:sh.w.toFixed(3),
      height:sh.h.toFixed(3), rx:(sh.rx == null ? .09 : sh.rx), fill:st.fill,
      stroke:st.stroke, 'stroke-width':st.w});
  }
  if (st.dash || sh.dash) node.setAttribute('stroke-dasharray', sh.dash || st.dash);
  if (st.glow) node.setAttribute('filter', 'url(#glow)');
  if (sh.o != null) node.setAttribute('opacity', sh.o);
  svg.appendChild(node);
  const cx = sh.t === 'c' ? sh.x : sh.x + sh.w / 2;
  const cy = sh.t === 'c' ? sh.y : sh.y + sh.h / 2;
  if (sh.lab != null && sh.lab !== '')
    svg.appendChild(txt(cx + (sh.dx || 0), cy + (sh.fs || .40) * .35, tr(sh.lab), st.text,
      sh.fs || .40, 'middle'));
  if (sh.sub != null)
    svg.appendChild(txt(cx, cy + (sh.t === 'c' ? sh.r : sh.h) + .34, tr(sh.sub),
      sh.subc || COL.grey, sh.subfs || .28, 'middle'));
  if (sh.top != null)
    svg.appendChild(txt(cx, cy - (sh.t === 'c' ? sh.r : sh.h / 2) - .22, tr(sh.top),
      sh.topc || COL.purpleL, sh.topfs || .28, 'middle'));
}
function txt(x, y, s, c, fs, anchor, o){
  const t = mk('text', {x:(+x).toFixed(3), y:(+y).toFixed(3), 'text-anchor':anchor || 'middle',
    fill:c, 'font-size':(+fs).toFixed(3)});
  if (o != null) t.setAttribute('opacity', o);
  t.textContent = s;
  return t;
}

function renderStage(frame){
  const svg = $('stage');
  clear(svg); defs(svg);
  const v = frame.view || curTab().view || [10, 6.4];
  svg.setAttribute('viewBox', '0 0 ' + v[0] + ' ' + v[1]);
  (frame.shapes || []).forEach(sh => drawShape(svg, sh));
}

function drawPanels(frame){
  const box = $('panels'); box.innerHTML = '';
  (frame.panels || []).forEach(p => {
    const d = document.createElement('div'); d.className = 'panel';
    const l = document.createElement('div'); l.className = 'lbl'; l.textContent = tr(p.lbl);
    const c = document.createElement('div'); c.className = 'chips';
    (p.chips.length ? p.chips : [{t:'—', cls:'empty'}]).forEach(ch => {
      const s = document.createElement('span');
      s.className = 'chip ' + (ch.cls || ''); s.textContent = ch.t; c.appendChild(s);
    });
    d.appendChild(l); d.appendChild(c); box.appendChild(d);
  });
}
function drawCode(frame){
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  $('code').innerHTML = curTab().code.map((ln, i) => {
    const h = esc(ln).replace(/(#.*)$/, '<span class="cm">$1</span>');
    return '<span class="ln' + (i === frame.line ? ' on' : '') + '">' + (h || ' ') + '</span>';
  }).join('');
}
function drawLegend(){
  const keys = curTab().legend || ['hot', 'act', 'ok', 'idle'];
  $('legend').innerHTML = keys.map(k => {
    const [c, txt] = Array.isArray(k) ? k : LEGEND[k];
    return '<span><i style="background:' + c + '"></i>' + tr(txt) + '</span>';
  }).join('');
}

let tabIx = 0, varIx = 0, frames = [], cur = 0, timer = null;
const TABS = DAY_META.tabs;
const curTab = () => TABS[tabIx];

function render(){
  if (!frames.length) return;
  cur = Math.max(0, Math.min(cur, frames.length - 1));
  const f = frames[cur];
  $('stage-title').textContent = tr(curTab().stage);
  renderStage(f); drawPanels(f); drawCode(f); drawLegend();
  $('narr').innerHTML = tr(f.msg);
  $('idea').innerHTML = tr(curTab().idea);
  $('stepno').textContent = (cur + 1) + ' / ' + frames.length;
  $('prev').disabled = cur === 0;
  $('next').disabled = cur === frames.length - 1;
}
function buildTabs(){
  $('tabs').innerHTML = '';
  TABS.forEach((t, i) => {
    const b = document.createElement('button');
    b.textContent = tr(t.label);
    if (i === tabIx) b.classList.add('on');
    b.onclick = () => { tabIx = i; varIx = 0; load(); };
    $('tabs').appendChild(b);
  });
  const ex = $('extra'); ex.innerHTML = '';
  const vs = curTab().variants;
  if (vs) vs.forEach((v, i) => {
    const b = document.createElement('button');
    b.textContent = tr(v);
    if (i === varIx) b.classList.add('on');
    b.onclick = () => { varIx = i; load(); };
    ex.appendChild(b);
  });
}
function load(){
  stop();
  frames = curTab().build(varIx) || [];
  cur = 0; buildTabs(); render();
}
function step(d){ stop(); cur += d; render(); }
function reset(){ stop(); cur = 0; render(); }
function stop(){ if (timer){ clearInterval(timer); timer = null; $('play').textContent = tr(T.play); } }
function togglePlay(){
  if (timer){ stop(); return; }
  if (cur >= frames.length - 1) cur = 0;
  $('play').textContent = tr(T.pause);
  timer = setInterval(() => {
    if (cur >= frames.length - 1){ stop(); return; }
    cur++; render();
  }, Number($('speed').value));
}
$('speed').addEventListener('input', () => { if (timer){ stop(); togglePlay(); } });
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight'){ step(1); e.preventDefault(); }
  else if (e.key === 'ArrowLeft'){ step(-1); e.preventDefault(); }
  else if (e.key === ' '){ togglePlay(); e.preventDefault(); }
});
setLang('zh');
load();
