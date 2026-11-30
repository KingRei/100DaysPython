// DAY: 70
// TITLE_ZH: 結構化輸出與 agent 的前綴經濟學
// TITLE_EN: Structured output, and the prefix economics of an agent
// SUB_ZH: 兩個看起來無關其實是同一件事的約束：schema 約束「吐出來的 token」——JSON schema 編成一台狀態機、每一步對 vocabulary 做 mask，而最有意思的量不是「它會 parse」，是有多少 token 根本不是選擇；harness 約束「送進去的 token」——agent 每一輪都重送幾乎一樣的前綴，所以一個排錯位置的時間戳就能讓帳單變七倍。
// SUB_EN: Two constraints that look unrelated and are the same discipline. A schema constrains the tokens coming out - compile it to a state machine and mask the vocabulary at every step, and the interesting measurement is not that the JSON parses but how many tokens were never a choice. The harness constrains the tokens going in - an agent re-sends almost the same prefix every turn, so one timestamp in the wrong place multiplies the bill by seven.
// FOLDER: day%2070%20-%20structured%20output%20and%20prefix%20economics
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
const PCT1 = x => (Math.round(x * 1000) / 10) + '%';
const NUM = x => Number(x).toLocaleString('en-US');
function rowBars(sh, rows, o){
  const x0 = o.x0 || 3.30, w = o.w || 3.6, y0 = o.y0 || 1.60, dy = o.dy || 0.95;
  const top = o.top || Math.max.apply(null, rows.map(r => r.value));
  rows.forEach((r, i) => {
    const y = y0 + i * dy;
    sh.push(fitT(x0 - .15, y + .30, r.label, {anchor:'end', c:COL.tealL, fs:o.fs || .25}));
    const bw = Math.max(.10, w * r.value / top);
    sh.push(S.r(x0, y, bw, .54, r.sty || 'ok', null));
    sh.push(fitT(x0 + bw + .14, y + .30, r.right, {anchor:'start',
            c:r.sty === 'bad' ? COL.red : COL.tealL, fs:o.fs || .25}));
    if (r.far) sh.push(fitT(9.5, y + .30, r.far, {anchor:'end', c:COL.grey, fs:.23}));
  });
  return sh;
}
const CFG = {"vocab": 44, "turns": 40, "static": 1800, "tools": 3400, "project": 900, "session": 160, "mcp": 38000, "stub": 2300, "discount": 0.1};
const TRACE = [{"state": "start", "allowed": ["{"]}, {"state": "want_key", "allowed": ["\""], "after": "{"}, {"state": "in_key", "allowed": ["id", "severity", "confidence", "tags", "summary"], "after": "\""}, {"state": "close_key", "allowed": ["\""], "after": "severity"}, {"state": "colon", "allowed": [":"], "after": "\""}, {"state": "value", "allowed": ["\""], "after": ":"}, {"state": "enum_value", "allowed": ["low", "medium", "high"], "after": "\""}];
const SAMPLE = "{\"id\":169,\"summary\":\" service\",\"tags\":[\"cache\"],\"severity\":\"high\",\"confidence\":0.1}";
const FORCED = [{"schema": "the schema above", "tokens": 50.9, "forced": 32.1, "share_forced": 0.63}, {"schema": "same, without the free-text summary", "tokens": 37.7, "forced": 26.6, "share_forced": 0.705}, {"schema": "only the enum and the id", "tokens": 16.7, "forced": 11.8, "share_forced": 0.708}];
const MASK = [{"token": "medium", "legal": true, "p_before": 0.0634, "p_after": 0.4172}, {"token": "low", "legal": true, "p_before": 0.0474, "p_after": 0.3117}, {"token": "high", "legal": true, "p_before": 0.0412, "p_after": 0.2711}, {"token": "]", "legal": false, "p_before": 0.0215, "p_after": 0.0}, {"token": ":", "legal": false, "p_before": 0.0221, "p_after": 0.0}, {"token": "true", "legal": false, "p_before": 0.0288, "p_after": 0.0}, {"token": "name", "legal": false, "p_before": 0.0351, "p_after": 0.0}, {"token": "confidence", "legal": false, "p_before": 0.0288, "p_after": 0.0}];
const MASKINFO = {"mass_kept": 0.1519, "mass_moved": 0.8481, "ratios_preserved": true};
const DECODE = [{"fidelity": 0.3, "valid_unconstrained": 0.0, "valid_constrained": 1.0, "bad_tokens": 14.67}, {"fidelity": 0.5, "valid_unconstrained": 0.0, "valid_constrained": 1.0, "bad_tokens": 10.07}, {"fidelity": 0.72, "valid_unconstrained": 0.0, "valid_constrained": 1.0, "bad_tokens": 5.54}, {"fidelity": 0.9, "valid_unconstrained": 0.175, "valid_constrained": 1.0, "bad_tokens": 1.91}];
const STABLE_FIRST = {"prefill": 31460, "cached": 735540, "hit_rate": 0.959, "billed": 105014, "breaks": 0, "final_context": 31460};
const MESSAGES = 25200;
const BASE = {"prefill": 31460, "cached": 735540, "hit_rate": 0.959, "billed": 105014, "breaks": 0, "final_context": 31460};
const HARNESS = [{"harness": "everything in the right order", "prefill": 31460, "cached": 735540, "hit_rate": 0.959, "billed": 105014, "breaks": 0, "final_context": 31460}, {"harness": "the system prompt carries the clock", "prefill": 767820, "cached": 0, "hit_rate": 0.0, "billed": 767820, "breaks": 39, "final_context": 31500}, {"harness": "volatile session block, kept last", "prefill": 529100, "cached": 237900, "hit_rate": 0.31, "billed": 552890, "breaks": 30, "final_context": 31460}, {"harness": "volatile session block, put first", "prefill": 767000, "cached": 0, "hit_rate": 0.0, "billed": 767000, "breaks": 39, "final_context": 31460}, {"harness": "tools swapped at turn 21", "prefill": 48520, "cached": 718480, "hit_rate": 0.937, "billed": 120368, "breaks": 1, "final_context": 31460}, {"harness": "plan on one model, execute on another", "prefill": 396100, "cached": 370900, "hit_rate": 0.484, "billed": 433190, "breaks": 19, "final_context": 31460}, {"harness": "the whole MCP catalogue in the prefix", "prefill": 66060, "cached": 2084940, "hit_rate": 0.969, "billed": 274554, "breaks": 0, "final_context": 66060}, {"harness": "MCP stubs, loaded on demand", "prefill": 30360, "cached": 692640, "hit_rate": 0.958, "billed": 99624, "breaks": 0, "final_context": 30360}];
const COMPACT = [{"strategy": "never compact", "prefill": 31460, "billed": 105014, "breaks": 0, "final_context": 31460, "recoverable": "yes - it is all still there"}, {"strategy": "(a) rewrite the history", "prefill": 35555, "billed": 91028, "breaks": 1, "final_context": 21065, "recoverable": "no"}, {"strategy": "(b) append a summary, touch nothing", "prefill": 31700, "billed": 105638, "breaks": 0, "final_context": 31700, "recoverable": "yes"}, {"strategy": "(c) offload to files, keep pointers", "prefill": 38396, "billed": 98771, "breaks": 1, "final_context": 24116, "recoverable": "yes - read the file"}];

/* ==================================================== tab 1: the automaton */
const CODE_MACHINE = [
  'def allowed(self):',
  '    """The set of tokens that can legally come next."""',
  '    s, sch = self.state, self.schema[\'properties\']',
  '    if s == \'start\':',
  '        return [\'{\']',
  '    if s == \'want_key\':',
  '        return [\'"\'] if self.keys_left else [\'}\']',
  '    if s == \'in_key\':',
  '        return list(self.keys_left)',
  '    if s == \'close_key\':',
  '        return [\'"\']',
  '    if s == \'colon\':',
  '        return [\':\']',
  '    ...',
  '',
  'def mask(self):',
  '    """The vector the sampler actually multiplies by - one bit per token."""',
  '    ok = set(self.allowed())',
  '    return [1 if t in ok else 0 for t in self.vocab]'
];
function machineStage(upto){
  const sh = [];
  sh.push(fitT(4.9, .90, {zh:'schema 要回答的只有一個問題：下一個 token 可以是什麼',
                          en:'a schema answers one question: what may come next'},
               {c:COL.tealL, fs:.29}));
  TRACE.forEach((r, i) => {
    if (i > upto) return;
    const y = 1.40 + i * .62;
    sh.push(fitT(2.35, y + .26, r.after ? "after  '" + r.after + "'" : 'start',
                 {anchor:'end', c:COL.grey, fs:.23}));
    sh.push(S.r(2.50, y, 1.85, .50, i === upto ? 'hot' : 'idle', r.state, {fs:.23}));
    sh.push(fitT(4.55, y + .26, r.allowed.map(t => "'" + t + "'").join('  '),
                 {anchor:'start', c:i === upto ? COL.orangeL : COL.tealL, fs:.24}));
  });
  if (upto >= TRACE.length - 1){
    sh.push(fitT(4.9, 5.75, {zh:'產生出來的一份：' + SAMPLE.slice(0, 54) + '…',
                             en:'one document: ' + SAMPLE.slice(0, 54) + '…'},
                 {c:COL.grey, fs:.23}));
  }
  return sh;
}
function machineFrames(){
  const F = new Frames();
  [2, 4, TRACE.length - 1].forEach((u, i) => {
    F.push({shapes:caps(machineStage(u), {cap:{zh:'走到哪一個 state，就決定了下一個 token 可以是什麼',
                                               en:'the state you are in decides which tokens may come next'}}),
            line:[2, 7, 17][i], view:VIEW,
            panels:[{lbl:'vocabulary', chips:[chip(String(CFG.vocab), 'dim')]},
                    {lbl:'legal now', chips:[chip(String(TRACE[u].allowed.length), 'hot')]}],
            msg:[
              {zh:'解碼真正需要 schema 給的只有一件事：**到目前為止吐了這些，下一個 token 可以是什麼**。物件一開始只有一個合法 token，然後是引號，然後是「還沒寫過的那幾個 key」。',
               en:'The only thing decoding needs from a schema is: **given what has been emitted so far, which tokens are legal next**. At the start of an object that is one token; then a quote; then whichever keys have not been written yet.'},
              {zh:'走到 `"severity":` 之後，合法集合縮成 enum 的三個值。**這就是全部**——一個狀態機加上 sampler 裡的一行乘法。Day 24 的 trie 讓查表變便宜，Day 59 取樣的就是這個 mask 乘上去的那排 logits。',
               en:'After `"severity":` the legal set collapses to the three enum values. **That is the whole thing** - a state machine plus one multiplication in the sampler. Day 24\'s trie makes the lookup cheap, and Day 59 sampled from exactly the logits this mask is applied to.'},
              {zh:'跑完一輪就是一份一定 parse 得過的 JSON。注意它**不是**「模型比較乖」——是非法的 token 在取樣之前就被拿掉了，所以根本沒有機會被選到。',
               en:'Run it to the end and you get JSON that parses by construction. Note that this is **not** the model behaving better - the illegal tokens were removed before sampling, so they never had a chance to be picked.'}
            ][i]});
  });
  return F.list;
}

/* ====================================================== tab 2: forced tokens */
const CODE_FORCED = [
  'allowed = m.allowed()',
  'if len(allowed) == 1:                      # nothing to decide',
  '    forced += 1',
  '    tok = allowed[0]',
  'else:',
  '    free += 1',
  '    tok, _ = model.sample(m, m.mask() if constrained else None)',
  '    if tok not in allowed:',
  '        violations += 1',
  '        tok = allowed[0]                   # a parser would stop here',
  'm.step(tok)'
];
function forcedFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'結構化答案裡大半的 token 根本不是選擇',
                          en:'most of a structured answer was never a decision'},
               {c:COL.tealL, fs:.30}));
  const top = Math.max.apply(null, FORCED.map(r => r.tokens));
  FORCED.forEach((r, i) => {
    const y = 1.80 + i * 1.20;
    sh.push(fitT(4.05, y + .30, r.schema, {anchor:'end', c:COL.tealL, fs:.25}));
    sh.push(fitT(9.55, y + .30, r.forced + ' of ' + r.tokens + ' tokens',
                 {anchor:'end', c:COL.grey, fs:.23}));
    const wt = 4.2 * r.tokens / top, wf = 4.2 * r.forced / top;
    sh.push(S.r(4.20, y, wt, .58, 'idle', null));
    sh.push(S.r(4.20, y, wf, .58, 'hot', null));
    sh.push(fitT(4.32 + wt, y + .30, PCT1(r.share_forced) + ' forced',
                 {anchor:'start', c:COL.orangeL, fs:.25}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'橘色＝只有一個合法接續的 token',
                                en:'amber = tokens with exactly one legal continuation'}}),
          line:1, view:VIEW,
          panels:[{lbl:'full schema', chips:[chip(PCT1(FORCED[0].share_forced), 'hot')]},
                  {lbl:'tight schema', chips:[chip(PCT1(FORCED[2].share_forced), 'ok')]}],
          msg:{zh:'**' + PCT1(FORCED[0].share_forced) + ' 的 token 只有一個合法接續**，模型根本沒被問過：大括號、引號、冒號、最後一個陣列元素後面的收尾。把這些直接吐出來、不跑 forward pass，就是各家推論引擎在做的 fast-forward／jump-ahead，而這張表說它值多少。schema 越緊值越多（' + PCT1(FORCED[2].share_forced) + '），有自由文字欄位就比較少（' + PCT1(FORCED[0].share_forced) + '）——因為散文才是模型真的在選的地方。這個比例要打折看：這份玩具 vocabulary 把 `"` 跟 `:` 各算一個 token，真的 BPE tokenizer（Day 51）會把它們併起來，算出來會低一些；換 tokenizer 還站得住的是三個 schema 之間的排序。',
               en:'**' + PCT1(FORCED[0].share_forced) + ' of the tokens had exactly one legal continuation**, so the model was never asked: braces, quotes, colons, the bracket after the last array item. Emitting those without a forward pass is the fast-forward / jump-ahead optimisation every serving engine implements, and this table says what it is worth. More on a tight schema (' + PCT1(FORCED[2].share_forced) + '), less when there is a free-text field (' + PCT1(FORCED[0].share_forced) + ') - because prose is where the model actually chooses. Read the level with one eye closed: this toy vocabulary spends a whole token on `"` and another on `:`, where a real BPE tokeniser (Day 51) merges them and would report a smaller share. The ordering across the three schemas is what survives a change of tokeniser.'}});
  return F.list;
}

/* ======================================================= tab 3: the mask */
const CODE_MASK = [
  'full = _softmax(z, temperature)',
  'masked = _softmax([v if t in legal else -1e9',
  '                   for v, t in zip(z, m.vocab)], temperature)',
  '',
  '# the mask moves mass onto the survivors and leaves their ratios alone -',
  '# which is exactly what top-p does to the tail it keeps (Day 59)',
  'kept = sum(p for t, p in zip(m.vocab, full) if t in legal)'
];
function maskFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'mask 對機率做了什麼', en:'what the mask does to the distribution'},
               {c:COL.tealL, fs:.31}));
  const shown = MASK.slice(0, 7);
  const top = Math.max.apply(null, shown.map(r => Math.max(r.p_before, r.p_after)));
  const base = 4.85, h = 2.9;
  shown.forEach((r, i) => {
    const x = .95 + i * 1.26;
    const hb = h * r.p_before / top, ha = h * r.p_after / top;
    sh.push(S.r(x, base - hb, .50, Math.max(.03, hb), 'idle', null));
    sh.push(S.r(x + .56, base - ha, .50, Math.max(.03, ha), r.legal ? 'hot' : 'bad', null));
    sh.push(fitT(x + .53, base + .26, r.token, {c:r.legal ? COL.orangeL : COL.red, fs:.24}));
    if (r.p_after > .01) sh.push(fitT(x + .81, base - ha - .20, r.p_after.toFixed(2),
                                      {c:COL.orangeL, fs:.22}));
  });
  sh.push(fitT(.95, 1.55, {zh:'灰＝mask 之前　橘＝mask 之後（重新正規化）　紅＝被拿掉',
                           en:'grey = before, amber = after renormalising, red = removed'},
               {anchor:'start', c:COL.grey, fs:.24}));
  F.push({shapes:caps(sh, {cap:{zh:'位置：`"severity": "` 之後，enum 只剩三個合法值',
                                en:'after `"severity": "`, the enum leaves three legal tokens'}}),
          line:1, view:VIEW,
          panels:[{lbl:'mass removed', chips:[chip(PCT(MASKINFO.mass_moved), 'bad')]},
                  {lbl:'ratios kept', chips:[chip(String(MASKINFO.ratios_preserved), 'ok')]}],
          msg:{zh:'mask 把 ' + PCT(MASKINFO.mass_moved) + ' 的機率質量移到三個合法 token 上，而**存活者之間的比例完全沒變**。這跟 Day 59 的 top-p 是同一個動作：歸零、重新正規化、保留剩下的形狀。這也是警告：如果模型想講的是 schema 表達不了的東西，mask 不會告訴你——它只會在你允許的選項裡重新正規化，然後把一組爛選擇裡最好的那個交給你。**當你丟掉的質量是大部分的質量時，那是該 retry，不是該取樣。**（' + PCT(MASKINFO.mass_moved) + ' 這個數字本身是這份玩具的性質——' + CFG.vocab + ' 個 token 裡只有三個合法；不會變的是沒有任何 API 會告訴你被丟掉多少。）',
               en:'The mask moved ' + PCT(MASKINFO.mass_moved) + ' of the probability mass onto the three legal tokens, and **the ratios between the survivors are unchanged**. That is the same operation top-p performs on Day 59: zero out, renormalise, keep the shape of what is left. Which is also the warning: if the model wanted to say something the schema cannot express, the mask does not tell you - it renormalises over the options you allowed and hands back the best of a bad set. **When the mass you are throwing away is most of the mass, that is a retry, not a sample.** (The level itself is a property of this toy - three legal tokens out of ' + CFG.vocab + '. What generalises is that no API tells you how much was dropped.)'}});
  return F.list;
}

/* ==================================================== tab 4: validity */
const CODE_VALID = [
  '# fidelity = the chance the model\'s favourite token is legal here',
  'keep_legal = self.rng.random() < self.fidelity',
  'z = [v if ((t in legal) == keep_legal) else -1e9',
  '     for v, t in zip(z, machine.vocab)]',
  '',
  '# fidelity is a dial on the toy model, not a measurement of a real one;',
  '# what the table measures is what it compounds to over a few dozen steps'
];
function validFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'每個 token 的正確率會複利成整份文件的正確率',
                          en:'per-token accuracy compounds into per-document validity'},
               {c:COL.tealL, fs:.29}));
  const x0 = 1.75, y0 = 1.55, w = 5.9, h = 3.1;
  sh.push(S.r(x0, y0, w, h, 'ghost', null));
  [['valid_constrained', 'ok'], ['valid_unconstrained', 'bad']].forEach(spec => {
    DECODE.forEach((r, i) => {
      const px = x0 + w * i / (DECODE.length - 1), py = y0 + h * (1 - r[spec[0]]);
      if (i) sh.push(S.e(x0 + w * (i - 1) / (DECODE.length - 1),
                         y0 + h * (1 - DECODE[i - 1][spec[0]]), px, py,
                         {s:spec[1], arrow:false, w:.06}));
      sh.push(S.c(px, py, .09, spec[1], null));
    });
  });
  DECODE.forEach((r, i) => sh.push(fitT(x0 + w * i / (DECODE.length - 1), y0 + h + .30,
                                        PCT(r.fidelity), {c:COL.grey, fs:.24})));
  sh.push(fitT(x0 + w / 2, y0 + h + .68, {zh:'模型最愛的 token 剛好合法的機率',
                                          en:'chance the model\'s favourite token is legal'},
               {c:COL.grey, fs:.25}));
  sh.push(fitT(x0 + .15, y0 + .28, {zh:'有 mask：100%（由構造保證）', en:'with the mask: 100% by construction'},
               {anchor:'start', c:COL.tealL, fs:.25}));
  F.push({shapes:caps(sh, {cap:{zh:'同一個模型、同一個 schema，差別只在有沒有 mask',
                                en:'same model, same schema - the only difference is the mask'}}),
          line:6, view:VIEW,
          panels:[{lbl:'fidelity 90%', chips:[chip(PCT1(DECODE[3].valid_unconstrained), 'bad')]},
                  {lbl:'with mask', chips:[chip('100%', 'ok')]}],
          msg:{zh:'看最後一欄：一個「每一步有 ' + PCT(DECODE[3].fidelity) + ' 機率選到合法 token」的模型，產出的文件只有 **' + PCT1(DECODE[3].valid_unconstrained) + '** 會 parse——因為一份文件是幾十個決定接在一起，而且每一個都要對。有 mask 就是 100%，而這個差別不是「輸出比較漂亮」，是**一個會跑的 tool call 跟一個會丟例外的 tool call 的差別**。',
               en:'Read the last column: a model that picks a legal token ' + PCT(DECODE[3].fidelity) + ' of the time produces a document that parses **' + PCT1(DECODE[3].valid_unconstrained) + ' of the time**, because a document is a few dozen decisions in a row and they all have to be right. With the mask it is 100% by construction - and that difference is not "nicer output", it is **a tool call that runs against one that throws**.'}});
  return F.list;
}

/* ================================================== tab 5: the prefix bill */
const CODE_PREFIX = [
  'def request_blocks(cfg, turn, history, *, system_extra=0, tools=None,',
  '                   session_first=False, volatile_session=False, model=\'main\'):',
  '    """One request, as the list of blocks the provider sees in order.',
  '',
  '    The order is the whole point: everything that never changes has to',
  '    come first, or the cache has nothing to hold on to.',
  '    """',
  '    session = (\'session\', \'turn-%d\' % turn if volatile_session else',
  '               \'session\', cfg[\'session\'])',
  '    blocks = [(\'model\', model, 0)]',
  '    if session_first:',
  '        blocks.append(session)',
  '    blocks += [(\'static\', \'system\', cfg[\'static\'] + system_extra),',
  '               (\'tools\', tools if tools is not None else \'default\',',
  '                cfg[\'tools\']),',
  '               (\'project\', \'CLAUDE.md\', cfg[\'project\'])]',
  '    if not session_first:',
  '        blocks.append(session)',
  '    blocks.extend(history)',
  '    return blocks'
];
function prefixFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'agent 每一輪都在重送同一段前綴',
                          en:'an agent re-sends the same prefix every turn'},
               {c:COL.tealL, fs:.30}));
  const stack = [[{zh:'靜態 system prompt', en:'static system prompt'}, CFG.static, 'ok'],
                 [{zh:'工具定義', en:'tool definitions'}, CFG.tools, 'ok'],
                 [{zh:'專案檔 CLAUDE.md', en:'project file (CLAUDE.md)'}, CFG.project, 'ok'],
                 [{zh:'session 資料', en:'session data'}, CFG.session, 'ok'],
                 [{zh:'對話訊息（會長大）', en:'the messages, growing'}, MESSAGES, 'hot']];
  stack.forEach((row, i) => {
    const y = 1.45 + i * .68;
    sh.push(S.r(2.60, y, 4.3, .56, row[2], null));
    sh.push(fitT(2.80, y + .29, row[0], {anchor:'start', c:COL.pale, fs:.25}));
    sh.push(fitT(6.70, y + .29, NUM(row[1]) + ' tok', {anchor:'end', c:COL.grey, fs:.23}));
  });
  sh.push(S.e(2.45, 1.45, 2.45, 1.45 + 3 * .68 + .56, {s:'ok', arrow:false, w:.05}));
  sh.push(fitT(2.30, 2.70, {zh:'從不改變', en:'never changes'}, {anchor:'end', c:COL.tealL, fs:.24}));
  side(sh, 7.10, 1.70, [
    [{zh:'命中率 ' + PCT(BASE.hit_rate), en:'hit rate ' + PCT(BASE.hit_rate)}, COL.tealL, .28],
    [{zh:'重讀 ' + NUM(BASE.prefill), en:'re-read ' + NUM(BASE.prefill)}, COL.grey, .24],
    [{zh:'快取 ' + NUM(BASE.cached), en:'cached ' + NUM(BASE.cached)}, COL.grey, .24],
    [{zh:'帳單 ' + NUM(BASE.billed), en:'billed ' + NUM(BASE.billed)}, COL.orangeL, .26]
  ], .52);
  F.push({shapes:caps(sh, {cap:{zh:CFG.turns + ' 輪，快取的 token 以 1/' + (1 / CFG.discount) + ' 計價',
                                en:CFG.turns + ' turns, cached tokens billed at a ' + (1 / CFG.discount) + 'x discount'}}),
          line:19, view:VIEW,
          panels:[{lbl:'hit rate', chips:[chip(PCT(BASE.hit_rate), 'ok')]},
                  {lbl:'billed', chips:[chip(NUM(BASE.billed), 'hot')]}],
          msg:{zh:'**' + PCT(BASE.hit_rate) + ' 的內容在之前的某一輪已經送過了。**這不是調校細節，這是 agent 的成本模型本身：Day 57 蓋的 radix tree 讓這個命中成為可能，Day 64 算的是它省下的 prefill。剩下要做的事只有一件——不要把它弄壞。而弄壞它不需要改內容，只要改**順序**。',
               en:'**' + PCT(BASE.hit_rate) + ' of what this agent sends has been sent before.** That is not a tuning detail, it is the cost model: Day 57 built the radix tree that makes the hit possible and Day 64 priced the prefill it avoids. All that is left is not to break it - and breaking it does not take a content change, only an **ordering** one.'}});
  return F.list;
}

/* ================================================= tab 6: the checklist */
const CODE_HARNESS = [
  'def harness_table(cfg=None, turns=40):',
  '    """The checklist, one broken rule at a time, priced in tokens."""',
  '    cfg = dict(HARNESS, **(cfg or {}))',
  '    base = run_session(cfg, turns)',
  '    rows = [{\'harness\': \'everything in the right order\', **base}]',
  '',
  '    rows.append({\'harness\': \'the system prompt carries the clock\',',
  '                 **run_session(cfg, turns, system_extra=lambda t: t)})',
  '    rows.append({\'harness\': \'volatile session block, kept last\',',
  '                 **run_session(cfg, turns, volatile_session=True)})',
  '    rows.append({\'harness\': \'volatile session block, put first\',',
  '                 **run_session(cfg, turns, session_first=True,',
  '                               volatile_session=True)})',
  '    ...'
];
function harnessFrames(){
  const F = new Frames();
  const mk = (upto) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'同一段工作，八種組裝方式', en:'the same session, assembled eight ways'},
                 {c:COL.tealL, fs:.30}));
    const top = Math.max.apply(null, HARNESS.map(r => r.billed));
    HARNESS.forEach((r, i) => {
      if (i > upto) return;
      const y = 1.18 + i * .62;
      sh.push(fitT(4.25, y + .26, r.harness, {anchor:'end', c:COL.tealL, fs:.23}));
      const w = Math.max(.08, 3.0 * r.billed / top);
      const good = r.billed <= HARNESS[0].billed * 1.05;
      sh.push(S.r(4.40, y, w, .44, good ? 'ok' : 'bad', null));
      sh.push(fitT(4.52 + w, y + .23, NUM(r.billed), {anchor:'start',
                   c:good ? COL.tealL : COL.red, fs:.22}));
      sh.push(fitT(9.55, y + .23, PCT(r.hit_rate) + ' hit', {anchor:'end',
                   c:COL.grey, fs:.21}));
    });
    return sh;
  };
  const msgs = [
    {zh:'基準線：靜態 system prompt 與工具在最前面，接著專案檔、session 資料，對話訊息放最後。' + PCT(HARNESS[0].hit_rate) + ' 命中、帳單 ' + NUM(HARNESS[0].billed) + '。',
     en:'The baseline: static system prompt and tools first, then the project file, then session data, messages last. ' + PCT(HARNESS[0].hit_rate) + ' hit rate, ' + NUM(HARNESS[0].billed) + ' billed.'},
    {zh:'**在 system prompt 裡放一個時鐘**：命中率 ' + PCT(HARNESS[1].hit_rate) + '，帳單 ' + NUM(HARNESS[1].billed) + '（' + (HARNESS[1].billed / HARNESS[0].billed).toFixed(1) + ' 倍）。要更新狀態就放到**下一則使用者訊息**裡（用一個約好的標籤），它會落在快取的後面而不是前面。',
     en:'**Put a clock in the system prompt** and the hit rate is ' + PCT(HARNESS[1].hit_rate) + ', the bill ' + NUM(HARNESS[1].billed) + ' - ' + (HARNESS[1].billed / HARNESS[0].billed).toFixed(1) + 'x. State updates belong in the **next user message**, behind an agreed tag, where they land after the cached part instead of in front of it.'},
    {zh:'接下來兩列是同一個 160-token 的 session 區塊。**只是把一個不會變的區塊移到最前面，帳單是 ' + NUM(STABLE_FIRST.billed) + '——跟基準線一模一樣，位置本身不要錢。**讓它每輪重寫、但放在最後是 ' + NUM(HARNESS[2].billed) + '（命中 ' + PCT(HARNESS[2].hit_rate) + '）；同一個改動放到 system prompt 前面就是 ' + NUM(HARNESS[3].billed) + '（命中 ' + PCT(HARNESS[3].hit_rate) + '）。**貴的是「會變」，位置決定它炸掉多少東西**——因為一個區塊一改，它後面的全部作廢。',
     en:'The next two rows are the same 160-token session block. **Moving a block that never changes to the front bills ' + NUM(STABLE_FIRST.billed) + ' - identical to the baseline, so position by itself is free.** Make that block change every turn and keep it last: ' + NUM(HARNESS[2].billed) + ' at ' + PCT(HARNESS[2].hit_rate) + ' hit. Move the same change in front of the system prompt: ' + NUM(HARNESS[3].billed) + ' at ' + PCT(HARNESS[3].hit_rate) + '. **Volatility is what costs; position decides the blast radius**, because a changed block invalidates everything after it.'},
    {zh:'**中途換工具集**只破一次（' + NUM(HARNESS[4].billed) + '），但那一次就是整段前綴重算——所以 plan mode 的做法是把 EnterPlanMode／ExitPlanMode **做成兩個工具**再用 system message 說現在是哪個模式，而不是換一組唯讀工具。**兩個模型輪流用**更貴（' + NUM(HARNESS[5].billed) + '、命中率 ' + PCT(HARNESS[5].hit_rate) + '），因為前綴是每個模型各存一份。',
     en:'**Swapping the tool set mid-session** breaks once (' + NUM(HARNESS[4].billed) + '), but that once is the whole prefix - which is why a plan mode is built as **two extra tools** plus a system message rather than a different, read-only tool set. **Alternating models** is worse (' + NUM(HARNESS[5].billed) + ', ' + PCT(HARNESS[5].hit_rate) + ' hit) because the prefix is held per model.'},
    {zh:'最後一對是**大小**不是命中率：把整個 MCP 目錄註冊進去 ' + NUM(CFG.mcp) + ' 個 token 的前綴、帳單 ' + NUM(HARNESS[6].billed) + '，命中率還是 ' + PCT(HARNESS[6].hit_rate) + ' ——**快取的 token 是比較便宜不是免費**。改成只註冊名稱與簡述、要用再載入，' + NUM(HARNESS[7].billed) + '。',
     en:'The last pair is about **size**, not hit rate: registering the whole MCP catalogue is ' + NUM(CFG.mcp) + ' tokens of prefix and ' + NUM(HARNESS[6].billed) + ' billed at a ' + PCT(HARNESS[6].hit_rate) + ' hit rate - **a cached token is cheaper, not free**. Register stubs and load on demand instead: ' + NUM(HARNESS[7].billed) + '.'}
  ];
  [0, 1, 3, 5, 7].forEach((u, i) => {
    F.push({shapes:caps(mk(u), {cap:{zh:'帳單＝重讀的 token ＋ 快取 token 的十分之一',
                                     en:'billed = tokens re-read at full price plus cached tokens at a tenth'}}),
            line:[4, 7, 9, 11, 13][i], view:VIEW,
            panels:[{lbl:'best', chips:[chip(NUM(HARNESS[0].billed), 'ok')]},
                    {lbl:'worst', chips:[chip(NUM(HARNESS[1].billed), 'bad')]}],
            msg:msgs[i]});
  });
  return F.list;
}

/* ================================================= tab 7: compaction priced */
const CODE_COMPACT = [
  'def rewrite(hist):',
  '    """(a) replace the old turns with a summary - the prefix moves"""',
  '    old, new_ = hist[:-keep * 3], hist[-keep * 3:]',
  '    return [(\'summary\', \'compacted\',',
  '             max(200, sum(b[2] for b in old) // 12))] + new_',
  '',
  'def append(hist):',
  '    """(b) leave every existing block exactly where it is, add at the end"""',
  '    return hist + [(\'summary\', \'appended\', 240)]',
  '',
  'def offload(hist):',
  '    """(c) swap old tool output for pointers to files - the prefix moves',
  '    once, and nothing is actually lost"""',
  '    out = []',
  '    for b in hist:',
  '        if b[0] == \'tool\' and int(b[1][1:]) <= len(hist) // 3 - keep:',
  '            out.append((\'pointer\', b[1], 12))',
  '        else:',
  '            out.append(b)',
  '    return out'
];
function compactFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'壓縮一次很便宜，問題是它毀掉了什麼',
                          en:'one compaction is cheap; the question is what it destroys'},
               {c:COL.tealL, fs:.29}));
  const topB = Math.max.apply(null, COMPACT.map(r => r.billed));
  const topC = Math.max.apply(null, COMPACT.map(r => r.final_context));
  COMPACT.forEach((r, i) => {
    const y = 1.55 + i * 1.10;
    sh.push(fitT(3.15, y + .42, r.strategy.replace(' a summary, touch nothing', ' only').replace('offload to files, keep pointers', 'pointers to files'), {anchor:'end', c:COL.tealL, fs:.24}));
    const wb = 2.9 * r.billed / topB;
    sh.push(S.r(3.30, y + .32, wb, .30, 'hot', null));
    sh.push(fitT(3.42 + wb, y + .47, NUM(r.billed) + ' billed', {anchor:'start', c:COL.orangeL, fs:.22}));
    const wc = 2.9 * r.final_context / topC;
    sh.push(S.r(3.30, y - .04, wc, .30, 'ok', null));
    sh.push(fitT(3.42 + wc, y + .11, NUM(r.final_context) + ' left in the window',
                 {anchor:'start', c:COL.tealL, fs:.22}));
    sh.push(fitT(9.55, y + .28, r.recoverable,
                 {anchor:'end', c:r.recoverable === 'no' ? COL.red : COL.grey, fs:.22}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'第 24 輪壓一次，總共 ' + CFG.turns + ' 輪',
                                en:'one compaction at turn 24 of ' + CFG.turns}}),
          line:1, view:VIEW,
          panels:[{lbl:'never', chips:[chip(NUM(COMPACT[0].billed), 'dim')]},
                  {lbl:'(a) rewrite', chips:[chip(NUM(COMPACT[1].billed), 'hot')]},
                  {lbl:'(c) offload', chips:[chip(NUM(COMPACT[3].billed), 'ok')]}],
          msg:{zh:'這就是 Day 69 只寫了一半的那張表。**壓縮一次很便宜**：(a) 重寫歷史只打斷快取一次，帳單反而比不壓縮低（' + NUM(COMPACT[1].billed) + ' 對 ' + NUM(COMPACT[0].billed) + '），因為之後每一輪都少帶 ' + NUM(COMPACT[0].final_context - COMPACT[1].final_context) + ' 個 token。Day 69 真正貴的是**照時間表一直壓**，那樣前綴每輪都在動。(b) 只往後接、什麼都不碰：快取完美（0 次中斷）但 window 一點都沒小（' + NUM(COMPACT[2].final_context) + '）——你沒辦法靠往後加來縮短前綴。(c) 把舊工具輸出換成檔案指標：跟 (a) 一樣打斷一次、window 降到 ' + NUM(COMPACT[3].final_context) + '。(b) 的內容也還在但 window 沒縮，(a) 縮最多但內容真的沒了，**只有 (c) 兩邊都做到**，代價是帳單比 (a) 多 " + (100 * (COMPACT[3].billed / COMPACT[1].billed - 1)).toFixed(1) + "%。最後那欄「拿不拿得回來」是手術本身的性質，不是量出來的。',
               en:'This is the table Day 69 left half-finished. **Compacting once is cheap**: (a) rewriting the history breaks the cache a single time and still comes out ahead of never compacting (' + NUM(COMPACT[1].billed) + ' against ' + NUM(COMPACT[0].billed) + '), because every later turn carries ' + NUM(COMPACT[0].final_context - COMPACT[1].final_context) + ' fewer tokens. What was expensive on Day 69 was doing it **on a schedule**, where the prefix moves every turn. (b) append and touch nothing keeps the cache perfect (0 breaks) and saves nothing (' + NUM(COMPACT[2].final_context) + ' still in the window) - you cannot shrink a prefix by adding to the end. (c) swap old tool output for pointers: one break like (a), down to ' + NUM(COMPACT[3].final_context) + '. (b) keeps the content too but shrinks nothing, (a) shrinks the most and is the only one where the bytes are gone, so **(c) is the one that does both** - for ' + (100 * (COMPACT[3].billed / COMPACT[1].billed - 1)).toFixed(1) + '% more than (a). The last column is a property of the surgery, not a measurement.'}});
  return F.list;
}

/* ================================================================ meta */
const DAY_META = {
  title: {zh:'結構化輸出與前綴經濟學', en:'Structured output and prefix economics'},
  sub: {zh:'schema 管吐出來的 token，harness 管送進去的 token　·　右邊的程式碼就是 structured.py／Structured.ipynb 裡實際在跑的那一份',
        en:'a schema constrains what comes out, the harness constrains what goes in  ·  the code on the right is what structured.py / Structured.ipynb actually runs'},
  tabs: [
    {id:'machine', label:{zh:'schema 是一台機器', en:'a schema is a machine'},
     stage:{zh:'到目前為止吐了這些，下一個可以是什麼',
            en:'given what has been emitted, what may come next'},
     view:VIEW, code:CODE_MACHINE, build:machineFrames,
     idea:{zh:'JSON schema 編成一台狀態機：每一步 `allowed()` 回傳合法集合，`mask()` 把它變成一條 0/1 向量乘到 logits 上。這個 schema 是平的，所以一個 state 變數就夠；要支援巢狀物件得多一個 state 的堆疊，那才是真正的下推自動機。接 Day 24 的 trie 與 Day 59 的取樣。',
           en:'A JSON schema compiles to a state machine: each step `allowed()` returns the legal set and `mask()` turns it into the 0/1 vector multiplied into the logits. This schema is flat, so one state variable is enough; nested objects need a stack of states, which is the pushdown automaton real grammar backends compile to. Day 24 built the trie; Day 59 sampled these logits.'},
     legend:[['#ff9736', {zh:'目前的狀態', en:'the current state'}],
             ['#3fe0dd', {zh:'合法的下一個 token', en:'the legal next tokens'}]]},
    {id:'forced', label:{zh:'沒得選的 token', en:'tokens with no choice'},
     stage:{zh:'只有一個合法接續＝不用跑 forward pass',
            en:'one legal continuation means no forward pass is needed'},
     view:VIEW, code:CODE_FORCED, build:forcedFrames,
     idea:{zh:'完整 schema 裡 ' + PCT1(FORCED[0].share_forced) + ' 的 token 只有一個合法接續；schema 越緊越高（' + PCT1(FORCED[2].share_forced) + '）。這就是推論引擎 fast-forward／jump-ahead 在賺的東西。',
           en:'On the full schema ' + PCT1(FORCED[0].share_forced) + ' of tokens have exactly one legal continuation, and a tighter schema is higher (' + PCT1(FORCED[2].share_forced) + '). This is what the fast-forward / jump-ahead optimisations are cashing in.'},
     legend:[['#ff9736', {zh:'被強制的 token', en:'forced tokens'}],
             ['#0a6b74', {zh:'模型真的在選的', en:'where the model chooses'}]]},
    {id:'mask', label:{zh:'mask 對機率做了什麼', en:'what the mask does'},
     stage:{zh:'歸零、重新正規化、保留剩下的形狀',
            en:'zero out, renormalise, keep the shape of what is left'},
     view:VIEW, code:CODE_MASK, build:maskFrames,
     idea:{zh:'這一步 mask 丟掉 ' + PCT(MASKINFO.mass_moved) + ' 的質量，而存活者之間的比例不變——跟 Day 59 的 top-p 同一個動作。**丟掉的是大部分時，該 retry 不是該取樣。**',
           en:'At this step the mask discards ' + PCT(MASKINFO.mass_moved) + ' of the mass and leaves the ratios between the survivors untouched - the same operation as Day 59\'s top-p. **When most of the mass is what you threw away, that is a retry, not a sample.**'},
     legend:[['#ff9736', {zh:'合法、重新正規化後', en:'legal, after renormalising'}],
             ['#ff5c5c', {zh:'被 mask 掉', en:'masked away'}]]},
    {id:'valid', label:{zh:'正確率會複利', en:'validity compounds'},
     stage:{zh:'一份文件是幾十個決定，每個都要對',
            en:'a document is a few dozen decisions and they all have to be right'},
     view:VIEW, code:CODE_VALID, build:validFrames,
     idea:{zh:'每步 ' + PCT(DECODE[3].fidelity) + ' 合法 ⇒ 整份文件只有 ' + PCT1(DECODE[3].valid_unconstrained) + ' 會 parse；有 mask 是 100%。差別不是「比較漂亮」，是 tool call 跑不跑得起來。',
           en:'A ' + PCT(DECODE[3].fidelity) + ' chance per step gives a document that parses ' + PCT1(DECODE[3].valid_unconstrained) + ' of the time; with the mask it is 100%. The difference is not prettier output, it is whether the tool call runs.'},
     legend:[['#3fe0dd', {zh:'有 mask', en:'with the mask'}],
             ['#ff5c5c', {zh:'沒有 mask', en:'without it'}]]},
    {id:'prefix', label:{zh:'前綴的帳', en:'the prefix bill'},
     stage:{zh:'每一輪都重送同一段開頭', en:'the same opening is re-sent every turn'},
     view:VIEW, code:CODE_PREFIX, build:prefixFrames,
     idea:{zh:CFG.turns + ' 輪下來 ' + PCT(BASE.hit_rate) + ' 的內容之前送過；重讀 ' + NUM(BASE.prefill) + '、快取 ' + NUM(BASE.cached) + '、帳單 ' + NUM(BASE.billed) + '。接 Day 57 的 radix tree 與 Day 64 的 prefill 定價。',
           en:'Over ' + CFG.turns + ' turns, ' + PCT(BASE.hit_rate) + ' of what is sent has been sent before: ' + NUM(BASE.prefill) + ' re-read, ' + NUM(BASE.cached) + ' cached, ' + NUM(BASE.billed) + ' billed. Day 57 built that cache and Day 64 priced the prefill.'},
     legend:[['#3fe0dd', {zh:'永遠不變的部分', en:'the part that never changes'}],
             ['#ff9736', {zh:'每輪長大的部分', en:'the part that grows'}]]},
    {id:'harness', label:{zh:'檢查表', en:'the checklist'},
     stage:{zh:'一次破壞一條規則，看帳單差多少',
            en:'one broken rule at a time, priced'},
     view:VIEW, code:CODE_HARNESS, build:harnessFrames,
     idea:{zh:'system prompt 放時鐘 ' + (HARNESS[1].billed / HARNESS[0].billed).toFixed(1) + ' 倍、兩個模型輪流 ' + (HARNESS[5].billed / HARNESS[0].billed).toFixed(1) + ' 倍、整個 MCP 目錄 ' + (HARNESS[6].billed / HARNESS[0].billed).toFixed(1) + ' 倍、中途換工具 ' + (HARNESS[4].billed / HARNESS[0].billed).toFixed(2) + ' 倍。**換模型那列送進去的內容一個字都沒變，兩列 session 之間也只差位置。**',
           en:'A clock in the system prompt costs ' + (HARNESS[1].billed / HARNESS[0].billed).toFixed(1) + 'x, two models in one loop ' + (HARNESS[5].billed / HARNESS[0].billed).toFixed(1) + 'x, the whole MCP catalogue ' + (HARNESS[6].billed / HARNESS[0].billed).toFixed(1) + 'x, swapping tools mid-session ' + (HARNESS[4].billed / HARNESS[0].billed).toFixed(2) + 'x. **The two-model row is byte-identical to the baseline, and the two session rows differ from each other only in position.**'},
     legend:[['#3fe0dd', {zh:'跟基準排法差 5% 以內', en:'within 5% of the baseline layout'}],
             ['#ff5c5c', {zh:'比較貴', en:'more expensive'}]]},
    {id:'compact', label:{zh:'壓縮的價錢', en:'compaction, priced'},
     stage:{zh:'Day 69 那張表的另一欄', en:'the other column of Day 69\'s table'},
     view:VIEW, code:CODE_COMPACT, build:compactFrames,
     idea:{zh:'(a) 重寫歷史 ' + NUM(COMPACT[1].billed) + '、window ' + NUM(COMPACT[1].final_context) + '、**內容回不來**；(b) 只往後接：快取完美、內容也還在，但 window 一點都沒縮；(c) 換成檔案指標 ' + NUM(COMPACT[3].billed) + '、window ' + NUM(COMPACT[3].final_context) + '，**是唯一兩邊都做到的**（帳單比 (a) 貴 ' + Math.round((COMPACT[3].billed / COMPACT[1].billed - 1) * 100) + '%）。',
           en:'(a) rewriting costs ' + NUM(COMPACT[1].billed) + ' with ' + NUM(COMPACT[1].final_context) + ' left in the window and **nothing recoverable**; (b) appending keeps both the cache and the content but shrinks nothing; (c) pointers to files cost ' + NUM(COMPACT[3].billed) + ' and leave ' + NUM(COMPACT[3].final_context) + ' - **the only one that does both**, for ' + Math.round((COMPACT[3].billed / COMPACT[1].billed - 1) * 100) + '% more than (a).'},
     legend:[['#ff9736', {zh:'整段 session 的帳單', en:'what the session costs'}],
             ['#3fe0dd', {zh:'最後還留在 window 裡的', en:'what is left in the window'}]]}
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
