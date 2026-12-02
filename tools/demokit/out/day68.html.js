// DAY: 68
// TITLE_ZH: BM25、hybrid、rerank：問法對不上文件的字時怎麼找得到
// TITLE_EN: BM25, hybrid search, reranking: when the words do not match
// SUB_ZH: 同一批文件、三種問法：用文件自己的字問、用別的字問、直接報出識別碼。哪一個檢索器比較好，是**問題的性質**不是語料的性質。這一天從零寫倒排索引與 BM25，量混合檢索的權重、rerank 的兩條鐵律、chunking 的帳、以及真正會綁住你的那個預算——context。最後把它收成一個會自己選工具、讀五份再問一次的迴圈。
// SUB_EN: One corpus, three ways of asking: in the words documents use, in different words, and by naming an identifier. Which retriever is better turns out to be a property of the question, not of the corpus. This day writes the inverted index and BM25 from scratch, measures the fusion weight, the two rules of reranking, what chunking costs, and the budget that actually binds - context - then folds it into a loop that picks its own tool, reads five documents and asks again.
// FOLDER: day%2068%20-%20bm25%20hybrid%20search%20and%20rerank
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
const R2 = x => Number(x).toFixed(2);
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
/* three families x three retrievers, as grouped bars */
function famGroups(sh, keys, o){
  const base = o.base || 4.55, h = o.h || 2.6, rows = o.rows || FAM;
  rows.forEach((row, g) => {
    const x0 = 1.05 + g * 2.95;
    keys.forEach((kk, j) => {
      const x = x0 + j * .62, v = row[kk.key];
      const hgt = Math.max(.04, h * v);
      sh.push(S.r(x, base - hgt, .52, hgt, kk.sty, null));
      sh.push(fitT(x + .26, base - hgt - .22, R2(v), {c:kk.c, fs:.24}));
    });
    sh.push(fitT(x0 + .85, base + .30, row.family, {c:COL.tealL, fs:.27}));
  });
  return sh;
}
const CFG = {"docs": 6000, "queries": 60, "vocab": 1200, "k1": 1.5, "b": 0.75, "dims": 64, "avgdl": 280.3, "postings": 246017, "postings_mb": 2.0};
const FAM = [{"family": "plain", "what": "asked in the words documents use", "bm25": 0.828, "dense": 0.792, "grep": 0.239, "empty": 0.233}, {"family": "paraphrase", "what": "asked in different words", "bm25": 0.233, "dense": 0.364, "grep": 0.008, "empty": 0.917}, {"family": "rare", "what": "names an identifier exactly", "bm25": 0.906, "dense": 0.267, "grep": 0.356, "empty": 0.117}];
const ORACLE = 0.967;
const COSINE = 0.453;
const KNOBS = [{"knob": "k1", "value": 0.4, "recall": 0.833}, {"knob": "k1", "value": 1.2, "recall": 0.828}, {"knob": "k1", "value": 1.5, "recall": 0.828}, {"knob": "k1", "value": 2.5, "recall": 0.808}, {"knob": "b", "value": 0.0, "recall": 0.653}, {"knob": "b", "value": 0.5, "recall": 0.792}, {"knob": "b", "value": 0.75, "recall": 0.828}, {"knob": "b", "value": 1.0, "recall": 0.842}];
const FUSION = [{"family": "plain", "w0": 0.792, "w0.25": 0.869, "w0.5": 0.897, "w0.75": 0.875, "w1": 0.828, "rrf": 0.889}, {"family": "paraphrase", "w0": 0.364, "w0.25": 0.35, "w0.5": 0.328, "w0.75": 0.289, "w1": 0.233, "rrf": 0.3}, {"family": "rare", "w0": 0.267, "w0.25": 0.422, "w0.5": 0.639, "w0.75": 0.842, "w1": 0.906, "rrf": 0.386}];
const RERANK = [{"shortlist": 10, "first_stage": 0.233, "ceiling": 0.233, "reranked": 0.233, "pairs": 10}, {"shortlist": 25, "first_stage": 0.233, "ceiling": 0.314, "reranked": 0.253, "pairs": 25}, {"shortlist": 50, "first_stage": 0.233, "ceiling": 0.367, "reranked": 0.264, "pairs": 50}, {"shortlist": 100, "first_stage": 0.233, "ceiling": 0.453, "reranked": 0.281, "pairs": 100}, {"shortlist": 200, "first_stage": 0.233, "ceiling": 0.636, "reranked": 0.333, "pairs": 200}];
const RERANK_PLAIN = [{"shortlist": 25, "first_stage": 0.828, "ceiling": 0.894, "reranked": 0.847, "pairs": 25}, {"shortlist": 100, "first_stage": 0.828, "ceiling": 0.928, "reranked": 0.825, "pairs": 100}, {"shortlist": 200, "first_stage": 0.828, "ceiling": 0.956, "reranked": 0.828, "pairs": 200}];
const PASSAGE = {"first_stage": 0.828, "reranked": 0.631, "pairs_per_query": 1073, "windows_promoted": 20.5, "windows_average": 12.6};
const BUDGET = [{"what": "top 10 whole documents", "tokens": 3576, "recall": 0.828}, {"what": "top 3 whole documents", "tokens": 1345, "recall": 0.728}, {"what": "best passage of those 3", "tokens": 120, "recall": 0.728}];
const CHUNK = [{"unit": "one index entry per document", "entries": 6000, "postings_mb": 2.0, "recall": 0.828}, {"unit": "one per 40-token chunk", "entries": 75328, "postings_mb": 9.5, "recall": 0.625}, {"unit": "chunks + the document's own gist", "entries": 75328, "postings_mb": 9.8, "recall": 0.636}];
const AGENT = [{"family": "plain", "bm25": 0.828, "dense": 0.792, "feedback": 0.833, "agent": 0.833, "tool": "search, read, search again (58/60)", "tokens_read": 1884}, {"family": "paraphrase", "bm25": 0.233, "dense": 0.364, "feedback": 0.464, "agent": 0.4, "tool": "search, read, search again (54/60)", "tokens_read": 2376}, {"family": "rare", "bm25": 0.906, "dense": 0.267, "feedback": 0.319, "agent": 0.997, "tool": "grep, then rank the hits (60/60)", "tokens_read": 1343}];
const NARROW = {"wide": 0.833, "narrowed": 0.697, "folder_right": 0.917, "reachable": 0.85};
const POST = {"term": 624, "df": 82, "docs": [59, 138, 153, 159, 163, 320], "tfs": [1, 1, 1, 1, 1, 1], "hot": 1604, "tf": 5, "dl": 1501, "idf": 4.29, "sat": 1.1, "contrib": 4.7};

/* ======================================================= tab 1: the index */
const CODE_INDEX = [
  'def __init__(self, docs, k1=1.5, b=0.75):',
  '    self.postings = defaultdict(list)                # term -> [(doc, tf)]',
  '    for i, d in enumerate(docs):',
  '        for term, tf in Counter(d).items():',
  '            self.postings[term].append((i, tf))',
  '',
  'def idf(self, term):',
  '    df = self.df.get(term, 0)',
  '    return math.log(1 + (self.N - df + 0.5) / (df + 0.5))',
  '',
  'def score(self, query, k=10, candidates=None):',
  '    for term in set(query):',
  '        if term not in self.postings:',
  '            continue                                 # a word nobody wrote',
  '        ids, tf = self.postings[term]',
  '        dl = self.lengths[ids]',
  '        denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)',
  '        scores[ids] += self.idf(term) * (tf * (self.k1 + 1)) / denom'
];
function indexStage(phase){
  const sh = [];
  sh.push(fitT(4.9, .88, {zh:'索引就是「字 → 哪些文件」的字典',
                          en:'the index is a dictionary from word to documents'},
               {c:COL.tealL, fs:.30}));
  sh.push(S.r(.55, 1.35, 1.85, .62, 'ok', 'word ' + POST.term, {fs:.27}));
  sh.push(S.e(2.50, 1.66, 3.00, 1.66, {s:'soft', arrow:true, w:.05}));
  const docs = [POST.hot].concat(POST.docs.filter(d => d !== POST.hot).slice(0, 4));
  const tfs = [POST.tf, 1, 1, 1, 1];
  docs.forEach((d, i) => {
    const x = 3.10 + i * 1.28;
    sh.push(S.r(x, 1.35, 1.12, .62, i === 0 ? 'hot' : 'idle', 'doc ' + d, {fs:.24}));
    sh.push(fitT(x + .56, 2.20, 'seen ' + tfs[i] + 'x',
                 {c:i === 0 ? COL.orangeL : COL.grey, fs:.23}));
  });
  sh.push(fitT(9.55, 1.66, '... ' + POST.df + ' in all', {anchor:'end', c:COL.grey, fs:.25}));
  sh.push(fitT(.55, 2.62, {zh:'只有這些文件會被算分，其他的從頭到尾沒碰',
                           en:'only these are ever scored; the rest are never touched'},
               {anchor:'start', c:COL.grey, fs:.26}));
  if (phase){
    const parts = [
      [{zh:'idf', en:'idf'},
       {zh:'這個字出現在 ' + POST.df + ' / ' + NUM(CFG.docs) + ' 份文件',
        en:'the word is in ' + POST.df + ' of ' + NUM(CFG.docs) + ' documents'}, POST.idf.toFixed(2)],
      [{zh:'tf，飽和過', en:'tf, saturated'},
       {zh:'這份出現 ' + POST.tf + ' 次，線性數會是 ' + POST.tf + '，k1 = ' + CFG.k1 + ' 之後是',
        en:'it appears ' + POST.tf + ' times; counted linearly that is ' + POST.tf + ', k1 = ' + CFG.k1 + ' gives'},
       POST.sat.toFixed(2)],
      [{zh:'長度', en:'length'},
       {zh:'這份 ' + NUM(POST.dl) + ' 字，平均是 ' + CFG.avgdl,
        en:'this document is ' + NUM(POST.dl) + ' words against an average of ' + CFG.avgdl},
       'b = ' + CFG.b]];
    parts.forEach((p, i) => {
      const y = 3.25 + i * .80;
      sh.push(S.r(.55, y, 1.95, .58, i === 1 ? 'hot' : 'ok', null));
      sh.push(fitT(1.52, y + .31, p[0], {c:COL.pale, fs:.26}));
      sh.push(fitT(2.70, y + .31, p[1], {anchor:'start', c:COL.grey, fs:.25}));
      sh.push(fitT(9.55, y + .31, p[2], {anchor:'end',
              c:i === 1 ? COL.orangeL : COL.tealL, fs:.27}));
    });
    sh.push(fitT(.55, 5.75, {zh:'三個相乘就是這個字的貢獻：' + POST.contrib + '；一個查詢就是把它的字加起來',
                             en:'their product is this word\'s contribution: ' + POST.contrib + ', and a query is the sum over its words'},
                 {anchor:'start', c:COL.tealL, fs:.26}));
  }
  return sh;
}
function indexFrames(){
  const F = new Frames();
  [0, 1].forEach(p => {
    F.push({shapes:indexStage(p), line:p ? 16 : 1, view:VIEW,
            panels:[{lbl:'postings', chips:[chip(NUM(CFG.postings), 'dim')]},
                    {lbl:'index', chips:[chip(CFG.postings_mb + ' MB', 'ok')]},
                    {lbl:'recall@10', chips:[chip(R3(FAM[0].bm25), 'act')]}],
            msg:[
              {zh:'倒排索引就是一本字典：每個字記住「哪些文件有我、各有幾次」。查詢只碰查詢裡那幾個字的清單，' + NUM(CFG.docs) + ' 份文件裡其他的連看都不會看到——這跟 Day 66、67 的索引是同一個目的，不同手段。',
               en:'An inverted index is a dictionary: every word remembers which documents contain it and how often. A query only ever touches the lists of its own words; the rest of the ' + NUM(CFG.docs) + ' documents are never looked at - the same purpose as the last two days, by completely different means.'},
              {zh:'BM25 就是三個對「數有幾個字」的修正：**idf**（到處都有的字沒資訊）、**tf 飽和**（第十次遠不如第二次值錢，k1 控制）、**長度正規化**（長文件本來就什麼字都多，b 控制）。這裡這個字在這份文件出現 ' + POST.tf + ' 次，但因為它有 ' + NUM(POST.dl) + ' 字（平均 ' + CFG.avgdl + '），飽和後只剩 ' + POST.sat + '。',
               en:'BM25 is three corrections to counting words: **idf** (a word that is everywhere tells you nothing), **tf saturation** (the tenth occurrence is worth far less than the second - that is k1), and **length normalisation** (a long document contains more of everything by accident - that is b). Here the word appears ' + POST.tf + ' times in that document, but the document is ' + NUM(POST.dl) + ' words against an average of ' + CFG.avgdl + ', so the saturated value is only ' + POST.sat + '.'}
            ][p]});
  });
  return F.list;
}

/* ==================================================== tab 2: the corrections */
const CODE_KNOBS = [
  '# the same index, scored three ways',
  'ix = BM25(docs, k1=1.5, b=0.75)     # the defaults everyone ships',
  'ix = BM25(docs, k1=1.5, b=0.0)      # ignore document length entirely',
  '',
  '# and the thing BM25 is a correction of - plain tf-idf cosine:',
  'x = counts * idf',
  'x /= np.linalg.norm(x, axis=1, keepdims=True)',
  'out.append(np.argsort(-(x @ (v / np.linalg.norm(v))))[:k])'
];
function knobFrames(){
  const F = new Frames();
  const bs = KNOBS.filter(r => r.knob === 'b');
  const k1s = KNOBS.filter(r => r.knob === 'k1');
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'兩個修正值多少分', en:'what the two corrections are worth'},
               {c:COL.tealL, fs:.31}));
  const rows = [{label:{zh:'tf-idf cosine（都不修正）', en:'tf-idf cosine, no corrections'},
                 value:COSINE, right:R3(COSINE), sty:'bad'}]
    .concat(bs.map(r => ({label:'b = ' + r.value, value:r.recall, right:R3(r.recall),
                          sty:r.value === CFG.b ? 'hot' : 'ok',
                          far:r.value === 0 ? 'length ignored' : null})));
  rowBars(sh, rows, {y0:1.50, dy:.80, x0:3.55, w:3.0, top:1});
  sh.push(fitT(.45, 5.72, {zh:'k1 掃描：' + k1s.map(r => r.value + '→' + R3(r.recall)).join('、'),
                           en:'k1 sweep: ' + k1s.map(r => r.value + ' gives ' + R3(r.recall)).join(', ')},
               {anchor:'start', c:COL.grey, fs:.25}));
  F.push({shapes:caps(sh, {cap:{zh:'同一個索引、同一批問題，只有計分方式不同',
                                en:'one index, one query set, three ways of scoring'}}),
          line:2, view:VIEW,
          panels:[{lbl:'cosine', chips:[chip(R3(COSINE), 'bad')]},
                  {lbl:'b = 0', chips:[chip(R3(bs[0].recall), 'dim')]},
                  {lbl:'BM25', chips:[chip(R3(FAM[0].bm25), 'ok')]}],
          msg:{zh:'先看最上面那條：純 tf-idf cosine 只有 ' + R3(COSINE) + '，同一個索引換成 BM25 是 ' + R3(FAM[0].bm25) + '——差的 ' + (FAM[0].bm25 - COSINE).toFixed(3) + ' 全部來自那兩個修正。**b = 0 等於「完全不管文件多長」，直接掉 ' + (bs[2].recall - bs[0].recall).toFixed(3) + '**，而這正是 Day 65 在 dot product 上看到的同一個長度偏誤，只是從另一邊走過來。k1 反而是三個裡最不敏感的（' + k1s.map(r => R3(r.recall)).join('／') + '）。',
               en:'Start at the top: plain tf-idf cosine gets ' + R3(COSINE) + ', and the same index scored with BM25 gets ' + R3(FAM[0].bm25) + ' - the ' + (FAM[0].bm25 - COSINE).toFixed(3) + ' between them is those two corrections and nothing else. **b = 0 means "ignore length entirely" and costs ' + (bs[2].recall - bs[0].recall).toFixed(3) + '**, which is the length bias Day 65 found in a dot product, arrived at from the other side. k1 is the least sensitive of the three (' + k1s.map(r => R3(r.recall)).join(' / ') + ').'}});
  return F.list;
}

/* ================================================== tab 3: the three families */
const CODE_FAM = [
  "queries.append({'plain':      draw(m, p_doc, n),   # the words documents use",
  "                'paraphrase': draw(m, p_ask, n),   # a different vocabulary",
  "                'rare':       [rare_of[qi]] + ask[:3],  # an identifier",
  "                'gold':       gold[qi]})",
  '',
  '# and the tool an agent actually has - exact matching, no ranking:',
  'def grep(docs, terms, limit=50, mode=\'all\'):',
  '    want = set(terms)',
  '    for i, d in enumerate(_sets(docs)):',
  '        have = want & d',
  "        if (have == want) if mode == 'all' else bool(have):",
  '            hits.append(i)',
  '    return hits'
];
function famFrames(){
  const F = new Frames();
  const mk = (upto) => {
    const sh = [];
    sh.push(fitT(4.9, .92, {zh:'同一批文件，三種問法', en:'one corpus, three ways of asking'},
                 {c:COL.tealL, fs:.31}));
    const keys = [{key:'bm25', sty:'hot', c:COL.orangeL},
                  {key:'dense', sty:'ok', c:COL.tealL},
                  {key:'grep', sty:'bad', c:COL.red}].slice(0, upto);
    famGroups(sh, keys, {base:4.75, h:2.9});
    sh.push(S.e(.85, 4.75 - 2.9 * ORACLE, 9.35, 4.75 - 2.9 * ORACLE,
                {s:'soft', arrow:false, w:.035, dash:'.12 .10'}));
    sh.push(fitT(9.35, 4.75 - 2.9 * ORACLE - .22, 'ceiling ' + R2(ORACLE),
                 {anchor:'end', c:COL.grey, fs:.24}));
    FAM.forEach((row, g) => sh.push(fitT(1.90 + g * 2.95, 5.32, row.what,
                                         {c:COL.grey, fs:.22})));
    return sh;
  };
  const msgs = [
    {zh:'**橘色是 BM25**：用文件自己的字問 ' + R3(FAM[0].bm25) + '，直接報識別碼 ' + R3(FAM[2].bm25) + '，但換成別的字問只剩 ' + R3(FAM[1].bm25) + '。語料一個字都沒變。',
     en:'**Amber is BM25**: ' + R3(FAM[0].bm25) + ' when the question uses the words documents use, ' + R3(FAM[2].bm25) + ' when it names the identifier, and ' + R3(FAM[1].bm25) + ' when it is asked in different words. Not one document changed between those bars.'},
    {zh:'**藍色是 embedding**：換句話說的那一欄它贏（' + R3(FAM[1].dense) + ' 對 ' + R3(FAM[1].bm25) + '），但識別碼那欄它幾乎瞎了（' + R3(FAM[2].dense) + '）——一個只出現在幾份文件裡的字，在 ' + CFG.dims + ' 維的壓縮裡沒有位置。**哪個檢索器比較好，是問題的性質。**',
     en:'**Teal is the embedding**: it wins the middle column (' + R3(FAM[1].dense) + ' against ' + R3(FAM[1].bm25) + ') and is nearly blind on the identifier (' + R3(FAM[2].dense) + ') - a word that appears in a handful of documents has no room in ' + CFG.dims + ' dimensions. **Which retriever is better is a property of the question.**'},
    {zh:'**紅色是 grep**：沒有排名，只有「有沒有」。識別碼那欄它很強，但換句話說的那欄**有 ' + PCT(FAM[1].empty) + ' 的問題回傳空的**——而空的結果不是錯誤，它看起來就跟「語料裡沒有」一模一樣。天花板（照文件真正的主題排）是 ' + R2(ORACLE) + '。',
     en:'**Red is grep**: no ranking, just presence. Strong on the identifier, and on the middle column **' + PCT(FAM[1].empty) + ' of questions come back empty** - and an empty result is not an error, it looks exactly like a corpus that contains nothing. The ceiling, ranking by what the documents were actually written from, is ' + R2(ORACLE) + '.'}
  ];
  [1, 2, 3].forEach(u => {
    F.push({shapes:caps(mk(u), {cap:{zh:'recall@10，' + NUM(CFG.docs) + ' 份文件、每種問法 ' + CFG.queries + ' 題',
                                     en:'recall@10 over ' + NUM(CFG.docs) + ' documents, ' + CFG.queries + ' questions of each kind'}}),
            line:[0, 1, 6][u - 1], view:VIEW,
            panels:[{lbl:'plain', chips:[chip(R3(FAM[0].bm25), 'hot')]},
                    {lbl:'paraphrase', chips:[chip(R3(FAM[1].dense), 'ok')]},
                    {lbl:'rare', chips:[chip(R3(FAM[2].bm25), 'act')]}],
            msg:msgs[u - 1]});
  });
  return F.list;
}

/* ========================================================= tab 4: fusion */
const CODE_FUSE = [
  'def weighted_fusion(bm, dn, w, k=10, pool=200):',
  '    """Normalise both score lists over the same pool, then add them."""',
  '    pool_ids = np.union1d(np.argsort(-bm)[:pool], np.argsort(-dn)[:pool])',
  '    s = w * normalise(bm, pool_ids) + (1 - w) * normalise(dn, pool_ids)',
  '    return pool_ids[np.argsort(-s)[:k]]',
  '',
  'def rrf(lists, k=10, const=60):',
  '    """Reciprocal rank fusion: only the ranks matter, never the scores."""',
  '    for l in lists:',
  '        for rank, doc in enumerate(l):',
  '            score[int(doc)] += 1.0 / (const + rank + 1)'
];
function fuseFrames(){
  const F = new Frames();
  const cols = ['w0', 'w0.25', 'w0.5', 'w0.75', 'w1'];
  const mk = (withRrf) => {
    const sh = [];
    sh.push(fitT(4.9, .92, {zh:'混合的權重是一個賭注', en:'the fusion weight is a bet'},
                 {c:COL.tealL, fs:.31}));
    const x0 = 1.55, y0 = 1.45, w = 5.9, h = 3.3;
    sh.push(S.r(x0, y0, w, h, 'ghost', null));
    const sty = ['ok', 'hot', 'bad'];
    FUSION.forEach((row, i) => {
      cols.forEach((c, j) => {
        const px = x0 + w * j / (cols.length - 1), py = y0 + h * (1 - row[c]);
        if (j) sh.push(S.e(x0 + w * (j - 1) / (cols.length - 1),
                           y0 + h * (1 - row[cols[j - 1]]), px, py,
                           {s:sty[i], arrow:false, w:.055}));
        sh.push(S.c(px, py, .075, sty[i], null));
      });
      sh.push(fitT(x0 + w + .15, y0 + h * (1 - row[cols[4]]), row.family,
                   {anchor:'start', c:[COL.tealL, COL.orangeL, COL.red][i], fs:.25}));
      if (withRrf){
        sh.push(S.c(x0 + w + 1.55, y0 + h * (1 - row.rrf), .11, sty[i], null));
      }
    });
    if (withRrf) sh.push(fitT(x0 + w + 1.55, y0 + h + .30, 'RRF', {c:COL.grey, fs:.25}));
    cols.forEach((c, j) => sh.push(fitT(x0 + w * j / (cols.length - 1), y0 + h + .30,
                                        c.replace('w', ''), {c:COL.grey, fs:.24})));
    sh.push(fitT(x0 + w / 2, y0 + h + .68, {zh:'BM25 的權重（0＝只有 embedding，1＝只有 BM25）',
                                            en:'weight on BM25 (0 = embedding only, 1 = BM25 only)'},
                 {c:COL.grey, fs:.25}));
    return sh;
  };
  F.push({shapes:caps(mk(false), {cap:{zh:'三條線是三種問法', en:'one line per question family'}}),
          line:3, view:VIEW,
          panels:[{lbl:'plain best', chips:[chip('w 0.5', 'ok')]},
                  {lbl:'paraphrase best', chips:[chip('w 0', 'hot')]},
                  {lbl:'rare best', chips:[chip('w 1', 'bad')]}],
          msg:{zh:'把兩邊的分數正規化之後相加，權重 w 從 0（只有 embedding）掃到 1（只有 BM25）。三條線的最高點分別落在 **w = 0.5、w = 0、w = 1**——**沒有任何一個設定對三種問法都是對的**，所以你 ship 的那個權重，就是在賭使用者會怎麼問。',
               en:'Normalise both score lists and add them, sweeping the weight from 0 (embedding only) to 1 (BM25 only). The three lines peak at **w = 0.5, w = 0 and w = 1** - **no setting of that dial is right for all three**, so the weight you ship is a bet on how your users will ask.'}});
  F.push({shapes:caps(mk(true), {cap:{zh:'右邊的點是 RRF：只看名次、不看分數',
                                      en:'the points on the right are RRF: ranks only, scores thrown away'}}),
          line:7, view:VIEW,
          panels:[{lbl:'RRF plain', chips:[chip(R3(FUSION[0].rrf), 'ok')]},
                  {lbl:'RRF rare', chips:[chip(R3(FUSION[2].rrf), 'bad')]}],
          msg:{zh:'大家的標準逃生門是 RRF：把分數丟掉，只加 1/(60 + 名次)。在第一種問法上它什麼都不用被告知就落在 ' + R3(FUSION[0].rrf) + '，只比最佳權重（' + R3(FUSION[0]['w0.5']) + '）低一點點——這正是大家愛用它的理由；但在識別碼那種問法上它只有 ' + R3(FUSION[2].rrf) + '，而適合那種問題的權重拿得到 ' + R3(FUSION[2].w1) + '，因為 **RRF 分不出「兩邊都對」和「一邊對、另一邊瞎」**。Day 65 從另一邊看到同一件事。',
               en:'The standard escape hatch is RRF: throw the scores away and add 1/(60 + rank). On the first family it lands at ' + R3(FUSION[0].rrf) + ' without being told anything, a hair under the best weight (' + R3(FUSION[0]['w0.5']) + ') - which is exactly why people reach for it. On the third it gives ' + R3(FUSION[2].rrf) + ' where the weight that suits those questions gives ' + R3(FUSION[2].w1) + ', because **RRF cannot tell "both lists agree" from "one list is right and the other is blind"**. Day 65 saw the same thing from the other side.'}});
  return F.list;
}

/* ======================================================== tab 5: reranking */
const CODE_RERANK = [
  'def rerank_table(world, bm, dn, family, k=10, shortlists=(10, 25, 50, 100, 200)):',
  '    for n in shortlists:',
  '        first = [bm.search(q[family], n)[0] for q in world[\'queries\']]',
  '        second = []',
  '        for q, sh in zip(world[\'queries\'], first):',
  '            s = dn.vectors[sh] @ dn.embed(q[family])   # the second model,',
  '            second.append([int(sh[j]) for j in np.argsort(-s)[:k]])',
  '        rows.append({\'first_stage\': recall(first[:k]),',
  '                     \'ceiling\':     recall(first, n),   # <- the shortlist',
  '                     \'reranked\':    recall(second, k),',
  '                     \'pairs\':       n})                 # one model call each'
];
function rerankFrames(){
  const F = new Frames();
  const mk = (which) => {
    const sh = [];
    const rows = which === 0 ? RERANK : RERANK_PLAIN;
    sh.push(fitT(4.9, .92, which === 0
      ? {zh:'rerank 永遠不可能超過它拿到的名單', en:'a reranker can never beat the shortlist it was handed'}
      : {zh:'同一份程式，換一種問法', en:'the same code, the other question family'},
      {c:COL.tealL, fs:.30}));
    const x0 = 1.75, y0 = 1.55, w = 5.9, h = 3.1;
    const top = Math.max.apply(null, rows.map(r => r.ceiling)) * 1.1;
    rows.forEach((r, i) => {
      const px = x0 + w * i / (rows.length - 1);
      sh.push(S.e(px, y0 + h, px, y0 + h * (1 - r.ceiling / top), {s:'soft', arrow:false, w:.04}));
      sh.push(S.c(px, y0 + h * (1 - r.ceiling / top), .09, 'soft', null));
      sh.push(S.c(px, y0 + h * (1 - r.reranked / top), .10, 'hot', null));
      if (i) sh.push(S.e(x0 + w * (i - 1) / (rows.length - 1),
                         y0 + h * (1 - rows[i - 1].reranked / top), px,
                         y0 + h * (1 - r.reranked / top), {s:'hot', arrow:false, w:.06}));
      sh.push(fitT(px, y0 + h + .30, String(r.shortlist), {c:COL.grey, fs:.25}));
    });
    const fy = y0 + h * (1 - rows[0].first_stage / top);
    sh.push(S.e(x0, fy, x0 + w, fy, {s:'ok', arrow:false, w:.04, dash:'.14 .10'}));
    sh.push(fitT(x0 + .1, fy - .26, 'first stage alone ' + R3(rows[0].first_stage),
                 {anchor:'start', c:COL.tealL, fs:.25}));
    sh.push(fitT(x0 + w / 2, y0 + h + .70, {zh:'候選名單長度（也是每題的模型呼叫數）',
                                            en:'shortlist size, which is also model calls per query'},
                 {c:COL.grey, fs:.25}));
    sh.push(fitT(x0 - .15, y0 + h * (1 - rows[rows.length - 1].ceiling / top) - .05,
                 {zh:'天花板', en:'ceiling'}, {anchor:'end', c:COL.grey, fs:.24}));
    return sh;
  };
  F.push({shapes:caps(mk(0), {cap:{zh:'灰點＝名單自己的 recall，橘線＝重排之後',
                                   en:'grey = the shortlist\'s own recall, amber = after reranking'}}),
          line:8, view:VIEW,
          panels:[{lbl:'shortlist 10', chips:[chip(R3(RERANK[0].reranked), 'dim')]},
                  {lbl:'shortlist 200', chips:[chip(R3(RERANK[4].reranked), 'hot')]},
                  {lbl:'ceiling', chips:[chip(R3(RERANK[4].ceiling), 'ok')]}],
          msg:{zh:'**第一條鐵律：rerank 不可能超過它拿到的名單。**灰點就是名單本身的 recall，橘線永遠在它底下。拿 10 個重排完全是白花錢（' + R3(RERANK[0].first_stage) + ' 進、' + R3(RERANK[0].reranked) + ' 出）；拿 200 個才有東西可找（' + R3(RERANK[4].reranked) + '，比第一階段多 ' + Math.round(100 * (RERANK[4].reranked / RERANK[0].first_stage - 1)) + '%），而成本是**嚴格線性**的：200 個候選就是 200 次模型呼叫。',
               en:'**Rule one: a reranker can never beat the shortlist it was handed.** The grey points are the shortlist\'s own recall and the amber line stays under them. Reordering ten results is pure cost (' + R3(RERANK[0].first_stage) + ' in, ' + R3(RERANK[0].reranked) + ' out); two hundred gives it something to find (' + R3(RERANK[4].reranked) + ', ' + Math.round(100 * (RERANK[4].reranked / RERANK[0].first_stage - 1)) + '% over the first stage) - and the cost is strictly linear, because two hundred candidates is two hundred model calls.'}});
  F.push({shapes:caps(mk(1), {cap:{zh:'這一次第一階段才是比較好的模型',
                                   en:'this time the first stage is the better model'}}),
          line:5, view:VIEW,
          panels:[{lbl:'first stage', chips:[chip(R3(RERANK_PLAIN[0].first_stage), 'ok')]},
                  {lbl:'reranked 200', chips:[chip(R3(RERANK_PLAIN[2].reranked), 'bad')]},
                  {lbl:'passage rerank', chips:[chip(R3(PASSAGE.reranked), 'bad')]}],
          msg:{zh:'**第二條鐵律：只有在第二個模型對這種問題比較強的時候，rerank 才有用。**這一欄它不是：天花板一路爬到 ' + R3(RERANK_PLAIN[2].ceiling) + '，重排後卻卡在 ' + R3(RERANK_PLAIN[0].first_stage) + ' 動也不動，每一對還是照收錢。自己手寫的那個（取每份文件最好的 40 字視窗、算詞彙重疊）更慘：' + R3(PASSAGE.first_stage) + ' → ' + R3(PASSAGE.reranked) + '，因為**取 max 的對象是「這份文件有幾個視窗」**，它推上來的文件平均有 ' + PASSAGE.windows_promoted + ' 個視窗、全語料平均才 ' + PASSAGE.windows_average + '——那是在用長度排名。',
               en:'**Rule two: reranking only helps if the second model is better than the first one on that query.** Here it is not: the ceiling climbs to ' + R3(RERANK_PLAIN[2].ceiling) + ' while the reranked column never leaves ' + R3(RERANK_PLAIN[0].first_stage) + ', and every pair is still billed. The home-made version - best 40-token window per document, scored by term overlap - is worse still (' + R3(PASSAGE.first_stage) + ' → ' + R3(PASSAGE.reranked) + '), because **the maximum is taken over however many windows a document happens to have**: the ones it promotes average ' + PASSAGE.windows_promoted + ' windows against ' + PASSAGE.windows_average + ' for the corpus. It is ranking by length with extra steps.'}});
  return F.list;
}

/* =================================================== tab 6: context budget */
const CODE_BUDGET = [
  'def context_budget(world, bm, dn, rr, k=10, keep=3):',
  '    """What actually enters the context window, measured in tokens."""',
  '    top = [bm.search(q[family], k)[0] for q in world[\'queries\']]',
  '    rows = [{\'tokens\': mean(tokens_of(docs, t) for t in top)}]',
  '',
  '    kept = [t[:keep] for t in top]                  # paste three, not ten',
  '    for q, t in zip(world[\'queries\'], kept):',
  '        for i in t:',
  '            ps = passages(docs[i])                  # and only the best',
  '            total += len(max(ps, key=lambda p: rr.passage_score(q, p)))'
];
function budgetFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'真正會綁住你的預算是 context',
                          en:'the budget that actually binds is context'},
               {c:COL.tealL, fs:.31}));
  const top = BUDGET[0].tokens;
  rowBars(sh, BUDGET.map((r, i) => ({label:r.what, value:r.tokens,
          right:NUM(r.tokens) + ' tokens', far:'recall ' + R3(r.recall),
          sty:i === 0 ? 'bad' : 'hot'})),
          {y0:1.75, dy:1.15, x0:3.45, w:2.9, top:top});
  F.push({shapes:caps(sh, {cap:{zh:'每個問題會被貼進 prompt 的 token 數',
                                en:'tokens pasted into the prompt, per question'}}),
          line:5, view:VIEW,
          panels:[{lbl:'top 10', chips:[chip(NUM(BUDGET[0].tokens), 'bad')]},
                  {lbl:'top 3', chips:[chip(NUM(BUDGET[1].tokens), 'hot')]},
                  {lbl:'passages', chips:[chip(NUM(BUDGET[2].tokens), 'ok')]}],
          msg:{zh:'檢索的品質從來不是稀缺資源，**context 才是**。第 4 到第 10 名佔掉 ' + PCT((BUDGET[0].tokens - BUDGET[1].tokens) / BUDGET[0].tokens) + ' 的 token，而留下來的三份仍然拿到它們能拿的 ' + R3(BUDGET[1].recall) + '（recall@3，對照十份的 recall@10 ' + R3(BUDGET[0].recall) + '）。這就是 reranker 真正的工作：**不是找到更多，而是讓你敢貼得更少**。再砍到最相關的那一段，帳單從 ' + NUM(BUDGET[0].tokens) + ' 變 ' + NUM(BUDGET[2].tokens) + ' 個 token（' + Math.round(BUDGET[0].tokens / BUDGET[2].tokens) + ' 倍）——不過那一列的 recall 還是在講文件，模組沒有去檢查那 ' + NUM(BUDGET[2].tokens) + ' 個 token 裡是否還留著證據。',
               en:'Retrieval quality is never the scarce resource - **context is**. Results four to ten are ' + PCT((BUDGET[0].tokens - BUDGET[1].tokens) / BUDGET[0].tokens) + ' of the tokens, and the three that stay still hold ' + R3(BUDGET[1].recall) + ' of what they could (recall@3, against ' + R3(BUDGET[0].recall) + ' at ten). That is a reranker\'s real job: **not finding more, but making it safe to paste less**. Cut each document down to its best passage and the bill goes from ' + NUM(BUDGET[0].tokens) + ' tokens to ' + NUM(BUDGET[2].tokens) + ' (a factor of ' + Math.round(BUDGET[0].tokens / BUDGET[2].tokens) + ') - though that recall column is still about the documents: the module does not check that the ' + NUM(BUDGET[2].tokens) + ' tokens it kept still contain the evidence.'}});
  return F.list;
}

/* ======================================================== tab 7: chunking */
const CODE_CHUNK = [
  'def passages(doc, size=40, stride=20):',
  '    """Chop a document into overlapping windows."""',
  '    return [doc[i:i + size] for i in range(0, len(doc) - size + 1, stride)]',
  '',
  'def contextual_passages(doc, size=40, stride=20, context=6):',
  '    """Anthropic\'s contextual chunking: paste the document\'s own gist into',
  '    every chunk, so a chunk can still be found by a query about the whole."""',
  '    gist = [t for t, _ in Counter(doc).most_common(context)]',
  '    return [gist + p for p in passages(doc, size, stride)]'
];
function chunkFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'切塊不是免費的，也不一定是賺的',
                          en:'chunking is not free, and not always a win'},
               {c:COL.tealL, fs:.31}));
  rowBars(sh, CHUNK.map((r, i) => ({label:r.unit, value:r.recall, right:R3(r.recall),
          far:NUM(r.entries) + ' entries  ·  ' + r.postings_mb + ' MB',
          sty:i === 0 ? 'ok' : (i === 2 ? 'hot' : 'bad')})),
          {y0:1.95, dy:1.25, x0:3.75, w:2.4, top:1, fs:.24});
  F.push({shapes:caps(sh, {cap:{zh:'同一批文件、同一批問題，只有「索引的單位」不同',
                                en:'same documents, same questions - only the unit being indexed changes'}}),
          line:8, view:VIEW,
          panels:[{lbl:'per document', chips:[chip(R3(CHUNK[0].recall), 'ok')]},
                  {lbl:'per chunk', chips:[chip(R3(CHUNK[1].recall), 'bad')]},
                  {lbl:'+ gist', chips:[chip(R3(CHUNK[2].recall), 'hot')]}],
          msg:{zh:'把每份文件切成 40 字的重疊小塊，索引條目從 ' + NUM(CHUNK[0].entries) + ' 變 ' + NUM(CHUNK[1].entries) + '、postings 從 ' + CHUNK[0].postings_mb + ' MB 變 ' + CHUNK[1].postings_mb + ' MB，而在這個語料上**掉了 ' + (CHUNK[0].recall - CHUNK[1].recall).toFixed(3) + ' 的 recall**——因為這些問題的證據是攤在整份文件上的，而一塊 40 字只看得到平均文件的 14%。把文件自己的「大意」貼進每一塊（contextual chunking）贏回一點（' + R3(CHUNK[2].recall) + ' 對 ' + R3(CHUNK[1].recall) + '），代價是多 3% 的 postings。誠實的講法是條件句：**答案是長文件裡的某一段時才切，而且要自己量**。',
               en:'Chopping every document into overlapping 40-token chunks turns ' + NUM(CHUNK[0].entries) + ' index entries into ' + NUM(CHUNK[1].entries) + ' and the postings from ' + CHUNK[0].postings_mb + ' MB to ' + CHUNK[1].postings_mb + ' MB - and on this corpus it **loses ' + (CHUNK[0].recall - CHUNK[1].recall).toFixed(3) + ' of recall**, because the evidence for these questions is spread over the whole document and a 40-token chunk sees 14% of an average one. Pasting the document\'s own gist into every chunk wins part of it back (' + R3(CHUNK[2].recall) + ' against ' + R3(CHUNK[1].recall) + ') for 3% more postings. The honest statement is conditional: **chunk when the answer is a section of something longer, and measure it**.'}});
  return F.list;
}

/* ========================================================== tab 8: the agent */
const CODE_AGENT = [
  'def agent_search(world, bm, dn, query, k=10, read=5, threshold=0.85):',
  '    specific = rare_terms(bm, query)             # df <= 50',
  '    if specific:                                 # it named something',
  '        hits = grep(docs, specific, limit=400, mode=\'any\')',
  '        return sorted(hits, key=lambda i: -bm.score(query)[i])[:k]',
  '',
  '    if lexical_coverage(bm, docs, query) >= threshold:   # its words are in there',
  '        seen = list(bm.search(query, k)[0][:read])',
  '        base = bm.score(query)',
  '    else:                                                # they are not',
  '        seen = list(dn.search(query, k)[0][:read])',
  '        base = dn.vectors @ dn.embed(query)',
  '    out, _ = feedback_round(world, bm, dn, query, seen, base=base, k=k)',
  '    return list(out)'
];
function agentFrames(){
  const F = new Frames();
  const mk = (withBars) => {
    const sh = [];
    sh.push(fitT(4.9, .88, {zh:'agent 不是新的檢索器，是在舊的之間做選擇',
                            en:'the agent is not a new retriever - it is a choice between the old ones'},
                 {c:COL.tealL, fs:.29}));
    const branches = [
      [{zh:'問題裡有特定的字', en:'it names something specific'},
       {zh:'grep 它，再用 BM25 排', en:'grep it, then rank the hits'}, 'hot'],
      [{zh:'它的字在語料裡找得到', en:'its words are in the corpus'},
       {zh:'BM25、讀 5 份、再問一次', en:'BM25, read 5, ask again'}, 'ok'],
      [{zh:'找不到', en:'they are not'},
       {zh:'embedding、讀 5 份、再問一次', en:'embedding, read 5, ask again'}, 'act']];
    branches.forEach((b, i) => {
      const y = 1.45 + i * .72;
      sh.push(fitT(3.55, y + .28, b[0], {anchor:'end', c:COL.grey, fs:.25}));
      sh.push(S.e(3.70, y + .28, 4.25, y + .28, {s:b[2], arrow:true, w:.05}));
      sh.push(S.r(4.40, y, 4.05, .56, b[2], null));
      sh.push(fitT(6.42, y + .28, b[1], {c:COL.pale, fs:.25}));
    });
    if (withBars){
      famGroups(sh, [{key:'bm25', sty:'hot', c:COL.orangeL},
                     {key:'dense', sty:'ok', c:COL.tealL},
                     {key:'agent', sty:'act', c:COL.purpleL}],
                {base:5.55, h:1.75, rows:AGENT});
    }
    return sh;
  };
  F.push({shapes:mk(false), line:1, view:VIEW,
          panels:[{lbl:'branches', chips:[chip('3', 'dim')]},
                  {lbl:'new algorithms', chips:[chip('0', 'ok')]}],
          msg:{zh:'把前面所有東西收成一個迴圈。它判斷要用哪個工具，靠的是**一個量**：查詢的字在語料裡「找不找得到一起出現」。有很特定的字就 grep；它的字在語料裡就用 BM25；不在就用 embedding。然後**讀五份**，把讀到的字加進查詢（原本的字留著），再問一次。',
               en:'Everything above, folded into a loop. It decides which tool to use from **one measurement**: whether the words in the question turn up together anywhere. A very specific word means grep; words that exist in the corpus mean BM25; words that do not mean the embedding. Then it **reads five documents**, adds their words to the query (keeping the original), and asks again.'}});
  F.push({shapes:caps(mk(true), {cap:{zh:'紫色＝上面那個迴圈',
                                      en:'purple = the loop above'}}),
          line:12, view:VIEW,
          panels:[{lbl:'rare', chips:[chip(R3(AGENT[2].agent), 'act')]},
                  {lbl:'plain', chips:[chip(R3(AGENT[0].agent), 'act')]},
                  {lbl:'paraphrase', chips:[chip(R3(AGENT[1].agent), 'dim')]}],
          msg:{zh:'識別碼那一欄 ' + R3(AGENT[2].agent) + '（BM25 是 ' + R3(AGENT[2].bm25) + '），用文件自己的字問 ' + R3(AGENT[0].agent) + '（BM25 ' + R3(AGENT[0].bm25) + '）。**recall 是從「讀」那一步來的**：它讀過的五份文件正是用你缺的那套字寫的。換句話說那一欄它只有 ' + R3(AGENT[1].agent) + '，比單純的 feedback 迴圈（' + R3(AGENT[1].feedback) + '）還差——因為路由把其中幾題送去了字面那一條。**它贏不是因為更聰明，是因為它會換工具。**',
               en:'On the identifier family ' + R3(AGENT[2].agent) + ' against BM25\'s ' + R3(AGENT[2].bm25) + '; on plain questions ' + R3(AGENT[0].agent) + ' against ' + R3(AGENT[0].bm25) + '. **The recall comes from the reading step**: the five documents it looked at are written in exactly the vocabulary the question was missing. On the middle family it gets only ' + R3(AGENT[1].agent) + ', below the plain feedback loop (' + R3(AGENT[1].feedback) + '), because the router sends a few of those questions down the lexical branch. **It wins not by being cleverer but by changing tools.**'}});
  return F.list;
}

/* ===================================================== tab 9: over-narrowing */
const CODE_NARROW = [
  '# the other half of the loop: look at where the first hits live',
  "folder = Counter(paths[i].split('/')[0] for i in seen).most_common(1)[0][0]",
  'ids = glob_filter(paths, folder)',
  'mask = np.full(len(docs), -1e9, dtype=np.float32)',
  'mask[ids] = 0.0',
  'scores = (dn.vectors @ dn.embed(query)) + mask      # search only in there',
  '',
  '# it is right %d%% of the time, and that is not enough'
];
function narrowFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'會縮小範圍的 agent 救不回來',
                          en:'an agent that narrows cannot recover'},
               {c:COL.tealL, fs:.31}));
  rowBars(sh, [
    {label:{zh:'讀完之後重新排序（不限範圍）', en:'re-rank after reading, no narrowing'},
     value:NARROW.wide, right:R3(NARROW.wide), sty:'ok'},
    {label:{zh:'縮到那個資料夾再找', en:'narrow to that folder'},
     value:NARROW.narrowed, right:R3(NARROW.narrowed), sty:'bad',
     far:'the folder is right ' + PCT(NARROW.folder_right) + ' of the time'}],
    {y0:2.30, dy:1.35, x0:3.95, w:2.6, top:1});
  F.push({shapes:caps(sh, {cap:{zh:'同一個迴圈，差別只在有沒有把搜尋範圍縮掉',
                                en:'the same loop; the only difference is whether it narrows the search space'}}),
          line:5, view:VIEW,
          panels:[{lbl:'wide', chips:[chip(R3(NARROW.wide), 'ok')]},
                  {lbl:'narrowed', chips:[chip(R3(NARROW.narrowed), 'bad')]},
                  {lbl:'folder right', chips:[chip(PCT(NARROW.folder_right), 'dim')]}],
          msg:{zh:'迴圈的另一半才是會咬人的那半。「看第一批結果落在哪個資料夾，然後只在那裡找」聽起來很合理，而且那個資料夾有 ' + PCT(NARROW.folder_right) + ' 的機率是對的——**但這是賭兩次**：就算猜對，那題的答案也只有 ' + PCT(NARROW.reachable) + ' 真的放在那裡（一份由兩個主題寫成的文件只會被歸到其中一個底下）。兩個加起來：' + R3(NARROW.wide) + ' → ' + R3(NARROW.narrowed) + '。範圍外的東西不是被排到後面，是直接消失。**縮小範圍的錯誤是不可逆的，重新排序的錯誤是可逆的。**',
               en:'The other half of the loop is the half that bites. "Look at which folder the first hits live in, then search only there" sounds reasonable, and the folder is right ' + PCT(NARROW.folder_right) + ' of the time - **but it is a bet twice over**: even when it is right, only ' + PCT(NARROW.reachable) + ' of that question\'s answers are filed there, because a document written from two topics is filed under one of them. Together: ' + R3(NARROW.wide) + ' → ' + R3(NARROW.narrowed) + '. What is outside the folder is not ranked lower, it is gone. **Narrowing errors are irreversible; re-ranking errors are not.**'}});
  return F.list;
}

/* ================================================================ meta */
const DAY_META = {
  title: {zh:'BM25、hybrid、rerank', en:'BM25, hybrid search and reranking'},
  sub: {zh:'檢索是一個工具，不是一個索引　·　右邊的程式碼就是 retrieval.py／Retrieval.ipynb 裡實際在跑的那一份',
        en:'retrieval is a tool, not an index  ·  the code on the right is what retrieval.py / Retrieval.ipynb actually runs'},
  tabs: [
    {id:'index', label:{zh:'倒排索引', en:'the inverted index'},
     stage:{zh:'字 → 哪些文件，加上三個對「數字數」的修正',
            en:'word to documents, plus three corrections to counting words'},
     view:VIEW, code:CODE_INDEX, build:indexFrames,
     idea:{zh:NUM(CFG.docs) + ' 份文件、' + NUM(CFG.postings) + ' 筆 posting、' + CFG.postings_mb + ' MB。查詢只碰自己那幾個字的清單。BM25 ＝ idf ＋ tf 飽和(k1=' + CFG.k1 + ') ＋ 長度正規化(b=' + CFG.b + ')。',
           en:NUM(CFG.docs) + ' documents, ' + NUM(CFG.postings) + ' postings, ' + CFG.postings_mb + ' MB. A query only touches the lists of its own words. BM25 = idf + tf saturation (k1 = ' + CFG.k1 + ') + length normalisation (b = ' + CFG.b + ').'},
     legend:[['#3fe0dd', {zh:'postings 清單', en:'the postings list'}],
             ['#ff9736', {zh:'被拆開來看的那一份', en:'the document taken apart'}]]},
    {id:'knobs', label:{zh:'兩個修正', en:'the corrections'},
     stage:{zh:'cosine → BM25 的距離，全在 idf 與 b 上',
            en:'the distance from cosine to BM25 is idf and b'},
     view:VIEW, code:CODE_KNOBS, build:knobFrames,
     idea:{zh:'tf-idf cosine ' + R3(COSINE) + ' → BM25 ' + R3(FAM[0].bm25) + '。b = 0（不管長度）掉到 ' + R3(KNOBS[4].recall) + '，跟 Day 65 的長度偏誤是同一件事。',
           en:'tf-idf cosine ' + R3(COSINE) + ' becomes BM25 ' + R3(FAM[0].bm25) + '. b = 0, which ignores length, drops to ' + R3(KNOBS[4].recall) + ' - the same length bias Day 65 found in a dot product.'},
     legend:[['#ff5c5c', {zh:'沒有修正', en:'no corrections'}],
             ['#ff9736', {zh:'出貨的預設值', en:'the shipped defaults'}]]},
    {id:'families', label:{zh:'三種問法', en:'three ways of asking'},
     stage:{zh:'同一批文件，換問法就換贏家',
            en:'one corpus; change the question and the winner changes'},
     view:VIEW, code:CODE_FAM, build:famFrames,
     idea:{zh:'BM25 ' + R3(FAM[0].bm25) + '／' + R3(FAM[1].bm25) + '／' + R3(FAM[2].bm25) + '，embedding ' + R3(FAM[0].dense) + '／' + R3(FAM[1].dense) + '／' + R3(FAM[2].dense) + '。**只回報一個平均數的評估，等於把這張表抹掉了。**',
           en:'BM25 scores ' + R3(FAM[0].bm25) + ' / ' + R3(FAM[1].bm25) + ' / ' + R3(FAM[2].bm25) + ' and the embedding ' + R3(FAM[0].dense) + ' / ' + R3(FAM[1].dense) + ' / ' + R3(FAM[2].dense) + '. **An evaluation that reports one average has erased this table.**'},
     legend:[['#ff9736', {zh:'BM25', en:'BM25'}],
             ['#3fe0dd', {zh:'embedding', en:'the embedding'}],
             ['#ff5c5c', {zh:'grep（沒有排名）', en:'grep, with no ranking'}]]},
    {id:'fusion', label:{zh:'混合', en:'fusing them'},
     stage:{zh:'沒有一個權重對三種問法都對',
            en:'no weight is right for all three families'},
     view:VIEW, code:CODE_FUSE, build:fuseFrames,
     idea:{zh:'最佳權重分別是 w=0.5／w=0／w=1；RRF 在第一種是最好（' + R3(FUSION[0].rrf) + '）、在識別碼那種是最差（' + R3(FUSION[2].rrf) + '）。',
           en:'The best weight is w = 0.5, w = 0 and w = 1 respectively; RRF is the best column on the first family (' + R3(FUSION[0].rrf) + ') and the worst on the identifier family (' + R3(FUSION[2].rrf) + ').'},
     legend:[['#3fe0dd', {zh:'plain', en:'plain'}],
             ['#ff9736', {zh:'paraphrase', en:'paraphrase'}],
             ['#ff5c5c', {zh:'rare', en:'rare'}]]},
    {id:'rerank', label:{zh:'rerank 的兩條鐵律', en:'the two rules of reranking'},
     stage:{zh:'不可能超過名單，而且要第二個模型真的比較強',
            en:'never beats the shortlist, and only helps if the second model is better'},
     view:VIEW, code:CODE_RERANK, build:rerankFrames,
     idea:{zh:'名單 10 → ' + R3(RERANK[0].reranked) + '（白花錢）；名單 200 → ' + R3(RERANK[4].reranked) + '，天花板是 ' + R3(RERANK[4].ceiling) + '。換一種問法則是 ' + R3(RERANK_PLAIN[0].first_stage) + ' → ' + R3(RERANK_PLAIN[2].reranked) + '。',
           en:'A shortlist of 10 gives ' + R3(RERANK[0].reranked) + ' (pure cost); 200 gives ' + R3(RERANK[4].reranked) + ' against a ceiling of ' + R3(RERANK[4].ceiling) + '. On the other family the same code goes ' + R3(RERANK_PLAIN[0].first_stage) + ' → ' + R3(RERANK_PLAIN[2].reranked) + '.'},
     legend:[['#8fa3ac', {zh:'名單自己的 recall（天花板）', en:'the shortlist\'s own recall'}],
             ['#ff9736', {zh:'重排之後', en:'after reranking'}]]},
    {id:'budget', label:{zh:'context 預算', en:'the context budget'},
     stage:{zh:'reranker 真正的工作是讓你敢貼得更少',
            en:'a reranker\'s real job is making it safe to paste less'},
     view:VIEW, code:CODE_BUDGET, build:budgetFrames,
     idea:{zh:'前 10 份 ＝ ' + NUM(BUDGET[0].tokens) + ' tokens；只貼 3 份 ＝ ' + NUM(BUDGET[1].tokens) + '（recall ' + R3(BUDGET[0].recall) + ' → ' + R3(BUDGET[1].recall) + '）；只貼那 3 份最相關的段落 ＝ ' + NUM(BUDGET[2].tokens) + '。',
           en:'The top ten cost ' + NUM(BUDGET[0].tokens) + ' tokens; three documents cost ' + NUM(BUDGET[1].tokens) + ' (recall ' + R3(BUDGET[0].recall) + ' → ' + R3(BUDGET[1].recall) + '); the best passage of those three costs ' + NUM(BUDGET[2].tokens) + '.'},
     legend:[['#ff5c5c', {zh:'整份貼十份', en:'ten whole documents'}],
             ['#ff9736', {zh:'少貼一點', en:'pasting less'}]]},
    {id:'chunk', label:{zh:'切塊', en:'chunking'},
     stage:{zh:'索引的單位改了，帳也改了',
            en:'change the unit you index and the bill changes with it'},
     view:VIEW, code:CODE_CHUNK, build:chunkFrames,
     idea:{zh:NUM(CHUNK[0].entries) + ' → ' + NUM(CHUNK[1].entries) + ' 條目、' + CHUNK[0].postings_mb + ' → ' + CHUNK[1].postings_mb + ' MB，recall ' + R3(CHUNK[0].recall) + ' → ' + R3(CHUNK[1].recall) + '；contextual chunk 贏回到 ' + R3(CHUNK[2].recall) + '。**要自己量。**',
           en:NUM(CHUNK[0].entries) + ' entries become ' + NUM(CHUNK[1].entries) + ', ' + CHUNK[0].postings_mb + ' MB becomes ' + CHUNK[1].postings_mb + ' MB, and recall goes ' + R3(CHUNK[0].recall) + ' → ' + R3(CHUNK[1].recall) + '; contextual chunks win part of it back at ' + R3(CHUNK[2].recall) + '. **Measure it on your own corpus.**'},
     legend:[['#3fe0dd', {zh:'一份文件一條', en:'one entry per document'}],
             ['#ff5c5c', {zh:'一塊一條', en:'one per chunk'}],
             ['#ff9736', {zh:'塊 ＋ 文件大意', en:'chunk plus the document\'s gist'}]]},
    {id:'agent', label:{zh:'當成工具用', en:'retrieval as a tool'},
     stage:{zh:'選工具、讀五份、再問一次',
            en:'pick the tool, read five, ask again'},
     view:VIEW, code:CODE_AGENT, build:agentFrames,
     idea:{zh:'identifier ' + R3(AGENT[2].agent) + '（BM25 ' + R3(AGENT[2].bm25) + '）、plain ' + R3(AGENT[0].agent) + '、paraphrase ' + R3(AGENT[1].agent) + '。**沒有新演算法，只有換工具與讀。**',
           en:'The identifier family ' + R3(AGENT[2].agent) + ' against BM25\'s ' + R3(AGENT[2].bm25) + ', plain ' + R3(AGENT[0].agent) + ', paraphrase ' + R3(AGENT[1].agent) + '. **No new algorithm - just picking a tool and reading.**'},
     legend:[['#ff9736', {zh:'BM25', en:'BM25'}],
             ['#3fe0dd', {zh:'embedding', en:'the embedding'}],
             ['#c7a6ff', {zh:'這個迴圈', en:'the loop'}]]},
    {id:'narrow', label:{zh:'縮太小', en:'narrowing too far'},
     stage:{zh:'猜錯資料夾就再也回不去了',
            en:'guess the folder wrong and the answer is gone'},
     view:VIEW, code:CODE_NARROW, build:narrowFrames,
     idea:{zh:'資料夾猜對 ' + PCT(NARROW.folder_right) + ' 仍然不夠：' + R3(NARROW.wide) + ' → ' + R3(NARROW.narrowed) + '。**縮範圍的錯是不可逆的，重排的錯不是。**',
           en:'Getting the folder right ' + PCT(NARROW.folder_right) + ' of the time is still not enough: ' + R3(NARROW.wide) + ' → ' + R3(NARROW.narrowed) + '. **Narrowing errors are irreversible; re-ranking errors are not.**'},
     legend:[['#3fe0dd', {zh:'不縮範圍', en:'no narrowing'}],
             ['#ff5c5c', {zh:'縮到那個資料夾', en:'narrowed to the folder'}]]}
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
