// DAY: 72
// TITLE_ZH: Multi-armed bandit：要花多少代價去試沒試過的那個
// TITLE_EN: Multi-armed bandits: how much to spend finding out
// SUB_ZH: 十台吃角子老虎，每台中獎機率你都不知道。沒有狀態、沒有轉移，剩下的唯一決定就是「要花多少去試」——而因為這份程式知道正確答案（agent 不知道），每個決定的代價都可以精確算出來。從純貪婪會卡死 87% 的 run，到 UCB 與 Thompson 把 regret 的成長從「翻倍」壓到「1.3 倍」。
// SUB_EN: Ten slot machines with payout probabilities you do not know. No state, no transitions - the only decision left is how much to spend finding out, and because this file knows the answer (the agent does not) the cost of every decision is exactly measurable. From pure greedy getting stuck in 87% of runs, to UCB and Thompson turning regret that doubles into regret that grows 1.3x.
// FOLDER: day%2072%20-%20multi-armed%20bandits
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
const PCT2 = x => (Math.round(x * 10000) / 100) + '%';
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
const ARMS = [0.5, 0.45, 0.42, 0.4, 0.38, 0.35, 0.32, 0.3, 0.25, 0.2];
const BEST = 0;
const MU_STAR = 0.5;
const GAP = [0.0, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3];
const GREEDY_TRACE = [{"t": 1, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]}, {"t": 2, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 2, 0, 0, 0, 0, 0, 0, 0]}, {"t": 3, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.333, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 3, 0, 0, 0, 0, 0, 0, 0]}, {"t": 4, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 4, 0, 0, 0, 0, 0, 0, 0]}, {"t": 5, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 5, 0, 0, 0, 0, 0, 0, 0]}, {"t": 6, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.333, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 6, 0, 0, 0, 0, 0, 0, 0]}, {"t": 7, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.429, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 7, 0, 0, 0, 0, 0, 0, 0]}, {"t": 8, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 8, 0, 0, 0, 0, 0, 0, 0]}, {"t": 9, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.333, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 9, 0, 0, 0, 0, 0, 0, 0]}, {"t": 10, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 10, 0, 0, 0, 0, 0, 0, 0]}, {"t": 11, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.364, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 11, 0, 0, 0, 0, 0, 0, 0]}, {"t": 12, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.333, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 12, 0, 0, 0, 0, 0, 0, 0]}, {"t": 13, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.385, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 13, 0, 0, 0, 0, 0, 0, 0]}, {"t": 14, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.429, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 14, 0, 0, 0, 0, 0, 0, 0]}, {"t": 15, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 15, 0, 0, 0, 0, 0, 0, 0]}, {"t": 16, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.438, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 16, 0, 0, 0, 0, 0, 0, 0]}, {"t": 17, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.471, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 17, 0, 0, 0, 0, 0, 0, 0]}, {"t": 18, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 18, 0, 0, 0, 0, 0, 0, 0]}, {"t": 19, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.526, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 19, 0, 0, 0, 0, 0, 0, 0]}, {"t": 20, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 20, 0, 0, 0, 0, 0, 0, 0]}, {"t": 21, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.571, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 21, 0, 0, 0, 0, 0, 0, 0]}, {"t": 22, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.591, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 22, 0, 0, 0, 0, 0, 0, 0]}, {"t": 23, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.565, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 23, 0, 0, 0, 0, 0, 0, 0]}, {"t": 24, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.583, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 24, 0, 0, 0, 0, 0, 0, 0]}, {"t": 25, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.56, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 25, 0, 0, 0, 0, 0, 0, 0]}, {"t": 26, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.538, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 26, 0, 0, 0, 0, 0, 0, 0]}, {"t": 27, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.519, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 27, 0, 0, 0, 0, 0, 0, 0]}, {"t": 28, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.536, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 28, 0, 0, 0, 0, 0, 0, 0]}, {"t": 29, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.552, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 29, 0, 0, 0, 0, 0, 0, 0]}, {"t": 30, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.533, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 30, 0, 0, 0, 0, 0, 0, 0]}, {"t": 31, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.516, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 31, 0, 0, 0, 0, 0, 0, 0]}, {"t": 32, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 32, 0, 0, 0, 0, 0, 0, 0]}, {"t": 33, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.515, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 33, 0, 0, 0, 0, 0, 0, 0]}, {"t": 34, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.529, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 34, 0, 0, 0, 0, 0, 0, 0]}, {"t": 35, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.543, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 35, 0, 0, 0, 0, 0, 0, 0]}, {"t": 36, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.528, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 36, 0, 0, 0, 0, 0, 0, 0]}, {"t": 37, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.541, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 37, 0, 0, 0, 0, 0, 0, 0]}, {"t": 38, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.526, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 38, 0, 0, 0, 0, 0, 0, 0]}, {"t": 39, "arm": 2, "reward": 0.0, "Q": [0.0, 0.0, 0.513, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 39, 0, 0, 0, 0, 0, 0, 0]}, {"t": 40, "arm": 2, "reward": 1.0, "Q": [0.0, 0.0, 0.525, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "N": [0, 0, 40, 0, 0, 0, 0, 0, 0, 0]}];
const GREEDY = {"stuck": 0.866, "optimal": 0.134, "regret": 370.3};
const UB = {"t": 120, "runs": 400, "n": [29.8, 20.4, 14.6, 13.9, 9.9, 9.1, 6.7, 6.6, 5.2, 3.9], "q": [0.347, 0.289, 0.246, 0.246, 0.203, 0.199, 0.159, 0.166, 0.139, 0.103], "bonus": [0.218, 0.261, 0.29, 0.292, 0.326, 0.325, 0.361, 0.352, 0.374, 0.401], "bounds": [0.565, 0.55, 0.536, 0.538, 0.529, 0.524, 0.52, 0.518, 0.513, 0.504], "spread_of_means": 0.061, "spread_in_a_run": 0.148};
const UCB_SNAPS = [{"t": 10, "n": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], "q": [0.475, 0.46, 0.415, 0.417, 0.33, 0.34, 0.328, 0.305, 0.278, 0.198], "bonus": [0.455, 0.455, 0.455, 0.455, 0.455, 0.455, 0.455, 0.455, 0.455, 0.455]}, {"t": 40, "n": [6.9, 5.9, 5.1, 4.5, 3.6, 3.4, 3.1, 2.9, 2.5, 2.0], "q": [0.278, 0.243, 0.198, 0.203, 0.148, 0.153, 0.138, 0.126, 0.112, 0.078], "bonus": [0.22, 0.237, 0.255, 0.27, 0.303, 0.315, 0.328, 0.336, 0.362, 0.403]}, {"t": 300, "n": [109.9, 57.2, 33.3, 29.7, 20.6, 15.9, 10.6, 10.1, 7.4, 5.2], "q": [0.387, 0.31, 0.25, 0.245, 0.216, 0.199, 0.163, 0.162, 0.141, 0.103], "bonus": [0.068, 0.095, 0.124, 0.131, 0.158, 0.18, 0.22, 0.225, 0.263, 0.315]}];
const UCB_SWEEP = [{"c": 0.2, "regret": 88.3}, {"c": 0.3, "regret": 67.1}, {"c": 0.5, "regret": 89.0}, {"c": 1.0, "regret": 198.6}, {"c": 1.41, "regret": 254.5}, {"c": 2.0, "regret": 300.9}];
const POSTERIORS = [{"t": 20, "xs": [0.0, 0.016666666666666666, 0.03333333333333333, 0.05, 0.06666666666666667, 0.08333333333333333, 0.1, 0.11666666666666667, 0.13333333333333333, 0.15, 0.16666666666666666, 0.18333333333333332, 0.2, 0.21666666666666667, 0.23333333333333334, 0.25, 0.26666666666666666, 0.2833333333333333, 0.3, 0.31666666666666665, 0.3333333333333333, 0.35, 0.36666666666666664, 0.38333333333333336, 0.4, 0.4166666666666667, 0.43333333333333335, 0.45, 0.4666666666666667, 0.48333333333333334, 0.5, 0.5166666666666667, 0.5333333333333333, 0.55, 0.5666666666666667, 0.5833333333333334, 0.6, 0.6166666666666667, 0.6333333333333333, 0.65, 0.6666666666666666, 0.6833333333333333, 0.7, 0.7166666666666667, 0.7333333333333333, 0.75, 0.7666666666666667, 0.7833333333333333, 0.8, 0.8166666666666667, 0.8333333333333334, 0.85, 0.8666666666666667, 0.8833333333333333, 0.9, 0.9166666666666666, 0.9333333333333333, 0.95, 0.9666666666666667, 0.9833333333333333, 1.0], "curves": [{"arm": 0, "n": 1, "pdf": [0.0, 0.033, 0.067, 0.1, 0.133, 0.167, 0.2, 0.233, 0.267, 0.3, 0.333, 0.367, 0.4, 0.433, 0.467, 0.5, 0.533, 0.567, 0.6, 0.633, 0.667, 0.7, 0.733, 0.767, 0.8, 0.833, 0.867, 0.9, 0.933, 0.967, 1.0, 1.033, 1.067, 1.1, 1.133, 1.167, 1.2, 1.233, 1.267, 1.3, 1.333, 1.367, 1.4, 1.433, 1.467, 1.5, 1.533, 1.567, 1.6, 1.633, 1.667, 1.7, 1.733, 1.767, 1.8, 1.833, 1.867, 1.9, 1.933, 1.967, 2.0]}, {"arm": 4, "n": 2, "pdf": [0.0, 0.098, 0.193, 0.285, 0.373, 0.458, 0.54, 0.618, 0.693, 0.765, 0.833, 0.898, 0.96, 1.018, 1.073, 1.125, 1.173, 1.218, 1.26, 1.298, 1.333, 1.365, 1.393, 1.418, 1.44, 1.458, 1.473, 1.485, 1.493, 1.498, 1.5, 1.498, 1.493, 1.485, 1.473, 1.458, 1.44, 1.418, 1.393, 1.365, 1.333, 1.298, 1.26, 1.218, 1.173, 1.125, 1.073, 1.018, 0.96, 0.898, 0.833, 0.765, 0.693, 0.618, 0.54, 0.458, 0.373, 0.285, 0.193, 0.098, 0.0]}, {"arm": 9, "n": 1, "pdf": [2.0, 1.967, 1.933, 1.9, 1.867, 1.833, 1.8, 1.767, 1.733, 1.7, 1.667, 1.633, 1.6, 1.567, 1.533, 1.5, 1.467, 1.433, 1.4, 1.367, 1.333, 1.3, 1.267, 1.233, 1.2, 1.167, 1.133, 1.1, 1.067, 1.033, 1.0, 0.967, 0.933, 0.9, 0.867, 0.833, 0.8, 0.767, 0.733, 0.7, 0.667, 0.633, 0.6, 0.567, 0.533, 0.5, 0.467, 0.433, 0.4, 0.367, 0.333, 0.3, 0.267, 0.233, 0.2, 0.167, 0.133, 0.1, 0.067, 0.033, 0.0]}]}, {"t": 100, "xs": [0.0, 0.016666666666666666, 0.03333333333333333, 0.05, 0.06666666666666667, 0.08333333333333333, 0.1, 0.11666666666666667, 0.13333333333333333, 0.15, 0.16666666666666666, 0.18333333333333332, 0.2, 0.21666666666666667, 0.23333333333333334, 0.25, 0.26666666666666666, 0.2833333333333333, 0.3, 0.31666666666666665, 0.3333333333333333, 0.35, 0.36666666666666664, 0.38333333333333336, 0.4, 0.4166666666666667, 0.43333333333333335, 0.45, 0.4666666666666667, 0.48333333333333334, 0.5, 0.5166666666666667, 0.5333333333333333, 0.55, 0.5666666666666667, 0.5833333333333334, 0.6, 0.6166666666666667, 0.6333333333333333, 0.65, 0.6666666666666666, 0.6833333333333333, 0.7, 0.7166666666666667, 0.7333333333333333, 0.75, 0.7666666666666667, 0.7833333333333333, 0.8, 0.8166666666666667, 0.8333333333333334, 0.85, 0.8666666666666667, 0.8833333333333333, 0.9, 0.9166666666666666, 0.9333333333333333, 0.95, 0.9666666666666667, 0.9833333333333333, 1.0], "curves": [{"arm": 0, "n": 16, "pdf": [0.0, 0.0, 0.0, 0.0, 0.001, 0.002, 0.008, 0.019, 0.04, 0.077, 0.135, 0.219, 0.334, 0.484, 0.67, 0.891, 1.144, 1.422, 1.716, 2.017, 2.313, 2.592, 2.841, 3.05, 3.211, 3.316, 3.362, 3.347, 3.273, 3.144, 2.968, 2.751, 2.506, 2.24, 1.966, 1.692, 1.427, 1.179, 0.952, 0.751, 0.578, 0.433, 0.315, 0.222, 0.151, 0.099, 0.062, 0.037, 0.021, 0.011, 0.005, 0.002, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {"arm": 4, "n": 6, "pdf": [0.0, 0.027, 0.102, 0.214, 0.354, 0.515, 0.689, 0.87, 1.053, 1.233, 1.407, 1.57, 1.72, 1.856, 1.975, 2.076, 2.159, 2.224, 2.269, 2.296, 2.305, 2.296, 2.271, 2.231, 2.177, 2.111, 2.033, 1.946, 1.85, 1.748, 1.641, 1.53, 1.416, 1.302, 1.189, 1.077, 0.968, 0.862, 0.761, 0.666, 0.576, 0.493, 0.417, 0.348, 0.286, 0.231, 0.183, 0.142, 0.108, 0.079, 0.056, 0.038, 0.025, 0.015, 0.009, 0.004, 0.002, 0.001, 0.0, 0.0, 0.0]}, {"arm": 9, "n": 7, "pdf": [0.0, 0.844, 1.523, 2.058, 2.468, 2.769, 2.976, 3.104, 3.164, 3.168, 3.126, 3.046, 2.936, 2.803, 2.653, 2.492, 2.323, 2.15, 1.977, 1.805, 1.639, 1.478, 1.325, 1.181, 1.045, 0.919, 0.803, 0.698, 0.601, 0.515, 0.437, 0.369, 0.308, 0.256, 0.21, 0.171, 0.138, 0.11, 0.086, 0.067, 0.051, 0.039, 0.029, 0.021, 0.015, 0.01, 0.007, 0.005, 0.003, 0.002, 0.001, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]}, {"t": 600, "xs": [0.0, 0.016666666666666666, 0.03333333333333333, 0.05, 0.06666666666666667, 0.08333333333333333, 0.1, 0.11666666666666667, 0.13333333333333333, 0.15, 0.16666666666666666, 0.18333333333333332, 0.2, 0.21666666666666667, 0.23333333333333334, 0.25, 0.26666666666666666, 0.2833333333333333, 0.3, 0.31666666666666665, 0.3333333333333333, 0.35, 0.36666666666666664, 0.38333333333333336, 0.4, 0.4166666666666667, 0.43333333333333335, 0.45, 0.4666666666666667, 0.48333333333333334, 0.5, 0.5166666666666667, 0.5333333333333333, 0.55, 0.5666666666666667, 0.5833333333333334, 0.6, 0.6166666666666667, 0.6333333333333333, 0.65, 0.6666666666666666, 0.6833333333333333, 0.7, 0.7166666666666667, 0.7333333333333333, 0.75, 0.7666666666666667, 0.7833333333333333, 0.8, 0.8166666666666667, 0.8333333333333334, 0.85, 0.8666666666666667, 0.8833333333333333, 0.9, 0.9166666666666666, 0.9333333333333333, 0.95, 0.9666666666666667, 0.9833333333333333, 1.0], "curves": [{"arm": 0, "n": 154, "pdf": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.002, 0.013, 0.058, 0.212, 0.636, 1.571, 3.227, 5.537, 7.966, 9.638, 9.822, 8.435, 6.099, 3.706, 1.887, 0.802, 0.282, 0.082, 0.019, 0.004, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {"arm": 4, "n": 22, "pdf": [0.0, 0.0, 0.0, 0.001, 0.008, 0.03, 0.081, 0.179, 0.343, 0.585, 0.909, 1.309, 1.767, 2.256, 2.745, 3.199, 3.588, 3.885, 4.073, 4.143, 4.096, 3.942, 3.698, 3.383, 3.022, 2.635, 2.245, 1.868, 1.519, 1.206, 0.935, 0.708, 0.522, 0.375, 0.263, 0.179, 0.118, 0.075, 0.047, 0.028, 0.016, 0.009, 0.005, 0.002, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}, {"arm": 9, "n": 19, "pdf": [0.0, 0.005, 0.058, 0.224, 0.544, 1.014, 1.596, 2.234, 2.864, 3.428, 3.882, 4.198, 4.364, 4.383, 4.27, 4.047, 3.739, 3.376, 2.981, 2.578, 2.186, 1.817, 1.482, 1.187, 0.933, 0.72, 0.545, 0.405, 0.295, 0.211, 0.148, 0.101, 0.068, 0.045, 0.029, 0.018, 0.011, 0.006, 0.004, 0.002, 0.001, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}]}];
const EPS = [{"eps": 0.0, "regret_200": 25.1, "regret_3000": 376.1, "regret_12000": 1504.1, "optimal_end": 0.133}, {"eps": 0.02, "regret_200": 22.0, "regret_3000": 162.9, "regret_12000": 385.4, "optimal_end": 0.716}, {"eps": 0.05, "regret_200": 19.5, "regret_3000": 128.7, "regret_12000": 298.3, "optimal_end": 0.82}, {"eps": 0.1, "regret_200": 18.1, "regret_3000": 121.6, "regret_12000": 307.5, "optimal_end": 0.843}, {"eps": 0.2, "regret_200": 17.8, "regret_3000": 138.9, "regret_12000": 420.2, "optimal_end": 0.804}, {"eps": 0.5, "regret_200": 21.7, "regret_3000": 241.0, "regret_12000": 889.3, "optimal_end": 0.551}];
const CHECKS = [200, 3000, 12000];
const BEST_EPS = [{"eps": 0.2, "regret": 17.8, "spread_inside": 1.24, "cost_of_0.20": 1.0, "cost_of_0.05": 1.1}, {"eps": 0.1, "regret": 121.6, "spread_inside": 1.34, "cost_of_0.20": 1.14, "cost_of_0.05": 1.06}, {"eps": 0.05, "regret": 298.3, "spread_inside": 1.41, "cost_of_0.20": 1.41, "cost_of_0.05": 1.0}];
const ROWS = [{"policy": "random", "regret": 429.0, "optimal_end": 0.098, "worse_on_top": 0.879, "growth": 2.0}, {"policy": "greedy", "regret": 370.3, "optimal_end": 0.134, "worse_on_top": 0.866, "growth": 2.0}, {"policy": "optimistic q0=1.0 a=0.05", "regret": 162.6, "optimal_end": 0.613, "worse_on_top": 0.194, "growth": 1.48}, {"policy": "eps-greedy eps=0.10", "regret": 119.7, "optimal_end": 0.702, "worse_on_top": 0.292, "growth": 1.59}, {"policy": "eps-decay eps=1.00", "regret": 121.9, "optimal_end": 0.584, "worse_on_top": 0.453, "growth": 1.66}, {"policy": "ucb c=0.3", "regret": 61.7, "optimal_end": 0.875, "worse_on_top": 0.146, "growth": 1.3}, {"policy": "thompson", "regret": 105.2, "optimal_end": 0.86, "worse_on_top": 0.051, "growth": 1.32}];
const CURVES = [{"label": "random", "policy": "random", "y": [0.1, 8.7, 17.2, 25.8, 34.4, 43.0, 51.6, 60.2, 68.8, 77.3, 85.9, 94.4, 103.1, 111.6, 120.2, 128.8, 137.3, 145.9, 154.5, 163.0, 171.6, 180.2, 188.8, 197.3, 205.9, 214.5, 223.0, 231.6, 240.2, 248.7, 257.3, 265.9, 274.5, 283.0, 291.6, 300.3, 308.8, 317.4, 326.0, 334.6, 343.2, 351.7, 360.3, 368.9, 377.5, 386.1, 394.7, 403.3, 411.9, 420.5]}, {"label": "greedy", "policy": "greedy", "y": [0.1, 7.6, 15.0, 22.4, 29.8, 37.2, 44.6, 52.0, 59.4, 66.8, 74.2, 81.6, 89.0, 96.4, 103.8, 111.3, 118.7, 126.1, 133.5, 140.9, 148.3, 155.7, 163.1, 170.5, 177.9, 185.3, 192.7, 200.1, 207.5, 214.9, 222.3, 229.7, 237.1, 244.5, 251.9, 259.3, 266.7, 274.1, 281.5, 288.9, 296.4, 303.8, 311.2, 318.6, 326.0, 333.4, 340.8, 348.2, 355.6, 363.0]}, {"label": "optimistic q0=1.0 a=0.05", "policy": "optimistic", "y": [0.1, 7.9, 15.5, 22.7, 29.6, 35.9, 42.0, 47.7, 52.8, 57.6, 62.3, 66.5, 70.4, 74.1, 77.7, 81.3, 84.7, 87.9, 90.9, 93.9, 96.9, 99.7, 102.3, 105.1, 107.6, 110.1, 112.5, 114.8, 117.1, 119.4, 121.7, 124.0, 126.2, 128.3, 130.5, 132.6, 134.8, 136.9, 138.9, 140.9, 142.9, 144.8, 146.8, 148.8, 150.9, 152.9, 154.9, 156.9, 158.9, 160.8]}, {"label": "eps-greedy eps=0.10", "policy": "eps-greedy", "y": [0.1, 7.0, 12.4, 17.1, 21.2, 25.0, 28.5, 31.8, 35.0, 38.0, 40.9, 43.6, 46.3, 48.9, 51.4, 53.9, 56.3, 58.6, 60.8, 63.0, 65.2, 67.3, 69.4, 71.4, 73.4, 75.4, 77.3, 79.3, 81.2, 83.1, 85.0, 86.9, 88.7, 90.6, 92.4, 94.2, 96.0, 97.8, 99.6, 101.3, 103.0, 104.8, 106.5, 108.3, 109.9, 111.6, 113.2, 114.9, 116.5, 118.1]}, {"label": "eps-decay eps=1.00", "policy": "eps-decay", "y": [0.1, 6.7, 11.6, 15.8, 19.6, 23.1, 26.5, 29.7, 32.7, 35.5, 38.3, 41.0, 43.6, 46.1, 48.6, 51.0, 53.4, 55.7, 58.0, 60.3, 62.5, 64.8, 67.0, 69.2, 71.4, 73.6, 75.7, 77.9, 80.0, 82.0, 84.1, 86.1, 88.1, 90.1, 92.1, 94.1, 96.1, 98.0, 99.9, 101.8, 103.8, 105.6, 107.5, 109.4, 111.2, 113.0, 114.8, 116.6, 118.4, 120.2]}, {"label": "ucb c=0.3", "policy": "ucb", "y": [0.0, 6.4, 11.2, 14.8, 17.9, 20.6, 22.9, 25.0, 27.0, 28.9, 30.7, 32.4, 34.0, 35.5, 36.8, 38.1, 39.2, 40.3, 41.3, 42.3, 43.2, 44.1, 45.0, 45.8, 46.7, 47.5, 48.3, 49.0, 49.7, 50.4, 51.1, 51.7, 52.3, 52.9, 53.4, 54.0, 54.6, 55.2, 55.8, 56.4, 56.9, 57.4, 57.9, 58.4, 58.9, 59.4, 59.9, 60.3, 60.8, 61.2]}, {"label": "thompson", "policy": "thompson", "y": [0.1, 7.5, 13.6, 19.2, 24.2, 28.8, 32.9, 36.8, 40.5, 43.9, 47.1, 50.1, 52.9, 55.7, 58.2, 60.6, 63.0, 65.2, 67.3, 69.4, 71.3, 73.2, 74.9, 76.6, 78.3, 79.8, 81.3, 82.7, 84.1, 85.4, 86.7, 87.9, 89.1, 90.2, 91.3, 92.3, 93.3, 94.3, 95.3, 96.2, 97.2, 98.1, 98.9, 99.8, 100.7, 101.5, 102.3, 103.1, 103.8, 104.5]}];
const CROSS = 1950;
const AT1000 = {"eps": 57.8, "ts": 64.4};
const DRIFT = [{"estimate": "sample average (1/n)", "world": "stationary", "reward_last_500": 0.4711, "optimal_end": 0.687}, {"estimate": "sample average (1/n)", "world": "drifting", "reward_last_500": 0.5624, "optimal_end": 0.494}, {"estimate": "constant step alpha=0.1", "world": "stationary", "reward_last_500": 0.4365, "optimal_end": 0.417}, {"estimate": "constant step alpha=0.1", "world": "drifting", "reward_last_500": 0.5824, "optimal_end": 0.584}];
const TEMP = [{"temperature": 0.02, "regret": 359.5, "optimal_end": 0.128}, {"temperature": 0.05, "regret": 196.8, "optimal_end": 0.36}, {"temperature": 0.1, "regret": 229.1, "optimal_end": 0.312}, {"temperature": 0.3, "regret": 355.8, "optimal_end": 0.155}, {"temperature": 1.0, "regret": 406.5, "optimal_end": 0.116}];

const PCT1b = x => (Math.round(x * 1000) / 10) + '%';
const ARMX = i => 0.70 + i * 0.90;
const ARMW = 0.74;

function armRow(sh, y, h, vals, top, sts, labs, fs){
  vals.forEach((v, i) => {
    const hh = Math.max(.04, h * v / top);
    sh.push(S.r(ARMX(i), y + h - hh, ARMW, hh, sts[i] || 'idle', null));
    if (labs && labs[i] != null)
      sh.push(fitT(ARMX(i) + ARMW / 2, y + h - hh - .18, labs[i],
                   {c:COL.grey, fs:fs || .20}));
  });
  return sh;
}

/* ================================================= tab 1: greedy locks in */
const CODE_GREEDY = [
  'elif policy in (\'greedy\', \'optimistic\'):',
  '    a = _argmax(Q, rng)',
  '...',
  'rows = np.arange(runs)',
  'p_win = mu[rows, a]',
  'r = (rng.random(runs) < p_win).astype(float)',
  '',
  'N[rows, a] += 1',
  'step = alpha if alpha is not None else 1.0 / N[rows, a]',
  'Q[rows, a] += step * (r - Q[rows, a])'
];
function greedyFrames(){
  const F = new Frames();
  const marks = [1, 2, 3, 5, 9, 16, 26, 40];
  marks.forEach(m => {
    const st = GREEDY_TRACE[m - 1];
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'純貪婪：前幾次拉霸就決定了整段 run',
                            en:'pure greedy: the first few pulls decide the whole run'},
                 {c:COL.tealL, fs:.30}));
    const top = Math.max(0.6, Math.max.apply(null, st.Q));
    const sts = st.Q.map((q, i) => i === st.arm ? 'hot'
                         : (st.N[i] > 0 ? 'ok' : 'ghost'));
    armRow(sh, 1.55, 2.3, st.Q, top, sts,
           st.Q.map((q, i) => (st.N[i] ? q.toFixed(2) : '-')));
    ARMS.forEach((a, i) => {
      sh.push(fitT(ARMX(i) + ARMW / 2, 4.10, 'pays ' + a.toFixed(2),
                   {c:i === BEST ? COL.tealL : COL.grey, fs:.19}));
      sh.push(fitT(ARMX(i) + ARMW / 2, 4.40, 'n=' + st.N[i],
                   {c:COL.grey, fs:.19}));
    });
    sh.push(fitT(4.9, 4.95, {zh:'第 ' + st.t + ' 次：拉了第 ' + (st.arm + 1) +
                                 ' 台，' + (st.reward ? '中了' : '沒中'),
                             en:'pull ' + st.t + ': machine ' + (st.arm + 1) +
                                 ', ' + (st.reward ? 'paid' : 'nothing')},
                 {c:COL.orangeL, fs:.27}));
    const tried = st.N.filter(x => x > 0).length;
    F.push({shapes:caps(sh, {cap:{zh:'長條是 agent 自己的估計值，不是真實機率',
                                  en:'the bars are the agent\'s own estimates, not the true rates'}}),
            line:0, view:VIEW,
            panels:[{lbl:'tried', chips:[chip(tried + ' / ' + ARMS.length, tried > 3 ? 'ok' : 'bad')]},
                    {lbl:'pull', chips:[chip(String(st.t), 'idle')]}],
            msg:m <= 3
              ? {zh:'所有估計值都從 0 開始，所以第一台**中了獎**的機器立刻變成「目前最好的」。貪婪只看估計值，於是它會一直回去拉那一台。',
                 en:'Every estimate starts at zero, so the first machine that **pays anything** instantly becomes the best one. Greedy only looks at estimates, so it keeps going back to that machine.'}
              : (tried <= 3
                 ? {zh:'到第 ' + st.t + ' 次為止只碰過 ' + tried + ' 台。只要目前這台的估計值還高過 0，其他 ' + (ARMS.length - tried) + ' 台連一次機會都沒有——它們的估計值永遠停在 0。',
                    en:'By pull ' + st.t + ' it has touched only ' + tried + ' machines. As long as the current one still estimates above 0, the other ' + (ARMS.length - tried) + ' never get a single chance - their estimates stay at zero forever.'}
                 : {zh:'**' + PCT1b(GREEDY.stuck) + ' 的 run 最後卡在比較差的機器上**（800 次模擬的平均），整段 3,000 次只有 ' + PCT1b(GREEDY.optimal_end) + ' 落在最好的那台，regret ' + GREEDY.regret + '。程式沒有壞：它做的正是被交代的事，**沒被交代的是「去確認一下」**。',
                    en:'**' + PCT1b(GREEDY.stuck) + ' of runs end up stuck on a worse machine** (averaged over 800 of them), only ' + PCT1b(GREEDY.optimal_end) + ' of 3,000 pulls land on the best one, and the regret is ' + GREEDY.regret + '. Nothing is broken: it is doing exactly what it was told, and **what it was never told is to check**.'}
                 )});
  });
  return F.list;
}

/* ================================================= tab 2: the epsilon knob */
const CODE_EPS = [
  'a = _argmax(Q, rng)',
  'explore = rng.random(runs) < eps',
  'a = np.where(explore, rng.integers(0, k, size=runs), a)'
];
function epsFrames(){
  const F = new Frames();
  CHECKS.forEach((T, k) => {
    const key = 'regret_' + T;
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'epsilon 的最佳值會隨著「要玩多久」移動',
                            en:'the best epsilon moves with how long you are going to play'},
                 {c:COL.tealL, fs:.29}));
    const vals = EPS.map(r => r[key]);
    const best = Math.min.apply(null, vals);
    const worst = Math.max.apply(null, vals);
    EPS.forEach((r, i) => {
      const y = 1.45 + i * .62;
      const isBest = r[key] === best;
      sh.push(fitT(2.15, y + .22, 'eps = ' + r.eps.toFixed(2),
                   {anchor:'end', c:isBest ? COL.tealL : COL.grey, fs:.25}));
      const w = Math.max(.08, 5.4 * r[key] / worst);
      sh.push(S.r(2.30, y, w, .44, isBest ? 'ok' : (r.eps === 0 || r.eps === 0.5 ? 'bad' : 'idle'), null));
      sh.push(fitT(2.42 + w, y + .22, r[key].toFixed(1) + (isBest ? '  <- cheapest' : ''),
                   {anchor:'start', c:isBest ? COL.tealL : COL.grey, fs:.23}));
    });
    const b = BEST_EPS[k];
    F.push({shapes:caps(sh, {cap:{zh:'同樣六次 run，只是讀在第 ' + NUM(T) + ' 拉的地方',
                                  en:'the same six runs, read at pull ' + NUM(T)}}),
            line:1, view:VIEW,
            panels:[{lbl:'horizon', chips:[chip(NUM(T), 'idle')]},
                    {lbl:'best eps', chips:[chip(b.eps.toFixed(2), 'ok')]}],
            msg:{zh:'玩 ' + NUM(T) + ' 次的話最便宜的是 **eps=' + b.eps.toFixed(2) + '**，但中間這段很平、哪一格贏會隨 seed 跳動，所以要看固定的一對：**eps=0.20 是最好的 ' + b['cost_of_0.20'].toFixed(2) + ' 倍、eps=0.05 是 ' + b['cost_of_0.05'].toFixed(2) + ' 倍**。' + (k === 0 ? '兩端都爛但理由不同：eps=0 就是上一頁的貪婪，eps=0.5 等於一半的拉霸永遠在亂試；此時合理區間只差 ' + b.spread_inside.toFixed(2) + ' 倍，幾乎看不出差別——短試跑調不出這個參數。' : '合理區間的差距已經拉開到 ' + b.spread_inside.toFixed(2) + ' 倍。'),
                 en:'Over ' + NUM(T) + ' pulls the cheapest cell is **eps=' + b.eps.toFixed(2) + '**, but the middle of this curve is flat and which cell wins moves with the seed, so read a fixed pair instead: **eps=0.20 costs ' + b['cost_of_0.20'].toFixed(2) + 'x the best here and eps=0.05 costs ' + b['cost_of_0.05'].toFixed(2) + 'x**. ' + (k === 0 ? 'Both ends are bad for different reasons: eps=0 is the previous tab, eps=0.5 throws half of every pull away; and the sensible range spans only ' + b.spread_inside.toFixed(2) + 'x here, almost nothing, which is why a short pilot run cannot tune this.' : 'The sensible range has widened to ' + b.spread_inside.toFixed(2) + 'x.')}});
  });
  return F.list;
}

/* ================================================= tab 3: UCB */
const CODE_UCB = [
  'bonus = np.where(N > 0,',
  '                 c * np.sqrt(np.log(t + 1) / np.maximum(N, 1)),',
  '                 np.inf)',
  'a = _argmax(Q + bonus, rng)'
];
function ucbFrames(){
  const F = new Frames();
  UCB_SNAPS.forEach((snap, k) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'UCB 的 bonus 就是「你還不知道多少」的寬度',
                            en:'the UCB bonus is the width of what you do not know'},
                 {c:COL.tealL, fs:.30}));
    const tot = snap.q.map((q, i) => q + snap.bonus[i]);
    const top = Math.max.apply(null, tot) * 1.05;
    const h = 2.5, y = 1.50;
    snap.q.forEach((q, i) => {
      const hq = h * q / top, hb = h * snap.bonus[i] / top;
      sh.push(S.r(ARMX(i), y + h - hq, ARMW, hq, 'ok', null));
      sh.push(S.r(ARMX(i), y + h - hq - hb, ARMW, hb, 'hot', null));
      sh.push(fitT(ARMX(i) + ARMW / 2, y + h - hq - hb - .18, tot[i].toFixed(2),
                   {c:i === tot.indexOf(Math.max.apply(null, tot)) ? COL.pale : COL.grey,
                    fs:.20}));
      sh.push(fitT(ARMX(i) + ARMW / 2, y + h + .26, 'pays ' + ARMS[i].toFixed(2),
                   {c:i === BEST ? COL.tealL : COL.grey, fs:.19}));
      sh.push(fitT(ARMX(i) + ARMW / 2, y + h + .54, 'n=' + snap.n[i],
                   {c:COL.grey, fs:.19}));
    });
    const spread = Math.max.apply(null, tot) - Math.min.apply(null, tot);
    const single = UB.spread_in_a_run;
    F.push({shapes:caps(sh, {cap:{zh:'teal＝目前付過多少，橘＝沒把握加的分',
                                  en:'teal = what it has paid so far, amber = the bonus for uncertainty'}}),
            line:0, view:VIEW,
            panels:[{lbl:'pull', chips:[chip(String(snap.t), 'idle')]},
                    {lbl:'spread', chips:[chip(spread.toFixed(2), spread < .1 ? 'ok' : 'hot')]}],
            msg:{zh:'第 ' + snap.t + ' 拉：最好的那台已經拉了 ' + snap.n[BEST] + ' 次、最差的只有 ' + snap.n[snap.n.length - 1] + ' 次，但**十個上界彼此只差 ' + spread.toFixed(2) + '**（這是 400 條 run 的平均；單一條 run 裡大約差 ' + single + '）。這就是 UCB 在做的事：它不是在挑估計值最高的，是在挑「還有可能最高」的——拉得少的那台 bonus 就高，拉多了 bonus 自己會縮。沒有 epsilon、沒有溫度。',
                 en:'At pull ' + snap.t + ' the best machine has been tried ' + snap.n[BEST] + ' times and the worst only ' + snap.n[snap.n.length - 1] + ', yet **all ten upper bounds sit within ' + spread.toFixed(2) + ' of each other** (averaged over 400 runs; inside one run it is about ' + single + '). That is what UCB does: it does not pick the highest estimate, it picks the one that could still be highest - a rarely tried arm gets a tall bonus, and the bonus shrinks on its own as n grows. No epsilon, no temperature.'}});
  });
  // the sweep
  const sh = [];
  sh.push(fitT(4.9, .80, {zh:'但 UCB 自己也有一個旋鈕，而課本的常數不是最便宜的',
                          en:'but UCB has a knob too, and the textbook constant is not the cheap one'},
               {c:COL.tealL, fs:.29}));
  const top = Math.max.apply(null, UCB_SWEEP.map(r => r.regret));
  const bestc = UCB_SWEEP.reduce((a, b) => a.regret < b.regret ? a : b);
  UCB_SWEEP.forEach((r, i) => {
    const y = 1.50 + i * .62, isBest = r.c === bestc.c, theory = Math.abs(r.c - 1.41) < 1e-6;
    sh.push(fitT(2.15, y + .22, 'c = ' + r.c.toFixed(2),
                 {anchor:'end', c:isBest ? COL.tealL : COL.grey, fs:.25}));
    const w = Math.max(.08, 5.2 * r.regret / top);
    sh.push(S.r(2.30, y, w, .44, isBest ? 'ok' : (theory ? 'bad' : 'idle'), null));
    sh.push(fitT(2.42 + w, y + .22, r.regret.toFixed(0) +
                 (isBest ? '  <- cheapest' : (theory ? '  <- sqrt(2)' : '')),
                 {anchor:'start', c:isBest ? COL.tealL : (theory ? COL.red : COL.grey), fs:.23}));
  });
  const th = UCB_SWEEP.filter(r => Math.abs(r.c - 1.41) < 1e-6)[0];
  F.push({shapes:caps(sh, {cap:{zh:'3,000 拉、500 次模擬的平均 regret',
                                en:'mean regret over 500 runs of 3,000 pulls'}}),
          line:1, view:VIEW,
          panels:[{lbl:'cheapest', chips:[chip(bestc.regret.toFixed(0), 'ok')]},
                  {lbl:'sqrt(2)', chips:[chip(th.regret.toFixed(0), 'bad')]}],
          msg:{zh:'c=' + bestc.c + ' 要 ' + bestc.regret.toFixed(0) + '，而獎勵落在 [0,1] 時課本給的 c=sqrt(2)=1.41 要 ' + th.regret.toFixed(0) + '——**貴了 ' + (th.regret / bestc.regret).toFixed(1) + ' 倍**。理論挑的是「最壞情況也安全」的常數，而這個問題不是最壞情況。UCB 不是沒有旋鈕，只是旋鈕藏得比 epsilon 好。',
               en:'c=' + bestc.c + ' costs ' + bestc.regret.toFixed(0) + ', while the textbook constant for rewards in [0,1], c=sqrt(2)=1.41, costs ' + th.regret.toFixed(0) + ' - **' + (th.regret / bestc.regret).toFixed(1) + 'x more**. The theory picks a constant that is safe on the worst problem, and this is not the worst problem. UCB does have a knob; it is just better hidden than epsilon.'}});
  return F.list;
}

/* ================================================= tab 4: Thompson */
const CODE_TS = [
  'wins = np.ones((runs, k))               # Thompson: Beta(1, 1) prior',
  'losses = np.ones((runs, k))',
  '...',
  'a = _argmax(rng.beta(wins, losses), rng)',
  '...',
  'wins[rows, a] += r',
  'losses[rows, a] += 1 - r'
];
function tsFrames(){
  const F = new Frames();
  const P = new Panel(1.10, 1.35, 7.4, 3.1);
  const cols = [COL.tealL, COL.orangeL, COL.grey];
  POSTERIORS.forEach(snap => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'Thompson：不是對平均值下注，是對一個抽樣下注',
                            en:'Thompson sampling: bet on a draw, not on an average'},
                 {c:COL.tealL, fs:.29}));
    P.frame(sh);
    const top = Math.max.apply(null, snap.curves.map(c => Math.max.apply(null, c.pdf)));
    snap.curves.forEach((c, j) => {
      polyline(sh, P, c.pdf.map((v, i) => [snap.xs[i], v / top]),
               j === 0 ? 'ok' : (j === 1 ? 'hot' : 'idle'), .05);
      const peak = c.pdf.indexOf(Math.max.apply(null, c.pdf));
      sh.push(fitT(Math.min(7.4, Math.max(2.2,
                     P.px([snap.xs[peak], 0])[0])),
                   P.px([0, Math.max.apply(null, c.pdf) / top])[1] - .22,
                   'arm ' + (c.arm + 1) + ' (pays ' + ARMS[c.arm].toFixed(2) + ', n=' + c.n + ')',
                   {c:cols[j], fs:.21}));
    });
    sh.push(fitT(1.10, 4.72, '0.0', {c:COL.grey, fs:.21}));
    sh.push(fitT(8.50, 4.72, '1.0', {c:COL.grey, fs:.21}));
    F.push({shapes:caps(sh, {cap:{zh:'每條曲線是那台機器「中獎率可能是多少」的後驗分布',
                                  en:'each curve is the posterior over that machine\'s payout rate'}}),
            line:3, view:VIEW,
            panels:[{lbl:'pull', chips:[chip(String(snap.t), 'idle')]},
                    {lbl:'prior', chips:[chip('Beta(1,1)', 'ok')]}],
            msg:{zh:'第 ' + snap.t + ' 拉的後驗。拉得少的機器曲線又寬又矮，所以它抽出來的值**常常會高過真正的好機器**——探索不是另外加的規則，是從「還不確定」裡長出來的。拉得多的那台已經窄成一根針，抽樣幾乎等於它的平均值。唯一的參數是先驗。',
                 en:'The posteriors at pull ' + snap.t + '. A machine with few pulls has a wide, flat curve, so its draw **often lands above the genuinely good machine** - exploration is not a separate rule here, it falls out of not being sure yet. The well-tried one has already collapsed to a spike and draws essentially its mean. The only parameter is the prior.'}});
  });
  return F.list;
}

/* ================================================= tab 5: the regret curves */
const CODE_REGRET = [
  'total_regret += mu.max(axis=1) - p_win',
  '...',
  "return {'regret': float(total_regret.mean()),",
  "        'regret_at': regret_at, ...}"
];
function regretFrames(){
  const F = new Frames();
  const P = new Panel(1.15, 1.30, 6.6, 3.2);
  const top = Math.max.apply(null, CURVES.map(c => c.y[c.y.length - 1]));
  const cols = {random:COL.grey, greedy:COL.red, optimistic:COL.orangeL,
                'eps-greedy':'#ffbe6b', 'eps-decay':PURPLE, ucb:COL.tealL,
                thompson:'#3fe0dd'};
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'誰會一直付，誰會停下來',
                            en:'who keeps paying, and who stops'},
                 {c:COL.tealL, fs:.30}));
    P.frame(sh);
    const shown = k === 0 ? ['random', 'greedy'] : CURVES.map(c => c.policy);
    const ends = [];
    CURVES.forEach(c => {
      if (shown.indexOf(c.policy) < 0) return;
      const n = c.y.length;
      polyline(sh, P, c.y.map((v, i) => [i / (n - 1), v / top]),
               c.policy === 'random' || c.policy === 'greedy' ? 'bad' :
               (c.policy === 'ucb' || c.policy === 'thompson' ? 'ok' : 'hot'), .05);
      ends.push([P.px([1, c.y[n - 1] / top])[1], c.policy, cols[c.policy]]);
    });
    ends.sort((a, b) => b[0] - a[0]);
    for (let i = 1; i < ends.length; i++)
      ends[i][0] = Math.min(ends[i][0], ends[i - 1][0] - .26);
    ends.forEach(e => sh.push(fitT(7.90, e[0], e[1],
                                   {anchor:'start', c:e[2], fs:.21})));
    sh.push(fitT(1.15, 4.76, '0', {c:COL.grey, fs:.21}));
    sh.push(fitT(7.75, 4.76, NUM(3000) + ' pulls', {anchor:'end', c:COL.grey, fs:.21}));
    const g = ROWS.filter(r => r.policy === 'thompson')[0];
    F.push({shapes:caps(sh, {cap:{zh:'縱軸是累積 regret，直線代表「到最後每一拉還在付一樣的錢」',
                                  en:'cumulative regret; a straight line means it still pays the same price per pull at the end'}}),
            line:0, view:VIEW,
            panels:[{lbl:'worst', chips:[chip(ROWS[0].regret.toFixed(0), 'bad')]},
                    {lbl:'best', chips:[chip(Math.min.apply(null, ROWS.map(r => r.regret)).toFixed(0), 'ok')]}],
            msg:k === 0
              ? {zh:'先看兩條直線。**隨機**每一拉都付平均 gap，所以 regret 是一條斜直線；**貪婪**卡住之後也是一條斜直線，只是斜率小一點。random 的 growth=2.00 是算術不是發現（它每一拉都付平均 gap）；貪婪的 2.00 才是量出來的——那就是「卡住」長的樣子。',
                 en:'Start with the two straight lines. **Random** pays the average gap on every pull, so its regret is a straight line; **greedy** is also straight once it has locked in, just with a gentler slope. Random\'s growth of 2.00 is arithmetic rather than a finding; greedy\'s 2.00 *is* a measurement - that is what locking in looks like.'}
              : {zh:'剩下的五條都在彎。UCB 跟 Thompson 的 growth 是 ' + ROWS.filter(r => r.policy.indexOf('ucb') === 0)[0].growth + ' 跟 ' + g.growth + '：**一旦確定了就不再付錢**，這就是 sub-linear regret 的實際意思。順帶一個反直覺的細節：在第 1,000 拉 eps-greedy 其實比 Thompson 便宜（' + AT1000.eps + ' 對 ' + AT1000.ts + '），**大約到第 ' + NUM(CROSS) + ' 拉才被追過去（換 seed 會前後移幾百拉）**——比較演算法的時候，你在哪一刻看也是結論的一部分。',
                 en:'The other five bend. UCB and Thompson have growth ' + ROWS.filter(r => r.policy.indexOf('ucb') === 0)[0].growth + ' and ' + g.growth + ': **once they are sure they stop paying**, which is what sub-linear regret means in practice. One counter-intuitive detail: at pull 1,000 eps-greedy is actually cheaper than Thompson (' + AT1000.eps + ' against ' + AT1000.ts + ') and **is only overtaken at around pull ' + NUM(CROSS) + '** (the exact step moves a couple of hundred with the seed) - when you look is part of the conclusion.'}});
  });
  return F.list;
}

/* ================================================= tab 6: drift */
const CODE_DRIFT = [
  'step = alpha if alpha is not None else 1.0 / N[rows, a]',
  'Q[rows, a] += step * (r - Q[rows, a])',
  '',
  'if drift:                            # the world moves under the agent',
  '    mu += rng.normal(0.0, drift, size=(runs, k))',
  '    np.clip(mu, 0.02, 0.98, out=mu)'
];
function driftFrames(){
  const F = new Frames();
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'sample average 假設了「世界不會動」',
                            en:'a sample average assumes the world holds still'},
                 {c:COL.tealL, fs:.30}));
    [['stationary', 0, 2], ['drifting', 1, 3]].forEach((g, gi) => {
      const x = 1.6 + gi * 4.1;
      [[DRIFT[g[1]], 'ok', {zh:'sample average', en:'sample average'}],
       [DRIFT[g[2]], 'hot', {zh:'constant step', en:'constant step'}]].forEach((spec, j) => {
        const bx = x + j * 1.55, h = 2.6 * spec[0].optimal_end;
        const dim = (k === 0 && gi === 1);
        sh.push(S.r(bx, 4.30 - h, 1.20, h, dim ? 'ghost' : spec[1], null));
        sh.push(fitT(bx + .60, 4.30 - h - .22, PCT1b(spec[0].optimal_end),
                     {c:dim ? COL.grey : (j ? COL.orangeL : COL.tealL), fs:.25}));
        sh.push(fitT(bx + .60, 4.58, spec[2], {c:COL.grey, fs:.21}));
      });
      sh.push(fitT(x + 1.55, 4.95, {zh:gi ? '會漂移的世界' : '不動的世界',
                                    en:g[0]}, {c:COL.tealL, fs:.25}));
    });
    F.push({shapes:caps(sh, {cap:{zh:'長條是「拉到最好那台」的比例；兩個世界的獎勵不可比，只有這個可比',
                                  en:'share of pulls on the best arm; the two worlds are not comparable in reward, only in this'}}),
            line:k === 0 ? 1 : 4, view:VIEW,
            panels:[{lbl:'stationary', chips:[chip(PCT1b(DRIFT[0].optimal_end), 'ok')]},
                    {lbl:'drifting', chips:[chip(PCT1b(DRIFT[3].optimal_end), 'hot')]}],
            msg:k === 0
              ? {zh:'世界不動的時候，sample average 贏：' + PCT1b(DRIFT[0].optimal_end) + ' 對 ' + PCT1b(DRIFT[2].optimal_end) + '。它把第一拉跟第一萬拉等重看待，而這在「什麼都不變」的前提下剛好是最有效率的用法。',
                 en:'When nothing moves the sample average wins: ' + PCT1b(DRIFT[0].optimal_end) + ' against ' + PCT1b(DRIFT[2].optimal_end) + '. It weights the first pull and the ten-thousandth equally, which is exactly the most efficient thing to do if nothing ever changes.'}
              : {zh:'讓機率每一拉都隨機漂一點點，結論就**反過來**：' + PCT1b(DRIFT[1].optimal_end) + ' 對 ' + PCT1b(DRIFT[3].optimal_end) + '。固定步長 alpha 等於只記得最近的事——**它是故意忘記的**。沒有哪一個估計器比較正確，它們編碼的是「世界會不會動」這個信念，而那是建模決定，不是細節。',
                 en:'Let the payout rates random-walk a little on every pull and it **reverses**: ' + PCT1b(DRIFT[1].optimal_end) + ' against ' + PCT1b(DRIFT[3].optimal_end) + '. A constant step size only remembers the recent past - **it forgets on purpose**. Neither estimator is more correct; they encode different beliefs about whether the world holds still, and that is a modelling decision rather than a detail.'}});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'Multi-armed bandit：要花多少代價去試沒試過的那個',
         en:'Multi-armed bandits: how much to spend finding out'},
  sub:{zh:'沒有狀態、沒有轉移，只剩下探索這一個決定——而它的代價可以精確量出來',
       en:'no state, no transitions, nothing left but the exploration decision - and its cost is exactly measurable'},
  tabs:[
    {id:'greedy', label:{zh:'貪婪會卡死', en:'greedy locks in'},
     stage:{zh:'前幾拉決定了整段 run', en:'the first few pulls decide the whole run'},
     view:VIEW, code:CODE_GREEDY, build:greedyFrames,
     idea:{zh:'估計值全部從 0 開始，所以第一台中獎的機器就變成「最好的」。' + PCT1b(GREEDY.stuck) + ' 的 run 最後卡在比較差的機器上。',
           en:'Every estimate starts at zero, so the first machine that pays becomes the best one. ' + PCT1b(GREEDY.stuck) + ' of runs end up stuck on a worse machine.'},
     legend:[['#3fe0dd', {zh:'試過的機器', en:'machines it has tried'}],
             ['#8fa3ac', {zh:'一次都沒試過', en:'never tried once'}]]},
    {id:'eps', label:{zh:'epsilon 這個旋鈕', en:'the epsilon knob'},
     stage:{zh:'最佳值跟著 horizon 移動', en:'the best value moves with the horizon'},
     view:VIEW, code:CODE_EPS, build:epsFrames,
     idea:{zh:'用 eps 的機率亂挑一台。最便宜的 eps 在 ' + CHECKS[0] + ' 拉是 ' + BEST_EPS[0].eps.toFixed(2) + '，在 ' + NUM(CHECKS[2]) + ' 拉是 ' + BEST_EPS[2].eps.toFixed(2) + '——**探索率不是問題的性質，是問題加上你要玩多久**。',
           en:'Pick at random on an epsilon of the pulls. The cheapest epsilon is ' + BEST_EPS[0].eps.toFixed(2) + ' over ' + CHECKS[0] + ' pulls and ' + BEST_EPS[2].eps.toFixed(2) + ' over ' + NUM(CHECKS[2]) + ' - **an exploration rate is not a property of the problem, it is the problem plus your horizon**.'},
     legend:[['#3fe0dd', {zh:'這個 horizon 最便宜', en:'cheapest at this horizon'}],
             ['#ff5c5c', {zh:'兩個極端', en:'the two extremes'}]]},
    {id:'ucb', label:{zh:'UCB', en:'UCB'},
     stage:{zh:'把「沒把握」加成分數', en:'uncertainty, added to the score'},
     view:VIEW, code:CODE_UCB, build:ucbFrames,
     idea:{zh:'Q 加上 c·sqrt(ln t / n)：拉得少的 bonus 高，拉多了自己縮。它挑的不是估計值最高的，是**還有可能最高的**。',
           en:'Q plus c*sqrt(ln t / n): rarely tried arms get a tall bonus and it shrinks as n grows. It does not pick the highest estimate, it picks **the one that could still be highest**.'},
     legend:[['#3fe0dd', {zh:'目前付過多少', en:'what it has paid so far'}],
             ['#ff9736', {zh:'沒把握的加分', en:'the uncertainty bonus'}]]},
    {id:'thompson', label:{zh:'Thompson', en:'Thompson'},
     stage:{zh:'對抽樣下注，不是對平均值', en:'bet on a draw, not on an average'},
     view:VIEW, code:CODE_TS, build:tsFrames,
     idea:{zh:'每台機器一個 Beta 後驗（就是勝負次數）。每一步各抽一個樣本、挑最大的——探索從「還不確定」裡自己長出來，唯一的參數是先驗。',
           en:'A Beta posterior per machine - literally wins and losses. Draw one sample from each and play the argmax: exploration falls out of the uncertainty, and the only parameter is the prior.'},
     legend:[['#3fe0dd', {zh:'最好的那台', en:'the best machine'}],
             ['#ff9736', {zh:'中段的一台', en:'a middling one'}]]},
    {id:'regret', label:{zh:'regret 曲線', en:'the regret curves'},
     stage:{zh:'直線代表還在付同樣的價錢', en:'a straight line means it still pays the same price'},
     view:VIEW, code:CODE_REGRET, build:regretFrames,
     idea:{zh:'random／greedy 的 growth 是 2.00（翻倍），UCB 與 Thompson 只有 ' + ROWS.filter(r => r.policy.indexOf('ucb') === 0)[0].growth + ' 跟 ' + ROWS.filter(r => r.policy === 'thompson')[0].growth + '。而 Thompson 要到第 ' + NUM(CROSS) + ' 拉才追過 eps-greedy。',
           en:'random and greedy grow 2.00x (they double), UCB and Thompson only ' + ROWS.filter(r => r.policy.indexOf('ucb') === 0)[0].growth + ' and ' + ROWS.filter(r => r.policy === 'thompson')[0].growth + '. And Thompson only overtakes eps-greedy at pull ' + NUM(CROSS) + '.'},
     legend:[['#ff5c5c', {zh:'regret 線性成長', en:'regret grows linearly'}],
             ['#3fe0dd', {zh:'成長會慢下來', en:'the growth slows down'}]]},
    {id:'drift', label:{zh:'世界會動', en:'when the world moves'},
     stage:{zh:'1/n 平均 vs 固定步長', en:'a sample average against a constant step'},
     view:VIEW, code:CODE_DRIFT, build:driftFrames,
     idea:{zh:'世界不動時 sample average 贏（' + PCT1b(DRIFT[0].optimal_end) + ' 對 ' + PCT1b(DRIFT[2].optimal_end) + '），會漂移時反過來（' + PCT1b(DRIFT[1].optimal_end) + ' 對 ' + PCT1b(DRIFT[3].optimal_end) + '）。固定步長是**故意忘記**。',
           en:'When nothing moves the sample average wins (' + PCT1b(DRIFT[0].optimal_end) + ' against ' + PCT1b(DRIFT[2].optimal_end) + '); under drift it reverses (' + PCT1b(DRIFT[1].optimal_end) + ' against ' + PCT1b(DRIFT[3].optimal_end) + '). A constant step size **forgets on purpose**.'},
     legend:[['#3fe0dd', {zh:'1/n 的平均', en:'the sample average'}],
             ['#ff9736', {zh:'固定步長 alpha', en:'a constant step size'}]]}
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
