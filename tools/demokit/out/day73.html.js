// DAY: 73
// TITLE_ZH: MDP：規則已知時，最好的計畫是算出來的
// TITLE_EN: Markov decision processes: the best plan, computed rather than learned
// SUB_ZH: Russell & Norvig 在 AIMA 第 17 章的那個 4x3 格子世界（圖 17.1），會打滑：想往上走只有 80% 真的往上，角落有 +1，旁邊就是 -1。轉移機率是寫死的表，所以最好的策略跟它值多少可以直接解出來——這就是後面每個演算法想逼近、卻沒人告訴它規則的那個答案。這一天量的是：價值還在動很久之後策略早就定了、截斷評估會安靜地停在爛策略、以及「一步值多少錢」這一個數字會把計畫整個換掉。
// SUB_EN: Russell & Norvig's 4x3 grid from AIMA chapter 17 (figure 17.1), and it is slippery: going up works 80% of the time, there is a +1 in one corner and a -1 right next to it. The transition probabilities are a table, so the best policy and what it is worth can be solved exactly - which is the answer every later algorithm is aiming at without being told the rules. Measured here: the policy settles long before the numbers do, truncating the evaluation stops quietly on a worse policy, and one number - what a step costs - changes the plan entirely.
// FOLDER: day%2073%20-%20markov%20decision%20processes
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
const ROWS = 3;
const COLS = 4;
const WALLS = [[1, 1]];
const GOAL = [0, 3];
const TRAP = [1, 3];
const START = [2, 0];
const SLIP = 0.2;
const GAMMA = 1.0;
const STEP_COST = -0.04;
const CELLS = [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 2], [1, 3], [2, 0], [2, 1], [2, 2], [2, 3]];
const SWEEPS = 46;
const STABLE = 12;
const VSTAR = [0.8516, 0.9078, 0.9578, 0.0, 0.8016, 0.7003, 0.0, 0.7453, 0.6953, 0.6514, 0.4279];
const PISTAR = [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3];
const HISTORY = [{"sweep": 1, "delta": 0.792, "v_start": -0.04, "policy": [0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 2]}, {"sweep": 2, "delta": 0.6256, "v_start": -0.08, "policy": [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 2]}, {"sweep": 3, "delta": 0.4925, "v_start": -0.12, "policy": [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 3]}, {"sweep": 4, "delta": 0.386, "v_start": -0.16, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3]}, {"sweep": 5, "delta": 0.3375, "v_start": 0.1775, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3]}, {"sweep": 6, "delta": 0.2325, "v_start": 0.41, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3]}, {"sweep": 7, "delta": 0.1524, "v_start": 0.5624, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3]}, {"sweep": 8, "delta": 0.083, "v_start": 0.6454, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 0, 3]}, {"sweep": 9, "delta": 0.04924, "v_start": 0.6891, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 0, 3]}, {"sweep": 10, "delta": 0.04481, "v_start": 0.7142, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 0, 3]}, {"sweep": 11, "delta": 0.02905, "v_start": 0.7288, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 0, 3]}, {"sweep": 12, "delta": 0.01749, "v_start": 0.7367, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 13, "delta": 0.009858, "v_start": 0.741, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 14, "delta": 0.008547, "v_start": 0.7431, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 15, "delta": 0.007398, "v_start": 0.7442, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 16, "delta": 0.004842, "v_start": 0.7448, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 17, "delta": 0.002692, "v_start": 0.7451, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 18, "delta": 0.001414, "v_start": 0.7452, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 19, "delta": 0.0007222, "v_start": 0.7453, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 20, "delta": 0.0003623, "v_start": 0.7453, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 25, "delta": 9.761e-06, "v_start": 0.7453, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 30, "delta": 2.238e-07, "v_start": 0.7453, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 40, "delta": 9.328e-11, "v_start": 0.7453, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"sweep": 46, "delta": 8.057e-13, "v_start": 0.7453, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}];
const OUT = {"p_trap": 0.0137, "steps": 6.6824};
const BACKUP = {"state": [1, 2], "action": "up", "rows": [{"next": [0, 2], "p": 0.8, "r": -0.04, "v": 0.9578, "contrib": 0.7342}, {"next": [1, 2], "p": 0.1, "r": -0.04, "v": 0.7003, "contrib": 0.066}, {"next": [1, 3], "p": 0.1, "r": -1.0, "v": 0.0, "contrib": -0.1}], "q": 0.7003, "all_q": [0.7003, -0.6471, 0.4552, 0.6811]};
const PI = {"rounds": 5, "solves": 5, "v_start": 0.7453};
const PI_STEPS = [{"policy": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "v_start": -1.4262}, {"policy": [1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 3], "v_start": 0.5482}, {"policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3], "v_start": 0.731}, {"policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 0, 3], "v_start": 0.7453}, {"policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3], "v_start": 0.7453}];
const METHODS = [{"method": "value iteration", "rounds": 46, "evaluations": 46, "at_start": 0.7453, "worst_gap": 0.0}, {"method": "modified PI, 1 sweep each", "rounds": 5, "evaluations": 5, "at_start": 0.731, "worst_gap": 0.1287}, {"method": "modified PI, 3 sweeps each", "rounds": 3, "evaluations": 9, "at_start": 0.731, "worst_gap": 0.1287}, {"method": "modified PI, 10 sweeps each", "rounds": 5, "evaluations": 50, "at_start": 0.7453, "worst_gap": 0.0}, {"method": "modified PI, 30 sweeps each", "rounds": 5, "evaluations": 117, "at_start": 0.7453, "worst_gap": 0.0}, {"method": "policy iteration (exact solve)", "rounds": 5, "evaluations": 5, "at_start": 0.7453, "worst_gap": 0.0}];
const COSTS = [{"step_cost": -0.01, "sweeps": 244, "v_start": 0.933, "p_trap": 0.0, "steps": 7.7, "policy": [1, 1, 1, 0, 0, 3, 0, 0, 3, 3, 2]}, {"step_cost": -0.04, "sweeps": 46, "v_start": 0.745, "p_trap": 0.014, "steps": 6.7, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3]}, {"step_cost": -0.1, "sweeps": 42, "v_start": 0.409, "p_trap": 0.027, "steps": 6.4, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3]}, {"step_cost": -0.4, "sweeps": 42, "v_start": -1.2, "p_trap": 0.027, "steps": 6.4, "policy": [1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 3]}, {"step_cost": -2.0, "sweeps": 39, "v_start": -8.815, "p_trap": 0.89, "steps": 5.0, "policy": [1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0]}];
const GAMMAS = [{"gamma": 0.5, "sweeps": 32, "horizon_1_over": 2.0, "v_start": -0.044, "p_trap": 0.026, "steps": 6.5}, {"gamma": 0.9, "sweeps": 37, "horizon_1_over": 10.0, "v_start": 0.374, "p_trap": 0.027, "steps": 6.4}, {"gamma": 0.99, "sweeps": 44, "horizon_1_over": 100.0, "v_start": 0.698, "p_trap": 0.014, "steps": 6.7}, {"gamma": 1.0, "sweeps": 46, "horizon_1_over": null, "v_start": 0.745, "p_trap": 0.014, "steps": 6.7}];
const DAWDLE = {"gamma": 1.0, "step_cost": 0.0, "sweeps": 248, "hit_the_cap": false, "v_start": 1.0, "live_states": 9, "tied_states": 7, "steps": 63.7, "p_trap": 0.0};

const ARROWS = ['^', '>', 'v', '<'];
const CELL = .62, GX = .70, GY = 1.65;
const SIDX = {};
CELLS.forEach((s, i) => { SIDX[s[0] + ',' + s[1]] = i; });
const isWall = (r, c) => WALLS.some(w => w[0] === r && w[1] === c);
const isGoal = (r, c) => r === GOAL[0] && c === GOAL[1];
const isTrap = (r, c) => r === TRAP[0] && c === TRAP[1];
const cxx = (c, ox) => GX + (ox || 0) + c * CELL;
const cyy = r => GY + r * CELL;

function drawGrid(sh, opt){
  const o = opt || {}, ox = o.ox || 0;
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++){
    const x = cxx(c, ox), y = cyy(r);
    if (isWall(r, c)){ sh.push(S.r(x, y, CELL - .04, CELL - .04, 'ghost', null)); continue; }
    const term = isGoal(r, c) || isTrap(r, c);
    sh.push(S.r(x, y, CELL - .04, CELL - .04,
                isGoal(r, c) ? 'ok' : (isTrap(r, c) ? 'bad' : 'idle'), null));
    const mid = [x + (CELL - .04) / 2, y + (CELL - .04) / 2];
    if (term) sh.push(fitT(mid[0], mid[1], isGoal(r, c) ? '+1' : '-1',
                           {c:isGoal(r, c) ? COL.tealL : COL.red, fs:.24}));
    else if (o.pi) sh.push(fitT(mid[0], mid[1], ARROWS[o.pi[SIDX[r + ',' + c]]],
                                {c:COL.orangeL, fs:.30}));
    else if (o.V) sh.push(fitT(mid[0], mid[1], Number(o.V[SIDX[r + ',' + c]]).toFixed(2),
                               {c:COL.grey, fs:.20}));
    if (o.mark && o.mark[0] === r && o.mark[1] === c)
      sh.push(S.r(x, y, CELL - .04, CELL - .04, 'hot', null));
  }
  return sh;
}

/* ================================================= tab 1: the backup */
const CODE_BACKUP = [
  'def model(slip=SLIP, step_cost=STEP_COST):',
  '    """The whole MDP as two arrays: `P[s, a, s\']` and `R[s, a]`."""',
  '    P = np.zeros((N, 4, N))',
  '    R = np.zeros((N, 4))',
  '    for s in S:',
  '        i = SID[s]',
  '        if s in TERMINAL:',
  '            continue                       # absorbing: no actions, no reward',
  '        for a in range(4):',
  '            for nxt, p in transition(s, a, slip):',
  '                R[i, a] += p * reward(nxt, step_cost)',
  '                if nxt not in TERMINAL:',
  '                    P[i, a, SID[nxt]] += p',
  '    return P, R'
];
function backupFrames(){
  const F = new Frames();
  const B = BACKUP;
  [0, 1, 2, 3].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一次 backup：一個格子、一個動作、一個數字',
                            en:'one backup: one square, one action, one number'},
                 {c:COL.tealL, fs:.30}));
    drawGrid(sh, {V:VSTAR, mark:k === 0 ? B.state : null});
    const shown = Math.min(k, B.rows.length);
    side(sh, 4.15, 1.60, B.rows.slice(0, shown).map(r => [
      {zh:'' + Math.round(100 * r.p) + '% → (' + r.next + ')   r ' +
          r.r.toFixed(2) + '  + ' + GAMMA.toFixed(2) + ' × ' + r.v.toFixed(3) +
          '  = ' + (r.contrib >= 0 ? '+' : '') + r.contrib.toFixed(4),
       en:'' + Math.round(100 * r.p) + '% -> (' + r.next + ')   r ' +
          r.r.toFixed(2) + '  + ' + GAMMA.toFixed(2) + ' x ' + r.v.toFixed(3) +
          '  = ' + (r.contrib >= 0 ? '+' : '') + r.contrib.toFixed(4)},
      r.next[0] === TRAP[0] && r.next[1] === TRAP[1] ? COL.red : COL.pale, .25]), .52);
    if (k >= 3)
      sh.push(fitT(4.15, 3.45, {zh:'Q(s, "' + B.action + '") = ' + B.q.toFixed(4) +
                                   '，而 V(s) 取四個動作裡最大的',
                                en:'Q(s, "' + B.action + '") = ' + B.q.toFixed(4) +
                                   ', and V(s) is the max over the four'},
                   {anchor:'start', c:COL.orangeL, fs:.27}));
    F.push({shapes:caps(sh, {cap:{zh:'格子裡的數字是收斂後的 V*',
                                  en:'the numbers in the grid are the converged V*'}}),
            line:k === 0 ? 0 : 10, view:VIEW,
            panels:[{lbl:'state', chips:[chip('(' + B.state + ')', 'hot')]},
                    {lbl:'action', chips:[chip(B.action, 'ok')]}],
            msg:k === 0
              ? {zh:'站在 (' + B.state + ') 選「' + B.action + '」。地板會打滑：' + Math.round(100 * (1 - SLIP)) + '% 真的往上，左右各 ' + Math.round(100 * SLIP / 2) + '%。右邊就是 **-1**，所以這一步本身就帶著風險。',
                 en:'Standing on (' + B.state + ') and choosing "' + B.action + '". The floor is slippery: ' + Math.round(100 * (1 - SLIP)) + '% go where you meant, ' + Math.round(100 * SLIP / 2) + '% to each side. The square to the right is the **-1**, so this move carries risk on its own.'}
              : (k < 3
                 ? {zh:'把每個落點的「立刻拿到的獎勵 ＋ γ × 那一格之後值多少」乘上機率加起來。注意第三列：掉進陷阱的機率只有 ' + Math.round(100 * B.rows[2].p) + '%，但它貢獻 ' + B.rows[2].contrib.toFixed(4) + '。',
                    en:'For each landing square, add up probability x (reward now + gamma x what that square is worth later). Watch the third row: only a ' + Math.round(100 * B.rows[2].p) + '% chance of the trap, but it contributes ' + B.rows[2].contrib.toFixed(4) + '.'}
                 : {zh:'四個動作各算一次，取最大的那個就是 V(s)——**這一行就是今天的全部**。把它套到每個格子、一直套到數字不動為止，就是 value iteration；先固定策略把這組方程式直接解開，就是 policy iteration。',
                    en:'Do that for all four actions and take the largest: that is V(s) - **this one line is the whole day**. Apply it to every square until nothing moves and you have value iteration; fix the policy and solve the equations instead and you have policy iteration.'})});
  });
  return F.list;
}

/* ================================================= tab 2: value iteration */
const CODE_VI = [
  'for k in range(1, max_sweeps + 1):',
  '    Q = R + gamma * P @ V',
  '    new = Q.max(axis=1)',
  '    delta = float(np.abs(new - V).max())',
  '    V = new',
  '    ...',
  '    if delta < tol:',
  '        break'
];
function viFrames(){
  const F = new Frames();
  const picks = [1, 2, 4, 8, STABLE, SWEEPS];
  picks.forEach(k => {
    const h = HISTORY.filter(x => x.sweep === k)[0] || HISTORY[HISTORY.length - 1];
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'value iteration：掃到數字不動為止',
                            en:'value iteration: sweep until nothing moves'},
                 {c:COL.tealL, fs:.30}));
    drawGrid(sh, {pi:h.policy});
    const same = h.policy.every((a, i) => a === PISTAR[i]);
    side(sh, 4.15, 1.70, [
      [{zh:'第 ' + h.sweep + ' 次掃描', en:'sweep ' + h.sweep}, COL.pale, .30],
      [{zh:'最大變動 ' + h.delta.toExponential(1), en:'largest change ' + h.delta.toExponential(1)}, COL.grey, .26],
      [{zh:'V(起點) ' + h.v_start.toFixed(4), en:'V(start) ' + h.v_start.toFixed(4)}, COL.grey, .26],
      [{zh:same ? '策略＝最終答案' : '策略還在變', en:same ? 'policy = the final one' : 'policy still changing'},
       same ? COL.tealL : COL.red, .28]
    ], .54);
    F.push({shapes:caps(sh, {cap:{zh:'箭頭是「照目前的 V 貪婪挑」的策略，不是另外存的東西',
                                  en:'the arrows are just argmax over the current V - no policy is stored'}}),
            line:k === SWEEPS ? 6 : 1, view:VIEW,
            panels:[{lbl:'sweep', chips:[chip(String(h.sweep), 'idle')]},
                    {lbl:'policy', chips:[chip(same ? 'final' : 'moving', same ? 'ok' : 'bad')]}],
            msg:k === SWEEPS
              ? {zh:'**數字到第 ' + SWEEPS + ' 次才停、策略在第 ' + STABLE + ' 次就定了。**中間那 ' + (SWEEPS - STABLE) + ' 次掃描只是在磨小數點，沒有任何一個決定因此改變。如果你要的是策略，用「V 的變動量」當停止條件就是在多做 ' + (SWEEPS / STABLE).toFixed(1) + ' 倍的工。',
                 en:'**The numbers stop at sweep ' + SWEEPS + '; the policy stopped at sweep ' + STABLE + '.** The ' + (SWEEPS - STABLE) + ' sweeps in between only polished decimals - no decision changed. If what you want is the policy, stopping on "V stopped moving" is ' + (SWEEPS / STABLE).toFixed(1) + 'x the work.'}
              : {zh:'第 ' + h.sweep + ' 次掃描：最大變動 ' + h.delta.toExponential(1) + '。價值從終點往外一圈一圈傳，所以離 +1 遠的格子要等資訊走過來才會有意義的箭頭。',
                 en:'Sweep ' + h.sweep + ': the largest change is ' + h.delta.toExponential(1) + '. Value spreads outwards from the terminal squares, so the far corners only get a sensible arrow once the information has walked across the grid.'}});
  });
  return F.list;
}

/* ================================================= tab 3: policy iteration */
const CODE_PI = [
  'pi = np.zeros(N, dtype=int)',
  'work = 0',
  'V = None',
  'for rounds in range(1, max_rounds + 1):',
  '    V, used = policy_evaluation(pi, gamma, slip, step_cost,',
  '                                sweeps=eval_sweeps,',
  '                                V0=V if warm_start else None)',
  '    work += used',
  '    new_pi = greedy(V, gamma, slip, step_cost)',
  '    if np.array_equal(new_pi, pi):',
  '        return V, pi, rounds, work',
  '    pi = new_pi'
];
function piFrames(){
  const F = new Frames();
  PI_STEPS.forEach((st, i) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'policy iteration：先把現在這個策略算清楚，再貪婪一次',
                            en:'policy iteration: evaluate the policy exactly, then act greedily'},
                 {c:COL.tealL, fs:.28}));
    drawGrid(sh, {pi:st.policy});
    const done = i === PI_STEPS.length - 1;
    side(sh, 4.15, 1.70, [
      [{zh:'第 ' + (i + 1) + ' 輪（共 ' + PI.rounds + ' 輪）', en:'round ' + (i + 1) + ' of ' + PI.rounds}, COL.pale, .30],
      [{zh:'這個策略值 ' + st.v_start.toFixed(4), en:'this policy is worth ' + st.v_start.toFixed(4)},
       done ? COL.tealL : COL.grey, .27],
      [{zh:'評估方式：解 (I − γP_π)V = r_π', en:'evaluated by solving (I - gamma P_pi) V = r_pi'}, COL.grey, .24]
    ], .52);
    F.push({shapes:caps(sh, {cap:{zh:'評估那一步就是 Day 71 用過的線性解',
                                  en:'the evaluation step is the linear solve from Day 71'}}),
            line:4, view:VIEW,
            panels:[{lbl:'round', chips:[chip((i + 1) + '/' + PI.rounds, 'idle')]},
                    {lbl:'V(start)', chips:[chip(st.v_start.toFixed(3), done ? 'ok' : 'hot')]}],
            msg:i === 0
              ? {zh:'從一個隨便的策略開始（全部「往上」），先**精確**算出它值多少——這一步不是迭代，是解一組線性方程式，跟 Day 71 拿來當尺的那個解法一模一樣。起點值 ' + st.v_start.toFixed(4) + '。',
                 en:'Start from an arbitrary policy (everything "up") and work out **exactly** what it is worth - not by iterating but by solving a linear system, the same solve Day 71 used as its ruler. The start square comes out at ' + st.v_start.toFixed(4) + '.'}
              : (done
                 ? {zh:'第 ' + PI.rounds + ' 輪時貪婪一次之後策略沒有變，於是停下來——而且停在**精確**的最佳解（' + PI.v_start.toFixed(4) + '），不是某個容忍值以內。value iteration 要 ' + SWEEPS + ' 次掃描，這裡只要 ' + PI.solves + ' 次線性解。',
                    en:'On round ' + PI.rounds + ' the greedy step returns the same policy, so it stops - and it stops at the **exact** optimum (' + PI.v_start.toFixed(4) + '), not within a tolerance. Value iteration needed ' + SWEEPS + ' sweeps; this needed ' + PI.solves + ' linear solves.'}
                 : {zh:'對剛算出來的 V 貪婪一次，就得到一個**嚴格更好或一樣**的策略：起點值 ' + st.v_start.toFixed(4) + '。策略只有有限多個，所以這個迴圈一定會停。',
                    en:'One greedy step on the values just computed gives a policy that is **strictly better or identical**: the start square is now worth ' + st.v_start.toFixed(4) + '. There are finitely many policies, so this loop has to stop.'})});
  });
  return F.list;
}

/* ================================================= tab 4: the truncation trap */
const CODE_TRUNC = [
  'V, used = policy_evaluation(pi, gamma, slip, step_cost,',
  '                            sweeps=eval_sweeps,',
  '                            V0=V if warm_start else None)',
  'work += used',
  'new_pi = greedy(V, gamma, slip, step_cost)',
  'if np.array_equal(new_pi, pi):',
  '    return V, pi, rounds, work'
];
function truncFrames(){
  const F = new Frames();
  const best = METHODS[0].at_start;
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'中間那一家：評估做幾次 sweep 就好？',
                            en:'the family in between: how many evaluation sweeps?'},
                 {c:COL.tealL, fs:.29}));
    const top = Math.max.apply(null, METHODS.map(r => r.evaluations));
    if (k === 1) {
      sh.push(fitT(7.55, 1.22, {zh:'起點', en:'at the start'},
                   {anchor:'end', c:COL.grey, fs:.21}));
      sh.push(fitT(9.62, 1.22, {zh:'最糟的一格', en:'worst square'},
                   {anchor:'end', c:COL.grey, fs:.21}));
    }
    METHODS.forEach((r, i) => {
      const y = 1.40 + i * .72, ok = r.worst_gap <= 1e-9;
      sh.push(fitT(4.05, y + .24, r.method, {anchor:'end', c:ok ? COL.tealL : COL.red, fs:.23}));
      const w = Math.max(.08, (k === 0 ? 3.1 : 1.8) * r.evaluations / top);
      sh.push(S.r(4.20, y, w, .46, k === 0 ? 'idle' : (ok ? 'ok' : 'bad'), null));
      if (k === 0)
        sh.push(fitT(4.32 + w, y + .24, r.evaluations + ' evaluations',
                     {anchor:'start', c:COL.grey, fs:.22}));
      else {
        sh.push(fitT(7.55, y + .24, r.at_start.toFixed(4),
                     {anchor:'end', c:COL.tealL, fs:.22}));
        sh.push(fitT(9.62, y + .24, ok ? '-' : '-' + r.worst_gap.toFixed(4),
                     {anchor:'end', c:ok ? COL.grey : COL.red, fs:.22}));
      }
    });
    const bad = METHODS.filter(r => r.worst_gap > 1e-9)[0];
    F.push({shapes:caps(sh, {cap:{zh:'一次 sweep＝value iteration，精確解＝policy iteration，中間都叫 modified PI',
                                  en:'one sweep is value iteration, an exact solve is policy iteration, in between is modified PI'}}),
            line:k === 0 ? 0 : 5, view:VIEW,
            panels:[{lbl:'cheapest', chips:[chip(String(Math.min.apply(null, METHODS.map(r => r.evaluations))), 'idle')]},
                    {lbl:'best start', chips:[chip(best.toFixed(4), 'ok')]}],
            msg:k === 0
              ? {zh:'同一個 MDP、同一個想要的答案，差別只有「每次改進之前，評估要做幾次 sweep」。直覺上少做幾次比較省，而長條圖看起來也確實是這樣。',
                 en:'Same MDP, same answer wanted; the only difference is how many evaluation sweeps happen before each improvement. Fewer sweeps looks cheaper, and the bars agree.'}
              : {zh:'**但便宜的那幾條是錯的。** ' + bad.method + ' 只跑了 ' + bad.rounds + ' 輪就停，因為「策略沒變」——而策略沒變是因為值還太粗，分不出哪個動作比較好；迴圈唯一的判斷條件就是「陣列有沒有變」。**而且兩欄要一起看**：在起點那一格它只差 ' + (best - bad.at_start).toFixed(4) + '，看起來像雜訊；但量過**每一格**之後，最糟的那一格差 ' + bad.worst_gap.toFixed(4) + '，大了九倍。起點剛好繞過了這個策略最爛的幾格——**只用一個狀態的值替策略打分，會把大部分的問題藏起來**。',
                 en:'**But the cheap rows are wrong.** ' + bad.method + ' stops after ' + bad.rounds + ' rounds because the policy stopped changing - and it stopped changing only because the values were too rough to tell the actions apart; the loop\'s only test is whether the array changed. **And the two columns have to be read together**: at the start square it is behind by ' + (best - bad.at_start).toFixed(4) + ', easy to dismiss as noise, but measured over **every** square the worst one is ' + bad.worst_gap.toFixed(4) + ' behind, nine times larger. The start square happens to route around the squares where this policy is bad - **scoring a policy at one state hides most of what is wrong with it**.'}});
  });
  return F.list;
}

/* ================================================= tab 5: the step cost */
const CODE_COST = [
  'def reward(nxt, step_cost=STEP_COST):',
  '    if nxt == GOAL:',
  '        return GOAL_REWARD',
  '    if nxt == TRAP:',
  '        return TRAP_REWARD',
  '    return step_cost'
];
function costFrames(){
  const F = new Frames();
  COSTS.forEach(r => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一個數字換掉整個計畫',
                            en:'one number changes the whole plan'},
                 {c:COL.tealL, fs:.30}));
    drawGrid(sh, {pi:r.policy});
    side(sh, 4.15, 1.70, [
      [{zh:'每走一步 ' + r.step_cost.toFixed(2), en:'each step costs ' + r.step_cost.toFixed(2)}, COL.orangeL, .30],
      [{zh:'平均 ' + r.steps.toFixed(1) + ' 步結束一回合', en:'ends an episode in ' + r.steps.toFixed(1) + ' steps'}, COL.grey, .26],
      [{zh:'掉進 -1 的機率 ' + (100 * r.p_trap).toFixed(1) + '%',
        en:'ends in the -1 ' + (100 * r.p_trap).toFixed(1) + '% of the time'},
       r.p_trap > 0.5 ? COL.red : (r.p_trap < 0.02 ? COL.tealL : COL.grey), .27],
      [{zh:'V(起點) ' + r.v_start.toFixed(3), en:'V(start) ' + r.v_start.toFixed(3)}, COL.grey, .26]
    ], .52);
    F.push({shapes:caps(sh, {cap:{zh:'同一張地圖、同一個打滑機率、同一個演算法',
                                  en:'same map, same slip, same algorithm'}}),
            line:5, view:VIEW,
            panels:[{lbl:'step cost', chips:[chip(r.step_cost.toFixed(2), 'hot')]},
                    {lbl:'trap', chips:[chip((100 * r.p_trap).toFixed(1) + '%',
                                             r.p_trap > 0.5 ? 'bad' : 'ok')]}],
            msg:r.step_cost === -0.01
              ? {zh:'走一步幾乎不要錢（' + r.step_cost.toFixed(2) + '），所以 agent 一點都不急。看陷阱正下方那一格：它選擇**往下走出格子邊界**——撞邊界只是原地不動、幾乎不花錢，而且可以讓自己遠離 -1。掉進陷阱的機率 ' + (100 * r.p_trap).toFixed(1) + '%，代價是平均 ' + r.steps.toFixed(1) + ' 步才結束一回合。',
                 en:'A step costs almost nothing (' + r.step_cost.toFixed(2) + '), so the agent is in no hurry. Look at the square directly below the trap: it chooses to **walk into the edge of the grid**. Bumping the edge just leaves it where it is, which is nearly free, and it keeps well away from the -1. Trap probability ' + (100 * r.p_trap).toFixed(1) + '%, at the price of ' + r.steps.toFixed(1) + ' steps per episode on average.'}
              : (r.step_cost === -2.0
                 ? {zh:'走一步要 ' + r.step_cost.toFixed(2) + '，比掉進陷阱還痛，於是最佳策略**故意往 -1 衝**：' + (100 * r.p_trap).toFixed(1) + '% 的情況在陷阱裡結束，只花 ' + r.steps.toFixed(1) + ' 步。獎勵函數從來沒說「快點死」，它只說每一步值 ' + r.step_cost.toFixed(2) + '，剩下的是算術自己推出來的——**這就是 reward hacking，而且發生在一個你可以手算的 MDP 裡**。',
                    en:'A step costs ' + r.step_cost.toFixed(2) + ', which hurts more than the trap does, so the optimal policy **aims for the -1 on purpose**: ' + (100 * r.p_trap).toFixed(1) + '% of runs end in it, in ' + r.steps.toFixed(1) + ' steps. The reward function never said "die quickly" - it said a step is worth ' + r.step_cost.toFixed(2) + ' and the arithmetic did the rest. **That is reward hacking, in an MDP you can solve by hand.**'}
                 : (r.step_cost === -0.04
                    ? {zh:'每一步 ' + r.step_cost.toFixed(2) + '（這一天的預設值）：底下那一列仍然走**遠**的那條路繞開陷阱，' + (100 * r.p_trap).toFixed(1) + '% 的回合結束在陷阱裡，平均 ' + r.steps.toFixed(1) + ' 步。這是後面每一張圖的基準。',
                       en:'At ' + r.step_cost.toFixed(2) + ' per step - the default for this day - the bottom row still takes the **long** way round the trap: ' + (100 * r.p_trap).toFixed(1) + '% of episodes end in it, ' + r.steps.toFixed(1) + ' steps on average. This is the baseline every other figure is compared against.'}
                    : {zh:'每一步 ' + r.step_cost.toFixed(2) + '：agent 改走陷阱旁邊那條**近**路，掉進去的機率上升到 ' + (100 * r.p_trap).toFixed(1) + '%，平均步數降到 ' + r.steps.toFixed(1) + '。這不是調參數調壞了，是你真的告訴它「時間比較貴」。',
                       en:'At ' + r.step_cost.toFixed(2) + ' per step the agent switches to the **short** route past the trap: the probability of ending in it rises to ' + (100 * r.p_trap).toFixed(1) + '% and the average episode drops to ' + r.steps.toFixed(1) + ' steps. Nothing is mis-tuned; you told it that time is expensive.'}))});
  });
  return F.list;
}

/* ================================================= tab 6: gamma */
const CODE_GAMMA = [
  'def gamma_study(values=(0.5, 0.9, 0.99, 1.0)):',
  '    rows = []',
  '    for g in values:',
  '        V, sweeps = value_iteration(gamma=g)',
  '        pi = greedy(V, gamma=g)',
  '        o = outcomes(pi)',
  '        ...'
];
function gammaFrames(){
  const F = new Frames();
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'折扣就是一個期限', en:'the discount is a deadline'},
                 {c:COL.tealL, fs:.30}));
    const top = Math.max.apply(null, GAMMAS.map(r => r.sweeps));
    GAMMAS.forEach((r, i) => {
      const x = 1.30 + i * 2.05, h = 2.5 * r.sweeps / top;
      sh.push(S.r(x, 4.30 - h, 1.35, h, 'ok', null));
      sh.push(fitT(x + .67, 4.30 - h - .22, r.sweeps + ' sweeps', {c:COL.tealL, fs:.24}));
      sh.push(fitT(x + .67, 4.58, 'gamma ' + r.gamma.toFixed(2), {c:COL.orangeL, fs:.25}));
      sh.push(fitT(x + .67, 4.88, r.horizon_1_over == null ? 'no deadline'
                   : '~' + r.horizon_1_over.toFixed(0) + ' steps ahead', {c:COL.grey, fs:.21}));
      if (k === 1)
        sh.push(fitT(x + .67, 5.18, 'trap ' + (100 * r.p_trap).toFixed(1) + '%',
                     {c:COL.grey, fs:.21}));
    });
    F.push({shapes:caps(sh, {cap:{zh:'1/(1−γ) 就是這個折扣隱含的視野長度',
                                  en:'1 / (1 - gamma) is the horizon the discount implies'}}),
            line:k === 0 ? 3 : 5, view:VIEW,
            panels:[{lbl:'gamma 0.5', chips:[chip(GAMMAS[0].sweeps + ' sweeps', 'idle')]},
                    {lbl:'gamma 1.0', chips:[chip(GAMMAS[GAMMAS.length - 1].sweeps + ' sweeps', 'ok')]}],
            msg:k === 0
              ? {zh:'γ 越接近 1，agent 願意在意的未來就越長（1/(1−γ)：0.9 大約十步、0.99 大約一百步），掃描次數也跟著變多（' + GAMMAS[0].sweeps + ' → ' + GAMMAS[GAMMAS.length - 1].sweeps + '）——但遠比折扣本身溫和：把 γ 推到 0.999，1/(1−γ) 是一千，掃描次數還是 46。真正決定要掃幾次的是這條鏈被吸收得多快。',
                 en:'The closer gamma is to 1, the further ahead the agent is willing to care - 1/(1-gamma) is about ten steps at 0.9 and a hundred at 0.99 - and the sweeps grow with it (' + GAMMAS[0].sweeps + ' to ' + GAMMAS[GAMMAS.length - 1].sweeps + '), but far more gently than the discount does: push gamma to 0.999 and 1/(1-gamma) is a thousand while the sweep count is still 46. What sets the count here is how fast the chain gets absorbed.'}
              : {zh:'γ 小也就是**沒耐心**，而沒耐心會換成風險：γ=' + GAMMAS[0].gamma + ' 與 ' + GAMMAS[1].gamma + ' 時策略走陷阱旁邊那條近路（' + (100 * GAMMAS[0].p_trap).toFixed(1) + '%、' + (100 * GAMMAS[1].p_trap).toFixed(1) + '%），γ=' + GAMMAS[2].gamma + ' 與 1.0 時換成遠的那條（' + (100 * GAMMAS[3].p_trap).toFixed(1) + '%）——是兩條路線在換，不是一個連續的旋鈕。最容易中的則是 **γ=1 又沒有每步成本**：那時候動作的值在 ' + DAWDLE.tied_states + '/' + DAWDLE.live_states + ' 個非終止格上**只剩浮點雜訊的差距**，所謂「最佳策略」其實是 argmax 的 tie-break 決定的，而這次的 tie-break 給出一個要走 **' + DAWDLE.steps.toFixed(1) + ' 步**的策略。',
                 en:'A small gamma is an impatient agent, and impatience buys risk: at gamma=' + GAMMAS[0].gamma + ' and ' + GAMMAS[1].gamma + ' the policy takes the short route past the trap (' + (100 * GAMMAS[0].p_trap).toFixed(1) + '% and ' + (100 * GAMMAS[1].p_trap).toFixed(1) + '%), while at ' + GAMMAS[2].gamma + ' and 1.0 it takes the long one (' + (100 * GAMMAS[3].p_trap).toFixed(1) + '%) - two routes swapping, not a dial. The classic mistake is **gamma=1 with no step cost**: the action values then **tie to within float noise** in ' + DAWDLE.tied_states + ' of ' + DAWDLE.live_states + ' non-terminal squares, so "the optimal policy" is whatever argmax\'s tie-break happens to return - here one that takes **' + DAWDLE.steps.toFixed(1) + ' steps**.'}});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'MDP：規則已知時，最好的計畫是算出來的',
         en:'Markov decision processes: the best plan, computed rather than learned'},
  sub:{zh:'一行 backup 方程式，三種把它變成計畫的方法，以及一個數字就能換掉整個計畫',
       en:'one backup equation, three ways to turn it into a plan, and one number that changes the plan'},
  tabs:[
    {id:'backup', label:{zh:'一次 backup', en:'one backup'},
     stage:{zh:'一個格子、一個動作、一個數字', en:'one square, one action, one number'},
     view:VIEW, code:CODE_BACKUP, build:backupFrames,
     idea:{zh:'Q(s,a) ＝ Σ P(s\'|s,a)·[r + γV(s\')]，V(s) 取四個動作的最大值。整天只有這一行，剩下的都是「怎麼把它套下去」。',
           en:'Q(s,a) = sum over s\' of P(s\'|s,a)[r + gamma V(s\')], and V(s) is the max over the four actions. The whole day is this one line and how you apply it.'},
     legend:[['#3fe0dd', {zh:'+1 終點', en:'the +1'}], ['#ff5c5c', {zh:'-1 陷阱', en:'the -1'}]]},
    {id:'vi', label:{zh:'value iteration', en:'value iteration'},
     stage:{zh:'掃到數字不動為止', en:'sweep until nothing moves'},
     view:VIEW, code:CODE_VI, build:viFrames,
     idea:{zh:'沒有存策略，箭頭只是對當前 V 取 argmax。**數字在第 ' + SWEEPS + ' 次才停，策略第 ' + STABLE + ' 次就定了**。',
           en:'No policy is stored; the arrows are argmax over the current V. **The numbers stop at sweep ' + SWEEPS + ', the policy at sweep ' + STABLE + '.**'},
     legend:[['#3fe0dd', {zh:'策略已是最終版', en:'policy already final'}],
             ['#ff5c5c', {zh:'策略還在變', en:'policy still moving'}]]},
    {id:'pi', label:{zh:'policy iteration', en:'policy iteration'},
     stage:{zh:'評估、改進、重複', en:'evaluate, improve, repeat'},
     view:VIEW, code:CODE_PI, build:piFrames,
     idea:{zh:'評估那一步是 Day 71 的線性解；' + PI.rounds + ' 輪、' + PI.solves + ' 次解就停在**精確**最佳解 ' + PI.v_start.toFixed(4) + '。',
           en:'Evaluation is Day 71\'s linear solve; ' + PI.rounds + ' rounds and ' + PI.solves + ' solves stop at the **exact** optimum ' + PI.v_start.toFixed(4) + '.'},
     legend:[['#ff9736', {zh:'目前的策略', en:'the current policy'}],
             ['#3fe0dd', {zh:'已經是最佳', en:'already optimal'}]]},
    {id:'trunc', label:{zh:'截斷評估的陷阱', en:'the truncation trap'},
     stage:{zh:'少做幾次 sweep，便宜但可能是錯的', en:'fewer sweeps is cheaper, and sometimes wrong'},
     view:VIEW, code:CODE_TRUNC, build:truncFrames,
     idea:{zh:'只做一次 sweep 的版本 ' + METHODS[1].rounds + ' 輪就「收斂」，交出的策略在起點只差 ' + (METHODS[0].at_start - METHODS[1].at_start).toFixed(4) + '、但最糟的格子差 ' + METHODS[1].worst_gap.toFixed(4) + '，而且不會報錯。',
           en:'The one-sweep version "converges" in ' + METHODS[1].rounds + ' rounds and hands back a policy that is only ' + (METHODS[0].at_start - METHODS[1].at_start).toFixed(4) + ' behind at the start square but ' + METHODS[1].worst_gap.toFixed(4) + ' behind at its worst - with no error.'},
     legend:[['#3fe0dd', {zh:'每一格都等於最佳', en:'optimal in every square'}],
             ['#ff5c5c', {zh:'安靜地停在爛策略', en:'stopped quietly on a worse one'}]]},
    {id:'cost', label:{zh:'一步值多少錢', en:'what a step costs'},
     stage:{zh:'同一張地圖，四種計畫', en:'the same map, four different plans'},
     view:VIEW, code:CODE_COST, build:costFrames,
     idea:{zh:'−0.01 時 agent 往格子邊界撞來躲開 -1；−2.00 時它**故意跳進 -1**（' + (100 * COSTS[COSTS.length - 1].p_trap).toFixed(0) + '%）。獎勵函數寫什麼，它就照什麼做。',
           en:'At -0.01 the agent bumps into the edge of the grid to stay away from the -1; at -2.00 it **dives into the -1 on purpose** (' + (100 * COSTS[COSTS.length - 1].p_trap).toFixed(0) + '%). It does exactly what the reward function says.'},
     legend:[['#ff9736', {zh:'目前的最佳策略', en:'the optimal policy here'}],
             ['#ff5c5c', {zh:'-1 陷阱', en:'the -1'}]]},
    {id:'gamma', label:{zh:'折扣與期限', en:'the discount'},
     stage:{zh:'γ 決定願意看多遠，吸收速度決定要掃幾次', en:'gamma sets the horizon, absorption sets the work'},
     view:VIEW, code:CODE_GAMMA, build:gammaFrames,
     idea:{zh:'1/(1−γ) 是隱含的視野；γ 小的時候策略改走陷阱旁邊的近路。而 γ=1 又沒有每步成本時，' + DAWDLE.tied_states + '/' + DAWDLE.live_states + ' 個非終止格的動作值只差浮點雜訊，「最佳」是 tie-break 決定的（' + DAWDLE.steps.toFixed(1) + ' 步）。',
           en:'1/(1-gamma) is the implied horizon, and a small gamma switches the policy onto the short route past the trap. With gamma=1 and no step cost the actions tie to within float noise in ' + DAWDLE.tied_states + ' of ' + DAWDLE.live_states + ' non-terminal squares, so "optimal" is decided by the tie-break (' + DAWDLE.steps.toFixed(1) + ' steps).'},
     legend:[['#3fe0dd', {zh:'掃描次數', en:'sweeps to converge'}],
             ['#ff9736', {zh:'折扣', en:'the discount'}]]}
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
