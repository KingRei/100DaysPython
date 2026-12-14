// DAY: 77
// TITLE_ZH: Distributional RL：學整個報酬分布，而不只是它的平均
// TITLE_EN: Distributional RL: learning the whole spread, not just the average of it
// SUB_ZH: Day 76 每個 (state, action) 存一個數字：Q(s, a)，也就是報酬的平均。今天那個數字變成一整個分布 Z(s, a)，而第一件掉出來的事，是平均值根本答不了的問題：兩條回家的路，平均完全一樣（都是 -15），其中一條每五個早上就讓你困在路上一次。C51 把「值」釘死在一格格的網格上去學機率；QR-DQN 反過來把「機率」釘死成 1/N 去學值。兩者的代價都量得出來：C51 的 support 只要短 13，平均就被挪走 1.8、平手變成偏好那條危險的路；QR 的 Huber 寬度只要大過兩個結果之間的距離（這裡是 2），兩個結果就被攪成一個數字。
// SUB_EN: Day 76 kept one number per (state, action): Q(s, a), the mean return. Today that number becomes a whole distribution, Z(s, a), and the first thing that falls out is a question the mean cannot answer: two routes home with exactly the same average (-15), one of which strands you one morning in five. C51 pins the values to a grid and learns the probabilities; QR-DQN pins the probabilities to 1/N and learns the values. Both costs are measurable: a C51 support that stops 13 short of the worst case moves the mean by 1.8 and turns the tie into a preference for the risky route, and a Huber width larger than the gap between two outcomes (2 here) blurs them into one number.
// FOLDER: day%2077%20-%20distributional%20rl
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
function caps(sh, o){
  if (o.cap) sh.push(fitT(4.9, 5.62, o.cap, {c:o.capc || COL.pale, fs:.30}));
  if (o.cap2) sh.push(fitT(4.9, 6.06, o.cap2, {c:COL.grey, fs:.26}));
  return sh;
}
const side = (sh, x, y0, lines, dy) => (lines || []).forEach((l, k) =>
  sh.push(fitT(x, y0 + k * (dy || .5), l[0], {anchor:'start', c:l[1] || COL.pale, fs:l[2] || .30})));
const F3 = x => Number(x).toFixed(3);
const F2 = x => Number(x).toFixed(2);
const F1 = x => Number(x).toFixed(1);
const F0 = x => Math.round(Number(x));
const FAST = {"-43": 0.1, "-35": 0.1, "-10": 0.4, "-8": 0.4};
const SLOW = {"-16": 0.5, "-14": 0.5};
const TIE = [{"from the start": "the fast road", "mean return": -15.0, "worst case": -43.0, "P(worse than -20)": 0.2, "CVaR at 20%": -39.0, "outcomes": {"-43.0": 0.1, "-35.0": 0.1, "-10.0": 0.4, "-8.0": 0.4}}, {"from the start": "the slow road", "mean return": -15.0, "worst case": -16.0, "P(worse than -20)": 0.0, "CVaR at 20%": -16.0, "outcomes": {"-16.0": 0.5, "-14.0": 0.5}}];
const LOSS = {"samples": 4000, "sample mean": -15.021, "atoms of the true distribution": {"-43.0": 0.1, "-35.0": 0.1, "-10.0": 0.4, "-8.0": 0.4}, "true mean": -15.0, "rows": [{"tau": 0.05, "squared error fits": -15.02, "pinball fits": -43.0, "Huber pinball fits": -42.52, "the true quantile": -43.0}, {"tau": 0.15, "squared error fits": -15.02, "pinball fits": -35.0, "Huber pinball fits": -34.59, "the true quantile": -35.0}, {"tau": 0.5, "squared error fits": -15.02, "pinball fits": -9.94, "Huber pinball fits": -9.49, "the true quantile": -10.0}, {"tau": 0.75, "squared error fits": -15.02, "pinball fits": -8.06, "Huber pinball fits": -8.49, "the true quantile": -8.0}, {"tau": 0.95, "squared error fits": -15.02, "pinball fits": -8.0, "Huber pinball fits": -8.08, "the true quantile": -8.0}]};
const PROJ = [{"atoms": 5, "spacing": 10.25, "mean it reports": -15.0, "Wasserstein-1 error": 3.395, "Cramer error": 1.057}, {"atoms": 11, "spacing": 4.1, "mean it reports": -15.0, "Wasserstein-1 error": 0.928, "Cramer error": 0.474}, {"atoms": 21, "spacing": 2.05, "mean it reports": -15.0, "Wasserstein-1 error": 0.292, "Cramer error": 0.23}, {"atoms": 51, "spacing": 0.82, "mean it reports": -15.0, "Wasserstein-1 error": 0.293, "Cramer error": 0.233}];
const NARROW = [{"lowest atom": -43.0, "reaches the real worst case": true, "fast road appears to be worth": -15.0, "slow road appears to be worth": -15.0, "it would now pick": "a coin toss", "CVaR it reports for the fast road": -39.0}, {"lowest atom": -34.0, "reaches the real worst case": false, "fast road appears to be worth": -14.0, "slow road appears to be worth": -15.0, "it would now pick": "the fast road", "CVaR it reports for the fast road": -34.0}, {"lowest atom": -30.0, "reaches the real worst case": false, "fast road appears to be worth": -13.2, "slow road appears to be worth": -15.0, "it would now pick": "the fast road", "CVaR it reports for the fast road": -30.0}, {"lowest atom": -24.0, "reaches the real worst case": false, "fast road appears to be worth": -12.0, "slow road appears to be worth": -15.0, "it would now pick": "the fast road", "CVaR it reports for the fast road": -24.0}];
const KAPPA = {"rows": [{"kappa": 0.1, "lowest quantile": -42.87, "middle quantile": -9.91, "highest quantile": -8.06, "spread of the good quantiles": 1.99, "how far they sit from either outcome": 0.09, "Wasserstein-1": 0.676}, {"kappa": 0.25, "lowest quantile": -42.67, "middle quantile": -9.76, "highest quantile": -8.16, "spread of the good quantiles": 1.9, "how far they sit from either outcome": 0.23, "Wasserstein-1": 0.791}, {"kappa": 1.0, "lowest quantile": -41.81, "middle quantile": -9.44, "highest quantile": -8.62, "spread of the good quantiles": 1.76, "how far they sit from either outcome": 0.61, "Wasserstein-1": 1.172}, {"kappa": 4.0, "lowest quantile": -37.99, "middle quantile": -10.96, "highest quantile": -9.16, "spread of the good quantiles": 3.99, "how far they sit from either outcome": 1.08, "Wasserstein-1": 2.45}], "true lowest": -43.0, "true middle": -10.0, "true highest": -8.0, "quantiles that should sit on the two good outcomes": 9, "their true spread": 2.0, "the two good outcomes are": 2.0};
const LEARN = {"episodes": 6000, "n": 11, "rows": [{"from the start": "the fast road", "true mean": -15.0, "one number (TD)": -15.12, "C51 mean": -15.12, "QR mean": -14.39, "C51 Wasserstein-1": 1.86, "QR Wasserstein-1": 1.38, "true CVaR 20%": -39.0, "C51 CVaR 20%": -38.85, "QR CVaR 20%": -34.74}, {"from the start": "the slow road", "true mean": -15.0, "one number (TD)": -14.95, "C51 mean": -15.02, "QR mean": -14.92, "C51 Wasserstein-1": 1.98, "QR Wasserstein-1": 0.77, "true CVaR 20%": -16.0, "C51 CVaR 20%": -19.32, "QR CVaR 20%": -15.34}]};
const RISK = [{"alpha": 0.05, "exact, fast road": -43.0, "exact, slow road": -16.0, "the exact choice": "the slow road", "learned, fast road": -42.04, "learned, slow road": -15.61, "the learned choice": "the slow road"}, {"alpha": 0.1, "exact, fast road": -43.0, "exact, slow road": -16.0, "the exact choice": "the slow road", "learned, fast road": -41.31, "learned, slow road": -15.53, "the learned choice": "the slow road"}, {"alpha": 0.2, "exact, fast road": -39.0, "exact, slow road": -16.0, "the exact choice": "the slow road", "learned, fast road": -34.52, "learned, slow road": -15.43, "the learned choice": "the slow road"}, {"alpha": 0.5, "exact, fast road": -21.6, "exact, slow road": -16.0, "the exact choice": "the slow road", "learned, fast road": -19.74, "learned, slow road": -15.26, "the learned choice": "the slow road"}, {"alpha": 1.0, "exact, fast road": -15.0, "exact, slow road": -15.0, "the exact choice": "a coin toss", "learned, fast road": -14.38, "learned, slow road": -15.02, "the learned choice": "the fast road"}];
const MEANQ = {"seeds": 8, "n": 21, "rows": [{"table": "one number (TD)", "median |error|": 0.085, "mean |error|": 0.142, "sem": 0.04, "worst": 0.584, "errors all the same sign": false, "signed mean": -0.06}, {"table": "C51", "median |error|": 0.071, "mean |error|": 0.153, "sem": 0.043, "worst": 0.621, "errors all the same sign": false, "signed mean": -0.115}, {"table": "QR", "median |error|": 0.298, "mean |error|": 0.552, "sem": 0.13, "worst": 1.35, "errors all the same sign": true, "signed mean": 0.552}], "QR minus TD, paired by seed": 0.41, "its sem": 0.083};
const QTRUE = [-43.0, -35.0, -10.0, -10.0, -10.0, -10.0, -10.0, -8.0, -8.0, -8.0, -8.0];
const QROW_0_1 = [-42.866, -34.971, -10.053, -10.002, -9.961, -9.913, -9.837, -8.182, -8.135, -8.102, -8.064];
const QROW_4_0 = [-37.993, -33.61, -13.156, -12.062, -11.426, -10.965, -10.592, -10.264, -9.956, -9.628, -9.164];
const VMIN = -43.0, VMAX = -2.0;
const PX0 = 1.05, PW = 7.60;
const px = v => PX0 + PW * (v - (VMIN - 2)) / ((VMAX + 2) - (VMIN - 2));
const atoms = d => Object.keys(d).map(Number).sort((a, b) => a - b);
const meanOf = d => atoms(d).reduce((t, v) => t + v * d[String(v)], 0);
function cvarOf(d, al){
  let need = al, tot = 0;
  atoms(d).forEach(v => { const take = Math.min(d[String(v)], need);
                          tot += take * v; need -= take; });
  return tot / al;
}
function distRow(sh, d, y, h, st, showP){
  const vs = atoms(d), top = Math.max.apply(null, vs.map(v => d[String(v)]));
  sh.push(S.e(px(VMIN - 2), y, px(VMAX + 2), y, {s:'ghost'}));
  let lastX = -99, drop = 0;
  vs.forEach(v => {
    const p = d[String(v)], x = px(v), bh = Math.max(h * p / top, .06);
    drop = (x - lastX < .60) ? .30 : 0; lastX = x;
    sh.push(S.r(x - .07, y, .14, bh, st, null));
    sh.push(fitT(x, y - .22 - drop, String(v), {c:COL.grey, fs:.22}));
    if (showP) sh.push(fitT(x, y + bh + .24 + drop, F2(p), {c:COL.orangeL, fs:.22}));
  });
}

const CODE_TIE = [
  "fast = {-43: .1, -35: .1, -10: .4, -8: .4}",
  "slow = {-16: .5, -14: .5}",
  "",
  "mean(fast) == mean(slow)        # -15.0 both",
  "cvar(fast, 0.2)                 # -39.0",
  "cvar(slow, 0.2)                 # -16.0"];

const CODE_LOSS = [
  "def pinball(u, tau):",
  "    return u * (tau - (1.0 if u < 0 else 0.0))",
  "",
  "# squared error  -> the mean, whatever tau says",
  "# pinball(tau)   -> the point with tau of the mass below it"];

const CODE_C51 = [
  "def project(dist, z):",
  "    out = zeros(len(z)); dz = z[1] - z[0]",
  "    for v, p in dist.items():",
  "        v = min(max(v, z[0]), z[-1])      # <- clamped",
  "        b = (v - z[0]) / dz",
  "        lo, hi = floor(b), ceil(b)",
  "        if lo == hi:                     # landed on a tick",
  "            out[lo] += p",
  "        else:",
  "            out[lo] += p * (hi - b)",
  "            out[hi] += p * (b - lo)",
  "    return out"];

const CODE_QR = [
  "u = targets[None, :] - theta[:, None]",
  "d = clip(u, -kappa, kappa)          # Huber derivative",
  "w = abs(taus[:, None] - (u < 0))",
  "theta[s, a] += alpha_k * (w * d / kappa).mean(axis=1)",
  "theta[s, a].sort()"];

const CODE_RISK = [
  "def cvar(dist, alpha):",
  "    need, total = alpha, 0.0",
  "    for v, p in sorted(dist.items()):",
  "        take = min(p, need)             # split the atom",
  "        total += take * v",
  "        need -= take",
  "    return total / alpha"];

const CODE_CMP = [
  "q         = expected_td(episodes)             # one number",
  "probs, z  = categorical_td(episodes, n)       # C51",
  "theta, _  = quantile_td(episodes, n)          # QR-DQN",
  "",
  "# all three recover the mean; only two have a tail"];

function tieFrames(){
  const F = new Frames();
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .72, {zh:'同一個平均，兩個完全不同的早上',
                            en:'the same average, two completely different mornings'},
                 {c:COL.tealL, fs:.30}));
    sh.push(fitT(.95, 1.55, {zh:'走快的那條', en:'the fast road'},
                 {anchor:'start', c:COL.orangeL, fs:.26}));
    distRow(sh, FAST, 2.05, .95, k === 2 ? 'hot' : 'ok', true);
    if (k >= 1){
      sh.push(fitT(.95, 3.70, {zh:'走慢的那條', en:'the slow road'},
                   {anchor:'start', c:COL.tealL, fs:.26}));
      distRow(sh, SLOW, 4.20, .95, 'ok', true);
    }
    if (k === 2){
      sh.push(S.e(px(-15), 1.85, px(-15), 5.30, {s:'act'}));
      sh.push(fitT(px(-15), 5.52, {zh:'兩條路的平均都在這裡：-15.0',
                                   en:'both averages sit here: -15.0'},
                   {c:COL.purpleL, fs:.26}));
    }
    F.push({shapes:sh, line:k === 0 ? 0 : (k === 1 ? 1 : 3), view:VIEW,
            panels:[{lbl:'mean, fast', chips:[chip(F1(meanOf(FAST)), 'idle')]},
                    {lbl:'mean, slow', chips:[chip(F1(meanOf(SLOW)), 'idle')]},
                    {lbl:'CVaR 20%, fast', chips:[chip(F1(cvarOf(FAST, .2)), 'bad')]},
                    {lbl:'CVaR 20%, slow', chips:[chip(F1(cvarOf(SLOW, .2)), 'ok')]}],
            msg:k === 0
              ? {zh:'走快的那條路有四種結果：八成是個好早上（-8 或 -10），兩成被塞在路上（-35 或 -43）。這不是估計值，是這個世界確切的回報分布——小到可以用一次反向傳遞直接寫下來。',
                 en:'The fast road has four outcomes: four mornings in five are good (-8 or -10) and one in five is spent stuck (-35 or -43). This is not an estimate - the world is small enough to write the exact return distribution down in one backward pass.'}
              : (k === 1
                 ? {zh:'走慢的那條只有兩種結果，而且都很平淡：-14 或 -16。兩條路的**形狀**差得不能再多了。',
                    en:'The slow road has two outcomes and both are dull: -14 or -16. The two **shapes** could hardly differ more.'}
                 : {zh:'但它們的平均**一模一樣**，都是 -15.0。所以 Day 76 之前的每一個演算法對這兩條路完全無差異——真正決定你每天開哪一條的，是 argmax 的平手拆解規則。',
                    en:'And their averages are **identical**, both -15.0. Every algorithm up to Day 76 is therefore exactly indifferent between them, and what decides which one you drive every day is the argmax tie-break.'})});
  });
  return F.list;
}

function lossFrames(){
  const F = new Frames();
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .72, {zh:'拿回什麼，是損失函數的形狀決定的',
                            en:'what you get back is decided by the shape of the loss'},
                 {c:COL.tealL, fs:.30}));
    const X0 = 1.00, W = 3.60, Y0 = 4.70, H = 3.10;
    const qx = u => X0 + W * (u + 6) / 12, qy = p => Y0 - H * Math.min(p, 5.4) / 5.4;
    sh.push(S.e(qx(-6), Y0, qx(6), Y0, {s:'ghost'}));
    sh.push(S.e(qx(0), Y0, qx(0), Y0 - H, {s:'ghost'}));
    for (let i = 0; i < 48; i++){
      const u1 = -6 + i * .25, u2 = u1 + .25;
      sh.push(S.e(qx(u1), qy(u1 * u1 / 7), qx(u2), qy(u2 * u2 / 7), {s:'ghost'}));
    }
    sh.push(fitT(qx(3.4), qy(1.1), {zh:'平方誤差', en:'squared error'},
                 {anchor:'start', c:COL.grey, fs:.24}));
    [[.1, COL.cyan], [.5, COL.tealL], [.9, COL.orangeL]].forEach(t => {
      const tau = t[0];
      const f = u => u * (tau - (u < 0 ? 1 : 0));
      sh.push(S.e(qx(-6), qy(f(-6)), qx(0), qy(0), {s:'ok', c:t[1]}));
      sh.push(S.e(qx(0), qy(0), qx(6), qy(f(6)), {s:'ok', c:t[1]}));
      sh.push(fitT(qx(-5.9), qy(f(-5.9)) - .22, 'tau = ' + F1(tau),
                   {anchor:'start', c:t[1], fs:.22}));
    });
    const cols = [5.30, 6.60, 7.90, 9.10];
    [{zh:'tau', en:'tau'}, {zh:'平方誤差', en:'squared'},
     {zh:'pinball', en:'pinball'}, {zh:'真值', en:'the truth'}]
      .forEach((h, i) => sh.push(fitT(cols[i], 1.35, h, {c:COL.grey, fs:.24})));
    LOSS.rows.forEach((r, i) => {
      const y = 1.90 + i * .52;
      const hot = k === 1;
      sh.push(fitT(cols[0], y, F2(r.tau), {c:COL.grey, fs:.24}));
      sh.push(fitT(cols[1], y, F2(r['squared error fits']),
                   {c:k === 0 ? COL.orangeL : COL.grey, fs:.24}));
      sh.push(fitT(cols[2], y, F2(r['pinball fits']),
                   {c:hot ? COL.cyan : COL.grey, fs:.24}));
      sh.push(fitT(cols[3], y, F2(r['the true quantile']),
                   {c:hot ? COL.orangeL : COL.grey, fs:.24}));
    });
    F.push({shapes:caps(sh, {cap:k === 0
            ? {zh:'同一批 ' + LOSS.samples + ' 個報酬，用三種損失各配一個數字',
               en:'one number fitted to the same ' + LOSS.samples + ' returns, three ways'}
            : {zh:'pinball 那一欄逐列跟著真值跑', en:'the pinball column tracks the truth, row by row'}}),
            line:k === 0 ? 1 : 4, view:VIEW,
            panels:[{lbl:'sample mean', chips:[chip(F2(LOSS['sample mean']), 'hot')]},
                    {lbl:'true mean', chips:[chip(F2(LOSS['true mean']), 'idle')]},
                    {lbl:'rows', chips:[chip(String(LOSS.rows.length), 'idle')]}],
            msg:k === 0
              ? {zh:'先看「平方誤差」那一欄：**每一列都是同一個數字**（' + F2(LOSS['sample mean']) + '）。平方誤差只有一個最小值，而它就是平均——你問哪個 tau 都沒用。',
                 en:'Read the squared-error column first: **it is the same number on every row** (' + F2(LOSS['sample mean']) + '). A squared error has one minimiser and it is the mean, whatever tau you asked for.'}
              : {zh:'pinball 把「低估」罰 tau、「高估」罰 1 - tau。這個不對稱就是全部的機制：它把最小值移到「底下剛好有 tau 的機率」那一點。QR-DQN 整個方法就建在這一行上。',
                 en:'The pinball loss charges tau for being under and 1 - tau for being over. That asymmetry is the entire mechanism: it moves the minimiser to the point with tau of the mass below it. The whole of QR-DQN is built on this one line.'}});
  });
  return F.list;
}

function c51Frames(){
  const F = new Frames();
  const v = curV();
  const rows = v === 0 ? PROJ : NARROW;
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .72, v === 0
                 ? {zh:'C51：值釘在網格上，動的是機率',
                    en:'C51: the values are pinned to a grid, the probabilities move'}
                 : {zh:'當 support 不夠長', en:'when the support does not reach'},
                 {c:COL.tealL, fs:.30}));
    if (v === 0){
      PROJ.forEach((r, i) => {
        const y = 1.50 + i * 1.05;
        const n = r.atoms, dz = (VMAX - VMIN) / (n - 1);
        sh.push(fitT(.95, y + .20, 'n = ' + n, {anchor:'end', c:COL.cyan, fs:.24}));
        sh.push(S.e(px(VMIN), y, px(VMAX), y, {s:'ghost'}));
        for (let j = 0; j < n; j++)
          sh.push(S.e(px(VMIN + j * dz), y - .10, px(VMIN + j * dz), y, {s:'ghost'}));
        if (k === 1){
          atoms(FAST).forEach(av => {
            const b = (av - VMIN) / dz, lo = Math.floor(b), hi = Math.ceil(b);
            const p = FAST[String(av)];
            [[lo, hi - b], [hi, b - lo]].forEach(pair => {
              const share = (lo === hi) ? (pair[0] === lo ? 1 : 0) : pair[1];
              if (share <= 1e-9) return;
              const x = px(VMIN + pair[0] * dz);
              sh.push(S.r(x - .06, y, .12, Math.max(.70 * p * share / .4, .05),
                          'ok', null));
            });
          });
        } else {
          atoms(FAST).forEach(av =>
            sh.push(S.r(px(av) - .06, y, .12,
                        Math.max(.70 * FAST[String(av)] / .4, .05), 'hot', null)));
        }
        sh.push(fitT(8.95, y + .20, 'W1 ' + F2(r['Wasserstein-1 error']),
                     {anchor:'end', c:k === 1 ? COL.cyan : COL.grey, fs:.22}));
        sh.push(fitT(8.95, y - .14, {zh:'平均 ' + F1(r['mean it reports']),
                                     en:'mean ' + F1(r['mean it reports'])},
                     {anchor:'end', c:COL.orangeL, fs:.22}));
      });
    } else {
      NARROW.forEach((r, i) => {
        const y = 1.60 + i * 1.00;
        const ok = r['reaches the real worst case'];
        sh.push(fitT(.95, y, {zh:'最低 ' + F0(r['lowest atom']),
                              en:'floor ' + F0(r['lowest atom'])},
                     {anchor:'end', c:ok ? COL.cyan : COL.red, fs:.24}));
        sh.push(S.e(px(r['lowest atom']), y, px(VMAX), y, {s:ok ? 'ok' : 'bad'}));
        if (k === 1){
          sh.push(fitT(4.60, y + .34, {zh:'快 ' + F1(r['fast road appears to be worth']) +
                                           '　慢 ' + F1(r['slow road appears to be worth']),
                                       en:'fast ' + F1(r['fast road appears to be worth']) +
                                          '   slow ' + F1(r['slow road appears to be worth'])},
                       {c:ok ? COL.grey : COL.red, fs:.23}));
          sh.push(fitT(8.95, y, r['it would now pick'],
                       {anchor:'end', c:ok ? COL.cyan : COL.red, fs:.23}));
        }
        if (!ok)
          sh.push(S.r(px(VMIN) - .08, y - .16, px(r['lowest atom']) - px(VMIN) + .16,
                      .32, 'bad', null));
      });
    }
    F.push({shapes:caps(sh, {cap:v === 0
            ? (k === 0 ? {zh:'精確分布的四個原子', en:'the four atoms of the exact distribution'}
                       : {zh:'每個原子分給左右兩個格點，比例剛好保住平均',
                          en:'each atom is split between its two neighbours in the proportion that keeps the mean'})
            : {zh:'紅色是被剪掉的那一段——真正最糟的早上是 ' + VMIN,
               en:'the red stretch is what gets clamped away; the real worst morning is ' + VMIN}}),
            line:v === 0 ? (k === 0 ? 1 : 6) : 3, view:VIEW,
            panels:v === 0
              ? PROJ.slice(1).map(r => ({lbl:'W1 at n=' + r.atoms,
                  chips:[chip(F2(r['Wasserstein-1 error']), r.atoms >= 21 ? 'ok' : 'idle')]}))
              : [{lbl:'real worst', chips:[chip(String(VMIN), 'idle')]},
                 {lbl:'floor -30 says', chips:[chip(F1(NARROW[2]['fast road appears to be worth']), 'bad')]},
                 {lbl:'the truth', chips:[chip(F1(meanOf(FAST)), 'ok')]}],
            msg:v === 0
              ? (k === 0
                 ? {zh:'C51 先把值固定成一排格點，再去學每個格點上的機率。格點越密，形狀越像；但格點是**你自己選的**，而不是學出來的。',
                    en:'C51 fixes the values as a row of ticks and learns a probability for each one. The denser the ticks the better the shape - but the ticks are **your choice**, not something it learns.'}
                 : {zh:'投影把每個原子分給左右兩個格點，比例剛好讓平均不動——所以每一列的平均都還是 -15.0，只有形狀被磨鈍。W1 從 ' + F2(PROJ[0]['Wasserstein-1 error']) + ' 降到 ' + F2(PROJ[PROJ.length - 1]['Wasserstein-1 error']) + '。',
                    en:'The projection splits each atom between its two neighbours in exactly the proportion that keeps the mean, so every row still reports -15.0 and only the shape blurs. W1 falls from ' + F2(PROJ[0]['Wasserstein-1 error']) + ' to ' + F2(PROJ[PROJ.length - 1]['Wasserstein-1 error']) + '.'})
              : (k === 0
                 ? {zh:'但格點有兩端，而超過兩端的東西會被**夾**到端點上。最糟的早上是 ' + VMIN + '；只要你的下界設在它上面，那一段就被剪掉了。',
                    en:'But the ticks have ends, and anything past them is **clamped** onto the end. The worst morning is ' + VMIN + '; set your floor above it and that stretch is simply deleted.'}
                 : {zh:'於是走快的那條看起來值 ' + F1(NARROW[2]['fast road appears to be worth']) + ' 而不是 -15.0，平手變成「它比較好」，而印出來的那張直方圖**加起來仍然是 1**。沒有任何東西會告訴你 support 設短了。',
                    en:'So the fast road looks like ' + F1(NARROW[2]['fast road appears to be worth']) + ' instead of -15.0, the tie turns into a preference for it, and the histogram it prints **still sums to one**. Nothing in the output says the support was too short.'})});
  });
  return F.list;
}

function qrFrames(){
  const F = new Frames();
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .72, {zh:'QR-DQN：機率釘成 1/N，動的是值',
                            en:'QR-DQN: the probabilities are pinned to 1/N, the values move'},
                 {c:COL.tealL, fs:.30}));
    const rows = [[{zh:'真值', en:'the truth'}, QTRUE, 'hot', null],
                  [{zh:'kappa = 0.10', en:'kappa = 0.10'}, QROW_0_1, 'ok',
                   KAPPA.rows[0]['Wasserstein-1']],
                  [{zh:'kappa = 4.00', en:'kappa = 4.00'}, QROW_4_0, 'bad',
                   KAPPA.rows[KAPPA.rows.length - 1]['Wasserstein-1']]];
    rows.slice(0, k + 1).forEach((r, i) => {
      const y = 1.70 + i * 1.25;
      sh.push(fitT(1.05, y + .48, r[0], {anchor:'start', c:COL.pale, fs:.25}));
      sh.push(S.e(px(VMIN - 2), y, px(VMAX + 2), y, {s:'ghost'}));
      r[1].forEach(v => sh.push(S.r(px(v) - .055, y - .26, .11, .52, r[2], null)));
      if (r[3] != null)
        sh.push(fitT(9.30, y, 'W1 ' + F2(r[3]), {anchor:'end', c:COL.grey, fs:.23}));
    });
    [-43, -35, -10, -8].forEach(v =>
      sh.push(fitT(px(v), 1.18, String(v), {c:COL.grey, fs:.22})));
    F.push({shapes:caps(sh, {cap:{zh:'11 個分位數，每一個都是 1/11 的機率',
                                  en:'11 quantiles, each one exactly 1/11 of the mass'}}),
            line:k === 0 ? 0 : 4, view:VIEW,
            panels:KAPPA.rows.map(r => ({lbl:'W1 at kappa ' + F2(r.kappa),
              chips:[chip(F2(r['Wasserstein-1']), r.kappa <= .25 ? 'ok' : (r.kappa >= 4 ? 'bad' : 'idle'))]})),
            msg:k === 0
              ? {zh:'把 C51 裡外翻過來：機率固定成 1/11，位置變成要學的東西。沒有 support 就沒有東西會被夾掉——這是 QR 相對 C51 最乾淨的一個好處。',
                 en:'Turn C51 inside out: the probabilities are fixed at 1/11 and the positions become the thing to learn. With no support there is nothing to clamp - the cleanest advantage QR has over C51.'}
              : (k === 1
                 ? {zh:'kappa = 0.10 學出來的那一排幾乎疊在真值上（W1 ' + F2(KAPPA.rows[0]['Wasserstein-1']) + '）。注意最左邊兩根：尾巴被完整地保留下來了。',
                    en:'At kappa = 0.10 the learned row sits almost on top of the true one (W1 ' + F2(KAPPA.rows[0]['Wasserstein-1']) + '). Look at the two leftmost bars: the tail survives intact.'}
                 : {zh:'但 Huber 的寬度**不是免費的**：在 kappa 寬的帶子裡那個損失就是平方誤差，而平方誤差回傳的是某種平均。' + KAPPA['quantiles that should sit on the two good outcomes'] + ' 個分位數本來該落在兩個好早上（相差 ' + KAPPA['their true spread'] + '）上面——它們不會被攪成一個數字，而是**變成一道斜坡**：到最近那個真實結果的平均距離從 ' + F2(KAPPA.rows[0]['how far they sit from either outcome']) + '（kappa = 0.1）變成 ' + F2(KAPPA.rows[KAPPA.rows.length - 1]['how far they sit from either outcome']) + '（kappa = 4），W1 跟著從 ' + F2(KAPPA.rows[0]['Wasserstein-1']) + ' 變成 ' + F2(KAPPA.rows[KAPPA.rows.length - 1]['Wasserstein-1']) + '。',
                    en:'But the Huber width is **not free**: inside a band of width kappa the loss is a squared error, and a squared error returns a mean. ' + KAPPA['quantiles that should sit on the two good outcomes'] + ' of these quantiles belong on the two good mornings, ' + KAPPA['their true spread'] + ' apart - and they do not collapse into one number, they **turn into a ramp**. The average distance from each of them to the nearer real outcome goes from ' + F2(KAPPA.rows[0]['how far they sit from either outcome']) + ' at kappa = 0.1 to ' + F2(KAPPA.rows[KAPPA.rows.length - 1]['how far they sit from either outcome']) + ' at kappa = 4, and W1 follows: ' + F2(KAPPA.rows[0]['Wasserstein-1']) + ' to ' + F2(KAPPA.rows[KAPPA.rows.length - 1]['Wasserstein-1']) + '.'})});
  });
  return F.list;
}

function riskFrames(){
  const F = new Frames();
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .72, {zh:'風險只是同一排數字的另一種讀法',
                            en:'risk is a different reading of the same row'},
                 {c:COL.tealL, fs:.30}));
    const al = [0.2, 0.5, 1.0][k];
    [[FAST, {zh:'走快的那條', en:'the fast road'}, 1.60, COL.orangeL],
     [SLOW, {zh:'走慢的那條', en:'the slow road'}, 3.45, COL.cyan]].forEach(r => {
      const d = r[0], y = r[2];
      sh.push(fitT(1.05, y + 1.05, r[1], {anchor:'start', c:r[3], fs:.25}));
      sh.push(S.e(px(VMIN - 2), y, px(VMAX + 2), y, {s:'ghost'}));
      let acc = 0;
      atoms(d).forEach(v => {
        const p = d[String(v)];
        const inSlice = acc < al - 1e-9;
        acc += p;
        sh.push(S.r(px(v) - .07, y, .14, Math.max(.80 * p / .5, .08),
                    inSlice ? 'bad' : 'done', null));
        sh.push(fitT(px(v), y - .24, String(v), {c:COL.grey, fs:.21}));
      });
      sh.push(fitT(9.30, y + .30, 'CVaR ' + F1(cvarOf(d, al)),
                   {anchor:'end', c:r[3], fs:.24}));
    });
    sh.push(fitT(4.9, 5.10, {zh:'alpha = ' + F2(al) + '：平均「最糟的那 ' + F0(al * 100) + '%」',
                             en:'alpha = ' + F2(al) + ': average the worst ' + F0(al * 100) + '% of the outcomes'},
                 {c:COL.purpleL, fs:.27}));
    F.push({shapes:caps(sh, {cap:{zh:'紅色就是被平均進 CVaR 的那一段機率',
                                  en:'the red bars are the slice of mass that CVaR averages'}}),
            line:3, view:VIEW,
            panels:[{lbl:'alpha', chips:[chip(F2(al), 'act')]},
                    {lbl:'fast', chips:[chip(F1(cvarOf(FAST, al)), 'bad')]},
                    {lbl:'slow', chips:[chip(F1(cvarOf(SLOW, al)), 'ok')]},
                    {lbl:'picks', chips:[chip(cvarOf(FAST, al) > cvarOf(SLOW, al) + 1e-9
                                              ? 'fast' : (Math.abs(cvarOf(FAST, al) - cvarOf(SLOW, al)) <= 1e-9
                                                          ? 'a tie' : 'slow'), 'ok')]}],
            msg:k === 0
              ? {zh:'CVaR 在 alpha 就是「把最糟的那 alpha 的機率平均起來」。alpha = 0.20 時，走快的那條被平均進來的是 -43 和 -35，得到 ' + F1(cvarOf(FAST, .2)) + '；走慢的只有 -16。',
                 en:'CVaR at alpha averages the worst alpha of the mass. At alpha = 0.20 the fast road averages -43 and -35 into ' + F1(cvarOf(FAST, .2)) + ', while the slow road only has -16 to offer.'}
              : (k === 1
                 ? {zh:'把 alpha 調大就是把紅色往右放。**中間什麼都沒有重新訓練**——這五列只是同一排數字的五種讀法，所以「要多小心」變成一個可以隨時調的旋鈕。',
                    en:'Turning alpha up just extends the red slice rightwards. **Nothing is retrained in between** - these are readings of one row, so "how cautious to be" becomes a dial you can turn at any time.'}
                 : {zh:'alpha = 1 時 CVaR 就是平均，兩條路打平。掃過所有 alpha 找不到任何一個讓走快的那條嚴格比較好——兩條線不是交叉，是在最右端**碰在一起**。換句話說：**在任何程度的謹慎之下，走快的那條都不會比較好，最多只是打平。**',
                    en:'At alpha = 1 CVaR is just the mean and the two tie. A sweep over alpha finds no level at all where the fast road is strictly better - the curves do not cross, they **touch** at the right-hand end. In other words: **under any amount of caution the fast road is never better; at best it ties.**'})});
  });
  return F.list;
}

function cmpFrames(){
  const F = new Frames();
  const fastRow = LEARN.rows.filter(r => r['from the start'].indexOf('fast') >= 0)[0];
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .72, {zh:'同樣的經驗，三張不同的表',
                            en:'the same experience, three different tables'},
                 {c:COL.tealL, fs:.30}));
    const names = [{zh:'一個數字 (TD)', en:'one number (TD)'},
                   {zh:'C51', en:'C51'}, {zh:'QR-DQN', en:'QR-DQN'}];
    const means = [fastRow['one number (TD)'], fastRow['C51 mean'], fastRow['QR mean']];
    const cv = [null, fastRow['C51 CVaR 20%'], fastRow['QR CVaR 20%']];
    const w1v = [null, fastRow['C51 Wasserstein-1'], fastRow['QR Wasserstein-1']];
    names.forEach((n, i) => {
      const y = 1.60 + i * 1.15;
      const col = i === 0 ? COL.tealL : (i === 1 ? COL.cyan : COL.orangeL);
      sh.push(fitT(1.00, y + .86, n, {anchor:'start', c:col, fs:.26}));
      sh.push(fitT(1.25, y + .50, {zh:'平均 ' + F2(means[i]) + '（真值 ' + F1(fastRow['true mean']) + '）',
                                   en:'mean ' + F2(means[i]) + '  (true ' + F1(fastRow['true mean']) + ')'},
                   {anchor:'start', c:COL.grey, fs:.24}));
      if (k === 1){
        sh.push(fitT(1.25, y + .14, cv[i] == null
                     ? {zh:'CVaR 20%：沒有這個欄位', en:'CVaR 20%: no such column'}
                     : {zh:'CVaR 20% ' + F2(cv[i]) + '（真值 ' + F1(fastRow['true CVaR 20%']) + '）',
                        en:'CVaR 20% ' + F2(cv[i]) + '  (true ' + F1(fastRow['true CVaR 20%']) + ')'},
                     {anchor:'start', c:cv[i] == null ? COL.red : col, fs:.24}));
        if (w1v[i] != null)
          sh.push(fitT(9.30, y + .30, 'W1 ' + F2(w1v[i]),
                       {anchor:'end', c:col, fs:.24}));
      }
    });
    sh.push(fitT(4.9, 5.12, {zh:LEARN.episodes + ' 回合、' + LEARN.n + ' 個原子或分位數',
                             en:LEARN.episodes + ' episodes, ' + LEARN.n + ' atoms or quantiles'},
                 {c:COL.grey, fs:.25}));
    F.push({shapes:caps(sh, {cap:k === 0
            ? {zh:'三張表都把平均學回來了', en:'all three recover the mean'}
            : {zh:'只有兩張表有第二行', en:'only two of them have a second line'}}),
            line:k === 0 ? 1 : 4, view:VIEW,
            panels:MEANQ.rows.map(r => ({lbl:r.table,
              chips:[chip(F3(r['mean |error|']), r.table === 'QR' ? 'bad' : 'idle')]})),
            msg:k === 0
              ? {zh:'三張表拿到一模一樣的經驗，也都把平均學回 -15 附近。右邊的面板是八個 seed 的平均誤差（n = ' + MEANQ.n + '）：C51 跟純 TD 分不出來，**QR 明顯比較差，而且 ' + (2 * MEANQ.seeds) + ' 個誤差全部同號**——那是偏差不是雜訊：一排 Huber 配出來的分位數取平均，本來就不是一個無偏的平均。',
                 en:'All three see identical experience and all three land near -15. The panels on the right are the mean |error| over eight seeds (n = ' + MEANQ.n + '): C51 is indistinguishable from plain TD, and **QR is worse with all ' + (2 * MEANQ.seeds) + ' of its errors pointing the same way** - a bias, not noise, because the mean of a row of Huber-fitted quantiles is not an unbiased mean.'}
              : {zh:'差別在第二行。走快的那條真正的 CVaR 20% 是 ' + F1(fastRow['true CVaR 20%']) + '，C51 讀到 ' + F2(fastRow['C51 CVaR 20%']) + '、QR 讀到 ' + F2(fastRow['QR CVaR 20%']) + '——而只存一個數字的那張表**連這一欄都沒有**。這才是多出來那些數字買到的東西：不是更準的平均，是一個原本問不出口的問題。',
                 en:'The difference is the second line. The fast road\'s true CVaR at 20% is ' + F1(fastRow['true CVaR 20%']) + '; C51 reads ' + F2(fastRow['C51 CVaR 20%']) + ' and QR ' + F2(fastRow['QR CVaR 20%']) + ' - and the table that keeps one number **has no such column at all**. That is what the extra numbers buy: not a better average, but a question you could not ask before.'}});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'Distributional RL：學整個報酬分布，而不只是它的平均',
         en:'Distributional RL: learning the whole spread, not just the average of it'},
  sub:{zh:'同一條 Bellman 更新，左邊換成一整個分布',
       en:'the same Bellman update, with a whole distribution on the left of it'},
  tabs:[
    {id:'tie', label:{zh:'平均看不出來的事', en:'what the average hides'},
     stage:{zh:'兩條回家的路，平均一模一樣', en:'two routes home with identical averages'},
     view:VIEW, code:CODE_TIE, build:tieFrames,
     idea:{zh:'兩條路都是 -15.0；CVaR 20% 一個 ' + F1(cvarOf(FAST, .2)) + '、一個 ' + F1(cvarOf(SLOW, .2)) + '。',
           en:'Both average -15.0; their CVaR at 20% is ' + F1(cvarOf(FAST, .2)) + ' against ' + F1(cvarOf(SLOW, .2)) + '.'},
     legend:[['#ff9736', {zh:'走快的那條', en:'the fast road'}],
             ['#3fe0dd', {zh:'走慢的那條', en:'the slow road'}]]},
    {id:'loss', label:{zh:'是損失決定你拿到什麼', en:'the loss decides what you get'},
     stage:{zh:'平方誤差給平均，pinball 給分位數',
            en:'a squared error gives the mean, pinball gives a quantile'},
     view:VIEW, code:CODE_LOSS, build:lossFrames,
     idea:{zh:'平方誤差那一欄每列都是 ' + F2(LOSS['sample mean']) + '，不管你問哪個 tau。',
           en:'The squared-error column is ' + F2(LOSS['sample mean']) + ' on every row, whatever tau was asked for.'},
     legend:[['#00ffff', {zh:'tau = 0.1', en:'tau = 0.1'}],
             ['#ff9736', {zh:'tau = 0.9', en:'tau = 0.9'}],
             ['#8fa3ac', {zh:'平方誤差', en:'squared error'}]]},
    {id:'c51', label:{zh:'C51', en:'C51'},
     stage:{zh:'值固定，機率在動', en:'fixed values, moving probabilities'},
     view:VIEW, code:CODE_C51, build:c51Frames,
     variants:[{zh:'投影', en:'the projection'}, {zh:'support 太短', en:'a support too short'}],
     idea:{zh:'投影保住平均，但 support 少 13 就讓平均跑掉 ' + F1(Math.abs(NARROW[2]['fast road appears to be worth'] - meanOf(FAST))) + '。',
           en:'The projection keeps the mean, but a support 13 short moves it by ' + F1(Math.abs(NARROW[2]['fast road appears to be worth'] - meanOf(FAST))) + '.'},
     legend:[['#3fe0dd', {zh:'落在網格上', en:'on the grid'}],
             ['#ff5c5c', {zh:'被夾掉的那一段', en:'clamped away'}]]},
    {id:'qr', label:{zh:'QR-DQN', en:'QR-DQN'},
     stage:{zh:'機率固定，值在動', en:'fixed probabilities, moving values'},
     view:VIEW, code:CODE_QR, build:qrFrames,
     idea:{zh:'沒有 support 就沒有夾擠，但 kappa = 4 讓該落在真實結果上的分位數平均偏離 ' + F2(KAPPA.rows[KAPPA.rows.length - 1]['how far they sit from either outcome']) + '。',
           en:'No support means no clamping, but at kappa = 4 the quantiles sit ' + F2(KAPPA.rows[KAPPA.rows.length - 1]['how far they sit from either outcome']) + ' from the outcomes they belong on.'},
     legend:[['#ff9736', {zh:'真值', en:'the truth'}],
             ['#3fe0dd', {zh:'kappa 小', en:'small kappa'}],
             ['#ff5c5c', {zh:'kappa = 4', en:'kappa = 4'}]]},
    {id:'risk', label:{zh:'風險是一種讀法', en:'risk is a reading'},
     stage:{zh:'CVaR：把最糟的那一段平均起來',
            en:'CVaR: average the worst slice of the mass'},
     view:VIEW, code:CODE_RISK, build:riskFrames,
     idea:{zh:'五個 alpha，五種讀法，中間沒有重新訓練；沒有任何 alpha 讓快的那條比較好。',
           en:'Five alphas, five readings, nothing retrained in between - and no alpha where the fast road is better.'},
     legend:[['#ff5c5c', {zh:'被平均進去的那一段', en:'the slice being averaged'}],
             ['#7f9aa3', {zh:'其餘', en:'the rest'}]]},
    {id:'compare', label:{zh:'三張表', en:'three tables'},
     stage:{zh:'同樣的經驗，誰學到了什麼', en:'the same experience, and what each one learned'},
     view:VIEW, code:CODE_CMP, build:cmpFrames,
     idea:{zh:'平均三張都學得到；CVaR 只有兩張有，而 QR 的平均還比 TD 差。',
           en:'All three get the mean; only two have a CVaR, and QR is worse at the mean than TD.'},
     legend:[['#3fe0dd', {zh:'C51', en:'C51'}], ['#ff9736', {zh:'QR-DQN', en:'QR-DQN'}],
             ['#00aaaa', {zh:'一個數字', en:'one number'}]]}
  ]};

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
