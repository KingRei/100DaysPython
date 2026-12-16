// DAY: 79
// TITLE_ZH: A2C 與 GAE：把梯度裡的報酬換成 critic 的預測，以及這會花掉什麼
// TITLE_EN: A2C and GAE: replacing the return in the policy gradient with a prediction of it, and what that costs
// SUB_ZH: Day 78 給每一步的權重是 G_t——那一步之後真正收到的報酬，無偏但很吵（要 148 個回合，估計值才跟梯度本身一樣大）。今天多一張表：critic 負責預測那個報酬，而權重改成用它的預測組出來的 advantage。GAE 就是兩端之間的那個旋鈕：lambda=0 只看一步，lambda=1 收回整個報酬（也就是 Day 78 的 baseline 版本）。世界還是 Day 73 的格子，理由只有一個：真正的梯度解得出來，所以今天的偏差不是估計的，是**算**出來的——GAE(lambda) 的條件平均滿足一個線性方程，解開就知道期望梯度被挪到哪裡去。兩個結論：critic 正確時每個 lambda 都無偏；而 **lambda=1 對任何 critic 都無偏**，因為那時誤差只是一個 baseline。
// SUB_EN: Day 78 weighted each step by G_t, the return actually collected from there on - unbiased, and noisy enough that it took 148 episodes before the estimate was as large as the gradient. Today a critic predicts that return and the weight becomes an advantage built from its predictions. GAE is the dial between the two ends: lambda = 0 looks one step ahead, lambda = 1 takes the whole return back (which is Day 78's baseline). The world is Day 73's grid for one reason: the true gradient can be solved for, so the bias introduced here is not estimated but computed - the conditional mean of GAE(lambda) satisfies a linear system. Two results: a correct critic is unbiased at every lambda, and lambda = 1 is unbiased for *any* critic, because there its error is only a baseline.
// FOLDER: day%2079%20-%20actor%20critic%20and%20gae
// MEDIUM: https://medium.com/100-days-of-python
const VIEW = [9.8, 6.4];
const curV = () => (typeof varIx !== 'undefined' ? varIx : 0);
// MEDIUM: https://medium.com/100-days-of-python
const isCJK = ch => { const c = ch.codePointAt(0);
  return (c >= 0x2e80 && c <= 0x9fff) || (c >= 0xff00 && c <= 0xff60) || (c >= 0x3000 && c <= 0x303f); };
function tw(str, fs){ let w = 0;
  for (const ch of String(str)) w += isCJK(ch) ? 1.0 : .55;
  return w * fs; }
function fitT(x, y, s, opt){
  opt = Object.assign({}, opt || {});
  const fs = opt.fs || .32, a = opt.anchor || 'middle', pad = .18;
  const room = a === 'start' ? VIEW[0] - pad - x
             : a === 'end'   ? x - pad
             : 2 * Math.min(x - pad, VIEW[0] - pad - x);
  const strs = (typeof s === 'string') ? [s] : [s.zh, s.en].filter(t => t != null);
  const w = Math.max.apply(null, strs.map(t => tw(t, fs)));
  if (w > room) opt.fs = fs * room / w;
  return S.t(x, y, s, opt);
}
function caps(sh, o){
  if (o.cap) sh.push(fitT(4.9, 5.66, o.cap, {c:o.capc || COL.pale, fs:.30}));
  if (o.cap2) sh.push(fitT(4.9, 6.10, o.cap2, {c:COL.grey, fs:.26}));
  return sh;
}
const side = (sh, x, y0, lines, dy) => (lines || []).forEach((l, k) =>
  sh.push(fitT(x, y0 + k * (dy || .46), l[0], {anchor:'start', c:l[1] || COL.pale, fs:l[2] || .29})));
const chip = (t, cls) => ({t:t, cls:cls || ''});
const F4 = x => Number(x).toFixed(4);
const F3 = x => Number(x).toFixed(3);
const F2 = x => Number(x).toFixed(2);
const F0 = x => String(Math.round(Number(x)));
const GRID = {"rows":3,"cols":4,"walls":[[1,1]],"goal":[0,3],"trap":[1,3],"start":[2,0],"anames":["up","right","down","left"],"arrows":["^",">","v","<"]};
const NT = [[0,0],[0,1],[0,2],[1,0],[1,2],[2,0],[2,1],[2,2],[2,3]];
const VSTAR = 0.7453;
const POLICY = {"J":0.5699,"gnorm":0.0843,"V":[0.749,0.833,0.911,0.676,0.52,0.57,0.363,0.258,-0.352],"Vhat":[0.74,0.804,0.944,0.665,0.457,0.58,0.449,0.315,-0.428],"rms":0.05};
const EPISODE = {"states":[[2,0],[1,0],[0,0],[0,1],[0,1],[0,2]],"actions":[0,0,1,2,1,1],"rewards":[-0.04,-0.04,-0.04,-0.04,-0.04,1.0],"G":[0.8,0.84,0.88,0.92,0.96,1.0],"V":[0.58,0.665,0.74,0.804,0.804,0.944],"delta":[0.045,0.035,0.024,-0.04,0.1,0.056],"lams":[0.0,0.5,0.9,1.0],"adv":[[0.045,0.035,0.024,-0.04,0.1,0.056],[0.072,0.053,0.036,0.024,0.128,0.056],[0.165,0.134,0.11,0.095,0.15,0.056],[0.22,0.175,0.14,0.116,0.156,0.056]]};
const BIAS = {"lams":[0.0,0.5,0.9,0.95,0.99,1.0],"rows":[{"err":0.0,"rms":0.0,"rel":[0.0,0.0,0.0,0.0,0.0,0.0]},{"err":0.05,"rms":0.05,"rel":[0.2571,0.1403,0.0352,0.0183,0.0038,0.0]},{"err":0.2,"rms":0.2,"rel":[1.0285,0.561,0.1409,0.0733,0.0152,0.0]}]};
const RTG_EPISODES = 366;
const TRADE = {"n":30000,"gnorm":0.0843,"rows":[{"lam":0.0,"bias":0.2571,"sd":4.16,"eps":18,"up":1.0,"sems":10.6},{"lam":0.5,"bias":0.1403,"sd":4.64,"eps":22,"up":1.0,"sems":5.1},{"lam":0.9,"bias":0.0352,"sd":8.04,"eps":65,"up":0.996,"sems":1.1},{"lam":0.95,"bias":0.0183,"sd":9.57,"eps":92,"up":0.993,"sems":0.8},{"lam":1.0,"bias":0.0,"sd":12.17,"eps":148,"up":0.981,"sems":0.6}]};
const TRADE_BAD = [{"lam":0.0,"bias":1.028,"sd":5.2,"eps":null},{"lam":0.95,"bias":0.073,"sd":10.0,"eps":101},{"lam":1.0,"bias":0.0,"sd":12.5,"eps":157}];
const LEARN = {"episodes":1200,"seeds":8,"lrs":[0.03,0.1,0.3,1.0,2.0,3.0,6.0,12.0,24.0],"rows":[{"lam":0.0,"lr":6.0,"sweep":[-0.296,0.477,0.664,0.715,0.725,0.735,0.74,0.736,0.67],"js":[0.742,0.73,0.728,0.726,0.742,0.742,0.726,0.728],"sweep_median":[-0.298,0.477,0.665,0.715,0.726,0.734,0.741,0.736,0.73],"stuck":0,"median":0.729,"mean":0.733,"sem":0.0027,"critic":0.119},{"lam":0.5,"lr":24.0,"sweep":[-0.146,0.492,0.66,0.717,0.729,0.732,0.74,0.739,0.744],"js":[0.73,0.73,0.744,0.73,0.744,0.744,0.744,0.732],"sweep_median":[-0.145,0.495,0.661,0.717,0.729,0.735,0.741,0.743,0.744],"stuck":0,"median":0.738,"mean":0.737,"sem":0.0026,"critic":0.151},{"lam":0.9,"lr":12.0,"sweep":[-0.08,0.469,0.644,0.712,0.726,0.732,0.736,0.739,0.435],"js":[0.742,0.509,0.742,0.742,0.727,0.744,0.717,0.356],"sweep_median":[-0.081,0.47,0.641,0.713,0.726,0.732,0.739,0.742,0.436],"stuck":2,"median":0.735,"mean":0.66,"sem":0.0518,"critic":0.139},{"lam":0.95,"lr":6.0,"sweep":[-0.082,0.47,0.64,0.711,0.724,0.729,0.735,0.509,0.154],"js":[0.74,0.507,0.739,0.739,0.726,0.739,0.505,0.726],"sweep_median":[-0.081,0.471,0.639,0.711,0.725,0.729,0.737,0.574,0.124],"stuck":2,"median":0.733,"mean":0.678,"sem":0.0375,"critic":0.167},{"lam":1.0,"lr":2.0,"sweep":[-0.105,0.46,0.626,0.705,0.719,0.532,-0.114,-0.498,-1.311],"js":[0.726,0.714,0.705,0.719,0.704,0.729,0.486,0.726],"sweep_median":[-0.106,0.461,0.629,0.706,0.719,0.623,0.439,-0.183,-0.825],"stuck":1,"median":0.716,"mean":0.689,"sem":0.0291,"critic":0.128}]};
const CLOCK = {"lam":0.95,"gnorm":0.0843,"rows":[{"limit":6,"cut":0.77,"ok":0.504,"bug":0.695,"up_ok":0.997,"up_bug":0.952,"sems_ok":13.1,"sems_bug":5.7},{"limit":10,"cut":0.281,"ok":0.232,"bug":0.929,"up_ok":0.989,"up_bug":1.0,"sems_ok":3.5,"sems_bug":7.7},{"limit":20,"cut":0.015,"ok":0.074,"bug":0.117,"up_ok":0.995,"up_bug":0.997,"sems_ok":0.9,"sems_bug":1.3},{"limit":null,"cut":0.0,"ok":0.079,"bug":0.079,"up_ok":0.997,"up_bug":0.997,"sems_ok":0.9,"sems_bug":0.9}],"control_limit":6,"control":0.516};
const DIALS = {"lam_gap":"3.5e-17","distinct":4,"rows":[{"gamma":0.5,"V":-0.044,"policy":">>>^^^>^v"},{"gamma":0.9,"V":0.3739,"policy":">>>^^^>^<"},{"gamma":0.99,"V":0.6976,"policy":">>>^^^<^<"},{"gamma":1.0,"V":0.7453,"policy":">>>^^^<<<"}]};
/* ------------------------------------------------------------- code panes */
const CODE_W = [
'# Day 78                       today',
'w = G[t]                      delta = r + gamma*V[s2] - V[s]',
'w = G[t] - V[s]               A     = delta + gamma*lam * A_next',
'',
'g[s, a] += w                  g[s, a] += A',
'g[s]    -= w * pi[s]          g[s]    -= A * pi[s]',
'',
'# lambda = 1 collapses the recursion back to G[t] - V[s]'];
const CODE_BIAS = [
'# the conditional mean of GAE(lambda), solved for rather than sampled',
'D    = R + gamma * P @ Vhat - Vhat[:, None]      # one per (s, a)',
'd_pi = (pi * D).sum(axis=1)',
'u    = solve(I - gamma*lam * Ppi, d_pi)',
'A    = D + gamma*lam * (P @ u)',
'',
'# at lambda = 1 this is exactly  A_true(s, a) - (Vhat(s) - V(s))',
'# a shift that is the same for every action in the square'];
const CODE_TRADE = [
'# a batch of m episodes has expected squared error',
'#     bias^2 + variance / m',
'# so the m at which that falls to one gradient-length is',
'm = var / (|grad J|^2 - bias^2)',
'',
'# and there is no such m once the bias alone is already that big'];
const CODE_CLOCK = [
'if done:',
'    next_v = 0.0                 # the world ended: nothing comes after',
'else:',
'    next_v = Vhat[last_state]    # a clock ran out: the rest still exists',
'',
'delta = r + gamma * next_v - Vhat[s]',
'# dropping the else branch is the bug measured here'];

/* --------------------------------------------------------------- helpers */
const PCT = x => Math.round(100 * Number(x)) + '%';

function bars(vals, labels, x0, ybase, w, h, maxv, cols, fmt, fs){
  const out = [];
  vals.forEach((v, i) => {
    const hh = Math.max(.05, h * Math.min(1, Math.abs(v) / maxv));
    out.push(S.r(x0 + i * w, ybase - hh, w - .16, hh, cols[i] || 'idle', ''));
    out.push(S.t(x0 + i * w + (w - .16) / 2, ybase - hh - .20,
                 fmt ? fmt(v) : String(v), {c:COL.pale, fs:fs || .27}));
    out.push(fitT(x0 + i * w + (w - .16) / 2, ybase + .38, labels[i],
                  {c:COL.grey, fs:.26}));
  });
  return out;
}

/* ------------------------------------------------------- tab: the weight */
function weightFrames(){
  const F = new Frames();
  const T = EPISODE.actions.length;
  const colx = t => 1.70 + t * Math.min(1.08, 6.8 / T);
  function row(y, vals, hi, st, fmt){
    const out = [];
    vals.forEach((v, t) => out.push(S.r(colx(t), y, .95, .60,
      t === hi ? 'hot' : (st || 'idle'), (fmt || F2)(v), {fs:.28})));
    return out;
  }
  // 1. the three weights, side by side
  let sh = [];
  sh.push(fitT(4.9, .58, {zh:'同一個梯度，三種權重', en:'the same gradient, three choices of weight'},
               {c:COL.tealL, fs:.34}));
  const defs = [[{zh:'Day 78：這一步之後真的收到多少', en:'Day 78: the return actually collected'}, 'w = G_t', COL.grey],
                [{zh:'Day 78：再減掉這格平常值多少', en:'Day 78: minus what that square is usually worth'}, 'w = G_t - V(s_t)', COL.teal],
                [{zh:'今天：critic 預測出來的 advantage', en:'today: an advantage built from the critic'}, 'w = A_t', COL.orange]];
  defs.forEach((d, i) => {
    const y = 1.45 + i * 1.25;
    sh.push(S.r(1.00, y, 3.10, .78, i === 2 ? 'hot' : 'idle', d[1], {fs:.34}));
    sh.push(fitT(4.35, y + .50, d[0], {anchor:'start', c:d[2], fs:.29}));
    sh.push(fitT(4.35, y + .16, i === 0
      ? {zh:'無偏，但要 ' + RTG_EPISODES + ' 個回合', en:'unbiased, and it took ' + RTG_EPISODES + ' episodes'}
      : (i === 1 ? {zh:'同一個答案，只要 ' + TRADE.rows[TRADE.rows.length - 1].eps + ' 個回合', en:'the same answer in ' + TRADE.rows[TRADE.rows.length - 1].eps}
                 : {zh:'散佈又更小——而且現在它可能是錯的', en:'less spread again - and now it can be wrong'}),
      {anchor:'start', c:COL.grey, fs:.26}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'三列是同一行程式，只有 w 裡面的數字不一樣',
                                en:'all three are the same line of code with a different number in w'}}),
          line:1,
          msg:{zh:'梯度的形狀從頭到尾沒變過：sum_t w_t × grad log pi。今天換掉的只有 w。',
               en:'The shape of the gradient has not changed since Day 78: sum_t w_t times grad log pi. All that changes today is w.'},
          panels:[{lbl:{zh:'critic 的 rms 誤差', en:'critic rms error'}, chips:[chip(F3(POLICY.rms), 'hot')]},
                  {lbl:{zh:'J', en:'J'}, chips:[chip(F4(POLICY.J))]}]});
  // (the two Day 78 numbers belong to two different weights: plain G_t is
  //  the expensive one, and subtracting V(s) is what buys the rest)

  // 2. walk the episode, building deltas
  for (let t = 0; t < T; t++){
    sh = [];
    sh.push(fitT(4.9, .58, {zh:'一個回合，逐步算出 delta', en:'one episode, one delta at a time'},
                 {c:COL.tealL, fs:.32}));
    sh.push(fitT(1.55, 1.30, 'r', {anchor:'end', c:COL.grey, fs:.28}));
    row(1.00, EPISODE.rewards, t, 'done').forEach(x => sh.push(x));
    sh.push(fitT(1.55, 2.10, 'V(s)', {anchor:'end', c:COL.grey, fs:.28}));
    row(1.80, EPISODE.V, t, 'done').forEach(x => sh.push(x));
    sh.push(fitT(1.55, 2.90, 'delta', {anchor:'end', c:COL.orange, fs:.28}));
    row(2.60, EPISODE.delta.map((d, i) => i <= t ? d : null), t,
        'idle', v => v == null ? '' : F2(v)).forEach(x => sh.push(x));
    side(sh, 1.00, 4.10, [
      [{zh:'delta_' + t + ' = ' + F2(EPISODE.rewards[t]) + ' + ' +
            (t === T - 1 ? '0（回合結束）' : F2(EPISODE.V[t + 1])) + ' − ' + F2(EPISODE.V[t]) +
            ' = ' + F2(EPISODE.delta[t]),
        en:'delta_' + t + ' = ' + F2(EPISODE.rewards[t]) + ' + ' +
            (t === T - 1 ? '0 (the episode ended)' : F2(EPISODE.V[t + 1])) + ' - ' + F2(EPISODE.V[t]) +
            ' = ' + F2(EPISODE.delta[t])}, COL.orange, .31],
      [{zh:'一個 delta 只問一件事：這一步比 critic 預期的好多少',
        en:'a delta asks one thing: how much better this step went than the critic expected'}, COL.pale]]);
    F.push({shapes:caps(sh, {cap:{zh:'最後一步的「之後」是 0，因為世界真的結束了——這一格之後會變成一個 bug',
                                  en:'the last step bootstraps zero because the world really ended - that square becomes a bug later'}}),
            line:1,
            msg:{zh:'第 ' + t + ' 步：delta = ' + F2(EPISODE.delta[t]) + '。它只用到一個真實獎勵，其餘都是 critic 說的。',
                 en:'Step ' + t + ': delta = ' + F2(EPISODE.delta[t]) + '. One real reward went into it; everything else is what the critic said.'},
            panels:[{lbl:'r', chips:[chip(F2(EPISODE.rewards[t]))]},
                    {lbl:'V(s)', chips:[chip(F2(EPISODE.V[t]))]},
                    {lbl:'delta', chips:[chip(F2(EPISODE.delta[t]), 'hot')]}]});
  }
  // 3. the dial, one lambda at a time
  EPISODE.lams.forEach((lam, k) => {
    sh = [];
    sh.push(fitT(4.9, .58, {zh:'同一組 delta，往回掃一次就是 GAE(lambda)',
                            en:'the same deltas, swept backwards once: that is GAE(lambda)'},
                 {c:COL.tealL, fs:.30}));
    sh.push(fitT(1.55, 1.30, 'delta', {anchor:'end', c:COL.grey, fs:.28}));
    row(1.00, EPISODE.delta, -1, 'done').forEach(x => sh.push(x));
    sh.push(fitT(1.55, 2.20, 'G_t', {anchor:'end', c:COL.grey, fs:.26}));
    row(1.90, EPISODE.G, -1, 'done').forEach(x => sh.push(x));
    for (let j = 0; j <= k; j++){
      sh.push(fitT(1.55, 3.20 + j * .78, 'lam ' + EPISODE.lams[j],
                   {anchor:'end', c:COL.grey, fs:.26}));
      row(2.90 + j * .78, EPISODE.adv[j], -1,
          j === k ? 'ok' : 'done').forEach(x => sh.push(x));
    }
    const last = EPISODE.adv[EPISODE.lams.length - 1];
    F.push({shapes:caps(sh, {cap:lam === 1
                               ? {zh:'lambda = 1 那一排，正好是 G_t 減掉 V(s_t)——Day 78 的 baseline 版本',
                                  en:'the lambda = 1 row is exactly G_t minus V(s_t) - Day 78\'s baseline weight'}
                               : {zh:'lambda 越小，越少真實獎勵進到權重裡',
                                  en:'the smaller lambda is, the fewer real rewards get into the weight'},
                             cap2:{zh:'往回掃的那一行是 A_t = delta_t + gamma·lambda·A_{t+1}',
                                   en:'the backward sweep is A_t = delta_t + gamma*lambda*A_{t+1}'}}),
            line:2,
            msg:lam === 0
              ? {zh:'lambda = 0：權重就是 delta 本身，只有一個真實獎勵，其餘全靠 critic。',
                 en:'lambda = 0: the weight is the delta itself - one real reward, and the critic for everything else.'}
              : (lam === 1
                 ? {zh:'lambda = 1：整排加起來剛好等於 G_t − V(s_t)，也就是 Day 78 那個 baseline。中間的 critic 預測全部互相消掉了。',
                    en:'lambda = 1: the sum telescopes to G_t - V(s_t), which is Day 78\'s baseline. Every intermediate prediction cancels.'}
                 : {zh:'lambda = ' + lam + '：前面幾步的真實獎勵權重比較高，越遠的 delta 衰減得越快。',
                    en:'lambda = ' + lam + ': the nearby real rewards count for more, and distant deltas decay away.'}),
            panels:EPISODE.lams.slice(0, k + 1).map((l, j) =>
              ({lbl:'lambda = ' + l, chips:[chip(F2(EPISODE.adv[j][0]), j === k ? 'ok' : '')]}))});
  });
  return F.list;
}

/* --------------------------------------------------------- tab: the bias */
function biasFrames(){
  const F = new Frames();
  const lams = BIAS.lams;
  const px = i => 1.30 + 7.1 * i / (lams.length - 1);
  const py = v => 5.00 - 3.5 * Math.min(v, 1.15) / 1.15;
  const cols = [COL.tealL, COL.orange, COL.red];
  for (let k = 0; k < BIAS.rows.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .58, {zh:'期望梯度被挪走多遠（佔真梯度長度的幾分之幾）',
                            en:'how far the expected gradient moves, as a fraction of |grad J|'},
                 {c:COL.tealL, fs:.30}));
    sh.push(S.e(1.10, py(1.0), 9.20, py(1.0), {c:COL.grey, w:.03, dash:'.12 .10'}));
    sh.push(fitT(9.20, py(1.0) - .22, {zh:'跟梯度本身一樣大', en:'as big as the gradient itself'},
                 {anchor:'end', c:COL.grey, fs:.25}));
    for (let j = 0; j <= k; j++){
      const r = BIAS.rows[j], c = cols[j];
      for (let i = 1; i < lams.length; i++)
        sh.push(S.e(px(i - 1), py(r.rel[i - 1]), px(i), py(r.rel[i]),
                    {c:c, w:j === k ? .065 : .04}));
      for (let i = 0; i < lams.length; i++)
        sh.push(S.c(px(i), py(r.rel[i]), .09, j === k ? 'hot' : 'idle', ''));
      if (j === k && r.rel[0] > .02)
        sh.push(fitT(px(0) + .25, py(r.rel[0]), F2(r.rel[0]),
                     {anchor:'start', c:c, fs:.29}));
      sh.push(fitT(9.35, py(r.rel[2]) + (j === 0 ? -.22 : .02),
                   {zh:'rms ' + F2(r.rms), en:'rms ' + F2(r.rms)},
                   {anchor:'end', c:c, fs:.25}));
    }
    lams.forEach((l, i) => sh.push(S.t(px(i), 5.42, 'lam ' + l,
                                       {c:COL.grey, fs:.26})));
    const r = BIAS.rows[k];
    F.push({shapes:caps(sh, {cap:{zh:'這張表完全沒有抽樣：GAE(lambda) 的條件平均滿足一個線性方程，解開就是',
                                  en:'nothing here is sampled: the conditional mean of GAE(lambda) solves a linear system'},
                             cap2:{zh:'最右邊那一欄在每一列都是恰好 0',
                                   en:'the rightmost column is exactly zero in every row'}}),
            line:4,
            msg:r.rms === 0
              ? {zh:'critic 正確時，每個 lambda 都無偏——整列都是 0，check() 驗到 1e-12。',
                 en:'With a correct critic every lambda is unbiased - the whole row is zero, and check() asserts it to 1e-12.'}
              : {zh:'critic 的 rms 誤差 ' + F2(r.rms) + '：lambda = 0 把期望梯度挪走 ' + PCT(r.rel[0]) + '，而 lambda = 1 仍然恰好是 0。' +
                    (r.rel[0] > 1 ? '那已經比梯度本身還長——它不是變吵，是指到別的地方去了。' : ''),
                 en:'A critic with rms error ' + F2(r.rms) + ': lambda = 0 moves the expected gradient by ' + PCT(r.rel[0]) + ', while lambda = 1 is still exactly zero.' +
                    (r.rel[0] > 1 ? ' That is longer than the gradient itself - it is not noisy there, it points somewhere else.' : '')},
            panels:[{lbl:{zh:'critic rms', en:'critic rms'}, chips:[chip(F2(r.rms), 'hot')]},
                    {lbl:'lambda = 0', chips:[chip(F2(r.rel[0]), r.rel[0] > .5 ? 'bad' : '')]},
                    {lbl:'lambda = 1', chips:[chip(F2(r.rel[r.rel.length - 1]), 'ok')]}]});
  }
  // why lambda = 1 is immune
  const sh = [];
  sh.push(fitT(4.9, 1.25, 'A(lambda=1)(s, a)  =  G_t − Vhat(s_t)  =  A(s, a) − e(s)',
               {c:COL.tealL, fs:.40}));
  side(sh, 1.00, 2.40, [
    [{zh:'critic 的誤差 e(s) 對同一格的四個動作完全一樣',
      en:'the critic\'s error e(s) is the same for all four actions in a square'}, COL.pale, .31],
    [{zh:'而 grad log pi 裡那個 −pi(b|s) 會把「對動作為常數」的東西減掉',
      en:'and the -pi(b|s) inside grad log pi subtracts anything constant across those actions'}, COL.pale],
    [{zh:'⇒ 它是一個 baseline，剛好加 0（Day 78 的那個恆等式）',
      en:'so it is a baseline, and it adds exactly zero (Day 78\'s identity)'}, COL.orange],
    [{zh:'lambda < 1 時誤差不再只以 e(s) 的形式出現，保護就沒了',
      en:'below lambda = 1 the error stops appearing only as e(s), and the protection is gone'}, COL.red]]);
  F.push({shapes:caps(sh, {cap:{zh:'為什麼最右邊那一欄恰好是 0，而不是「幾乎是 0」',
                                en:'why the rightmost column is exactly zero rather than nearly zero'}}),
          line:6,
          msg:{zh:'這不是數值上的巧合：check() 對三種誤差大小（0.1 / 0.5 / 2.0）都驗了這個恆等式到 1e-12。',
               en:'Not a numerical coincidence: check() asserts this identity to 1e-12 at three error sizes (0.1, 0.5 and 2.0).'},
          panels:[{lbl:{zh:'lambda = 1 的偏差', en:'bias at lambda = 1'}, chips:[chip('0.0000', 'ok')]}]});
  return F.list;
}

/* -------------------------------------------------------- tab: the trade */
function tradeFrames(){
  const F = new Frames();
  const rows = TRADE.rows;
  const x = i => 1.50 + 6.8 * i / (rows.length - 1);
  const maxEps = Math.max.apply(null, rows.map(r => r.eps || 0));
  for (let k = 0; k < rows.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .58, {zh:'偏差（算的）與散佈（抽樣的）往相反方向走',
                            en:'bias (computed) and spread (sampled) move opposite ways'},
                 {c:COL.tealL, fs:.30}));
    for (let i = 1; i <= k; i++){
      sh.push(S.e(x(i - 1), 4.60 - 3.0 * rows[i - 1].bias / .30,
                  x(i), 4.60 - 3.0 * rows[i].bias / .30, {c:COL.red, w:.06}));
      sh.push(S.e(x(i - 1), 4.60 - 3.0 * rows[i - 1].sd / 14,
                  x(i), 4.60 - 3.0 * rows[i].sd / 14, {c:COL.tealL, w:.055, dash:'.12 .10'}));
    }
    for (let i = 0; i <= k; i++){
      sh.push(S.c(x(i), 4.60 - 3.0 * rows[i].bias / .30, .10, i === k ? 'hot' : 'bad', ''));
      sh.push(S.c(x(i), 4.60 - 3.0 * rows[i].sd / 14, .09, 'ok', ''));
    }
    rows.forEach((r, i) => sh.push(S.t(x(i), 5.05, 'lam ' + r.lam,
                                       {c:i === k ? COL.orangeL : COL.grey, fs:.26})));
    sh.push(fitT(.95, 1.10, {zh:'紅：偏差　青虛線：散佈', en:'red: bias   dashed cyan: spread'},
                 {anchor:'start', c:COL.grey, fs:.26}));
    const r = rows[k];
    F.push({shapes:caps(sh, {cap:{zh:'critic 的 rms 誤差 ' + F2(POLICY.rms) + '，' + TRADE.n + ' 個回合',
                                  en:'a critic with rms error ' + F2(POLICY.rms) + ', and ' + TRADE.n + ' episodes'},
                             cap2:{zh:'「要幾個回合」= var ÷ (|grad J|² − bias²)',
                                   en:'"episodes to be close" is var / (|grad J|^2 - bias^2)'}}),
            line:3,
            msg:{zh:'lambda = ' + r.lam + '：偏差 ' + PCT(r.bias) + '、散佈 ' + F2(r.sd) + ' 倍、要 ' + r.eps + ' 個回合才靠得夠近。',
                 en:'lambda = ' + r.lam + ': bias ' + PCT(r.bias) + ', spread ' + F2(r.sd) + 'x, and ' + r.eps + ' episodes before the estimate is close enough.'},
            panels:[{lbl:{zh:'偏差', en:'bias'}, chips:[chip(PCT(r.bias), r.bias > .2 ? 'bad' : '')]},
                    {lbl:{zh:'散佈', en:'spread'}, chips:[chip(F2(r.sd))]},
                    {lbl:{zh:'要幾個回合', en:'episodes'}, chips:[chip(String(r.eps), 'hot')]}]});
  }
  // the bars, and then a worse critic
  for (let stage = 0; stage < 2; stage++){
    const sh = [];
    const data = stage === 0 ? rows : TRADE_BAD;
    sh.push(fitT(4.9, .58, stage === 0
      ? {zh:'要幾個回合，估計值才跟梯度一樣近（越小越好）',
         en:'episodes before the estimate is within one gradient-length (lower is better)'}
      : {zh:'同一張表，但 critic 換成 rms 0.20 那一個',
         en:'the same table with the rms 0.20 critic from the bias tab'},
      {c:COL.tealL, fs:.30}));
    const vals = data.map(r => r.eps == null ? maxEps * 1.08 : r.eps);
    const cols = data.map(r => r.eps == null ? 'bad' : (r.lam === 0 ? 'hot' : 'ok'));
    bars(vals, data.map(r => 'lam ' + r.lam), 1.10, 4.70,
         7.8 / data.length, 3.1, maxEps * 1.08, cols,
         (v, i) => '', .27).forEach(s2 => sh.push(s2));
    data.forEach((r, i) => {
      const w = 7.8 / data.length;
      const cx = 1.10 + i * w + (w - .16) / 2;
      const hh = Math.max(.05, 3.1 * Math.min(1, vals[i] / (maxEps * 1.08)));
      sh.push(S.t(cx, 4.70 - hh - .22,
                  r.eps == null ? (LANG === 'zh' ? '永遠不夠' : 'never') : String(r.eps),
                  {c:r.eps == null ? COL.red : COL.pale, fs:.29}));
    });
    const bad0 = TRADE_BAD[0];
    F.push({shapes:caps(sh, {cap:stage === 0
                               ? {zh:'這個 critic 夠好，所以旋鈕往左轉是划算的',
                                  en:'this critic is good enough that turning the dial down pays'}
                               : {zh:'同一個演算法、同一個世界，只有 critic 變差',
                                  en:'same algorithm, same world - only the critic changed'}}),
            line:5,
            msg:stage === 0
              ? {zh:'lambda = 0 只要 ' + rows[0].eps + ' 個回合，lambda = 1 要 ' + rows[rows.length - 1].eps + ' 個——' + F2(rows[rows.length - 1].eps / rows[0].eps) + ' 倍。',
                 en:'lambda = 0 needs ' + rows[0].eps + ' episodes and lambda = 1 needs ' + rows[rows.length - 1].eps + ' - ' + F2(rows[rows.length - 1].eps / rows[0].eps) + ' times more.'}
              : {zh:'critic 一變差（rms 0.20），lambda = 0 的偏差變成 ' + F2(bad0.bias) + ' 倍梯度長度，於是再多回合都不夠。能往左轉多少是 critic 的性質，不是演算法的。',
                 en:'With the worse critic lambda = 0 is biased by ' + F2(bad0.bias) + ' gradient-lengths, so no number of episodes is enough. How far down the dial you can go is a property of your critic, not of the algorithm.'},
            panels:data.map(r => ({lbl:'lam ' + r.lam,
                                   chips:[chip(r.eps == null ? '-' : String(r.eps),
                                               r.eps == null ? 'bad' : 'ok')]}))});
  }
  return F.list;
}

/* -------------------------------------------------------- tab: A2C runs */
function learnFrames(){
  const F = new Frames();
  const rows = LEARN.rows;
  const lx = i => 1.60 + 6.6 * i / (LEARN.lrs.length - 1);
  const ly = v => 4.95 - 3.7 * (Math.max(-1.5, Math.min(0.85, v)) + 1.5) / 2.35;
  for (let k = 0; k < rows.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .58, {zh:'每個 lambda 先各自調步長（' + LEARN.episodes + ' 個回合、四個調校 seed）',
                            en:'each lambda picks its own step size first (' + LEARN.episodes + ' episodes, four tuning seeds)'},
                 {c:COL.tealL, fs:.29}));
    for (let j = 0; j <= k; j++){
      const r = rows[j], c = r.lam === 1 ? COL.red : COL.teal;
      for (let i = 1; i < LEARN.lrs.length; i++)
        sh.push(S.e(lx(i - 1), ly(r.sweep[i - 1]), lx(i), ly(r.sweep[i]),
                    {c:c, w:j === k ? .065 : .035}));
      for (let i = 0; i < LEARN.lrs.length; i++)
        sh.push(S.c(lx(i), ly(r.sweep[i]), .085,
                    (LEARN.lrs[i] === r.lr && j === k) ? 'hot' : 'idle', ''));
    }
    LEARN.lrs.forEach((v, i) => sh.push(S.t(lx(i), 5.30, 'lr ' + v,
                                            {c:COL.grey, fs:.25})));
    const r = rows[k];
    sh.push(fitT(4.9, 1.05, {zh:'lambda = ' + r.lam + '，最佳步長 ' + r.lr,
                             en:'lambda = ' + r.lam + ', best step size ' + r.lr},
                 {c:r.lam === 1 ? COL.red : COL.tealL, fs:.31}));
    F.push({shapes:caps(sh, {cap:{zh:'用同一個步長比兩個估計式，量到的是步長',
                                  en:'comparing two estimators at one shared step size measures the step size'}}),
            line:0,
            msg:r.lam === 1
              ? {zh:'lambda = 1 在步長 ' + r.lr + ' 之後就翻車（掃描列：' + r.sweep_median.slice(4).map(F2).join(' / ') + '），所以它只能用 ' + r.lr + '。',
                 en:'lambda = 1 falls over right after ' + r.lr + ' (its sweep reads ' + r.sweep_median.slice(4).map(F2).join(' / ') + ' from there), so ' + r.lr + ' is what it gets.'}
              : {zh:'lambda = ' + r.lam + ' 一路爬到 ' + r.lr + ' 才停——散佈小換到的就是這個。',
                 en:'lambda = ' + r.lam + ' keeps climbing to ' + r.lr + ' before it stops - that is what the smaller spread buys.'},
            panels:[{lbl:'lambda', chips:[chip(String(r.lam), 'hot')]},
                    {lbl:{zh:'最佳步長', en:'best lr'}, chips:[chip(String(r.lr))]},
                    {lbl:{zh:'低於 0.65', en:'below 0.65'},
                     chips:[chip(r.stuck + ' / ' + LEARN.seeds, r.stuck ? 'bad' : 'ok')]}]});
  }
  // the per-seed dots
  const sh = [];
  sh.push(fitT(4.9, .58, {zh:'八個新 seed，各用自己的步長', en:'eight fresh seeds, each at its own step size'},
               {c:COL.tealL, fs:.31}));
  const dy = v => 5.00 - 4.0 * (Math.max(.30, Math.min(.76, v)) - .30) / .46;
  rows.forEach((r, i) => {
    const cx = 1.50 + i * 1.70, col = r.lam === 1 ? 'bad' : 'ok';
    r.js.forEach(v => sh.push(S.c(cx, dy(v), .10, col, '')));
    sh.push(S.e(cx - .35, dy(r.median), cx + .35, dy(r.median),
                {c:r.lam === 1 ? COL.red : COL.tealL, w:.07}));
    sh.push(fitT(cx, 5.30, 'lam ' + r.lam, {c:COL.grey, fs:.26}));
  });
  sh.push(S.e(1.00, dy(VSTAR), 9.20, dy(VSTAR), {c:COL.grey, w:.035, dash:'.12 .10'}));
  sh.push(fitT(9.20, dy(VSTAR) - .24, {zh:'上限 ' + F4(VSTAR), en:'the ceiling, ' + F4(VSTAR)},
               {anchor:'end', c:COL.grey, fs:.25}));
  const one = rows[rows.length - 1], half = rows[1];
  const gap = half.mean - one.mean;
  const sem = Math.sqrt(half.sem * half.sem + one.sem * one.sem);
  F.push({shapes:caps(sh, {cap:{zh:'lambda = 1 就是 Day 78：critic 只當 baseline，從來沒有取代報酬',
                                en:'lambda = 1 is Day 78: the critic used only as a baseline, never as a substitute for the return'},
                           cap2:{zh:'中間四個分不開（相差 ' + F3(Math.max.apply(null, rows.slice(0, 4).map(r => r.mean)) - Math.min.apply(null, rows.slice(0, 4).map(r => r.mean))) + '），只有最後一根分得出來',
                                 en:'the four below 1 are not separable (they span ' + F3(Math.max.apply(null, rows.slice(0, 4).map(r => r.mean)) - Math.min.apply(null, rows.slice(0, 4).map(r => r.mean))) + '); only the last one is'}}),
          line:0,
          msg:{zh:'唯一乾淨的結果：lambda = 1 停在 ' + F3(one.mean) + '，lambda = 0.5 到 ' + F3(half.mean) + '，差 ' + F3(gap) + ' 而合併標準誤只有 ' + F4(sem) + '——' + F0(gap / sem) + ' 個標準誤。',
               en:'The one clean result: lambda = 1 ends at ' + F3(one.mean) + ' against ' + F3(half.mean) + ' for lambda = 0.5. That gap is ' + F3(gap) + ' with a combined standard error of ' + F4(sem) + ' - ' + F0(gap / sem) + ' of them.'},
          panels:rows.map(r => ({lbl:'lam ' + r.lam,
                                 chips:[chip(F3(r.median), r.lam === 1 ? 'bad' : 'ok')]}))});
  return F.list;
}

/* ------------------------------------------------------- tab: the clock */
function clockFrames(){
  const F = new Frames();
  const rows = CLOCK.rows;
  const maxv = Math.max.apply(null, rows.map(r => Math.max(r.ok, r.bug)));
  for (let k = 0; k < rows.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .58, {zh:'時鐘到了不等於世界結束', en:'a clock running out is not the world ending'},
                 {c:COL.tealL, fs:.32}));
    for (let i = 0; i <= k; i++){
      const r = rows[i], cx = 1.40 + i * 2.00;
      const h1 = 3.0 * r.ok / maxv, h2 = 3.0 * r.bug / maxv;
      sh.push(S.r(cx - .72, 4.50 - h1, .66, Math.max(.05, h1),
                  i === k ? 'ok' : 'done', ''));
      sh.push(S.r(cx + .06, 4.50 - h2, .66, Math.max(.05, h2),
                  i === k ? 'bad' : 'done', ''));
      sh.push(S.t(cx - .39, 4.50 - h1 - .20, F2(r.ok), {c:COL.tealL, fs:.26}));
      sh.push(S.t(cx + .39, 4.50 - h2 - .20, F2(r.bug), {c:COL.red, fs:.26}));
      sh.push(fitT(cx, 4.88, (r.limit == null
        ? (LANG === 'zh' ? '沒有時鐘' : 'no clock') : ('limit ' + r.limit)),
        {c:COL.grey, fs:.26}));
      sh.push(fitT(cx, 5.24, PCT(r.cut) + (LANG === 'zh' ? ' 被切斷' : ' cut off'),
                   {c:COL.grey, fs:.24}));
    }
    const floor = rows[rows.length - 1].ok;
    sh.push(S.e(1.00, 4.50 - 3.0 * floor / maxv, 9.20, 4.50 - 3.0 * floor / maxv,
                {c:COL.grey, w:.03, dash:'.12 .10'}));
    const r = rows[k];
    F.push({shapes:caps(sh, {cap:{zh:'青：把切斷那格的 gamma·Vhat 加回來　紅：當成世界結束了',
                                  en:'cyan: the value of the cut-off added back   red: treated as if the world had ended'},
                             cap2:r.cut > .5
                               ? {zh:'對照組：換成正確的 critic 仍讀到 ' + F2(CLOCK.control) + '，那是時鐘本身造成的',
                                  en:'control: a correct critic still reads ' + F2(CLOCK.control) + ' - that part is the clock itself'}
                               : {zh:'虛線是量測的地板：沒有時鐘時也會讀到 ' + F2(floor),
                                  en:'the dashed line is the floor of the measurement: ' + F2(floor) + ' with no clock at all'}}),
            line:3,
            msg:r.limit == null
              ? {zh:'沒有時鐘時兩邊一樣（' + F2(r.ok) + '），那就是 12,000 個回合的雜訊長什麼樣。',
                 en:'With no clock the two agree at ' + F2(r.ok) + ', which is what 12,000 episodes of noise looks like.'}
              : (r.cut > .5
                 ? {zh:'limit ' + r.limit + '：' + PCT(r.cut) + ' 的回合被切斷，就算正確加回來也還差 ' + PCT(r.ok) + '——時鐘太緊會改掉你站在哪些格子，那不是 bootstrap 能修的。',
                    en:'limit ' + r.limit + ': ' + PCT(r.cut) + ' of episodes are cut and even the correct version is ' + PCT(r.ok) + ' off - a clock that aggressive changes which squares you stand on, and no bootstrap value repairs that.'}
                 : (r.limit === 10
                    ? {zh:'limit ' + r.limit + '：加回來差 ' + PCT(r.ok) + '、不加回來差 ' + PCT(r.bug) + '（' + F2(r.bug / r.ok) + ' 倍）。而且注意：偏差大四倍的那個，32 回合指對方向的比例是 ' + F3(r.up_bug) + '，比正確版的 ' + F3(r.up_ok) + ' 還高——最順手的那個指標會說它比較好。',
                       en:'limit ' + r.limit + ': ' + PCT(r.ok) + ' off with the term and ' + PCT(r.bug) + ' without it, a factor of ' + F2(r.bug / r.ok) + '. And note the uphill column: the four-times-more-biased one points uphill ' + F3(r.up_bug) + ' of the time against ' + F3(r.up_ok) + ' for the correct one. The handiest metric says the buggy one is better.'}
                    : {zh:'limit ' + r.limit + '：只有 ' + PCT(r.cut) + ' 被切斷，兩邊都落在量測地板附近（' + F2(r.sems_ok) + ' 與 ' + F2(r.sems_bug) + ' 個標準誤），不能當成讀數。',
                       en:'limit ' + r.limit + ': only ' + PCT(r.cut) + ' is cut off and both sit near the floor of the measurement (' + F2(r.sems_ok) + ' and ' + F2(r.sems_bug) + ' standard errors), so neither is a reading.'})),
            panels:[{lbl:{zh:'被切斷', en:'cut off'}, chips:[chip(PCT(r.cut), 'hot')]},
                    {lbl:{zh:'加回來', en:'bootstrapped'}, chips:[chip(F2(r.ok), 'ok')]},
                    {lbl:{zh:'沒加回來', en:'not bootstrapped'}, chips:[chip(F2(r.bug), 'bad')]}]});
  }
  return F.list;
}

/* ------------------------------------------------------- tab: two dials */
function dialFrames(){
  const F = new Frames();
  let sh = [];
  sh.push(fitT(4.9, .62, {zh:'lambda：估計式的性質', en:'lambda: a property of the estimator'},
               {c:COL.orange, fs:.34}));
  sh.push(fitT(4.9, 2.10, {zh:'critic 正確時，lambda 從 0 到 1 給出同一個期望梯度',
                           en:'with a correct critic every lambda from 0 to 1 gives the same expected gradient'},
               {c:COL.pale, fs:.31}));
  sh.push(fitT(4.9, 3.00, {zh:'最大差距：' + DIALS.lam_gap, en:'largest disagreement: ' + DIALS.lam_gap},
               {c:COL.tealL, fs:.40}));
  sh.push(fitT(4.9, 3.90, {zh:'它完全不改變你在估的那個東西，只改變估得多準',
                           en:'it changes nothing about what is being estimated, only how well'},
               {c:COL.grey, fs:.28}));
  F.push({shapes:caps(sh, {cap:{zh:'所以調 lambda 永遠不會換掉答案',
                                en:'so turning lambda can never change the answer'}}),
          line:0,
          msg:{zh:'這是逐位元的：五個 lambda 值算出來的期望梯度，最大差距 ' + DIALS.lam_gap + '。',
               en:'This is bitwise: across five values of lambda the expected gradients differ by at most ' + DIALS.lam_gap + '.'},
          panels:[{lbl:{zh:'最大差距', en:'largest gap'}, chips:[chip(DIALS.lam_gap, 'ok')]}]});

  for (let k = 0; k < DIALS.rows.length; k++){
    sh = [];
    sh.push(fitT(4.9, .62, {zh:'gamma：問題本身的性質', en:'gamma: a property of the question'},
                 {c:COL.orange, fs:.34}));
    for (let i = 0; i <= k; i++){
      const r = DIALS.rows[i], y = 1.60 + i * .95;
      sh.push(fitT(1.20, y, 'gamma = ' + r.gamma, {anchor:'start',
        c:i === k ? COL.orangeL : COL.grey, fs:.31}));
      sh.push(fitT(3.60, y, 'V*(start) = ' + (r.V >= 0 ? '+' : '') + F4(r.V),
                   {anchor:'start', c:i === k ? COL.tealL : COL.grey, fs:.30}));
      sh.push(fitT(6.70, y, r.policy.split('').join(' '),
                   {anchor:'start', c:i === k ? COL.orange : COL.grey, fs:.32}));
    }
    F.push({shapes:caps(sh, {cap:{zh:'每一列是同一個世界、不同的折扣',
                                  en:'each row is the same world with a different discount'},
                             cap2:k === DIALS.rows.length - 1
                               ? {zh:DIALS.distinct + ' 列裡有 ' + DIALS.distinct + ' 個不同的最佳策略',
                                  en:DIALS.distinct + ' different optimal policies in ' + DIALS.rows.length + ' rows'}
                               : null}),
            line:0,
            msg:{zh:'gamma = ' + DIALS.rows[k].gamma + ' 的最佳策略是 ' + DIALS.rows[k].policy + '，V*(start) = ' + F4(DIALS.rows[k].V) + '。折扣太小不是估得差，是在回答另一個問題。',
                 en:'At gamma = ' + DIALS.rows[k].gamma + ' the optimal policy is ' + DIALS.rows[k].policy + ' and V*(start) = ' + F4(DIALS.rows[k].V) + '. An impatient discount does not estimate the answer badly, it answers a different question.'},
            panels:[{lbl:'gamma', chips:[chip(String(DIALS.rows[k].gamma), 'hot')]},
                    {lbl:'V*(start)', chips:[chip(F4(DIALS.rows[k].V))]},
                    {lbl:{zh:'最佳策略', en:'optimal policy'}, chips:[chip(DIALS.rows[k].policy)]}]});
  }
  return F.list;
}

/* -------------------------------------------------------------- DAY_META */
const DAY_META = {
  title:{zh:'A2C 與 GAE：把報酬換成 critic 的預測',
         en:'A2C and GAE: swapping the return for what a critic predicts'},
  sub:{zh:'世界還是 Day 73 的格子（Russell & Norvig 的 4x3 世界，AIMA 圖 17.1），因為真正的梯度解得出來，所以今天的偏差是算出來的不是估出來的。',
       en:'The world is Day 73’s grid - Russell & Norvig’s 4x3 world, AIMA figure 17.1 - because the true gradient can be solved for, so today’s bias is computed rather than estimated.'},
  tabs:[
    {id:'weight', label:{zh:'權重換成了什麼', en:'what the weight became'},
     stage:{zh:'一個回合，delta，以及往回掃出來的 advantage',
            en:'one episode, its deltas, and the advantages swept out of them'},
     view:VIEW, code:CODE_W, build:weightFrames,
     idea:{zh:'lambda = 1 那一排正好是 G_t − V(s_t)，也就是 Day 78 的 baseline。',
           en:'The lambda = 1 row is exactly G_t - V(s_t), which is Day 78’s baseline.'},
     legend:[['#ff9736', {zh:'目前這一步', en:'the current step'}],
             ['#3fe0dd', {zh:'剛算出來的那一排', en:'the row just computed'}],
             ['#8fa3ac', {zh:'已經有的', en:'already there'}]]},
    {id:'bias', label:{zh:'偏差，用算的', en:'the bias, computed'},
     stage:{zh:'GAE(lambda) 的條件平均滿足一個線性方程',
            en:'the conditional mean of GAE(lambda) solves a linear system'},
     view:VIEW, code:CODE_BIAS, build:biasFrames,
     idea:{zh:'lambda = 1 對任何 critic 都無偏，因為那時誤差只是一個 baseline。',
           en:'lambda = 1 is unbiased for any critic, because there the error is only a baseline.'},
     legend:[['#3fe0dd', {zh:'critic 正確', en:'a correct critic'}],
             ['#ff9736', {zh:'小誤差', en:'a small error'}],
             ['#ff5c5c', {zh:'大誤差', en:'a large error'}]]},
    {id:'trade', label:{zh:'兩邊各要多少', en:'what each half costs'},
     stage:{zh:'偏差與散佈往相反方向走，交點在哪要看 critic',
            en:'bias and spread move opposite ways, and where they cross depends on the critic'},
     view:VIEW, code:CODE_TRADE, build:tradeFrames,
     idea:{zh:'能往左轉多少是 critic 的性質，不是演算法的。',
           en:'How far down the dial you can go is a property of your critic, not of the algorithm.'},
     legend:[['#ff5c5c', {zh:'偏差', en:'bias'}], ['#3fe0dd', {zh:'散佈', en:'spread'}],
             ['#ff9736', {zh:'最便宜的那一格', en:'the cheapest column'}]]},
    {id:'learn', label:{zh:'真的跑起來', en:'running it for real'},
     stage:{zh:'critic 從全零開始，邊用邊學',
            en:'the critic starts at zero and is learned while it is being used'},
     view:VIEW, code:CODE_W, build:learnFrames,
     idea:{zh:'散佈小換到的不是分數，是「步長推到多大還不會翻車」。',
           en:'What the smaller spread buys is not score directly - it is how big a step survives.'},
     legend:[['#3fe0dd', {zh:'lambda < 1', en:'lambda < 1'}],
             ['#ff5c5c', {zh:'lambda = 1', en:'lambda = 1'}],
             ['#8fa3ac', {zh:'其他步長', en:'other step sizes'}]]},
    {id:'clock', label:{zh:'時鐘不是結束', en:'a clock is not an ending'},
     stage:{zh:'切斷回合時，那一格之後的價值要不要加回來',
            en:'whether the value of where it stopped is added back'},
     view:VIEW, code:CODE_CLOCK, build:clockFrames,
     idea:{zh:'漏掉一個項讓偏差變四倍；而時鐘太緊時，加回來也救不了。',
           en:'One missing term costs a factor of four - and when the clock is tight enough, adding it back does not save you either.'},
     legend:[['#3fe0dd', {zh:'加回來', en:'bootstrapped'}],
             ['#ff5c5c', {zh:'沒加回來', en:'not bootstrapped'}],
             ['#8fa3ac', {zh:'之前的', en:'earlier rows'}]]},
    {id:'dials', label:{zh:'兩個旋鈕', en:'two dials'},
     stage:{zh:'一個改估計式，一個改問題', en:'one changes the estimator, the other the question'},
     view:VIEW, code:CODE_BIAS, build:dialFrames,
     idea:{zh:'lambda 逐位元不改答案；gamma 四個值給四個不同的最佳策略。',
           en:'lambda leaves the answer bitwise unchanged; four values of gamma give four different optimal policies.'},
     legend:[['#ff9736', {zh:'目前這一列', en:'the current row'}],
             ['#3fe0dd', {zh:'V*(start)', en:'V*(start)'}],
             ['#8fa3ac', {zh:'其他', en:'the rest'}]]}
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
