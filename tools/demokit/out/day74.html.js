// DAY: 74
// TITLE_ZH: Monte Carlo 與 TD learning：規則不給你的時候，價值怎麼估出來
// TITLE_EN: Monte Carlo and TD learning: estimating a value when nobody hands you the rules
// SUB_ZH: 同一條更新式，只差「目標」放什麼：Monte Carlo 等整個回合結束、用真的發生的報酬；TD 只走一步，剩下的用自己現在的估計補。前者無偏但吵（同一格的目標 std 差 7.1 倍），後者安靜但在 V 還沒學好之前是偏的。這一天量的是：誰比較快其實是「更新式＋步長」這一對決定的、n 步與 TD(λ) 在中間、同一批資料 batch MC 跟 batch TD 會給出兩個不同答案、以及把時間上限當成回合結束會讓每個值都偏低。
// SUB_EN: One update rule, and the only choice is what goes in the target: Monte Carlo waits for the episode to end and uses what actually happened; TD takes one real step and fills in the rest with its own current estimate. The first is unbiased and noisy (7.1x the spread on the same square), the second is quiet and biased while V is still wrong. Measured here: "which is faster" is a property of the pair (rule, step size); n-step and TD(lambda) sit in between; batch MC and batch TD give two different answers to the same eight episodes; and treating a time limit as the end of an episode drags every value down.
// FOLDER: day%2074%20-%20monte%20carlo%20and%20td%20learning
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
const F4 = x => Number(x).toFixed(4);
const F3 = x => Number(x).toFixed(3);
const F2 = x => Number(x).toFixed(2);
const ROWS = 3;
const COLS = 4;
const WALLS = [[1, 1]];
const CELLS = [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 2], [1, 3], [2, 0], [2, 1], [2, 2], [2, 3]];
const GOAL = [0, 3];
const TRAP = [1, 3];
const START = [2, 0];
const PI = [1, 1, 1, 0, 0, 0, 0, 0, 3, 3, 3];
const VPI = [0.8516, 0.9078, 0.9578, 0.0, 0.8016, 0.7003, 0.0, 0.7453, 0.6953, 0.6514, 0.4279];
const LIVE = [0, 1, 2, 4, 5, 7, 8, 9, 10];
const GRID_LEN = 5.25;
const WALK_LEN = 70.0;
const WALK_N = 19;
const EP = {"states": [[2, 0], [1, 0], [0, 0], [0, 1], [0, 2]], "rewards": [-0.04, -0.04, -0.04, -0.04, 1.0], "nexts": [[1, 0], [0, 0], [0, 1], [0, 2], [0, 3]], "returns": [0.84, 0.88, 0.92, 0.96, 1.0], "td_targets": [0.7616, 0.8116, 0.8678, 0.9178, 1.0], "truth": [0.7453, 0.8016, 0.8516, 0.9078, 0.9578]};
const TRACE = {"mc": [{"path": [[2, 0], [2, 1], [2, 0], [2, 1], [2, 0], [1, 0], [0, 0], [0, 0], [0, 1], [0, 1], [0, 2], [1, 2], [0, 2]], "before": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "after": [0.152, 0.168, 0.184, 0.0, 0.144, 0.192, 0.0, 0.104, 0.112, 0.0, 0.0], "moved": 7}, {"path": [[2, 0], [1, 0], [1, 0], [0, 0], [1, 0], [1, 0], [0, 0], [0, 1], [0, 2], [1, 2], [0, 2]], "before": [0.152, 0.168, 0.184, 0.0, 0.144, 0.192, 0.0, 0.104, 0.112, 0.0, 0.0], "after": [0.266, 0.31, 0.331, 0.0, 0.243, 0.346, 0.0, 0.203, 0.112, 0.0, 0.0], "moved": 6}, {"path": [[2, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 2]], "before": [0.266, 0.31, 0.331, 0.0, 0.243, 0.346, 0.0, 0.203, 0.112, 0.0, 0.0], "after": [0.388, 0.432, 0.465, 0.0, 0.363, 0.346, 0.0, 0.323, 0.112, 0.0, 0.0], "moved": 5}, {"path": [[2, 0], [1, 0], [0, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 2]], "before": [0.388, 0.432, 0.465, 0.0, 0.363, 0.346, 0.0, 0.323, 0.112, 0.0, 0.0], "after": [0.471, 0.53, 0.572, 0.0, 0.442, 0.346, 0.0, 0.402, 0.112, 0.0, 0.0], "moved": 5}], "td": [{"path": [[2, 0], [2, 1], [2, 0], [2, 1], [2, 0], [1, 0], [0, 0], [0, 0], [0, 1], [0, 1], [0, 2], [1, 2], [0, 2]], "before": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "after": [-0.014, -0.014, 0.194, 0.0, -0.008, -0.01, 0.0, -0.021, -0.019, 0.0, 0.0], "moved": 7}, {"path": [[2, 0], [1, 0], [1, 0], [0, 0], [1, 0], [1, 0], [0, 0], [0, 1], [0, 2], [1, 2], [0, 2]], "before": [-0.014, -0.014, 0.194, 0.0, -0.008, -0.01, 0.0, -0.021, -0.019, 0.0, 0.0], "after": [-0.03, 0.019, 0.316, 0.0, -0.038, 0.013, 0.0, -0.026, -0.019, 0.0, 0.0], "moved": 6}, {"path": [[2, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 2]], "before": [-0.03, 0.019, 0.316, 0.0, -0.038, 0.013, 0.0, -0.026, -0.019, 0.0, 0.0], "after": [-0.028, 0.064, 0.453, 0.0, -0.045, 0.013, 0.0, -0.037, -0.019, 0.0, 0.0], "moved": 5}, {"path": [[2, 0], [1, 0], [0, 0], [1, 0], [0, 0], [0, 1], [0, 1], [0, 2]], "before": [-0.028, 0.064, 0.453, 0.0, -0.045, 0.013, 0.0, -0.037, -0.019, 0.0, 0.0], "after": [-0.028, 0.127, 0.562, 0.0, -0.056, 0.013, 0.0, -0.046, -0.019, 0.0, 0.0], "moved": 5}], "alpha": 0.2};
const SPREAD = {"grid": {"world": "grid", "samples": 4000, "mc_target_mean": 0.7422, "mc_target_std": 0.2468, "td_target_mean": 0.7447, "td_target_std": 0.0347, "std_ratio": 7.12, "true_value": 0.7453, "state": [2, 0]}, "walk": {"world": "walk", "samples": 4000, "mc_target_mean": 0.0065, "mc_target_std": 1.0, "td_target_mean": -0.0001, "td_target_std": 0.1, "std_ratio": 10.0, "true_value": 0.0}};
const BV = [{"method": "Monte Carlo (running average)", "mean": 0.7481, "bias": 0.0028, "variance": 0.00069, "mse": 0.0007, "bias2_plus_variance": 0.0007}, {"method": "Monte Carlo (constant 0.05)", "mean": 0.7369, "bias": -0.0085, "variance": 0.00147, "mse": 0.00154, "bias2_plus_variance": 0.00154}, {"method": "TD(0) (constant 0.05)", "mean": 0.4656, "bias": -0.2797, "variance": 0.00132, "mse": 0.07955, "bias2_plus_variance": 0.07955}];
const RULES_GRID = [{"step rule": "constant 0.02", "mc_rms": 0.0844, "td_rms": 0.3889, "winner": "MC"}, {"step rule": "constant 0.05", "mc_rms": 0.0545, "td_rms": 0.1497, "winner": "MC"}, {"step rule": "constant 0.10", "mc_rms": 0.0812, "td_rms": 0.0605, "winner": "TD"}, {"step rule": "constant 0.20", "mc_rms": 0.1231, "td_rms": 0.0954, "winner": "TD"}, {"step rule": "constant 0.30", "mc_rms": 0.156, "td_rms": 0.1203, "winner": "TD"}, {"step rule": "1 / n", "mc_rms": 0.0389, "td_rms": 0.3399, "winner": "MC"}, {"step rule": "1 / n^0.7", "mc_rms": 0.0536, "td_rms": 0.047, "winner": "TD"}];
const RULES_WALK = [{"step rule": "constant 0.02", "mc_rms": 0.198, "td_rms": 0.4147, "winner": "MC"}, {"step rule": "constant 0.05", "mc_rms": 0.1071, "td_rms": 0.2706, "winner": "MC"}, {"step rule": "constant 0.10", "mc_rms": 0.1604, "td_rms": 0.1198, "winner": "TD"}, {"step rule": "constant 0.20", "mc_rms": 0.2468, "td_rms": 0.0693, "winner": "TD"}, {"step rule": "constant 0.30", "mc_rms": 0.3157, "td_rms": 0.1261, "winner": "TD"}, {"step rule": "1 / n", "mc_rms": 0.0968, "td_rms": 0.3583, "winner": "MC"}, {"step rule": "1 / n^0.7", "mc_rms": 0.1291, "td_rms": 0.2272, "winner": "MC"}];
const NSTEP = [{"n": 1, "best_alpha": 0.2, "rms": 0.0802, "sem": 0.0058}, {"n": 2, "best_alpha": 0.1, "rms": 0.0688, "sem": 0.0056}, {"n": 4, "best_alpha": 0.05, "rms": 0.0696, "sem": 0.0053}, {"n": 8, "best_alpha": 0.02, "rms": 0.1018, "sem": 0.0045}, {"n": 16, "best_alpha": 0.02, "rms": 0.0999, "sem": 0.0076}, {"n": 32, "best_alpha": 0.02, "rms": 0.1311, "sem": 0.0124}, {"n": 64, "best_alpha": 0.02, "rms": 0.188, "sem": 0.0167}, {"n": "whole episode", "best_alpha": 0.02, "rms": 0.2742, "sem": 0.0259}];
const LAMS = [{"lambda": 0.0, "best_alpha": 0.2, "rms": 0.0733, "sem": 0.0035, "step sizes that diverged": "0 of 5"}, {"lambda": 0.4, "best_alpha": 0.1, "rms": 0.0671, "sem": 0.0035, "step sizes that diverged": "0 of 5"}, {"lambda": 0.8, "best_alpha": 0.05, "rms": 0.0768, "sem": 0.0052, "step sizes that diverged": "0 of 5"}, {"lambda": 0.9, "best_alpha": 0.05, "rms": 0.1069, "sem": 0.0095, "step sizes that diverged": "0 of 5"}, {"lambda": 0.95, "best_alpha": 0.02, "rms": 0.1107, "sem": 0.0079, "step sizes that diverged": "0 of 5"}, {"lambda": 0.99, "best_alpha": 0.02, "rms": 0.1749, "sem": 0.0192, "step sizes that diverged": "0 of 5"}, {"lambda": 1.0, "best_alpha": 0.02, "rms": 0.2958, "sem": 0.0273, "step sizes that diverged": "2 of 5"}];
const EQ = {"world": "walk", "episodes": 200, "lambda": 0.8, "alpha": 0.1, "largest_disagreement": 4.718447854656915e-16, "total_update_size": 89.952};
const AB = {"mc": {"A": 0.0, "B": 0.75}, "td": {"A": 0.75, "B": 0.75}, "episodes": 8, "A_appears_in": 1};
const FLOOR = [{"step rule": "constant 0.30", "rms@250": 0.1172, "rms@1000": 0.116, "rms@4000": 0.1082}, {"step rule": "constant 0.10", "rms@250": 0.1316, "rms@1000": 0.064, "rms@4000": 0.0474}, {"step rule": "constant 0.03", "rms@250": 0.412, "rms@1000": 0.0827, "rms@4000": 0.0286}, {"step rule": "1 / n^0.7", "rms@250": 0.0917, "rms@1000": 0.0404, "rms@4000": 0.0189}];
const NONSTAT = [{"step rule": "constant 0.10", "rms_before_the_change": 0.0824, "rms_after_the_change": 0.1409}, {"step rule": "1 / n", "rms_before_the_change": 0.0276, "rms_after_the_change": 0.8916}];
const TRUNC = [{"handling": "no cap (the full episode)", "truncated_share": 0.0, "v_start": 0.7505, "rms": 0.0574}, {"handling": "cap 6, bootstrap at the cut", "truncated_share": 0.342, "v_start": 0.7461, "rms": 0.0562}, {"handling": "cap 6, treat the cut as the end", "truncated_share": 0.342, "v_start": 0.2963, "rms": 0.3498}];
const ENDLESS = {"episodes": 20, "step_cap": 2000, "p_end_from_the_start_square": 0.0, "p_end_from_a_random_start": 0.0475, "squares_that_can_still_end": 4, "squares": 9, "mc_v_start": -79.01, "td_v_start": -35.86, "true_v_start": "does not exist from the start square"};
const TRACE_DECAY = [1.0, 0.9, 0.81, 0.729, 0.6561, 0.5905];

const SIDX = {};
CELLS.forEach((s, i) => { SIDX[s[0] + ',' + s[1]] = i; });
const isWall = (r, c) => WALLS.some(w => w[0] === r && w[1] === c);
const isTerm = (r, c) => (r === GOAL[0] && c === GOAL[1]) || (r === TRAP[0] && c === TRAP[1]);
const CELL = .62, GX = .55, GY = 1.75;

/* the 3x4 grid, optionally with a value in each square and a path drawn on it */
function gridShapes(sh, x0, y0, o){
  o = o || {};
  for (let r = 0; r < ROWS; r++)
    for (let c = 0; c < COLS; c++){
      const x = x0 + c * CELL, y = y0 + r * CELL;
      if (isWall(r, c)){ sh.push(S.r(x, y, CELL, CELL, 'idle', null)); continue; }
      const goal = (r === GOAL[0] && c === GOAL[1]), trap = (r === TRAP[0] && c === TRAP[1]);
      let st = 'ghost';
      if (goal) st = 'ok'; else if (trap) st = 'bad';
      if (o.hot && o.hot[0] === r && o.hot[1] === c) st = 'hot';
      sh.push(S.r(x, y, CELL, CELL, st, null));
      if (goal || trap)
        sh.push(fitT(x + CELL / 2, y + CELL / 2 + .09, goal ? '+1' : '-1',
                     {c:goal ? COL.tealL : COL.red, fs:.26}));
      else if (o.vals)
        sh.push(fitT(x + CELL / 2, y + CELL / 2 + .08, F2(o.vals[SIDX[r + ',' + c]]),
                     {c:o.valc || COL.grey, fs:.22}));
    }
  return sh;
}

/* ================================================= tab 1: one episode, two targets */
const CODE_EP = [
  'G = returns_from(rewards)            # what actually happened',
  'mc_target = G[t]',
  '',
  "tail = nexts[t]                      # where that one step led",
  'v_next = 0.0 if tail in world.terminal else V[tail]',
  'td_target = rewards[t] + gamma * v_next'
];
function epFrames(){
  const F = new Frames();
  const n = EP.states.length;
  for (let t = 0; t <= n; t++){
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'同一個回合，兩種讀法', en:'one episode, two ways to read it'},
                 {c:COL.tealL, fs:.30}));
    const x0 = .75, dx = 1.55, y = 2.35;
    for (let k = 0; k < n; k++){
      const st = k < t ? 'ok' : (k === t ? 'hot' : 'ghost');
      sh.push(S.r(x0 + k * dx, y, 1.12, .58, st, null));
      sh.push(fitT(x0 + k * dx + .56, y + .36, '(' + EP.states[k] + ')',
                   {c:k === t ? COL.orangeL : COL.tealL, fs:.24}));
      sh.push(fitT(x0 + k * dx + 1.33, y + .36, String(EP.rewards[k].toFixed(2)),
                   {c:COL.grey, fs:.22}));
      if (k < n - 1)
        sh.push(S.e(x0 + k * dx + 1.46, y + .29, x0 + (k + 1) * dx - .02, y + .29,
                    {s:'idle', arrow:true, w:.05}));
    }
    sh.push(S.r(x0 + n * dx, y, .70, .58, 'ok', null));
    sh.push(fitT(x0 + n * dx + .35, y + .36, '+1', {c:COL.tealL, fs:.26}));
    sh.push(S.e(x0 + (n - 1) * dx + 1.20, y + .29, x0 + n * dx - .02, y + .29,
                {s:'idle', arrow:true, w:.05}));

    const done = t >= n;
    const i = Math.min(t, n - 1);
    side(sh, .75, 3.55, [
      [{zh:'第 ' + (i + 1) + ' 步：從 (' + EP.states[i] + ') 出發',
        en:'step ' + (i + 1) + ': standing on (' + EP.states[i] + ')'}, COL.pale, .28],
      [{zh:'Monte Carlo 的目標 G = ' + F4(EP.returns[i]) + '（要等回合結束才知道）',
        en:'Monte Carlo target  G = ' + F4(EP.returns[i]) + '  (not known until the end)'},
       COL.purpleL, .26],
      [{zh:"TD 的目標 r + V(s') = " + F4(EP.td_targets[i]) + '（走一步就知道）',
        en:"TD target  r + V(s') = " + F4(EP.td_targets[i]) + '  (known after one step)'},
       COL.tealL, .26],
      [{zh:'真正的值 V = ' + F4(EP.truth[i]), en:'the true value V = ' + F4(EP.truth[i])},
       COL.orangeL, .26]
    ], .50);

    F.push({shapes:caps(sh, {cap:done
            ? {zh:'回合結束了，Monte Carlo 現在才有東西可以用',
               en:'the episode is over; only now does Monte Carlo have anything to use'}
            : {zh:'TD 每走一步就更新一次，Monte Carlo 還在等',
               en:'TD updates after every step; Monte Carlo is still waiting'}}),
            line:done ? 1 : 5, view:VIEW,
            panels:[{lbl:'step', chips:[chip((Math.min(t, n - 1) + 1) + '/' + n, 'hot')]},
                    {lbl:'episode', chips:[chip(done ? 'finished' : 'running',
                                                done ? 'ok' : 'idle')]}],
            msg:t === 0
              ? {zh:'一個回合就是一串「狀態、獎勵、下一個狀態」。兩個方法拿到的是**同一串東西**，差別只在要從裡面取什麼當目標。',
                 en:'An episode is a list of (state, reward, next state). Both methods see **exactly the same list**; they differ only in what they take out of it as a target.'}
              : (done
                 ? {zh:'整個回合的報酬 G = ' + F4(EP.returns[0]) + '，真值是 ' + F4(EP.truth[0]) + '——這一次還算準，但它是把這條路上**每一個意外**都加進去的結果。TD 的目標 ' + F4(EP.td_targets[0]) + ' 只含一個獎勵加一個估計，所以它抖得少很多：同一格量 ' + SPREAD.grid.samples + ' 次，std ' + F4(SPREAD.grid.mc_target_std) + ' 對 ' + F4(SPREAD.grid.td_target_std) + '（' + SPREAD.grid.std_ratio + ' 倍）。',
                    en:'The whole-episode return is G = ' + F4(EP.returns[0]) + ' against a true value of ' + F4(EP.truth[0]) + '. Close this time - but it is the sum of **every accident** along that path. The TD target ' + F4(EP.td_targets[0]) + ' contains one reward and one estimate, so it moves far less: over ' + SPREAD.grid.samples + ' episodes from this square, std ' + F4(SPREAD.grid.mc_target_std) + ' against ' + F4(SPREAD.grid.td_target_std) + ' (' + SPREAD.grid.std_ratio + 'x).'}
                 : {zh:'走到第 ' + (i + 1) + ' 步。TD 現在就可以更新 (' + EP.states[i] + ')：目標是 ' + F4(EP.td_targets[i]) + '，只用了這一步的獎勵跟**下一格現在的估計**。Monte Carlo 這一格的目標 ' + F4(EP.returns[i]) + ' 要等到終點才算得出來。',
                    en:'Step ' + (i + 1) + '. TD can update (' + EP.states[i] + ') right now: its target is ' + F4(EP.td_targets[i]) + ', built from this one reward plus **the current estimate of the next square**. Monte Carlo\'s target for the same square, ' + F4(EP.returns[i]) + ', cannot be computed until the episode ends.'})});
  }
  return F.list;
}

/* ================================================= tab 2: what lands in V */
const CODE_WRITE = [
  '# Monte Carlo: one update per visit, from the return',
  'for t, s in enumerate(states):',
  '    V[s] += alpha * (G[t] - V[s])',
  '',
  '# TD(0): one update per step, from the next guess',
  'for t, s in enumerate(states):',
  "    v_next = 0.0 if nexts[t] in world.terminal else V[nexts[t]]",
  '    V[s] += alpha * (rewards[t] + gamma * v_next - V[s])'
];
function writeFrames(){
  const F = new Frames();
  const kind = curV() === 0 ? 'mc' : 'td';
  const eps = TRACE[kind];
  eps.forEach((ep, k) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:(kind === 'mc' ? 'Monte Carlo' : 'TD(0)') + '：第 ' + (k + 1) + ' 個回合之後，V 長什麼樣',
                            en:(kind === 'mc' ? 'Monte Carlo' : 'TD(0)') + ': what V looks like after episode ' + (k + 1)},
                 {c:COL.tealL, fs:.29}));
    gridShapes(sh, GX, GY, {vals:ep.before, valc:COL.grey});
    gridShapes(sh, GX + 4.55, GY, {vals:ep.after, valc:COL.tealL});
    sh.push(fitT(GX + 2 * CELL, GY + 3 * CELL + .30, {zh:'更新前', en:'before'},
                 {c:COL.grey, fs:.26}));
    sh.push(fitT(GX + 4.55 + 2 * CELL, GY + 3 * CELL + .30, {zh:'更新後', en:'after'},
                 {c:COL.tealL, fs:.26}));
    sh.push(S.e(GX + 2.60, GY + 1.5 * CELL, GX + 4.35, GY + 1.5 * CELL,
                {s:'hot', arrow:true, w:.06}));
    sh.push(fitT(GX + 3.47, GY + 1.5 * CELL - .28,
                 {zh:'alpha ' + TRACE.alpha, en:'alpha ' + TRACE.alpha}, {c:COL.orangeL, fs:.24}));
    const mcFirst = TRACE.mc[0].after[SIDX[START[0] + ',' + START[1]]];
    const tdFirst = TRACE.td[0].after[SIDX[START[0] + ',' + START[1]]];
    F.push({shapes:caps(sh, {cap:{zh:'同一批回合、同一個 alpha，只有「目標」不一樣',
                                  en:'the same episodes and the same alpha; only the target differs'}}),
            line:kind === 'mc' ? 2 : 7, view:VIEW,
            panels:[{lbl:'episode', chips:[chip((k + 1) + '/' + eps.length, 'hot')]},
                    {lbl:'squares touched', chips:[chip(String(ep.moved), 'ok')]},
                    {lbl:'V(start)', chips:[chip(F3(ep.after[SIDX[START[0] + ',' + START[1]]]),
                                                 'idle')]}],
            msg:k === 0
              ? (kind === 'mc'
                 ? {zh:'Monte Carlo 第一個回合就把整條路徑上的每一格推向 **同一個數字**——那個回合的報酬。起點直接變成 ' + F3(mcFirst) + '，因為它看到的是「這條路最後拿到 +1」。',
                    en:'On its very first episode Monte Carlo pushes every square on the path towards **the same number** - that episode\'s return. The start square jumps to ' + F3(mcFirst) + ', because what it saw was "this path ended in +1".'}
                 : {zh:'TD 第一個回合只有**最靠近終點那一格**學到東西：其他格的目標是 r + V(下一格)，而 V 現在全是 0，所以它們只學到 −0.04。起點只動到 ' + F3(tdFirst) + '（Monte Carlo 是 ' + F3(mcFirst) + '）。',
                    en:'On its first episode only **the square next to the terminal** learns anything: everywhere else the target is r + V(next), and V is still zeros, so they only learn -0.04. The start square moves to ' + F3(tdFirst) + ' against Monte Carlo\'s ' + F3(mcFirst) + '.'})
              : (kind === 'mc'
                 ? {zh:'第 ' + (k + 1) + ' 個回合：每一格又被推向這一次的報酬。好處是資訊一次傳到底，壞處是這一次的報酬包含了這一次所有的運氣。',
                    en:'Episode ' + (k + 1) + ': every visited square is pushed towards this episode\'s return. The information travels the whole way in one go - and so does this episode\'s luck.'}
                 : {zh:'第 ' + (k + 1) + ' 個回合：價值從終點往回「滲」一格。這就是 TD 在章節 3 裡偏低的原因——它不是錯的，是還沒走到。',
                    en:'Episode ' + (k + 1) + ': value seeps one square further back from the terminal. That is exactly why TD looks biased in the next tab - not wrong, just not arrived yet.'})});
  });
  return F.list;
}

/* ================================================= tab 3: noise and bias */
const CODE_BV = [
  'est = np.array([run(seed)[start] for seed in seeds])',
  'bias = est.mean() - V_pi[start]',
  'var  = est.var()',
  'mse  = np.mean((est - V_pi[start]) ** 2)      # = bias**2 + var'
];
function bvFrames(){
  const F = new Frames();
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, k === 0
                 ? {zh:'一次更新有多吵', en:'how noisy one update is'}
                 : {zh:'200 個回合之後，誤差在哪裡', en:'where the error lives after 200 episodes'},
                 {c:COL.tealL, fs:.30}));
    if (k === 0){
      const rows = [
        {label:{zh:'grid：Monte Carlo 的目標', en:'grid: Monte Carlo target'},
         value:SPREAD.grid.mc_target_std, right:'std ' + F4(SPREAD.grid.mc_target_std), sty:'bad'},
        {label:{zh:'grid：TD 的目標', en:'grid: TD target'},
         value:SPREAD.grid.td_target_std, right:'std ' + F4(SPREAD.grid.td_target_std), sty:'ok'},
        {label:{zh:'walk：Monte Carlo 的目標', en:'walk: Monte Carlo target'},
         value:SPREAD.walk.mc_target_std, right:'std ' + F4(SPREAD.walk.mc_target_std), sty:'bad'},
        {label:{zh:'walk：TD 的目標', en:'walk: TD target'},
         value:SPREAD.walk.td_target_std, right:'std ' + F4(SPREAD.walk.td_target_std), sty:'ok'}];
      rowBars(sh, rows, {x0:3.55, w:4.6, y0:1.55, dy:.95, fs:.25});
    } else {
      const top = Math.max.apply(null, BV.map(r => Math.abs(r.bias)));
      const stop = Math.max.apply(null, BV.map(r => Math.sqrt(r.variance)));
      BV.forEach((r, i) => {
        const y = 1.65 + i * 1.15;
        sh.push(fitT(3.15, y + .30, r.method.replace('Monte Carlo', 'MC'),
                     {anchor:'end', c:COL.tealL, fs:.24}));
        const bw = Math.max(.08, 2.4 * Math.abs(r.bias) / top);
        sh.push(S.r(3.30, y, bw, .50, Math.abs(r.bias) > .05 ? 'bad' : 'ok', null));
        sh.push(fitT(3.30 + bw + .12, y + .30, 'bias ' + F4(r.bias),
                     {anchor:'start', c:Math.abs(r.bias) > .05 ? COL.red : COL.tealL, fs:.23}));
        const sw = Math.max(.08, 1.5 * Math.sqrt(r.variance) / stop);
        sh.push(S.r(7.10, y, sw, .50, 'idle', null));
        sh.push(fitT(7.10 + sw + .12, y + .30, F4(Math.sqrt(r.variance)),
                     {anchor:'start', c:COL.grey, fs:.23}));
      });
      sh.push(fitT(3.30, 1.30, {zh:'偏差', en:'bias'}, {anchor:'start', c:COL.red, fs:.24}));
      sh.push(fitT(7.10, 1.30, {zh:'散佈', en:'spread'}, {anchor:'start', c:COL.grey, fs:.24}));
    }
    F.push({shapes:caps(sh, {cap:k === 0
            ? {zh:'兩邊都用「正確的 V」去 bootstrap，所以比的只有目標本身在抖多少',
               en:'both targets are built from the exact V, so this compares only the targets'}
            : {zh:'同一格、400 次獨立執行，拆成偏差與散佈',
               en:'the same square, 400 independent runs, split into bias and spread'}}),
            line:k === 0 ? 0 : 1, view:VIEW,
            panels:k === 0
              ? [{lbl:'grid', chips:[chip(SPREAD.grid.std_ratio + 'x', 'bad')]},
                 {lbl:'walk', chips:[chip(SPREAD.walk.std_ratio + 'x', 'bad')]}]
              : [{lbl:'MC bias', chips:[chip(F4(BV[0].bias), 'ok')]},
                 {lbl:'TD bias', chips:[chip(F4(BV[2].bias), 'bad')]}],
            msg:k === 0
              ? {zh:'Monte Carlo 的目標要扛回合裡**每一個**獎勵，TD 的目標只扛一個加一個估計：grid 上 ' + SPREAD.grid.std_ratio + ' 倍、walk 上 ' + SPREAD.walk.std_ratio + ' 倍。walk 的 10 倍是**算出來的不是碰巧**：中間那格的報酬只會是 +1 或 −1，而 TD 的目標是鄰居的值 ±0.1。',
                 en:'The Monte Carlo target has to carry **every** reward in the episode; the TD target carries one reward and one estimate - ' + SPREAD.grid.std_ratio + 'x on the grid and ' + SPREAD.walk.std_ratio + 'x on the walk. The 10x is arithmetic, not luck: the return from the centre is +1 or -1 and the TD target is the neighbour\'s value, +/-0.1.'}
              : {zh:'Monte Carlo 的平均**落在真值上**（偏差 ' + F4(BV[0].bias) + '），剩下的全是散佈。TD 偏了 ' + F4(BV[2].bias) + '，而且方向固定——它在拿一個還幾乎是 0 的 V 來 bootstrap。**這個偏差是預算不是極限**：表格式 TD(0) 一樣會收斂到精確值，它只是得一格一格把資訊往回傳。',
                 en:'The Monte Carlo average **lands on the true value** (bias ' + F4(BV[0].bias) + ') and everything left is spread. TD is ' + F4(BV[2].bias) + ' off and always in the same direction - it is bootstrapping off a V that is still nearly all zeros. **That bias is a budget, not a limit**: tabular TD(0) converges to the exact values too, it just has to walk the information backwards one square at a time.'}});
  });
  return F.list;
}

/* ================================================= tab 4: the step size */
const CODE_STEP = [
  'def step_size(alpha, decay, count):',
  '    return alpha if decay == 0.0 else alpha / (count ** decay)',
  '',
  '# decay=0   -> constant: keeps listening, never settles',
  '# decay=1   -> 1/n: the unbiased average, stops listening',
  'V[s] += step_size(alpha, decay, count[s]) * (target - V[s])'
];
function stepFrames(){
  const F = new Frames();
  const rows = curV() === 0 ? RULES_GRID : RULES_WALK;
  const world = curV() === 0 ? 'grid' : 'walk';
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, world === 'grid'
                 ? {zh:'grid：回合很短（平均 ' + GRID_LEN + ' 步）', en:'grid: short episodes (' + GRID_LEN + ' steps on average)'}
                 : {zh:'walk：回合很長（平均 ' + WALK_LEN + ' 步）', en:'walk: long episodes (' + WALK_LEN + ' steps on average)'},
                 {c:COL.tealL, fs:.29}));
    sh.push(fitT(3.05, 1.30, {zh:'步長規則', en:'step size rule'}, {anchor:'end', c:COL.grey, fs:.24}));
    sh.push(fitT(5.55, 1.30, 'Monte Carlo', {anchor:'end', c:COL.grey, fs:.24}));
    sh.push(fitT(7.55, 1.30, 'TD(0)', {anchor:'end', c:COL.grey, fs:.24}));
    const bestMC = Math.min.apply(null, rows.map(r => r.mc_rms));
    const bestTD = Math.min.apply(null, rows.map(r => r.td_rms));
    rows.forEach((r, i) => {
      const y = 1.55 + i * .60;
      sh.push(fitT(3.05, y + .22, r['step rule'], {anchor:'end', c:COL.tealL, fs:.24}));
      const mcBest = r.mc_rms === bestMC, tdBest = r.td_rms === bestTD;
      sh.push(fitT(5.55, y + .22, F4(r.mc_rms), {anchor:'end',
              c:mcBest ? COL.orangeL : (k === 1 && r.winner === 'MC' ? COL.tealL : COL.grey), fs:.24}));
      sh.push(fitT(7.55, y + .22, F4(r.td_rms), {anchor:'end',
              c:tdBest ? COL.orangeL : (k === 1 && r.winner === 'TD' ? COL.tealL : COL.grey), fs:.24}));
      if (k === 1)
        sh.push(fitT(8.95, y + .22, r.winner, {anchor:'end',
                c:r.winner === 'MC' ? COL.purpleL : COL.tealL, fs:.24}));
    });
    F.push({shapes:caps(sh, {cap:{zh:'同一組回合、同一個規則，只有更新式不同（橘色＝該欄最好的一格）',
                                  en:'same episodes, same rules, different update (orange = best cell in that column)'}}),
            line:5, view:VIEW,
            panels:[{lbl:'best MC', chips:[chip(F4(bestMC), 'ok')]},
                    {lbl:'best TD', chips:[chip(F4(bestTD), 'ok')]}],
            msg:k === 0
              ? {zh:'**Monte Carlo 可以用 1/n，TD 不行。**1/n 是「對一個固定分布求平均」的正確步長——而 Monte Carlo 的目標就是這種東西，每個回合都是同一個隨機變數的樣本。TD 的目標是用 V 組出來的，V 一直在變；1/n 會在 V 還沒對之前就停止聽。',
                 en:'**Monte Carlo can use 1/n and TD cannot.** 1/n is the right step size for averaging samples of a fixed quantity - which is exactly what a return is. TD\'s target is built from V, and V keeps changing; 1/n stops listening long before V is right.'}
              : {zh:'所以「誰比較快」不是更新式的性質，是（更新式、步長）這一對的性質。而**世界也有一票**：grid 的回合只有 ' + GRID_LEN + ' 步，最好的一格是 Monte Carlo 的 ' + F4(Math.min.apply(null, RULES_GRID.map(r => r.mc_rms))) + '；walk 的回合 ' + WALK_LEN + ' 步，最好的一格換成 TD 的 ' + F4(Math.min.apply(null, RULES_WALK.map(r => r.td_rms))) + '。回合越長，報酬要扛的意外越多。',
                 en:'So "which is faster" is not a property of the update rule, it is a property of the pair (rule, step size). **The world gets a vote too**: the grid\'s episodes are ' + GRID_LEN + ' steps and the best cell there is Monte Carlo\'s ' + F4(Math.min.apply(null, RULES_GRID.map(r => r.mc_rms))) + '; the walk\'s are ' + WALK_LEN + ' steps and the best cell is TD\'s ' + F4(Math.min.apply(null, RULES_WALK.map(r => r.td_rms))) + '. The longer the episode, the more accidents one return has to carry.'}});
  });
  return F.list;
}

/* ================================================= tab 5: n-step and lambda */
const CODE_MID = [
  'end = min(t + n, T)                   # n real rewards, then the guess',
  'G = sum of rewards[t:end] (discounted)',
  'if end < T:',
  '    G += gamma ** (end - t) * V[nexts[end - 1]]',
  '',
  '# lambda does all n at once, weighted by (1-lam) * lam**(n-1):',
  "G = r + gamma * ((1 - lam) * V[s'] + lam * G_next)"
];
function midFrames(){
  const F = new Frames();
  const useLam = curV() === 1;
  const rows = useLam ? LAMS : NSTEP;
  const sh0 = [];
  const vals = rows.map(r => r.rms);
  const best = Math.min.apply(null, vals);
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, useLam
                 ? {zh:'TD(λ)：一次把所有 n 步報酬平均起來', en:'TD(lambda): every n-step return at once'}
                 : {zh:'n 步：先用幾個真的獎勵，再回頭信自己', en:'n-step: how many real rewards before trusting your own guess'},
                 {c:COL.tealL, fs:.29}));
    const x0 = .85, bw = rows.length > 7 ? .85 : .95, gap = .26, base = 4.70, maxh = 2.60;
    const top = Math.max.apply(null, vals);
    rows.forEach((r, i) => {
      const h = Math.max(.08, maxh * r.rms / top), x = x0 + i * (bw + gap);
      const isBest = r.rms === best;
      const bad = useLam && String(r['step sizes that diverged'] || '0')[0] !== '0';
      sh.push(S.r(x, base - h, bw, h, bad ? 'bad' : (isBest ? 'hot' : 'ok'), null));
      if (k === 1)
        sh.push(fitT(x + bw / 2, base - h - .20, F4(r.rms),
                     {c:isBest ? COL.orangeL : COL.grey, fs:.21}));
      const isMC = (typeof r.n === 'string');
      sh.push(fitT(x + bw / 2, base + .28,
                   useLam ? String(r.lambda) : (isMC ? 'all' : String(r.n)),
                   {c:isMC ? COL.purpleL : COL.tealL, fs:.22}));
      sh.push(fitT(x + bw / 2, base + .56, isMC ? 'MC' : 'a ' + r.best_alpha,
                   {c:COL.grey, fs:.19}));
      if (bad) sh.push(fitT(x + bw / 2, base + .86, {zh:'發散', en:'diverged'},
                            {c:COL.red, fs:.19}));
    });
    sh.push(fitT(.85, base + 1.22, useLam ? 'lambda' : 'n',
                 {anchor:'start', c:COL.grey, fs:.22}));
    F.push({shapes:caps(sh, {cap:{zh:'walk，100 個回合，每一根都給它自己最好的步長',
                                  en:'walk, 100 episodes, each column given its own best step size'}}),
            line:useLam ? 6 : 0, view:VIEW,
            panels:[{lbl:useLam ? 'best lambda' : 'best n',
                     chips:[chip(String(useLam ? LAMS.filter(r => r.rms === best)[0].lambda
                                               : NSTEP.filter(r => r.rms === best)[0].n), 'hot')]},
                    {lbl:'TD(0)', chips:[chip(F4(useLam ? LAMS[0].rms : NSTEP[0].rms), 'idle')]},
                    {lbl:'Monte Carlo', chips:[chip(F4(NSTEP[NSTEP.length - 1].rms), 'idle')]}],
            msg:k === 0
              ? (useLam
                 ? {zh:'λ 不是「選一個 n」，是把**所有** n 步報酬加權平均：權重 (1−λ)·λ^(n−1)。λ=0 就是 TD(0)，λ=1 就是整個回合的報酬。實作上沒人真的去算這個平均——改成每一格帶一個 eligibility trace，每步乘 γλ，TD 誤差就自動分給後面還「有資格」的格子。',
                    en:'lambda is not "pick an n": it averages **every** n-step return with weight (1-lam)*lam^(n-1). lambda=0 is TD(0) and lambda=1 is the full return. Nobody computes that average in practice - each square carries an eligibility trace, decayed by gamma*lambda each step, and every TD error is handed back to whatever is still eligible.'}
                 : {zh:'n=1 是 TD(0)，n 大到超過回合長度就是 Monte Carlo。中間每一根都是「用 n 個真的獎勵，第 n 步之後才相信自己」。注意每一根的最佳步長不一樣：扛的獎勵越多，alpha 就要越小。',
                    en:'n=1 is TD(0); an n past the length of the episode is Monte Carlo. Each column in between uses n real rewards and only then falls back on its own estimate. Note that each wants a different step size: the more reward noise a backup carries, the smaller its best alpha.'})
              : (useLam
                 ? {zh:'最小的是 λ=' + LAMS.filter(r => r.rms === best)[0].lambda + '（' + F4(best) + '），但跟 λ=0 的 ' + F4(LAMS[0].rms) + ' 只差 ' + F4(LAMS[0].rms - best) + '，而每一欄的標準誤是 ±' + F4(LAMS[1].sem) + '——左邊同樣是高原。λ=1 那一欄是紅的：**離線的 λ=1 恰好就是 every-visit Monte Carlo（模組 assert 過）**，但配上 online 的累積 trace，TD 誤差會被餵回產生它的 trace，' + LAMS[LAMS.length - 1]['step sizes that diverged'] + ' 個步長直接發散。前向與後向在離線更新下是同一組數字：' + EQ.episodes + ' 個回合最大差 ' + EQ.largest_disagreement.toExponential(1) + '。',
                    en:'The smallest column is lambda=' + LAMS.filter(r => r.rms === best)[0].lambda + ' at ' + F4(best) + ', but it is only ' + F4(LAMS[0].rms - best) + ' below lambda=0 while each column carries a standard error of +/-' + F4(LAMS[1].sem) + ' - another plateau. The lambda=1 column is red for a different reason: **offline, lambda=1 is exactly every-visit Monte Carlo (the module asserts it)**, but with online accumulating traces the TD error is fed back into the trace that produced it and ' + LAMS[LAMS.length - 1]['step sizes that diverged'] + ' step sizes ran away. Forward and backward views agree offline: over ' + EQ.episodes + ' episodes the largest disagreement is ' + EQ.largest_disagreement.toExponential(1) + '.'}
                 : {zh:'最小的是 n=' + NSTEP.filter(r => r.rms === best)[0].n + '（' + F4(best) + '），但它跟 n=1 的 ' + F4(NSTEP[0].rms) + '、n=4 的 ' + F4(NSTEP[2].rms) + ' 差距都還在標準誤（±' + F4(NSTEP[1].sem) + '）之內——**左邊是一片高原不是一個贏家**。真正清楚的是右邊：整個回合 ' + F4(NSTEP[NSTEP.length - 1].rms) + '，比最小的差好幾個標準誤。',
                    en:'The smallest column is n=' + NSTEP.filter(r => r.rms === best)[0].n + ' at ' + F4(best) + ', but its margin over n=1 (' + F4(NSTEP[0].rms) + ') and n=4 (' + F4(NSTEP[2].rms) + ') is inside the standard error (+/-' + F4(NSTEP[1].sem) + ') - **the left of this chart is a plateau, not a winner**. What is clear is the right: the whole-episode column is ' + F4(NSTEP[NSTEP.length - 1].rms) + ', several standard errors worse.'})});
  });
  return F.list;
}

/* ================================================= tab 6: same data, two answers */
const CODE_AB = [
  'for ep in batch:                       # replay the same episodes',
  '    for t, (s, r) in enumerate(ep):',
  '        mc_target = sum of the rewards from t to the end',
  "        td_target = r + gamma * V[next state in this episode]",
  '        dV[s] += alpha * (target - V[s])',
  'V = V + dV                             # until nothing moves'
];
function abFrames(){
  const F = new Frames();
  const lines = ['A, 0  ->  B, 0', 'B, 1', 'B, 1', 'B, 1', 'B, 1', 'B, 1', 'B, 1', 'B, 0'];
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'同一批八個回合，兩個不同的答案',
                            en:'the same eight episodes, two different answers'},
                 {c:COL.tealL, fs:.30}));
    lines.forEach((ln, i) => {
      sh.push(fitT(1.95, 1.50 + i * .44, ln,
                   {c:i === 0 ? COL.orangeL : COL.grey, fs:.26}));
    });
    sh.push(fitT(1.95, 5.20, {zh:'手上的資料', en:'the data'}, {c:COL.grey, fs:.24}));
    if (k >= 1){
      sh.push(S.r(4.30, 1.70, 5.10, 1.05, 'bad', null));
      sh.push(fitT(4.55, 2.08, {zh:'batch Monte Carlo', en:'batch Monte Carlo'},
                   {anchor:'start', c:COL.red, fs:.27}));
      sh.push(fitT(4.55, 2.48, {zh:'去配「看到的報酬」', en:'fit the returns that were seen'},
                   {anchor:'start', c:COL.grey, fs:.23}));
      sh.push(fitT(9.20, 2.08, 'V(A) = ' + F2(AB.mc.A), {anchor:'end', c:COL.red, fs:.26}));
      sh.push(fitT(9.20, 2.48, 'V(B) = ' + F2(AB.mc.B), {anchor:'end', c:COL.grey, fs:.26}));
    }
    if (k >= 2){
      sh.push(S.r(4.30, 3.20, 5.10, 1.05, 'ok', null));
      sh.push(fitT(4.55, 3.58, {zh:'batch TD(0)', en:'batch TD(0)'},
                   {anchor:'start', c:COL.tealL, fs:.27}));
      sh.push(fitT(4.55, 3.98, {zh:'去配「看到的轉移」', en:'fit the transitions that were seen'},
                   {anchor:'start', c:COL.grey, fs:.23}));
      sh.push(fitT(9.20, 3.58, 'V(A) = ' + F2(AB.td.A), {anchor:'end', c:COL.tealL, fs:.26}));
      sh.push(fitT(9.20, 3.98, 'V(B) = ' + F2(AB.td.B), {anchor:'end', c:COL.grey, fs:.26}));
    }
    F.push({shapes:caps(sh, {cap:{zh:'兩邊都跑到不動為止，而且用的是同樣這八個回合',
                                  en:'both run until nothing moves, on exactly these eight episodes'}}),
            line:k === 0 ? 0 : (k === 1 ? 2 : 3), view:VIEW,
            panels:[{lbl:'episodes', chips:[chip(String(AB.episodes), 'idle')]},
                    {lbl:'A appears in', chips:[chip(String(AB.A_appears_in), 'hot')]}],
            msg:k === 0
              ? {zh:'八個回合。A 只出現過一次，而那一次拿到 0；B 出現七次，六次 1、一次 0。問題只有一個：V(A) 是多少？',
                 en:'Eight episodes. A appears exactly once and that episode returned 0; B appears seven times, six of them paying 1. One question: what is V(A)?'}
              : (k === 1
                 ? {zh:'Monte Carlo 說 **' + F2(AB.mc.A) + '**。它最小化「對已看到的報酬」的平方誤差，而 A 的報酬樣本只有一個，就是 0。對這批資料來說這是**最小誤差解**，沒有任何地方算錯。',
                    en:'Monte Carlo says **' + F2(AB.mc.A) + '**. It minimises squared error against the returns that were actually observed, and the only return ever observed from A was 0. On this data that is the minimum-error answer; nothing is computed wrongly.'}
                 : {zh:'TD 說 **' + F2(AB.td.A) + '**。它數的是轉移：A 每次都走到 B，而 B 平均值 ' + F2(AB.td.B) + '。這等於先用資料拼出最可能的那個 MDP，再去解它——所以**它能用上「A 之後會變成 B」這件事**，Monte Carlo 不能。兩個都不是 bug，是在回答兩個不同的問題；而會推廣的是 TD 那個。',
                    en:'TD says **' + F2(AB.td.A) + '**. It counts transitions: A always went to B, and B is worth ' + F2(AB.td.B) + ' on average. That is the value in the maximum-likelihood MDP built from this data - so **it can use the fact that A leads to B**, which Monte Carlo cannot. Neither is a bug; they answer two different questions, and TD\'s is the one that generalises.'})});
  });
  return F.list;
}

/* ================================================= tab 7: the quiet failures */
const CODE_BREAK = [
  'states, rewards, nexts, truncated = world.episode(rng, max_steps=cap)',
  '...',
  'bootstrapped = (end < T) or (truncated and bootstrap_on_truncation)',
  'if bootstrapped and tail not in world.terminal:',
  '    G += gamma ** (end - t) * V[tail]      # the run has not ended',
  '',
  '# with bootstrap_on_truncation=False the rest of the return is thrown away'
];
function breakFrames(){
  const F = new Frames();
  const t0 = TRUNC[0], tb = TRUNC[1], tc = TRUNC[2];
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, k < 2
                 ? {zh:'把「時間到」當成「結束了」', en:'treating a time limit as the end'}
                 : {zh:'回合永遠不會結束的時候', en:'when the episode never ends'},
                 {c:COL.tealL, fs:.30}));
    if (k < 2){
      const rows = [t0, tb, tc];
      const show = k === 0 ? 2 : 3;
      rows.slice(0, show).forEach((r, i) => {
        const y = 1.65 + i * 1.05;
        const bad = r.rms > 3 * t0.rms;
        sh.push(fitT(4.70, y + .30, r.handling, {anchor:'end', c:bad ? COL.red : COL.tealL, fs:.25}));
        const bw = Math.max(.10, 2.9 * r.rms / Math.max.apply(null, rows.map(q => q.rms)));
        sh.push(S.r(4.85, y, bw, .56, bad ? 'bad' : 'ok', null));
        sh.push(fitT(4.85 + bw + .14, y + .30, 'rms ' + F4(r.rms),
                     {anchor:'start', c:bad ? COL.red : COL.tealL, fs:.24}));
        sh.push(fitT(9.50, y + .30, 'V(start) ' + F4(r.v_start),
                     {anchor:'end', c:COL.grey, fs:.23}));
      });
      sh.push(fitT(4.9, 4.95, {zh:'被切掉的回合佔 ' + Math.round(100 * tb.truncated_share) + '%',
                               en:Math.round(100 * tb.truncated_share) + '% of the runs hit the cap'},
                   {c:COL.orangeL, fs:.26}));
    } else {
      sh.push(fitT(4.9, 1.70, {zh:'策略：每一格都往下走（最底列出不去）',
                               en:'policy: "down" everywhere - the bottom row is a closed class'},
                   {c:COL.pale, fs:.27}));
      side(sh, 1.30, 2.45, [
        [{zh:'從起點走到終點的機率 ' + ENDLESS.p_end_from_the_start_square + '（' + ENDLESS.squares + ' 格裡只剩 ' + ENDLESS.squares_that_can_still_end + ' 格出得去）',
          en:'P(end) from the start square = ' + ENDLESS.p_end_from_the_start_square + '; only ' + ENDLESS.squares_that_can_still_end + ' of ' + ENDLESS.squares + ' squares can finish'}, COL.red, .26],
        [{zh:'Monte Carlo：V(start) = ' + ENDLESS.mc_v_start + '（平均了被 ' + ENDLESS.step_cap + ' 步切斷的報酬）',
          en:'Monte Carlo: V(start) = ' + ENDLESS.mc_v_start + ' (it averaged returns cut off at ' + ENDLESS.step_cap + ' steps)'}, COL.grey, .26],
        [{zh:'TD(0)：V(start) = ' + ENDLESS.td_v_start + '（它根本不需要回合結束）',
          en:'TD(0): V(start) = ' + ENDLESS.td_v_start + ' (it never needed the episode to end)'}, COL.grey, .26],
        [{zh:'真值：不存在', en:'the true value: there is not one'}, COL.orangeL, .26]
      ], .52);
    }
    F.push({shapes:caps(sh, {cap:k < 2
            ? {zh:'grid、TD(0)、回合上限 6 步', en:'grid, TD(0), a 6-step cap on the episode'}
            : {zh:'兩個方法都交回一個 float 陣列，沒有任何例外',
               en:'both methods return an array of floats and raise nothing'}}),
            line:k < 2 ? 4 : 0, view:VIEW,
            panels:k < 2
              ? [{lbl:'no cap', chips:[chip(F4(t0.rms), 'ok')]},
                 {lbl:'cap + bootstrap', chips:[chip(F4(tb.rms), 'ok')]},
                 {lbl:'cap as the end', chips:[chip(F4(tc.rms), k === 1 ? 'bad' : 'idle')]}]
              : [{lbl:'P(end) from start', chips:[chip(String(ENDLESS.p_end_from_the_start_square), 'bad')]},
                 {lbl:'MC', chips:[chip(String(ENDLESS.mc_v_start), 'bad')]},
                 {lbl:'TD', chips:[chip(String(ENDLESS.td_v_start), 'bad')]}],
            msg:k === 0
              ? {zh:'把回合砍到 6 步，' + Math.round(100 * tb.truncated_share) + '% 的回合會被切斷。**切斷之後還是 bootstrap**（因為那個回合還沒結束，剩下的報酬還在），誤差幾乎沒變：' + F4(tb.rms) + ' 對 ' + F4(t0.rms) + '。',
                 en:'Cap the episode at 6 steps and ' + Math.round(100 * tb.truncated_share) + '% of runs get cut off. **Bootstrap at the cut** - the run has not ended, so the rest of the return still exists - and almost nothing changes: ' + F4(tb.rms) + ' against ' + F4(t0.rms) + '.'}
              : (k === 1
                 ? {zh:'把切斷當成「結束了」，V(start) 從 ' + F4(tb.v_start) + ' 掉到 ' + F4(tc.v_start) + '，每次執行的平均誤差大 ' + (tc.rms / tb.rms).toFixed(1) + ' 倍。被丟掉的正是結尾那個 +1，所以**每一格都偏低**——而程式不會說任何話。這就是 Day 71 那兩個布林值的意義，只是這次住在更新式裡。',
                    en:'Treat the cut as the end and V(start) falls from ' + F4(tb.v_start) + ' to ' + F4(tc.v_start) + ', with ' + (tc.rms / tb.rms).toFixed(1) + 'x the per-run error. What is thrown away is the +1 at the end, so **every square comes out low** - and nothing in the code says a word. This is Day 71\'s two booleans again, living inside the update rule.'}
                 : {zh:'反過來的那一面：Monte Carlo **需要**回合結束才有目標，TD 不需要。把策略換成「全部往下」，從起點出發的回合永遠不結束（整張格子只剩 ' + ENDLESS.squares_that_can_still_end + ' 格還有機會從上面那排溜出去，隨機起點平均 ' + (100 * ENDLESS.p_end_from_a_random_start).toFixed(1) + '%）：Monte Carlo 只好平均被 ' + ENDLESS.step_cap + ' 步切斷的報酬（' + ENDLESS.mc_v_start + '），TD 則一路 bootstrap 往下掉（' + ENDLESS.td_v_start + '）。兩個都不報錯，而這一次連「正確答案」都不存在。',
                    en:'The other side of the same coin: Monte Carlo **needs** the episode to end before it has a target, and TD does not. Point every square "down" and an episode from the start square never ends (only ' + ENDLESS.squares_that_can_still_end + ' squares can still escape via the top row, ' + (100 * ENDLESS.p_end_from_a_random_start).toFixed(1) + '% of random starts): Monte Carlo averages returns cut off at ' + ENDLESS.step_cap + ' steps (' + ENDLESS.mc_v_start + ') while TD bootstraps steadily downwards (' + ENDLESS.td_v_start + '). Neither raises anything, and this time there is no correct answer to raise about.'})});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'Monte Carlo 與 TD learning：規則不給你的時候，價值怎麼估出來',
         en:'Monte Carlo and TD learning: estimating a value when nobody hands you the rules'},
  sub:{zh:'同一條更新式，差別只在目標放什麼：等整個回合，還是走一步就信自己',
       en:'one update rule; the only choice is whether to wait for the episode or trust your own guess after one step'},
  tabs:[
    {id:'episode', label:{zh:'一個回合兩個目標', en:'one episode, two targets'},
     stage:{zh:'同一串經驗，取出不同的東西當目標', en:'the same experience, two different targets'},
     view:VIEW, code:CODE_EP, build:epFrames,
     idea:{zh:'G 要等回合結束才知道；r + V(s\') 走一步就知道。兩個都在估同一個數字 ' + F4(EP.truth[0]) + '。',
           en:'G is not known until the episode ends; r + V(s\') is known after one step. Both are estimates of the same ' + F4(EP.truth[0]) + '.'},
     legend:[['#3fe0dd', {zh:'已經走過', en:'already walked'}],
             ['#ff9736', {zh:'現在這一步', en:'the current step'}]]},
    {id:'write', label:{zh:'寫進 V 的東西', en:'what lands in V'},
     stage:{zh:'同一批回合、同一個 alpha，不同的目標', en:'same episodes, same alpha, different targets'},
     view:VIEW, code:CODE_WRITE, build:writeFrames,
     variants:[{zh:'Monte Carlo', en:'Monte Carlo'}, {zh:'TD(0)', en:'TD(0)'}],
     idea:{zh:'Monte Carlo 第一個回合就把整條路推到位；TD 一次只讓價值往回滲一格。',
           en:'Monte Carlo moves the whole path on episode one; TD lets value seep back one square at a time.'},
     legend:[['#3fe0dd', {zh:'更新後的值', en:'the updated values'}],
             ['#8fa3ac', {zh:'更新前', en:'before the update'}]]},
    {id:'noise', label:{zh:'吵與偏', en:'noise and bias'},
     stage:{zh:'一次更新的雜訊，和 200 回合之後的誤差', en:'the noise in one update, and the error after 200 episodes'},
     view:VIEW, code:CODE_BV, build:bvFrames,
     idea:{zh:'MC 無偏但目標吵 ' + SPREAD.grid.std_ratio + ' 倍；TD 安靜但在 V 還沒對之前偏 ' + F4(BV[2].bias) + '。',
           en:'MC is unbiased with a ' + SPREAD.grid.std_ratio + 'x noisier target; TD is quiet but ' + F4(BV[2].bias) + ' off while V is still wrong.'},
     legend:[['#ff5c5c', {zh:'偏差', en:'bias'}], ['#8fa3ac', {zh:'散佈', en:'spread'}]]},
    {id:'step', label:{zh:'步長決定誰贏', en:'the step size'},
     stage:{zh:'同一張表，兩個世界', en:'the same table, two worlds'},
     view:VIEW, code:CODE_STEP, build:stepFrames,
     variants:[{zh:'grid（短回合）', en:'grid (short episodes)'},
               {zh:'walk（長回合）', en:'walk (long episodes)'}],
     idea:{zh:'1/n 是 Monte Carlo 的朋友、TD 的敵人——因為 TD 的目標會動。',
           en:'1/n is Monte Carlo\'s friend and TD\'s enemy, because TD\'s target moves.'},
     legend:[['#ff9736', {zh:'該欄最好的一格', en:'best cell in that column'}],
             ['#8fa3ac', {zh:'其他', en:'the rest'}]]},
    {id:'middle', label:{zh:'n 步與 λ', en:'n-step and lambda'},
     stage:{zh:'兩個極端中間的那一片', en:'the space between the two extremes'},
     view:VIEW, code:CODE_MID, build:midFrames,
     variants:[{zh:'n 步', en:'n-step'}, {zh:'TD(λ)', en:'TD(lambda)'}],
     idea:{zh:'小的 n 與中間的 λ 是一片高原（差距在 ±' + F4(NSTEP[1].sem) + ' 的標準誤內）；清楚的是兩個極端那一端比較差。',
           en:'Small n and middling lambda form a plateau (the gaps are inside a +/-' + F4(NSTEP[1].sem) + ' standard error); what is clear is that the far end is worse.'},
     legend:[['#ff9736', {zh:'最好的一根', en:'the best column'}],
             ['#ff5c5c', {zh:'有步長發散', en:'some step sizes diverged'}]]},
    {id:'batch', label:{zh:'同資料兩答案', en:'same data, two answers'},
     stage:{zh:'八個回合，重播到不動為止', en:'eight episodes, replayed until nothing moves'},
     view:VIEW, code:CODE_AB, build:abFrames,
     idea:{zh:'MC 配報酬（V(A)=' + F2(AB.mc.A) + '），TD 配轉移（V(A)=' + F2(AB.td.A) + '）。兩個都對，問題不同。',
           en:'MC fits the returns (V(A)=' + F2(AB.mc.A) + '), TD fits the transitions (V(A)=' + F2(AB.td.A) + '). Both are right, about different questions.'},
     legend:[['#ff5c5c', {zh:'batch Monte Carlo', en:'batch Monte Carlo'}],
             ['#3fe0dd', {zh:'batch TD(0)', en:'batch TD(0)'}]]},
    {id:'break', label:{zh:'安靜壞掉的兩種', en:'two quiet failures'},
     stage:{zh:'回合被切斷，以及回合不會結束', en:'episodes that get cut off, and episodes that never end'},
     view:VIEW, code:CODE_BREAK, build:breakFrames,
     idea:{zh:'把時間上限當結束＝每格偏低（rms ' + F4(TRUNC[2].rms) + ' 對 ' + F4(TRUNC[1].rms) + '，' + (TRUNC[2].rms / TRUNC[1].rms).toFixed(1) + ' 倍）；回合不結束＝Monte Carlo 沒有目標可用。',
           en:'A time limit read as an ending drags every square down (' + (TRUNC[2].rms / TRUNC[1].rms).toFixed(1) + 'x the error, ' + F4(TRUNC[2].rms) + ' against ' + F4(TRUNC[1].rms) + '); an episode that never ends leaves Monte Carlo with no target at all.'},
     legend:[['#3fe0dd', {zh:'處理正確', en:'handled correctly'}],
             ['#ff5c5c', {zh:'安靜地錯', en:'quietly wrong'}]]}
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
