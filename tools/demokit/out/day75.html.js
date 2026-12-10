// DAY: 75
// TITLE_ZH: Q-learning 與 SARSA：學會怎麼行動，而不只是打分數
// TITLE_EN: Q-learning and SARSA: learning to act, not just to score
// SUB_ZH: 同一條更新式，差別只在「下一步相信哪個動作」：SARSA 用真的要走的那一步（on-policy，把探索的代價算進去），Q-learning 用最好的那一步（off-policy，替那個它沒在走的貪婪策略估值）。懸崖世界上兩者給出兩條不同的路：Q-learning 學到 13 步的最短路但邊學邊掉下去（每回合 −49.27），SARSA 走 17 步的安全路但邊學邊拿 −25.95。這一天還量了：把探索關掉等於換一個策略（SARSA 的貪婪版本有 8/30 次卡在原地走不到終點）、以及 max 會相信雜訊（double Q-learning 修的就是這個）。
// SUB_EN: One update rule, and the only question is which next action it believes in: SARSA uses the action actually taken (on-policy, so the cost of exploring is priced in), Q-learning uses the best one available (off-policy, pricing a greedy policy it is not following). On the cliff they produce two different routes: Q-learning learns the 13-step path along the edge while collecting -49.27 per episode on the way, SARSA walks the 17-step safe route while collecting -25.95. Also measured: switching the exploration off is a change of policy (the greedy readout of SARSA's table gets stuck in 8 of 30 runs), and a max over noisy estimates believes the noise - which is what double Q-learning fixes.
// FOLDER: day%2075%20-%20q-learning%20and%20sarsa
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
const F4 = x => Number(x).toFixed(4);
const F2 = x => Number(x).toFixed(2);
const F1 = x => Number(x).toFixed(1);
const PCT = x => Math.round(100 * x) + '%';
const ROWS = 4;
const COLS = 12;
const CLIFF = [37, 38, 39, 40, 41, 42, 43, 44, 45, 46];
const GOAL = 47;
const START = 36;
const POL = {"q": [1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 2, 2, 1, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], "sarsa": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 0, 2, 0, 1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]};
const PATH = {"q": [36, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 47], "sarsa": [36, 24, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 22, 23, 35, 47]};
const CLIFF_STUDY = [{"rule": "sarsa", "online return while learning": -25.95, "greedy runs that reach the goal": "22 of 30", "their return": -17.0, "their steps": 17.0}, {"rule": "q", "online return while learning": -49.27, "greedy runs that reach the goal": "30 of 30", "their return": -13.0, "their steps": 13.0}, {"rule": "expected", "online return while learning": -20.9, "greedy runs that reach the goal": "30 of 30", "their return": -15.0, "their steps": 15.0}];
const EPS = [{"eps": 0.5, "sarsa online": -159.2, "sarsa greedy reaches": "1/12", "sarsa greedy steps": 17.0, "q online": -672.2, "q greedy reaches": "12/12", "q greedy steps": 13.0}, {"eps": 0.2, "sarsa online": -39.6, "sarsa greedy reaches": "10/12", "sarsa greedy steps": 17.0, "q online": -97.1, "q greedy reaches": "12/12", "q greedy steps": 13.0}, {"eps": 0.1, "sarsa online": -25.9, "sarsa greedy reaches": "12/12", "sarsa greedy steps": 17.2, "q online": -52.4, "q greedy reaches": "12/12", "q greedy steps": 13.0}, {"eps": 0.05, "sarsa online": -20.3, "sarsa greedy reaches": "12/12", "sarsa greedy steps": 17.0, "q online": -30.7, "q greedy reaches": "12/12", "q greedy steps": 13.0}, {"eps": 0.0, "sarsa online": -13.0, "sarsa greedy reaches": "12/12", "sarsa greedy steps": 13.0, "q online": -13.0, "q greedy reaches": "12/12", "q greedy steps": 13.0}];
const DEPLOY = [{"rule": "sarsa", "deployed with eps": 0.0, "runs that reach the goal": "22 of 30", "steps when they do": 17.0}, {"rule": "sarsa", "deployed with eps": 0.05, "runs that reach the goal": "30 of 30", "steps when they do": 38.2}, {"rule": "sarsa", "deployed with eps": 0.1, "runs that reach the goal": "30 of 30", "steps when they do": 30.6}, {"rule": "q", "deployed with eps": 0.0, "runs that reach the goal": "30 of 30", "steps when they do": 13.0}, {"rule": "q", "deployed with eps": 0.05, "runs that reach the goal": "30 of 30", "steps when they do": 14.2}, {"rule": "q", "deployed with eps": 0.1, "runs that reach the goal": "30 of 30", "steps when they do": 15.4}];
const STUCK = {"runs": 30, "failures": 8, "all_self_loops": true, "stuck_squares": [[0, 4], [0, 1], [0, 1], [0, 11], [0, 1], [0, 4], [1, 0], [0, 2]], "example": {"seed": 101, "stuck": [0, 4], "policy": [">>>>^>vv>>>v", "^^^>>^>>>>>v", "^^<^^^^^>^^v", "^^^^^^^^^^^^"], "q_row": [-19.337, -19.541, -19.655, -21.807]}};
const COVER = [{"eps": 0.0, "Q starts at": 0.0, "reachable pairs tried": "148 of 148", "greedy return": -13.0}, {"eps": 0.0, "Q starts at": -20.0, "reachable pairs tried": "145 of 148", "greedy return": -13.9}, {"eps": 0.0, "Q starts at": -200.0, "reachable pairs tried": "145 of 148", "greedy return": -14.4}, {"eps": 0.1, "Q starts at": 0.0, "reachable pairs tried": "148 of 148", "greedy return": -13.0}, {"eps": 0.1, "Q starts at": -20.0, "reachable pairs tried": "148 of 148", "greedy return": -13.5}, {"eps": 0.1, "Q starts at": -200.0, "reachable pairs tried": "148 of 148", "greedy return": -13.6}];
const BIAS = [{"learner": "Q-learning", "Q(A, left) at the end": -0.0302, "true value": -0.1, "left@10": 0.905, "left@50": 0.835, "left@100": 0.4, "left@300": 0.13}, {"learner": "double Q-learning", "Q(A, left) at the end": -0.0392, "true value": -0.1, "left@10": 0.455, "left@50": 0.155, "left@100": 0.095, "left@300": 0.07}, {"learner": "eps-greedy floor", "Q(A, left) at the end": null, "true value": null, "left@10": 0.05, "left@50": 0.05, "left@100": 0.05, "left@300": 0.05}];
const BIAS_CURVES = {"Q-learning": [[1, 0.515], [6, 0.715], [11, 0.875], [16, 0.94], [21, 0.945], [26, 0.935], [31, 0.945], [36, 0.895], [41, 0.9], [46, 0.825], [51, 0.815], [56, 0.765], [61, 0.725], [66, 0.705], [71, 0.645], [76, 0.585], [81, 0.56], [86, 0.51], [91, 0.49], [96, 0.425], [101, 0.38], [106, 0.36], [111, 0.365], [116, 0.355], [121, 0.305], [126, 0.275], [131, 0.28], [136, 0.29], [141, 0.285], [146, 0.23], [151, 0.245], [156, 0.235], [161, 0.22], [166, 0.2], [171, 0.205], [176, 0.16], [181, 0.18], [186, 0.145], [191, 0.135], [196, 0.115], [201, 0.155], [206, 0.14], [211, 0.11], [216, 0.105], [221, 0.115], [226, 0.09], [231, 0.09], [236, 0.095], [241, 0.05], [246, 0.095], [251, 0.085], [256, 0.115], [261, 0.065], [266, 0.1], [271, 0.125], [276, 0.135], [281, 0.125], [286, 0.12], [291, 0.16], [296, 0.145]], "double Q-learning": [[1, 0.515], [6, 0.5], [11, 0.46], [16, 0.41], [21, 0.29], [26, 0.27], [31, 0.28], [36, 0.19], [41, 0.185], [46, 0.15], [51, 0.14], [56, 0.105], [61, 0.085], [66, 0.115], [71, 0.105], [76, 0.125], [81, 0.105], [86, 0.09], [91, 0.105], [96, 0.11], [101, 0.11], [106, 0.08], [111, 0.12], [116, 0.115], [121, 0.08], [126, 0.065], [131, 0.075], [136, 0.045], [141, 0.065], [146, 0.06], [151, 0.06], [156, 0.065], [161, 0.055], [166, 0.065], [171, 0.07], [176, 0.04], [181, 0.05], [186, 0.125], [191, 0.065], [196, 0.075], [201, 0.08], [206, 0.07], [211, 0.07], [216, 0.04], [221, 0.06], [226, 0.07], [231, 0.07], [236, 0.045], [241, 0.05], [246, 0.07], [251, 0.075], [256, 0.075], [261, 0.08], [266, 0.09], [271, 0.08], [276, 0.095], [281, 0.07], [286, 0.08], [291, 0.055], [296, 0.08]]};
const CURVES = {"sarsa": [[10, -323.84], [15, -97.16], [20, -78.54], [25, -67.06], [30, -56.13], [35, -45.85], [40, -43.6], [45, -39.23], [50, -39.5], [55, -39.81], [60, -34.4], [65, -33.58], [70, -33.51], [75, -29.87], [80, -30.64], [85, -28.82], [90, -30.27], [95, -32.72], [100, -28.74], [105, -29.39], [110, -30.05], [115, -29.96], [120, -29.36], [125, -31.73], [130, -31.34], [135, -29.81], [140, -29.77], [145, -31.4], [150, -32.79], [155, -29.82], [160, -27.98], [165, -29.27], [170, -33.18], [175, -35.28], [180, -36.22], [185, -36.08], [190, -36.14], [195, -34.64], [200, -30.87], [205, -28.0], [210, -26.76], [215, -27.86], [220, -27.16], [225, -25.76], [230, -26.63], [235, -27.32], [240, -29.0], [245, -26.92], [250, -25.65], [255, -27.4], [260, -27.06], [265, -27.25], [270, -25.13], [275, -25.93], [280, -28.04], [285, -25.91], [290, -24.61], [295, -24.91], [300, -24.73], [305, -24.75], [310, -24.68], [315, -25.18], [320, -25.87], [325, -26.28], [330, -29.03], [335, -28.23], [340, -25.87], [345, -30.41], [350, -29.54], [355, -23.61], [360, -24.32], [365, -28.89], [370, -29.78], [375, -27.4], [380, -28.39], [385, -28.73], [390, -28.04], [395, -26.02], [400, -25.44], [405, -26.42], [410, -26.21], [415, -25.89], [420, -24.48], [425, -27.12], [430, -31.41], [435, -30.37], [440, -25.28], [445, -24.2], [450, -25.83], [455, -27.31], [460, -28.49], [465, -27.02], [470, -24.05], [475, -22.92], [480, -26.14], [485, -27.09], [490, -23.75], [495, -23.3], [500, -23.88]], "q": [[10, -328.56], [15, -115.02], [20, -87.99], [25, -73.56], [30, -65.75], [35, -57.42], [40, -53.44], [45, -54.22], [50, -47.27], [55, -46.31], [60, -51.97], [65, -50.33], [70, -47.31], [75, -52.17], [80, -52.18], [85, -50.85], [90, -52.44], [95, -46.77], [100, -48.54], [105, -48.46], [110, -50.3], [115, -50.91], [120, -52.89], [125, -53.05], [130, -50.74], [135, -51.88], [140, -45.92], [145, -41.98], [150, -43.08], [155, -43.0], [160, -38.88], [165, -41.27], [170, -55.09], [175, -59.3], [180, -53.86], [185, -51.23], [190, -52.46], [195, -50.8], [200, -51.69], [205, -52.79], [210, -50.17], [215, -44.09], [220, -43.31], [225, -48.46], [230, -48.13], [235, -52.14], [240, -52.69], [245, -50.86], [250, -47.7], [255, -42.97], [260, -44.84], [265, -43.38], [270, -42.26], [275, -52.26], [280, -54.31], [285, -51.76], [290, -49.05], [295, -44.72], [300, -49.42], [305, -55.07], [310, -54.74], [315, -50.08], [320, -52.59], [325, -54.35], [330, -48.22], [335, -47.91], [340, -51.2], [345, -52.28], [350, -50.59], [355, -53.04], [360, -56.88], [365, -53.33], [370, -49.59], [375, -45.92], [380, -45.0], [385, -50.43], [390, -56.58], [395, -56.5], [400, -53.5], [405, -45.23], [410, -44.28], [415, -49.71], [420, -47.97], [425, -44.36], [430, -46.94], [435, -45.25], [440, -42.67], [445, -53.94], [450, -56.27], [455, -51.87], [460, -51.87], [465, -51.2], [470, -48.11], [475, -50.4], [480, -49.31], [485, -53.85], [490, -55.06], [495, -49.21], [500, -50.19]]};
const GRID = [{"episodes": 100, "constant 0.10: policy": "67%", "constant 0.10: worst V error": 0.614, "1 / n^0.7: policy": "76%", "1 / n^0.7: worst V error": 0.54}, {"episodes": 500, "constant 0.10: policy": "71%", "constant 0.10: worst V error": 0.328, "1 / n^0.7: policy": "81%", "1 / n^0.7: worst V error": 0.383}, {"episodes": 2000, "constant 0.10: policy": "88%", "constant 0.10: worst V error": 0.177, "1 / n^0.7: policy": "88%", "1 / n^0.7: worst V error": 0.245}, {"episodes": 10000, "constant 0.10: policy": "97%", "constant 0.10: worst V error": 0.123, "1 / n^0.7: policy": "97%", "1 / n^0.7: worst V error": 0.102}];
const GRID_V_START = 0.7453;
const REACHABLE = [148, 37];
const EQ = {"episodes": 400, "runs": 5, "largest_difference_at_eps_0": 0.0, "largest_difference_at_eps_0.1": 61.0746};
const ANAMES = ["up", "right", "down", "left"];
const ARROWS = ["^", ">", "v", "<"];

const CELL = .60, GX = .55, GY = 1.95;
const isCliff = s => CLIFF.indexOf(s) >= 0;

function cliffShapes(sh, x0, y0, pol, path, o){
  o = o || {};
  const walked = {};
  (path || []).forEach(s => { walked[s] = 1; });
  for (let r = 0; r < ROWS; r++)
    for (let c = 0; c < COLS; c++){
      const s = r * COLS + c, x = x0 + c * CELL, y = y0 + r * CELL;
      if (isCliff(s)){ sh.push(S.r(x, y, CELL, CELL, 'bad', null)); continue; }
      if (s === GOAL){
        sh.push(S.r(x, y, CELL, CELL, 'ok', null));
        sh.push(fitT(x + CELL / 2, y + CELL / 2 + .09, 'G', {c:COL.tealL, fs:.26}));
        continue;
      }
      const hot = o.mark === s;
      sh.push(S.r(x, y, CELL, CELL, hot ? 'hot' : (walked[s] ? 'ok' : 'ghost'), null));
      if (pol)
        sh.push(fitT(x + CELL / 2, y + CELL / 2 + .09, ARROWS[pol[s]],
                     {c:hot ? COL.orangeL : (walked[s] ? COL.tealL : COL.grey), fs:.26}));
    }
  return sh;
}

/* ================================================= tab 1: the two routes */
const CODE_RULES = [
  "# the only line the three algorithms disagree about",
  "if rule == 'sarsa':",
  "    return r + gamma * q[s2, a2]            # the action actually taken",
  "if rule == 'q':",
  "    return r + gamma * q[s2].max()          # the best action available",
  "if rule == 'expected':",
  "    return r + gamma * (policy_probs(q, s2, eps, n) @ q[s2])"
];
function routeFrames(){
  const F = new Frames();
  const rows = {};
  CLIFF_STUDY.forEach(r => { rows[r.rule] = r; });
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'同一個世界，兩種「好路線」', en:'the same world, two ideas of a good route'},
                 {c:COL.tealL, fs:.30}));
    const which = k === 0 ? null : (k === 1 ? 'q' : 'sarsa');
    cliffShapes(sh, GX, GY, which ? POL[which] : null, which ? PATH[which] : null);
    if (which){
      const r = rows[which];
      side(sh, GX, GY + ROWS * CELL + .55, [
        [{zh:(which === 'q' ? 'Q-learning' : 'SARSA') + '：貪婪路線 ' + r['their steps'] + ' 步',
          en:(which === 'q' ? 'Q-learning' : 'SARSA') + ': the greedy route is ' + r['their steps'] + ' steps'},
         which === 'q' ? COL.tealL : COL.purpleL, .29],
        [{zh:'學習途中每回合拿 ' + r['online return while learning'],
          en:'while learning it collects ' + r['online return while learning'] + ' per episode'}, COL.grey, .26],
        [{zh:'貪婪版本有 ' + r['greedy runs that reach the goal'].replace(' of ', '/') + ' 次走得到終點',
          en:'the greedy readout reaches the goal in ' + r['greedy runs that reach the goal'] + ' runs'}, COL.grey, .26]
      ], .46);
    }
    F.push({shapes:caps(sh, {cap:{zh:'紅色＝懸崖（−100 並送回起點）；亮起來的格子＝貪婪走法經過的路',
                                  en:'red = the cliff (-100 and back to the start); lit squares = the route a greedy run takes'}}),
            line:k === 2 ? 2 : (k === 1 ? 4 : 0), view:VIEW,
            panels:[{lbl:'cliff squares', chips:[chip(String(CLIFF.length), 'bad')]},
                    {lbl:'step cost', chips:[chip('-1', 'idle')]},
                    {lbl:'eps', chips:[chip('0.1', 'hot')]}],
            msg:k === 0
              ? {zh:'4x12 的格子：左下出發、右下是終點，中間 ' + CLIFF.length + ' 格是懸崖，踩到扣 100 並送回起點，其他每一步扣 1。所以**最短的路就貼著懸崖走**。兩個演算法看到的經驗一模一樣，差別只有更新式裡「下一步相信哪個動作」。',
                 en:'A 4x12 grid: start bottom-left, goal bottom-right, and the ' + CLIFF.length + ' squares between them cost 100 and send you back to the start. Every other step costs 1, so **the shortest route hugs the cliff**. Both algorithms see exactly the same experience; they differ only in which next action their update believes in.'}
              : (k === 1
                 ? {zh:'Q-learning 的目標是 **max**，也就是「如果我之後都走最好的那一步」。它因此學到貼著邊走的 ' + rows.q['their steps'] + ' 步最短路——但它自己在學的時候還是 eps-greedy，所以會掉下去：每回合 ' + rows.q['online return while learning'] + '。',
                    en:'Q-learning\'s target is the **max**: "assuming I take the best action from here on". So it learns the ' + rows.q['their steps'] + '-step path along the edge - while, as it learns, it is still eps-greedy and keeps falling in: ' + rows.q['online return while learning'] + ' per episode.'}
                 : {zh:'SARSA 的目標是**真的要走的那一步**，而那一步有 eps 的機率是亂走的。貼著懸崖時「亂走一步」的期望代價很高，所以它把路往上挪：' + rows.sarsa['their steps'] + ' 步，但學習途中只拿 ' + rows.sarsa['online return while learning'] + '（比 Q-learning 好 ' + F1(rows.q['online return while learning'] / rows.sarsa['online return while learning']) + ' 倍）。**它不是膽小，是它算進去的那個策略真的比較貴。**',
                    en:'SARSA\'s target is **the action actually taken next**, and that action is random with probability eps. Next to the cliff a random step is expensive, so SARSA moves the route up: ' + rows.sarsa['their steps'] + ' steps, but only ' + rows.sarsa['online return while learning'] + ' per episode while learning (' + F1(rows.q['online return while learning'] / rows.sarsa['online return while learning']) + 'x better than Q-learning). **It is not being timid - the policy it is pricing really is more expensive.**'})});
  });
  return F.list;
}

/* ================================================= tab 2: online vs after */
const CODE_ONLINE = [
  'total, steps = world.episode(q, rng, eps, alpha, rule)   # learning, eps on',
  '...',
  'ev = evaluate(world, q, episodes=5, eps=0.0)             # no learning, eps off',
  '# two different questions, and the answer swaps between them'
];
function onlineFrames(){
  const F = new Frames();
  const rows = CLIFF_STUDY;
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, k === 0
                 ? {zh:'學習途中收到的報酬', en:'what it collects while it is learning'}
                 : {zh:'學完之後那張表值多少', en:'what the table is worth once learning stops'},
                 {c:COL.tealL, fs:.30}));
    const vals = rows.map(r => k === 0 ? -r['online return while learning'] : r['their steps']);
    const top = Math.max.apply(null, vals);
    rows.forEach((r, i) => {
      const y = 1.70 + i * 1.05;
      const name = r.rule === 'q' ? 'Q-learning' : (r.rule === 'sarsa' ? 'SARSA' : 'expected SARSA');
      sh.push(fitT(3.35, y + .30, name, {anchor:'end', c:COL.tealL, fs:.26}));
      const w = Math.max(.12, 3.6 * vals[i] / top);
      const good = k === 0 ? (vals[i] === Math.min.apply(null, vals))
                           : (vals[i] === Math.min.apply(null, vals));
      sh.push(S.r(3.50, y, w, .56, good ? 'ok' : 'idle', null));
      sh.push(fitT(3.50 + w + .14, y + .30,
                   k === 0 ? String(r['online return while learning'])
                           : r['their steps'] + ' steps',
                   {anchor:'start', c:good ? COL.tealL : COL.grey, fs:.25}));
      if (k === 1)
        sh.push(fitT(9.55, y + .30, r['greedy runs that reach the goal'],
                     {anchor:'end', c:r['greedy runs that reach the goal'].indexOf('30 of 30') === 0 ? COL.grey : COL.red, fs:.23}));
    });
    if (k === 1)
      sh.push(fitT(9.55, 1.42, {zh:'貪婪版本走得到終點的次數', en:'runs whose greedy readout finishes'},
                   {anchor:'end', c:COL.grey, fs:.22}));
    F.push({shapes:caps(sh, {cap:{zh:'懸崖、500 回合、alpha 0.5、eps 0.1，30 次執行的平均',
                                  en:'cliff, 500 episodes, alpha 0.5, eps 0.1, mean of 30 runs'}}),
            line:k === 0 ? 0 : 2, view:VIEW,
            panels:[{lbl:'best online', chips:[chip(String(Math.max.apply(null, rows.map(r => r['online return while learning']))), 'ok')]},
                    {lbl:'best greedy', chips:[chip(Math.min.apply(null, rows.map(r => r['their steps'])) + ' steps', 'ok')]}],
            msg:k === 0
              ? {zh:'邊學邊收：SARSA ' + rows[0]['online return while learning'] + '、expected SARSA ' + rows[2]['online return while learning'] + '、Q-learning ' + rows[1]['online return while learning'] + '。**在學習期間，最安全的那個最划算**——因為這段期間的行為裡一定有 eps 的亂走。',
                 en:'Collected while learning: SARSA ' + rows[0]['online return while learning'] + ', expected SARSA ' + rows[2]['online return while learning'] + ', Q-learning ' + rows[1]['online return while learning'] + '. **While you are learning, the cautious one pays best** - because that stretch of behaviour always contains eps worth of random steps.'}
              : {zh:'學完之後反過來：Q-learning 的表交出 ' + rows[1]['their steps'] + ' 步的最短路，SARSA 是 ' + rows[0]['their steps'] + ' 步，而且 SARSA 的貪婪版本只有 ' + rows[0]['greedy runs that reach the goal'].replace(' of ', '/') + ' 次走得到終點。**兩個問題不一樣：「我邊學邊賺多少」跟「我學完之後那張表值多少」。**',
                 en:'Once learning stops it swaps: Q-learning\'s table gives the ' + rows[1]['their steps'] + '-step path, SARSA\'s gives ' + rows[0]['their steps'] + ' - and SARSA\'s greedy readout only reaches the goal in ' + rows[0]['greedy runs that reach the goal'] + ' runs. **Two different questions: what you earn while learning, and what the table is worth afterwards.**'}});
  });
  return F.list;
}

/* ================================================= tab 3: eps */
const CODE_EPS = [
  'p = np.full(n_actions, eps / n_actions)',
  'best = np.flatnonzero(row == row.max())',
  'p[best] += (1.0 - eps) / len(best)        # eps-greedy as a distribution',
  '...',
  "return r + gamma * (policy_probs(q, s2, eps, n) @ q[s2])   # expected SARSA"
];
function epsFrames(){
  const F = new Frames();
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'把探索轉小，兩邊會發生什麼事',
                            en:'turn the exploration down and see what each converges to'},
                 {c:COL.tealL, fs:.29}));
    sh.push(fitT(2.05, 1.34, 'eps', {anchor:'end', c:COL.grey, fs:.24}));
    sh.push(fitT(4.30, 1.34, {zh:'SARSA 學習中', en:'SARSA online'}, {anchor:'end', c:COL.grey, fs:.23}));
    sh.push(fitT(6.30, 1.34, {zh:'貪婪走得到', en:'greedy finishes'}, {anchor:'end', c:COL.grey, fs:.23}));
    sh.push(fitT(7.95, 1.34, {zh:'Q 學習中', en:'Q online'}, {anchor:'end', c:COL.grey, fs:.23}));
    sh.push(fitT(9.55, 1.34, {zh:'Q 貪婪步數', en:'Q greedy steps'}, {anchor:'end', c:COL.grey, fs:.23}));
    EPS.forEach((r, i) => {
      const y = 1.62 + i * .68;
      sh.push(fitT(2.05, y + .22, F2(r.eps), {anchor:'end', c:COL.orangeL, fs:.25}));
      sh.push(fitT(4.30, y + .22, F1(r['sarsa online']), {anchor:'end', c:COL.tealL, fs:.25}));
      const ok = r['sarsa greedy reaches'].split('/')[0] === r['sarsa greedy reaches'].split('/')[1];
      sh.push(fitT(6.30, y + .22, r['sarsa greedy reaches'] + (k === 1 ? ' @ ' + r['sarsa greedy steps'] : ''),
                   {anchor:'end', c:ok ? COL.grey : COL.red, fs:.25}));
      sh.push(fitT(7.95, y + .22, F1(r['q online']), {anchor:'end', c:COL.purpleL, fs:.25}));
      sh.push(fitT(9.55, y + .22, String(r['q greedy steps']),
                   {anchor:'end', c:COL.grey, fs:.25}));
    });
    F.push({shapes:caps(sh, {cap:{zh:'懸崖、500 回合、12 次執行；貪婪欄只平均「走得到終點」的那幾次',
                                  en:'cliff, 500 episodes, 12 runs; the greedy columns only average the runs that finish'}}),
            line:k === 0 ? 2 : 4, view:VIEW,
            panels:[{lbl:'eps 0.5', chips:[chip(EPS[0]['sarsa greedy reaches'], 'bad')]},
                    {lbl:'eps 0', chips:[chip(EPS[EPS.length - 1]['sarsa greedy steps'] + ' steps', 'ok')]}],
            msg:k === 0
              ? {zh:'**Q-learning 的貪婪策略在每一個 eps 都是 ' + EPS[0]['q greedy steps'] + ' 步**——這就是 off-policy 的意思：它估的是那個它沒在走的貪婪策略，所以怎麼走都不影響答案。SARSA 估的是它正在走的那個，所以 eps 一變答案就變。',
                 en:'**Q-learning\'s greedy policy is the ' + EPS[0]['q greedy steps'] + '-step path at every eps** - that is what off-policy means: it prices the greedy policy it is not following, so how it behaves does not change the answer. SARSA prices whatever it is running, so its answer moves with eps.'}
              : {zh:'eps 越小，SARSA 的答案就越靠近 Q-learning，到 eps=0 時兩邊都是 ' + EPS[EPS.length - 1]['sarsa greedy steps'] + ' 步。反過來，eps=0.5 時 SARSA 的貪婪版本只有 ' + EPS[0]['sarsa greedy reaches'] + ' 次走得到終點——那張表是替一個半數時間在亂走的策略估的。',
                 en:'The smaller eps gets, the closer SARSA\'s answer moves to Q-learning\'s, and at eps=0 both are ' + EPS[EPS.length - 1]['sarsa greedy steps'] + ' steps. In the other direction, at eps=0.5 SARSA\'s greedy readout finishes in only ' + EPS[0]['sarsa greedy reaches'] + ' runs - that table was priced for a policy that is random half the time.'}});
  });
  return F.list;
}

/* ================================================= tab 4: deploy */
const CODE_DEPLOY = [
  'q, _ = train(world, rule, 500, alpha=0.5, eps=0.1)   # learned with eps = 0.1',
  'ev = evaluate(world, q, eps=0.0)                     # deployed with eps = 0',
  '...',
  'path = path_of(world, q)        # walk the greedy policy until a square repeats',
  'stuck = the square it never leaves'
];
function deployFrames(){
  const F = new Frames();
  const ex = STUCK.example;
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'把探索關掉＝換了一個策略', en:'turning the exploration off is a change of policy'},
                 {c:COL.tealL, fs:.29}));
    if (k < 2){
      const rows = DEPLOY.filter(r => k === 0 ? r.rule === 'sarsa' : true);
      rows.forEach((r, i) => {
        const y = 1.60 + i * (k === 0 ? 1.00 : .62);
        const n = parseInt(r['runs that reach the goal'].split(' of ')[0], 10);
        const tot = parseInt(r['runs that reach the goal'].split(' of ')[1], 10);
        const ok = n === tot;
        sh.push(fitT(3.30, y + .22, (r.rule === 'q' ? 'Q-learning' : 'SARSA') +
                     '  eps ' + F2(r['deployed with eps']),
                     {anchor:'end', c:ok ? COL.tealL : COL.red, fs:.25}));
        const w = Math.max(.10, 2.6 * n / tot);
        sh.push(S.r(3.45, y, w, .46, ok ? 'ok' : 'bad', null));
        sh.push(fitT(3.45 + w + .14, y + .22, r['runs that reach the goal'],
                     {anchor:'start', c:ok ? COL.tealL : COL.red, fs:.24}));
        sh.push(fitT(9.55, y + .22, F1(r['steps when they do']) + ' steps',
                     {anchor:'end', c:COL.grey, fs:.24}));
      });
    } else {
      cliffShapes(sh, GX + 1.55, GY - .35, POL.sarsa, null,
                  {mark:ex.stuck[0] * COLS + ex.stuck[1]});
      side(sh, 1.30, GY + ROWS * CELL + .35, [
        [{zh:'seed ' + ex.seed + '：貪婪走法卡在 (' + ex.stuck + ')',
          en:'seed ' + ex.seed + ': the greedy walk stops at (' + ex.stuck + ')'}, COL.orangeL, .28],
        [{zh:'那一格的 Q：' + ex.q_row.join(', ') + '（' + ANAMES.join('／') + '）',
          en:'its Q row: ' + ex.q_row.join(', ') + '  (' + ANAMES.join(', ') + ')'}, COL.grey, .25],
        [{zh:STUCK.failures + '/' + STUCK.runs + ' 次失敗，每一次都是卡在「往外撞邊界」的同一格',
          en:'all ' + STUCK.failures + ' of ' + STUCK.runs + ' failures stop on one square whose best action walks into the edge'}, COL.grey, .25]
      ], .46);
    }
    F.push({shapes:caps(sh, {cap:{zh:'用 eps = 0.1 學，然後用別的 eps 上線',
                                  en:'trained with eps = 0.1, then deployed with a different eps'}}),
            line:k === 2 ? 3 : 1, view:VIEW,
            panels:[{lbl:'sarsa @ eps 0', chips:[chip(DEPLOY[0]['runs that reach the goal'], 'bad')]},
                    {lbl:'sarsa @ eps 0.1', chips:[chip(DEPLOY[2]['runs that reach the goal'], 'ok')]},
                    {lbl:'q @ eps 0', chips:[chip(DEPLOY[3]['runs that reach the goal'], 'ok')]}],
            msg:k === 0
              ? {zh:'同一張 SARSA 的表，只是上線時把 eps 改掉：eps=0 時只有 ' + DEPLOY[0]['runs that reach the goal'] + ' 次走得到終點，而 eps=0.05 與 eps=0.1 都是 ' + DEPLOY[1]['runs that reach the goal'] + '。**把探索拿掉，反而有 ' + (parseInt(DEPLOY[0]['runs that reach the goal'].split(' of ')[1], 10) - parseInt(DEPLOY[0]['runs that reach the goal'].split(' of ')[0], 10)) + ' 次根本走不到終點**（代價是走得慢：' + F1(DEPLOY[2]['steps when they do']) + ' 步對 ' + F1(DEPLOY[0]['steps when they do']) + ' 步）。',
                 en:'The same SARSA table, with only the deployment eps changed: at eps=0 the goal is reached in ' + DEPLOY[0]['runs that reach the goal'] + ' runs, while at eps=0.05 and eps=0.1 it is ' + DEPLOY[1]['runs that reach the goal'] + '. **Removing the exploration leaves ' + (parseInt(DEPLOY[0]['runs that reach the goal'].split(' of ')[1], 10) - parseInt(DEPLOY[0]['runs that reach the goal'].split(' of ')[0], 10)) + ' runs that never finish at all** - the price of keeping it is a slower route (' + F1(DEPLOY[2]['steps when they do']) + ' steps against ' + F1(DEPLOY[0]['steps when they do']) + ').'}
              : (k === 1
                 ? {zh:'Q-learning 沒有這個問題：它從頭到尾估的就是貪婪策略，所以 ' + DEPLOY[3]['runs that reach the goal'] + ' 次都走得到，而且 eps 越大反而越慢（' + F1(DEPLOY[3]['steps when they do']) + ' → ' + F1(DEPLOY[5]['steps when they do']) + ' 步）。**它學的那個策略，正好就是你要上線的那個。**',
                    en:'Q-learning does not have this problem: the policy it priced *is* the greedy one, so all ' + DEPLOY[3]['runs that reach the goal'] + ' runs finish, and adding exploration at deployment only slows it down (' + F1(DEPLOY[3]['steps when they do']) + ' to ' + F1(DEPLOY[5]['steps when they do']) + ' steps). **The policy it learned is the policy you ship.**'}
                 : {zh:'卡在哪裡？把每一次失敗的貪婪策略走到有格子重複為止：**' + STUCK.failures + ' 次全部都是停在同一種格子上——那一格的最佳動作是往外撞邊界，撞完還在原地**。eps 開著的時候這沒事（亂走一步就出來了），關掉就是死路。SARSA 從來沒有評估過「貪婪版本」這個策略。',
                    en:'Stuck where? Walk each failing greedy policy until a square repeats: **all ' + STUCK.failures + ' of them stop on the same kind of square - one whose best action walks into the edge of the grid and leaves it where it was**. With eps on this is harmless (one random step pops it out); with eps off it is a dead end. SARSA never evaluated the greedy policy at all.'})});
  });
  return F.list;
}

/* ================================================= tab 5: maximisation bias */
const CODE_BIAS = [
  '# one table picks the action, the other says what it is worth',
  'if rng.random() < 0.5:',
  '    nxt = 0.0 if done else q2[s2, int(q1[s2].argmax())]',
  '    q1[s, a] += alpha * (r + gamma * nxt - q1[s, a])',
  'else:',
  '    nxt = 0.0 if done else q1[s2, int(q2[s2].argmax())]',
  '    q2[s, a] += alpha * (r + gamma * nxt - q2[s, a])'
];
function biasFrames(){
  const F = new Frames();
  const floor = BIAS[2]['left@300'];
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一堆有雜訊的估計取 max，會相信雜訊',
                            en:'a max over noisy estimates believes the noise'},
                 {c:COL.tealL, fs:.29}));
    if (k === 0){
      sh.push(S.r(1.10, 2.30, 1.30, .80, 'hot', null));
      sh.push(fitT(1.75, 2.78, 'A', {c:COL.orangeL, fs:.32}));
      sh.push(S.e(2.45, 2.70, 4.05, 2.70, {s:'idle', arrow:true, w:.05}));
      sh.push(fitT(3.25, 2.42, {zh:'左', en:'left'}, {c:COL.grey, fs:.24}));
      sh.push(S.r(4.10, 2.30, 1.30, .80, 'ghost', null));
      sh.push(fitT(4.75, 2.78, 'B', {c:COL.tealL, fs:.32}));
      sh.push(S.e(2.45, 3.45, 4.05, 4.15, {s:'ok', arrow:true, w:.05}));
      sh.push(fitT(3.25, 3.60, {zh:'右：直接結束，拿 0', en:'right: ends the episode with 0'},
                   {c:COL.tealL, fs:.24}));
      sh.push(S.e(5.45, 2.70, 7.05, 2.70, {s:'idle', arrow:true, w:.05}));
      sh.push(fitT(7.15, 2.62, {zh:'10 個動作',
                                en:'10 actions, each one'},
                   {anchor:'start', c:COL.grey, fs:.24}));
      sh.push(fitT(7.15, 2.96, {zh:'每個都給 N(−0.1, 1)',
                                en:'ending with N(-0.1, 1)'},
                   {anchor:'start', c:COL.grey, fs:.24}));
      sh.push(fitT(4.9, 4.70, {zh:'往左的真值是 −0.1，所以「右」才是對的',
                               en:'going left is worth -0.1, so "right" is the correct action'},
                   {c:COL.orangeL, fs:.27}));
    } else {
      const x0 = 1.30, x1 = 8.90, y0 = 4.60, hh = 2.60;
      const cur = BIAS_CURVES;
      const px = i => x0 + (x1 - x0) * i / (cur['Q-learning'].length - 1);
      const py = v => y0 - hh * v;
      sh.push(S.e(x0, y0, x1, y0, {s:'idle', arrow:false, w:.03}));
      sh.push(S.e(x0, y0, x0, y0 - hh, {s:'idle', arrow:false, w:.03}));
      sh.push(S.e(x0, py(floor), x1, py(floor), {s:'hot', arrow:false, w:.025}));
      sh.push(fitT(x1 + .12, py(floor), PCT(floor), {anchor:'start', c:COL.orangeL, fs:.21}));
      const names = k === 1 ? ['Q-learning'] : ['Q-learning', 'double Q-learning'];
      names.forEach(nm => {
        const col = nm === 'Q-learning' ? 'bad' : 'ok';
        const pts = cur[nm];
        for (let i = 1; i < pts.length; i++)
          sh.push(S.e(px(i - 1), py(pts[i - 1][1]), px(i), py(pts[i][1]),
                      {s:col, arrow:false, w:.045}));
        sh.push(fitT(px(nm === 'Q-learning' ? 6 : 10) + .15,
                     py(cur[nm][nm === 'Q-learning' ? 6 : 10][1]) + (nm === 'Q-learning' ? -.18 : .26),
                     nm, {anchor:'start', c:nm === 'Q-learning' ? COL.red : COL.tealL, fs:.23}));
      });
      sh.push(fitT(x0 - .12, y0 - hh, '100%', {anchor:'end', c:COL.grey, fs:.21}));
      sh.push(fitT(x0 - .12, y0, '0', {anchor:'end', c:COL.grey, fs:.21}));
      sh.push(fitT((x0 + x1) / 2, y0 + .32, {zh:'回合', en:'episode'}, {c:COL.grey, fs:.22}));
      sh.push(fitT(.95, 2.40, {zh:'走錯的比例', en:'share taking the wrong action'},
                   {anchor:'start', c:COL.grey, fs:.21}));
    }
    F.push({shapes:caps(sh, {cap:{zh:'200 次執行的平均；橘線是 eps-greedy 本身造成的下限',
                                  en:'mean of 200 runs; the orange line is the floor eps-greedy itself creates'}}),
            line:k === 2 ? 2 : 0, view:VIEW,
            panels:[{lbl:'Q @ ep 10', chips:[chip(PCT(BIAS[0]['left@10']), 'bad')]},
                    {lbl:'double @ ep 10', chips:[chip(PCT(BIAS[1]['left@10']), 'ok')]},
                    {lbl:'floor', chips:[chip(PCT(floor), 'hot')]}],
            msg:k === 0
              ? {zh:'兩個狀態。從 A 往右直接結束拿 0；往左會到 B，而 B 的每個動作結束時給一個平均 −0.1 的隨機獎勵。所以**往左平均虧 0.1，正確答案是往右**。問題在於 B 有 10 個動作，每個的估計都有雜訊——取 max 的時候，「剛好運氣好的那一個」會被當成 B 的價值。',
                 en:'Two states. From A, "right" ends the episode with 0; "left" leads to B, where every action ends the episode with a random reward averaging -0.1. **Left loses 0.1 on average, so right is correct.** The catch is that B has 10 actions, each estimated with noise - and taking a max hands B the value of whichever one got lucky.'}
              : (k === 1
                 ? {zh:'Q-learning 在第 10 回合有 ' + PCT(BIAS[0]['left@10']) + ' 的執行選了錯的那邊（隨機的話是 50%），一直到第 100 回合還有 ' + PCT(BIAS[0]['left@100']) + '。它不是寫錯：`max` 做的就是它寫的事，只是每個數字都往隨機的方向偏了一點。',
                    en:'At episode 10, ' + PCT(BIAS[0]['left@10']) + ' of Q-learning runs take the wrong action (chance would be 50%), and ' + PCT(BIAS[0]['left@100']) + ' still do at episode 100. Nothing is miscoded: `max` is doing exactly what it says, on numbers that are each a little wrong in a random direction.'}
                 : {zh:'double Q-learning 把「挑動作」跟「說它值多少」拆給兩張表：第 10 回合 ' + PCT(BIAS[1]['left@10']) + '、第 50 回合 ' + PCT(BIAS[1]['left@50']) + '。讓一張表挑、另一張表估，於是**讓某個動作看起來最好的那個雜訊，不會同時決定它的值**。到第 300 回合 double Q 是 ' + PCT(BIAS[1]['left@300']) + '（接近 eps-greedy 自己造成的 ' + PCT(floor) + ' 地板），而原版還在 ' + PCT(BIAS[0]['left@300']) + '。',
                    en:'Double Q-learning splits "pick the action" from "say what it is worth": ' + PCT(BIAS[1]['left@10']) + ' at episode 10 and ' + PCT(BIAS[1]['left@50']) + ' at episode 50. One table picks, the other judges, so **the noise that made an action look best does not also get to set its value**. By episode 300 double Q-learning is at ' + PCT(BIAS[1]['left@300']) + ', close to the ' + PCT(floor) + ' floor eps-greedy itself creates, while plain Q-learning is still at ' + PCT(BIAS[0]['left@300']) + '.'})});
  });
  return F.list;
}

/* ================================================= tab 6: back to Day 73 */
const CODE_GRID = [
  'world = grid_world()            # the same grid, but only step() is exposed',
  "q, _ = train(world, 'q', episodes, alpha=1.0, eps=0.2, decay=0.7)",
  '...',
  'agree = mean(q[i].argmax() == pi_star[i] for i in live)',
  'gap   = max(|q[live].max(axis=1) - v_star[live]|)'
];
function gridFrames(){
  const F = new Frames();
  GRID.forEach((r, k) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'回到 Day 73 的格子：用走的能不能走回解出來的答案',
                            en:"back to Day 73's grid: can acting rebuild what solving found"},
                 {c:COL.tealL, fs:.28}));
    const share = parseFloat(r['1 / n^0.7: policy']) / 100;
    const x0 = 2.10, w = 5.4, y = 2.60;
    sh.push(S.r(x0, y, w, .70, 'idle', null));
    sh.push(S.r(x0, y, w * share, .70, share > .9 ? 'ok' : 'hot', null));
    sh.push(fitT(x0 + w + .20, y + .38, r['1 / n^0.7: policy'],
                 {anchor:'start', c:share > .9 ? COL.tealL : COL.orangeL, fs:.30}));
    sh.push(fitT(x0 - .20, y + .38, r.episodes + (r.episodes === 1 ? ' episode' : ''),
                 {anchor:'end', c:COL.pale, fs:.28}));
    side(sh, 2.10, 3.90, [
      [{zh:'跟 Day 73 最佳動作一致的格子比例', en:"squares where the greedy action matches Day 73's"}, COL.grey, .25],
      [{zh:'最大的 V 誤差：' + r['1 / n^0.7: worst V error'] + '（固定步長 ' + r['constant 0.10: worst V error'] + '）',
        en:'worst V error ' + r['1 / n^0.7: worst V error'] + ' (constant step: ' + r['constant 0.10: worst V error'] + ')'}, COL.grey, .25]
    ], .42);
    F.push({shapes:caps(sh, {cap:{zh:'Q-learning、eps 0.2、每個預算 10 次執行；對照 Day 73 解出來的精確答案',
                                  en:"Q-learning, eps 0.2, 10 runs per budget, against Day 73's exact answer"}}),
            line:1, view:VIEW,
            panels:[{lbl:'episodes', chips:[chip(String(r.episodes), 'hot')]},
                    {lbl:'policy match', chips:[chip(r['1 / n^0.7: policy'], share > .9 ? 'ok' : 'idle')]},
                    {lbl:'V(start) exact', chips:[chip(String(GRID_V_START), 'idle')]}],
            msg:k === 0
              ? {zh:'Day 73 有規則表的時候，46 次 value iteration 掃描（或五次精確解）就得到 V(start) = ' + GRID_V_START + '。這裡沒有表，只能走：' + r.episodes + ' 回合之後，只有 ' + r['1 / n^0.7: policy'] + ' 的格子選對動作。',
                 en:'With the rules in hand Day 73 got V(start) = ' + GRID_V_START + ' in 46 value-iteration sweeps (or five exact solves). Here there is no table, only acting: after ' + r.episodes + ' episodes just ' + r['1 / n^0.7: policy'] + ' of the squares pick the right action.'}
              : (k === GRID.length - 1
                 ? {zh:'到 ' + r.episodes + ' 回合，' + r['1 / n^0.7: policy'] + ' 的格子跟 Day 73 的最佳策略一致，最大 V 誤差 ' + r['1 / n^0.7: worst V error'] + '。**同一個答案，一個是解出來的、一個是走出來的**——而走出來的那個要花幾千個回合，這就是後面所有演算法在省的東西。',
                    en:'By ' + r.episodes + ' episodes, ' + r['1 / n^0.7: policy'] + ' of the squares agree with Day 73\'s optimal policy and the worst value error is ' + r['1 / n^0.7: worst V error'] + '. **The same answer, one solved and one walked** - and the walked one costs thousands of episodes, which is what every later algorithm is trying to cut down.'}
                 : {zh:r.episodes + ' 回合：' + r['1 / n^0.7: policy'] + '。注意它不是平均地變好——最後幾格通常是走得最少的那幾格。',
                    en:r.episodes + ' episodes: ' + r['1 / n^0.7: policy'] + '. Notice it does not improve evenly - the last squares to settle are the ones the policy rarely visits.'})});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'Q-learning 與 SARSA：學會怎麼行動，而不只是打分數',
         en:'Q-learning and SARSA: learning to act, not just to score'},
  sub:{zh:'同一條更新式，差別只在「下一步相信哪個動作」',
       en:'one update rule; the only question is which next action it believes in'},
  tabs:[
    {id:'routes', label:{zh:'兩條路線', en:'two routes'},
     stage:{zh:'同一個懸崖，兩個演算法', en:'the same cliff, two algorithms'},
     view:VIEW, code:CODE_RULES, build:routeFrames,
     idea:{zh:'Q-learning 用 max（替貪婪策略估值），SARSA 用真的走的那一步（把探索算進去）。',
           en:'Q-learning takes the max (pricing the greedy policy); SARSA takes the action actually used (pricing the exploration too).'},
     legend:[['#3fe0dd', {zh:'貪婪走法經過', en:'on the greedy route'}],
             ['#ff5c5c', {zh:'懸崖', en:'the cliff'}]]},
    {id:'online', label:{zh:'邊學邊賺 vs 學完的表', en:'while learning vs afterwards'},
     stage:{zh:'兩個不同的問題', en:'two different questions'},
     view:VIEW, code:CODE_ONLINE, build:onlineFrames,
     idea:{zh:'學習期間最安全的最划算；學完之後最短的最值錢。問的不是同一件事。',
           en:'While learning, the cautious one pays; afterwards, the short one is worth more. They are not the same question.'},
     legend:[['#3fe0dd', {zh:'該欄最好的', en:'best in that column'}],
             ['#8fa3ac', {zh:'其他', en:'the rest'}]]},
    {id:'eps', label:{zh:'把 eps 轉小', en:'turning eps down'},
     stage:{zh:'off-policy 的答案不隨行為改變', en:'the off-policy answer does not move with the behaviour'},
     view:VIEW, code:CODE_EPS, build:epsFrames,
     idea:{zh:'Q-learning 的貪婪策略在每個 eps 都一樣；SARSA 的會跟著 eps 走。',
           en:'Q-learning\'s greedy policy is the same at every eps; SARSA\'s moves with it.'},
     legend:[['#ff9736', {zh:'eps', en:'eps'}], ['#ff5c5c', {zh:'有執行走不到終點', en:'some runs never finish'}]]},
    {id:'deploy', label:{zh:'上線時關掉探索', en:'deploying greedy'}, 
     stage:{zh:'同一張表，換一個行為', en:'the same table, a different behaviour'},
     view:VIEW, code:CODE_DEPLOY, build:deployFrames,
     idea:{zh:'SARSA 的表是替「會探索的那個策略」估的；把探索拿掉，' + STUCK.failures + '/' + STUCK.runs + ' 次卡在撞邊界的格子上。',
           en:'SARSA\'s table prices the exploring policy; remove the exploration and ' + STUCK.failures + ' of ' + STUCK.runs + ' runs stall on a square that walks into the edge.'},
     legend:[['#3fe0dd', {zh:'全部走得到終點', en:'every run finishes'}],
             ['#ff5c5c', {zh:'有的走不到', en:'some runs do not'}]]},
    {id:'bias', label:{zh:'max 相信雜訊', en:'the max believes the noise'},
     stage:{zh:'兩個狀態就能看到的偏差', en:'a bias you can see in two states'},
     view:VIEW, code:CODE_BIAS, build:biasFrames,
     idea:{zh:'10 個有雜訊的估計取 max 會高估；double Q-learning 讓一張表挑、另一張表估。',
           en:'A max over ten noisy estimates overshoots; double Q-learning lets one table pick and the other judge.'},
     legend:[['#ff5c5c', {zh:'Q-learning', en:'Q-learning'}],
             ['#3fe0dd', {zh:'double Q-learning', en:'double Q-learning'}]]},
    {id:'grid', label:{zh:'走回 Day 73 的答案', en:'back to Day 73'},
     stage:{zh:'沒有規則表，只能走', en:'no rules table, only acting'},
     view:VIEW, code:CODE_GRID, build:gridFrames,
     idea:{zh:'Day 73 用 46 次掃描解出來的答案，這裡要幾千個回合才走得回來。',
           en:'What Day 73 solved in 46 sweeps takes thousands of episodes to walk back to.'},
     legend:[['#3fe0dd', {zh:'跟最佳策略一致', en:'agrees with the optimal policy'}],
             ['#ff9736', {zh:'還沒到', en:'not there yet'}]]}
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
