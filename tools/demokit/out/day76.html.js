// DAY: 76
// TITLE_ZH: DQN：把表格換成函數之後，要補的五個洞
// TITLE_EN: DQN: the five repairs that keep Q-learning alive inside a neural network
// SUB_ZH: Day 75 的表格一格一個數字；換成函數之後，三件事同時壞掉——bootstrap 的目標、會互相牽動的參數、以及不是自己策略收集來的資料（deadly triad）。七個狀態的 Baird 例子就能讓權重從 20 一路翻到 2,824，而真正的答案是 0。DQN 的前三個零件各對準三角的一支：replay buffer 補「連續資料不是樣本」、target network 補「目標會邊配邊動」、double Q 補「挑動作的 max 同時在打分」；dueling 與 PER 修的則是可識別性與取樣效率。這一天在 Day 75 的懸崖上逐一量：兩個零件都沒有時八次有六次炸開，只加 replay 剩兩次，加了 target network 之後是零次。
// SUB_EN: Day 75 kept one number per cell. Swap the table for a function and three things break together - a bootstrapped target, parameters shared between states, and data from another policy (the deadly triad). Baird's seven-state example takes the weights from 20 to 2,824 while the exact answer is zero. The first three pieces of DQN aim one at each leg: the replay buffer for "consecutive data is not a sample", the target network for "the thing you are fitting moves", double Q for "the max that picks also scores"; dueling heads and prioritised replay fix identifiability and sample efficiency instead. Measured one at a time on Day 75's cliff: six runs in eight blow up with neither repair, two with a replay buffer alone, none once the target network is added.
// FOLDER: day%2076%20-%20dqn%20family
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
const F2 = x => Number(x).toFixed(2);
const F1 = x => Number(x).toFixed(1);
const F0 = x => Math.round(Number(x));
const ROWS = 4;
const COLS = 12;
const CLIFF = [37, 38, 39, 40, 41, 42, 43, 44, 45, 46];
const GOAL = 47;
const START = 36;
const ARROWS = ["^", ">", "v", "<"];
const ANAMES = ["up", "right", "down", "left"];
const TV = {"states": 48, "actions": 4, "table entries": 192, "network parameters": 676, "network inputs": 16, "ratio": 3.52};
const VSTAR_START = -13.0;
const STAR_STEPS = 13;
const PI_STAR = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const PI_NET = [2, 2, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const PATH_NET = [36, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 47];
const BAIRD_OFF = {"off_policy": true, "steps": 2000, "largest weight": 2823.8752955197774, "values": [5026.141, 4728.645, 4980.74, 4478.371, 4430.556, 4921.282, 5617.878], "curve": [[200, 19.568787792321594], [400, 34.976400839706834], [600, 74.48203920915206], [800, 158.96110116277623], [1000, 260.9721972235427], [1200, 425.240246516268], [1400, 746.9963421945563], [1600, 1065.5533793179065], [1800, 1825.8896610518882], [2000, 2823.8752955197774]]};
const BAIRD_ON = {"off_policy": false, "steps": 2000, "largest weight": 8.460681796348757, "values": [0.01, 0.01, 0.01, 0.01, 0.01, 0.365, 4.481], "curve": [[200, 9.769276915409598], [400, 9.559412857656925], [600, 9.369524754346386], [800, 9.197711190056298], [1000, 9.04225173599145], [1200, 8.901589722733066], [1400, 8.774316652768155], [1600, 8.659158096715533], [1800, 8.554960932022466], [2000, 8.460681796348757]]};
const CORR = {"transitions": 2000, "consecutive pairs at most one square apart": 0.966, "consecutive pairs on the same square": 0.34, "distinct squares in 32 consecutive": 9.1, "distinct squares in 32 sampled": 12.6, "neighbouring pairs inside a consecutive batch": 0.967, "neighbouring pairs inside a sampled batch": 0.316, "squares in the world": 37};
const ABL = [{"setup": "plain Q-learning, no replay, no target", "median rms": 221.81, "mean rms": 202.73, "sem": 56.76, "runs over 50": 6, "overestimation": -184.92, "runs that reach the goal": "2 of 8", "their steps": 14.0, "per-seed rms": [50.26, 328.71, 22.95, 32.9, 339.64, 376.75, 114.91, 355.71]}, {"setup": "+ replay buffer", "median rms": 18.21, "mean rms": 28.98, "sem": 11.6, "runs over 50": 2, "overestimation": 15.95, "runs that reach the goal": "2 of 8", "their steps": 15.0, "per-seed rms": [1.27, 76.66, 0.98, 0.95, 42.53, 1.34, 73.04, 35.08]}, {"setup": "+ target network", "median rms": 5.1, "mean rms": 6.72, "sem": 2.13, "runs over 50": 0, "overestimation": 1.59, "runs that reach the goal": "2 of 8", "their steps": 14.0, "per-seed rms": [5.26, 5.03, 12.45, 4.87, 1.37, 5.18, 0.81, 18.82]}, {"setup": "+ double Q", "median rms": 2.67, "mean rms": 6.07, "sem": 2.85, "runs over 50": 0, "overestimation": 0.02, "runs that reach the goal": "2 of 8", "their steps": 13.0, "per-seed rms": [1.85, 3.08, 0.6, 1.82, 2.25, 25.07, 6.04, 7.82]}, {"setup": "+ prioritised replay", "median rms": 3.96, "mean rms": 3.8, "sem": 0.81, "runs over 50": 0, "overestimation": -0.66, "runs that reach the goal": "5 of 8", "their steps": 15.0, "per-seed rms": [4.06, 3.86, 0.68, 4.08, 1.16, 8.09, 3.45, 4.98]}, {"setup": "+ dueling heads", "median rms": 7.19, "mean rms": 6.98, "sem": 1.74, "runs over 50": 0, "overestimation": 0.16, "runs that reach the goal": "2 of 8", "their steps": 14.0, "per-seed rms": [8.77, 1.27, 4.03, 17.33, 7.25, 7.13, 7.35, 2.67]}];
const OVER = {"DQN": [[1000, 16.442], [2000, 19.433], [3000, 18.815], [4000, 15.839], [5000, 12.619], [6000, 9.569], [7000, 6.525], [8000, 3.891]], "double DQN": [[1000, 8.251], [2000, 5.034], [3000, 1.679], [4000, -1.252], [5000, -2.135], [6000, -1.921], [7000, -2.057], [8000, -2.311]]};
const DUEL = [{"mean-subtracted": true, "median rms": 6.4, "rms sem": 3.52, "mean (V head - mean_a Q)": 0.0, "spread of that over seeds": 0.0}, {"mean-subtracted": false, "median rms": 3.24, "rms sem": 0.62, "mean (V head - mean_a Q)": 6.611, "spread of that over seeds": 4.349}];
const PER = [{"sampling": "uniform replay", "median rms": 1.84, "mean rms": 1.84, "sem": 0.51, "overestimation": -0.17}, {"sampling": "prioritised + IS weights", "median rms": 3.96, "mean rms": 3.17, "sem": 0.83, "overestimation": -0.36}, {"sampling": "prioritised, weights forgotten", "median rms": 3.87, "mean rms": 4.25, "sem": 1.03, "overestimation": -0.16}];
const TREE = [{"buffer size": 1000, "tree depth": 10, "us per batch of 32, tree": 292.8, "us per batch, re-adding every priority": 15.5}, {"buffer size": 10000, "tree depth": 14, "us per batch of 32, tree": 401.5, "us per batch, re-adding every priority": 57.6}, {"buffer size": 50000, "tree depth": 16, "us per batch of 32, tree": 463.5, "us per batch, re-adding every priority": 224.0}, {"buffer size": 100000, "tree depth": 17, "us per batch of 32, tree": 992.3, "us per batch, re-adding every priority": 674.5}, {"buffer size": 500000, "tree depth": 19, "us per batch of 32, tree": 683.8, "us per batch, re-adding every priority": 2860.6}];
const PVE = [{"seed": 0, "rms vs Q*": 1.85, "greedy actions that match": "81%", "greedy walk": "reached the goal", "steps": 13}, {"seed": 1, "rms vs Q*": 3.08, "greedy actions that match": "54%", "greedy walk": "never finished", "steps": 200}, {"seed": 2, "rms vs Q*": 0.6, "greedy actions that match": "70%", "greedy walk": "reached the goal", "steps": 13}, {"seed": 3, "rms vs Q*": 1.82, "greedy actions that match": "70%", "greedy walk": "never finished", "steps": 200}, {"seed": 4, "rms vs Q*": 2.25, "greedy actions that match": "43%", "greedy walk": "never finished", "steps": 200}, {"seed": 5, "rms vs Q*": 25.07, "greedy actions that match": "16%", "greedy walk": "never finished", "steps": 200}, {"seed": 6, "rms vs Q*": 6.04, "greedy actions that match": "84%", "greedy walk": "never finished", "steps": 200}, {"seed": 7, "rms vs Q*": 7.82, "greedy actions that match": "32%", "greedy walk": "never finished", "steps": 200}];
const STEPS = 8000;
const SEEDS = 8;

const CELL = .60, GX = .55, GY = 1.95;
const ABLBY = {};
ABL.forEach(r => { ABLBY[r.setup] = r; });
const isCliff = s => CLIFF.indexOf(s) >= 0;

function cliffShapes(sh, x0, y0, pol, path){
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
      sh.push(S.r(x, y, CELL, CELL, walked[s] ? 'ok' : 'ghost', null));
      if (pol) sh.push(fitT(x + CELL / 2, y + CELL / 2 + .09, ARROWS[pol[s]],
                            {c:walked[s] ? COL.tealL : COL.grey, fs:.26}));
    }
  return sh;
}

/* ================================================= tab 1: table -> function */
const CODE_FEAT = [
  'def features(s):',
  '    """Which row and which column, as two one-hots."""',
  '    r, c = divmod(s, COLS)',
  '    x = np.zeros(ROWS + COLS)',
  '    x[r] = 1.0',
  '    x[ROWS + c] = 1.0',
  '    return x'
];
function swapFrames(){
  const F = new Frames();
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'把一格一個數字，換成一個函數',
                            en:'from one number per cell to one function'},
                 {c:COL.tealL, fs:.30}));
    cliffShapes(sh, GX + 1.5, GY, k === 0 ? PI_STAR : (k === 2 ? PI_NET : null),
                k === 2 ? PATH_NET : (k === 0 ? null : null));
    side(sh, 1.10, GY + ROWS * CELL + .55, [
      [{zh:'表格：' + TV['table entries'] + ' 個數字，每一格互不相干',
        en:'table: ' + TV['table entries'] + ' numbers, every cell independent'},
       k === 0 ? COL.tealL : COL.grey, .28],
      [{zh:'網路：' + TV['network inputs'] + ' 個輸入、' + TV['network parameters'] + ' 個參數（' + TV.ratio + ' 倍），一次更新會動到很多格',
        en:'network: ' + TV['network inputs'] + ' inputs and ' + TV['network parameters'] + ' parameters (' + TV.ratio + 'x), and one update moves many cells'},
       k >= 1 ? COL.orangeL : COL.grey, .26],
      [{zh:'Day 75 的懸崖還在，所以 Q* 仍然算得出來：V*(起點) = ' + VSTAR_START + '、最佳路線 ' + STAR_STEPS + ' 步',
        en:"Day 75's cliff, so Q* is still computable: V*(start) = " + VSTAR_START + ', optimal walk ' + STAR_STEPS + ' steps'},
       COL.grey, .26]
    ], .46);
    F.push({shapes:caps(sh, {cap:k === 2
            ? {zh:'一個訓練完的網路讀出來的貪婪策略（亮起來的是它走的路）',
               en:'the greedy policy read off a trained network (lit squares are the route it walks)'}
            : {zh:'紅色＝懸崖（−100 並送回起點）', en:'red = the cliff (-100 and back to the start)'}}),
            line:k === 0 ? 0 : 3, view:VIEW,
            panels:[{lbl:'table entries', chips:[chip(String(TV['table entries']), 'idle')]},
                    {lbl:'net parameters', chips:[chip(String(TV['network parameters']), 'hot')]},
                    {lbl:'V*(start)', chips:[chip(String(VSTAR_START), 'ok')]}],
            msg:k === 0
              ? {zh:'這是 Day 75 的懸崖與它的最佳策略。表格版有 ' + TV['table entries'] + ' 個格子，每一個都是獨立的數字——所以它永遠不會把兩格搞混，但也永遠不會從一格學到另一格。',
                 en:"This is Day 75's cliff and its optimal policy. The table has " + TV['table entries'] + ' independent numbers, so it can never confuse two squares - and can never learn anything about one square from another.'}
              : (k === 1
                 ? {zh:'換成函數之後，網路看到的不是「第 37 格」而是一段**描述**：「第 2 列、第 7 行」。它有 ' + TV['network parameters'] + ' 個參數，**比表格還多 ' + TV.ratio + ' 倍**——所以換過去不是為了省空間，是為了讓「同一列、同一行」的格子彼此牽動。',
                    en:'With a function the network never sees "cell 37"; it sees a **description** - "row 2, column 7". It has ' + TV['network parameters'] + ' parameters, **' + TV.ratio + 'x more than the table**, so the swap is not about saving space: it is about making squares that share a row or a column move together.'}
                 : {zh:'而這正是本日所有麻煩的來源：一次更新會動到它不是在講的那些格子。上面是一個訓練完的網路讀出來的策略——它走得到終點，但格子上的箭頭跟最佳策略只有部分吻合（最後一分頁會量這件事）。',
                    en:'And that is where every problem today comes from: one update moves squares it was never about. Above is the policy read off a trained network - it does reach the goal, while the arrows only partly match the optimal ones (the last tab measures exactly that).'})});
  });
  return F.list;
}

/* ================================================= tab 2: the deadly triad */
const CODE_BAIRD = [
  '# Baird: every reward is zero, so V = 0 everywhere is the answer',
  'td = 0.0 + gamma * (X[s2] @ w) - (X[s] @ w)',
  'w = w + alpha * rho * td * X[s]        # rho = pi/b, the off-policy ratio',
  '...',
  '# on-policy: follow the policy being evaluated, so s is where it goes'
];
function triadFrames(){
  const F = new Frames();
  const curve = BAIRD_OFF.curve;
  [0, 1, 2].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'三個東西單獨都沒事，湊在一起會爆',
                            en:'three ingredients that are each fine alone'},
                 {c:COL.tealL, fs:.30}));
    const names = [{zh:'bootstrap 的目標', en:'a bootstrapped target'},
                   {zh:'會共用參數的函數', en:'a function that shares parameters'},
                   {zh:'別的策略收集的資料', en:'data from another policy'}];
    names.forEach((n, i) => {
      const x = .80 + i * 2.95;
      sh.push(S.r(x, 1.35, 2.60, .62, k === 0 ? 'ok' : 'idle', null));
      sh.push(fitT(x + 1.30, 1.72, n, {c:COL.tealL, fs:.24}));
    });
    if (k >= 1){
      const x0 = 1.50, x1 = 7.55, y0 = 4.60, hh = 2.05;
      const top = Math.log10(Math.max.apply(null, curve.map(c => c[1])));
      const px = i => x0 + (x1 - x0) * i / (curve.length - 1);
      const py = v => y0 - hh * Math.log10(Math.max(v, 1)) / top;
      sh.push(S.e(x0, y0, x1, y0, {s:'idle', arrow:false, w:.03}));
      const n = k === 1 ? Math.ceil(curve.length / 2) : curve.length;
      for (let i = 1; i < n; i++)
        sh.push(S.e(px(i - 1), py(curve[i - 1][1]), px(i), py(curve[i][1]),
                    {s:'bad', arrow:false, w:.05}));
      sh.push(fitT(px(n - 1) + .15, py(curve[n - 1][1]),
                   {zh:'off-policy：' + F0(curve[n - 1][1]),
                    en:'off-policy: ' + F0(curve[n - 1][1])},
                   {anchor:'start', c:COL.red, fs:.24}));
      sh.push(S.e(x0, py(BAIRD_ON['largest weight']), x1, py(BAIRD_ON['largest weight']),
                  {s:'ok', arrow:false, w:.045}));
      sh.push(fitT(x1 + .15, py(BAIRD_ON['largest weight']),
                   {zh:'on-policy：' + F1(BAIRD_ON['largest weight']),
                    en:'on-policy: ' + F1(BAIRD_ON['largest weight'])},
                   {anchor:'start', c:COL.tealL, fs:.24}));
      sh.push(fitT(4.9, 4.95, {zh:'最大的權重（log 尺度），每個獎勵都是 0',
                               en:'largest weight (log scale); every reward is zero'},
                   {c:COL.grey, fs:.24}));
    }
    F.push({shapes:caps(sh, {cap:{zh:'Baird 的七狀態例子：答案是 V = 0，所以任何成長都是發散',
                                  en:"Baird's seven states: the answer is V = 0, so any growth is divergence"}}),
            line:k === 2 ? 4 : 2, view:VIEW,
            panels:[{lbl:'off-policy', chips:[chip(F0(BAIRD_OFF['largest weight']), 'bad')]},
                    {lbl:'on-policy', chips:[chip(F1(BAIRD_ON['largest weight']), 'ok')]}],
            msg:k === 0
              ? {zh:'Day 74 的 TD 更新、Day 76 的函數近似、Day 75 的 off-policy 資料——**任兩個湊在一起都沒事，三個一起就可能發散**。這不是某個人寫壞了，是這三件事的組合本身。',
                 en:"Day 74's TD update, today's function approximation, Day 75's off-policy data - **any two of them together are fine, all three can diverge**. Nothing is miscoded; it is the combination."}
              : (k === 1
                 ? {zh:'七個狀態、八個權重、每個獎勵都是 0，所以正確答案是 V = 0。權重卻每隔幾百步就翻倍：' + curve.slice(0, 4).map(c => F0(c[1])).join(' → ') + ' …',
                    en:'Seven states, eight weights, every reward zero - so V = 0 is the exact answer. The weights double every few hundred updates instead: ' + curve.slice(0, 4).map(c => F0(c[1])).join(' -> ') + ' ...'}
                 : {zh:'跑到最後最大的權重是 **' + F0(BAIRD_OFF['largest weight']) + '**，而三個狀態的值變成 ' + BAIRD_OFF.values.slice(0, 3).join('、') + '。把資料換成「策略自己走出來的」（on-policy），同一份程式碼收斂到 ' + F1(BAIRD_ON['largest weight']) + '、值是 ' + BAIRD_ON.values[0] + '。**差別只有一件事：資料是誰收集的。**',
                    en:'By the end the largest weight is **' + F0(BAIRD_OFF['largest weight']) + '** and the first three state values are ' + BAIRD_OFF.values.slice(0, 3).join(', ') + '. Feed the same code data the policy itself collected and it settles at ' + F1(BAIRD_ON['largest weight']) + ' with values of ' + BAIRD_ON.values[0] + '. **The only difference is who collected the data.**'})});
  });
  return F.list;
}

/* ================================================= tab 3: replay */
const CODE_REPLAY = [
  'buf.add(s, a, r, s2, done)                 # every step goes in',
  'idx, w, (bs, ba, br, bs2, bdone) = buf.sample(batch)',
  '...',
  '# without a buffer the batch is just the transition that happened:',
  '# bs, ba, br, bs2 = [s], [a], [r], [s2]'
];
function replayFrames(){
  const F = new Frames();
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一個回合是一條路，不是一份樣本',
                            en:'one episode is a walk, not a sample'},
                 {c:COL.tealL, fs:.30}));
    const rows = [
      {lab:{zh:'連續 32 步走過的相異格子', en:'distinct squares in 32 consecutive steps'},
       v:CORR['distinct squares in 32 consecutive'], sty:'bad'},
      {lab:{zh:'從 buffer 抽 32 個的相異格子', en:'distinct squares in 32 sampled'},
       v:CORR['distinct squares in 32 sampled'], sty:'ok'},
      {lab:{zh:'整個世界有幾格', en:'squares in the world'},
       v:CORR['squares in the world'], sty:'idle'}];
    const top = Math.max.apply(null, rows.map(r => r.v));
    rows.forEach((r, i) => {
      const y = 1.60 + i * .95;
      sh.push(fitT(4.35, y + .30, r.lab, {anchor:'end', c:COL.tealL, fs:.25}));
      const w = Math.max(.12, 3.9 * r.v / top);
      sh.push(S.r(4.50, y, w, .56, r.sty, null));
      sh.push(fitT(4.50 + w + .14, y + .30, String(r.v),
                   {anchor:'start', c:r.sty === 'bad' ? COL.red : COL.tealL, fs:.26}));
    });
    if (k === 1){
      side(sh, 1.10, 4.62, [
        [{zh:'連續的兩筆有 ' + Math.round(100 * CORR['consecutive pairs at most one square apart']) + '% 最多差一格',
          en:Math.round(100 * CORR['consecutive pairs at most one square apart']) + '% of consecutive pairs are at most one square apart'}, COL.grey, .25],
        [{zh:'batch 內部相鄰的比例：連續 ' + Math.round(100 * CORR['neighbouring pairs inside a consecutive batch']) + '% 對 抽樣 ' + Math.round(100 * CORR['neighbouring pairs inside a sampled batch']) + '%',
          en:'neighbouring pairs inside a batch: ' + Math.round(100 * CORR['neighbouring pairs inside a consecutive batch']) + '% consecutive against ' + Math.round(100 * CORR['neighbouring pairs inside a sampled batch']) + '% sampled'}, COL.grey, .25]
      ], .40);
    }
    F.push({shapes:caps(sh, {cap:{zh:'2,000 筆隨機漫步的轉移，batch 大小 32',
                                  en:'2,000 transitions of a random walk, batch size 32'}}),
            line:k === 0 ? 3 : 1, view:VIEW,
            panels:[{lbl:'walk', chips:[chip(String(CORR['distinct squares in 32 consecutive']), 'bad')]},
                    {lbl:'sampled', chips:[chip(String(CORR['distinct squares in 32 sampled']), 'ok')]},
                    {lbl:'world', chips:[chip(String(CORR['squares in the world']), 'idle')]}],
            msg:k === 0
              ? {zh:'梯度下降假設一個 batch 是「你要配的那個東西」的樣本。但 agent 是用走的：連續 32 步只踩到 ' + CORR['distinct squares in 32 consecutive'] + ' 個相異格子，而世界有 ' + CORR['squares in the world'] + ' 格。',
                 en:'Gradient descent assumes a batch is a sample of the thing being fitted. But the agent walks: 32 consecutive steps touch only ' + CORR['distinct squares in 32 consecutive'] + ' distinct squares out of ' + CORR['squares in the world'] + '.'}
              : {zh:'從 buffer 抽 32 筆會碰到 ' + CORR['distinct squares in 32 sampled'] + ' 個格子，而且**batch 內部的相鄰結構幾乎消失**（' + Math.round(100 * CORR['neighbouring pairs inside a consecutive batch']) + '% → ' + Math.round(100 * CORR['neighbouring pairs inside a sampled batch']) + '%）。replay buffer 買到的就是這個：把「一條路」變回「一份樣本」。',
                 en:'Drawing 32 from the buffer touches ' + CORR['distinct squares in 32 sampled'] + ' squares, and **the adjacency inside the batch mostly disappears** (' + Math.round(100 * CORR['neighbouring pairs inside a consecutive batch']) + '% to ' + Math.round(100 * CORR['neighbouring pairs inside a sampled batch']) + '%). That is what a replay buffer buys: it turns a walk back into a sample.'}});
  });
  return F.list;
}

/* ================================================= tab 4: the ablation */
const CODE_ABL = [
  'source = tgt if target_sync else net        # the target network',
  'q_next = source.q(x2)',
  'if double:',
  '    pick = net.q(x2).argmax(axis=1)         # online picks',
  '    boot = q_next[np.arange(len(pick)), pick]   # target scores',
  'else:',
  '    boot = q_next.max(axis=1)',
  'target = br + gamma * np.where(bdone, 0.0, boot)'
];
function ablFrames(){
  const F = new Frames();
  const top = Math.max.apply(null, ABL.map(r => Math.log10(r['median rms'] + 1)));
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一次加一個零件，對著精確的 Q* 打分',
                            en:'adding one repair at a time, scored against the exact Q*'},
                 {c:COL.tealL, fs:.29}));
    sh.push(fitT(4.35, 1.28, {zh:'median rms（log 長條）', en:'median rms (log-scaled bars)'},
                 {anchor:'end', c:COL.grey, fs:.23}));
    if (k === 1)
      sh.push(fitT(9.55, 1.28, {zh:'誤差大於 50 的次數', en:'runs that ended above 50'},
                   {anchor:'end', c:COL.grey, fs:.23}));
    ABL.forEach((r, i) => {
      const y = 1.55 + i * .68;
      const bad = r['runs over 50'] >= 2, good = r['median rms'] < 4;
      sh.push(fitT(4.35, y + .22, r.setup,
                   {anchor:'end', c:bad ? COL.red : (good ? COL.tealL : COL.pale), fs:.23}));
      const w = Math.max(.06, 2.9 * Math.log10(r['median rms'] + 1) / top);
      sh.push(S.r(4.50, y, w, .44, bad ? 'bad' : (good ? 'ok' : 'idle'), null));
      sh.push(fitT(4.50 + w + .12, y + .22,
                   F2(r['median rms']) + '  (sem ' + F2(r.sem) + ')',
                   {anchor:'start', c:bad ? COL.red : COL.tealL, fs:.22}));
      if (k === 1)
        sh.push(fitT(9.55, y + .22, r['runs over 50'] + ' of ' + SEEDS,
                     {anchor:'end', c:r['runs over 50'] ? COL.red : COL.grey, fs:.22}));
    });
    F.push({shapes:caps(sh, {cap:{zh:STEPS + ' 步、' + SEEDS + ' 個 seed；± 是 seed 之間的標準誤',
                                  en:STEPS + ' steps, ' + SEEDS + ' seeds; ± is the standard error over seeds'}}),
            line:k === 0 ? 0 : 3, view:VIEW,
            panels:[{lbl:'blew up, plain', chips:[chip(ABLBY['plain Q-learning, no replay, no target']['runs over 50'] + '/' + SEEDS, 'bad')]},
                    {lbl:'+ replay', chips:[chip(ABLBY['+ replay buffer']['runs over 50'] + '/' + SEEDS, 'bad')]},
                    {lbl:'+ target net', chips:[chip(ABLBY['+ target network']['runs over 50'] + '/' + SEEDS, 'ok')]}],
            msg:k === 0
              ? {zh:'中位數一路降：' + F0(ABLBY['plain Q-learning, no replay, no target']['median rms']) + ' → ' + F1(ABLBY['+ replay buffer']['median rms']) + ' → ' + F1(ABLBY['+ target network']['median rms']) + ' → ' + F1(ABLBY['+ double Q']['median rms']) + '。但只有第一階大過雜訊：204 對上 57 的標準誤（3.6 倍）；**從 replay buffer 之後每一階都只有大約一個標準誤**，所以能講的是整段樓梯不是某一階。',
                 en:'The medians do fall: ' + F0(ABLBY['plain Q-learning, no replay, no target']['median rms']) + ' to ' + F1(ABLBY['+ replay buffer']['median rms']) + ' to ' + F1(ABLBY['+ target network']['median rms']) + ' to ' + F1(ABLBY['+ double Q']['median rms']) + '. But only the first of those steps is bigger than the noise: 204 against a standard error of 57, or 3.6x. **From the replay buffer onwards every step is about one standard error**, so the staircase is real and no individual stair is.'}
              : {zh:'真正讀得出來的是右邊那一欄：**' + ABLBY['plain Q-learning, no replay, no target']['runs over 50'] + '/' + SEEDS + ' 次會炸掉（誤差 > 50），只加 replay 剩 ' + ABLBY['+ replay buffer']['runs over 50'] + '，加 target network 之後是 0**。這兩個零件買到的不是「準一點」，是**把一個失敗模式拿掉**——但 target network 自己的對照是「2→0」，那個 6 是兩個零件合起來的。後面三個在這個 48 格的世界裡量不出差別，只有 PER 的「走得到終點」從 2/8 變 5/8（八個 seed 下 p≈0.3，只算值得注意）。',
                 en:'The column that does read is on the right: **' + ABLBY['plain Q-learning, no replay, no target']['runs over 50'] + ' of ' + SEEDS + ' runs blow up (error above 50), ' + ABLBY['+ replay buffer']['runs over 50'] + ' with a replay buffer alone, and none once the target stops moving**. What those two repairs buy is not a few points of accuracy - it is the removal of a failure mode. Note the target network\'s own comparison is two down to none; the six belongs to both repairs together. The last three cannot be separated on error in a 48-square world - only prioritised replay moves anything, taking runs that reach the goal from 2 of 8 to 5 of 8, which is about p = 0.3 at eight seeds.'}});
  });
  return F.list;
}

/* ================================================= tab 5: overestimation */
const CODE_OVER = [
  '# the overestimation this measures:',
  'mean_s [ max_a Q(s, a) - V*(s) ]',
  '...',
  '# double Q splits the two jobs the max was doing',
  'pick = net.q(x2).argmax(axis=1)',
  'boot = q_next[np.arange(len(pick)), pick]'
];
function overFrames(){
  const F = new Frames();
  const xs = OVER['DQN'].map(c => c[0]);
  const all = [].concat(OVER['DQN'].map(c => c[1]), OVER['double DQN'].map(c => c[1]), [0]);
  const lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
  const x0 = 1.60, x1 = 7.30, y0 = 4.70, hh = 2.90;
  const px = i => x0 + (x1 - x0) * i / (xs.length - 1);
  const py = v => y0 - hh * (v - lo) / (hi - lo);
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'max 會把剛好被抬高的那個動作當真',
                            en:'the max believes whatever the last updates lifted'},
                 {c:COL.tealL, fs:.29}));
    sh.push(S.e(x0, py(0), x1, py(0), {s:'idle', arrow:false, w:.03}));
    sh.push(fitT(x0 - .12, py(0), {zh:'沒有偏差', en:'no bias'},
                 {anchor:'end', c:COL.grey, fs:.22}));
    const names = k === 0 ? ['DQN'] : ['DQN', 'double DQN'];
    names.forEach(nm => {
      const pts = OVER[nm];
      for (let i = 1; i < pts.length; i++)
        sh.push(S.e(px(i - 1), py(pts[i - 1][1]), px(i), py(pts[i][1]),
                    {s:nm === 'DQN' ? 'bad' : 'ok', arrow:false, w:.05}));
      sh.push(fitT(px(pts.length - 1) + .18, py(pts[pts.length - 1][1]),
                   nm + '  ' + F2(pts[pts.length - 1][1]),
                   {anchor:'start', c:nm === 'DQN' ? COL.red : COL.tealL, fs:.23}));
    });
    sh.push(fitT(4.9, 5.05, {zh:'所有格子上 max_a Q − V* 的平均', en:'mean over squares of max_a Q - V*'},
                 {c:COL.grey, fs:.24}));
    F.push({shapes:caps(sh, {cap:{zh:SEEDS + ' 個 seed 的平均，' + STEPS + ' 步',
                                  en:'mean of ' + SEEDS + ' seeds over ' + STEPS + ' steps'}}),
            line:k === 0 ? 1 : 5, view:VIEW,
            panels:[{lbl:'DQN @1k', chips:[chip(F1(OVER['DQN'][0][1]), 'bad')]},
                    {lbl:'double @1k', chips:[chip(F1(OVER['double DQN'][0][1]), 'ok')]},
                    {lbl:'DQN end', chips:[chip(F2(OVER['DQN'][OVER['DQN'].length - 1][1]), 'idle')]}],
            msg:k === 0
              ? {zh:'Day 75 用一張表跟十個有雜訊的動作量過這個偏差。這裡雜訊的來源換成函數近似：一次更新會把它根本不是在講的格子也抬起來，而 max 就把那個剛好被抬到的動作當成真的。前期高估 ' + F1(OVER['DQN'][0][1]) + '。',
                 en:'Day 75 measured this bias with a table and ten noisy actions. Here the noise is the approximation itself: an update lifts squares it was never about, and the max takes whichever action happened to be lifted. Early on it overestimates by ' + F1(OVER['DQN'][0][1]) + '.'}
              : {zh:'double Q 把 max 的兩個工作拆開：線上網路挑動作、target 網路打分。同一時間點的高估從 ' + F1(OVER['DQN'][0][1]) + ' 降到 ' + F1(OVER['double DQN'][0][1]) + '，而且整條曲線都貼著零。**不是因為它比較保守，是因為挑動作的雜訊不再同時決定分數。**',
                 en:'Double Q splits the two jobs the max was doing: the online network picks the action, the target network scores it. At the same point the overestimation falls from ' + F1(OVER['DQN'][0][1]) + ' to ' + F1(OVER['double DQN'][0][1]) + ', and the whole curve hugs zero. **Not because it is more cautious, but because the noise that picks no longer also scores.**'}});
  });
  return F.list;
}

/* ================================================= tab 6: dueling + PER */
const CODE_DUEL = [
  'v = h @ Wv + bv                      # one number for the state',
  'adv = h @ Wa + ba                    # one per action',
  'centred = adv - adv.mean(axis=1, keepdims=True)',
  'return v + centred                   # drop the mean and Q is the same',
  '...',
  'w = (1.0 / (self.n * np.maximum(p, 1e-12))) ** self.beta',
  'w = w / w.max()'
];
function extraFrames(){
  const F = new Frames();
  const duel = curV() === 0;
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, duel
                 ? {zh:'Q = V + A：一個狀態多一個自由度', en:'Q = V + A has one spare degree of freedom'}
                 : {zh:'往有誤差的地方取樣，然後把偏差補回來',
                    en:'sample where the error is, then undo the bias'},
                 {c:COL.tealL, fs:.29}));
    if (duel){
      sh.push(S.r(1.30, 1.45, 7.2, .72, 'hot', null));
      sh.push(fitT(4.9, 1.85, 'Q(s,a) = V(s) + [ A(s,a) − mean_b A(s,b) ]',
                   {c:COL.orangeL, fs:.28}));
      DUEL.forEach((r, i) => {
        const y = 2.70 + i * 1.05;
        const col = r['mean-subtracted'] ? COL.tealL : COL.red;
        sh.push(fitT(4.35, y + .22, r['mean-subtracted']
                     ? {zh:'有減平均', en:'mean subtracted'}
                     : {zh:'沒減平均', en:'mean not subtracted'},
                     {anchor:'end', c:col, fs:.26}));
        sh.push(fitT(4.60, y + .22, 'median rms ' + F2(r['median rms']),
                     {anchor:'start', c:COL.grey, fs:.24}));
        sh.push(fitT(6.40, y + .22, 'V − mean_a Q = ' + F2(r['mean (V head - mean_a Q)']),
                     {anchor:'start', c:col, fs:.24}));
        if (k === 1)
          sh.push(fitT(6.40, y - .12, {zh:'seed 之間差 ' + F2(r['spread of that over seeds']),
                                       en:'spread over seeds ' + F2(r['spread of that over seeds'])},
                       {anchor:'start', c:COL.grey, fs:.22}));
      });
    } else {
      PER.forEach((r, i) => {
        const y = 1.55 + i * .85;
        const best = Math.min.apply(null, PER.map(q => q['median rms']));
        const col = r['median rms'] === best ? COL.tealL : COL.grey;
        sh.push(fitT(4.35, y + .28, r.sampling, {anchor:'end', c:col, fs:.25}));
        const w = Math.max(.10, 3.0 * r['median rms'] / Math.max.apply(null, PER.map(q => q['median rms'])));
        sh.push(S.r(4.50, y, w, .52, r['median rms'] === best ? 'ok' : 'idle', null));
        sh.push(fitT(4.50 + w + .14, y + .28, F2(r['median rms']) + '  (sem ' + F2(r.sem) + ')',
                     {anchor:'start', c:col, fs:.24}));
      });
      if (k === 1){
        TREE.forEach((r, i) => {
          const x = 1.05 + i * 1.75;
          const faster = r['us per batch of 32, tree'] < r['us per batch, re-adding every priority'];
          sh.push(fitT(x + .80, 4.45, String(r['buffer size']), {c:COL.orangeL, fs:.23}));
          sh.push(fitT(x + .80, 4.78, 'tree ' + F0(r['us per batch of 32, tree']) + ' us',
                       {c:faster ? COL.tealL : COL.grey, fs:.21}));
          sh.push(fitT(x + .80, 5.08, 're-add ' + F0(r['us per batch, re-adding every priority']) + ' us',
                       {c:faster ? COL.grey : COL.red, fs:.21}));
        });
      }
    }
    F.push({shapes:caps(sh, {cap:duel
            ? {zh:'同一個 Q，兩種寫法；只有一種把 V 釘住',
               en:'the same Q, two ways of writing it; only one pins V'}
            : {zh:'左邊是準確度，下面是 Day 29 的 segment tree 要花多久',
               en:'accuracy above, and what Day 29\'s segment tree costs below'}}),
            line:duel ? 2 : 5, view:VIEW,
            panels:duel
              ? [{lbl:'pinned', chips:[chip(F2(DUEL[0]['mean (V head - mean_a Q)']), 'ok')]},
                 {lbl:'loose', chips:[chip(F2(DUEL[1]['mean (V head - mean_a Q)']), 'bad')]},
                 {lbl:'drift', chips:[chip(F2(DUEL[1]['spread of that over seeds']), 'bad')]}]
              : [{lbl:'uniform', chips:[chip(F2(PER[0]['median rms']), 'ok')]},
                 {lbl:'prioritised', chips:[chip(F2(PER[1]['median rms']), 'idle')]},
                 {lbl:'no IS weights', chips:[chip(F2(PER[2]['median rms']), 'idle')]}],
            msg:duel
              ? (k === 0
                 ? {zh:'把 Q 拆成「這一格值多少」加上「每個動作比平均好多少」。問題是這個拆法不唯一：V 加 5、每個 A 減 5，Q 一模一樣。減掉平均就把它釘住了——而那一欄的 0.00 是**公式造成的，不是學出來的**。',
                    en:'Split Q into "what this square is worth" plus "how much better each action is". The split is not unique: add 5 to V and subtract 5 from every advantage and Q is identical. Subtracting the mean pins it - and that 0.00 column is **arithmetic, not something the network learned**.'}
                 : {zh:'不減平均的話，兩個頭怎麼分那個值就看梯度心情：V − mean_a Q 落在 ' + F2(DUEL[1]['mean (V head - mean_a Q)']) + ' 附近、seed 之間差 ' + F2(DUEL[1]['spread of that over seeds']) + '。準確度那一欄分不出高下（' + F2(DUEL[1]['median rms']) + ' 對 ' + F2(DUEL[0]['median rms']) + '，標準誤比差距還大），而問題本來就不是準確度是**可辨識性**：**沒有任何警告——直到有人把 V 那一頭當成「這個狀態有多好」在讀。**',
                    en:'Without the subtraction the two heads split the value however the gradients leave them: V - mean_a Q sits around ' + F2(DUEL[1]['mean (V head - mean_a Q)']) + ' and moves by ' + F2(DUEL[1]['spread of that over seeds']) + ' between seeds. The accuracy column does not separate (' + F2(DUEL[1]['median rms']) + ' against ' + F2(DUEL[0]['median rms']) + ', with standard errors larger than the gap) - and accuracy was never the problem. **Identifiability is: nothing warns you, until somebody reads the V head as "how good is this state".**'})
              : (k === 0
                 ? {zh:'優先取樣的想法是「往 TD 誤差大的地方多抽」。但這就改掉了 loss 當初定義在哪個分布上，所以要用 (1 / N p)^β 的權重補回來（β 從 0.4 退火到 1）。三列的中位數是 ' + F2(PER[0]['median rms']) + '、' + F2(PER[1]['median rms']) + '、' + F2(PER[2]['median rms']) + '——**均勻 replay 兩個統計量都最好**，對「忘了權重」那列的平均差 2.41、合併標準誤 1.15（2.1 倍），方向對優先取樣不利。',
                    en:'Prioritised replay means "draw more often where the TD error is big". That changes the distribution the loss was defined over, so the weight (1 / N p)^beta puts it back, with beta annealed from 0.4 to 1. The three medians are ' + F2(PER[0]['median rms']) + ', ' + F2(PER[1]['median rms']) + ' and ' + F2(PER[2]['median rms']) + ' - **uniform replay is the best of the three**, and on the means the gap to the row that forgets the weights is 2.41 against a pooled standard error of 1.15, or 2.1x: pointing the wrong way for prioritisation.'}
                 : {zh:'所以第三列（忘了補權重）的分數**完全不構成「可以不用補」的理由**——補的是你在最小化哪一個函數，一個 48 格世界的分數看不見這件事。下面是 segment tree：**看形狀不要看格子**，樹那一欄對 n 幾乎是平的（那就是 log），重算那一欄跟著 n 長，這一次的交叉落在十萬到五十萬之間。',
                    en:'So the third row looking fine is **not** an argument for dropping the correction - the correction is about which function you are minimising, and a score on a 48-square world cannot see that. Below is the segment tree: **read the shape, not the cells**. The tree column is roughly flat in n (that is the log), the re-adding column grows with n, and in this run they cross somewhere between a hundred thousand and half a million transitions.'})});
  });
  return F.list;
}

/* ================================================= tab 7: loss vs policy */
const CODE_PVE = [
  'q = net.q(FEATS)',
  'agree = mean(q[LIVE].argmax(1) == Q_STAR[LIVE].argmax(1))',
  'path  = greedy_path(net)        # walk it and see what happens'
];
function pveFrames(){
  const F = new Frames();
  const errs = PVE.map(r => r['rms vs Q*']);
  const agree = PVE.map(r => parseFloat(r['greedy actions that match']));
  const x0 = 1.80, x1 = 8.40, y0 = 4.70, hh = 2.90;
  const amin = Math.min.apply(null, agree), amax = Math.max.apply(null, agree);
  const emin = Math.min.apply(null, errs), emax = Math.max.apply(null, errs);
  const px = a => x0 + (x1 - x0) * (a - amin + 5) / (amax - amin + 10);
  const py = e => y0 - hh * (e - emin) / (emax - emin);
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'loss 跟策略只是鬆散相關', en:'the loss and the policy are only loosely coupled'},
                 {c:COL.tealL, fs:.30}));
    sh.push(S.e(x0, y0, x1, y0, {s:'idle', arrow:false, w:.03}));
    sh.push(S.e(x0, y0, x0, y0 - hh, {s:'idle', arrow:false, w:.03}));
    PVE.forEach((r, i) => {
      const ok = r['greedy walk'] === 'reached the goal';
      if (k === 0 && !ok) return;
      sh.push(S.c(px(agree[i]), py(errs[i]), .11, ok ? 'ok' : 'bad', null));
      sh.push(fitT(px(agree[i]), py(errs[i]) - .30, 'seed ' + r.seed,
                   {c:ok ? COL.tealL : COL.red, fs:.20}));
      if (!ok) sh.push(fitT(px(agree[i]), py(errs[i]) + .38,
                            {zh:'走不到終點', en:'never finished'},
                            {c:COL.red, fs:.21}));
    });
    sh.push(fitT((x0 + x1) / 2, y0 + .34, {zh:'動作跟最佳策略一致的比例', en:'share of squares whose greedy action matches Q*'},
                 {c:COL.grey, fs:.23}));
    sh.push(fitT(1.10, 2.6, {zh:'對 Q* 的 rms', en:'rms against Q*'},
                 {anchor:'start', c:COL.grey, fs:.23}));
    const loose = PVE.reduce((a, b) => parseFloat(a['greedy actions that match']) <=
                             parseFloat(b['greedy actions that match']) ? a : b);
    const bad = PVE.filter(r => r['greedy walk'] !== 'reached the goal');
    F.push({shapes:caps(sh, {cap:{zh:'同一個設定、' + PVE.length + ' 個 seed',
                                  en:'the same recipe, ' + PVE.length + ' seeds'}}),
            line:2, view:VIEW,
            panels:[{lbl:'best rms', chips:[chip(F2(Math.min.apply(null, errs)), 'ok')]},
                    {lbl:'worst rms', chips:[chip(F2(Math.max.apply(null, errs)), 'idle')]},
                    {lbl:'stuck', chips:[chip(bad.length + '/' + PVE.length, bad.length ? 'bad' : 'ok')]}],
            msg:k === 0
              ? {zh:'策略是對 Q 取 argmax，而貪婪走法只會經過十幾格。所以 seed ' + loose.seed + ' 只有 ' + loose['greedy actions that match'] + ' 的格子選對動作，照樣走出 13 步的最佳路線——**動作對不對，跟「哪些格子對」不是同一件事**。',
                 en:'The policy is an argmax of Q and the greedy walk visits about a dozen squares. So seed ' + loose.seed + ' gets only ' + loose['greedy actions that match'] + ' of the squares right and still walks the optimal 13-step route - **being right everywhere is not what the walk needs**.'}
              : (bad.length
                 ? {zh:'反過來也成立：seed ' + bad[0].seed + ' 的 rms 只有 ' + F2(bad[0]['rms vs Q*']) + '，走起來卻永遠到不了終點（' + bad.length + '/' + PVE.length + '）。**loss 曲線看不出你拿到的是哪一種**——要用走的才知道。',
                    en:'The other direction holds too: seed ' + bad[0].seed + ' has an error of only ' + F2(bad[0]['rms vs Q*']) + ' and its walk never reaches the goal (' + bad.length + ' of ' + PVE.length + '). **A loss curve cannot tell you which of these you have** - the policy has to be walked.'}
                 : {zh:'這一批 seed 全部走得到終點，但那也不是 loss 告訴你的——是走出來的。',
                    en:'Every seed in this batch finishes, and the loss curve is not what told you so - walking it is.'})});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'DQN：把表格換成函數之後，要補的五個洞',
         en:'DQN: the five repairs that keep Q-learning alive inside a neural network'},
  sub:{zh:'同一條 loss，三個東西同時壞掉，五個零件各補一個症狀',
       en:'one loss, three things breaking together, five repairs aimed at the symptoms'},
  tabs:[
    {id:'swap', label:{zh:'表格換函數', en:'table to function'},
     stage:{zh:'一格一個數字 vs 一段描述', en:'one number per cell against a description'},
     view:VIEW, code:CODE_FEAT, build:swapFrames,
     idea:{zh:'網路參數比表格還多 ' + TV.ratio + ' 倍；換過去是為了讓格子互相牽動，不是為了省空間。',
           en:'The network has ' + TV.ratio + 'x the table\'s numbers; the swap is for generalisation, not for space.'},
     legend:[['#3fe0dd', {zh:'貪婪走過的格子', en:'squares on the greedy walk'}],
             ['#ff5c5c', {zh:'懸崖', en:'the cliff'}]]},
    {id:'triad', label:{zh:'deadly triad', en:'the deadly triad'},
     stage:{zh:'七個狀態就能讓權重跑掉', en:'seven states are enough to diverge'},
     view:VIEW, code:CODE_BAIRD, build:triadFrames,
     idea:{zh:'bootstrap＋函數近似＋off-policy 資料；答案是 0，權重卻跑到 ' + F0(BAIRD_OFF['largest weight']) + '。',
           en:'Bootstrapping, approximation and off-policy data: the answer is 0 and the weights reach ' + F0(BAIRD_OFF['largest weight']) + '.'},
     legend:[['#ff5c5c', {zh:'off-policy', en:'off-policy'}], ['#3fe0dd', {zh:'on-policy', en:'on-policy'}]]},
    {id:'replay', label:{zh:'replay buffer', en:'replay buffer'},
     stage:{zh:'一條路 vs 一份樣本', en:'a walk against a sample'},
     view:VIEW, code:CODE_REPLAY, build:replayFrames,
     idea:{zh:'連續 32 步只碰 ' + CORR['distinct squares in 32 consecutive'] + ' 格，抽 32 筆碰 ' + CORR['distinct squares in 32 sampled'] + ' 格。',
           en:'32 consecutive steps touch ' + CORR['distinct squares in 32 consecutive'] + ' squares; 32 draws touch ' + CORR['distinct squares in 32 sampled'] + '.'},
     legend:[['#3fe0dd', {zh:'抽樣', en:'sampled'}], ['#ff5c5c', {zh:'連續', en:'consecutive'}]]},
    {id:'ablation', label:{zh:'一次加一個零件', en:'one repair at a time'},
     stage:{zh:'對著精確的 Q* 打分', en:'scored against the exact Q*'},
     view:VIEW, code:CODE_ABL, build:ablFrames,
     idea:{zh:'先讀「炸開」那一欄：' + ABLBY['plain Q-learning, no replay, no target']['runs over 50'] + ' → ' + ABLBY['+ replay buffer']['runs over 50'] + ' → ' + ABLBY['+ target network']['runs over 50'] + '（共 ' + SEEDS + ' 次）。',
           en:'Read the blow-up column first: ' + ABLBY['plain Q-learning, no replay, no target']['runs over 50'] + ' then ' + ABLBY['+ replay buffer']['runs over 50'] + ' then ' + ABLBY['+ target network']['runs over 50'] + ' of ' + SEEDS + '.'},
     legend:[['#3fe0dd', {zh:'誤差小', en:'small error'}], ['#ff5c5c', {zh:'誤差上百', en:'error in the hundreds'}]]},
    {id:'over', label:{zh:'高估', en:'overestimation'},
     stage:{zh:'max 又一次相信雜訊', en:'the max believing noise again'},
     view:VIEW, code:CODE_OVER, build:overFrames,
     idea:{zh:'1,000 步時高估 ' + F1(OVER['DQN'][0][1]) + '，double Q 是 ' + F1(OVER['double DQN'][0][1]) + '。',
           en:'At 1,000 steps DQN overestimates by ' + F1(OVER['DQN'][0][1]) + ' against double Q\'s ' + F1(OVER['double DQN'][0][1]) + '.'},
     legend:[['#ff5c5c', 'DQN'], ['#3fe0dd', 'double DQN']]},
    {id:'extra', label:{zh:'dueling 與 PER', en:'dueling and PER'},
     stage:{zh:'形狀，與取樣', en:'a shape, and a sampling rule'},
     view:VIEW, code:CODE_DUEL, build:extraFrames,
     variants:[{zh:'dueling', en:'dueling'}, {zh:'prioritised replay', en:'prioritised replay'}],
     idea:{zh:'兩個都在這個世界上沒幫上忙；但「為什麼要有它們」是可以量的。',
           en:'Neither helps in this world - but what each one is *for* can still be measured.'},
     legend:[['#3fe0dd', {zh:'釘住／最好的一列', en:'pinned / best row'}],
             ['#ff5c5c', {zh:'沒釘住', en:'not pinned'}]]},
    {id:'policy', label:{zh:'loss 不是策略', en:'the loss is not the policy'},
     stage:{zh:'同一個設定，' + PVE.length + ' 個 seed', en:'the same recipe, ' + PVE.length + ' seeds'},
     view:VIEW, code:CODE_PVE, build:pveFrames,
     idea:{zh:'' + PVE.length + ' 個 seed 裡，有的只對一半格子卻走出最佳路線，有的 rms 很小卻走不到終點。',
           en:'Among ' + PVE.length + ' seeds, some get half the squares wrong and still walk the optimal route; some have a tiny error and never finish.'},
     legend:[['#3fe0dd', {zh:'走到終點', en:'reached the goal'}],
             ['#ff5c5c', {zh:'走不到', en:'never finished'}]]}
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
