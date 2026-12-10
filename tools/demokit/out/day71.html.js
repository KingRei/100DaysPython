// DAY: 71
// TITLE_ZH: 強化學習的環境介面：把任務變成可以一直重練的迴圈
// TITLE_EN: The environment interface: turning a task into a loop an agent can practise on
// SUB_ZH: 教狗狗坐下：牠做一件事、你決定值不值一塊零食、牠就多做拿得到零食的事——強化學習就是把這個迴圈寫下來，而今天講的是發零食的那個東西。在任何學習演算法之前先有一個介面：reset 給狀態、step 給獎勵與下一個狀態，然後用**兩個**布林值說清楚「為什麼停下來」。這一天把這個介面量出來：把 terminated 跟 truncated 併成一個 done，start state 的價值會連正負號都反過來；而 rollout 的另一半是形狀——N 個環境一起走才有 batch 可以餵給 policy，autoreset、落後者、時間軸則是這個 batch 自己帶來的三個坑。
// SUB_EN: Teaching a dog to sit: it acts, you decide whether that deserved a treat, and it does more of whatever earns treats - reinforcement learning is that loop written down, and this day is about the thing handing out the treats. Before any learning algorithm there is an interface: reset gives a state, step gives a reward and the next one, and **two** booleans say why the episode stopped. This day measures what that interface decides - merging terminated and truncated flips the sign of the start state's value - and the other half is shape: N environments stepped together are what makes a batch, and autoreset, stragglers and the time axis are the three potholes that batch brings with it.
// FOLDER: day%2071%20-%20environment%20interfaces%20and%20vectorized%20rollout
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
const SIZE = 5;
const GOAL = [4, 4];
const WALLS = [[1, 1], [1, 2], [3, 2], [3, 3]];
const GAMMA = 0.95;
const STEP_COST = -0.04;
const TIME_LIMIT = 30;
const EXACT = [[0, 0, 0.0651], [0, 1, 0.1075], [0, 2, 0.2368], [0, 3, 0.4043], [0, 4, 0.5162], [1, 0, 0.136], [1, 3, 0.4912], [1, 4, 0.63], [2, 0, 0.276], [2, 1, 0.3311], [2, 2, 0.3773], [2, 3, 0.5429], [2, 4, 0.772], [3, 0, 0.3962], [3, 1, 0.4465], [3, 4, 0.9412], [4, 0, 0.5321], [4, 1, 0.6505], [4, 2, 0.8037], [4, 3, 0.9448], [4, 4, 0.0]];
const EP_TERM = [{"state": [0, 0], "reward": null, "te": false, "tr": false, "t": 0}, {"state": [1, 0], "reward": -0.04, "te": false, "tr": false, "t": 1}, {"state": [2, 0], "reward": -0.04, "te": false, "tr": false, "t": 2}, {"state": [2, 0], "reward": -0.04, "te": false, "tr": false, "t": 3}, {"state": [2, 1], "reward": -0.04, "te": false, "tr": false, "t": 4}, {"state": [3, 1], "reward": -0.04, "te": false, "tr": false, "t": 5}, {"state": [4, 1], "reward": -0.04, "te": false, "tr": false, "t": 6}, {"state": [4, 2], "reward": -0.04, "te": false, "tr": false, "t": 7}, {"state": [4, 3], "reward": -0.04, "te": false, "tr": false, "t": 8}, {"state": [4, 3], "reward": -0.04, "te": false, "tr": false, "t": 9}, {"state": [4, 4], "reward": 1.0, "te": true, "tr": false, "t": 10}];
const EP_TRUNC = [{"state": [0, 0], "reward": null, "te": false, "tr": false, "t": 0}, {"state": [1, 0], "reward": -0.04, "te": false, "tr": false, "t": 1}, {"state": [2, 0], "reward": -0.04, "te": false, "tr": false, "t": 2}, {"state": [2, 0], "reward": -0.04, "te": false, "tr": false, "t": 3}, {"state": [2, 1], "reward": -0.04, "te": false, "tr": false, "t": 4}, {"state": [3, 1], "reward": -0.04, "te": false, "tr": false, "t": 5}, {"state": [4, 1], "reward": -0.04, "te": false, "tr": false, "t": 6}, {"state": [4, 2], "reward": -0.04, "te": false, "tr": false, "t": 7}, {"state": [4, 3], "reward": -0.04, "te": false, "tr": true, "t": 8}];
const TRUNC = [{"time_limit": 10, "truncated_share": 0.852, "err_correct": 0.0219, "err_bug": 0.3733, "start_correct": 0.0766, "start_bug": -0.2163, "start_exact": 0.0651}, {"time_limit": 30, "truncated_share": 0.029, "err_correct": 0.0103, "err_bug": 0.0097, "start_correct": 0.0658, "start_bug": 0.0578, "start_exact": 0.0651}, {"time_limit": 100, "truncated_share": 0.0, "err_correct": 0.0156, "err_bug": 0.0156, "start_correct": 0.0658, "start_bug": 0.0658, "start_exact": 0.0651}];
const COUP = [{"streams": "separate streams", "mean_abs_err": 0.0156, "start_estimate": 0.0658, "start_exact": 0.0651}, {"streams": "policy and env share a seed", "mean_abs_err": 0.0756, "start_estimate": 0.155, "start_exact": 0.0651}];
const SEED_SAME = {"identical_replay": true, "steps": 60, "states_recorded": 64};
const SEED_ROWS = [{"seeding": "one seed for all 8 envs", "distinct_states_visited": 16, "identical_envs": true}, {"seeding": "a different seed per env", "distinct_states_visited": 20, "identical_envs": false}];
const WRAP = [{"order": "scale(10) then clip to [-1, 1]", "goal_reward": 1.0, "step_cost": -0.4, "reward_per_episode": -5.127, "share_clipped": 0.06}, {"order": "clip to [-1, 1] then scale(10)", "goal_reward": 10.0, "step_cost": -0.4, "reward_per_episode": 3.603, "share_clipped": 0.0}];
const BATCH = [{"envs": 1, "policy_forward_passes": 10000, "obs_batch": "(1, 2)", "env_steps_per_call": 1}, {"envs": 4, "policy_forward_passes": 2500, "obs_batch": "(4, 2)", "env_steps_per_call": 4}, {"envs": 16, "policy_forward_passes": 625, "obs_batch": "(16, 2)", "env_steps_per_call": 16}, {"envs": 64, "policy_forward_passes": 157, "obs_batch": "(64, 2)", "env_steps_per_call": 64}];
const STRAG = [{"envs": 4, "work_units": 12014, "lockstep_units": 18944, "idle_share": 0.366, "slowest_per_step": 2.368}, {"envs": 16, "work_units": 47672, "lockstep_units": 95296, "idle_share": 0.5, "slowest_per_step": 2.978}, {"envs": 64, "work_units": 192260, "lockstep_units": 384000, "idle_share": 0.499, "slowest_per_step": 3.0}];
const AUTO = {"transitions": 3200, "corrupted": 264, "share": 0.0825, "terminated_cases": 37, "truncated_cases": 227, "terminated_error": 0.0618, "truncated_error": 0.5098, "worst_error": 0.8357};
const TIMELINE = {"n": 6, "steps": 26, "ends": [[5, 7, "terminated"], [1, 8, "terminated"], [0, 9, "terminated"], [4, 9, "terminated"], [2, 11, "truncated"], [3, 11, "truncated"], [5, 16, "terminated"], [1, 20, "truncated"], [0, 21, "truncated"], [4, 21, "truncated"], [2, 23, "truncated"], [3, 23, "truncated"]], "transitions": 156, "ended": 12};
const RET = {"entries": 256, "boundaries": 14, "entries_wrong": 167, "share_wrong": 0.652, "max_abs_diff": 0.5264, "buffer_shape": "(32, 8)", "flat_shape": "(256,)"};
const CURVE = {"col": 4, "masked": [0.3344, 0.3942, 0.457, 0.5232, 0.5928, 0.6661, 0.7433, 0.8245, 0.91, 1.0, 0.2777, 0.3344, 0.3942, 0.457, 0.5232, 0.5928, 0.6661, 0.7433, 0.8245, 0.91, 1.0, 0.2777, 0.3344, 0.3942, 0.457, 0.5232, 0.5928, 0.6661, 0.7433, 0.8245, 0.91, 1.0], "leaky": [0.5953, 0.6688, 0.7461, 0.8274, 0.9131, 1.0032, 1.0982, 1.1981, 1.3032, 1.4139, 0.4357, 0.5007, 0.5692, 0.6413, 0.7171, 0.797, 0.881, 0.9695, 1.0626, 1.1606, 1.2638, 0.2777, 0.3344, 0.3942, 0.457, 0.5232, 0.5928, 0.6661, 0.7433, 0.8245, 0.91, 1.0], "done": [9, 20, 31]};

/* ---------------------------------------------------- shared grid drawing */
const CELL = .58, GX = .55, GY = 1.05;
const isWall = (r, c) => WALLS.some(w => w[0] === r && w[1] === c);
const isGoal = (r, c) => r === GOAL[0] && c === GOAL[1];
const cx = c => GX + c * CELL + CELL / 2;
const cy = r => GY + r * CELL + CELL / 2;
const EXACTV = {};
EXACT.forEach(e => { EXACTV[e[0] + ',' + e[1]] = e[2]; });

function drawGrid(sh, ox){
  const dx = ox || 0;
  for (let r = 0; r < SIZE; r++) for (let c = 0; c < SIZE; c++){
    const st = isWall(r, c) ? 'ghost' : (isGoal(r, c) ? 'ok' : 'idle');
    sh.push(S.r(GX + dx + c * CELL, GY + r * CELL, CELL - .04, CELL - .04, st, null));
    if (isGoal(r, c)) sh.push(fitT(cx(c) + dx, cy(r), {zh:'終點', en:'goal'},
                                   {c:COL.tealL, fs:.20}));
  }
  return sh;
}
function drawPath(sh, path, upto, st, ox){
  const dx = ox || 0;
  for (let i = 1; i <= upto && i < path.length; i++){
    const a = path[i - 1].state, b = path[i].state;
    if (a[0] === b[0] && a[1] === b[1]) continue;
    sh.push(S.e(cx(a[1]) + dx, cy(a[0]), cx(b[1]) + dx, cy(b[0]),
                {s:st, arrow:false, w:.07}));
  }
  const cur = path[Math.min(upto, path.length - 1)].state;
  sh.push(S.c(cx(cur[1]) + dx, cy(cur[0]), .14, st, null));
  return sh;
}

/* ================================================ tab 1: the five values */
const CODE_STEP = [
  'def step(self, a):',
  '    self.t += 1',
  '    nxts, ps = zip(*transition(self.s, a))',
  '    self.s = self.rng.choices(nxts, weights=ps)[0]',
  '    terminated = self.s == GOAL',
  '    truncated = (not terminated) and self.t >= self.time_limit',
  '    reward = GOAL_REWARD if terminated else STEP_COST',
  '    return self.s, reward, terminated, truncated, {\'t\': self.t}'
];
function stepFrames(){
  const F = new Frames();
  EP_TRUNC.forEach((st, i) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一次 step，環境回答五件事',
                            en:'one step, and the five things the env answers'},
                 {c:COL.tealL, fs:.30}));
    drawGrid(sh);
    drawPath(sh, EP_TRUNC, i, i === EP_TRUNC.length - 1 ? 'hot' : 'ok');
    side(sh, 4.35, 1.35, [
      [{zh:'obs        (' + st.state + ')', en:'obs        (' + st.state + ')'}, COL.pale, .28],
      [{zh:'reward     ' + (st.reward == null ? '-' : st.reward.toFixed(2)),
        en:'reward     ' + (st.reward == null ? '-' : st.reward.toFixed(2))}, COL.pale, .28],
      [{zh:'terminated ' + st.te, en:'terminated ' + st.te}, st.te ? COL.orangeL : COL.grey, .28],
      [{zh:'truncated  ' + st.tr, en:'truncated  ' + st.tr}, st.tr ? COL.red : COL.grey, .28],
      [{zh:'info       t = ' + st.t, en:'info       t = ' + st.t}, COL.grey, .26]
    ], .52);
    const last = i === EP_TRUNC.length - 1;
    F.push({shapes:caps(sh, {cap:{zh:'time_limit = ' + (EP_TRUNC.length - 1) + '，走到就 truncated',
                                  en:'time_limit = ' + (EP_TRUNC.length - 1) + ', and the clock stops it'}}),
            line:last ? 5 : 3, view:VIEW,
            panels:[{lbl:'t', chips:[chip(String(st.t), last ? 'hot' : 'ok')]},
                    {lbl:'state', chips:[chip('(' + st.state + ')', 'ok')]}],
            msg:st.reward == null
              ? {zh:'`reset()` 回傳的是起點與一個 `info`，還沒有 reward——獎勵是「做了一個動作之後」才有的東西。agent 站在 (' + st.state + ')，時鐘 t = 0。',
                 en:'`reset()` hands back a starting state and an `info`, and no reward yet - a reward is something that exists only after an action. The agent is on (' + st.state + ') with the clock at t = 0.'}
              : last
              ? {zh:'**停下來了，但世界沒有結束。** `terminated` 是假、`truncated` 是真：時鐘到了而已，agent 還站在 (' + st.state + ')，那個格子的真實價值是 ' + EXACTV[st.state] + '。把這兩個布林值併成一個 `done`，就等於宣告那個價值是 0——下一頁量這件事值多少。',
                 en:'**It stopped, but the world did not end.** `terminated` is False and `truncated` is True: the clock ran out, and the agent is still standing on (' + st.state + '), a square genuinely worth ' + EXACTV[st.state] + '. Merging the two booleans into one `done` declares that value to be zero - the next tab prices that.'}
              : {zh:'第 ' + st.t + ' 步：獎勵 ' + st.reward.toFixed(2) + '，兩個布林值都是 False，所以這一步只是普通的一步。注意**狀態不一定會變**——滑一下撞到牆或邊界就留在原地，這也是一步、也要付 ' + STEP_COST + '。',
                 en:'Step ' + st.t + ': reward ' + st.reward.toFixed(2) + ', both booleans False, so this is an ordinary step. Note the state does not have to change - a slip into a wall or an edge leaves the agent where it was, and that still costs ' + STEP_COST + '.'}});
  });
  return F.list;
}

/* ============================================ tab 2: two ways to end */
const CODE_END = [
  'if terminated:',
  '    target = rew',
  'elif truncated and not bootstrap_on_truncation:',
  '    target = rew                            # the bug',
  'else:',
  '    target = rew + GAMMA * V[nxt]',
  'V[s] += alpha * (target - V[s])'
];
function endFrames(){
  const F = new Frames();
  const which = curV() === 0 ? EP_TERM : EP_TRUNC;
  const term = curV() === 0;
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, term
      ? {zh:'走到終點：terminated', en:'reached the goal: terminated'}
      : {zh:'時鐘到了：truncated', en:'the clock ran out: truncated'},
      {c:term ? COL.tealL : COL.orangeL, fs:.30}));
    drawGrid(sh);
    drawPath(sh, which, k === 0 ? 1 : which.length - 1, term ? 'ok' : 'hot');
    const last = which[which.length - 1].state;
    const v = EXACTV[last];
    side(sh, 4.35, 1.45, [
      [{zh:'結束於 (' + last + ')，第 ' + which[which.length - 1].t + ' 步',
        en:'ends at (' + last + ') on step ' + which[which.length - 1].t}, COL.pale, .27],
      [{zh:'那一格的真實價值 V = ' + (term ? '0（吸收態）' : v),
        en:'true value of that square: ' + (term ? '0 (absorbing)' : v)}, COL.grey, .26],
      [{zh:'正確的 target = ' + (term ? 'r' : 'r + ' + GAMMA + ' x ' + v),
        en:'correct target = ' + (term ? 'r' : 'r + ' + GAMMA + ' x ' + v)},
       term ? COL.tealL : COL.orangeL, .28]
    ], .55);
    if (k === 1 && !term){
      sh.push(fitT(4.35, 3.25, {zh:'併成一個 done 的 target = r（少了 ' +
                                   (GAMMA * v).toFixed(3) + '）',
                                en:'merged into one done: target = r (missing ' +
                                   (GAMMA * v).toFixed(3) + ')'},
                   {anchor:'start', c:COL.red, fs:.27}));
    }
    F.push({shapes:caps(sh, {cap:term
            ? {zh:'到了終點，未來真的是 0', en:'at the goal the future really is zero'}
            : {zh:'時鐘停了，世界沒停', en:'the clock stopped; the world did not'}}),
            line:term ? 1 : (k === 1 ? 3 : 5), view:VIEW,
            panels:[{lbl:'ending', chips:[chip(term ? 'terminated' : 'truncated', term ? 'ok' : 'hot')]},
                    {lbl:'bootstrap', chips:[chip(term ? 'none' : (GAMMA * v).toFixed(3), term ? 'idle' : 'hot')]}],
            msg:term
              ? {zh:'這一條走到了終點，`terminated=True`。這時候丟掉 `gamma * V(s\')` 是**對的**：終點是吸收態，後面沒有東西了，target 就是 r 本身。兩種結束方式裡只有這一種可以這樣做。',
                 en:'This episode reached the goal, so `terminated=True`. Dropping `gamma * V(s\')` here is **correct**: the goal is absorbing, there is no future, and the target is just r. Of the two ways to end, only this one earns that.'}
              : (k === 0
                ? {zh:'這一條在第 ' + which[which.length - 1].t + ' 步被時鐘切斷。agent 停在 (' + last + ')，那是離終點只差一格的位置，真實價值 ' + v + '。',
                   en:'This one is cut off by the clock on step ' + which[which.length - 1].t + '. The agent is standing on (' + last + '), one square from the goal, genuinely worth ' + v + '.'}
                : {zh:'**兩個 target 差了 ' + (GAMMA * v).toFixed(3) + '。** 正確的寫法把 `gamma * V(s\')` 加回去；併成一個 `done` 的寫法等於說「停在終點旁邊跟掉進陷阱一樣」。這個差會沿著 TD 更新往回傳，傳到整張價值表上。',
                   en:'**The two targets differ by ' + (GAMMA * v).toFixed(3) + '.** The correct line puts `gamma * V(s\')` back; merging into one `done` says that standing next to the goal is worth the same as falling into a pit. That gap propagates backwards through every TD update.'}
                )});
  });
  return F.list;
}

/* ============================================ tab 3: what the merge costs */
const CODE_COST = [
  'def exact_values():',
  '    """V(s) for that policy, solved rather than sampled: (I - gamma P) V = r."""',
  '    ...',
  '    V = np.linalg.solve(np.eye(n) - GAMMA * P, r)',
  '    return {s: float(V[SID[s]]) for s in S}',
  '',
  'ok, rate = td_prediction(episodes, bootstrap_on_truncation=True,',
  '                         time_limit=tl)',
  'bad, _ = td_prediction(episodes, bootstrap_on_truncation=False,',
  '                       time_limit=tl)'
];
function costFrames(){
  const F = new Frames();
  TRUNC.forEach((r, i) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'拿「解出來的」價值當尺',
                            en:'priced against a value function solved exactly'},
                 {c:COL.tealL, fs:.30}));
    const top = Math.max.apply(null, TRUNC.map(x => x.err_bug));
    TRUNC.forEach((q, j) => {
      const y = 1.45 + j * 1.05, active = j === i;
      sh.push(fitT(2.25, y + .28, {zh:'time_limit ' + q.time_limit,
                                   en:'time limit ' + q.time_limit},
                   {anchor:'end', c:active ? COL.tealL : COL.grey, fs:.26}));
      [['err_correct', 'ok'], ['err_bug', 'bad']].forEach((spec, k) => {
        const bw = Math.max(.08, 3.1 * q[spec[0]] / top);
        sh.push(S.r(2.40, y + k * .34, bw, .30, active ? spec[1] : 'idle', null));
        sh.push(fitT(2.52 + bw, y + k * .34 + .15, R3(q[spec[0]]),
                     {anchor:'start', c:active ? (k ? COL.red : COL.tealL) : COL.grey,
                      fs:.23}));
      });
      sh.push(fitT(9.5, y + .28, PCT(q.truncated_share) + (i === j ? ' truncated' : ''),
                   {anchor:'end', c:active ? COL.orangeL : COL.grey, fs:.23}));
    });
    side(sh, 1.0, 4.95, [
      [{zh:'V(start)   真值 ' + R3(r.start_exact) + '    bootstrap ' + R3(r.start_correct) +
            '    併成 done ' + R3(r.start_bug),
        en:'V(start)   exact ' + R3(r.start_exact) + '    bootstrapped ' + R3(r.start_correct) +
            '    merged ' + R3(r.start_bug)},
       r.start_bug < 0 ? COL.red : COL.pale, .27]
    ], .5);
    F.push({shapes:caps(sh, {cap:{zh:'teal＝正確地 bootstrap，紅＝把 truncated 當成世界結束',
                                  en:'teal = bootstrap on truncation, red = treat it as the end of the world'}}),
            line:i === 0 ? 3 : 8, view:VIEW,
            panels:[{lbl:'truncated', chips:[chip(PCT(r.truncated_share), r.truncated_share > .5 ? 'hot' : 'idle')]},
                    {lbl:'err x', chips:[chip((r.err_bug / r.err_correct).toFixed(1) + 'x',
                                              r.err_bug / r.err_correct > 2 ? 'bad' : 'idle')]}],
            msg:r.truncated_share > .5
              ? {zh:'**time_limit ' + r.time_limit + '：' + PCT(r.truncated_share) + ' 的 episode 被切斷，價值誤差從 ' + R3(r.err_correct) + ' 變成 ' + R3(r.err_bug) + '（' + (r.err_bug / r.err_correct).toFixed(0) + ' 倍）。** 比倍數更糟的是**正負號**：start state 的真值是 ' + R3(r.start_exact) + '，錯的版本讀出 ' + R3(r.start_bug) + '。一個走得到終點的策略，看起來像一個會輸的策略。',
                 en:'**Time limit ' + r.time_limit + ': ' + PCT(r.truncated_share) + ' of episodes are cut off and the value error goes from ' + R3(r.err_correct) + ' to ' + R3(r.err_bug) + ' (' + (r.err_bug / r.err_correct).toFixed(0) + 'x).** Worse than the factor is the **sign**: the start state is truly worth ' + R3(r.start_exact) + ' and the buggy version reads ' + R3(r.start_bug) + '. A policy that reaches the goal looks like one that loses.'}
              : r.truncated_share === 0
              ? {zh:'time_limit ' + r.time_limit + '：完全沒有 truncation，兩欄**逐位元相同**（不是四捨五入後一樣，是同一個 V）。**這就是為什麼這個 bug 活得下來**——它在 code review 時看不出來，等到有人把 episode 調短才會爆。',
                 en:'Time limit ' + r.time_limit + ': nothing is truncated at all and the two columns are **bit-identical** - not equal after rounding, the same V. **This is how the bug survives** - invisible in review, and it only shows up the day someone shortens the episode.'}
              : {zh:'time_limit ' + r.time_limit + '：只有 ' + PCT1(r.truncated_share) + ' 被切斷，誤差已經掉到雜訊等級（' + R3(r.err_correct) + ' 對 ' + R3(r.err_bug) + '，錯的版本這一輪甚至還小一點點）。**代價隨著時鐘咬得多緊而變**，不是一個固定的罰則。',
                 en:'Time limit ' + r.time_limit + ': only ' + PCT1(r.truncated_share) + ' truncated and the gap is already down at noise level (' + R3(r.err_correct) + ' against ' + R3(r.err_bug) + ' - the buggy run is even marginally better on this seed). **The cost scales with how hard the clock bites**, it is not a fixed penalty.'}});
  });
  return F.list;
}

/* ============================================ tab 4: seeds */
const CODE_SEED = [
  'def policy_rng(seed):',
  '    """The policy gets its own stream, and it must not be the same stream',
  '    the environment is using."""',
  '    return random.Random(seed * 1_000_003 + 17)',
  '',
  '# the bug this replaces:',
  '#   rng = random.Random(seed)          <- the policy',
  '#   env = GridWorld(seed=seed)         <- the world, same numbers'
];
function seedFrames(){
  const F = new Frames();
  // frame 0: identical copies
  let sh = [];
  sh.push(fitT(4.9, .80, {zh:'同一個種子給 8 個環境 = 一個環境抄 8 份',
                          en:'one seed for 8 copies is one copy, eight times'},
               {c:COL.tealL, fs:.30}));
  SEED_ROWS.forEach((r, i) => {
    const y = 1.60 + i * 1.30;
    sh.push(fitT(3.05, y + .30, r.seeding, {anchor:'end', c:COL.tealL, fs:.25}));
    const w = 4.2 * r.distinct_states_visited / 25;
    sh.push(S.r(3.20, y, w, .56, r.identical_envs ? 'bad' : 'ok', null));
    sh.push(fitT(3.32 + w, y + .30,
                 {zh:r.distinct_states_visited + ' 個不同的狀態',
                  en:r.distinct_states_visited + ' distinct states'},
                 {anchor:'start', c:r.identical_envs ? COL.red : COL.tealL, fs:.25}));
    sh.push(fitT(9.5, y + .30, {zh:'八個環境同格：' + r.identical_envs,
                                en:'all eight in one square: ' + r.identical_envs},
                 {anchor:'end', c:COL.grey, fs:.22}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'同一組動作、' + SEED_SAME.steps + ' 步、8 個環境',
                                en:'same policy, ' + SEED_SAME.steps + ' steps, 8 environments'}}),
          line:0, view:VIEW,
          panels:[{lbl:'replay', chips:[chip('identical: ' + SEED_SAME.identical_replay, 'ok')]},
                  {lbl:'steps', chips:[chip(String(SEED_SAME.steps), 'idle')]}],
          msg:{zh:'同一個種子跑兩次會得到**一模一樣的** ' + SEED_SAME.steps + ' 步，這是好事，是可重現性。但把同一個種子發給 8 個副本就不是了：它們一路保持同步，看到 ' + SEED_ROWS[0].distinct_states_visited + ' 個不同狀態而不是 ' + SEED_ROWS[1].distinct_states_visited + ' 個，最後八個還停在同一格。**一批一模一樣的副本不是一個 batch。**',
               en:'The same seed twice replays the same ' + SEED_SAME.steps + ' steps exactly - that is reproducibility and it is a feature. Handing that seed to 8 copies is not: they stay in lockstep, see ' + SEED_ROWS[0].distinct_states_visited + ' distinct states instead of ' + SEED_ROWS[1].distinct_states_visited + ', and finish in the same square. **A batch of identical copies is not a batch.**'}});
  // frame 1: coupled streams
  sh = [];
  sh.push(fitT(4.9, .80, {zh:'更隱形的那個：policy 跟環境共用一個種子',
                          en:'the subtler one: the policy and the world sharing a seed'},
               {c:COL.tealL, fs:.30}));
  const top = Math.max.apply(null, COUP.map(r => r.mean_abs_err));
  COUP.forEach((r, i) => {
    const y = 1.70 + i * 1.25;
    sh.push(fitT(3.35, y + .30, r.streams, {anchor:'end', c:COL.tealL, fs:.25}));
    const w = Math.max(.1, 3.4 * r.mean_abs_err / top);
    sh.push(S.r(3.50, y, w, .56, i ? 'bad' : 'ok', null));
    sh.push(fitT(3.62 + w, y + .30, 'mean err ' + R3(r.mean_abs_err),
                 {anchor:'start', c:i ? COL.red : COL.tealL, fs:.25}));
    sh.push(fitT(9.5, y + .30, 'V(start) ' + R3(r.start_estimate) +
                 '   exact ' + R3(r.start_exact), {anchor:'end', c:COL.grey, fs:.22}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'兩邊都 seed 了、兩邊都可重現，而世界已經不是同一個 MDP',
                                en:'both seeded, both reproducible, and no longer the same MDP'}}),
          line:3, view:VIEW,
          panels:[{lbl:'coupled', chips:[chip(R3(COUP[1].start_estimate), 'bad')]},
                  {lbl:'exact', chips:[chip(R3(COUP[1].start_exact), 'ok')]}],
          msg:{zh:'`random.Random(0)` 跑兩次會給出同一串數字。如果動作從其中一串抽、轉移從另一串抽，每一步讀到的是**同一個** uniform——兩者不再獨立，模擬出來的世界就不是紙上那個 MDP 了。start state 量出 ' + R3(COUP[1].start_estimate) + '，真值 ' + R3(COUP[1].start_exact) + '，**高了 ' + (COUP[1].start_estimate / COUP[1].start_exact).toFixed(1) + ' 倍**，而且沒有任何錯誤訊息、每次跑都一樣。這種 bug 只有「有一個算得出來的答案」才抓得到——這份程式的第一版就是這樣寫的。',
               en:'`random.Random(0)` twice gives the same numbers twice. Draw the action from one stream and the transition from the other and every step reads the **same** uniform: the two stop being independent and the simulated world is no longer the MDP on paper. The start state comes out at ' + R3(COUP[1].start_estimate) + ' against a true ' + R3(COUP[1].start_exact) + ', **' + (COUP[1].start_estimate / COUP[1].start_exact).toFixed(1) + 'x too high**, with no error and perfect reproducibility. Only an exact answer catches this - the first version of this file had exactly that bug.'}});
  return F.list;
}

/* ============================================ tab 5: wrapper order */
const CODE_WRAP = [
  'class ScaleReward(Wrapper):',
  '    def step(self, a):',
  '        o, r, te, tr, i = self.env.step(a)',
  '        return o, r * self.scale, te, tr, i',
  '',
  'class ClipReward(Wrapper):',
  '    def step(self, a):',
  '        o, r, te, tr, i = self.env.step(a)',
  '        self.seen += 1',
  '        c = min(self.hi, max(self.lo, r))',
  '        self.clipped += (c != r)',
  '        return o, c, te, tr, i'
];
function wrapFrames(){
  const F = new Frames();
  WRAP.forEach((r, i) => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'同樣兩個 wrapper，換個順序就是另一個函數',
                            en:'the same two wrappers, in the other order, are a different function'},
                 {c:COL.tealL, fs:.29}));
    WRAP.forEach((q, j) => {
      const y = 1.45 + j * 1.75, on = i === j;
      sh.push(fitT(.55, y, q.order, {anchor:'start', c:on ? COL.tealL : COL.grey, fs:.27}));
      [[{zh:'到終點的獎勵', en:'reward at the goal'}, q.goal_reward, q.goal_reward >= 10],
       [{zh:'每走一步', en:'cost of one step'}, q.step_cost, false]].forEach((spec, k) => {
        const x = .70 + k * 2.40;
        sh.push(S.r(x, y + .35, 2.2, .50, on ? (spec[2] ? 'ok' : 'idle') : 'ghost', null));
        sh.push(fitT(x + .12, y + .60, spec[0], {anchor:'start',
                     c:on ? COL.pale : COL.grey, fs:.22}));
        sh.push(fitT(x + 2.08, y + .60, (spec[1] > 0 ? '+' : '') + spec[1],
                     {anchor:'end', c:on ? COL.orangeL : COL.grey, fs:.25}));
      });
      sh.push(fitT(5.45, y + .60, {zh:'每回合總獎勵 ' + (q.reward_per_episode > 0 ? '+' : '') + q.reward_per_episode,
                                  en:'return per episode ' + (q.reward_per_episode > 0 ? '+' : '') + q.reward_per_episode},
                   {anchor:'start', c:on ? (q.reward_per_episode > 0 ? COL.tealL : COL.red) : COL.grey,
                    fs:.26}));
    });
    F.push({shapes:caps(sh, {cap:{zh:'同一個策略、同一個種子、同樣兩層 wrapper',
                                  en:'same policy, same seed, same two wrappers'}}),
            line:i === 0 ? 3 : 9, view:VIEW,
            panels:[{lbl:'goal', chips:[chip(String(r.goal_reward), r.goal_reward >= 10 ? 'ok' : 'bad')]},
                    {lbl:'return', chips:[chip(String(r.reward_per_episode),
                                               r.reward_per_episode > 0 ? 'ok' : 'bad')]}],
            msg:i === 0
              ? {zh:'**先放大再裁切**：終點的 +1 先變成 +10，再被裁回 **+1**，而每一步的成本是 ' + r.step_cost + '——唯一值錢的那個獎勵被壓成跟走路差不多。整回合算出來是 **' + r.reward_per_episode + '**。',
                 en:'**Scale, then clip**: the +1 at the goal becomes +10 and is then clipped back to **+1**, while a step costs ' + r.step_cost + ' - the only reward worth having is flattened to roughly the price of walking. The episode return comes out at **' + r.reward_per_episode + '**.'}
              : {zh:'**先裁切再放大**：裁切對 ±1 以內的值沒作用，所以終點保住 **+10**，整回合是 **+' + r.reward_per_episode + '**。agent、環境、種子、wrapper 全部一樣，只有 `ClipReward(ScaleReward(env))` 跟 `ScaleReward(ClipReward(env))` 的差別，**兩個答案正負號相反**。wrapper 是函數合成，順序就是演算法的一部分。',
                 en:'**Clip, then scale**: clipping does nothing to values already inside ±1, so the goal keeps **+10** and the episode returns **+' + r.reward_per_episode + '**. Same agent, same env, same seed, same wrappers - the only difference is `ClipReward(ScaleReward(env))` versus `ScaleReward(ClipReward(env))`, and **the two answers have opposite signs**. A wrapper stack is a composition, so its order is part of the algorithm.'}});
  });
  return F.list;
}

/* ============================================ tab 6: the batch */
const CODE_BATCH = [
  'def step(self, actions):',
  '    obs, rews, terms, truncs, infos = [], [], [], [], []',
  '    for e, a in zip(self.envs, actions):',
  '        o, r, te, tr, info = e.step(a)',
  '        if te or tr:',
  '            info = dict(info, final_observation=o,',
  '                        terminated=te, truncated=tr)',
  '            o = e.reset()[0]                 # autoreset: a new episode',
  '        obs.append(o)',
  '        ...',
  '    return obs, rews, terms, truncs, infos'
];
function batchFrames(){
  const F = new Frames();
  // frame 0: fewer forward passes
  let sh = [];
  sh.push(fitT(4.9, .80, {zh:'rollout 就是 batch：N 個環境，一次 forward',
                          en:'a rollout is a batch: N environments, one forward pass'},
               {c:COL.tealL, fs:.30}));
  const top = BATCH[0].policy_forward_passes;
  BATCH.forEach((r, i) => {
    const y = 1.50 + i * .92;
    sh.push(fitT(1.75, y + .28, 'N = ' + r.envs, {anchor:'end', c:COL.tealL, fs:.27}));
    const w = Math.max(.10, 4.0 * r.policy_forward_passes / top);
    sh.push(S.r(1.90, y, w, .56, i === BATCH.length - 1 ? 'ok' : 'idle', null));
    sh.push(fitT(2.02 + w, y + .28, NUM(r.policy_forward_passes) + ' forward passes',
                 {anchor:'start', c:COL.pale, fs:.25}));
    sh.push(fitT(9.5, y + .28, 'obs ' + r.obs_batch, {anchor:'end', c:COL.grey, fs:.23}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'同樣 ' + NUM(10000) + ' 個環境步，只是收集方式不同',
                                en:'the same ' + NUM(10000) + ' environment steps, collected differently'}}),
          line:0, view:VIEW,
          panels:[{lbl:'N = 1', chips:[chip(NUM(BATCH[0].policy_forward_passes), 'bad')]},
                  {lbl:'N = ' + BATCH[BATCH.length - 1].envs,
                   chips:[chip(NUM(BATCH[BATCH.length - 1].policy_forward_passes), 'ok')]}],
          msg:{zh:'環境一次只吐一個 observation，而跑在加速器上的 policy 要的是一個 batch——vector env 就是這兩件事碰頭的地方。同樣 ' + NUM(10000) + ' 步經驗，' + NUM(BATCH[0].policy_forward_passes) + ' 次 forward 變成 ' + NUM(BATCH[BATCH.length - 1].policy_forward_passes) + ' 次。這跟 Day 43 的 work vs depth、Day 64 的 continuous batching 是同一個動作換了頂帽子。',
               en:'The environment hands out one observation at a time and a policy on an accelerator wants a batch, so the vector env is where the two meet: the same ' + NUM(10000) + ' steps of experience turn ' + NUM(BATCH[0].policy_forward_passes) + ' forward passes into ' + NUM(BATCH[BATCH.length - 1].policy_forward_passes) + '. Day 43 called it work versus depth and Day 64 called it continuous batching; it is the same move.'}});
  // frame 1: the straggler tax
  sh = [];
  sh.push(fitT(4.9, .80, {zh:'但整批只能用最慢那一個的速度前進',
                          en:'but the batch only moves as fast as its slowest copy'},
               {c:COL.orangeL, fs:.30}));
  STRAG.forEach((r, i) => {
    const y = 1.60 + i * 1.25;
    sh.push(fitT(2.15, y + .32, 'N = ' + r.envs, {anchor:'end', c:COL.tealL, fs:.27}));
    sh.push(S.r(2.30, y, 4.6, .64, 'idle', null));
    sh.push(S.r(2.30, y, 4.6 * (1 - r.idle_share), .64, 'hot', null));
    sh.push(fitT(7.05, y + .32, PCT(r.idle_share) + ' idle',
                 {anchor:'start', c:COL.orangeL, fs:.26}));
    sh.push(fitT(9.5, y + .32, {zh:'最慢的一步平均 ' + r.slowest_per_step,
                                en:'slowest step averages ' + r.slowest_per_step},
                 {anchor:'end', c:COL.grey, fs:.22}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'四分之一的步要 3 個單位，其餘 1 個；橘＝真的在做事',
                                en:'a quarter of steps cost 3 units, the rest 1; amber = work actually done'}}),
          line:2, view:VIEW,
          panels:[{lbl:'idle', chips:[chip(PCT(STRAG[STRAG.length - 1].idle_share), 'bad')]},
                  {lbl:'N', chips:[chip(String(STRAG[STRAG.length - 1].envs), 'idle')]}],
          msg:{zh:'同步的 vector env 一次只推進一步，所以每一步都要等最慢的那個副本。只要有四分之一的步比較貴，' + STRAG[STRAG.length - 1].envs + ' 個副本裡「最慢的那個」幾乎永遠是貴的那種（平均 ' + STRAG[STRAG.length - 1].slowest_per_step + '），於是 **' + PCT(STRAG[STRAG.length - 1].idle_share) + ' 的環境時段在空等**。這裡量的是工作單位不是秒——共用機器的時鐘不算量測。非同步的解法（誰好了就走、batch 補齊）就是 Day 43 的落後者問題。',
               en:'A synchronous vector env advances one step at a time, so every step waits for the slowest copy. With one step in four being expensive, the slowest of ' + STRAG[STRAG.length - 1].envs + ' copies is almost always the expensive kind (averaging ' + STRAG[STRAG.length - 1].slowest_per_step + '), so **' + PCT(STRAG[STRAG.length - 1].idle_share) + ' of the env slots sit idle**. Measured in work units rather than seconds - a shared machine\'s clock is not a measurement. The asynchronous answer, step whoever is ready and pad the batch, is Day 43\'s straggler problem.'}});
  return F.list;
}

/* ============================================ tab 7: autoreset */
const CODE_AUTO = [
  'for i in range(n):',
  '    total += 1',
  '    if terms[i] or truncs[i]:',
  '        corrupted += 1',
  '        naive = exact[nxt[i]]                  # the fresh reset state',
  '        honest = 0.0 if terms[i] else exact[infos[i][\'final_observation\']]',
  '        drift.append(abs(GAMMA * (naive - honest)))'
];
function autoFrames(){
  const F = new Frames();
  const n = TIMELINE.n, steps = TIMELINE.steps;
  const cw = .30, ch = .46, x0 = 1.15, y0 = 1.50;
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'一個副本結束，整批不會等它——它當場 reset',
                            en:'one copy finishes and the batch does not wait: it resets on the spot'},
                 {c:COL.tealL, fs:.29}));
    for (let i = 0; i < n; i++){
      const y = y0 + i * (ch + .06);
      sh.push(fitT(x0 - .12, y + ch / 2, 'env ' + i, {anchor:'end', c:COL.tealL, fs:.22}));
      for (let t = 0; t < steps; t++)
        sh.push(S.r(x0 + t * cw, y, cw - .04, ch, 'idle', null));
    }
    TIMELINE.ends.forEach(e => {
      const y = y0 + e[0] * (ch + .06);
      sh.push(S.r(x0 + e[1] * cw, y, cw - .04, ch, e[2] === 'truncated' ? 'hot' : 'ok', null));
      if (k === 1 && e[1] + 1 < steps)
        sh.push(S.r(x0 + (e[1] + 1) * cw, y, cw - .04, ch, 'bad', null));
    });
    sh.push(fitT(x0 + steps * cw / 2, y0 + n * (ch + .06) + .30,
                 {zh:'步數 →', en:'step  ->'}, {c:COL.grey, fs:.22}));
    F.push({shapes:caps(sh, {cap:k === 0
            ? {zh:'teal＝那一步走到終點（terminated）', en:'teal = that step reached the goal (terminated)'}
            : {zh:'紅＝下一個 observation 其實已經是新的 episode', en:'red = the next observation already belongs to a new episode'}}),
            line:k === 0 ? 2 : 5, view:VIEW,
            panels:[{lbl:'corrupted', chips:[chip(PCT2(AUTO.share), k ? 'bad' : 'idle')]},
                    {lbl:'target err', chips:[chip(R3(AUTO.truncated_error), k ? 'bad' : 'idle')]}],
            msg:k === 0
              ? {zh:'' + n + ' 個環境一起走 ' + steps + ' 步，每一條的 episode 在不同時間結束——這就是 batch 的代價，沒有一個「整批都在 episode 開頭」的時刻。標起來的格子是那一步結束的副本。',
                 en:'' + n + ' environments stepped together for ' + steps + ' steps, and each one ends at a different time - that is the price of the batch: there is no moment when the whole batch is at the start of an episode. The marked cells are the copies that finished on that step.'}
              : {zh:'**紅色那一格才是問題。** 結束的副本當場 reset，所以回傳的 observation 已經是新 episode 的第一個狀態，拿它去 bootstrap 等於用另一段 episode 的開頭去估這一段的結尾。整批 ' + NUM(AUTO.transitions) + ' 個 transition 裡有 ' + AUTO.corrupted + ' 個（' + PCT2(AUTO.share) + '）長這樣，而且**兩種結束錯的方式不一樣**：' + AUTO.truncated_cases + ' 個 truncated 的正解要從 `final_observation` bootstrap，誤差平均 ' + R3(AUTO.truncated_error) + '、最糟 ' + R3(AUTO.worst_error) + '；' + AUTO.terminated_cases + ' 個 terminated 的正解是 0，而 reset 永遠回到起點，所以每一個都剛好差 γV(start) = ' + R3(AUTO.terminated_error) + '。',
                 en:'**The red cell is the problem.** The finished copy resets on the spot, so the observation it returns is already the first state of the next episode, and bootstrapping from it estimates the end of one episode with the start of another. Of ' + NUM(AUTO.transitions) + ' transitions, ' + AUTO.corrupted + ' (' + PCT2(AUTO.share) + ') look like that - and **the two endings are wrong in different ways**: the ' + AUTO.truncated_cases + ' truncated ones should bootstrap from `final_observation`, off by ' + R3(AUTO.truncated_error) + ' on average and ' + R3(AUTO.worst_error) + ' at worst; the ' + AUTO.terminated_cases + ' terminated ones should target 0, and since reset always returns the start square each of them is off by exactly γV(start) = ' + R3(AUTO.terminated_error) + '.'}});
  });
  return F.list;
}

/* ============================================ tab 8: the time axis */
const CODE_MASK = [
  'for t in reversed(range(horizon)):',
  '    run_m = R[t] + GAMMA * run_m * (1.0 - D[t])',
  '    run_l = R[t] + GAMMA * run_l',
  '    masked[t] = run_m',
  '    leaky[t] = run_l'
];
function maskFrames(){
  const F = new Frames();
  const T = CURVE.masked.length;
  const lo = Math.min.apply(null, CURVE.masked.concat(CURVE.leaky));
  const hi = Math.max.apply(null, CURVE.masked.concat(CURVE.leaky));
  const P = new Panel(1.10, 1.25, 8.0, 3.3);
  [0, 1].forEach(k => {
    const sh = [];
    sh.push(fitT(4.9, .80, {zh:'時間軸是唯一知道「episode 在哪裡結束」的東西',
                            en:'the time axis is the only thing that knows where episodes end'},
                 {c:COL.tealL, fs:.29}));
    P.frame(sh);
    CURVE.done.forEach(t => {
      const a = P.px([t / (T - 1), 0]), b = P.px([t / (T - 1), 1]);
      sh.push(S.e(a[0], a[1], b[0], b[1], {s:'hot', arrow:false, w:.035}));
    });
    const norm = v => (v - lo) / (hi - lo);
    polyline(sh, P, CURVE.masked.map((v, t) => [t / (T - 1), norm(v)]), 'ok', .06);
    if (k === 1)
      polyline(sh, P, CURVE.leaky.map((v, t) => [t / (T - 1), norm(v)]), 'bad', .06);
    sh.push(fitT(1.35, P.px([0, norm(CURVE.masked[1])])[1] + .30,
                 {zh:'有 mask', en:'with the mask'}, {anchor:'start', c:COL.tealL, fs:.25}));
    if (k === 1)
      sh.push(fitT(1.35, P.px([0, norm(CURVE.leaky[1])])[1] - .28,
                   {zh:'沒有 mask', en:'without it'}, {anchor:'start', c:COL.red, fs:.25}));
    F.push({shapes:caps(sh, {cap:{zh:'buffer ' + RET.buffer_shape + '，圖上畫的是其中一個環境那一欄；橘線＝episode 結束',
                                  en:'buffer ' + RET.buffer_shape + ', one environment column drawn; amber = an episode ends'}}),
            line:k === 0 ? 1 : 2, view:VIEW,
            panels:[{lbl:'boundaries', chips:[chip(String(RET.boundaries), 'hot')]},
                    {lbl:'wrong', chips:[chip(RET.entries_wrong + ' / ' + RET.entries, k ? 'bad' : 'idle')]}],
            msg:k === 0
              ? {zh:'收集器交出來的是 ' + RET.buffer_shape + '：**時間在前、環境在後**。這個時間軸不是裝飾——discounted return、n-step target、GAE 全都要沿著它往回走。攤平成 ' + RET.flat_shape + ' 是最後一步，不是第一步。',
                 en:'What the collector hands over is ' + RET.buffer_shape + ': **time first, environment second**. That axis is not decoration - discounted returns, n-step targets and GAE all walk backwards along it. Flattening to ' + RET.flat_shape + ' is the last step, not the first.'}
              : {zh:'**把 `(1 - d)` 拿掉，紅線就是結果。** 下一段 episode 的獎勵沿著折扣往回漏，記到一段早就結束的 episode 頭上。整個 buffer ' + RET.entries + ' 格裡有 **' + RET.entries_wrong + ' 格（' + PCT(RET.share_wrong) + '）算錯**，最大差 ' + R3(RET.max_abs_diff) + '。這就是為什麼 GAE 一定要在攤平之前算。',
                 en:'**Drop the `(1 - d)` and the red line is what you get.** The next episode\'s reward leaks backwards through the discount and is credited to an episode that already ended. Across the buffer, **' + RET.entries_wrong + ' of ' + RET.entries + ' returns (' + PCT(RET.share_wrong) + ') are wrong**, by up to ' + R3(RET.max_abs_diff) + '. This is why GAE has to be computed before anything is flattened.'}});
  });
  return F.list;
}

const DAY_META = {
  title:{zh:'強化學習的環境介面：把任務變成可以一直重練的迴圈',
         en:'The environment interface: turning a task into a loop an agent can practise on'},
  sub:{zh:'兩個布林值、一個時間軸、三條亂數流——都不是學習，但都會改變答案',
       en:'two booleans, one time axis, three random streams - none of it is learning, all of it changes the answer'},
  tabs:[
    {id:'step', label:{zh:'五個回傳值', en:'the five values'},
     stage:{zh:'一次 step 到底回答了什麼', en:'what one step actually answers'},
     view:VIEW, code:CODE_STEP, build:stepFrames,
     idea:{zh:'`reset` 給狀態、`step` 給獎勵與下一個狀態，外加 `terminated`（世界結束了）與 `truncated`（時鐘到了）兩個**分開的**布林值。這一條 episode 是被時鐘切斷的。',
           en:'`reset` gives a state, `step` gives a reward and the next one, plus **two separate** booleans: `terminated` (the world ended) and `truncated` (the clock did). This episode is cut off by the clock.'},
     legend:[['#3fe0dd', {zh:'可以走的格子', en:'a square you can stand on'}],
             ['#ff9736', {zh:'目前位置', en:'where the agent is now'}]]},
    {id:'ending', label:{zh:'兩種結束', en:'two ways to end'},
     stage:{zh:'結束方式決定 TD target 長什麼樣', en:'how it ended decides what the TD target is'},
     view:VIEW, code:CODE_END, build:endFrames,
     variants:[{zh:'走到終點', en:'reached the goal'}, {zh:'時鐘到了', en:'clock ran out'}],
     idea:{zh:'終點是吸收態，未來真的是 0，所以 target = r。時鐘到了則不是：agent 還站在一個有價值的格子上，`gamma * V(s\')` 要留著。',
           en:'The goal is absorbing and the future really is zero, so the target is just r. A clock is not: the agent is still standing on a square worth something, and `gamma * V(s\')` has to stay.'},
     legend:[['#3fe0dd', {zh:'terminated：target = r', en:'terminated: target = r'}],
             ['#ff9736', {zh:'truncated：target = r + γV(s\')', en:'truncated: target = r + γV(s\')'}]]},
    {id:'cost', label:{zh:'併成一個 done 的代價', en:'what merging them costs'},
     stage:{zh:'跟解出來的價值函數對帳', en:'checked against a value function solved exactly'},
     view:VIEW, code:CODE_COST, build:costFrames,
     idea:{zh:'21 個狀態小到可以解線性方程組，所以每個估計值都有尺。time_limit 短的時候，併成一個 `done` 讓誤差變 ' + (TRUNC[0].err_bug / TRUNC[0].err_correct).toFixed(0) + ' 倍，start state 的價值連正負號都反過來。',
           en:'21 states is small enough to solve rather than sample, so every estimate has a ruler. With a short time limit, merging into one `done` multiplies the error by ' + (TRUNC[0].err_bug / TRUNC[0].err_correct).toFixed(0) + ' and flips the sign of the start state\'s value.'},
     legend:[['#3fe0dd', {zh:'truncated 時照樣 bootstrap', en:'bootstrap on truncation'}],
             ['#ff5c5c', {zh:'當成世界結束了', en:'treat it as the end of the world'}]]},
    {id:'seeds', label:{zh:'亂數流', en:'random streams'},
     stage:{zh:'可重現不等於正確', en:'reproducible is not the same as correct'},
     view:VIEW, code:CODE_SEED, build:seedFrames,
     idea:{zh:'同一個種子發給所有副本＝一條軌跡抄 N 份；policy 跟環境共用一個種子則更糟——兩邊讀到同一串 uniform，世界就不再是那個 MDP。',
           en:'One seed for every copy is one trajectory N times over; sharing a seed between the policy and the environment is worse - both read the same uniforms and the world stops being the MDP you wrote down.'},
     legend:[['#3fe0dd', {zh:'獨立的亂數流', en:'independent streams'}],
             ['#ff5c5c', {zh:'共用的亂數流', en:'shared streams'}]]},
    {id:'wrap', label:{zh:'wrapper 的順序', en:'wrapper order'},
     stage:{zh:'兩層包裝換個順序就是另一個獎勵函數',
            en:'two wrappers in the other order are a different reward function'},
     view:VIEW, code:CODE_WRAP, build:wrapFrames,
     variants:[{zh:'先放大再裁切', en:'scale then clip'}, {zh:'先裁切再放大', en:'clip then scale'}],
     idea:{zh:'wrapper 是函數合成，不是設定。先放大再裁切會把終點的 +10 壓回 +1，整回合的獎勵因此從 ' + WRAP[1].reward_per_episode + ' 變成 ' + WRAP[0].reward_per_episode + '。',
           en:'A wrapper stack is a composition, not a configuration. Scaling before clipping flattens the +10 at the goal back to +1, and the episode return goes from ' + WRAP[1].reward_per_episode + ' to ' + WRAP[0].reward_per_episode + '.'},
     legend:[['#3fe0dd', {zh:'終點還是值錢的', en:'the goal is still worth something'}],
             ['#8fa3ac', {zh:'被裁掉了', en:'clipped away'}]]},
    {id:'batch', label:{zh:'rollout 是 batch', en:'the rollout is a batch'},
     stage:{zh:'少很多次 forward，但要等最慢的', en:'far fewer forward passes, at the speed of the slowest'},
     view:VIEW, code:CODE_BATCH, build:batchFrames,
     idea:{zh:'N 個環境一起走，' + NUM(10000) + ' 步經驗的 forward 次數從 ' + NUM(BATCH[0].policy_forward_passes) + ' 降到 ' + NUM(BATCH[BATCH.length - 1].policy_forward_passes) + '；代價是同步前進時 ' + PCT(STRAG[STRAG.length - 1].idle_share) + ' 的環境時段在等最慢的那一個。',
           en:'Stepping N environments together turns ' + NUM(BATCH[0].policy_forward_passes) + ' forward passes into ' + NUM(BATCH[BATCH.length - 1].policy_forward_passes) + ' for the same ' + NUM(10000) + ' steps; the price is that in lockstep ' + PCT(STRAG[STRAG.length - 1].idle_share) + ' of the env slots wait for the slowest copy.'},
     legend:[['#3fe0dd', {zh:'真的在做事', en:'work actually done'}],
             ['#8fa3ac', {zh:'在等最慢的那一步', en:'waiting for the slowest step'}]]},
    {id:'autoreset', label:{zh:'autoreset', en:'autoreset'},
     stage:{zh:'結束的那一格，回傳的已經是下一段', en:'on the step that ends, what comes back is the next episode'},
     view:VIEW, code:CODE_AUTO, build:autoFrames,
     idea:{zh:'副本結束就當場 reset，所以那一步回傳的 observation 屬於新的 episode。' + PCT2(AUTO.share) + ' 的 transition 會這樣：truncated 的差 ' + R3(AUTO.truncated_error) + '（要用 `final_observation`），terminated 的每一個都差 γV(start) = ' + R3(AUTO.terminated_error) + '。',
           en:'A finished copy resets on the spot, so the observation returned on that step belongs to a new episode. ' + PCT2(AUTO.share) + ' of transitions land like that: the truncated ones are off by ' + R3(AUTO.truncated_error) + ' (they need `final_observation`), and every terminated one is off by exactly γV(start) = ' + R3(AUTO.terminated_error) + '.'},
     legend:[['#3fe0dd', {zh:'這一步走到終點', en:'this step reached the goal'}],
             ['#ff5c5c', {zh:'下一格已經是新 episode', en:'the next cell is already a new episode'}]]},
    {id:'mask', label:{zh:'時間軸與 mask', en:'the time axis'},
     stage:{zh:'攤平之前要先算完 return', en:'returns have to be computed before anything is flattened'},
     view:VIEW, code:CODE_MASK, build:maskFrames,
     idea:{zh:'buffer 是 ' + RET.buffer_shape + '（時間在前）。少了 `(1 - d)`，下一段 episode 的獎勵會往回漏，整個 buffer 有 ' + PCT(RET.share_wrong) + ' 的 return 算錯。',
           en:'The buffer is ' + RET.buffer_shape + ', time first. Without the `(1 - d)`, the next episode\'s reward leaks backwards and ' + PCT(RET.share_wrong) + ' of the returns in the buffer are wrong.'},
     legend:[['#3fe0dd', {zh:'有 done mask', en:'with the done mask'}],
             ['#ff5c5c', {zh:'沒有 done mask', en:'without it'}]]}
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
