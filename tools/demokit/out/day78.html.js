// DAY: 78
// TITLE_ZH: REINFORCE：直接對策略做梯度上升，不經過值函數
// TITLE_EN: REINFORCE: improving a policy directly, with no value table in the middle
// SUB_ZH: Day 73 到 Day 77 都是先學一個「值」，再用 argmax 把策略讀出來。今天策略本身就是要被最佳化的東西：9 格 x 4 個動作共 36 個數字，直接對「這個策略能收到多少獎勵」做梯度上升。世界還是 Day 73 的那個格子（Russell & Norvig 的 4x3 世界，AIMA 圖 17.1），小到真正的梯度可以用線性代數寫出來，所以每一個抽樣出來的梯度都有尺可以量。本日三件事：為什麼微分要落在 log 機率上而不是樣本上（同一組骰子下，樣本平均是階梯函數，導數恰好是 0）；baseline 不是技巧而是真正的梯度裡本來就有的東西（減掉任何不看動作的 b(s) 剛好加 0，減掉 Q(s,a) 則讓整個估計式失去平均）；以及兩個不改變任何答案卻能毀掉估計式的旋鈕——起點的硬幣與加在每個報酬上的常數。
// SUB_EN: Day 73 to Day 77 all learned a value first and then read a policy off it with an argmax. Today the policy is the thing being optimised: 9 squares x 4 actions = 36 numbers, pushed by gradient ascent on how much reward the policy collects. The world is Day 73's grid - Russell & Norvig's 4x3 world from AIMA figure 17.1 - small enough that the true gradient can be written down by linear algebra, so every sampled gradient here is scored against the real one. Three things: why the derivative has to land on the log-probability rather than on the sample (with the dice held fixed the sampled average is a staircase, and its derivative is exactly zero); why a baseline is not a trick but something already inside the true gradient (subtracting any b(s) adds exactly zero, subtracting Q(s,a) removes the mean entirely); and two knobs that change no answer at all and still wreck one estimator each.
// FOLDER: day%2078%20-%20policy%20gradient
// MEDIUM: https://medium.com/100-days-of-python
const VIEW = [9.8, 6.4];
const curV = () => (typeof varIx !== 'undefined' ? varIx : 0);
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
const NT = [[0,0],[0,1],[0,2],[1,0],[1,2],[2,0],[2,1],[2,2],[2,3]];
const GRID = {"rows":3,"cols":4,"walls":[[1,1]],"goal":[0,3],"trap":[1,3],"start":[2,0],"start_id":5,"anames":["up","right","down","left"],"arrows":["^",">","v","<"]};
const VSTAR = 0.7453;
const ASCENT = [{"step":0,"J":-1.5473,"gnorm":0.8275,"start":[0.25,0.25,0.25,0.25],"greedy":["^","^","^","^","^","^","^","^","^"]},{"step":1,"J":-0.5746,"gnorm":0.5286,"start":[0.278,0.281,0.22,0.22],"greedy":[">",">",">","^","^",">",">","^","^"]},{"step":2,"J":-0.0714,"gnorm":0.409,"start":[0.389,0.207,0.195,0.209],"greedy":[">",">",">","^","^","^",">","^","^"]},{"step":3,"J":0.2101,"gnorm":0.2808,"start":[0.502,0.146,0.165,0.187],"greedy":[">",">",">","^","^","^",">","^","<"]},{"step":5,"J":0.4228,"gnorm":0.1643,"start":[0.633,0.091,0.125,0.151],"greedy":[">",">",">","^","^","^",">","^","<"]},{"step":10,"J":0.5699,"gnorm":0.0843,"start":[0.76,0.052,0.083,0.106],"greedy":[">",">",">","^","^","^","<","^","<"]},{"step":20,"J":0.6477,"gnorm":0.0451,"start":[0.846,0.03,0.053,0.071],"greedy":[">",">",">","^","^","^","<","^","<"]},{"step":40,"J":0.6919,"gnorm":0.0242,"start":[0.905,0.018,0.033,0.045],"greedy":[">",">",">","^","^","^","<","^","<"]},{"step":60,"J":0.7082,"gnorm":0.0167,"start":[0.929,0.013,0.024,0.034],"greedy":[">",">",">","^","^","^","<","^","<"]}];
const TRAINED_PI = [[0.007,0.984,0.003,0.005],[0.006,0.985,0.006,0.003],[0.006,0.991,0.001,0.002],[0.987,0.005,0.002,0.005],[0.973,0.002,0.006,0.019],[0.985,0.003,0.005,0.007],[0.032,0.017,0.032,0.918],[0.7,0.05,0.103,0.147],[0.13,0.187,0.22,0.463]];
const TRAINED_J = 0.7391;
const SF = {"payoff":[2.0,-1.0,0.5],"logits":[0.2,-0.1,0.4],"pi":[0.3376,0.2501,0.4123],"mean":0.6312,"exact":[0.4621,-0.408,-0.0541],"est":[0.4623,-0.4088,-0.0535],"path":[0.0,0.0,0.0],"moved":[0,0,0],"moved_big":[7258,3760,7607],"n":200000,"eps":1e-06,"big_eps":0.05,"stair":[[0.1975,0.6155],[0.197585,0.6155],[0.197669,0.6155],[0.197754,0.6155],[0.197839,0.61625],[0.197924,0.61625],[0.198008,0.61625],[0.198093,0.61625],[0.198178,0.61625],[0.198263,0.61625],[0.198347,0.61625],[0.198432,0.61625],[0.198517,0.61625],[0.198602,0.61625],[0.198686,0.61625],[0.198771,0.61625],[0.198856,0.61625],[0.198941,0.61625],[0.199025,0.61625],[0.19911,0.61625],[0.199195,0.61625],[0.19928,0.61625],[0.199364,0.61625],[0.199449,0.61625],[0.199534,0.61625],[0.199619,0.61625],[0.199703,0.61625],[0.199788,0.61625],[0.199873,0.61625],[0.199958,0.61625],[0.200042,0.61625],[0.200127,0.61625],[0.200212,0.61625],[0.200297,0.61625],[0.200381,0.61625],[0.200466,0.61625],[0.200551,0.61625],[0.200636,0.61625],[0.20072,0.61625],[0.200805,0.61625],[0.20089,0.617],[0.200975,0.617],[0.201059,0.61775],[0.201144,0.61775],[0.201229,0.61775],[0.201314,0.61775],[0.201398,0.61775],[0.201483,0.61925],[0.201568,0.61925],[0.201653,0.61925],[0.201737,0.61925],[0.201822,0.61925],[0.201907,0.61925],[0.201992,0.61925],[0.202076,0.61925],[0.202161,0.61925],[0.202246,0.62],[0.202331,0.62],[0.202415,0.62],[0.2025,0.62]]};
const EPISODE = {"states":[[2,0],[1,0],[0,0],[0,1],[0,1],[0,2]],"actions":[0,0,1,2,1,1],"rewards":[-0.04,-0.04,-0.04,-0.04,-0.04,1.0],"G":[0.8,0.84,0.88,0.92,0.96,1.0],"weights":[[0.8,0.8,0.8,0.8,0.8,0.8],[0.8,0.84,0.88,0.92,0.96,1.0],[0.098,0.138,0.178,0.218,0.258,0.298],[0.23,0.164,0.131,0.087,0.127,0.089],[0.206,0.146,0.111,0.127,0.104,0.065]],"V":[0.57,0.676,0.749,0.833,0.833,0.911],"Q":[0.594,0.694,0.769,0.793,0.856,0.935],"const_b":0.702,"pi":[[0.76,0.052,0.083,0.106],[0.76,0.096,0.047,0.096],[0.129,0.71,0.061,0.1],[0.118,0.707,0.118,0.058],[0.118,0.707,0.118,0.058],[0.093,0.833,0.029,0.045]],"adv":[0.024,0.019,0.02,-0.041,0.022,0.024]};
const VARIANTS = ["whole-episode return","reward to go","+ constant baseline","+ value baseline","+ action baseline (wrong)"];
const STATS = {"n":30000,"mean_len":9.39,"gnorm":0.0843,"J":0.5699,"rows":[{"name":"whole-episode return","bias":0.0068,"sems":0.9,"n_star":269,"up1":0.588,"up32":0.898,"mean_norm":0.0833,"max_norm":255.1},{"name":"reward to go","bias":0.0075,"sems":0.8,"n_star":366,"up1":0.603,"up32":0.863,"mean_norm":0.0835,"max_norm":160.4},{"name":"+ constant baseline","bias":0.004,"sems":0.6,"n_star":171,"up1":0.75,"up32":0.975,"mean_norm":0.0841,"max_norm":235.5},{"name":"+ value baseline","bias":0.0038,"sems":0.6,"n_star":148,"up1":0.811,"up32":0.98,"mean_norm":0.084,"max_norm":181.3},{"name":"+ action baseline (wrong)","bias":0.0854,"sems":15.1,"n_star":136,"up1":0.468,"up32":0.411,"mean_norm":0.0043,"max_norm":168.5}]};
const IDENTITY = "1.39e-16";
const TOLL = [{"toll":0.0,"whole":270,"rtg":365,"base":152},{"toll":1.0,"whole":842,"rtg":419,"base":197},{"toll":2.0,"whole":2557,"rtg":591,"base":369},{"toll":5.0,"whole":14501,"rtg":1794,"base":1571},{"toll":10.0,"whole":57082,"rtg":6089,"base":5864}];
const SHIFT = [{"shift":0.0,"rtg":365,"const":175,"value":152,"up_rtg":0.87,"up_const":0.99},{"shift":1.0,"rtg":1607,"const":175,"value":152,"up_rtg":0.74,"up_const":0.99},{"shift":5.0,"rtg":17980,"const":175,"value":152,"up_rtg":0.61,"up_const":0.99},{"shift":20.0,"rtg":241918,"const":175,"value":152,"up_rtg":0.54,"up_const":0.99}];
const SAT = [{"p":0.25,"which":"on the good action","action":"up","grad":0.12397,"J":0.5823},{"p":0.25,"which":"on a bad action","action":"right","grad":0.06096,"J":0.5823},{"p":0.5,"which":"on the good action","action":"up","grad":0.05621,"J":0.6787},{"p":0.5,"which":"on a bad action","action":"right","grad":0.1213,"J":0.483},{"p":0.8,"which":"on the good action","action":"up","grad":0.01599,"J":0.7236},{"p":0.8,"which":"on a bad action","action":"right","grad":0.14406,"J":0.2847},{"p":0.95,"which":"on the good action","action":"up","grad":0.00349,"J":0.7365},{"p":0.95,"which":"on a bad action","action":"right","grad":0.06378,"J":0.1198},{"p":0.99,"which":"on the good action","action":"up","grad":0.00067,"J":0.7393},{"p":0.99,"which":"on a bad action","action":"right","grad":0.01501,"J":0.0627},{"p":0.999,"which":"on the good action","action":"up","grad":7e-05,"J":0.7399},{"p":0.999,"which":"on a bad action","action":"right","grad":0.00156,"J":0.0489}];
const REC = {"action":"right","p":0.99,"J0":0.0627,"episodes":1500,"trained":0.7391,"rows":[{"beta":0.0,"median":0.539,"stuck":8,"still":0.977,"fixed":0.726,"only":0.098},{"beta":0.01,"median":0.529,"stuck":7,"still":0.974,"fixed":0.725,"only":0.1},{"beta":0.05,"median":0.708,"stuck":1,"still":0.051,"fixed":0.726,"only":0.724}]};
const STALE = {"lr":1.0,"seeds":6,"drift":[{"step":1,"cos":0.983,"J":0.5699},{"step":2,"cos":0.982,"J":0.5763},{"step":3,"cos":0.982,"J":0.5825},{"step":4,"cos":0.981,"J":0.5884},{"step":5,"cos":0.98,"J":0.5941},{"step":6,"cos":0.979,"J":0.5995},{"step":7,"cos":0.977,"J":0.6047},{"step":8,"cos":0.976,"J":0.6097},{"step":9,"cos":0.975,"J":0.6144},{"step":10,"cos":0.973,"J":0.619},{"step":11,"cos":0.972,"J":0.6234},{"step":12,"cos":0.97,"J":0.6276},{"step":13,"cos":0.968,"J":0.6316},{"step":14,"cos":0.966,"J":0.6355},{"step":15,"cos":0.964,"J":0.6392},{"step":16,"cos":0.962,"J":0.6428},{"step":17,"cos":null,"J":0.6462}],"runs":[{"k":1,"med":0.703,"stuck":1,"med_small":0.703,"stuck_small":1},{"k":2,"med":0.375,"stuck":5,"med_small":0.7,"stuck_small":0},{"k":4,"med":0.313,"stuck":6,"med_small":0.685,"stuck_small":2},{"k":16,"med":-1.147,"stuck":6,"med_small":0.583,"stuck_small":3}]};
const MATCHED = {"lr":0.3,"rows":[{"key":"whole","mean":0.6119,"sem":0.0104,"js":[0.627,0.613,0.643,0.549,0.606,0.601,0.619,0.638]},{"key":"rtg","mean":0.6242,"sem":0.006,"js":[0.629,0.623,0.65,0.64,0.62,0.595,0.626,0.611]},{"key":"const","mean":0.6228,"sem":0.0054,"js":[0.614,0.603,0.611,0.648,0.613,0.64,0.625,0.628]},{"key":"value","mean":0.6291,"sem":0.0051,"js":[0.622,0.607,0.64,0.622,0.634,0.644,0.648,0.616]}]};
const LEARN = {"lrs":[0.03,0.1,0.3,1.0,3.0],"episodes":1200,"seeds":8,"shift":5.0,"knob_episodes":1500,"plain":[{"key":"whole","lr":0.3,"sweep":[-0.111,0.471,0.635,0.04,-0.129],"sweep_js":[[-0.052,-0.066,-0.211,-0.113],[0.475,0.49,0.469,0.45],[0.649,0.653,0.628,0.611],[0.714,-1.967,0.699,0.713],[0.739,-1.966,0.73,-0.018]],"js":[0.627,0.613,0.643,0.549,0.606,0.601,0.619,0.638],"median":0.616,"stuck":8},{"key":"rtg","lr":1.0,"sweep":[-0.081,0.47,0.65,0.717,0.455],"sweep_js":[[-0.081,-0.029,-0.146,-0.069],[0.483,0.463,0.448,0.485],[0.633,0.668,0.65,0.648],[0.703,0.725,0.717,0.724],[0.426,0.149,0.526,0.719]],"js":[0.699,0.715,0.717,0.689,0.712,0.699,0.696,0.7],"median":0.699,"stuck":0},{"key":"const","lr":1.0,"sweep":[-0.099,0.462,0.641,0.712,0.518],"sweep_js":[[-0.18,-0.131,-0.049,-0.034],[0.461,0.47,0.445,0.471],[0.648,0.654,0.63,0.631],[0.709,0.711,0.721,0.709],[0.709,0.14,0.488,0.733]],"js":[0.711,0.7,0.7,0.718,0.685,0.516,0.692,0.715],"median":0.7,"stuck":1},{"key":"value","lr":1.0,"sweep":[-0.095,0.466,0.63,0.708,0.396],"sweep_js":[[-0.124,-0.079,-0.092,-0.087],[0.434,0.487,0.485,0.456],[0.634,0.633,0.626,0.629],[0.709,0.7,0.715,0.708],[0.396,0.14,0.315,0.732]],"js":[0.709,0.71,0.694,0.697,0.509,0.717,0.523,0.712],"median":0.703,"stuck":2},{"key":"action","lr":0.03,"sweep":[-1.476,-1.517,-1.85,-2.189,-1.696],"sweep_js":[[-1.417,-1.57,-1.385,-1.532],[-1.425,-1.517,-1.303,-1.821],[-1.181,-1.447,-2.787,-1.985],[-2.214,-2.657,-1.405,-2.48],[0.222,-2.655,-2.84,-1.512]],"js":[-1.417,-1.449,-1.593,-1.713,-1.587,-1.529,-1.723,-1.647],"median":-1.59,"stuck":8}],"shifted":[{"key":"rtg","lr":0.1,"js":[0.16,0.455,0.304,0.544,0.573,0.525,0.11,0.101],"median":0.38,"stuck":8},{"key":"const","lr":0.3,"js":[0.624,0.644,0.597,0.65,0.657,0.659,0.665,0.652],"median":0.651,"stuck":4},{"key":"value","lr":0.3,"js":[0.594,0.653,0.625,0.673,0.674,0.653,0.668,0.645],"median":0.653,"stuck":3}]};
/* ------------------------------------------------------------- code panes */
const CODE_WORLD = [
'def evaluate(theta):                      # no sampling anywhere',
'    pi   = softmax(theta)',
'    Ppi  = einsum("sa,sat->st", pi, P)',
'    V    = solve(I - Ppi, (pi * R).sum(1))',
'    Q    = R + P @ V',
'    adv  = Q - V[:, None]',
'    visits = solve((I - Ppi).T, e_start)   # expected visits per episode',
'    grad = visits[:, None] * pi * adv      # the policy gradient theorem',
'    return grad, V[START]                  # J(theta) = V_pi(start)'];
const CODE_TRICK = [
'# E[f(a)] with a drawn from pi(theta).  Two candidate derivatives.',
'a = searchsorted(cumsum(pi(theta)), u)    # u fixed: the same dice',
'pathwise = (f(a(theta + e)) - f(a(theta - e))) / (2 * e)',
'#   -> exactly 0.0: the sampled average is a staircase',
'',
'score = f(a) * dlogpi(a)                  # move the derivative',
'#   d/dtheta E[f(a)] = E[ f(a) * dlogpi(a) ]',
'#   f is only ever evaluated, never differentiated'];
const CODE_WEIGHT = [
'g = zeros_like(theta)',
'for t, (s, a) in enumerate(episode):',
'    w = G[0]                     # the whole-episode return',
'    w = G[t]                     # reward to go',
'    w = G[t] - b                 # a constant baseline',
'    w = G[t] - V[s]              # a value baseline',
'    w = G[t] - Q[s, a]           # looks at the action: no mean left',
'    g[s, a] += w',
'    g[s]    -= w * pi[s]         # the -pi part of dlogpi'];
const CODE_BASE = [
'# why any b(s) is free:',
'sum_a pi(a|s) * dlogpi(a|s) = sum_a dpi(a|s) = d(1) = 0',
'',
'# and why b(s, a) is not:',
'E[ G_t | s, a ] == Q(s, a)',
'E[ (G_t - Q(s,a)) * dlogpi(a|s) ] == 0      # every component',
'',
'# the estimator still moves - it just has no mean to move towards'];
const CODE_KNOB = [
'# neither of these changes grad J by a single bit',
'if toll and s == START:',
'    r += toll if coin() else -toll     # nobody can influence it',
'if shift and next_state is terminal:',
'    r += shift                         # every return moves the same',
'',
'# reward to go drops the toll from every step after it',
'# a baseline absorbs the shift, because that is what it learns'];
const CODE_SAT = [
'dJ/dtheta[s, a] = visits(s) * pi(a|s) * adv(s, a)',
'#                            ^^^^^^^^',
'# a policy that is 99.9% sure gets 0.1% of the push',
'',
'theta = theta + lr * g + beta * entropy_grad(pi)',
'#                       ^^^^ pays to stay unsure a little longer'];

/* --------------------------------------------------------------- helpers */
const GX = .55, GY = .55, GW = .96;
function gridShapes(greedy, hi){
  const out = [];
  const wall = s => GRID.walls.some(w => w[0] === s[0] && w[1] === s[1]);
  const same = (a, b) => a[0] === b[0] && a[1] === b[1];
  for (let r = 0; r < GRID.rows; r++) for (let c = 0; c < GRID.cols; c++){
    const x = GX + c * GW, y = GY + r * GW, sq = [r, c];
    if (wall(sq)){ out.push(S.r(x, y, GW - .07, GW - .07, 'done', '')); continue; }
    if (same(sq, GRID.goal)){ out.push(S.r(x, y, GW - .07, GW - .07, 'ok', '+1', {fs:.34})); continue; }
    if (same(sq, GRID.trap)){ out.push(S.r(x, y, GW - .07, GW - .07, 'bad', '-1', {fs:.34})); continue; }
    const i = NT.findIndex(s => same(s, sq));
    const st = (hi != null && hi === i) ? 'hot' : 'idle';
    out.push(S.r(x, y, GW - .07, GW - .07, st, greedy ? greedy[i] : '', {fs:.40}));
  }
  out.push(fitT(GX + GW / 2 - .03, GY + 3 * GW + .34, {zh:'起點', en:'start'},
                {c:COL.grey, fs:.26}));
  return out;
}
function bars(vals, labels, x0, ybase, w, h, maxv, cols, fmt){
  const out = [];
  vals.forEach((v, i) => {
    const hh = Math.max(.04, h * Math.min(1, Math.abs(v) / maxv));
    out.push(S.r(x0 + i * w, ybase - hh, w - .14, hh, cols[i] || 'idle', ''));
    out.push(S.t(x0 + i * w + (w - .14) / 2, ybase - hh - .18,
                 fmt ? fmt(v) : String(v), {c:COL.pale, fs:.26}));
    out.push(fitT(x0 + i * w + (w - .14) / 2, ybase + .36, labels[i],
                  {c:COL.grey, fs:.24}));
  });
  return out;
}

/* ------------------------------------------------------------ tab: world */
function worldFrames(){
  const F = new Frames();
  ASCENT.forEach((a, k) => {
    const sh = gridShapes(a.greedy, GRID.start_id);
    // the start square's four probabilities
    const x0 = 4.75;
    sh.push(fitT(x0 + 1.6, .50, {zh:'起點那一格的四個機率', en:'the four probabilities in the start square'},
                 {c:COL.tealL, fs:.30}));
    a.start.forEach((p, j) => {
      const h = 2.0 * p;
      sh.push(S.r(x0 + j * .78, 3.05 - h, .64, Math.max(.05, h),
                  j === a.start.indexOf(Math.max.apply(null, a.start)) ? 'ok' : 'idle', ''));
      sh.push(S.t(x0 + j * .78 + .32, 3.05 - h - .18, F2(p), {c:COL.pale, fs:.26}));
      sh.push(S.t(x0 + j * .78 + .32, 3.44, GRID.anames[j], {c:COL.grey, fs:.24}));
    });
    side(sh, 4.75, 4.05, [
      [{zh:'梯度上升第 ' + a.step + ' 步', en:'exact ascent, step ' + a.step}, COL.tealL, .32],
      [{zh:'J = ' + F4(a.J) + '（最好可能 ' + F4(VSTAR) + '）',
        en:'J = ' + F4(a.J) + ' (best possible ' + F4(VSTAR) + ')'}, COL.pale],
      [{zh:'梯度長度 ' + F4(a.gnorm), en:'|grad J| = ' + F4(a.gnorm)}, COL.orange]]);
    const msg = k === 0
      ? {zh:'四個動作等機率：J = ' + F4(a.J) + '。注意這裡沒有抽樣——這些數字是 9x9 的線性方程解出來的。',
         en:'All four actions equally likely: J = ' + F4(a.J) + '. Nothing is sampled here - these come out of a 9x9 linear solve.'}
      : (a.step >= 40
         ? {zh:'梯度長度已經掉到 ' + F4(a.gnorm) + '：策略越確定，推力越小，所以最後這一段走得很慢。',
            en:'|grad J| has fallen to ' + F4(a.gnorm) + ': the surer the policy gets the smaller the push, which is why the last stretch crawls.'}
         : {zh:'第 ' + a.step + ' 步，J = ' + F4(a.J) + '。策略把機率往優勢大的動作搬，但永遠搬不到 1。',
            en:'Step ' + a.step + ', J = ' + F4(a.J) + '. Probability moves towards the action with the larger advantage, but never all the way to 1.'});
    F.push({shapes:caps(sh, {cap:{zh:'策略就是這 36 個數字，而 J(theta) 是它的分數',
                                  en:'the policy is these 36 numbers, and J(theta) is its score'},
                             cap2:{zh:'每一步都用精確梯度 visits(s) x pi(a|s) x adv(s,a)',
                                   en:'every step uses the exact gradient visits(s) x pi(a|s) x adv(s,a)'}}),
            line:k === 0 ? 1 : (k < 4 ? 7 : 8), msg:msg,
            panels:[{lbl:{zh:'J(theta)', en:'J(theta)'}, chips:[chip(F4(a.J), 'ok')]},
                    {lbl:{zh:'梯度長度', en:'|grad J|'}, chips:[chip(F4(a.gnorm), 'hot')]},
                    {lbl:{zh:'最好可能', en:'best possible'}, chips:[chip(F4(VSTAR))]}]});
  });
  const last = ASCENT[ASCENT.length - 1];
  const sh = gridShapes(last.greedy, null);
  side(sh, 4.75, 1.1, [
    [{zh:'softmax 永遠到不了機率 1', en:'a softmax never reaches probability 1'}, COL.orange, .31],
    [{zh:'所以策略這個家族裡根本沒有那個答案，', en:'so the policy class does not contain the answer,'}, COL.pale],
    [{zh:'只能越靠越近：' + F4(last.J) + ' 對 ' + F4(VSTAR),
      en:'it only gets closer: ' + F4(last.J) + ' against ' + F4(VSTAR)}, COL.pale],
    [{zh:'差距 ' + F4(VSTAR - last.J) + ' 不是沒學好，是這個家族的上限',
      en:'the gap of ' + F4(VSTAR - last.J) + ' is the class, not the learning'}, COL.grey, .27]]);
  F.push({shapes:caps(sh, {cap:{zh:'Day 73 用 value iteration 解出 ' + F4(VSTAR) + '，今天是走出來的',
                                en:'Day 73 solved for ' + F4(VSTAR) + '; today it is walked towards'}}),
          line:8,
          msg:{zh:'兩種方法同一個答案：一個解出來、一個推出來，而推出來的那個永遠差一點點。',
               en:'Two routes to the same answer: one solves for it, one pushes towards it - and the pushing never quite arrives.'},
          panels:[{lbl:{zh:'最後的 J', en:'final J'}, chips:[chip(F4(last.J), 'ok')]},
                  {lbl:{zh:'上限', en:'ceiling'}, chips:[chip(F4(VSTAR))]},
                  {lbl:{zh:'差距', en:'gap'}, chips:[chip(F4(VSTAR - last.J), 'hot')]}]});
  return F.list;
}

/* ------------------------------------------------------------ tab: trick */
function trickFrames(){
  const F = new Frames();
  const ys = SF.stair.map(p => p[1]), lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys);
  const sx = i => 1.0 + 7.4 * i / (SF.stair.length - 1);
  const sy = v => 4.6 - 3.2 * (v - lo) / Math.max(1e-9, hi - lo);

  // 1. the setup
  let sh = [];
  SF.payoff.forEach((f, i) => {
    sh.push(S.r(1.4 + i * 2.4, 1.6, 1.9, .95, i === 0 ? 'ok' : 'idle',
                'f = ' + F2(f), {fs:.34}));
    sh.push(S.t(1.4 + i * 2.4 + .95, 2.95, 'pi = ' + F2(SF.pi[i]), {c:COL.grey, fs:.28}));
  });
  sh.push(fitT(4.9, 3.9, {zh:'E[f] = ' + F2(SF.mean) + '，而我們想知道「把 theta 調高一點，E[f] 會怎麼動」',
                          en:'E[f] = ' + F2(SF.mean) + ', and the question is how E[f] moves when theta does'},
               {c:COL.pale, fs:.30}));
  F.push({shapes:caps(sh, {cap:{zh:'三個選項，各自有一個分數，機率由 softmax(theta) 決定',
                                en:'three options with a payoff each, drawn from softmax(theta)'}}),
          line:0,
          msg:{zh:'最小的版本：一次選擇、三個結果。問題是「動作是抽出來的」，而抽樣不能微分。',
               en:'The smallest version: one choice, three outcomes. The problem is that the action is drawn, and drawing cannot be differentiated.'},
          panels:[{lbl:{zh:'E[f]', en:'E[f]'}, chips:[chip(F2(SF.mean), 'ok')]}]});

  // 2. the staircase
  sh = [];
  for (let i = 1; i < SF.stair.length; i++){
    sh.push(S.e(sx(i - 1), sy(SF.stair[i - 1][1]), sx(i), sy(SF.stair[i - 1][1]), {c:COL.tealL, w:.05}));
    sh.push(S.e(sx(i), sy(SF.stair[i - 1][1]), sx(i), sy(SF.stair[i][1]), {c:COL.tealL, w:.05}));
  }
  sh.push(S.e(sx(SF.stair.length / 2), .9, sx(SF.stair.length / 2), 4.8, {c:COL.orange, w:.04, dash:'.1 .1'}));
  sh.push(fitT(4.9, .62, {zh:'同一組骰子下，4,000 次抽樣的平均隨 theta 的變化（視窗寬度 0.005）',
                          en:'the average of 4,000 draws as theta moves, with the dice held fixed (a window of 0.005)'},
               {c:COL.tealL, fs:.28}));
  F.push({shapes:caps(sh, {cap:{zh:'它是階梯，不是曲線：中間完全是平的',
                                en:'it is a staircase, not a curve: flat all the way between jumps'},
                           cap2:{zh:'所以「對樣本微分」在幾乎每個點都得到 0，在跳的地方則不存在',
                                 en:'so differentiating the samples gives 0 almost everywhere, and nothing at all at the jumps'}}),
          line:2,
          msg:{zh:'把 theta 推 ' + SF.eps + '，' + SF.n + ' 次抽樣裡有 ' + SF.moved.reduce((a, b) => a + b, 0) + ' 次換了動作。平的地方導數是 0，而那是你幾乎一定會落在的地方。',
               en:'Nudge theta by ' + SF.eps + ' and ' + SF.moved.reduce((a, b) => a + b, 0) + ' of ' + SF.n + ' draws change action. On the flats the derivative is 0, and the flats are where you almost always land.'},
          panels:[{lbl:{zh:'換了動作的抽樣', en:'draws that changed'}, chips:[chip(String(SF.moved.reduce((a, b) => a + b, 0)) + ' / ' + SF.n, 'bad')]},
                  {lbl:{zh:'推 ' + SF.big_eps + ' 時', en:'at ' + SF.big_eps}, chips:[chip(String(SF.moved_big.reduce((a, b) => a + b, 0)), 'hot')]}]});

  // 3. three answers
  sh = [];
  const labs = ['theta 0', 'theta 1', 'theta 2'];
  for (let i = 0; i < 3; i++){
    const rows = [[SF.exact[i], 'ok'], [SF.est[i], 'hot'], [SF.path[i], 'bad']];
    rows.forEach((r, j) => {
      sh.push(S.r(2.5 + j * 2.1, 1.3 + i * 1.05, 1.85, .80, r[1], F4(r[0]), {fs:.32}));
    });
    sh.push(fitT(2.3, 1.78 + i * 1.05, labs[i], {anchor:'end', c:COL.grey, fs:.28}));
  }
  ['exact', 'score function', 'differentiating'].forEach((t, j) => {
    sh.push(fitT(2.5 + j * 2.1 + .92, 1.05,
                 j === 0 ? {zh:'精確解', en:'exact'}
                         : j === 1 ? {zh:'score function', en:'score function'}
                                   : {zh:'對樣本微分', en:'differentiating'},
                 {c:COL.pale, fs:.27}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'同一個導數，三種算法',
                                en:'the same derivative, three ways'},
                           cap2:{zh:'第三欄不是雜訊，是恰好的 0，再多抽樣也不會變',
                                 en:'the third column is not noise, it is exactly zero, and more samples will not change it'}}),
          line:5,
          msg:{zh:'score function 跟精確解對得上；對樣本微分整欄都是 0.0000。差別只在導數落在哪：樣本上還是機率上。',
               en:'The score function matches the exact answer; differentiating the samples gives 0.0000 down the column. The difference is only where the derivative lands: on the sample, or on the probability.'},
          panels:[{lbl:{zh:'抽樣數', en:'samples'}, chips:[chip(String(SF.n))]},
                  {lbl:{zh:'對樣本微分', en:'pathwise'}, chips:[chip('0.0000', 'bad')]}]});

  // 4. the identity
  sh = [];
  sh.push(fitT(4.9, 1.5, 'd/dtheta E[f(a)]  =  E[ f(a) * d/dtheta log pi(a) ]',
               {c:COL.tealL, fs:.40}));
  side(sh, 1.1, 2.5, [
    [{zh:'左邊：我們真正要的東西', en:'left: the thing actually wanted'}, COL.pale],
    [{zh:'右邊：只要會抽樣、會讀分數就能估', en:'right: estimable from draws and a score alone'}, COL.pale],
    [{zh:'f 從頭到尾只被「讀」，不被微分', en:'f is only ever read, never differentiated'}, COL.orange],
    [{zh:'所以 f 可以是模擬器、遊戲、或一個人給的評分',
      en:'so f can be a simulator, a game, or a person scoring an answer'}, COL.grey, .27]]);
  F.push({shapes:caps(sh, {cap:{zh:'這一行就是今天剩下所有東西的來源',
                                en:'this one line is where everything else today comes from'}}),
          line:6,
          msg:{zh:'這就是 REINFORCE 的全部：把微分從「抽出來的動作」搬到「抽它的那個機率」。',
               en:'That is the whole of REINFORCE: move the derivative off the action that was drawn and onto the probability that drew it.'},
          panels:[{lbl:{zh:'需要可微的東西', en:'what must be differentiable'}, chips:[chip('log pi', 'ok')]},
                  {lbl:{zh:'不需要', en:'what need not be'}, chips:[chip('f', 'hot')]}]});
  return F.list;
}

/* ----------------------------------------------------------- tab: weights */
function weightFrames(){
  const F = new Frames();
  const T = EPISODE.actions.length;
  const colx = t => 1.55 + t * Math.min(1.05, 7.0 / T);
  function row(y, vals, hi, fmt, st){
    const out = [];
    vals.forEach((v, t) => {
      out.push(S.r(colx(t), y, .92, .62, t === hi ? 'hot' : (st || 'idle'),
                   fmt ? fmt(v) : String(v), {fs:.28}));
    });
    return out;
  }
  // walk the episode
  for (let t = 0; t < T; t++){
    const sh = gridShapes(null, NT.findIndex(s => s[0] === EPISODE.states[t][0] && s[1] === EPISODE.states[t][1]));
    side(sh, 4.6, .70, [
      [{zh:'第 ' + t + ' 步', en:'step ' + t}, COL.tealL, .32],
      [{zh:'動作 ' + GRID.anames[EPISODE.actions[t]] + '，機率 ' + F2(EPISODE.pi[t][EPISODE.actions[t]]),
        en:'action "' + GRID.anames[EPISODE.actions[t]] + '", drawn with probability ' + F2(EPISODE.pi[t][EPISODE.actions[t]])}, COL.pale],
      [{zh:'拿到的獎勵 ' + F2(EPISODE.rewards[t]), en:'reward ' + F2(EPISODE.rewards[t])}, COL.pale],
      [{zh:'這一步之後的總報酬 G = ' + F2(EPISODE.G[t]),
        en:'return from here on, G = ' + F2(EPISODE.G[t])}, COL.orange],
      [{zh:'這一格的平均值 V = ' + F2(EPISODE.V[t]), en:'the average value of this square, V = ' + F2(EPISODE.V[t])}, COL.grey, .27],
      [{zh:'優勢 adv = ' + F2(EPISODE.adv[t]), en:'advantage, adv = ' + F2(EPISODE.adv[t])}, COL.grey, .27]]);
    F.push({shapes:caps(sh, {cap:{zh:'一個回合，每一步都要被給一個權重',
                                  en:'one episode, and every step needs a weight'}}),
            line:1,
            msg:{zh:'第 ' + t + ' 步拿到 G = ' + F2(EPISODE.G[t]) + '。問題是：這個數字要原封不動當權重，還是先減掉什麼？',
                 en:'Step ' + t + ' collects G = ' + F2(EPISODE.G[t]) + '. The question is whether that number is the weight, or whether something comes off it first.'},
            panels:[{lbl:{zh:'G_t', en:'G_t'}, chips:[chip(F2(EPISODE.G[t]), 'hot')]},
                    {lbl:{zh:'V(s_t)', en:'V(s_t)'}, chips:[chip(F2(EPISODE.V[t]))]},
                    {lbl:{zh:'G_t - V(s_t)', en:'G_t - V(s_t)'}, chips:[chip(F2(EPISODE.G[t] - EPISODE.V[t]), 'ok')]}]});
  }
  // the five weight rows
  const names = [{zh:'整段回合的報酬 G_0', en:'the whole-episode return G_0'},
                 {zh:'reward to go  G_t', en:'reward to go  G_t'},
                 {zh:'減一個常數  G_t - b', en:'a constant baseline  G_t - b'},
                 {zh:'減這一格的平均  G_t - V(s)', en:'a value baseline  G_t - V(s)'},
                 {zh:'減 Q(s,a)（錯的）', en:'an action baseline G_t - Q(s,a) (wrong)'}];
  const whys = [
    {zh:'每一步都乘同一個數字：第 0 步的運氣也被記在最後一步頭上。',
     en:'every step is multiplied by the same number, so step 0’s luck is charged to the last step too.'},
    {zh:'只算這一步之後發生的事：之前的事跟這個動作無關。',
     en:'only what came after this step: what came before had nothing to do with this action.'},
    {zh:'減掉 ' + F2(EPISODE.const_b) + ' 之後，數字才開始分正負——「比平常好」而不是「有分數」。',
     en:'after taking off ' + F2(EPISODE.const_b) + ' the numbers start having signs: better than usual, not merely positive.'},
    {zh:'每一格減掉自己的平均，剩下的就是「比這格平常好多少」。',
     en:'each square loses its own average, leaving how much better than usual this was.'},
    {zh:'Q(s,a) 正好是 G 的平均，所以整個估計式的平均變成 0。',
     en:'Q(s,a) is exactly the mean of G, so the estimator’s own mean becomes zero.'}];
  for (let k = 0; k < 5; k++){
    let sh = [];
    sh.push(fitT(4.9, .55, {zh:'同一個回合的五種權重', en:'five weights for the same episode'},
                 {c:COL.tealL, fs:.32}));
    sh.push(fitT(1.45, 1.26, 'G_t', {anchor:'end', c:COL.grey, fs:.28}));
    row(.95, EPISODE.G, -1, F2, 'done').forEach(s => sh.push(s));
    for (let j = 0; j <= k; j++){
      sh.push(fitT(1.45, 2.16 + j * .80, j === 4 ? 'G - Q' : (j === 0 ? 'G_0' : (j === 1 ? 'G_t' : (j === 2 ? 'G - b' : 'G - V'))),
                   {anchor:'end', c:COL.grey, fs:.26}));
      row(1.85 + j * .80, EPISODE.weights[j], -1, F2,
          j === k ? (j === 4 ? 'bad' : 'ok') : 'done').forEach(s => sh.push(s));
    }
    sh.push(fitT(4.9, 5.30, names[k], {c:k === 4 ? COL.red : COL.orange, fs:.30}));
    F.push({shapes:caps(sh, {cap:whys[k], capc:k === 4 ? COL.red : COL.pale}),
            line:2 + k,
            msg:k === 4
              ? {zh:'注意這一列幾乎全是小數字、正負都有——而它們的平均恰好是 0，所以這個估計式沒有方向可言。',
                 en:'Notice this row is small and signed in both directions - and its mean is exactly zero, so this estimator has no direction at all.'}
              : {zh:names[k].zh + '：' + whys[k].zh, en:names[k].en + ': ' + whys[k].en},
            panels:[{lbl:{zh:'常數 b', en:'the constant b'}, chips:[chip(F2(EPISODE.const_b))]},
                    {lbl:{zh:'這一列的和', en:'sum of this row'},
                     chips:[chip(F2(EPISODE.weights[k].reduce((a, b) => a + b, 0)), k === 4 ? 'bad' : 'hot')]}]});
  }
  // the scoreboard
  const sh = [];
  sh.push(fitT(4.9, .55, {zh:STATS.n + ' 個回合，每一種權重對上精確梯度',
                          en:STATS.n + ' episodes, every weight scored against the exact gradient'},
               {c:COL.tealL, fs:.30}));
  const cols = ['idle', 'idle', 'ok', 'ok', 'bad'];
  const short = [{zh:'整段', en:'whole'}, {zh:'到終點', en:'to go'},
                 {zh:'+常數', en:'+const'}, {zh:'+V(s)', en:'+V(s)'}, {zh:'+Q(s,a)', en:'+Q(s,a)'}];
  bars(STATS.rows.map(r => r.n_star), short, 1.1, 3.1, 1.70, 2.1,
       Math.max.apply(null, STATS.rows.map(r => r.n_star)), cols, F0)
    .forEach(s => sh.push(s));
  sh.push(fitT(4.9, 3.75, {zh:'要幾個回合，雜訊才跟梯度本身一樣大（越小越好）',
                           en:'episodes before the noise is as large as the gradient itself (lower is less waiting)'},
               {c:COL.grey, fs:.27}));
  bars(STATS.rows.map(r => r.up32), short, 1.1, 5.35, 1.70, 1.2, 1.0, cols, F2)
    .forEach(s => sh.push(s));
  sh.push(S.e(1.1, 5.35 - 1.2 * .5, 9.0, 5.35 - 1.2 * .5, {c:COL.grey, w:.03, dash:'.12 .10'}));
  F.push({shapes:caps(sh, {cap:{zh:'下面那排：32 個回合時，估計出來的方向有多常是對的（虛線 = 丟銅板）',
                               en:'the lower row: how often 32 episodes point uphill (the dashed line is a coin)'},
                           cap2:{zh:'最右邊那根的「要幾個回合」是沒有意義的——它根本沒有平均可以收斂',
                                 en:'the rightmost bar’s episode count means nothing: it has no mean to converge to'}}),
          line:8,
          msg:{zh:'減掉一個看得到動作的東西，不會讓估計變準，而是讓它變成丟銅板：' + F2(STATS.rows[4].up32) + ' 的時候方向是對的。',
               en:'Subtracting something that looks at the action does not sharpen the estimate, it turns it into a coin: it points uphill ' + F2(STATS.rows[4].up32) + ' of the time.'},
          panels:[{lbl:{zh:'精確梯度長度', en:'|grad J|'}, chips:[chip(F4(STATS.gnorm))]},
                  {lbl:{zh:'錯誤那個的平均長度', en:'|mean| of the wrong one'}, chips:[chip(F4(STATS.rows[4].mean_norm), 'bad')]},
                  {lbl:{zh:'偏差（標準誤）', en:'bias in sems'}, chips:[chip(F2(STATS.rows[4].sems), 'bad')]}]});
  return F.list;
}

/* -------------------------------------------------------------- tab: knobs */
function knobFrames(){
  const F = new Frames();
  const v = curV();
  const rows = v === 0 ? TOLL : SHIFT;
  const key1 = v === 0 ? 'whole' : 'rtg';
  const key2 = v === 0 ? 'rtg' : 'const';
  const key3 = v === 0 ? 'base' : 'value';
  const title = v === 0
    ? {zh:'回合一開始丟一次硬幣：+c 或 -c，沒有任何動作能影響它',
       en:'one coin flip at the very start of the episode, +c or -c, which no action can influence'}
    : {zh:'回合結束時發一個常數 c，每個報酬都平移一樣多',
       en:'a constant c handed out at the end, moving every return by the same amount'};
  const lab = [{zh:'整段報酬', en:'whole return'}, {zh:'reward to go', en:'reward to go'},
               v === 0 ? {zh:'再加 V(s)', en:'+ value baseline'} : {zh:'再減常數', en:'+ constant baseline'}];
  const maxv = Math.max.apply(null, rows.map(r => Math.max(r[key1], r[key2], r[key3])));
  const lg = x => Math.log10(Math.max(1, x));
  const ly = x => 4.9 - 3.5 * lg(x) / Math.max(1e-9, lg(maxv));
  const lx = i => 1.3 + 7.1 * i / (rows.length - 1);
  for (let k = 0; k < rows.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .55, title, {c:COL.tealL, fs:.29}));
    [[key1, COL.grey], [key2, COL.tealL], [key3, COL.orange]].forEach(([key, col], j) => {
      for (let i = 1; i <= k; i++)
        sh.push(S.e(lx(i - 1), ly(rows[i - 1][key]), lx(i), ly(rows[i][key]), {c:col, w:.055}));
      for (let i = 0; i <= k; i++)
        sh.push(S.c(lx(i), ly(rows[i][key]), .10, i === k ? 'hot' : 'idle', ''));
      if (k > 0) sh.push(fitT(lx(k) + .18, ly(rows[k][key]), F0(rows[k][key]),
                              {anchor:'start', c:col, fs:.26}));
    });
    rows.forEach((r, i) => sh.push(S.t(lx(i), 5.28, 'c = ' + (v === 0 ? r.toll : r.shift),
                                       {c:i === k ? COL.orangeL : COL.grey, fs:.26})));
    sh.push(fitT(.95, 1.0, {zh:'要幾個回合', en:'episodes'}, {anchor:'start', c:COL.grey, fs:.25}));
    const r = rows[k];
    const msg = v === 0
      ? (k === 0
         ? {zh:'c = 0：三條線都在幾百個回合。接下來加的東西完全不改變真正的梯度——它只是雜訊。',
            en:'c = 0: all three sit in the hundreds. What gets added next does not change the true gradient at all - it is pure noise.'}
         : {zh:'c = ' + r.toll + '：整段報酬要 ' + F0(r.whole) + ' 個回合，reward to go 只要 ' + F0(r.rtg) + '（' + F2(r.whole / r.rtg) + ' 倍）。硬幣只丟一次、而且在第一個決定之前就丟完，所以之後每一步都可以不理它——這個倍數會隨「丟幾次」直接改變。',
            en:'c = ' + r.toll + ': the whole return needs ' + F0(r.whole) + ' episodes, reward to go only ' + F0(r.rtg) + ' (' + F2(r.whole / r.rtg) + 'x). The coin is tossed once, before every decision but the first, so every later step can ignore it - and that multiple moves directly with how many times it is tossed.'})
      : (k === 0
         ? {zh:'c = 0：有沒有 baseline 差不多（' + F0(r.rtg) + ' 對 ' + F0(r.const) + '）。',
            en:'c = 0: with and without a baseline look similar (' + F0(r.rtg) + ' against ' + F0(r.const) + ').'}
         : {zh:'c = ' + r.shift + '：沒有 baseline 要 ' + F0(r.rtg) + ' 個回合，有 baseline 還是 ' + F0(r.const) + '——那一欄從頭到尾沒動過，因為常數正是 baseline 學到的東西。',
            en:'c = ' + r.shift + ': without a baseline it needs ' + F0(r.rtg) + ' episodes; with one it is still ' + F0(r.const) + '. That column never moves, because the constant is exactly what a baseline learns.'});
    F.push({shapes:caps(sh, {cap:lab.map(l => l.zh).join(' / ') === '' ? null
                                 : {zh:'灰：' + lab[0].zh + '　青：' + lab[1].zh + '　橘：' + lab[2].zh,
                                    en:'grey: ' + lab[0].en + '   cyan: ' + lab[1].en + '   orange: ' + lab[2].en},
                             cap2:{zh:'兩個旋鈕都讓真正的梯度一個位元都沒變',
                                   en:'neither knob changes the true gradient by a single bit'}}),
            line:v === 0 ? 2 : 4,
            msg:msg,
            panels:v === 0
              ? [{lbl:{zh:'整段報酬', en:'whole return'}, chips:[chip(F0(r.whole))]},
                 {lbl:{zh:'reward to go', en:'reward to go'}, chips:[chip(F0(r.rtg), 'ok')]},
                 {lbl:{zh:'再加 baseline', en:'and a baseline'}, chips:[chip(F0(r.base))]}]
              : [{lbl:{zh:'沒有 baseline', en:'no baseline'}, chips:[chip(F0(r.rtg), 'bad')]},
                 {lbl:{zh:'減常數', en:'constant baseline'}, chips:[chip(F0(r.const), 'ok')]},
                 {lbl:{zh:'減 V(s)', en:'value baseline'}, chips:[chip(F0(r.value), 'ok')]}]});
  }
  // the closing frame
  const sh = [];
  if (v === 0){
    side(sh, 1.0, 1.4, [
      [{zh:'reward to go 拿掉的是「決定之前」的雜訊', en:'reward to go removes noise from before the decision'}, COL.tealL, .32],
      [{zh:'它拿不掉第一步的，因為那一步真的發生在硬幣之前',
        en:'it cannot remove it from the first step, which really did happen before the coin'}, COL.pale],
      [{zh:'baseline 也救不了：沒有任何「你站在哪」的函數猜得到硬幣',
        en:'and a baseline cannot help: no function of where you stand predicts a coin'}, COL.orange],
      [{zh:'' + F0(TOLL[TOLL.length - 1].rtg) + ' 對 ' + F0(TOLL[TOLL.length - 1].base) + '，差不多一樣',
        en:F0(TOLL[TOLL.length - 1].rtg) + ' against ' + F0(TOLL[TOLL.length - 1].base) + ', much the same'}, COL.grey, .27],
      [{zh:'這個倍數要跟機制一起檢查：硬幣多丟幾次，它就掉下來',
        en:'check the multiple against the mechanism: toss the coin more than once and it falls'}, COL.grey, .27]]);
  } else {
    side(sh, 1.0, 1.4, [
      [{zh:'沒有 baseline 時，每一個做過的動作都被往上推',
        en:'without a baseline every action that was taken gets pushed up'}, COL.red, .32],
      [{zh:'好動作跟壞動作的差別，變成兩個大數字之間的小差額',
        en:'and good versus bad becomes a small difference between two large numbers'}, COL.pale],
      [{zh:'32 個回合指對方向的比例：' + F2(SHIFT[0].up_rtg) + ' 掉到 ' + F2(SHIFT[SHIFT.length - 1].up_rtg),
        en:'the fraction of 32-episode batches pointing uphill falls from ' + F2(SHIFT[0].up_rtg) + ' to ' + F2(SHIFT[SHIFT.length - 1].up_rtg)}, COL.orange],
      [{zh:'有 baseline 的話：' + F2(SHIFT[0].up_const) + ' 到 ' + F2(SHIFT[SHIFT.length - 1].up_const) + '，完全沒動',
        en:'with one: ' + F2(SHIFT[0].up_const) + ' to ' + F2(SHIFT[SHIFT.length - 1].up_const) + ', unmoved'}, COL.tealL],
      [{zh:'但這一欄是恆等式不是量測：baseline 是被「給」那個常數的',
        en:'but that column is an identity, not a measurement: the baseline is handed the constant'}, COL.grey, .27],
      [{zh:'要學的版本在下一個分頁：它救回大部分，不是全部',
        en:'the version that has to learn it is in the next tab: it recovers most, not all'}, COL.grey, .27]]);
  }
  F.push({shapes:caps(sh, {cap:{zh:'兩個旋鈕修的是不同的東西，而且互相補不了對方',
                                en:'the two knobs fix different things, and neither covers for the other'}}),
          line:v === 0 ? 6 : 7,
          msg:v === 0
            ? {zh:'reward to go 跟 baseline 不是同一招的兩個版本：一個處理時間（之前還是之後），一個處理尺度（有沒有減掉平常值）。',
               en:'Reward to go and a baseline are not two versions of one trick: one is about time (before or after), the other about level (whether the usual amount has been taken off).'}
            : {zh:'baseline 的工作不是讓估計變準，是把「我做過這件事」變成「這件事比平常好」。',
               en:'A baseline’s job is not to sharpen the estimate. It is to turn "I did this" into "this went better than usual".'},
          panels:[{lbl:{zh:'真正的梯度', en:'the true gradient'}, chips:[chip({zh:'一個位元都沒變', en:'unchanged, bit for bit'}.en, 'ok')]}]});
  return F.list;
}

/* ----------------------------------------------------------- tab: saturate */
function satFrames(){
  const F = new Frames();
  const bad = SAT.filter(r => r.which === 'on a bad action');
  const good = SAT.filter(r => r.which === 'on the good action');
  const gmax = Math.max.apply(null, SAT.map(r => r.grad));
  const px = i => 1.3 + 7.1 * i / (bad.length - 1);
  const py = g => 4.75 - 3.3 * g / gmax;
  const jy = j => 4.75 - 3.3 * j / 0.80;
  for (let k = 0; k < bad.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .55, {zh:'其他格子不動，只把起點鎖成「機率 p 走某個動作」',
                            en:'the rest held fixed; the start square plays one action with probability p'},
                 {c:COL.tealL, fs:.28}));
    for (let i = 1; i <= k; i++){
      sh.push(S.e(px(i - 1), py(bad[i - 1].grad), px(i), py(bad[i].grad), {c:COL.red, w:.06}));
      sh.push(S.e(px(i - 1), py(good[i - 1].grad), px(i), py(good[i].grad), {c:COL.tealL, w:.05}));
      sh.push(S.e(px(i - 1), jy(bad[i - 1].J), px(i), jy(bad[i].J), {c:COL.orange, w:.045, dash:'.12 .10'}));
    }
    for (let i = 0; i <= k; i++){
      sh.push(S.c(px(i), py(bad[i].grad), .10, i === k ? 'hot' : 'bad', ''));
      sh.push(S.c(px(i), py(good[i].grad), .09, 'ok', ''));
    }
    bad.forEach((r, i) => sh.push(S.t(px(i), 5.22, 'p = ' + r.p,
                                      {c:i === k ? COL.orangeL : COL.grey, fs:.25})));
    sh.push(fitT(9.0, 1.05, {zh:'橘虛線：J', en:'orange dashes: J'}, {anchor:'end', c:COL.orange, fs:.25}));
    const msg = k === 0
      ? {zh:'p = 0.25 就是四個動作一樣的那一列，所以左右兩邊是同一個策略、J 當然一樣。',
         en:'p = 0.25 is the uniform row, so both halves describe the same policy and J matches.'}
      : (bad[k].p >= 0.99
         ? {zh:'p = ' + bad[k].p + '：推力只剩 ' + F4(bad[k].grad) + '（比最大的 p = 0.8 小 ' + F0(bad[2].grad / bad[k].grad) + ' 倍，比 p = 0.5 小 ' + F0(bad[1].grad / bad[k].grad) + ' 倍），而 J 已經掉到 ' + F4(bad[k].J) + '。「不再變」跟「對了」從外面看一模一樣。',
            en:'p = ' + bad[k].p + ': the push is down to ' + F4(bad[k].grad) + ' (' + F0(bad[2].grad / bad[k].grad) + 'x smaller than its peak at p = 0.8, ' + F0(bad[1].grad / bad[k].grad) + 'x smaller than at p = 0.5) while J has collapsed to ' + F4(bad[k].J) + '. "It stopped changing" and "it is right" look identical from outside.'}
         : {zh:'p = ' + bad[k].p + '：錯誤那條的推力是 ' + F4(bad[k].grad) + '，J = ' + F4(bad[k].J) + '。推力的最大值落在 p = 0.8，不是在剛好錯一半的 p = 0.5。',
            en:'p = ' + bad[k].p + ': the push on the bad action is ' + F4(bad[k].grad) + ', J = ' + F4(bad[k].J) + '. It peaks at p = 0.8, not at the half-made p = 0.5.'});
    F.push({shapes:caps(sh, {cap:{zh:'紅：押在壞動作上的推力　青：押在好動作上的推力',
                                  en:'red: the push on a bad action   cyan: the push on the good one'},
                             cap2:{zh:'梯度裡的 pi(a|s) 因子：越確定，拿到的推力越小',
                                   en:'the pi(a|s) factor inside the gradient: the surer it is, the smaller the push'}}),
            line:0, msg:msg,
            panels:[{lbl:'p', chips:[chip(String(bad[k].p), 'hot')]},
                    {lbl:{zh:'推力', en:'the push'}, chips:[chip(F4(bad[k].grad), 'bad')]},
                    {lbl:'J', chips:[chip(F4(bad[k].J))]}]});
  }
  // recovery
  REC.rows.forEach((r, k) => {
    const sh = [];
    sh.push(fitT(4.9, .55, {zh:'從「99% 押在 ' + REC.action + '」出發，跑 ' + REC.episodes + ' 個回合（J 一開始是 ' + F4(REC.J0) + '）',
                            en:'starting 99% committed to "' + REC.action + '", for ' + REC.episodes + ' episodes (J starts at ' + F4(REC.J0) + ')'},
                 {c:COL.tealL, fs:.28}));
    REC.rows.forEach((q, j) => {
      const st = j === k ? (q.still < .5 ? 'ok' : 'bad') : 'done';
      sh.push(S.r(1.3 + j * 2.6, 3.2 - 2.4 * q.median / .85, 1.05, Math.max(.06, 2.4 * q.median / .85), st, ''));
      sh.push(S.t(1.83 + j * 2.6, 3.0 - 2.4 * q.median / .85, F3(q.median), {c:COL.pale, fs:.26}));
      sh.push(S.r(2.45 + j * 2.6, 3.2 - 2.4 * q.only / .85, 1.05, Math.max(.06, 2.4 * q.only / .85),
                  j === k ? 'hot' : 'done', ''));
      sh.push(S.t(2.98 + j * 2.6, 3.0 - 2.4 * q.only / .85, F3(q.only), {c:COL.orangeL, fs:.26}));
      sh.push(fitT(2.4 + j * 2.6, 3.62, {zh:'entropy 加權 ' + q.beta, en:'entropy bonus ' + q.beta},
                   {c:j === k ? COL.orangeL : COL.grey, fs:.25}));
      sh.push(fitT(2.4 + j * 2.6, 4.02, {zh:'還有 ' + F0(100 * q.still) + '% 押在錯的動作',
                                         en:F0(100 * q.still) + '% still on the wrong action'},
                   {c:q.still > .5 ? COL.red : COL.tealL, fs:.24}));
    });
    sh.push(S.e(1.0, 3.2 - 2.4 * REC.trained / .85, 9.0, 3.2 - 2.4 * REC.trained / .85,
                {c:COL.grey, w:.035, dash:'.12 .10'}));
    sh.push(fitT(9.0, 3.2 - 2.4 * REC.trained / .85 - .22,
                 {zh:'訓練好的策略 ' + F3(REC.trained), en:'the trained policy, ' + F3(REC.trained)},
                 {anchor:'end', c:COL.grey, fs:.24}));
    F.push({shapes:caps(sh, {cap:{zh:'左柱：它拿到的 J　右柱：只留它自己那一格、其他全部還原',
                                  en:'left bar: the J it reached   right bar: its own start square, every other square restored'},
                             cap2:{zh:'反過來只還原起點，每一列都讀到 ' + F3(REC.rows[0].fixed) + '，分不出差別',
                                   en:'restoring only the start square reads ' + F3(REC.rows[0].fixed) + ' on every row and separates nothing'}}),
            line:4,
            msg:r.still > .5
              ? {zh:'entropy 加權 ' + r.beta + '：最後還有 ' + F0(100 * r.still) + '% 押在錯的動作上，J 只到 ' + F3(r.median) + '。而它自己那一格單獨只值 ' + F3(r.only) + '——那一格從頭到尾沒修好，J 是其他格子學會跟它共存換來的。',
                 en:'Entropy bonus ' + r.beta + ': ' + F0(100 * r.still) + '% is still on the wrong action and J only reaches ' + F3(r.median) + '. Its own start square is worth just ' + F3(r.only) + ' on its own - that square was never fixed, and the climb came from the other squares learning to live with it.'}
              : {zh:'entropy 加權 ' + r.beta + '：錯誤動作掉到 ' + F0(100 * r.still) + '%，而那一格單獨就值 ' + F3(r.only) + '——這次是真的修好了。代價是天花板：' + F3(r.median) + ' 而不是 ' + F3(REC.trained) + '。',
                 en:'Entropy bonus ' + r.beta + ': the wrong action falls to ' + F0(100 * r.still) + '% and that square alone is now worth ' + F3(r.only) + ' - this time it really was fixed. The bill is the ceiling: ' + F3(r.median) + ' rather than ' + F3(REC.trained) + '.'},
            panels:[{lbl:{zh:'entropy 加權', en:'entropy bonus'}, chips:[chip(String(r.beta), 'hot')]},
                    {lbl:{zh:'還押在錯的動作', en:'still on it'}, chips:[chip(F3(r.still), r.still > .5 ? 'bad' : 'ok')]},
                    {lbl:{zh:'只留那一格', en:'that square alone'}, chips:[chip(F3(r.only), r.only > .5 ? 'ok' : 'bad')]}]});
  });
  return F.list;
}

/* ----------------------------------------------------------- tab: staleness */
function staleFrames(){
  const F = new Frames();
  const d = STALE.drift.filter(x => x.cos != null);
  const px = i => 1.3 + 7.1 * i / (d.length - 1);
  const py = c => 5.0 - 3.6 * (c - .94) / .06;
  for (const k of [3, 7, 11, d.length - 1]){
    const sh = [];
    sh.push(fitT(4.9, .55, {zh:'收集一次 4,000 個回合，然後一直用它更新',
                            en:'collect 4,000 episodes once, then keep updating on them'},
                 {c:COL.tealL, fs:.30}));
    for (let i = 1; i <= k; i++)
      sh.push(S.e(px(i - 1), py(d[i - 1].cos), px(i), py(d[i].cos), {c:COL.tealL, w:.06}));
    for (let i = 0; i <= k; i++)
      sh.push(S.c(px(i), py(d[i].cos), .09, i === k ? 'hot' : 'idle', ''));
    sh.push(fitT(px(k) + .2, py(d[k].cos), F3(d[k].cos), {anchor:'start', c:COL.orangeL, fs:.27}));
    sh.push(fitT(.95, 1.0, {zh:'跟真正梯度的夾角餘弦', en:'cosine with the true gradient'},
                 {anchor:'start', c:COL.grey, fs:.25}));
    sh.push(fitT(4.9, 5.30, {zh:'第 ' + d[k].step + ' 次更新，J 從 ' + F4(d[0].J) + ' 到 ' + F4(d[k].J),
                             en:'update ' + d[k].step + ', J from ' + F4(d[0].J) + ' to ' + F4(d[k].J)},
                 {c:COL.pale, fs:.27}));
    F.push({shapes:caps(sh, {cap:{zh:'這批資料描述的是一個已經不存在的策略',
                                  en:'this batch describes a policy that no longer exists'}}),
            line:0,
            msg:{zh:'第 ' + d[k].step + ' 次：餘弦 ' + F3(d[k].cos) + '。資料是會過期，但在策略只走了這麼一點的情況下，過期得很慢。',
                 en:'Update ' + d[k].step + ': cosine ' + F3(d[k].cos) + '. The data does go stale, but while the policy has moved this little, it goes stale slowly.'},
            panels:[{lbl:{zh:'更新次數', en:'updates'}, chips:[chip(String(d[k].step), 'hot')]},
                    {lbl:{zh:'餘弦', en:'cosine'}, chips:[chip(F3(d[k].cos))]},
                    {lbl:'J', chips:[chip(F4(d[k].J))]}]});
  }
  // the runs, and the control
  [0, 1].forEach(stage => {
    const sh = [];
    sh.push(fitT(4.9, .55, {zh:'每一批資料重複用 k 次，' + STALE.seeds + ' 個 seed',
                            en:'k passes over every batch, ' + STALE.seeds + ' seeds'},
                 {c:COL.tealL, fs:.30}));
    STALE.runs.forEach((r, j) => {
      const h1 = 3.0 * Math.max(0, r.med) / .75, h2 = 3.0 * Math.max(0, r.med_small) / .75;
      sh.push(S.r(1.25 + j * 2.0, 4.3 - h1, .80, Math.max(.05, h1), 'bad', ''));
      sh.push(S.t(1.65 + j * 2.0, 4.3 - h1 - .18, F3(r.med), {c:COL.red, fs:.25}));
      if (stage === 1){
        sh.push(S.r(2.10 + j * 2.0, 4.3 - h2, .80, Math.max(.05, h2), 'ok', ''));
        sh.push(S.t(2.50 + j * 2.0, 4.3 - h2 - .18, F3(r.med_small), {c:COL.tealL, fs:.25}));
      }
      sh.push(fitT(2.1 + j * 2.0, 4.70, 'k = ' + r.k, {c:COL.grey, fs:.26}));
    });
    F.push({shapes:caps(sh, {cap:stage === 0
                               ? {zh:'紅：步長固定在 ' + STALE.lr + '，重複用 k 次',
                                  en:'red: the step size held at ' + STALE.lr + ', k passes per batch'}
                               : {zh:'紅：步長固定　青：步長除以 k（總移動距離一樣）',
                                  en:'red: step size held   cyan: step size divided by k, so the total distance moved matches'},
                             cap2:stage === 1
                               ? {zh:'兩排各講一件事：紅的大部分是步長，青的才是重複用本身的代價',
                                  en:'the two rows say different things: red is mostly the step size, cyan is what reuse itself costs'}
                               : null}),
            line:0,
            msg:stage === 0
              ? {zh:'左邊這排自己不能當證據：k 次更新也等於把步長乘了 k 倍，所以大部分的崩掉是步長。',
                 en:'This column on its own is not evidence: k passes at the same step size move the parameters k times as far, so most of that collapse is the step size.'}
              : {zh:'把步長除以 k（總移動距離差不多一樣）之後，重複用剩下的代價才看得到：' + F3(STALE.runs[0].med_small) + ' 掉到 ' + F3(STALE.runs[STALE.runs.length - 1].med_small) + '。所以解法不是「不要重複用」，而是「重複用，但別讓策略跑太遠」。',
                 en:'Divide the step size by k - about the same total distance - and what is left is the real cost of reuse: ' + F3(STALE.runs[0].med_small) + ' down to ' + F3(STALE.runs[STALE.runs.length - 1].med_small) + '. So the fix is not "do not reuse" but "reuse, and stop the policy from walking away while you do".'},
            panels:STALE.runs.map(r => ({lbl:'k = ' + r.k,
                                         chips:stage === 0 ? [chip(F3(r.med), 'bad')]
                                                           : [chip(F3(r.med), 'bad'), chip(F3(r.med_small), 'ok')]}))});
  });
  return F.list;
}

/* ------------------------------------------------------------- tab: curves */
function learnFrames(){
  const F = new Frames();
  const keys = ['whole', 'rtg', 'const', 'value', 'action'];
  const byKey = {};
  LEARN.plain.forEach(r => { byKey[r.key] = r; });
  const names = {whole:{zh:'整段報酬', en:'whole episode'}, rtg:{zh:'reward to go', en:'reward to go'},
                 const:{zh:'+ 常數 baseline', en:'+ constant baseline'},
                 value:{zh:'+ V(s) baseline', en:'+ value baseline'},
                 action:{zh:'+ Q(s,a)（錯的）', en:'+ action baseline (wrong)'}};
  const cols = {whole:COL.grey, rtg:COL.tealL, const:COL.orange, value:COL.teal, action:COL.red};
  const lx = i => 1.5 + 6.8 * i / (LEARN.lrs.length - 1);
  const ly = j => 4.9 - 3.9 * (j + 2.6) / 5.2;
  for (let k = 0; k < keys.length; k++){
    const sh = [];
    sh.push(fitT(4.9, .55, {zh:'每一種權重都先調自己的步長（' + LEARN.episodes + ' 個回合、4 個 seed 的平均 J）',
                            en:'every weight gets its own step size first (mean J over 4 seeds, ' + LEARN.episodes + ' episodes)'},
                 {c:COL.tealL, fs:.28}));
    for (let j = 0; j <= k; j++){
      const r = byKey[keys[j]], c = cols[keys[j]];
      for (let i = 1; i < LEARN.lrs.length; i++)
        sh.push(S.e(lx(i - 1), ly(r.sweep[i - 1]), lx(i), ly(r.sweep[i]), {c:c, w:j === k ? .065 : .04}));
      for (let i = 0; i < LEARN.lrs.length; i++)
        sh.push(S.c(lx(i), ly(r.sweep[i]), .085, LEARN.lrs[i] === r.lr && j === k ? 'hot' : 'idle', ''));
    }
    LEARN.lrs.forEach((v, i) => sh.push(S.t(lx(i), 5.30, 'lr ' + v, {c:COL.grey, fs:.25})));
    sh.push(fitT(4.9, 1.00, names[keys[k]], {c:cols[keys[k]], fs:.30}));
    const r = byKey[keys[k]];
    F.push({shapes:caps(sh, {cap:{zh:'它自己最好的步長是 ' + r.lr,
                                  en:'its own best step size is ' + r.lr},
                             cap2:{zh:'用同一個步長比兩個估計式，量到的是步長',
                                   en:'comparing two estimators at one shared step size measures the step size'}}),
            line:0,
            msg:keys[k] === 'whole'
              ? {zh:'整段報酬在 lr = 1 平均只有 ' + F3(r.sweep[3]) + '，所以它只能用 ' + r.lr + '。而第三個分頁說它的變異數是比較小的那一個——變異數欄不是估計式的完整描述。',
                 en:'The whole-episode weight averages only ' + F3(r.sweep[3]) + ' at lr = 1, so it is stuck with ' + r.lr + '. The weights tab gave it the *lower* variance of the two - a variance column is not a full description of an estimator.'}
              : (keys[k] === 'action'
                 ? {zh:'錯的那個在每個步長都是負的：它不是學得慢，是沒有方向可以學。',
                    en:'The wrong one is negative at every step size: it is not learning slowly, it has no direction to learn in.'}
                 : {zh:names[keys[k]].zh + ' 的最佳步長是 ' + r.lr + '，平均 J ' + F3(Math.max.apply(null, r.sweep)) + '。',
                    en:names[keys[k]].en + ' peaks at ' + r.lr + ' with a mean J of ' + F3(Math.max.apply(null, r.sweep)) + '.'}),
            panels:[{lbl:{zh:'最佳步長', en:'best step size'}, chips:[chip(String(r.lr), 'hot')]},
                    {lbl:{zh:'中位數 J', en:'median J'}, chips:[chip(F3(r.median), 'ok')]},
                    {lbl:{zh:'低於 0.65 的次數', en:'runs below 0.65'}, chips:[chip(r.stuck + ' / ' + LEARN.seeds)]}]});
  }
  // per-seed dots
  const sh = [];
  sh.push(fitT(4.9, .55, {zh:'八個新 seed，各用自己的步長', en:'eight fresh seeds, each at its own step size'},
               {c:COL.tealL, fs:.30}));
  const dy = j => 5.0 - 4.0 * (j - .45) / .35;
  ['whole', 'rtg', 'const', 'value'].forEach((kk, j) => {
    const r = byKey[kk];
    r.js.forEach(v => sh.push(S.c(1.6 + j * 2.0, dy(v), .10, kk === 'whole' ? 'done' : 'ok', '')));
    sh.push(S.e(1.25 + j * 2.0, dy(r.median), 1.95 + j * 2.0, dy(r.median), {c:cols[kk], w:.07}));
    sh.push(fitT(1.6 + j * 2.0, 5.30, names[kk], {c:COL.grey, fs:.24}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'中間三根分不開；第一根的八個點全在其他三根之下',
                                en:'the middle three cannot be separated; column one sits below all of them'},
                           cap2:{zh:'三、四根下面的低點是另一回事：押錯路線，不是慢',
                                 en:'the low dots in columns three and four are a different thing: wrong route, not slow'}}),
          line:0,
          msg:{zh:'誠實的讀法：reward to go、常數 baseline、V(s) baseline 在這個格子上分不出高下，說誰贏就是在讀雜訊。能講的只有第一根整個低下去。',
               en:'The honest reading: reward to go, a constant baseline and a value baseline cannot be separated on this grid, and claiming a winner would be reading noise. The only resolvable thing is that column one sits below all of them.'},
          panels:['whole', 'rtg', 'const', 'value'].map(kk =>
            ({lbl:names[kk], chips:[chip(F3(byKey[kk].median), kk === 'whole' ? 'bad' : 'ok')]}))});
  // the shifted world
  const sh2 = [];
  sh2.push(fitT(4.9, .55, {zh:'同樣四種權重，但每個報酬都加上常數 ' + LEARN.shift + '（' + LEARN.knob_episodes + ' 個回合，重新調步長）',
                           en:'the same weights with a constant of ' + LEARN.shift + ' added to every return (' + LEARN.knob_episodes + ' episodes, retuned)'},
                {c:COL.tealL, fs:.27}));
  LEARN.shifted.forEach((r, j) => {
    const h = 3.4 * Math.max(0, r.median) / .75;
    sh2.push(S.r(1.9 + j * 2.4, 4.6 - h, 1.3, Math.max(.06, h), j === 0 ? 'bad' : 'ok', ''));
    sh2.push(S.t(2.55 + j * 2.4, 4.6 - h - .20, F3(r.median), {c:COL.pale, fs:.28}));
    sh2.push(fitT(2.55 + j * 2.4, 5.0, names[r.key], {c:COL.grey, fs:.25}));
    sh2.push(fitT(2.55 + j * 2.4, 5.34, 'lr ' + r.lr, {c:COL.grey, fs:.23}));
  });
  F.push({shapes:caps(sh2, {cap:{zh:'一個真正的梯度一個位元都沒變的常數，花掉 ' + F2(LEARN.shifted[1].median - LEARN.shifted[0].median) + ' 的 J',
                                 en:'a constant that leaves the true gradient bit-for-bit unchanged costs ' + F2(LEARN.shifted[1].median - LEARN.shifted[0].median) + ' of J'},
                            cap2:{zh:'三根都低於沒有常數時的 ' + F3(byKey['value'].median) + '：擋掉大部分，不是全部',
                                  en:'all three sit below ' + F3(byKey['value'].median) + ': a baseline stops most of it, not all'}}),
          line:0,
          msg:{zh:'第三個分頁的表在這裡變成學習曲線：沒有 baseline 掉到 ' + F3(LEARN.shifted[0].median) + '，兩個 baseline 疊在一起（' + F3(LEARN.shifted[1].median) + ' 與 ' + F3(LEARN.shifted[2].median) + '）。',
               en:'The knobs tab turning into a learning curve: without a baseline it falls to ' + F3(LEARN.shifted[0].median) + ', and the two baselines land on top of each other (' + F3(LEARN.shifted[1].median) + ' and ' + F3(LEARN.shifted[2].median) + ').'},
          panels:LEARN.shifted.map(r => ({lbl:names[r.key], chips:[chip(F3(r.median), r.key === 'rtg' ? 'bad' : 'ok')]}))});
  return F.list;
}

/* -------------------------------------------------------------- DAY_META */
const DAY_META = {
  title:{zh:'REINFORCE：直接對策略做梯度上升',
         en:'REINFORCE: gradient ascent on the policy itself'},
  sub:{zh:'世界是 Day 73 的格子（Russell & Norvig 的 4x3 世界，AIMA 圖 17.1），小到真正的梯度可以解出來，所以每個抽樣梯度都有尺可以量。',
       en:'The world is Day 73’s grid - Russell & Norvig’s 4x3 world, AIMA figure 17.1 - small enough that the true gradient can be solved for, so every sampled gradient here has a yardstick.'},
  tabs:[
    {id:'world', label:{zh:'策略才是被學的東西', en:'the policy is the thing being learned'},
     stage:{zh:'36 個數字，和它們的分數 J(theta)', en:'36 numbers, and their score J(theta)'},
     view:VIEW, code:CODE_WORLD, build:worldFrames,
     idea:{zh:'精確梯度是 visits(s) x pi(a|s) x adv(s,a)：baseline 不是外掛，它本來就在裡面。',
           en:'The exact gradient is visits(s) x pi(a|s) x adv(s,a) - the baseline is not bolted on, it was already there.'},
     legend:[['#ff9736', {zh:'目前那一格', en:'the square in question'}],
             ['#3fe0dd', {zh:'機率最大的動作', en:'the most likely action'}],
             ['#8fa3ac', {zh:'其他', en:'the rest'}]]},
    {id:'trick', label:{zh:'為什麼要微分 log 機率', en:'why the log-probability'},
     stage:{zh:'抽樣不能微分，但抽它的那個機率可以',
            en:'drawing cannot be differentiated; the probability that drew it can'},
     view:VIEW, code:CODE_TRICK, build:trickFrames,
     idea:{zh:'同一組骰子下，樣本平均是階梯函數，導數恰好是 0.0000。',
           en:'With the dice held fixed, the sampled average is a staircase and its derivative is exactly 0.0000.'},
     legend:[['#3fe0dd', {zh:'精確解 / 樣本平均', en:'exact / the sampled average'}],
             ['#ff9736', {zh:'score function', en:'the score function'}],
             ['#ff5c5c', {zh:'對樣本微分', en:'differentiating the samples'}]]},
    {id:'weights', label:{zh:'五種權重', en:'five weights'},
     stage:{zh:'同一個回合，五種「這一步有多好」', en:'one episode, five answers to "how good was this step"'},
     view:VIEW, code:CODE_WEIGHT, build:weightFrames,
     idea:{zh:'前四種都是無偏的；第五種把估計式的平均整個拿掉了。',
           en:'The first four are unbiased; the fifth removes the estimator’s mean entirely.'},
     legend:[['#ff9736', {zh:'目前這一步', en:'the current step'}],
             ['#3fe0dd', {zh:'有 baseline', en:'with a baseline'}],
             ['#ff5c5c', {zh:'看了動作的 baseline', en:'a baseline that looks at the action'}]]},
    {id:'knobs', label:{zh:'兩個不改答案的旋鈕', en:'two knobs that change no answer'},
     stage:{zh:'起點的硬幣，和加在每個報酬上的常數',
            en:'a coin at the start, and a constant added to every return'},
     view:VIEW, code:CODE_KNOB, build:knobFrames,
     variants:[{zh:'起點的硬幣', en:'the coin at the start'}, {zh:'每個報酬加常數', en:'a constant on every return'}],
     idea:{zh:'reward to go 修前者，baseline 修後者，而兩者都不能代替對方。',
           en:'Reward to go fixes the first, a baseline fixes the second, and neither covers for the other.'},
     legend:[['#8fa3ac', {zh:'整段報酬', en:'the whole return'}],
             ['#3fe0dd', {zh:'reward to go', en:'reward to go'}],
             ['#ff9736', {zh:'再加 baseline', en:'and a baseline'}]]},
    {id:'curves', label:{zh:'學習曲線上看得到嗎', en:'does it show in a learning curve'},
     stage:{zh:'先各自調步長，再用八個新 seed 比',
            en:'tune each step size first, then compare on eight fresh seeds'},
     view:VIEW, code:CODE_WEIGHT, build:learnFrames,
     idea:{zh:'變異數小的那個反而只能用小步長：變異數欄不是估計式的完整描述。',
           en:'The lower-variance weight is the one stuck with the smaller step: a variance column is not a full description.'},
     legend:[['#8fa3ac', {zh:'整段報酬', en:'whole episode'}],
             ['#3fe0dd', {zh:'reward to go', en:'reward to go'}],
             ['#ff9736', {zh:'有 baseline', en:'with a baseline'}],
             ['#ff5c5c', {zh:'錯的那個', en:'the wrong one'}]]},
    {id:'saturate', label:{zh:'推力在最需要的地方消失', en:'the push dies where it is needed'},
     stage:{zh:'pi(a|s) 這個因子，和 entropy 加權的帳單',
            en:'the pi(a|s) factor, and what an entropy bonus costs'},
     view:VIEW, code:CODE_SAT, build:satFrames,
     idea:{zh:'99.9% 確定的錯誤動作拿到的推力，比半錯的時候小 ' + F0(SAT.filter(r => r.which === 'on a bad action')[2].grad / SAT.filter(r => r.which === 'on a bad action')[5].grad) + ' 倍。',
           en:'A 99.9%-committed mistake gets a push ' + F0(SAT.filter(r => r.which === 'on a bad action')[2].grad / SAT.filter(r => r.which === 'on a bad action')[5].grad) + 'x smaller than a half-made one.'},
     legend:[['#ff5c5c', {zh:'押在壞動作上的推力', en:'the push on a bad action'}],
             ['#3fe0dd', {zh:'押在好動作上的推力', en:'the push on the good one'}],
             ['#ff9736', {zh:'J', en:'J'}]]},
    {id:'stale', label:{zh:'資料什麼時候過期', en:'when the data expires'},
     stage:{zh:'走一步，桌上那批資料描述的策略就不存在了',
            en:'take a step and the batch on the desk describes a policy that is gone'},
     view:VIEW, code:CODE_KNOB, build:staleFrames,
     idea:{zh:'沒有對照組的話，重複使用的代價會跟步長的代價混在一起分不開。',
           en:'Without the control, what reuse costs and what the step size costs come out as one number.'},
     legend:[['#3fe0dd', {zh:'跟真梯度的餘弦', en:'cosine with the true gradient'}],
             ['#ff5c5c', {zh:'步長固定', en:'step size held'}],
             ['#ffbe6b', {zh:'步長除以 k', en:'step size divided by k'}]]}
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
