// DAY: 67
// TITLE_ZH: IVF + Product Quantization：十億個向量塞進記憶體
// TITLE_EN: IVF + Product Quantization: a billion vectors in memory
// SUB_ZH: 一個索引做兩件事：把空間切成格子決定「要看哪裡」，再用碼本決定「每個向量存幾個位元組」。這一天把兩件事分開量——倒排桶、殘差 PQ、ADC 表、rescore、OPQ 旋轉——然後量那個沒有人寫在 README 裡的一半：metadata 過濾、刪除、以及索引建好之後才進來的資料。
// SUB_EN: An index makes two decisions: cut the space into cells to choose where to look, and use codebooks to choose how many bytes a vector is worth. This day measures them separately - inverted lists, residual PQ, the ADC table, rescoring, the OPQ rotation - and then the half nobody puts in the README: metadata filters, deletes, and the data that arrives after the index was built.
// FOLDER: day%2067%20-%20ivf%20and%20product%20quantization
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
/* the little 2D index: cells, their vectors, and the query */
function drawMap(sh, o){
  const ox = o.ox, oy = o.oy, s = o.s, open = o.open || [];
  MAP.cells.forEach((cell, j) => {
    const on = open.indexOf(j) >= 0;
    if (o.showPts !== false) cell.pts.forEach(p => {
      sh.push(S.c(ox + p[0] * s, oy + p[1] * s, on ? .055 : .042,
                  on ? 'hot' : 'soft', null));
    });
    sh.push(S.t(ox + cell.c[0] * s, oy + cell.c[1] * s, 'x',
                {c:on ? COL.orangeL : COL.tealL, fs:.30}));
  });
  sh.push(S.c(ox + MAP.q[0] * s, oy + MAP.q[1] * s, .13, 'bad', null));
  return sh;
}
const CFG = {"docs": 50000, "dims": 64, "queries": 200, "nlist": 256, "m": 8, "ksub": 256, "dsub": 8, "bytes": 8, "raw": 256};
const HEAD = {"flat_recall": 0.948, "flat_scan": 3071, "pq_recall": 0.403, "rescore_recall": 0.891, "fraction": 0.0614};
const CURVE = [{"nprobe": 1, "recall": 0.674, "scanned": 207, "fraction": 0.0041}, {"nprobe": 2, "recall": 0.769, "scanned": 390, "fraction": 0.0078}, {"nprobe": 4, "recall": 0.849, "scanned": 766, "fraction": 0.0153}, {"nprobe": 8, "recall": 0.899, "scanned": 1531, "fraction": 0.0306}, {"nprobe": 16, "recall": 0.948, "scanned": 3071, "fraction": 0.0614}, {"nprobe": 32, "recall": 0.98, "scanned": 6206, "fraction": 0.1241}];
const PQCURVE = [{"nprobe": 1, "recall": 0.362, "scanned": 207}, {"nprobe": 2, "recall": 0.386, "scanned": 390}, {"nprobe": 4, "recall": 0.397, "scanned": 766}, {"nprobe": 8, "recall": 0.4, "scanned": 1531}, {"nprobe": 16, "recall": 0.403, "scanned": 3071}, {"nprobe": 32, "recall": 0.401, "scanned": 6206}];
const LISTS = {"mean": 195.3125, "max": 355, "min": 68, "empty": 0, "imbalance": 1.8176};
const RESID = [{"name": "raw vector", "recall": 0.33, "error": 0.5492}, {"name": "residual", "recall": 0.403, "error": 0.4516}];
const RESC = [{"shortlist": 0, "recall": 0.403, "exact_dots": 0}, {"shortlist": 20, "recall": 0.573, "exact_dots": 20}, {"shortlist": 50, "recall": 0.785, "exact_dots": 50}, {"shortlist": 100, "recall": 0.891, "exact_dots": 100}, {"shortlist": 200, "recall": 0.931, "exact_dots": 200}];
const BUDGET = [{"m": 4, "nbits": 8, "bytes": 4, "raw": 256, "ratio": 64.0, "recall": 0.275, "build": 2.8}, {"m": 8, "nbits": 8, "bytes": 8, "raw": 256, "ratio": 32.0, "recall": 0.403, "build": 4.6}, {"m": 16, "nbits": 8, "bytes": 16, "raw": 256, "ratio": 16.0, "recall": 0.624, "build": 8.1}, {"m": 32, "nbits": 8, "bytes": 32, "raw": 256, "ratio": 8.0, "recall": 0.836, "build": 14.7}];
const SQPQ = [{"name": "float32, exact", "bytes": 256, "recall": 1.0}, {"name": "int8 per dimension (SQ)", "bytes": 64, "recall": 0.972}, {"name": "PQ, 8 codebooks", "bytes": 8, "recall": 0.311}];
const ROT = [{"name": "none (axis aligned)", "recall": 0.403, "max_share": 0.328, "min_share": 0.063}, {"name": "a random rotation", "recall": 0.429, "max_share": 0.135, "min_share": 0.114}, {"name": "PCA + balanced split (OPQ-ish)", "recall": 0.432, "max_share": 0.137, "min_share": 0.121}];
const MEM = {"raw_mb": 12.8, "codes_mb": 0.4, "centroids_mb": 0.07, "ids_mb": 0.4, "index_mb": 0.9, "ratio_without_raw": 14.8, "ratio_with_raw": 0.94, "per_100m_gb": 1.7, "raw_100m_gb": 25.6};
const FILTER = [{"selectivity": 0.01, "method": "post-filter", "recall": 0.013, "scanned": 3071, "short": 1.0}, {"selectivity": 0.01, "method": "oversample x 100", "recall": 0.503, "scanned": 3071, "short": 0.485}, {"selectivity": 0.01, "method": "pre-filter (bitmap)", "recall": 0.503, "scanned": 31, "short": 0.0}, {"selectivity": 0.01, "method": "just scan the allowed set", "recall": 1.0, "scanned": 509, "short": 0.0}, {"selectivity": 0.1, "method": "post-filter", "recall": 0.1, "scanned": 3071, "short": 1.0}, {"selectivity": 0.1, "method": "oversample x 10", "recall": 0.778, "scanned": 3071, "short": 0.435}, {"selectivity": 0.1, "method": "pre-filter (bitmap)", "recall": 0.804, "scanned": 312, "short": 0.0}, {"selectivity": 0.1, "method": "just scan the allowed set", "recall": 1.0, "scanned": 5080, "short": 0.0}, {"selectivity": 0.5, "method": "post-filter", "recall": 0.496, "scanned": 3071, "short": 0.995}, {"selectivity": 0.5, "method": "oversample x 2", "recall": 0.856, "scanned": 3071, "short": 0.435}, {"selectivity": 0.5, "method": "pre-filter (bitmap)", "recall": 0.919, "scanned": 1540, "short": 0.0}, {"selectivity": 0.5, "method": "just scan the allowed set", "recall": 1.0, "scanned": 25086, "short": 0.0}];
const CORR = {"share": 0.0201, "recall": 0.212, "scanned": 49, "empty": 0.06};
const DEL = [{"name": "index untouched (deleted rows still returned)", "recall": 0.868, "scanned": 3071, "wasted": 0.1}, {"name": "tombstones filtered at query time", "recall": 0.943, "scanned": 2764, "wasted": 0.1}, {"name": "rebuilt on the survivors", "recall": 0.943, "scanned": 2727, "wasted": 0.0}];
const DRIFT = {"original": {"mean": 195.3125, "max": 355, "min": 68, "empty": 0, "imbalance": 1.8176}, "before": {"mean": 244.140625, "max": 591, "min": 92, "empty": 0, "imbalance": 2.420736}, "after": {"mean": 244.140625, "max": 697, "min": 79, "empty": 0, "imbalance": 2.854912}, "stale_recall": 0.743, "stale_scanned": 4485, "retrained_recall": 0.988, "retrained_scanned": 4124, "new_docs": 12500};
const TRAIN = [{"sample": 1000, "recall": 0.793, "imbalance": 5.98, "empty": 0, "per_centroid": 3.9}, {"sample": 5000, "recall": 0.836, "imbalance": 2.57, "empty": 0, "per_centroid": 19.5}, {"sample": 50000, "recall": 0.94, "imbalance": 1.38, "empty": 0, "per_centroid": 195.3}];
const CIRC = {"vs_brute_force": 0.403, "vs_ivf_flat": 0.414, "flat_vs_brute": 0.948};
const BADNORM = {"recall": 0.254, "share": 0.25, "from_scaled": 0.0};
const MAP = {"cells": [{"c": [0.3374, 0.4597], "n": 48, "pts": [[0.3924, 0.493], [0.2355, 0.3198], [0.4012, 0.5533], [0.3173, 0.4021], [0.2581, 0.4918], [0.3495, 0.3664], [0.2939, 0.4435], [0.2743, 0.4883], [0.2147, 0.4177], [0.3226, 0.6257], [0.3735, 0.3614], [0.4253, 0.3863], [0.3354, 0.4412], [0.2596, 0.3166], [0.2496, 0.3428], [0.2645, 0.5844], [0.3663, 0.5711], [0.2614, 0.3038], [0.3326, 0.5831], [0.3124, 0.5605], [0.423, 0.5509], [0.3256, 0.453], [0.3063, 0.4864], [0.3769, 0.3415], [0.2336, 0.5316], [0.4038, 0.4053], [0.2405, 0.4191], [0.3824, 0.5157], [0.4486, 0.4467], [0.3501, 0.485], [0.4592, 0.4289], [0.4899, 0.4557], [0.3429, 0.4891], [0.2549, 0.4553], [0.3149, 0.5663], [0.2185, 0.3992], [0.2911, 0.5499], [0.354, 0.456], [0.3519, 0.5819], [0.4734, 0.4772], [0.4812, 0.4775], [0.4462, 0.4954], [0.3687, 0.4266], [0.3848, 0.3432], [0.4127, 0.4116], [0.2873, 0.5732], [0.2232, 0.4211], [0.3114, 0.3698]]}, {"c": [0.7466, 0.5279], "n": 27, "pts": [[0.7999, 0.5071], [0.7414, 0.6744], [0.6842, 0.4638], [0.7296, 0.5247], [0.6779, 0.5017], [0.7832, 0.473], [0.6927, 0.5211], [0.7784, 0.5567], [0.6501, 0.5824], [0.601, 0.5429], [0.7291, 0.4666], [0.8277, 0.5338], [0.7974, 0.4544], [0.6816, 0.5776], [0.7088, 0.4218], [0.729, 0.4244], [0.8298, 0.5471], [0.7243, 0.4576], [0.6545, 0.489], [0.9014, 0.5974], [0.7323, 0.5854], [0.8551, 0.5404], [0.7712, 0.5769], [0.6146, 0.5607], [0.7649, 0.4636], [0.7835, 0.6196], [0.9131, 0.5891]]}, {"c": [0.3101, 0.1225], "n": 24, "pts": [[0.4085, 0.0453], [0.4051, 0.0735], [0.2136, 0.2032], [0.2614, 0.0467], [0.3651, 0.1758], [0.2295, 0.0623], [0.3734, 0.035], [0.2553, 0.0718], [0.2564, 0.154], [0.424, 0.2153], [0.2275, 0.1648], [0.339, 0.1457], [0.3054, 0.198], [0.3595, 0.1025], [0.3347, 0.1164], [0.3387, 0.0381], [0.4027, 0.0159], [0.3381, 0.1773], [0.2721, 0.2647], [0.2348, 0.1567], [0.391, 0.1295], [0.2448, 0.0342], [0.1846, 0.0715], [0.2781, 0.2418]]}, {"c": [0.8193, 0.9668], "n": 14, "pts": [[0.7853, 0.941], [0.7465, 0.9553], [0.8924, 0.9498], [0.9993, 0.9553], [0.7346, 0.9923], [0.699, 0.9966], [0.7919, 0.9623], [0.8208, 0.9602], [0.903, 0.9983], [0.8197, 0.9368], [0.806, 0.9726], [0.7836, 0.9384], [0.9011, 0.9768], [0.7867, 0.9992]]}, {"c": [0.8792, 0.125], "n": 33, "pts": [[0.8797, 0.0642], [0.8722, 0.0185], [0.7985, 0.194], [0.8088, 0.1529], [0.9889, 0.1877], [0.8233, 0.1573], [0.8613, 0.1637], [0.9224, 0.2015], [0.8905, 0.2423], [0.9187, 0.1336], [0.8011, 0.0191], [0.9598, 0.1389], [0.7844, 0.0135], [0.8173, 0.0156], [0.9315, 0.2265], [0.8843, 0.1268], [0.9457, 0.1898], [0.8227, 0.0063], [0.9103, 0.0906], [0.9954, 0.1691], [0.8929, 0.1562], [0.8447, 0.222], [0.8227, 0.0756], [0.8888, 0.151], [0.8484, 0.0316], [0.8106, 0.255], [0.7983, 0.176], [0.8944, 0.1453], [0.8099, 0.0418], [0.9153, 0.058], [0.9102, 0.1359], [0.9804, 0.1614], [0.9817, 0.0023]]}, {"c": [0.8591, 0.7738], "n": 23, "pts": [[0.805, 0.8079], [0.8977, 0.8442], [0.9917, 0.7237], [0.858, 0.8288], [0.7598, 0.8229], [0.7412, 0.7133], [0.8081, 0.6668], [0.8976, 0.7988], [0.7312, 0.7431], [0.9396, 0.8512], [0.8436, 0.7749], [0.9575, 0.6535], [0.8196, 0.7644], [0.9289, 0.8202], [0.8653, 0.8419], [0.7422, 0.7663], [0.8351, 0.7023], [0.9789, 0.7028], [0.9625, 0.7798], [0.7211, 0.7615], [0.7833, 0.7847], [0.9627, 0.8931], [0.9281, 0.7504]]}, {"c": [0.4273, 0.8747], "n": 20, "pts": [[0.4349, 0.9742], [0.4485, 0.7989], [0.3679, 0.951], [0.3994, 0.9364], [0.3905, 0.7979], [0.4795, 0.9585], [0.3417, 0.9281], [0.3416, 0.824], [0.4772, 0.8331], [0.3961, 0.7817], [0.3733, 0.9508], [0.4739, 0.8811], [0.4428, 0.8698], [0.4806, 0.9427], [0.4892, 0.8143], [0.5044, 0.9446], [0.3493, 0.8356], [0.3601, 0.8443], [0.5178, 0.8298], [0.4769, 0.7972]]}, {"c": [0.0566, 0.1567], "n": 28, "pts": [[0.0027, 0.1952], [0.0391, 0.149], [0.049, 0.2172], [0.0167, 0.2467], [0.0656, 0.1925], [0.0, 0.0604], [0.06, 0.2773], [0.0251, 0.1559], [0.0702, 0.1577], [0.0062, 0.0579], [0.0774, 0.2126], [0.0391, 0.289], [0.0211, 0.1892], [0.0108, 0.2197], [0.0063, 0.2], [0.0622, 0.0461], [0.0012, 0.0113], [0.1006, 0.2373], [0.1268, 0.0112], [0.0798, 0.0703], [0.1097, 0.2409], [0.1079, 0.1621], [0.1303, 0.2594], [0.0406, 0.0563], [0.1256, 0.0443], [0.1105, 0.1091], [0.044, 0.1059], [0.0565, 0.2141]]}, {"c": [0.6274, 0.8795], "n": 16, "pts": [[0.6792, 0.8701], [0.6125, 0.941], [0.7129, 0.8476], [0.6314, 0.935], [0.6009, 0.8861], [0.6016, 0.981], [0.6115, 0.9215], [0.6821, 0.7884], [0.5672, 0.8045], [0.7294, 0.8391], [0.5689, 0.989], [0.5646, 0.8019], [0.5615, 0.9441], [0.6015, 0.7541], [0.5857, 0.9297], [0.728, 0.839]]}, {"c": [0.1301, 0.6868], "n": 20, "pts": [[0.149, 0.6985], [0.2219, 0.6409], [0.1071, 0.6922], [0.2114, 0.6601], [0.1715, 0.7068], [0.0374, 0.6704], [0.2807, 0.7377], [0.1031, 0.6821], [0.2434, 0.7113], [0.0633, 0.7633], [0.1198, 0.7344], [0.1319, 0.6216], [0.0351, 0.7562], [0.0082, 0.794], [0.1017, 0.6688], [0.0162, 0.6757], [0.0834, 0.6149], [0.2004, 0.598], [0.1344, 0.6453], [0.1809, 0.6647]]}, {"c": [0.8947, 0.3971], "n": 29, "pts": [[0.8062, 0.3165], [0.9237, 0.3273], [0.8644, 0.2787], [0.8897, 0.4805], [0.8588, 0.3373], [0.7937, 0.399], [0.9475, 0.3743], [0.8796, 0.4186], [0.947, 0.5022], [0.8868, 0.4999], [0.8173, 0.3982], [0.9878, 0.2997], [0.9155, 0.4408], [0.8967, 0.4692], [0.8348, 0.4116], [0.7868, 0.3917], [0.8945, 0.2975], [0.8666, 0.355], [0.9433, 0.4006], [0.8347, 0.3566], [0.9266, 0.4612], [0.9811, 0.5575], [0.8037, 0.4108], [0.9925, 0.3339], [0.9547, 0.2974], [0.864, 0.3944], [0.9554, 0.3326], [0.9941, 0.5705], [0.8996, 0.4025]]}, {"c": [0.1645, 0.9082], "n": 24, "pts": [[0.0488, 0.9992], [0.2273, 0.8954], [0.0145, 0.9332], [0.0858, 0.8449], [0.2306, 0.871], [0.1911, 0.9904], [0.0928, 0.9354], [0.1016, 0.854], [0.0678, 0.9299], [0.1819, 0.8384], [0.2441, 0.8254], [0.0609, 0.9316], [0.2047, 0.9749], [0.2539, 0.8999], [0.2384, 0.9112], [0.1933, 0.9564], [0.293, 0.9287], [0.2758, 0.8149], [0.1304, 0.9195], [0.1439, 0.8334], [0.215, 0.9887], [0.1476, 0.8912], [0.0842, 0.8976], [0.2195, 0.9307]]}, {"c": [0.5739, 0.3119], "n": 26, "pts": [[0.5153, 0.2858], [0.6524, 0.2345], [0.5556, 0.2715], [0.5034, 0.4367], [0.5064, 0.2362], [0.5562, 0.2401], [0.6354, 0.3765], [0.535, 0.3161], [0.563, 0.4918], [0.6152, 0.2481], [0.6896, 0.2494], [0.549, 0.4532], [0.7327, 0.2511], [0.483, 0.388], [0.5416, 0.4422], [0.6842, 0.261], [0.4802, 0.2489], [0.5725, 0.2817], [0.5879, 0.2439], [0.5246, 0.3803], [0.5186, 0.2393], [0.6142, 0.3984], [0.6037, 0.2591], [0.6434, 0.2335], [0.6052, 0.3363], [0.4526, 0.3057]]}, {"c": [0.085, 0.4265], "n": 29, "pts": [[0.0539, 0.3834], [0.2033, 0.3249], [0.0009, 0.4202], [0.1398, 0.5271], [0.043, 0.53], [0.0201, 0.5569], [0.1934, 0.3238], [0.1134, 0.4098], [0.071, 0.5241], [0.184, 0.4044], [0.1898, 0.3323], [0.0673, 0.3668], [0.1306, 0.5144], [0.0663, 0.349], [0.1248, 0.3535], [0.0412, 0.5362], [0.1177, 0.4774], [0.017, 0.4896], [0.0017, 0.3386], [0.0379, 0.4628], [0.1035, 0.5138], [0.0458, 0.3002], [0.1565, 0.4053], [0.0277, 0.3432], [0.0295, 0.5155], [0.0277, 0.4538], [0.0126, 0.3509], [0.192, 0.4703], [0.0526, 0.3906]]}, {"c": [0.5793, 0.0961], "n": 30, "pts": [[0.6767, 0.0608], [0.7075, 0.0012], [0.5532, 0.1063], [0.4471, 0.0573], [0.6973, 0.0057], [0.4943, 0.0505], [0.507, 0.1044], [0.6785, 0.1968], [0.6568, 0.1902], [0.5957, 0.0838], [0.5153, 0.0684], [0.588, 0.1824], [0.585, 0.0885], [0.519, 0.1486], [0.4579, 0.1062], [0.4578, 0.1519], [0.52, 0.1028], [0.6298, 0.0884], [0.4594, 0.1732], [0.6842, 0.023], [0.4529, 0.0956], [0.6892, 0.0724], [0.6624, 0.2053], [0.498, 0.1261], [0.5842, 0.0101], [0.7066, 0.0228], [0.6363, 0.1375], [0.6473, 0.0943], [0.4687, 0.1202], [0.6036, 0.0088]]}, {"c": [0.4912, 0.6658], "n": 29, "pts": [[0.3805, 0.7133], [0.4548, 0.667], [0.5941, 0.7375], [0.5014, 0.6908], [0.4167, 0.6803], [0.3757, 0.7068], [0.5051, 0.7253], [0.4906, 0.598], [0.5526, 0.6724], [0.5572, 0.6061], [0.4898, 0.6543], [0.5219, 0.7373], [0.565, 0.5765], [0.5383, 0.7638], [0.4954, 0.6772], [0.3639, 0.6729], [0.5871, 0.6106], [0.4875, 0.5994], [0.5604, 0.757], [0.5227, 0.7806], [0.4867, 0.7259], [0.4838, 0.5391], [0.5167, 0.5709], [0.3797, 0.6808], [0.3507, 0.6665], [0.6212, 0.7209], [0.4604, 0.5432], [0.4325, 0.7097], [0.5515, 0.5247]]}], "probed": [15, 1, 12], "q": [0.5600000023841858, 0.5199999809265137], "n": 420, "nlist": 16, "nprobe": 3, "scanned": 82};

/* ============================================================ tab 1: cells */
const CODE_CELLS = [
  'def add(self, points):',
  '    self.points = points',
  '    self.assign = self._nearest_cell(points)      # one cell per vector',
  '    order = np.argsort(self.assign, kind=\'stable\')',
  '    starts = np.searchsorted(self.assign[order], np.arange(self.nlist + 1))',
  '    self.lists = [order[starts[j]:starts[j + 1]] for j in range(self.nlist)]',
  '',
  'def probe_order(self, q):',
  '    """Which cells to look in, nearest centroid first."""',
  '    d = -2 * q @ self.centroids.T + (self.centroids ** 2).sum(1)',
  '    return np.argsort(d)',
  '',
  'def candidates(self, q, nprobe):',
  '    cells = self.probe_order(q)[:nprobe]',
  '    return np.concatenate([self.lists[c] for c in cells])'
];
function cellStage(phase){
  const sh = [];
  const ox = .55, oy = .95, s = 4.55;
  drawMap(sh, {ox:ox, oy:oy, s:s, open:phase === 0 ? [] : MAP.probed});
  sh.push(fitT(ox + s / 2, oy + s + .38,
    {zh:MAP.nlist + ' 個格子，' + MAP.n + ' 個向量', en:MAP.nlist + ' cells, ' + MAP.n + ' vectors'},
    {c:COL.tealL, fs:.29}));
  const lines = phase === 0
    ? [[{zh:'建索引：k-means 給格心', en:'build: k-means gives centroids'}, COL.tealL, .29],
       [{zh:'一個向量只屬於一格', en:'one vector, exactly one cell'}, COL.grey, .26],
       [{zh:'倒排表＝格子→id 清單', en:'the list is cell -> ids'}, COL.grey, .26]]
    : [[{zh:'查詢：先排序格心', en:'query: sort the centroids'}, COL.orangeL, .29],
       [{zh:'只打開最近的 ' + MAP.nprobe + ' 個', en:'open the nearest ' + MAP.nprobe + ' of them'}, COL.orangeL, .26],
       [{zh:'掃 ' + MAP.scanned + ' 個向量（共 ' + MAP.n + '）',
         en:'scan ' + MAP.scanned + ' vectors out of ' + MAP.n}, COL.tealL, .26],
       [{zh:'真實語料：' + NUM(HEAD.flat_scan) + ' / ' + NUM(CFG.docs),
         en:'real corpus: ' + NUM(HEAD.flat_scan) + ' of ' + NUM(CFG.docs)}, COL.grey, .25]];
  side(sh, 5.75, 2.30, lines, .62);
  return sh;
}
function cellFrames(){
  const F = new Frames();
  [0, 1].forEach(p => {
    F.push({shapes:caps(cellStage(p), {cap:p
              ? {zh:'紅點是查詢，橘色是真的被算到距離的向量',
                 en:'the red dot is the query, amber is what actually gets measured'}
              : {zh:'x 是格心，每個點連到它所屬的格子',
                 en:'x marks a centroid; every point belongs to one of them'}}),
            line:p ? 7 : 2, view:VIEW,
            panels:[{lbl:'cells', chips:[chip(String(CFG.nlist), 'dim')]},
                    {lbl:'opened', chips:[chip('16', 'hot')]},
                    {lbl:'scanned', chips:[chip(NUM(HEAD.flat_scan), 'ok')]}],
            msg:[
              {zh:'倒排檔案（IVF）只做一件事：**把語料切成格子**。k-means 算出 ' + CFG.nlist + ' 個格心，每個向量歸給最近的那一個，索引本身就是「格子 → 向量 id」的清單。',
               en:'An inverted file does exactly one thing: **it cuts the corpus into cells**. k-means gives ' + CFG.nlist + ' centroids, every vector is filed under the nearest one, and the index is literally the list of ids in each cell.'},
              {zh:'查詢時把格心排序，只打開最近的 nprobe 個。真實語料上 nprobe = 16 就是掃 ' + NUM(HEAD.flat_scan) + ' / ' + NUM(CFG.docs) + ' 個向量（' + PCT(HEAD.fraction) + '），recall ' + R3(HEAD.flat_recall) + '。**但格子大小沒人保證**：最大的裝 ' + LISTS.max + ' 個、最小的 ' + LISTS.min + ' 個，所以 nprobe 是固定的格子數，不是固定的工作量。',
               en:'A query sorts the centroids and opens the nearest nprobe. On the real corpus nprobe = 16 means scanning ' + NUM(HEAD.flat_scan) + ' of ' + NUM(CFG.docs) + ' vectors (' + PCT(HEAD.fraction) + ') for recall ' + R3(HEAD.flat_recall) + '. **Nobody promised the cells were the same size** - the biggest holds ' + LISTS.max + ' and the smallest ' + LISTS.min + ', so nprobe is a fixed number of cells, not a fixed amount of work.'}
            ][p]});
  });
  return F.list;
}

/* =========================================================== tab 2: nprobe */
const CODE_NPROBE = [
  'def search(self, q, k=10, nprobe=8, allowed=None):',
  '    ids = self.candidates(q, nprobe)',
  '    if allowed is not None:',
  '        ids = ids[allowed[ids]]            # the bitmap pre-filter',
  '    self.scanned += len(ids)',
  '    sims = self.points[ids] @ q            # exact, on the raw vectors',
  '    top = np.argsort(-sims)[:k]',
  '    return ids[top]'
];
function nprobeFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'nprobe：唯一的查詢期旋鈕', en:'nprobe: the only query-time knob'},
               {c:COL.tealL, fs:.31}));
  rowBars(sh, CURVE.map(r => ({label:'nprobe ' + r.nprobe, value:r.recall,
                               right:R3(r.recall),
                               far:NUM(r.scanned) + ' scanned  (' + PCT(r.fraction) + ')',
                               sty:r.nprobe === 16 ? 'hot' : 'ok'})),
          {y0:1.45, dy:.72, x0:2.60, w:3.1, top:1});
  F.push({shapes:caps(sh, {cap:{zh:'IVF-Flat：格子裡還是完整的向量',
                                en:'IVF-Flat: the cells still hold the full vectors'}}),
          line:1, view:VIEW,
          panels:[{lbl:'nprobe 1', chips:[chip(R3(CURVE[0].recall), 'dim')]},
                  {lbl:'nprobe 16', chips:[chip(R3(HEAD.flat_recall), 'ok')]},
                  {lbl:'nprobe 32', chips:[chip(R3(CURVE[5].recall), 'act')]}],
          msg:{zh:'曲線的形狀跟圖索引的 ef 一模一樣：前面陡、後面平。打開一個格子只看 ' + PCT(CURVE[0].fraction) + ' 的語料就有 ' + R3(CURVE[0].recall) + '，打開 32 個看 ' + PCT(CURVE[5].fraction) + ' 換到 ' + R3(CURVE[5].recall) + '。**同一支程式、同一份資料，recall 是你自己選的**——而且選錯不會有人告訴你。',
               en:'The curve has the same shape as ef in a graph index: steep, then flat. One cell reads ' + PCT(CURVE[0].fraction) + ' of the corpus for recall ' + R3(CURVE[0].recall) + '; thirty-two read ' + PCT(CURVE[5].fraction) + ' for ' + R3(CURVE[5].recall) + '. **Same code, same data - the recall is a number you chose**, and nothing warns you when you choose badly.'}});
  return F.list;
}

/* =============================================================== tab 3: PQ */
const CODE_PQ = [
  'def train(self, x, iters=10, sample=20_000):',
  '    self.dsub = d // self.m                  # 64 dims -> 8 slices of 8',
  '    for j in range(self.m):',
  '        sub = x[:, j * self.dsub:(j + 1) * self.dsub]',
  '        self.codebooks[j], _ = kmeans(sub, self.ksub, iters=iters,',
  '                                       seed=self.seed + j)',
  '',
  'def encode(self, x):',
  '    for j in range(self.m):',
  '        sub = x[:, j * self.dsub:(j + 1) * self.dsub]',
  '        c = self.codebooks[j]',
  '        d = (sub ** 2).sum(1)[:, None] - 2 * sub @ c.T + (c ** 2).sum(1)',
  '        codes[:, j] = np.argmin(d, axis=1)   # one byte per slice',
  '',
  '# and in IVFPQ.build, what gets encoded is the residual:',
  'base = self._rot(points)',
  'base = base - self._rot(self.ivf.centroids)[self.ivf.assign]'
];
function pqStage(phase){
  const sh = [];
  sh.push(fitT(4.9, .88, {zh:'一個向量存成幾個位元組', en:'what one vector is stored as'},
               {c:COL.tealL, fs:.30}));
  const x0 = 1.05, cw = .46, dims = 16;
  for (let d = 0; d < dims; d++) sh.push(S.r(x0 + d * cw, 1.45, cw - .03, .52, 'idle', null));
  sh.push(fitT(x0 + dims * cw / 2, 1.28, {zh:CFG.dims + ' 維、每維一個 float ＝ ' + CFG.raw + ' bytes',
         en:CFG.dims + ' dims, one float each = ' + CFG.raw + ' bytes'}, {c:COL.grey, fs:.26}));
  const slice = dims / 4;
  for (let j = 0; j < 4; j++){
    const sx = x0 + j * slice * cw;
    sh.push(S.e(sx + slice * cw / 2, 2.12, sx + slice * cw / 2, 2.62,
                {s:phase ? 'hot' : 'soft', arrow:true, w:.05}));
    sh.push(fitT(sx + slice * cw / 2, 2.05, 'slice ' + (j + 1), {c:COL.grey, fs:.24}));
    if (phase) sh.push(S.r(sx + .08, 2.70, slice * cw - .16, .62,
                           'hot', String([37, 201, 6, 148][j]), {fs:.28}));
  }
  if (phase){
    sh.push(fitT(x0 + dims * cw / 2, 3.60, {zh:CFG.m + ' 個碼本索引 ＝ ' + CFG.bytes + ' bytes（' + Math.round(CFG.raw / CFG.bytes) + ' 倍小）',
           en:CFG.m + ' codebook indexes = ' + CFG.bytes + ' bytes, ' + Math.round(CFG.raw / CFG.bytes) + 'x smaller'},
           {c:COL.orangeL, fs:.28}));
    rowBars(sh, RESID.map((r, i) => ({label:r.name, value:r.recall,
            right:R3(r.recall), far:'reconstruction error ' + r.error,
            sty:i ? 'ok' : 'bad'})),
            {y0:4.10, dy:.78, x0:3.05, w:2.6, top:.5});
  } else {
    sh.push(fitT(4.9, 3.30, {zh:'每個 slice 有自己的碼本：' + CFG.ksub + ' 個中心、每個 ' + CFG.dsub + ' 維',
                             en:'each slice has its own codebook: ' + CFG.ksub + ' centroids of ' + CFG.dsub + ' dims'},
                 {c:COL.grey, fs:.27}));
  }
  return sh;
}
function pqFrames(){
  const F = new Frames();
  [0, 1].forEach(p => {
    F.push({shapes:caps(pqStage(p), {cap:p
              ? {zh:'存的是「離格心還差多少」，不是向量本身',
                 en:'what is stored is the distance from the cell centre, not the vector'}
              : {zh:'先把向量切片', en:'first, cut the vector up'}}),
            line:p ? 16 : 1, view:VIEW,
            panels:[{lbl:'raw', chips:[chip(CFG.raw + ' B', 'dim')]},
                    {lbl:'codes', chips:[chip(CFG.bytes + ' B', 'hot')]},
                    {lbl:'recall', chips:[chip(R3(HEAD.pq_recall), 'ok')]}],
            msg:[
              {zh:'Product quantization 的做法是把 ' + CFG.dims + ' 維切成 ' + CFG.m + ' 段，每段 ' + CFG.dsub + ' 維，**每段各自做一次 k-means 得到 ' + CFG.ksub + ' 個中心**。於是一個向量就變成 ' + CFG.m + ' 個「第幾號中心」——每段剛好一個 byte。',
               en:'Product quantization cuts the ' + CFG.dims + ' dimensions into ' + CFG.m + ' slices of ' + CFG.dsub + ', and **runs a separate k-means on each slice** to get ' + CFG.ksub + ' centroids. A vector then becomes ' + CFG.m + ' centroid numbers - one byte per slice.'},
              {zh:'真正被編碼的不是向量，是**殘差**（向量減掉它的格心）。資料已經先被置中，所以同一組碼本在每個格子裡都夠用，同樣 ' + CFG.bytes + ' 個位元組描述的範圍更小：重建誤差 ' + RESID[0].error + ' → ' + RESID[1].error + '，recall ' + R3(RESID[0].recall) + ' → ' + R3(RESID[1].recall) + '。',
               en:'What actually gets encoded is not the vector but the **residual** - the vector minus its cell centre. The data is pre-centred, so one set of codebooks works in every cell and the same ' + CFG.bytes + ' bytes describe a smaller spread: reconstruction error ' + RESID[0].error + ' → ' + RESID[1].error + ', recall ' + R3(RESID[0].recall) + ' → ' + R3(RESID[1].recall) + '.'}
            ][p]});
  });
  return F.list;
}

/* ========================================================== tab 4: ceiling */
const CODE_CEIL = [
  'def adc_table(self, q):',
  '    """One (m x ksub) table per query: the distance from each piece of',
  '    the query to each entry of that piece\'s codebook."""',
  '    for j in range(self.m):',
  '        qs = q[j * self.dsub:(j + 1) * self.dsub]',
  '        t[j] = ((self.codebooks[j] - qs) ** 2).sum(1)',
  '    return t',
  '',
  '# then the scan touches no vector arithmetic at all:',
  'table = self.pq.adc_table(qc)',
  'codes = self.codes[ids]',
  'for j in range(self.pq.m):',
  '    d += table[j][codes[:, j]]            # one table lookup per piece'
];
function ceilFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'天花板是壓縮，不是探測的格子數',
                          en:'the ceiling is the compression, not the probing'},
               {c:COL.tealL, fs:.30}));
  const x0 = 1.95, w = 6.6, y0 = 1.55, h = 3.1;
  sh.push(S.r(x0, y0, w, h, 'ghost', null));
  const put = (rows, st) => {
    rows.forEach((r, i) => {
      const px = x0 + w * i / (rows.length - 1);
      const py = y0 + h * (1 - r.recall);
      if (i) {
        const q = rows[i - 1];
        sh.push(S.e(x0 + w * (i - 1) / (rows.length - 1), y0 + h * (1 - q.recall),
                    px, py, {s:st, arrow:false, w:.06}));
      }
      sh.push(S.c(px, py, .085, st, null));
    });
  };
  put(CURVE, 'ok'); put(PQCURVE, 'hot');
  sh.push(fitT(x0 + w, y0 + h * (1 - CURVE[5].recall) - .28, 'IVF-Flat',
               {anchor:'end', c:COL.tealL, fs:.27}));
  sh.push(fitT(x0 + w, y0 + h * (1 - PQCURVE[5].recall) - .28, 'IVF-PQ, ' + CFG.bytes + ' bytes',
               {anchor:'end', c:COL.orangeL, fs:.27}));
  CURVE.forEach((r, i) => sh.push(fitT(x0 + w * i / (CURVE.length - 1), y0 + h + .32,
                                       String(r.nprobe), {c:COL.grey, fs:.25})));
  sh.push(fitT(x0 + w / 2, y0 + h + .72, {zh:'nprobe', en:'nprobe'}, {c:COL.grey, fs:.26}));
  F.push({shapes:caps(sh, {cap:{zh:'同一個索引，差別只在格子裡存的是向量還是 ' + CFG.bytes + ' 個位元組',
                                en:'the same index; the cells hold either vectors or ' + CFG.bytes + ' bytes'}}),
          line:9, view:VIEW,
          panels:[{lbl:'flat', chips:[chip(R3(CURVE[5].recall), 'ok')]},
                  {lbl:'PQ', chips:[chip(R3(PQCURVE[5].recall), 'bad')]},
                  {lbl:'work', chips:[chip('8x', 'dim')]}],
          msg:{zh:'查詢不會解壓縮任何東西：它先算一張 ' + CFG.m + '×' + CFG.ksub + ' 的距離表，之後每個向量就只是 ' + CFG.m + ' 次查表。但代價在這張圖上：IVF-Flat 從 ' + R3(CURVE[2].recall) + ' 爬到 ' + R3(CURVE[5].recall) + '，IVF-PQ 幾乎不動（' + R3(PQCURVE[2].recall) + ' → ' + R3(PQCURVE[5].recall) + '）卻付了 8 倍的工作量。**量化誤差一旦主導，多開格子只是找到更多被排錯的候選**。',
               en:'The query decompresses nothing: it builds one ' + CFG.m + 'x' + CFG.ksub + ' table of distances and after that every vector costs ' + CFG.m + ' lookups. The price is this chart: IVF-Flat climbs ' + R3(CURVE[2].recall) + ' → ' + R3(CURVE[5].recall) + ' while IVF-PQ barely moves (' + R3(PQCURVE[2].recall) + ' → ' + R3(PQCURVE[5].recall) + ') for eight times the work. **Once quantization error dominates, probing more cells just finds more candidates to rank wrongly.**'}});
  return F.list;
}

/* ========================================================== tab 5: rescore */
const CODE_RESC = [
  'if rescore:',
  '    short = ids[np.argsort(dists)[:rescore]]   # the PQ shortlist',
  '    exact = points[short] @ q                  # the raw vectors, once',
  '    return short[np.argsort(-exact)[:k]]',
  '',
  '# FAISS spells the same thing IndexRefineFlat,',
  '# Qdrant spells it search_params={"quantization": {"rescore": true}}'
];
function rescFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'用便宜的表示法搜尋，用貴的表示法決定',
                          en:'search with the cheap representation, decide with the expensive one'},
               {c:COL.tealL, fs:.30}));
  rowBars(sh, RESC.map((r, i) => ({
            label:r.shortlist ? {zh:'前 ' + r.shortlist + ' 名重排', en:'top ' + r.shortlist + ' rescored'}
                              : {zh:'不重排', en:'no rescoring'},
            value:r.recall, right:R3(r.recall),
            far:r.shortlist ? r.shortlist + ' exact dot products' : '0 exact dot products',
            sty:i === 0 ? 'bad' : (r.shortlist === 100 ? 'hot' : 'ok')})),
          {y0:1.55, dy:.85, x0:3.05, w:3.2, top:1});
  F.push({shapes:caps(sh, {cap:{zh:'100 次精確內積＝語料的 0.20%',
                                en:'100 exact dot products is 0.20% of the corpus'}}),
          line:2, view:VIEW,
          panels:[{lbl:'PQ only', chips:[chip(R3(RESC[0].recall), 'bad')]},
                  {lbl:'+100', chips:[chip(R3(HEAD.rescore_recall), 'ok')]},
                  {lbl:'flat', chips:[chip(R3(HEAD.flat_recall), 'dim')]}],
          msg:{zh:'修法只有一行：PQ 的分數**只拿來選一份候選名單**，最後那一步用真正的向量重算。' + RESC[0].recall.toFixed(3) + ' → ' + R3(HEAD.rescore_recall) + '，代價是 100 次精確內積（語料的 0.20%）。這也等於宣告**原始向量必須還在某個地方**——放記憶體等於壓縮白做，放磁碟就是每個查詢結尾幾百次隨機讀，而那正是 DiskANN 這類磁碟索引整個設計的出發點。',
               en:'The fix is one line: the PQ score is **only used to pick a shortlist**, and the last step re-ranks it with the real vectors. ' + R3(RESC[0].recall) + ' → ' + R3(HEAD.rescore_recall) + ' for 100 exact dot products, 0.20% of the corpus. It also means **the raw vectors have to be somewhere**: in memory and the compression bought nothing, on disk and every query ends in a few hundred random reads - which is the entire design brief of the disk-resident indexes.'}});
  return F.list;
}

/* ============================================================ tab 6: bytes */
const CODE_BYTES = [
  'def bytes_per_vector(self):',
  '    return self.m * (1 if self.nbits <= 8 else 2)',
  '',
  '# m=4 -> 4 bytes, m=8 -> 8, m=16 -> 16, m=32 -> 32',
  'ix = IVFPQ(nlist=256, m=m, nbits=8).build(points)',
  '',
  '# scalar quantization keeps every dimension instead (Day 65):',
  'scale = float(np.abs(points).max())            # one scale for the corpus',
  'codes = np.round(points / scale * 127).astype(np.int8)'
];
function bytesFrames(){
  const F = new Frames();
  const stage = (withSq) => {
    const sh = [];
    sh.push(fitT(4.9, .92, {zh:'一個向量值幾個位元組', en:'what a vector is worth, in bytes'},
                 {c:COL.tealL, fs:.31}));
    const rows = BUDGET.map(r => ({label:r.bytes + ' bytes', value:r.recall,
                                   right:R3(r.recall), far:r.ratio + 'x smaller than float32',
                                   sty:r.bytes === CFG.bytes ? 'hot' : 'ok'}));
    if (withSq) rows.push({label:SQPQ[1].bytes + ' bytes (int8)', value:SQPQ[1].recall,
                           right:R3(SQPQ[1].recall), far:'every dimension kept, just rounded',
                           sty:'act'});
    rowBars(sh, rows, {y0:1.55, dy:.85, x0:3.00, w:3.1, top:1});
    return sh;
  };
  [0, 1].forEach(p => {
    F.push({shapes:caps(stage(p), {cap:{zh:'PQ 的列是 nprobe 16，int8 那列沒有索引；都不重排',
                                        en:'the PQ rows are at nprobe 16, the int8 row has no index; none rescored'}}),
            line:p ? 7 : 3, view:VIEW,
            panels:[{lbl:'4 B', chips:[chip(R3(BUDGET[0].recall), 'dim')]},
                    {lbl:'32 B', chips:[chip(R3(BUDGET[3].recall), 'ok')]},
                    {lbl:'int8', chips:[chip(R3(SQPQ[1].recall), 'act')]}],
            msg:[
              {zh:'位元組數是 PQ 真正的旋鈕，而且曲線兩邊都不是線性的：從 ' + BUDGET[0].bytes + ' 到 ' + BUDGET[1].bytes + ' 個位元組買到 ' + (BUDGET[1].recall - BUDGET[0].recall).toFixed(3) + '，再加倍買到 ' + (BUDGET[2].recall - BUDGET[1].recall).toFixed(3) + '。建置時間也跟著走（' + BUDGET[0].build + ' s → ' + BUDGET[3].build + ' s），因為每多一段就要多訓練一個碼本。',
               en:'The byte count is the real PQ knob, and the curve is not linear in either direction: ' + BUDGET[0].bytes + ' to ' + BUDGET[1].bytes + ' bytes buys ' + (BUDGET[1].recall - BUDGET[0].recall).toFixed(3) + ' of recall, and the next doubling buys ' + (BUDGET[2].recall - BUDGET[1].recall).toFixed(3) + '. The build follows it (' + BUDGET[0].build + ' s → ' + BUDGET[3].build + ' s), because every extra slice is another codebook to train.'},
              {zh:'Day 65 的 int8 放在同一張表上才看得出差別：同樣不帶索引窮舉時，scalar quantization **保留每一個維度**只是四捨五入，' + SQPQ[1].bytes + ' 個位元組、recall ' + R3(SQPQ[1].recall) + '；PQ 把維度整個丟掉換成碼本索引（' + CFG.bytes + ' 個位元組、小 ' + (SQPQ[1].bytes / CFG.bytes) + ' 倍）只有 ' + R3(SQPQ[2].recall) + '，recall 就是從那裡掉下去的。兩者不是競爭關係：**記憶體只是煩人的時候用 SQ，記憶體是硬限制的時候才用 PQ**。',
               en:'Day 65\'s int8 only makes sense next to it: with no index at all, scalar quantization **keeps every dimension** and merely rounds it - ' + SQPQ[1].bytes + ' bytes for recall ' + R3(SQPQ[1].recall) + ', against ' + R3(SQPQ[2].recall) + ' for the same exhaustive search over ' + CFG.bytes + '-byte PQ codes. PQ throws the dimensions away for codebook indexes, ' + (SQPQ[1].bytes / CFG.bytes) + 'x smaller, and that is where the recall went. They are not competing - **SQ is for when memory is annoying, PQ is for when memory is the binding constraint**.'}
            ][p]});
  });
  return F.list;
}

/* =========================================================== tab 7: OPQ */
const CODE_ROT = [
  'def pca_rotation(points, m, seed=0):',
  '    """The cheap OPQ: rotate onto the principal axes, then deal the',
  '    dimensions out so every subspace gets a similar share of variance."""',
  '    vals, vecs = np.linalg.eigh(cov)',
  '    for d in range(points.shape[1]):          # greedy balanced dealing',
  '        j = int(np.argmin(np.where([len(b) < dsub for b in buckets],',
  '                                   load, np.inf)))',
  '        buckets[j].append(d)',
  '        load[j] += vals[d]',
  '    perm = [d for b in buckets for d in b]',
  '    return vecs[:, perm]',
  '',
  'ix = IVFPQ(nlist=256, m=8, rotation=rot).build(points)'
];
function rotFrames(){
  const F = new Frames();
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'每段分到的位元數一樣，變異數卻不一樣',
                          en:'every slice gets the same bits; the variance is not the same'},
               {c:COL.tealL, fs:.30}));
  ROT.forEach((r, i) => {
    const y = 1.60 + i * 1.25;
    sh.push(fitT(3.35, y + .30, r.name, {anchor:'end', c:COL.tealL, fs:.26}));
    const w = 4.2;
    sh.push(S.r(3.50, y, w * r.max_share / .35, .26, i ? 'ok' : 'bad', null));
    sh.push(S.r(3.50, y + .34, w * r.min_share / .35, .26, 'soft', null));
    sh.push(fitT(3.62 + w * r.max_share / .35, y + .13, PCT(r.max_share) + ' fattest',
                 {anchor:'start', c:COL.grey, fs:.24}));
    sh.push(fitT(3.62 + w * Math.max(r.min_share / .35, .05), y + .47, PCT(r.min_share) + ' thinnest',
                 {anchor:'start', c:COL.grey, fs:.24}));
    sh.push(fitT(9.55, y + .30, 'recall ' + R3(r.recall), {anchor:'end', c:COL.tealL, fs:.26}));
  });
  F.push({shapes:caps(sh, {cap:{zh:'條狀圖是最胖與最瘦的 slice 各佔多少變異數',
                                en:'the bars are the fattest and thinnest slice\'s share of the variance'}}),
          line:8, view:VIEW,
          panels:[{lbl:'axis aligned', chips:[chip(R3(ROT[0].recall), 'bad')]},
                  {lbl:'random', chips:[chip(R3(ROT[1].recall), 'ok')]},
                  {lbl:'PCA balanced', chips:[chip(R3(ROT[2].recall), 'ok')]}],
          msg:{zh:'PQ 給每一段一樣多的位元，但這份語料的維度不平等：最胖的 slice 佔了 ' + PCT(ROT[0].max_share) + ' 的變異數、最瘦的只有 ' + PCT(ROT[0].min_share) + '，等於有一部分的碼在描述幾乎不動的方向。先轉一次軸就把它攤平（' + R3(ROT[0].recall) + ' → ' + R3(ROT[1].recall) + ' 只用**隨機**旋轉，' + R3(ROT[2].recall) + ' 用 PCA 再把維度平均分給各段）。這就是 OPQ，一句話講完，代價是每個查詢多一次矩陣乘。**但它是量出來的不是定律**：維度本來就平衡的語料上它什麼都不會給你。',
               en:'PQ gives every slice the same number of bits, but this corpus\'s dimensions are not equal: the fattest slice holds ' + PCT(ROT[0].max_share) + ' of the variance and the thinnest ' + PCT(ROT[0].min_share) + ', so part of the code is describing directions that hardly move. Rotating first flattens that out (' + R3(ROT[0].recall) + ' → ' + R3(ROT[1].recall) + ' with a *random* rotation, ' + R3(ROT[2].recall) + ' once the rotation is PCA and the dimensions are dealt out to balance the slices). That is OPQ in one sentence, for one extra matrix multiply per query. **It is a measurement, not a law** - on a corpus that is already balanced it gives you nothing.'}});
  return F.list;
}

/* ========================================================== tab 8: filters */
const CODE_FILTER = [
  '# post-filter: search, then drop what the WHERE clause forbids',
  'got = ivf.search(q, k, nprobe=nprobe)',
  'kept = [i for i in got if allowed[i]]          # may be shorter than k',
  '',
  '# oversample: ask for k / selectivity results and then filter',
  'got = ivf.search(q, int(k / s), nprobe=nprobe)',
  '',
  '# pre-filter: restrict the scan inside the cells it opens anyway',
  'ids = self.candidates(q, nprobe)',
  'ids = ids[allowed[ids]]                        # the bitmap',
  '',
  '# or just do it exactly - it is only s * N dot products',
  'ids = np.flatnonzero(allowed)',
  'scan = ids[np.argsort(-(points[ids] @ q))[:k]]'
];
function filterFrames(){
  const F = new Frames();
  const sels = [0.01, 0.10, 0.50];
  const msgs = [
    {zh:'**1% 的列被允許。** post-filter（先搜尋再丟掉）的 recall 是 ' + R3(FILTER[0].recall) + '，而且 ' + PCT(FILTER[0].short) + ' 的查詢根本回不滿 k 筆——安靜地，因為沒有錯誤可以丟。pre-filter（在本來就要打開的格子裡只掃允許的列）好很多（' + R3(FILTER[2].recall) + '）而且只掃 ' + FILTER[2].scanned + ' 個。但看最後一列：**直接把允許的 ' + NUM(FILTER[3].scanned) + ' 個掃完是精確的，而且比索引本來要掃的 ' + NUM(FILTER[0].scanned) + ' 還少。**',
     en:'**1% of rows allowed.** Post-filtering - search, then drop - gives recall ' + R3(FILTER[0].recall) + ', and ' + PCT(FILTER[0].short) + ' of queries come back with fewer than k rows, silently, because there is no error to raise. Pre-filtering (restricting the scan to allowed rows inside the cells it opens anyway) is much better (' + R3(FILTER[2].recall) + ') and reads only ' + FILTER[2].scanned + ' vectors. But look at the last row: **scanning the allowed ' + NUM(FILTER[3].scanned) + ' exactly is both correct and cheaper than the ' + NUM(FILTER[0].scanned) + ' the index would have read.**'},
    {zh:'**10%。** post-filter 還是 ' + PCT(FILTER[4].short) + ' 回不滿 k；pre-filter ' + R3(FILTER[6].recall) + ' 掃 ' + FILTER[6].scanned + ' 個，而精確掃描要 ' + NUM(FILTER[7].scanned) + ' 個。交叉點就落在這附近——**而這個數字正是查詢規劃器需要的，幾乎沒有一個向量資料庫把它交給你**。',
     en:'**10%.** Post-filtering still returns short on ' + PCT(FILTER[4].short) + ' of queries; pre-filtering gets ' + R3(FILTER[6].recall) + ' from ' + FILTER[6].scanned + ' vectors against ' + NUM(FILTER[7].scanned) + ' for the exact scan. The crossover lives around here - **and that number is exactly what a query planner needs, which almost no vector database hands you**.'},
    {zh:'**50%。** 順序整個反過來了：pre-filter ' + R3(FILTER[10].recall) + ' 只掃 ' + NUM(FILTER[10].scanned) + '，精確掃描要 ' + NUM(FILTER[11].scanned) + '。索引終於值得用了。',
     en:'**50%.** The ordering has reversed: pre-filtering gets ' + R3(FILTER[10].recall) + ' from ' + NUM(FILTER[10].scanned) + ' vectors while the exact scan needs ' + NUM(FILTER[11].scanned) + '. Now the index is worth having.'},
    {zh:'最後一格是真正會咬人的情況：允許的列只佔 ' + PCT(CORR.share) + '，但它們**擠在少數幾個群集裡**——一個客戶、一種語言、一個月份。pre-filter 的 recall 掉到 ' + R3(CORR.recall) + '，而且 ' + PCT(CORR.empty) + ' 的查詢回空的：**查詢想打開的格子，跟過濾條件允許的格子，不是同一批格子。**這就是為什麼「帶條件的向量搜尋」是資料庫的功能，而不是索引的性質。',
     en:'The last panel is the case that actually bites: the allowed rows are only ' + PCT(CORR.share) + ' of the corpus but they **sit together in a few clusters** - one customer, one language, one month. Pre-filtering drops to recall ' + R3(CORR.recall) + ' and ' + PCT(CORR.empty) + ' of queries come back empty: **the cells the query wants to open and the cells the filter allows are not the same cells.** That is why filtered search is a feature of a database rather than a property of an index.'}
  ];
  sels.forEach((s, b) => {
    const sub = FILTER.filter(r => Math.abs(r.selectivity - s) < 1e-9);
    const sh = [];
    sh.push(fitT(4.9, .92, {zh:'同一個帶條件的查詢，四種做法（允許 ' + PCT(s) + '）',
                            en:'the same filtered query, four ways (' + PCT(s) + ' of rows allowed)'},
                 {c:COL.tealL, fs:.30}));
    rowBars(sh, sub.map(r => ({label:r.method, value:r.recall, right:R3(r.recall),
            far:NUM(r.scanned) + ' scanned' + (r.short > 0.05 ? '  ·  ' + PCT(r.short) + ' short' : ''),
            sty:r.short > 0.05 ? 'bad' : (r.method.indexOf('scan') >= 0 ? 'act' : 'ok')})),
            {y0:1.70, dy:1.00, x0:3.35, w:2.8, top:1});
    F.push({shapes:caps(sh, {cap:{zh:'紅色＝回傳少於 k 筆，而且不會說',
                                  en:'red = returns fewer than k rows and says nothing'}}),
            line:[1, 5, 9][b], view:VIEW,
            panels:[{lbl:'post', chips:[chip(R3(sub[0].recall), 'bad')]},
                    {lbl:'pre', chips:[chip(R3(sub[2].recall), 'ok')]},
                    {lbl:'exact scan', chips:[chip(NUM(sub[3].scanned), 'act')]}],
            msg:msgs[b]});
  });
  const sh = [];
  sh.push(fitT(4.9, .92, {zh:'同樣 2%，但擠在少數幾個群集裡',
                          en:'the same 2%, but concentrated in a few clusters'},
               {c:COL.tealL, fs:.30}));
  drawMap(sh, {ox:.55, oy:.95, s:4.3, open:MAP.probed});
  side(sh, 5.60, 2.10, [
    [{zh:'允許的列：' + PCT(CORR.share), en:'rows allowed: ' + PCT(CORR.share)}, COL.tealL, .29],
    [{zh:'recall ' + R3(CORR.recall) + '（隨機分布時是 ' + R3(FILTER[2].recall) + '）',
      en:'recall ' + R3(CORR.recall) + ' (it was ' + R3(FILTER[2].recall) + ' when random)'}, COL.red, .27],
    [{zh:PCT(CORR.empty) + ' 的查詢回空的', en:PCT(CORR.empty) + ' of queries return nothing'}, COL.red, .27],
    [{zh:'只掃到 ' + CORR.scanned + ' 個向量', en:'only ' + CORR.scanned + ' vectors even scanned'}, COL.grey, .26]
  ], .62);
  F.push({shapes:caps(sh, {cap:{zh:'想打開的格子 ≠ 被允許的格子',
                                en:'the cells it wants are not the cells it is allowed'}}),
          line:9, view:VIEW,
          panels:[{lbl:'random 1%', chips:[chip(R3(FILTER[2].recall), 'ok')]},
                  {lbl:'clustered 2%', chips:[chip(R3(CORR.recall), 'bad')]}],
          msg:msgs[3]});
  return F.list;
}

/* ============================================================ tab 9: drift */
const CODE_DRIFT = [
  '# deleting is easy here - a tombstone is a skipped row',
  'ids = np.array([i for i in ids if i not in self.deleted])',
  '',
  '# what is not easy: new data the centroids have never seen',
  'merged = np.vstack([points, extra[\'points\']])',
  'grown = IVF(nlist=nlist, seed=0)',
  'grown.centroids = base.centroids               # no retraining',
  'grown.add(merged)',
  '',
  '# and how many points the k-means saw in the first place',
  'sub = points[rng.choice(len(points), size=n, replace=False)]',
  'ivf.centroids, _ = kmeans(sub, nlist, iters=12)'
];
function driftFrames(){
  const F = new Frames();
  const a = [];
  a.push(fitT(4.9, .92, {zh:'刪除 10%：倒排表比圖好過太多',
                         en:'deleting 10%: an inverted list is a kind place to delete'},
              {c:COL.tealL, fs:.30}));
  const DELLAB = [{zh:'什麼都沒做', en:'index untouched'},
                  {zh:'墓碑，查詢時濾掉', en:'tombstones, filtered'},
                  {zh:'在倖存者上重建', en:'rebuilt on survivors'}];
  rowBars(a, DEL.map((r, i) => ({label:DELLAB[i], value:r.recall, right:R3(r.recall),
          far:NUM(r.scanned) + ' scanned', sty:i === 0 ? 'bad' : 'ok'})),
          {y0:1.85, dy:1.15, x0:3.90, w:2.5, top:1});
  F.push({shapes:caps(a, {cap:{zh:'對照 Day 66：圖裡的墓碑還是要走過去',
                               en:'compare Day 66: in a graph the dead point is still a stepping stone'}}),
          line:1, view:VIEW,
          panels:[{lbl:'untouched', chips:[chip(R3(DEL[0].recall), 'bad')]},
                  {lbl:'tombstones', chips:[chip(R3(DEL[1].recall), 'ok')]},
                  {lbl:'rebuilt', chips:[chip(R3(DEL[2].recall), 'ok')]}],
          msg:{zh:'倒排表刪東西比圖容易得多：墓碑在這裡就只是一列被跳過（recall ' + R3(DEL[1].recall) + '，跟整個重建一樣），而在鄰近圖裡那個死掉的點還是走路的踏腳石，每次都要付。所以**重建在 IVF 裡買的不是這個**，是下一幀那個。',
               en:'Deleting from an inverted list is far kinder than from a graph: a tombstone here is just a skipped row (recall ' + R3(DEL[1].recall) + ', the same as a full rebuild), while in a proximity graph the dead point is still a stepping stone you pay for on every walk. So **a rebuild in IVF does not buy you this** - it buys you the next frame.'}});

  const b = [];
  b.push(fitT(4.9, .92, {zh:'格心是「你訓練那天的資料」的模型',
                         en:'the centroids are a model of the data you had that day'},
              {c:COL.tealL, fs:.30}));
  const pairs = [[{zh:'最大的 list', en:'biggest list'}, DRIFT.before.max, DRIFT.after.max],
                 [{zh:'失衡 (max/mean)', en:'imbalance (max / mean)'},
                  DRIFT.before.imbalance.toFixed(2), DRIFT.after.imbalance.toFixed(2)],
                 [{zh:'新資料上的 recall', en:'recall on the new data'},
                  R3(DRIFT.retrained_recall), R3(DRIFT.stale_recall)],
                 [{zh:'掃過的向量', en:'vectors scanned'}, DRIFT.retrained_scanned, DRIFT.stale_scanned]];
  b.push(fitT(5.55, 1.55, {zh:'整份重訓練', en:'retrained on all of it'}, {c:COL.tealL, fs:.27}));
  b.push(fitT(8.05, 1.55, {zh:'沿用舊格心', en:'same centroids'}, {c:COL.red, fs:.27}));
  pairs.forEach((p, i) => {
    const y = 2.05 + i * .85;
    b.push(fitT(4.75, y + .29, p[0], {anchor:'end', c:COL.grey, fs:.26}));
    b.push(S.r(4.95, y, 1.20, .58, 'ok', String(p[1]), {fs:.26}));
    b.push(S.e(6.30, y + .29, 6.95, y + .29, {s:'soft', arrow:true, w:.05}));
    b.push(S.r(7.45, y, 1.20, .58, 'bad', String(p[2]), {fs:.26}));
  });
  F.push({shapes:caps(b, {cap:{zh:NUM(DRIFT.new_docs) + ' 個新向量、12 個沒看過的群集、什麼都沒重訓練',
                               en:NUM(DRIFT.new_docs) + ' new vectors from 12 unseen clusters, nothing retrained'}}),
          line:6, view:VIEW,
          panels:[{lbl:'imbalance', chips:[chip(DRIFT.after.imbalance.toFixed(2), 'bad')]},
                  {lbl:'recall', chips:[chip(R3(DRIFT.stale_recall), 'bad')]}],
          msg:{zh:'新資料不會乖乖攤平到舊的格子裡，它會全部擠進當時最近的那幾個：最大的 list ' + DRIFT.before.max + ' → ' + DRIFT.after.max + '、失衡 ' + DRIFT.before.imbalance.toFixed(2) + ' → ' + DRIFT.after.imbalance.toFixed(2) + '（對照整份重訓練的索引），而落在那個區域的查詢**掃更多卻找到更少**（' + R3(DRIFT.stale_recall) + ' 對 ' + R3(DRIFT.retrained_recall) + '）。沒有任何錯誤。這就是向量資料庫口中的 compaction／index rebuild 在講的事情。',
               en:'New data does not spread itself across the old cells; it piles into whichever ones happened to be nearest. Against an index retrained on everything the biggest list is ' + DRIFT.after.max + ' instead of ' + DRIFT.before.max + ' and the imbalance ' + DRIFT.after.imbalance.toFixed(2) + ' instead of ' + DRIFT.before.imbalance.toFixed(2) + ', and queries that land there **scan more and find less** (' + R3(DRIFT.stale_recall) + ' against ' + R3(DRIFT.retrained_recall) + '). Nothing errors. This is what a vector database means when it says compaction, or index rebuild.'}});

  const c = [];
  c.push(fitT(4.9, .92, {zh:'k-means 當初看過幾個點，也是一個旋鈕',
                         en:'how many points the k-means saw is a knob too'},
              {c:COL.tealL, fs:.30}));
  rowBars(c, TRAIN.map((r, i) => ({label:NUM(r.sample) + ' points',
          value:r.recall, right:R3(r.recall),
          far:r.per_centroid + ' per centroid  ·  imbalance ' + r.imbalance,
          sty:i === TRAIN.length - 1 ? 'ok' : 'bad'})),
          {y0:1.95, dy:1.15, x0:3.15, w:2.9, top:1});
  F.push({shapes:caps(c, {cap:{zh:'同一份資料、同一個 nprobe，只有訓練樣本不同',
                               en:'same data, same nprobe - only the training sample differs'}}),
          line:11, view:VIEW,
          panels:[{lbl:'1k', chips:[chip(R3(TRAIN[0].recall), 'bad')]},
                  {lbl:'50k', chips:[chip(R3(TRAIN[2].recall), 'ok')]}],
          msg:{zh:'用 ' + NUM(TRAIN[0].sample) + ' 個點去訓練 ' + CFG.nlist + ' 個格心＝每個格心只看過 ' + TRAIN[0].per_centroid + ' 個點，失衡 ' + TRAIN[0].imbalance + '、recall 掉 ' + (TRAIN[2].recall - TRAIN[0].recall).toFixed(3) + '。FAISS 會為了這個比例印一行警告——**那是少數值得讀的警告**。',
               en:'Training ' + CFG.nlist + ' centroids on ' + NUM(TRAIN[0].sample) + ' points means each centroid saw ' + TRAIN[0].per_centroid + ' of them: imbalance ' + TRAIN[0].imbalance + ' and ' + (TRAIN[2].recall - TRAIN[0].recall).toFixed(3) + ' of recall gone. FAISS prints a warning about exactly this ratio - **it is one of the few warnings worth reading**.'}});
  return F.list;
}

/* =========================================================== tab 10: fail */
const CODE_FAIL = [
  '# 1. grading the compressed index against the uncompressed one',
  'flat = [ivf.search(q, k, nprobe=nprobe) for q in queries]',
  'pq   = [index.search(q, k, nprobe=nprobe) for q in queries]',
  'recall_at_k(pq, flat, k)        # not the answer, just a second opinion',
  '',
  '# 2. codebooks trained on vectors whose lengths vary',
  'points[big] *= scale',
  'ix = IVFPQ(nlist=nlist, m=m).build(points)',
  '',
  '# 3. the honest baseline',
  'gold = brute_force(points, queries, k)'
];
function failFrames(){
  const F = new Frames();
  const a = [];
  a.push(fitT(4.9, .92, {zh:'1. 拿沒壓縮的索引當答案來打分',
                         en:'1. grading the compressed index against the uncompressed one'},
              {c:COL.tealL, fs:.30}));
  rowBars(a, [
    {label:{zh:'IVF-PQ 對暴力搜尋', en:'IVF-PQ vs brute force'}, value:CIRC.vs_brute_force,
     right:R3(CIRC.vs_brute_force), sty:'ok'},
    {label:{zh:'IVF-PQ 對 IVF-Flat', en:'IVF-PQ vs IVF-Flat'}, value:CIRC.vs_ivf_flat,
     right:R3(CIRC.vs_ivf_flat), sty:'bad'},
    {label:{zh:'IVF-Flat 自己對暴力搜尋', en:'IVF-Flat itself vs brute force'},
     value:CIRC.flat_vs_brute, right:R3(CIRC.flat_vs_brute), sty:'act'}],
    {y0:1.95, dy:1.15, x0:4.05, w:2.6, top:1});
  F.push({shapes:caps(a, {cap:{zh:'兩個近似疊在一起，第二個看不見',
                               en:'two approximations in a row, and the second one is invisible'}}),
          line:3, view:VIEW,
          panels:[{lbl:'reported', chips:[chip(R3(CIRC.vs_ivf_flat), 'bad')]},
                  {lbl:'actual', chips:[chip(R3(CIRC.vs_brute_force), 'ok')]}],
          msg:{zh:'如果你的 ground truth 是另一個近似索引算出來的，分數會比真的好看：' + R3(CIRC.vs_ivf_flat) + ' 對上真正的 ' + R3(CIRC.vs_brute_force) + '，因為當分母的 IVF-Flat 自己也只有 ' + R3(CIRC.flat_vs_brute) + '。**近似的東西一定要有一個不近似的對照組**——哪怕只留一千個查詢的精確答案。',
               en:'If the ground truth comes from another approximate index the score flatters you: ' + R3(CIRC.vs_ivf_flat) + ' against a true ' + R3(CIRC.vs_brute_force) + ', because the IVF-Flat in the denominator is itself only ' + R3(CIRC.flat_vs_brute) + '. **Anything approximate needs a non-approximate reference** - even if it is only a thousand queries worth of exact answers.'}});

  const b = [];
  b.push(fitT(4.9, .92, {zh:'2. 碼本是用「長度」也訓練出來的',
                         en:'2. the codebooks are trained on lengths as well as directions'},
              {c:COL.tealL, fs:.30}));
  rowBars(b, [
    {label:{zh:'正常語料', en:'as it should be'}, value:HEAD.pq_recall,
     right:R3(HEAD.pq_recall), sty:'ok'},
    {label:{zh:PCT(BADNORM.share) + ' 的向量被放大 3 倍', en:PCT(BADNORM.share) + ' of vectors scaled 3x'},
     value:BADNORM.recall, right:R3(BADNORM.recall), sty:'bad',
     far:PCT(BADNORM.from_scaled) + ' of the results come from that group'}],
    {y0:2.25, dy:1.35, x0:3.70, w:3.0, top:1});
  F.push({shapes:caps(b, {cap:{zh:'跟 Day 65 同一個病，症狀相反',
                               en:'the same missing normalisation as Day 65, opposite symptom'}}),
          line:6, view:VIEW,
          panels:[{lbl:'recall', chips:[chip(R3(BADNORM.recall), 'bad')]},
                  {lbl:'hits from them', chips:[chip(PCT(BADNORM.from_scaled), 'dim')]}],
          msg:{zh:'把 ' + PCT(BADNORM.share) + ' 的向量乘以 3，recall 從 ' + R3(HEAD.pq_recall) + ' 掉到 ' + R3(BADNORM.recall) + '——但那群被放大的向量**只佔結果的 ' + PCT(BADNORM.from_scaled) + '**，所以傷害不是「長的贏了」。k-means 最小化平方誤差，於是**長向量把碼本整個搶走**，剩下所有人都被描述得很糟。（Day 65 是鏡像：用內積時長向量贏在排名。同一個沒正規化，兩種症狀。）',
               en:'Scale ' + PCT(BADNORM.share) + ' of the vectors by three and recall falls ' + R3(HEAD.pq_recall) + ' → ' + R3(BADNORM.recall) + ' - yet only ' + PCT(BADNORM.from_scaled) + ' of the results come from that group, so the damage is not that the long vectors won. k-means minimises squared error, so **the long vectors captured the codebooks** and everything else is now described badly. (Day 65 was the mirror image: with a dot product the long vectors win the ranking. Same missing normalisation, opposite symptom.)'}});
  return F.list;
}

/* ================================================================ meta */
const DAY_META = {
  title: {zh:'IVF ＋ Product Quantization', en:'IVF and product quantization'},
  sub: {zh:'兩個分開的決定：要看哪裡，以及每個向量存幾個位元組　·　右邊的程式碼就是 ivf_pq.py／IVF_PQ.ipynb 裡實際在跑的那一份',
        en:'two separate decisions - where to look, and how many bytes a vector is worth  ·  the code on the right is what ivf_pq.py / IVF_PQ.ipynb actually runs'},
  tabs: [
    {id:'cells', label:{zh:'切成格子', en:'the cells'},
     stage:{zh:'k-means 給格心，查詢只打開最近的幾個',
            en:'k-means gives the centroids; a query opens only the nearest few'},
     view:VIEW, code:CODE_CELLS, build:cellFrames,
     idea:{zh:'索引本身就是「格子 → 向量 id」的清單。' + NUM(CFG.docs) + ' 個向量切成 ' + CFG.nlist + ' 格（經驗法則是 sqrt(N)），nprobe = 16 只掃 ' + NUM(HEAD.flat_scan) + ' 個（' + PCT(HEAD.fraction) + '），recall ' + R3(HEAD.flat_recall) + '。',
           en:'The index is literally the list of ids in each cell. ' + NUM(CFG.docs) + ' vectors in ' + CFG.nlist + ' cells (the rule of thumb is sqrt(N)); nprobe = 16 scans ' + NUM(HEAD.flat_scan) + ' of them (' + PCT(HEAD.fraction) + ') for recall ' + R3(HEAD.flat_recall) + '.'},
     legend:[['#ff9736', {zh:'被打開的格子與它的向量', en:'the opened cells and their vectors'}],
             ['#3fe0dd', {zh:'格心', en:'a cell centroid'}],
             ['#ff5c5c', {zh:'查詢', en:'the query'}]]},
    {id:'nprobe', label:{zh:'nprobe', en:'nprobe'},
     stage:{zh:'打開幾個格子，就是 recall 換工作量',
            en:'how many cells to open is recall traded for work'},
     view:VIEW, code:CODE_NPROBE, build:nprobeFrames,
     idea:{zh:'nprobe 是查詢期唯一的旋鈕，跟圖索引的 ef 是同一個角色：' + CURVE.map(r => r.nprobe + '→' + R3(r.recall)).join('、') + '。但格子大小不一（' + LISTS.min + ' 到 ' + LISTS.max + '），所以它是固定的格子數不是固定的工作量。',
           en:'nprobe is the only query-time knob and plays the same role as ef in a graph index: ' + CURVE.map(r => r.nprobe + ' gives ' + R3(r.recall)).join(', ') + '. The cells are not equal (' + LISTS.min + ' to ' + LISTS.max + ' vectors), so it is a fixed number of cells, not a fixed amount of work.'},
     legend:[['#3fe0dd', {zh:'recall@10', en:'recall@10'}],
             ['#ff9736', {zh:'本文用的設定', en:'the setting used throughout'}]]},
    {id:'pq', label:{zh:'存成幾個 byte', en:'what is stored'},
     stage:{zh:'切片、每片一個碼本、每片一個 byte',
            en:'slice the vector, one codebook per slice, one byte per slice'},
     view:VIEW, code:CODE_PQ, build:pqFrames,
     idea:{zh:CFG.dims + ' 維切成 ' + CFG.m + ' 段，每段用自己的 ' + CFG.ksub + ' 個中心，於是一個向量 ' + CFG.raw + ' bytes 變 ' + CFG.bytes + ' bytes。編碼的是**殘差**（減掉格心）：重建誤差 ' + RESID[0].error + ' → ' + RESID[1].error + '。',
           en:CFG.dims + ' dimensions become ' + CFG.m + ' slices, each with its own ' + CFG.ksub + ' centroids, so a vector goes from ' + CFG.raw + ' bytes to ' + CFG.bytes + '. What is encoded is the **residual** - the vector minus its cell centre: reconstruction error ' + RESID[0].error + ' → ' + RESID[1].error + '.'},
     legend:[['#0a6b74', {zh:'原始的 float', en:'the original floats'}],
             ['#ff9736', {zh:'碼本索引', en:'codebook indexes'}]]},
    {id:'ceiling', label:{zh:'天花板', en:'the ceiling'},
     stage:{zh:'多開格子救不了量化誤差', en:'probing more cells does not fix quantization error'},
     view:VIEW, code:CODE_CEIL, build:ceilFrames,
     idea:{zh:'查詢先算一張 ' + CFG.m + '×' + CFG.ksub + ' 的距離表，之後每個向量只是 ' + CFG.m + ' 次查表。但 IVF-PQ 的曲線是平的（' + R3(PQCURVE[0].recall) + ' → ' + R3(PQCURVE[5].recall) + '），IVF-Flat 同一段是 ' + R3(CURVE[0].recall) + ' → ' + R3(CURVE[5].recall) + '。',
           en:'The query builds one ' + CFG.m + 'x' + CFG.ksub + ' distance table and after that every vector costs ' + CFG.m + ' lookups. But the IVF-PQ curve is flat (' + R3(PQCURVE[0].recall) + ' → ' + R3(PQCURVE[5].recall) + ') where IVF-Flat goes ' + R3(CURVE[0].recall) + ' → ' + R3(CURVE[5].recall) + ' over the same range.'},
     legend:[['#3fe0dd', {zh:'IVF-Flat', en:'IVF-Flat'}],
             ['#ff9736', {zh:'IVF-PQ（' + CFG.bytes + ' bytes）', en:'IVF-PQ at ' + CFG.bytes + ' bytes'}]]},
    {id:'rescore', label:{zh:'重排', en:'rescoring'},
     stage:{zh:'PQ 只拿來選名單，最後用真向量重算',
            en:'the codes only pick a shortlist; the real vectors decide'},
     view:VIEW, code:CODE_RESC, build:rescFrames,
     idea:{zh:'100 次精確內積（語料的 0.20%）把 recall 從 ' + R3(RESC[0].recall) + ' 拉到 ' + R3(HEAD.rescore_recall) + '。代價是**原始向量必須留著**——這正是 DiskANN 那類設計的出發點。',
           en:'100 exact dot products - 0.20% of the corpus - take recall from ' + R3(RESC[0].recall) + ' to ' + R3(HEAD.rescore_recall) + '. The price is that **the raw vectors have to be kept**, which is where the disk-resident designs come from.'},
     legend:[['#ff5c5c', {zh:'只有 PQ 分數', en:'the PQ score alone'}],
             ['#ff9736', {zh:'重排之後', en:'after rescoring'}]]},
    {id:'bytes', label:{zh:'幾個 byte 才夠', en:'how many bytes'},
     stage:{zh:'召回隨位元組數上升，但不是線性的',
            en:'recall follows the byte count, but not linearly'},
     view:VIEW, code:CODE_BYTES, build:bytesFrames,
     idea:{zh:BUDGET.map(r => r.bytes + 'B→' + R3(r.recall)).join('、') + '；不帶索引窮舉時，Day 65 的 int8 是 ' + SQPQ[1].bytes + ' bytes／' + R3(SQPQ[1].recall) + '，同樣窮舉的 PQ 只有 ' + R3(SQPQ[2].recall) + '。**SQ 保留每個維度只是四捨五入，PQ 把維度換成碼本索引**。',
           en:BUDGET.map(r => r.bytes + ' B gives ' + R3(r.recall)).join(', ') + '; with no index at all, Day 65\'s int8 gets ' + R3(SQPQ[1].recall) + ' from ' + SQPQ[1].bytes + ' bytes where the same exhaustive PQ gets ' + R3(SQPQ[2].recall) + '. **SQ keeps every dimension and rounds it; PQ replaces the dimensions with codebook indexes.**'},
     legend:[['#ff9736', {zh:'PQ 碼', en:'PQ codes'}],
             ['#9d6bff', {zh:'int8（SQ）', en:'int8 (SQ)'}]]},
    {id:'rotate', label:{zh:'OPQ 旋轉', en:'the OPQ rotation'},
     stage:{zh:'每段位元一樣多，變異數卻不一樣',
            en:'equal bits per slice, unequal variance'},
     view:VIEW, code:CODE_ROT, build:rotFrames,
     idea:{zh:'最胖的 slice 佔 ' + PCT(ROT[0].max_share) + ' 的變異數、最瘦的 ' + PCT(ROT[0].min_share) + '。先旋轉再切：' + R3(ROT[0].recall) + ' → ' + R3(ROT[2].recall) + '，一次矩陣乘。**這是量出來的不是定律。**',
           en:'The fattest slice holds ' + PCT(ROT[0].max_share) + ' of the variance and the thinnest ' + PCT(ROT[0].min_share) + '. Rotate before slicing: ' + R3(ROT[0].recall) + ' → ' + R3(ROT[2].recall) + ' for one matrix multiply. **It is a measurement, not a law.**'},
     legend:[['#ff5c5c', {zh:'不旋轉（軸對齊）', en:'axis aligned'}],
             ['#3fe0dd', {zh:'旋轉之後', en:'after rotating'}]]},
    {id:'filter', label:{zh:'WHERE 條件', en:'a WHERE clause'},
     stage:{zh:'同一個帶條件的查詢，四種做法',
            en:'the same filtered query, four ways'},
     view:VIEW, code:CODE_FILTER, build:filterFrames,
     idea:{zh:'選擇率 1% 時 post-filter 只有 ' + R3(FILTER[0].recall) + ' 而且 ' + PCT(FILTER[0].short) + ' 的查詢回不滿 k；**精確掃過允許的 ' + NUM(FILTER[3].scanned) + ' 個還比索引的 ' + NUM(FILTER[0].scanned) + ' 便宜**。到 50% 順序才反過來。',
           en:'At 1% selectivity post-filtering gets ' + R3(FILTER[0].recall) + ' and ' + PCT(FILTER[0].short) + ' of queries return fewer than k; **scanning the allowed ' + NUM(FILTER[3].scanned) + ' exactly is cheaper than the index\'s ' + NUM(FILTER[0].scanned) + '**. Only by 50% does the ordering reverse.'},
     legend:[['#ff5c5c', {zh:'回傳少於 k 筆', en:'returns fewer than k'}],
             ['#3fe0dd', {zh:'pre-filter', en:'pre-filter'}],
             ['#9d6bff', {zh:'精確掃描', en:'the exact scan'}]]},
    {id:'drift', label:{zh:'刪除與漂移', en:'deletes and drift'},
     stage:{zh:'索引建好之後，資料還會動', en:'the data keeps moving after the index is built'},
     view:VIEW, code:CODE_DRIFT, build:driftFrames,
     idea:{zh:'刪除在倒排表裡幾乎免費（' + R3(DEL[1].recall) + '，跟重建一樣）。真正會壞的是**新資料**：' + NUM(DRIFT.new_docs) + ' 個來自沒看過的群集 ⇒ 失衡 ' + DRIFT.before.imbalance.toFixed(2) + ' → ' + DRIFT.after.imbalance.toFixed(2) + '、recall ' + R3(DRIFT.retrained_recall) + ' → ' + R3(DRIFT.stale_recall) + '。',
           en:'Deleting is nearly free in an inverted list (' + R3(DEL[1].recall) + ', the same as a rebuild). What breaks is **new data**: ' + NUM(DRIFT.new_docs) + ' vectors from unseen clusters push the imbalance ' + DRIFT.before.imbalance.toFixed(2) + ' → ' + DRIFT.after.imbalance.toFixed(2) + ' and the recall ' + R3(DRIFT.retrained_recall) + ' → ' + R3(DRIFT.stale_recall) + '.'},
     legend:[['#3fe0dd', {zh:'重訓練之後', en:'retrained'}],
             ['#ff5c5c', {zh:'沿用舊格心', en:'the same old centroids'}]]},
    {id:'fail', label:{zh:'不會報錯的錯', en:'quiet failures'},
     stage:{zh:'兩個都會給你一份看起來很合理的結果',
            en:'both return a perfectly plausible list'},
     view:VIEW, code:CODE_FAIL, build:failFrames,
     idea:{zh:'(1) 拿 IVF-Flat 當 ground truth ⇒ 報 ' + R3(CIRC.vs_ivf_flat) + '，真值 ' + R3(CIRC.vs_brute_force) + '；(2) 向量長度不一 ⇒ 長的把碼本搶走，recall ' + R3(HEAD.pq_recall) + ' → ' + R3(BADNORM.recall) + '，而它們只佔結果的 ' + PCT(BADNORM.from_scaled) + '。',
           en:'(1) Using IVF-Flat as ground truth reports ' + R3(CIRC.vs_ivf_flat) + ' where the truth is ' + R3(CIRC.vs_brute_force) + '. (2) Unequal vector lengths let the long ones capture the codebooks: recall ' + R3(HEAD.pq_recall) + ' → ' + R3(BADNORM.recall) + ', while they make up only ' + PCT(BADNORM.from_scaled) + ' of the results.'},
     legend:[['#3fe0dd', {zh:'真正的數字', en:'the true number'}],
             ['#ff5c5c', {zh:'被報出來的數字', en:'the number that gets reported'}]]}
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
