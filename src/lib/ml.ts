import type {
  FeatureSpec, ModelArtifact, Preprocessor, Row, Task, TrainOutput, TrainSettings, TreeNode, ModelResult,
} from './types';
import { isMissing, mean, mulberry32, quantile, shuffle, std, toNumber } from './stats';

/* ------------------------------------------------------------------ */
/* Preprocessing: median/mode imputation, standardization, one-hot     */
/* ------------------------------------------------------------------ */

const MAX_CATEGORIES = 12;

export function fitPreprocessor(rows: Row[], featureCols: string[], scale: boolean): Preprocessor {
  const features: FeatureSpec[] = featureCols.map((name) => {
    const nums: number[] = [];
    const counts = new Map<string, number>();
    let numeric = 0; let present = 0;
    for (const r of rows) {
      const v = r[name];
      if (isMissing(v)) continue;
      present++;
      const n = toNumber(v);
      if (n !== null) { numeric++; nums.push(n); }
      const k = String(v);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    const kind = present > 0 && numeric / present >= 0.9 ? 'numeric' : 'categorical';
    const sorted = [...nums].sort((a, b) => a - b);
    const mode = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
    let categories: string[] = [];
    if (kind === 'categorical') {
      categories = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, MAX_CATEGORIES).map(([k]) => k);
      if (counts.size > MAX_CATEGORIES) categories.push('__other__');
    }
    return {
      name, kind,
      median: nums.length ? quantile(sorted, 0.5) : 0,
      mode,
      mean: scale && nums.length ? mean(nums) : 0,
      std: scale && nums.length ? (std(nums) || 1) : 1,
      categories,
    };
  });
  const outputNames: string[] = [];
  const outputSource: string[] = [];
  for (const f of features) {
    if (f.kind === 'numeric') { outputNames.push(f.name); outputSource.push(f.name); }
    else for (const c of f.categories) { outputNames.push(`${f.name}=${c}`); outputSource.push(f.name); }
  }
  return {
    features, outputNames, outputSource,
    selected: outputNames.map((_, i) => i),
    selectedNames: [...outputNames],
    featureScores: [],
    scale,
  };
}

/** Transform one raw row into the full (pre-selection) numeric vector. */
export function transformRow(pre: Preprocessor, row: Row): number[] {
  const out: number[] = [];
  for (const f of pre.features) {
    const v = row[f.name];
    if (f.kind === 'numeric') {
      const n = toNumber(v);
      out.push(((n === null ? f.median : n) - f.mean) / f.std);
    } else {
      const key = isMissing(v) ? f.mode : String(v);
      const hit = f.categories.includes(key) ? key : '__other__';
      for (const c of f.categories) out.push(c === hit ? 1 : 0);
    }
  }
  return out;
}

export const applySelection = (pre: Preprocessor, x: number[]): number[] => pre.selected.map((i) => x[i]);

/**
 * Feature scoring for top-k selection.
 * Classification: one-way ANOVA F-statistic per output column.
 * Regression: absolute Pearson correlation with the target.
 */
export function scoreFeatures(X: number[][], y: number[], task: Task, nClasses: number): number[] {
  const d = X[0]?.length ?? 0;
  const scores: number[] = [];
  for (let j = 0; j < d; j++) {
    const col = X.map((r) => r[j]);
    if (task === 'regression') {
      const mx = mean(col); const my = mean(y);
      let num = 0, dx = 0, dy = 0;
      for (let i = 0; i < col.length; i++) { num += (col[i] - mx) * (y[i] - my); dx += (col[i] - mx) ** 2; dy += (y[i] - my) ** 2; }
      scores.push(dx > 0 && dy > 0 ? Math.abs(num / Math.sqrt(dx * dy)) : 0);
    } else {
      const grand = mean(col);
      let between = 0, within = 0;
      for (let c = 0; c < nClasses; c++) {
        const vals = col.filter((_, i) => y[i] === c);
        if (!vals.length) continue;
        const m = mean(vals);
        between += vals.length * (m - grand) ** 2;
        within += vals.reduce((a, v) => a + (v - m) ** 2, 0);
      }
      const dfB = Math.max(nClasses - 1, 1);
      const dfW = Math.max(col.length - nClasses, 1);
      scores.push(within > 0 ? (between / dfB) / (within / dfW) : 0);
    }
  }
  return scores;
}

/* ------------------------------------------------------------------ */
/* Models                                                              */
/* ------------------------------------------------------------------ */

const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, z))));

function trainLogistic(X: number[][], y: number[], classes: string[], s: TrainSettings): ModelArtifact {
  const d = X[0].length; const C = classes.length; const n = X.length;
  const W = Array.from({ length: C }, () => new Array(d).fill(0));
  const b = new Array(C).fill(0);
  // One-vs-rest logistic regression, full-batch gradient descent with L2.
  for (let c = 0; c < C; c++) {
    const w = W[c];
    for (let it = 0; it < s.iterations; it++) {
      const grad = new Array(d).fill(0);
      let gb = 0;
      for (let i = 0; i < n; i++) {
        let z = b[c];
        for (let j = 0; j < d; j++) z += w[j] * X[i][j];
        const err = sigmoid(z) - (y[i] === c ? 1 : 0);
        for (let j = 0; j < d; j++) grad[j] += err * X[i][j];
        gb += err;
      }
      for (let j = 0; j < d; j++) w[j] -= s.learningRate * (grad[j] / n + s.alpha * w[j]);
      b[c] -= s.learningRate * (gb / n);
    }
  }
  return { kind: 'logistic', classes, weights: W, bias: b };
}

function solveLinear(A: number[][], rhs: number[]): number[] {
  const n = rhs.length;
  const M = A.map((row, i) => [...row, rhs[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    [M[col], M[piv]] = [M[piv], M[col]];
    const div = M[col][col] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col] / div;
      for (let k = col; k <= n; k++) M[r][k] -= factor * M[col][k];
    }
  }
  return M.map((row, i) => row[n] / (row[i] || 1e-12));
}

function trainRidge(X: number[][], y: number[], s: TrainSettings): ModelArtifact {
  // Closed-form ridge: w = (X'X + alpha I)^-1 X'y, with unpenalized intercept
  // handled by centering y (features are already standardized by default).
  const d = X[0].length;
  const yMean = mean(y);
  const A = Array.from({ length: d }, () => new Array(d).fill(0));
  const rhs = new Array(d).fill(0);
  for (let i = 0; i < X.length; i++) {
    for (let j = 0; j < d; j++) {
      rhs[j] += X[i][j] * (y[i] - yMean);
      for (let k = 0; k < d; k++) A[j][k] += X[i][j] * X[i][k];
    }
  }
  for (let j = 0; j < d; j++) A[j][j] += s.alpha * X.length;
  const weights = solveLinear(A, rhs);
  return { kind: 'ridge', weights, bias: yMean };
}

function trainGNB(X: number[][], y: number[], classes: string[]): ModelArtifact {
  const d = X[0].length;
  const priors: number[] = []; const means: number[][] = []; const vars: number[][] = [];
  for (let c = 0; c < classes.length; c++) {
    const rows = X.filter((_, i) => y[i] === c);
    priors.push(rows.length / X.length);
    const m: number[] = []; const v: number[] = [];
    for (let j = 0; j < d; j++) {
      const col = rows.map((r) => r[j]);
      const mu = mean(col);
      m.push(mu);
      v.push(Math.max(mean(col.map((x) => (x - mu) ** 2)), 1e-9));
    }
    means.push(m); vars.push(v);
  }
  return { kind: 'gnb', classes, priors, means, vars };
}

interface TreeOpts { maxDepth: number; minLeaf: number; featureFrac: number; rng: () => number }

function buildTree(X: number[][], y: number[], idx: number[], task: Task, nClasses: number, depth: number, opts: TreeOpts): TreeNode {
  const makeLeaf = (): TreeNode => {
    if (task === 'regression') return { leaf: true, value: mean(idx.map((i) => y[i])) };
    const dist = new Array(nClasses).fill(0);
    for (const i of idx) dist[y[i]]++;
    const best = dist.indexOf(Math.max(...dist));
    return { leaf: true, value: best, dist: dist.map((c) => c / idx.length) };
  };
  if (depth >= opts.maxDepth || idx.length <= opts.minLeaf * 2) return makeLeaf();
  if (task === 'classification' && new Set(idx.map((i) => y[i])).size === 1) return makeLeaf();

  const d = X[0].length;
  const nTry = Math.max(1, Math.round(d * opts.featureFrac));
  const feats = shuffle(Array.from({ length: d }, (_, i) => i), opts.rng).slice(0, nTry);

  // Impurity of current node.
  const impurity = (ids: number[]): number => {
    if (!ids.length) return 0;
    if (task === 'regression') {
      const m = mean(ids.map((i) => y[i]));
      return mean(ids.map((i) => (y[i] - m) ** 2));
    }
    const counts = new Array(nClasses).fill(0);
    for (const i of ids) counts[y[i]]++;
    return 1 - counts.reduce((a, c) => a + (c / ids.length) ** 2, 0); // Gini
  };
  const baseImp = impurity(idx);
  let bestGain = 1e-12; let bestFeat = -1; let bestThr = 0;
  for (const j of feats) {
    const vals = [...new Set(idx.map((i) => X[i][j]))].sort((a, b) => a - b);
    if (vals.length < 2) continue;
    // Candidate thresholds: up to 24 quantile midpoints (keeps it fast).
    const cand: number[] = [];
    const step = Math.max(1, Math.floor(vals.length / 24));
    for (let k = 0; k < vals.length - 1; k += step) cand.push((vals[k] + vals[k + 1]) / 2);
    for (const thr of cand) {
      const left = idx.filter((i) => X[i][j] <= thr);
      const right = idx.filter((i) => X[i][j] > thr);
      if (left.length < opts.minLeaf || right.length < opts.minLeaf) continue;
      const gain = baseImp - (left.length / idx.length) * impurity(left) - (right.length / idx.length) * impurity(right);
      if (gain > bestGain) { bestGain = gain; bestFeat = j; bestThr = thr; }
    }
  }
  if (bestFeat < 0) return makeLeaf();
  const left = idx.filter((i) => X[i][bestFeat] <= bestThr);
  const right = idx.filter((i) => X[i][bestFeat] > bestThr);
  return {
    leaf: false, feature: bestFeat, threshold: bestThr,
    left: buildTree(X, y, left, task, nClasses, depth + 1, opts),
    right: buildTree(X, y, right, task, nClasses, depth + 1, opts),
  };
}

function treePredict(node: TreeNode, x: number[]): { value: number; dist?: number[] } {
  let cur = node;
  while (!cur.leaf) cur = x[cur.feature] <= cur.threshold ? cur.left : cur.right;
  return { value: cur.value, dist: cur.dist };
}

/* ------------------------------------------------------------------ */
/* Prediction from a serializable artifact (shared worker + UI)        */
/* ------------------------------------------------------------------ */

export interface Prediction { value: number; label?: string; probs?: number[] }

export function predictArtifact(model: ModelArtifact, x: number[]): Prediction {
  switch (model.kind) {
    case 'logistic': {
      const raw = model.weights.map((w, c) => sigmoid(model.bias[c] + w.reduce((a, wj, j) => a + wj * x[j], 0)));
      const sum = raw.reduce((a, b) => a + b, 0) || 1;
      const probs = raw.map((p) => p / sum);
      const best = probs.indexOf(Math.max(...probs));
      return { value: best, label: model.classes[best], probs };
    }
    case 'ridge':
      return { value: model.bias + model.weights.reduce((a, w, j) => a + w * x[j], 0) };
    case 'gnb': {
      const logp = model.classes.map((_, c) => {
        let lp = Math.log(model.priors[c] || 1e-12);
        for (let j = 0; j < x.length; j++) {
          const v = model.vars[c][j];
          lp += -0.5 * (Math.log(2 * Math.PI * v) + ((x[j] - model.means[c][j]) ** 2) / v);
        }
        return lp;
      });
      const mx = Math.max(...logp);
      const exps = logp.map((l) => Math.exp(l - mx));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      const probs = exps.map((e) => e / sum);
      const best = probs.indexOf(Math.max(...probs));
      return { value: best, label: model.classes[best], probs };
    }
    case 'knn': {
      const dists = model.trainX.map((tx, i) => {
        let s = 0;
        for (let j = 0; j < x.length; j++) s += (tx[j] - x[j]) ** 2;
        return { d: s, y: model.trainY[i] };
      }).sort((a, b) => a.d - b.d).slice(0, model.k);
      if (model.task === 'regression') return { value: mean(dists.map((d) => d.y)) };
      const probs = new Array(model.classes.length).fill(0);
      for (const d of dists) probs[d.y] += 1 / (Math.sqrt(d.d) + 1e-6);
      const sum = probs.reduce((a, b) => a + b, 0) || 1;
      const norm = probs.map((p) => p / sum);
      const best = norm.indexOf(Math.max(...norm));
      return { value: best, label: model.classes[best], probs: norm };
    }
    case 'tree': {
      const r = treePredict(model.root, x);
      return model.task === 'classification'
        ? { value: r.value, label: model.classes[r.value], probs: r.dist }
        : { value: r.value };
    }
    case 'forest': {
      if (model.task === 'regression') {
        return { value: mean(model.trees.map((t) => treePredict(t, x).value)) };
      }
      const probs = new Array(model.classes.length).fill(0);
      for (const t of model.trees) {
        const r = treePredict(t, x);
        if (r.dist) r.dist.forEach((p, c) => { probs[c] += p / model.trees.length; });
        else probs[r.value] += 1 / model.trees.length;
      }
      const best = probs.indexOf(Math.max(...probs));
      return { value: best, label: model.classes[best], probs };
    }
  }
}

/* ------------------------------------------------------------------ */
/* Metrics                                                             */
/* ------------------------------------------------------------------ */

function rocAuc(yTrue: number[], scores: number[]): { auc: number; roc: { fpr: number; tpr: number }[] } {
  const pairs = yTrue.map((y, i) => ({ y, s: scores[i] })).sort((a, b) => b.s - a.s);
  const P = yTrue.filter((y) => y === 1).length;
  const N = yTrue.length - P;
  if (!P || !N) return { auc: NaN, roc: [] };
  let tp = 0, fp = 0, prevFpr = 0, prevTpr = 0, auc = 0;
  const roc = [{ fpr: 0, tpr: 0 }];
  let i = 0;
  while (i < pairs.length) {
    const s = pairs[i].s;
    while (i < pairs.length && pairs[i].s === s) { if (pairs[i].y === 1) tp++; else fp++; i++; }
    const fpr = fp / N; const tpr = tp / P;
    auc += (fpr - prevFpr) * (tpr + prevTpr) / 2;
    prevFpr = fpr; prevTpr = tpr;
    roc.push({ fpr, tpr });
  }
  return { auc, roc };
}

export function classificationMetrics(yTrue: number[], yPred: number[], probs: number[][] | undefined, classes: string[]) {
  const C = classes.length;
  const confusion = Array.from({ length: C }, () => new Array(C).fill(0));
  let correct = 0;
  yTrue.forEach((y, i) => { confusion[y][yPred[i]]++; if (y === yPred[i]) correct++; });
  let pSum = 0, rSum = 0, fSum = 0;
  for (let c = 0; c < C; c++) {
    const tp = confusion[c][c];
    const fp = confusion.reduce((a, row) => a + row[c], 0) - tp;
    const fn = confusion[c].reduce((a, b) => a + b, 0) - tp;
    const p = tp + fp ? tp / (tp + fp) : 0;
    const r = tp + fn ? tp / (tp + fn) : 0;
    pSum += p; rSum += r; fSum += p + r ? (2 * p * r) / (p + r) : 0;
  }
  const metrics: Record<string, number> = {
    accuracy: yTrue.length ? correct / yTrue.length : 0,
    precision: pSum / C, recall: rSum / C, f1: fSum / C,
  };
  let roc: { fpr: number; tpr: number }[] | undefined;
  if (probs && C === 2) {
    const r = rocAuc(yTrue, probs.map((p) => p[1]));
    metrics.rocAuc = r.auc; roc = r.roc;
  } else if (probs && C > 2) {
    const aucs: number[] = [];
    for (let c = 0; c < C; c++) {
      const bin = yTrue.map((y) => (y === c ? 1 : 0));
      const { auc } = rocAuc(bin, probs.map((p) => p[c]));
      if (Number.isFinite(auc)) aucs.push(auc);
    }
    if (aucs.length) metrics.rocAuc = mean(aucs); // macro one-vs-rest
  }
  return { metrics, confusion, roc };
}

export function regressionMetrics(yTrue: number[], yPred: number[]) {
  const n = yTrue.length;
  const m = mean(yTrue);
  let se = 0, ae = 0, ssTot = 0, ape = 0, apeN = 0;
  for (let i = 0; i < n; i++) {
    se += (yTrue[i] - yPred[i]) ** 2;
    ae += Math.abs(yTrue[i] - yPred[i]);
    ssTot += (yTrue[i] - m) ** 2;
    if (yTrue[i] !== 0) { ape += Math.abs((yTrue[i] - yPred[i]) / yTrue[i]); apeN++; }
  }
  return {
    rmse: Math.sqrt(se / n), mae: ae / n,
    r2: ssTot > 0 ? 1 - se / ssTot : 0,
    mape: apeN ? (ape / apeN) * 100 : NaN,
  };
}

/* ------------------------------------------------------------------ */
/* Training pipeline (runs in the worker)                              */
/* ------------------------------------------------------------------ */

export const MODEL_DEFS: { id: string; name: string; tasks: Task[] }[] = [
  { id: 'logistic', name: 'Logistic Regression', tasks: ['classification'] },
  { id: 'ridge', name: 'Ridge Regression', tasks: ['regression'] },
  { id: 'knn', name: 'k-Nearest Neighbors', tasks: ['classification', 'regression'] },
  { id: 'tree', name: 'Decision Tree', tasks: ['classification', 'regression'] },
  { id: 'forest', name: 'Random Forest', tasks: ['classification', 'regression'] },
  { id: 'gnb', name: 'Gaussian Naive Bayes', tasks: ['classification'] },
];

function trainOne(id: string, X: number[][], y: number[], classes: string[], s: TrainSettings, rng: () => number): ModelArtifact {
  switch (id) {
    case 'logistic': return trainLogistic(X, y, classes, s);
    case 'ridge': return trainRidge(X, y, s);
    case 'gnb': return trainGNB(X, y, classes);
    case 'knn': {
      // Cap stored training points so the artifact stays small and fast.
      const cap = 5000;
      const idx = X.length > cap ? shuffle(X.map((_, i) => i), rng).slice(0, cap) : X.map((_, i) => i);
      return { kind: 'knn', task: s.task, k: Math.min(s.neighbors, idx.length), classes, trainX: idx.map((i) => X[i]), trainY: idx.map((i) => y[i]) };
    }
    case 'tree':
      return { kind: 'tree', task: s.task, classes, root: buildTree(X, y, X.map((_, i) => i), s.task, classes.length, 0, { maxDepth: s.maxDepth, minLeaf: 5, featureFrac: 1, rng }) };
    case 'forest': {
      const trees: TreeNode[] = [];
      for (let t = 0; t < s.trees; t++) {
        const boot = Array.from({ length: X.length }, () => Math.floor(rng() * X.length));
        trees.push(buildTree(X, y, boot, s.task, classes.length, 0, { maxDepth: s.maxDepth, minLeaf: 3, featureFrac: 0.7, rng }));
      }
      return { kind: 'forest', task: s.task, classes, trees };
    }
    default: throw new Error(`Unknown model: ${id}`);
  }
}

const primaryScore = (task: Task, m: Record<string, number>) => (task === 'classification' ? m.f1 : m.r2);

export function runTraining(
  rows: Row[], s: TrainSettings, onProgress: (pct: number, label: string) => void,
): TrainOutput {
  const warnings: string[] = [];
  const featureCols = Object.keys(rows[0] ?? {}).filter((c) => c !== s.target);
  if (!featureCols.length) throw new Error('No feature columns - the dataset needs at least one column besides the target.');

  // Keep rows with a usable target.
  const usable: { row: Row; yRaw: string; yNum: number }[] = [];
  let dropped = 0;
  for (const row of rows) {
    const v = row[s.target];
    if (isMissing(v)) { dropped++; continue; }
    if (s.task === 'regression') {
      const n = toNumber(v);
      if (n === null) { dropped++; continue; }
      usable.push({ row, yRaw: String(v), yNum: n });
    } else {
      usable.push({ row, yRaw: String(v), yNum: 0 });
    }
  }
  if (usable.length < 30) throw new Error(`Only ${usable.length} rows have a usable target value. At least 30 are needed to train and evaluate.`);

  let classes: string[] = [];
  if (s.task === 'classification') {
    classes = [...new Set(usable.map((u) => u.yRaw))].sort();
    if (classes.length < 2) throw new Error('Classification needs at least 2 distinct target classes.');
    if (classes.length > 50) throw new Error(`Target has ${classes.length} distinct values - too many classes. Pick a different target or use regression if it is numeric.`);
    const classIndex = new Map(classes.map((c, i) => [c, i]));
    usable.forEach((u) => { u.yNum = classIndex.get(u.yRaw)!; });
  }

  const rng = mulberry32(s.seed);
  const order = shuffle(usable.map((_, i) => i), rng);
  let capped = order;
  const MAX_ROWS = 30000;
  if (order.length > MAX_ROWS) {
    capped = order.slice(0, MAX_ROWS);
    warnings.push(`Dataset capped at ${MAX_ROWS.toLocaleString()} rows for in-browser training (seeded sample). Upload a smaller extract for exact full-data results.`);
  }
  const nTest = Math.max(10, Math.round(capped.length * (s.testPct / 100)));
  const testIdx = capped.slice(0, nTest);
  const trainIdx = capped.slice(nTest);
  if (trainIdx.length < 20) throw new Error('Training split is too small. Lower the test percentage.');

  const trainRows = trainIdx.map((i) => usable[i].row);
  const yTrain = trainIdx.map((i) => usable[i].yNum);
  const yTest = testIdx.map((i) => usable[i].yNum);

  onProgress(5, 'Fitting preprocessing (imputation, encoding, scaling)');
  const pre = fitPreprocessor(trainRows, featureCols, s.scale);
  if (pre.outputNames.length > 300) warnings.push(`Encoding produced ${pre.outputNames.length} columns. High-cardinality categoricals are capped at ${MAX_CATEGORIES} categories each.`);
  const XTrainFull = trainRows.map((r) => transformRow(pre, r));
  const XTestFull = testIdx.map((i) => transformRow(pre, usable[i].row));

  const scores = scoreFeatures(XTrainFull, yTrain, s.task, classes.length);
  pre.featureScores = pre.outputNames.map((name, i) => ({ name, score: scores[i] })).sort((a, b) => b.score - a.score);
  if (s.featureSelection && s.topK < pre.outputNames.length) {
    pre.selected = pre.outputNames.map((_, i) => i).sort((a, b) => scores[b] - scores[a]).slice(0, Math.max(1, s.topK)).sort((a, b) => a - b);
    pre.selectedNames = pre.selected.map((i) => pre.outputNames[i]);
  }
  const XTrain = XTrainFull.map((x) => applySelection(pre, x));
  const XTest = XTestFull.map((x) => applySelection(pre, x));

  const modelIds = s.models.filter((id) => MODEL_DEFS.some((m) => m.id === id && m.tasks.includes(s.task)));
  if (!modelIds.length) throw new Error('Select at least one model for this task.');

  const results: ModelResult[] = [];
  modelIds.forEach((id, mi) => {
    const def = MODEL_DEFS.find((m) => m.id === id)!;
    onProgress(10 + Math.round((mi / modelIds.length) * 55), `Training ${def.name}`);
    const t0 = Date.now();
    const modelRng = mulberry32(s.seed + mi * 7919);
    const artifact = trainOne(id, XTrain, yTrain, classes, s, modelRng);
    const trainMs = Date.now() - t0;

    const preds = XTest.map((x) => predictArtifact(artifact, x));
    let metrics: Record<string, number>;
    let confusion: number[][] | undefined;
    let roc: { fpr: number; tpr: number }[] | undefined;
    if (s.task === 'classification') {
      const probs = preds.map((p) => p.probs ?? classes.map((_, c) => (c === p.value ? 1 : 0)));
      const out = classificationMetrics(yTest, preds.map((p) => p.value), probs, classes);
      metrics = out.metrics; confusion = out.confusion; roc = out.roc;
    } else {
      metrics = regressionMetrics(yTest, preds.map((p) => p.value));
    }

    // k-fold cross-validation on the training split.
    let cvScore: number | null = null; let cvStd: number | null = null;
    if (s.folds >= 2) {
      onProgress(10 + Math.round(((mi + 0.5) / modelIds.length) * 55), `Cross-validating ${def.name} (${s.folds}-fold)`);
      const foldRng = mulberry32(s.seed + 104729);
      const idx = shuffle(XTrain.map((_, i) => i), foldRng);
      const foldScores: number[] = [];
      for (let f = 0; f < s.folds; f++) {
        const valSet = new Set(idx.filter((_, i) => i % s.folds === f));
        const trX = XTrain.filter((_, i) => !valSet.has(i));
        const trY = yTrain.filter((_, i) => !valSet.has(i));
        const vaX = XTrain.filter((_, i) => valSet.has(i));
        const vaY = yTrain.filter((_, i) => valSet.has(i));
        if (!vaX.length || !trX.length) continue;
        const foldModel = trainOne(id, trX, trY, classes, s, mulberry32(s.seed + f * 31 + mi));
        const fp = vaX.map((x) => predictArtifact(foldModel, x));
        foldScores.push(s.task === 'classification'
          ? classificationMetrics(vaY, fp.map((p) => p.value), undefined, classes).metrics.f1
          : regressionMetrics(vaY, fp.map((p) => p.value)).r2);
      }
      if (foldScores.length) { cvScore = mean(foldScores); cvStd = std(foldScores); }
    }

    // Permutation importance per ORIGINAL feature (grouped one-hot columns),
    // measured as primary-metric drop on the test set.
    onProgress(70 + Math.round((mi / modelIds.length) * 25), `Permutation importance - ${def.name}`);
    const baseScore = primaryScore(s.task, metrics);
    const permRng = mulberry32(s.seed + 555);
    const capN = Math.min(XTestFull.length, 800);
    const groups = new Map<string, number[]>();
    pre.outputSource.forEach((src, i) => {
      if (!pre.selected.includes(i)) return;
      if (!groups.has(src)) groups.set(src, []);
      groups.get(src)!.push(i);
    });
    const importance: { feature: string; drop: number }[] = [];
    for (const [feature, cols] of groups) {
      const shuffledFull = XTestFull.slice(0, capN).map((x) => [...x]);
      const perm = shuffle(shuffledFull.map((_, i) => i), permRng);
      for (let r = 0; r < capN; r++) for (const c of cols) shuffledFull[r][c] = XTestFull[perm[r]][c];
      const pp = shuffledFull.map((x) => predictArtifact(artifact, applySelection(pre, x)));
      const score = s.task === 'classification'
        ? classificationMetrics(yTest.slice(0, capN), pp.map((p) => p.value), undefined, classes).metrics.f1
        : regressionMetrics(yTest.slice(0, capN), pp.map((p) => p.value)).r2;
      importance.push({ feature, drop: baseScore - score });
    }
    importance.sort((a, b) => b.drop - a.drop);

    let coefficients: { feature: string; value: number }[] | undefined;
    if (artifact.kind === 'ridge') {
      coefficients = pre.selectedNames.map((name, j) => ({ feature: name, value: artifact.weights[j] })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    } else if (artifact.kind === 'logistic') {
      // Mean absolute weight across one-vs-rest heads, signed by first head.
      coefficients = pre.selectedNames.map((name, j) => ({
        feature: name,
        value: mean(artifact.weights.map((w) => w[j])),
      })).sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    }

    results.push({
      id, name: def.name, artifact, trainMs, metrics, cvScore, cvStd,
      confusion, classes: s.task === 'classification' ? classes : undefined, roc,
      testActual: s.task === 'classification' ? yTest.map((y) => classes[y]) : yTest,
      testPredicted: s.task === 'classification' ? preds.map((p) => classes[p.value]) : preds.map((p) => p.value),
      testProbs: s.task === 'classification' ? preds.map((p) => p.probs ?? []) : undefined,
      importance, coefficients,
    });
  });

  onProgress(100, 'Done');
  const best = [...results].sort((a, b) => primaryScore(s.task, b.metrics) - primaryScore(s.task, a.metrics))[0];
  return {
    task: s.task, target: s.target, preprocessor: pre, results,
    bestModelId: best.id,
    nTrain: trainIdx.length, nTest: testIdx.length, nUsed: capped.length,
    nDroppedTarget: dropped, warnings,
    classBalance: s.task === 'classification'
      ? classes.map((label) => ({ label, count: usable.filter((u) => u.yRaw === label).length }))
      : undefined,
  };
}
