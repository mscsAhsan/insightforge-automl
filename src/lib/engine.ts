// InsightForge ML engine.
// Correctness rules enforced here:
// - Preprocessing (imputation, encoding, scaling, TF-IDF vocabulary,
//   target encoding, feature selection, embedding PCA) is fit on training
//   rows only, and refit inside every cross-validation fold.
// - Oversampling / class weights apply inside training folds only.
// - Hyperparameter search is scored by cross-validation; the holdout test
//   set is touched once for final reporting.
// Models are implemented in TypeScript and run in a Web Worker. The
// gradient boosting model is a histogram-based GBDT written for this app
// (binned features, second-order leaf values, early stopping). It is not
// XGBoost/LightGBM: their WASM ports were spike-tested and work in Node,
// but ship a ~5.6 MB chunk with a CommonJS entry, which is heavy and
// risky inside a worker doing many HPO fits. This engine is serializable,
// fast to refit, and honestly labelled.

import {
  Cell, Table, Task, clamp, isMissing, mean, median, parseDate, parseNumber,
  profileTable, quantile, rng, shuffle, std,
} from './core';

export interface TrainConfig {
  target: string;
  task: Task;
  dropColumns: string[];
  models: string[];
  metric: string;
  validation: 'stratified' | 'group' | 'time' | 'random';
  groupColumn: string | null;
  timeColumn: string | null;
  folds: number;
  testPct: number;
  seed: number;
  trialBudget: number;
  featureEngineering: string[];
  imbalance: 'none' | 'class-weight' | 'oversample';
  hyperparameterRanges: Record<string, [number, number]>;
  embeddings: { column: string; vectors: number[][] } | null;
}

export interface FeatureSpec {
  column: string;
  kind: 'numeric' | 'categorical' | 'date' | 'text' | 'embedding';
  median: number;
  mode: string;
  categories: string[];
  targetMap: Record<string, number> | null;
  targetGlobal: number;
  vocab: string[];
  idf: number[];
  logTransform: boolean;
  binEdges: number[];
  pcaMean: number[];
  pcaComps: number[][];
}

export interface Preprocessor {
  columns: string[]; // input columns expected, in order
  target: string;
  task: Task;
  classes: string[];
  specs: FeatureSpec[];
  featureNames: string[];
  featureSource: string[];
  interactions: { a: number; b: number; op: 'mul' | 'div'; name: string }[];
  selected: number[];
  means: number[];
  stds: number[];
  featureEngineering: string[];
  embeddingColumn: string | null;
}

export type TreeNode =
  | { leaf: true; value: number; dist?: number[] }
  | { leaf: false; feature: number; threshold: number; left: TreeNode; right: TreeNode };

export type Artifact =
  | { kind: 'dummy'; task: Task; classes: string[]; value: number; dist: number[] }
  | { kind: 'logistic'; classes: string[]; weights: number[][]; bias: number[] }
  | { kind: 'ridge'; weights: number[]; bias: number }
  | { kind: 'knn'; task: Task; k: number; classes: string[]; trainX: number[][]; trainY: number[] }
  | { kind: 'tree'; task: Task; classes: string[]; root: TreeNode }
  | { kind: 'forest'; task: Task; classes: string[]; trees: TreeNode[] }
  | { kind: 'gnb'; classes: string[]; priors: number[]; means: number[][]; vars: number[][] }
  | { kind: 'gbdt'; task: Task; classes: string[]; init: number[]; lr: number; trees: TreeNode[][] };

export interface Trial { model: string; params: Record<string, number>; cvScore: number; cvStd: number }
export interface ModelResult {
  id: string; name: string; params: Record<string, number>;
  artifact: Artifact; trainMs: number;
  cvScore: number | null; cvStd: number | null;
  metrics: Record<string, number>;
  confusion?: number[][]; classes?: string[];
  roc?: { fpr: number; tpr: number }[];
  pr?: { recall: number; precision: number }[];
  testActual: (string | number)[]; testPredicted: (string | number)[];
  testProbs?: number[][];
  oofProbs?: number[][]; oofPred: (string | number)[];
  importance: { feature: string; drop: number }[];
}
export interface TrainOutput {
  task: Task; target: string; metric: string;
  preprocessor: Preprocessor;
  results: ModelResult[];
  trials: Trial[];
  bestModelId: string;
  stacking: { metrics: Record<string, number>; testProbs?: number[][]; testPredicted: (string | number)[]; weights: { model: string; weight: number }[]; oofScore: number } | null;
  calibration: { curve: { bin: number; predicted: number; observed: number; count: number }[]; brierBefore: number; brierAfter: number; logLossBefore: number; logLossAfter: number; platt: { a: number; b: number } } | null;
  thresholdCurve: { threshold: number; precision: number; recall: number; f1: number }[];
  pdp: { feature: string; points: { value: number; effect: number }[] }[];
  learningCurve: { fraction: number; trainScore: number; testScore: number }[];
  nTrain: number; nTest: number; nUsed: number; nDroppedTarget: number;
  classBalance: { label: string; count: number }[];
  warnings: string[];
  trainFeatureStats: { feature: string; mean: number; std: number; bins: number[]; binShares: number[]; categories: Record<string, number>; kind?: string }[];
}

export const MODEL_NAMES: Record<string, string> = {
  gbdt: 'Histogram Gradient Boosting',
  forest: 'Random Forest',
  logistic: 'Logistic Regression',
  ridge: 'Ridge Regression',
  knn: 'k-Nearest Neighbours',
  tree: 'Decision Tree',
  gnb: 'Gaussian Naive Bayes',
  dummy: 'Dummy Baseline',
};

// ---------------- target handling ----------------
export function encodeTarget(table: Table, config: TrainConfig): {
  rows: number[]; y: number[]; classes: string[]; dropped: number;
} {
  const ti = table.columns.indexOf(config.target);
  const rows: number[] = []; const raw: Cell[] = [];
  let dropped = 0;
  table.rows.forEach((r, i) => {
    if (isMissing(r[ti])) { dropped++; return; }
    rows.push(i); raw.push(r[ti]);
  });
  if (config.task === 'regression') {
    const y: number[] = []; const keep: number[] = [];
    raw.forEach((v, k) => {
      const n = parseNumber(v);
      if (n === null) dropped++;
      else { y.push(n); keep.push(rows[k]); }
    });
    return { rows: keep, y, classes: [], dropped };
  }
  const classes = [...new Set(raw.map((v) => String(v)))].sort();
  const idx = new Map(classes.map((c, i) => [c, i]));
  return { rows, y: raw.map((v) => idx.get(String(v)) ?? 0), classes, dropped };
}

// ---------------- preprocessing (fold-safe) ----------------
function tokenize(s: string): string[] {
  return s.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter((w) => w.length > 2);
}

export function fitPreprocessor(
  table: Table, trainRows: number[], yTrain: number[], config: TrainConfig, classes: string[],
): { pre: Preprocessor; Xtrain: number[][] } {
  const profiles = profileTable({ columns: table.columns, rows: trainRows.map((i) => table.rows[i]) });
  const drop = new Set([...config.dropColumns, config.target]);
  const fe = new Set(config.featureEngineering);
  const specs: FeatureSpec[] = [];
  const featureNames: string[] = [];
  const featureSource: string[] = [];
  const columns: string[] = [];

  for (const p of profiles) {
    if (drop.has(p.name)) continue;
    if (config.validation === 'group' && p.name === config.groupColumn) continue;
    const ci = p.index;
    const vals = trainRows.map((i) => table.rows[i][ci]);
    const spec: FeatureSpec = {
      column: p.name, kind: 'numeric', median: 0, mode: '', categories: [],
      targetMap: null, targetGlobal: mean(yTrain), vocab: [], idf: [],
      logTransform: false, binEdges: [], pcaMean: [], pcaComps: [],
    };
    if (config.embeddings && config.embeddings.column === p.name) {
      spec.kind = 'embedding';
      const vecs = trainRows.map((i) => config.embeddings!.vectors[i] ?? []);
      const dim = vecs[0]?.length ?? 0;
      spec.pcaMean = Array.from({ length: dim }, (_, d) => mean(vecs.map((v) => v[d] ?? 0)));
      spec.pcaComps = pcaComponents(vecs, spec.pcaMean, Math.min(8, dim));
      spec.pcaComps.forEach((_, k) => { featureNames.push(`${p.name}_emb${k + 1}`); featureSource.push(p.name); });
    } else if (p.kind === 'date' && fe.has('date-parts')) {
      spec.kind = 'date';
      ['year', 'month', 'day', 'weekday', 'month_sin', 'month_cos'].forEach((s) => {
        featureNames.push(`${p.name}_${s}`); featureSource.push(p.name);
      });
    } else if (p.kind === 'text' && fe.has('text-tfidf')) {
      spec.kind = 'text';
      const df = new Map<string, number>();
      for (const v of vals) for (const w of new Set(tokenize(String(v ?? '')))) df.set(w, (df.get(w) ?? 0) + 1);
      spec.vocab = [...df.entries()].sort((a, b) => b[1] - a[1]).slice(0, 40).map(([w]) => w);
      spec.idf = spec.vocab.map((w) => Math.log((1 + vals.length) / (1 + (df.get(w) ?? 0))) + 1);
      spec.vocab.forEach((w) => { featureNames.push(`${p.name}~${w}`); featureSource.push(p.name); });
      featureNames.push(`${p.name}_wordcount`); featureSource.push(p.name);
    } else if (p.kind === 'numeric') {
      spec.kind = 'numeric';
      const nums = vals.map((v) => parseNumber(v)).filter((n): n is number => n !== null);
      spec.median = median(nums);
      spec.logTransform = fe.has('log-transform') && Math.abs(p.skew ?? 0) > 1.5 && (p.min ?? 0) >= 0;
      featureNames.push(p.name); featureSource.push(p.name);
      if (fe.has('binning') && nums.length > 50) {
        const sorted = nums.slice().sort((a, b) => a - b);
        spec.binEdges = [0.2, 0.4, 0.6, 0.8].map((q) => quantile(sorted, q));
        featureNames.push(`${p.name}_bin`); featureSource.push(p.name);
      }
    } else {
      spec.kind = 'categorical';
      const counts = new Map<string, number>();
      for (const v of vals) if (!isMissing(v)) counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
      spec.mode = [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? '';
      spec.categories = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 16).map(([c]) => c);
      if (fe.has('target-encoding') && counts.size > 3) {
        // smoothed target means; train rows get out-of-fold values in transformTrain
        const sums = new Map<string, { s: number; n: number }>();
        vals.forEach((v, k) => {
          const key = isMissing(v) ? spec.mode : String(v);
          const e = sums.get(key) ?? { s: 0, n: 0 };
          e.s += yTrain[k]; e.n++; sums.set(key, e);
        });
        spec.targetMap = {};
        const m = 10;
        for (const [k, e] of sums) spec.targetMap[k] = (e.s + m * spec.targetGlobal) / (e.n + m);
        featureNames.push(`${p.name}_targetenc`); featureSource.push(p.name);
      } else {
        spec.categories.forEach((c) => { featureNames.push(`${p.name}=${c}`); featureSource.push(p.name); });
        if (counts.size > spec.categories.length) { featureNames.push(`${p.name}=__other__`); featureSource.push(p.name); }
      }
    }
    specs.push(spec);
    columns.push(p.name);
  }

  const pre: Preprocessor = {
    columns, target: config.target, task: config.task, classes, specs,
    featureNames, featureSource, interactions: [], selected: [],
    means: [], stds: [], featureEngineering: config.featureEngineering,
    embeddingColumn: config.embeddings?.column ?? null,
  };

  // base train matrix with out-of-fold target encoding
  let X = transformRows(pre, table, trainRows, config, yTrain);
  // interactions among top numeric base features
  if (fe.has('interactions')) {
    const numericIdx = featureNames.map((n, i) => ({ n, i })).filter(({ n }) => !n.includes('=') && !n.includes('~'));
    const scored = numericIdx.map(({ i }) => ({ i, s: Math.abs(corr(X.map((r) => r[i]), yTrain)) }))
      .sort((a, b) => b.s - a.s).slice(0, 5);
    for (let a = 0; a < scored.length; a++) for (let b = a + 1; b < scored.length; b++) {
      const ia = scored[a].i, ib = scored[b].i;
      pre.interactions.push({ a: ia, b: ib, op: 'mul', name: `${featureNames[ia]} x ${featureNames[ib]}` });
      pre.interactions.push({ a: ia, b: ib, op: 'div', name: `${featureNames[ia]} / ${featureNames[ib]}` });
    }
    X = addInteractions(pre, X);
    for (const inter of pre.interactions) { pre.featureNames.push(inter.name); pre.featureSource.push('interaction'); }
  }
  // feature selection by |correlation| with target, fit on train only, cap 120
  const scores = pre.featureNames.map((_, i) => Math.abs(corr(X.map((r) => r[i]), yTrain)));
  const cap = Math.min(120, pre.featureNames.length);
  pre.selected = scores.map((s, i) => ({ s, i })).sort((a, b) => b.s - a.s).slice(0, cap).map((x) => x.i).sort((a, b) => a - b);
  X = X.map((r) => pre.selected.map((i) => r[i]));
  // standardization stats from train
  pre.means = pre.selected.map((_, k) => mean(X.map((r) => r[k])));
  pre.stds = pre.selected.map((_, k) => std(X.map((r) => r[k])) || 1);
  X = X.map((r) => r.map((v, k) => (v - pre.means[k]) / pre.stds[k]));
  return { pre, Xtrain: X };
}

function addInteractions(pre: Preprocessor, X: number[][]): number[][] {
  if (!pre.interactions.length) return X;
  return X.map((r) => [...r, ...pre.interactions.map((it) =>
    it.op === 'mul' ? r[it.a] * r[it.b] : r[it.a] / (Math.abs(r[it.b]) < 1e-6 ? 1e-6 : r[it.b]))]);
}

function pcaComponents(vecs: number[][], center: number[], k: number): number[][] {
  const dim = center.length;
  if (!dim || !vecs.length) return [];
  const X = vecs.map((v) => v.map((x, d) => x - center[d]));
  const comps: number[][] = [];
  let residual = X.map((r) => r.slice());
  for (let c = 0; c < k; c++) {
    let v: number[] = Array.from({ length: dim }, (_, i) => (i === c % dim ? 1 : 0.01));
    for (let iter = 0; iter < 60; iter++) {
      const scores = residual.map((r) => dot(r, v));
      const nv = Array.from({ length: dim }, (_, d) => mean(residual.map((r, i) => r[d] * scores[i])));
      const norm = Math.sqrt(dot(nv, nv)) || 1;
      v = nv.map((x) => x / norm);
    }
    comps.push(v);
    residual = residual.map((r) => { const s = dot(r, v); return r.map((x, d) => x - s * v[d]); });
  }
  return comps;
}
function dot(a: number[], b: number[]): number { return a.reduce((s, x, i) => s + x * (b[i] ?? 0), 0); }
export function corr(a: number[], b: number[]): number {
  const ma = mean(a), mb = mean(b);
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < a.length; i++) { num += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
  return da && db ? num / Math.sqrt(da * db) : 0;
}

/** Transform rows. If yForOof is provided (training rows), target encoding
 *  uses out-of-fold means so a row never encodes its own label. */
export function transformRows(
  pre: Preprocessor, table: Table, rowIdx: number[], config: TrainConfig, yForOof?: number[],
): number[][] {
  const colIndex = new Map(table.columns.map((c, i) => [c, i]));
  // out-of-fold target encoding maps per spec
  const oofMaps = new Map<string, Map<string, number>>();
  if (yForOof) {
    const rand = rng(config.seed + 77);
    const foldOf = rowIdx.map(() => Math.floor(rand() * 5));
    for (const spec of pre.specs) {
      if (!spec.targetMap) continue;
      const ci = colIndex.get(spec.column) ?? -1;
      const perRow = new Map<string, number>();
      for (let f = 0; f < 5; f++) {
        const sums = new Map<string, { s: number; n: number }>();
        rowIdx.forEach((ri, k) => {
          if (foldOf[k] === f) return;
          const v = table.rows[ri][ci];
          const key = isMissing(v) ? spec.mode : String(v);
          const e = sums.get(key) ?? { s: 0, n: 0 };
          e.s += yForOof[k]; e.n++; sums.set(key, e);
        });
        rowIdx.forEach((ri, k) => {
          if (foldOf[k] !== f) return;
          const v = table.rows[ri][ci];
          const key = isMissing(v) ? spec.mode : String(v);
          const e = sums.get(key);
          const m = 10;
          perRow.set(String(k), e ? (e.s + m * spec.targetGlobal) / (e.n + m) : spec.targetGlobal);
        });
      }
      oofMaps.set(spec.column, perRow);
    }
  }
  return rowIdx.map((ri, k) => {
    const row = table.rows[ri];
    const out: number[] = [];
    for (const spec of pre.specs) {
      const ci = colIndex.get(spec.column) ?? -1;
      const v = ci >= 0 ? row[ci] : null;
      if (spec.kind === 'embedding') {
        const vec = config.embeddings?.vectors[ri] ?? [];
        for (const comp of spec.pcaComps)
          out.push(dot(comp, comp.map((_, d) => (vec[d] ?? 0) - (spec.pcaMean[d] ?? 0))));
      } else if (spec.kind === 'date') {
        const ms = parseDate(v);
        if (ms === null) out.push(0, 0, 0, 0, 0, 0);
        else {
          const d = new Date(ms);
          out.push(d.getUTCFullYear(), d.getUTCMonth() + 1, d.getUTCDate(), d.getUTCDay(),
            Math.sin((2 * Math.PI * d.getUTCMonth()) / 12), Math.cos((2 * Math.PI * d.getUTCMonth()) / 12));
        }
      } else if (spec.kind === 'text') {
        const toks = tokenize(String(v ?? ''));
        const counts = new Map<string, number>();
        for (const t of toks) counts.set(t, (counts.get(t) ?? 0) + 1);
        spec.vocab.forEach((w, wi) => out.push(((counts.get(w) ?? 0) / Math.max(1, toks.length)) * spec.idf[wi]));
        out.push(toks.length);
      } else if (spec.kind === 'numeric') {
        let n = parseNumber(v);
        if (n === null) n = spec.median;
        out.push(spec.logTransform ? Math.log1p(Math.max(0, n)) : n);
        if (spec.binEdges.length) out.push(spec.binEdges.filter((e) => n > e).length);
      } else {
        const key = isMissing(v) ? spec.mode : String(v);
        if (spec.targetMap) {
          const oof = oofMaps.get(spec.column)?.get(String(k));
          out.push(oof !== undefined ? oof : (spec.targetMap[key] ?? spec.targetGlobal));
        } else {
          let matched = false;
          for (const c of spec.categories) { const hit = key === c ? 1 : 0; if (hit) matched = true; out.push(hit); }
          const hasOther = pre.featureNames.includes(`${spec.column}=__other__`);
          if (hasOther) out.push(matched ? 0 : 1);
        }
      }
    }
    return out;
  });
}

export function transformForModel(pre: Preprocessor, table: Table, rowIdx: number[], config: TrainConfig): number[][] {
  let X = transformRows(pre, table, rowIdx, config);
  X = addInteractions(pre, X);
  return X.map((r) => pre.selected.map((i) => r[i]).map((v, k) => (v - pre.means[k]) / pre.stds[k]));
}
export function selectedFeatureNames(pre: Preprocessor): string[] {
  return pre.selected.map((i) => pre.featureNames[i]);
}

// ---------------- metrics ----------------
export function scoreMetric(metric: string, task: Task, yTrue: number[], yPred: number[], probs?: number[][], classes = 2): number {
  const m = classificationMetrics(yTrue, yPred, probs, classes);
  const r = regressionMetrics(yTrue, yPred);
  switch (metric) {
    case 'accuracy': return m.accuracy;
    case 'precision': return m.precision;
    case 'recall': return m.recall;
    case 'roc-auc': return m.rocAuc ?? m.f1;
    case 'rmse': return -r.rmse;
    case 'mae': return -r.mae;
    case 'r2': return r.r2;
    default: return task === 'classification' ? m.f1 : -r.rmse;
  }
}
export function classificationMetrics(yTrue: number[], yPred: number[], probs?: number[][], nClasses = 2) {
  const n = yTrue.length;
  const acc = n ? yTrue.filter((y, i) => y === yPred[i]).length / n : 0;
  let pSum = 0, rSum = 0, fSum = 0;
  for (let c = 0; c < nClasses; c++) {
    const tp = yTrue.filter((y, i) => y === c && yPred[i] === c).length;
    const fp = yTrue.filter((y, i) => y !== c && yPred[i] === c).length;
    const fn = yTrue.filter((y, i) => y === c && yPred[i] !== c).length;
    const p = tp + fp ? tp / (tp + fp) : 0;
    const r = tp + fn ? tp / (tp + fn) : 0;
    pSum += p; rSum += r; fSum += p + r ? (2 * p * r) / (p + r) : 0;
  }
  let rocAuc: number | null = null;
  if (probs && nClasses === 2) rocAuc = auc(yTrue, probs.map((p) => p[1] ?? 0));
  else if (probs && nClasses > 2) {
    const aucs: number[] = [];
    for (let c = 0; c < nClasses; c++) {
      const bin = yTrue.map((y) => (y === c ? 1 : 0));
      if (bin.includes(1) && bin.includes(0)) aucs.push(auc(bin, probs.map((p) => p[c] ?? 0)));
    }
    rocAuc = aucs.length ? mean(aucs) : null;
  }
  const out: Record<string, number> = {
    accuracy: acc, precision: pSum / nClasses, recall: rSum / nClasses, f1: fSum / nClasses,
  };
  if (rocAuc !== null) out['roc-auc'] = rocAuc;
  if (probs && nClasses === 2) {
    out.brier = mean(yTrue.map((y, i) => ((probs[i][1] ?? 0) - y) ** 2));
    out.logloss = -mean(yTrue.map((y, i) => {
      const p = clamp(probs[i][1] ?? 0, 1e-9, 1 - 1e-9);
      return y ? Math.log(p) : Math.log(1 - p);
    }));
  }
  return { ...out, accuracy: acc, precision: out.precision, recall: out.recall, f1: out.f1, rocAuc };
}
export function auc(yTrue: number[], scores: number[]): number {
  const pos = scores.filter((_, i) => yTrue[i] === 1);
  const neg = scores.filter((_, i) => yTrue[i] === 0);
  if (!pos.length || !neg.length) return 0.5;
  let wins = 0;
  const sortedNeg = neg.slice().sort((a, b) => a - b);
  for (const p of pos) {
    let lo = 0, hi = sortedNeg.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (sortedNeg[mid] < p) lo = mid + 1; else hi = mid; }
    wins += lo;
    let eq = 0;
    for (let i = lo; i < sortedNeg.length && sortedNeg[i] === p; i++) eq++;
    wins += eq / 2;
  }
  return wins / (pos.length * neg.length);
}
export function regressionMetrics(yTrue: number[], yPred: number[]) {
  const n = yTrue.length || 1;
  const mae = mean(yTrue.map((y, i) => Math.abs(y - yPred[i])));
  const rmse = Math.sqrt(mean(yTrue.map((y, i) => (y - yPred[i]) ** 2)));
  const my = mean(yTrue);
  const ssTot = yTrue.reduce((s, y) => s + (y - my) ** 2, 0);
  const ssRes = yTrue.reduce((s, y, i) => s + (y - yPred[i]) ** 2, 0);
  const mapeVals = yTrue.map((y, i) => (Math.abs(y) > 1e-9 ? Math.abs((y - yPred[i]) / y) : null)).filter((v): v is number => v !== null);
  return { mae, rmse, r2: ssTot ? 1 - ssRes / ssTot : 0, mape: mapeVals.length ? mean(mapeVals) : 0 };
}
function confusion(yTrue: number[], yPred: number[], nClasses: number): number[][] {
  const cm = Array.from({ length: nClasses }, () => Array(nClasses).fill(0));
  yTrue.forEach((y, i) => { cm[y][yPred[i]]++; });
  return cm;
}
function rocCurve(yTrue: number[], scores: number[]) {
  const thresholds = [...new Set(scores)].sort((a, b) => b - a);
  const P = yTrue.filter((y) => y === 1).length, N = yTrue.length - P;
  const pts = [{ fpr: 0, tpr: 0 }];
  for (const t of thresholds) {
    const tp = yTrue.filter((y, i) => y === 1 && scores[i] >= t).length;
    const fp = yTrue.filter((y, i) => y === 0 && scores[i] >= t).length;
    pts.push({ fpr: N ? fp / N : 0, tpr: P ? tp / P : 0 });
  }
  pts.push({ fpr: 1, tpr: 1 });
  return pts.filter((_, i) => i % Math.max(1, Math.floor(pts.length / 80)) === 0 || i === pts.length - 1);
}
function prCurve(yTrue: number[], scores: number[]) {
  const thresholds = [...new Set(scores)].sort((a, b) => b - a);
  const P = yTrue.filter((y) => y === 1).length;
  return thresholds.filter((_, i) => i % Math.max(1, Math.floor(thresholds.length / 80)) === 0).map((t) => {
    const tp = yTrue.filter((y, i) => y === 1 && scores[i] >= t).length;
    const fp = yTrue.filter((y, i) => y === 0 && scores[i] >= t).length;
    return { recall: P ? tp / P : 0, precision: tp + fp ? tp / (tp + fp) : 1 };
  });
}

// ---------------- models ----------------
type Params = Record<string, number>;
function sigmoid(z: number): number { return 1 / (1 + Math.exp(-clamp(z, -35, 35))); }

function trainLogistic(X: number[][], y: number[], classes: string[], p: Params, w: number[]): Artifact {
  const K = classes.length, D = X[0]?.length ?? 0;
  const iters = Math.round(p.iterations ?? 300), lr = p.learningRate ?? 0.1, l2 = p.alpha ?? 0.01;
  const weights: number[][] = [], bias: number[] = [];
  const wSum = w.reduce((s, x) => s + x, 0) || 1;
  for (let c = 0; c < K; c++) {
    const coef = Array(D).fill(0); let b = 0;
    for (let it = 0; it < iters; it++) {
      const grad = Array(D).fill(0); let gb = 0;
      for (let i = 0; i < X.length; i++) {
        const pred = sigmoid(dot(X[i], coef) + b);
        const err = (pred - (y[i] === c ? 1 : 0)) * w[i];
        for (let d = 0; d < D; d++) grad[d] += err * X[i][d];
        gb += err;
      }
      const step = lr / (1 + it * 0.01);
      for (let d = 0; d < D; d++) coef[d] -= step * (grad[d] / wSum + l2 * coef[d]);
      b -= step * (gb / wSum);
    }
    weights.push(coef); bias.push(b);
  }
  return { kind: 'logistic', classes, weights, bias };
}
function trainRidge(X: number[][], y: number[], p: Params, w: number[]): Artifact {
  const D = X[0]?.length ?? 0;
  const alpha = p.alpha ?? 1;
  // normal equations with intercept
  const A: number[][] = Array.from({ length: D + 1 }, () => Array(D + 1).fill(0));
  const bvec = Array(D + 1).fill(0);
  for (let i = 0; i < X.length; i++) {
    const row = [1, ...X[i]];
    for (let a = 0; a <= D; a++) {
      bvec[a] += w[i] * row[a] * y[i];
      for (let b = 0; b <= D; b++) A[a][b] += w[i] * row[a] * row[b];
    }
  }
  for (let a = 1; a <= D; a++) A[a][a] += alpha;
  const sol = solveLinear(A, bvec);
  return { kind: 'ridge', weights: sol.slice(1), bias: sol[0] };
}
function solveLinear(Ain: number[][], bin: number[]): number[] {
  const n = bin.length;
  const A = Ain.map((r, i) => [...r, bin[i]]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(A[r][col]) > Math.abs(A[piv][col])) piv = r;
    [A[col], A[piv]] = [A[piv], A[col]];
    const d = A[col][col] || 1e-12;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = A[r][col] / d;
      for (let c = col; c <= n; c++) A[r][c] -= f * A[col][c];
    }
  }
  return A.map((r, i) => r[n] / (A[i][i] || 1e-12));
}
function trainGnb(X: number[][], y: number[], classes: string[], w: number[]): Artifact {
  const K = classes.length, D = X[0]?.length ?? 0;
  const priors: number[] = [], means: number[][] = [], vars: number[][] = [];
  const totalW = w.reduce((s, x) => s + x, 0) || 1;
  for (let c = 0; c < K; c++) {
    const idx = X.map((_, i) => i).filter((i) => y[i] === c);
    const cw = idx.reduce((s, i) => s + w[i], 0);
    priors.push(cw / totalW);
    means.push(Array.from({ length: D }, (_, d) => idx.length ? idx.reduce((s, i) => s + w[i] * X[i][d], 0) / (cw || 1) : 0));
    vars.push(Array.from({ length: D }, (_, d) =>
      Math.max(1e-6, idx.length ? idx.reduce((s, i) => s + w[i] * (X[i][d] - means[c][d]) ** 2, 0) / (cw || 1) : 1)));
  }
  return { kind: 'gnb', classes, priors, means, vars };
}
// CART tree (classification impurity or regression variance), weighted.
// Split search uses 64-bin histograms per node instead of sorting, which
// keeps random forest HPO refits fast enough in a browser worker.
function binMatrix(X: number[][]): { binned: Uint8Array; thresholds: number[][]; D: number } {
  const n = X.length, D = X[0]?.length ?? 0, BINS = 64;
  const thresholds: number[][] = [];
  const binned = new Uint8Array(n * D);
  for (let d = 0; d < D; d++) {
    const sorted = X.map((r) => r[d]).sort((a, b) => a - b);
    const th: number[] = [];
    for (let b = 1; b < BINS; b++) {
      const v = quantile(sorted, b / BINS);
      if (!th.length || v > th[th.length - 1]) th.push(v);
    }
    thresholds.push(th);
    for (let i = 0; i < n; i++) {
      let lo = 0, hi = th.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (X[i][d] > th[mid]) lo = mid + 1; else hi = mid; }
      binned[i * D + d] = lo;
    }
  }
  return { binned, thresholds, D };
}
function buildTree(
  X: number[][], y: number[], idx: number[], task: Task, nClasses: number,
  maxDepth: number, minLeaf: number, featureFrac: number, rand: () => number, w: number[],
  preBinned?: { binned: Uint8Array; thresholds: number[][]; D: number }, depth = 0,
): TreeNode {
  const bm = preBinned ?? binMatrix(X);
  const { binned, thresholds, D } = bm;
  const wSum = idx.reduce((s, i) => s + w[i], 0) || 1;
  const classW = Array(nClasses).fill(0);
  let sumY = 0, sumY2 = 0;
  for (const i of idx) { if (task === 'classification') classW[y[i]] += w[i]; sumY += w[i] * y[i]; sumY2 += w[i] * y[i] * y[i]; }
  const impurityFrom = (ws: number, cw: number[], sy: number, sy2: number) => {
    if (ws <= 0) return 0;
    if (task === 'classification') return ws * (1 - cw.reduce((s, d) => s + (d / ws) ** 2, 0));
    return Math.max(0, sy2 - (sy * sy) / ws);
  };
  const leaf = (): TreeNode => {
    if (task === 'classification') {
      const dist = classW.map((d) => d / wSum);
      return { leaf: true, value: dist.indexOf(Math.max(...dist)), dist };
    }
    return { leaf: true, value: sumY / wSum };
  };
  if (depth >= maxDepth || idx.length <= minLeaf * 2) return leaf();
  if (task === 'classification' && Math.max(...classW) / wSum > 0.999) return leaf();
  const base = impurityFrom(wSum, classW, sumY, sumY2);
  const feats = shuffle(Array.from({ length: D }, (_, i) => i), rand)
    .slice(0, Math.max(1, Math.round(D * featureFrac)));
  let best: { f: number; bin: number; gain: number } | null = null;
  for (const f of feats) {
    const nb = thresholds[f].length + 1;
    const wHist = new Float64Array(nb), syHist = new Float64Array(nb), sy2Hist = new Float64Array(nb), cHist = new Float64Array(nb);
    const classHist = task === 'classification' ? Array.from({ length: nb }, () => new Float64Array(nClasses)) : null;
    for (const i of idx) {
      const b = binned[i * D + f];
      wHist[b] += w[i]; syHist[b] += w[i] * y[i]; sy2Hist[b] += w[i] * y[i] * y[i]; cHist[b]++;
      if (classHist) classHist[b][y[i]] += w[i];
    }
    let lw = 0, lsy = 0, lsy2 = 0, cl = 0;
    const leftClass = Array(nClasses).fill(0);
    for (let b = 0; b < nb - 1; b++) {
      lw += wHist[b]; lsy += syHist[b]; lsy2 += sy2Hist[b]; cl += cHist[b];
      if (classHist) for (let c = 0; c < nClasses; c++) leftClass[c] += classHist[b][c];
      const cr = idx.length - cl;
      if (cl < minLeaf || cr < minLeaf) continue;
      const rightClass = classW.map((c, k) => c - leftClass[k]);
      const gain = base - impurityFrom(lw, leftClass, lsy, lsy2)
        - impurityFrom(wSum - lw, rightClass, sumY - lsy, sumY2 - lsy2);
      if (!best || gain > best.gain) best = { f, bin: b, gain };
    }
  }
  if (!best || best.gain <= 1e-9) return leaf();
  const left: number[] = [], right: number[] = [];
  for (const i of idx) (binned[i * D + best.f] <= best.bin ? left : right).push(i);
  if (!left.length || !right.length) return leaf();
  return { leaf: false, feature: best.f, threshold: thresholds[best.f][best.bin],
    left: buildTree(X, y, left, task, nClasses, maxDepth, minLeaf, featureFrac, rand, w, bm, depth + 1),
    right: buildTree(X, y, right, task, nClasses, maxDepth, minLeaf, featureFrac, rand, w, bm, depth + 1) };
}
function treePredict(node: TreeNode, x: number[]): TreeNode {
  let n = node;
  while (!n.leaf) n = x[n.feature] <= n.threshold ? n.left : n.right;
  return n;
}

// Histogram gradient boosting with second-order leaf values + early stopping.
// Features are binned once per fit (64 quantile bins); split search uses
// per-node histograms, which keeps HPO refits fast enough in a worker.
function trainGbdt(X: number[][], y: number[], task: Task, classes: string[], p: Params, seed: number, w: number[]): Artifact {
  const rand = rng(seed);
  const rounds = Math.round(p.rounds ?? 260);
  const lr = p.learningRate ?? 0.06;
  const maxDepth = Math.round(p.maxDepth ?? 4);
  const minLeaf = Math.round(p.minLeaf ?? 20);
  const lambda = p.lambda ?? 1;
  const subsample = p.subsample ?? 0.85;
  const colsample = p.colsample ?? 0.85;
  const K = task === 'classification' ? classes.length : 1;
  const n = X.length;
  const D = X[0]?.length ?? 0;
  const BINS = 64;
  // bin thresholds per feature from all training rows
  const thresholds: number[][] = [];
  const binned = new Uint8Array(n * D);
  for (let d = 0; d < D; d++) {
    const sorted = X.map((r) => r[d]).sort((a, b) => a - b);
    const th: number[] = [];
    for (let b = 1; b < BINS; b++) {
      const v = quantile(sorted, b / BINS);
      if (!th.length || v > th[th.length - 1]) th.push(v);
    }
    thresholds.push(th);
    for (let i = 0; i < n; i++) {
      let lo = 0, hi = th.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (X[i][d] > th[mid]) lo = mid + 1; else hi = mid; }
      binned[i * D + d] = lo;
    }
  }
  const idxAll = shuffle(Array.from({ length: n }, (_, i) => i), rand);
  const useVal = n >= 300;
  const valIdx = useVal ? idxAll.slice(0, Math.floor(n * 0.15)) : [];
  const fitIdx = useVal ? idxAll.slice(Math.floor(n * 0.15)) : idxAll;

  const fit = (rows: number[], maxRounds: number, earlyStop: boolean) => {
    const init: number[] = [];
    const wSum = rows.reduce((s, i) => s + w[i], 0) || 1;
    for (let c = 0; c < K; c++) {
      if (task === 'regression') init.push(rows.reduce((s, i) => s + w[i] * y[i], 0) / wSum);
      else if (K === 2 && c === 1) {
        const pos = rows.reduce((s, i) => s + (y[i] === 1 ? w[i] : 0), 0);
        init.push(Math.log((pos + 0.5) / (wSum - pos + 0.5)));
      } else if (K > 2) {
        const pos = rows.reduce((s, i) => s + (y[i] === c ? w[i] : 0), 0);
        init.push(Math.log((pos + 0.5) / (wSum - pos + 0.5)));
      } else init.push(0);
    }
    const active = [...rows, ...valIdx];
    const scores = new Map<number, number[]>(active.map((i) => [i, init.slice()]));
    const trees: TreeNode[][] = Array.from({ length: K }, () => []);
    let bestRound = maxRounds, bestLoss = Infinity, stale = 0;
    const loss = (ids: number[]) => {
      let s = 0, ws = 0;
      for (const i of ids) {
        const sc = scores.get(i)!;
        if (task === 'regression') s += w[i] * (sc[0] - y[i]) ** 2;
        else if (K === 2) { const pr = sigmoid(sc[1]); s += w[i] * -(y[i] ? Math.log(clamp(pr, 1e-9, 1)) : Math.log(clamp(1 - pr, 1e-9, 1))); }
        else {
          const mx = Math.max(...sc);
          const exps = sc.map((v) => Math.exp(v - mx));
          s += w[i] * -Math.log(clamp(exps[y[i]] / exps.reduce((a, b) => a + b, 0), 1e-9, 1));
        }
        ws += w[i];
      }
      return s / (ws || 1);
    };
    const grad = new Float64Array(n), hess = new Float64Array(n);
    for (let round = 0; round < maxRounds; round++) {
      const sampleRows = rows.filter(() => rand() < subsample);
      const useRows = sampleRows.length > 50 ? sampleRows : rows;
      for (let c = 0; c < K; c++) {
        if (task === 'classification' && K === 2 && c === 0) continue;
        for (const i of useRows) {
          const sc = scores.get(i)!;
          let g: number, h: number;
          if (task === 'regression') { g = sc[0] - y[i]; h = 1; }
          else if (K === 2) { const pr = sigmoid(sc[1]); g = pr - y[i]; h = Math.max(1e-4, pr * (1 - pr)); }
          else {
            const mx = Math.max(...sc);
            const exps = sc.map((v) => Math.exp(v - mx));
            const pr = exps[c] / exps.reduce((a, b) => a + b, 0);
            g = pr - (y[i] === c ? 1 : 0); h = Math.max(1e-4, pr * (1 - pr));
          }
          grad[i] = g * w[i]; hess[i] = h * w[i];
        }
        const tree = buildGbdtTree(binned, D, thresholds, useRows, grad, hess, maxDepth, minLeaf, lambda, colsample, rand);
        trees[c].push(tree);
        for (const i of active) {
          const leaf = treePredict(tree, X[i]);
          if (leaf.leaf) scores.get(i)![c] += lr * leaf.value;
        }
      }
      if (earlyStop && valIdx.length) {
        const l = loss(valIdx);
        if (l < bestLoss - 1e-5) { bestLoss = l; bestRound = round + 1; stale = 0; }
        else if (++stale >= 25) break;
      }
    }
    return { init, trees, roundsUsed: earlyStop ? bestRound : maxRounds };
  };
  let result = fit(fitIdx, rounds, useVal);
  if (useVal) result = fit(idxAll, Math.max(20, result.roundsUsed), false);
  return { kind: 'gbdt', task, classes, init: result.init, lr, trees: result.trees };
}

function buildGbdtTree(
  binned: Uint8Array, D: number, thresholds: number[][], rows: number[],
  grad: Float64Array, hess: Float64Array,
  maxDepth: number, minLeaf: number, lambda: number, colsample: number,
  rand: () => number, depth = 0,
): TreeNode {
  let G = 0, H = 0;
  for (const i of rows) { G += grad[i]; H += hess[i]; }
  const leafVal = -G / (H + lambda);
  if (depth >= maxDepth || rows.length <= minLeaf * 2) return { leaf: true, value: leafVal };
  const feats = shuffle(Array.from({ length: D }, (_, i) => i), rand)
    .slice(0, Math.max(1, Math.round(D * colsample)));
  const parentScore = (G * G) / (H + lambda);
  let best: { f: number; bin: number; gain: number } | null = null;
  for (const f of feats) {
    const nb = thresholds[f].length + 1;
    const gHist = new Float64Array(nb), hHist = new Float64Array(nb), cHist = new Float64Array(nb);
    for (const i of rows) {
      const b = binned[i * D + f];
      gHist[b] += grad[i]; hHist[b] += hess[i]; cHist[b]++;
    }
    let gl = 0, hl = 0, cl = 0;
    for (let b = 0; b < nb - 1; b++) {
      gl += gHist[b]; hl += hHist[b]; cl += cHist[b];
      const cr = rows.length - cl;
      if (cl < minLeaf || cr < minLeaf) continue;
      const gr = G - gl, hr = H - hl;
      const gain = (gl * gl) / (hl + lambda) + (gr * gr) / (hr + lambda) - parentScore;
      if (!best || gain > best.gain) best = { f, bin: b, gain };
    }
  }
  if (!best || best.gain <= 1e-7) return { leaf: true, value: leafVal };
  const threshold = thresholds[best.f][best.bin];
  const left: number[] = [], right: number[] = [];
  for (const i of rows) (binned[i * D + best.f] <= best.bin ? left : right).push(i);
  if (!left.length || !right.length) return { leaf: true, value: leafVal };
  return { leaf: false, feature: best.f, threshold,
    left: buildGbdtTree(binned, D, thresholds, left, grad, hess, maxDepth, minLeaf, lambda, colsample, rand, depth + 1),
    right: buildGbdtTree(binned, D, thresholds, right, grad, hess, maxDepth, minLeaf, lambda, colsample, rand, depth + 1) };
}

export function trainModel(id: string, X: number[][], y: number[], task: Task, classes: string[],
  p: Params, seed: number, w: number[]): Artifact {
  const rand = rng(seed);
  switch (id) {
    case 'dummy': {
      if (task === 'classification') {
        const dist = classes.map((_, c) => y.filter((v) => v === c).length / Math.max(1, y.length));
        return { kind: 'dummy', task, classes, value: dist.indexOf(Math.max(...dist)), dist };
      }
      return { kind: 'dummy', task, classes, value: mean(y), dist: [] };
    }
    case 'logistic': return trainLogistic(X, y, classes, p, w);
    case 'ridge': return trainRidge(X, y, p, w);
    case 'gnb': return trainGnb(X, y, classes, w);
    case 'knn': {
      const cap = 2500;
      const idx = X.length > cap ? shuffle(X.map((_, i) => i), rand).slice(0, cap) : X.map((_, i) => i);
      return { kind: 'knn', task, k: Math.round(p.neighbors ?? 9), classes,
        trainX: idx.map((i) => X[i]), trainY: idx.map((i) => y[i]) };
    }
    case 'tree': {
      const root = buildTree(X, y, X.map((_, i) => i), task, classes.length,
        Math.round(p.maxDepth ?? 6), Math.round(p.minLeaf ?? 5), 1, rand, w);
      return { kind: 'tree', task, classes, root };
    }
    case 'forest': {
      const trees: TreeNode[] = [];
      const bm = binMatrix(X);
      const nTrees = Math.round(p.trees ?? 80);
      for (let t = 0; t < nTrees; t++) {
        const idx = Array.from({ length: X.length }, () => Math.floor(rand() * X.length));
        trees.push(buildTree(X, y, idx, task, classes.length,
          Math.round(p.maxDepth ?? 10), Math.round(p.minLeaf ?? 2), p.featureFrac ?? 0.6, rand, w, bm));
      }
      return { kind: 'forest', task, classes, trees };
    }
    case 'gbdt': return trainGbdt(X, y, task, classes, p, seed, w);
    default: throw new Error(`Unknown model ${id}`);
  }
}

export function predictArtifact(art: Artifact, X: number[][]): { pred: number[]; probs?: number[][] } {
  switch (art.kind) {
    case 'dummy': {
      const pred = X.map(() => art.value);
      return art.task === 'classification' ? { pred, probs: X.map(() => art.dist.slice()) } : { pred };
    }
    case 'logistic': {
      const probs = X.map((x) => {
        const raw = art.weights.map((coef, c) => sigmoid(dot(x, coef) + art.bias[c]));
        const s = raw.reduce((a, b) => a + b, 0) || 1;
        return raw.map((v) => v / s);
      });
      return { pred: probs.map((p) => p.indexOf(Math.max(...p))), probs };
    }
    case 'ridge': return { pred: X.map((x) => dot(x, art.weights) + art.bias) };
    case 'gnb': {
      const probs = X.map((x) => {
        const logp = art.classes.map((_, c) => {
          let s = Math.log(Math.max(1e-12, art.priors[c]));
          for (let d = 0; d < x.length; d++)
            s += -0.5 * (Math.log(2 * Math.PI * art.vars[c][d]) + ((x[d] - art.means[c][d]) ** 2) / art.vars[c][d]);
          return s;
        });
        const mx = Math.max(...logp);
        const exps = logp.map((v) => Math.exp(v - mx));
        const s = exps.reduce((a, b) => a + b, 0) || 1;
        return exps.map((v) => v / s);
      });
      return { pred: probs.map((p) => p.indexOf(Math.max(...p))), probs };
    }
    case 'knn': {
      const pred: number[] = []; const probs: number[][] = [];
      for (const x of X) {
        const dists = art.trainX.map((tx, i) => ({ d: tx.reduce((s, v, d) => s + (v - x[d]) ** 2, 0), y: art.trainY[i] }))
          .sort((a, b) => a.d - b.d).slice(0, art.k);
        if (art.task === 'classification') {
          const dist = Array(art.classes.length).fill(0);
          dists.forEach((n) => { dist[n.y] += 1 / (Math.sqrt(n.d) + 0.05); });
          const s = dist.reduce((a, b) => a + b, 0) || 1;
          const pr = dist.map((v) => v / s);
          probs.push(pr); pred.push(pr.indexOf(Math.max(...pr)));
        } else pred.push(mean(dists.map((n) => n.y)));
      }
      return art.task === 'classification' ? { pred, probs } : { pred };
    }
    case 'tree': {
      const leaves = X.map((x) => treePredict(art.root, x));
      if (art.task === 'classification')
        return { pred: leaves.map((l) => (l.leaf ? l.value : 0)), probs: leaves.map((l) => (l.leaf && l.dist ? l.dist : [])) };
      return { pred: leaves.map((l) => (l.leaf ? l.value : 0)) };
    }
    case 'forest': {
      if (art.task === 'classification') {
        const probs = X.map((x) => {
          const dist = Array(art.classes.length).fill(0);
          for (const t of art.trees) {
            const leaf = treePredict(t, x);
            if (leaf.leaf && leaf.dist) leaf.dist.forEach((v, c) => { dist[c] += v; });
          }
          const s = dist.reduce((a, b) => a + b, 0) || 1;
          return dist.map((v) => v / s);
        });
        return { pred: probs.map((p) => p.indexOf(Math.max(...p))), probs };
      }
      return { pred: X.map((x) => mean(art.trees.map((t) => { const l = treePredict(t, x); return l.leaf ? l.value : 0; }))) };
    }
    case 'gbdt': {
      const K = art.task === 'classification' ? art.classes.length : 1;
      const scores = X.map(() => art.init.slice());
      for (let c = 0; c < K; c++) {
        for (const tree of art.trees[c] ?? []) {
          X.forEach((x, i) => {
            const leaf = treePredict(tree, x);
            if (leaf.leaf) scores[i][c] += art.lr * leaf.value;
          });
        }
      }
      if (art.task === 'regression') return { pred: scores.map((s) => s[0]) };
      if (K === 2) {
        const probs = scores.map((s) => { const p = sigmoid(s[1]); return [1 - p, p]; });
        return { pred: probs.map((p) => (p[1] >= 0.5 ? 1 : 0)), probs };
      }
      const probs = scores.map((s) => {
        const mx = Math.max(...s);
        const exps = s.map((v) => Math.exp(v - mx));
        const sum = exps.reduce((a, b) => a + b, 0) || 1;
        return exps.map((v) => v / sum);
      });
      return { pred: probs.map((p) => p.indexOf(Math.max(...p))), probs };
    }
  }
}

// ---------------- validation splits ----------------
export function makeFolds(
  table: Table, rows: number[], y: number[], config: TrainConfig, k: number,
): number[][] {
  const rand = rng(config.seed + 31);
  const folds: number[][] = Array.from({ length: k }, () => []);
  if (config.validation === 'time' && config.timeColumn) {
    const ci = table.columns.indexOf(config.timeColumn);
    const sorted = rows.map((r, i) => ({ r, i, t: parseDate(table.rows[r][ci]) ?? 0 })).sort((a, b) => a.t - b.t);
    // expanding window: fold f validates on block f+1
    const block = Math.floor(sorted.length / (k + 1));
    for (let f = 0; f < k; f++)
      folds[f] = sorted.slice(block * (f + 1), f === k - 1 ? sorted.length : block * (f + 2)).map((x) => x.i);
    return folds;
  }
  if (config.validation === 'group' && config.groupColumn) {
    const ci = table.columns.indexOf(config.groupColumn);
    const groups = new Map<string, number[]>();
    rows.forEach((r, i) => {
      const g = String(table.rows[r][ci] ?? '');
      groups.set(g, [...(groups.get(g) ?? []), i]);
    });
    const shuffled = shuffle([...groups.values()], rand).sort((a, b) => b.length - a.length);
    shuffled.forEach((g) => {
      const target = folds.reduce((best, f, i) => (f.length < folds[best].length ? i : best), 0);
      folds[target].push(...g);
    });
    return folds;
  }
  if (config.validation === 'stratified' && config.task === 'classification') {
    const byClass = new Map<number, number[]>();
    y.forEach((v, i) => byClass.set(v, [...(byClass.get(v) ?? []), i]));
    for (const ids of byClass.values())
      shuffle(ids, rand).forEach((id, i) => folds[i % k].push(id));
    return folds;
  }
  shuffle(rows.map((_, i) => i), rand).forEach((id, i) => folds[i % k].push(id));
  return folds;
}

function splitHoldout(table: Table, rows: number[], y: number[], config: TrainConfig): { train: number[]; test: number[] } {
  // returns positions into rows/y arrays
  const n = rows.length;
  const testN = clamp(Math.round((n * config.testPct) / 100), 10, Math.floor(n * 0.5));
  if (config.validation === 'time' && config.timeColumn) {
    const ci = table.columns.indexOf(config.timeColumn);
    const sorted = rows.map((r, i) => ({ i, t: parseDate(table.rows[r][ci]) ?? 0 })).sort((a, b) => a.t - b.t);
    return { train: sorted.slice(0, n - testN).map((x) => x.i), test: sorted.slice(n - testN).map((x) => x.i) };
  }
  const folds = makeFolds(table, rows, y, config, Math.max(2, Math.round(100 / config.testPct)));
  const test = folds[0].slice(0, Math.max(testN, folds[0].length));
  const testSet = new Set(test);
  return { train: rows.map((_, i) => i).filter((i) => !testSet.has(i)), test };
}

function classWeights(y: number[], task: Task, imbalance: TrainConfig['imbalance']): number[] {
  if (task !== 'classification' || imbalance !== 'class-weight') return y.map(() => 1);
  const counts = new Map<number, number>();
  y.forEach((v) => counts.set(v, (counts.get(v) ?? 0) + 1));
  return y.map((v) => y.length / (counts.size * (counts.get(v) ?? 1)));
}
function oversampleIdx(y: number[], task: Task, imbalance: TrainConfig['imbalance'], seed: number): number[] {
  const base = y.map((_, i) => i);
  if (task !== 'classification' || imbalance !== 'oversample') return base;
  const rand = rng(seed);
  const byClass = new Map<number, number[]>();
  y.forEach((v, i) => byClass.set(v, [...(byClass.get(v) ?? []), i]));
  const maxN = Math.max(...[...byClass.values()].map((a) => a.length));
  const out = base.slice();
  for (const ids of byClass.values())
    while (ids.length && out.filter((i) => y[i] === y[ids[0]]).length < maxN)
      out.push(ids[Math.floor(rand() * ids.length)]);
  return shuffle(out, rand);
}

const DEFAULT_PARAMS: Record<string, Params> = {
  gbdt: { rounds: 260, learningRate: 0.06, maxDepth: 4, minLeaf: 20, lambda: 1, subsample: 0.85, colsample: 0.85 },
  forest: { trees: 80, maxDepth: 12, minLeaf: 2, featureFrac: 0.6 },
  logistic: { iterations: 260, learningRate: 0.15, alpha: 0.01 },
  ridge: { alpha: 1 },
  knn: { neighbors: 9 },
  tree: { maxDepth: 7, minLeaf: 5 },
  gnb: {},
  dummy: {},
};
function sampleParams(model: string, ranges: Record<string, [number, number]>, rand: () => number, first: boolean): Params {
  const base = { ...(DEFAULT_PARAMS[model] ?? {}) };
  if (first) return base;
  const pick = (key: string, lo: number, hi: number, log = false, round = false) => {
    const r = ranges[key];
    const a = r ? r[0] : lo, b = r ? r[1] : hi;
    let v = log ? Math.exp(Math.log(a) + rand() * (Math.log(b) - Math.log(a))) : a + rand() * (b - a);
    if (round) v = Math.round(v);
    base[key] = v;
  };
  if (model === 'gbdt') {
    pick('rounds', 120, 500, false, true); pick('learningRate', 0.02, 0.15, true);
    pick('maxDepth', 3, 7, false, true); pick('minLeaf', 5, 50, false, true);
    pick('lambda', 0.1, 10, true); pick('subsample', 0.6, 1); pick('colsample', 0.5, 1);
  } else if (model === 'forest') {
    pick('trees', 40, 140, false, true); pick('maxDepth', 6, 18, false, true);
    pick('minLeaf', 1, 10, false, true); pick('featureFrac', 0.3, 0.9);
  } else if (model === 'logistic') {
    pick('alpha', 0.0001, 1, true); pick('learningRate', 0.05, 0.4, true); pick('iterations', 200, 600, false, true);
  } else if (model === 'ridge') pick('alpha', 0.01, 100, true);
  else if (model === 'knn') pick('neighbors', 3, 31, false, true);
  else if (model === 'tree') { pick('maxDepth', 3, 14, false, true); pick('minLeaf', 2, 30, false, true); }
  return base;
}

export interface ProgressFn { (msg: string, frac: number): void }

export function trainAll(table: Table, config: TrainConfig, onProgress: ProgressFn, isCancelled: () => boolean): TrainOutput {
  const warnings: string[] = [];
  const { rows, y, classes, dropped } = encodeTarget(table, config);
  if (rows.length < 40) throw new Error(`Only ${rows.length} usable rows with a target value. At least 40 are needed to train and validate honestly.`);
  if (config.task === 'classification' && classes.length < 2) throw new Error('Target has fewer than 2 classes after removing missing values.');
  if (config.task === 'classification' && classes.length > 30) throw new Error(`Target has ${classes.length} classes. That looks like an ID or free text, not a classification target.`);
  const cap = 30000;
  let useRows = rows, useY = y;
  if (rows.length > cap) {
    const rand = rng(config.seed);
    const idx = shuffle(rows.map((_, i) => i), rand).slice(0, cap).sort((a, b) => a - b);
    useRows = idx.map((i) => rows[i]); useY = idx.map((i) => y[i]);
    warnings.push(`Training capped at ${cap.toLocaleString()} rows (seeded sample) to keep browser training responsive.`);
  }
  const { train: trainPos, test: testPos } = splitHoldout(table, useRows, useY, config);
  const trainRows = trainPos.map((i) => useRows[i]);
  const yTrain = trainPos.map((i) => useY[i]);
  const testRows = testPos.map((i) => useRows[i]);
  const yTest = testPos.map((i) => useY[i]);

  // fold datasets: preprocessing refit per fold, matrices cached for HPO
  const k = clamp(config.folds, 2, 10);
  const foldPos = makeFolds(table, trainRows, yTrain, config, k);
  onProgress('Preparing cross-validation folds (preprocessing fit inside each fold)', 0.05);
  const foldData = foldPos.map((valPos) => {
    const valSet = new Set(valPos);
    const trPos = trainRows.map((_, i) => i).filter((i) => !valSet.has(i));
    const trRows = trPos.map((i) => trainRows[i]);
    const yTr = trPos.map((i) => yTrain[i]);
    const { pre, Xtrain } = fitPreprocessor(table, trRows, yTr, config, classes);
    const valRows = valPos.map((i) => trainRows[i]);
    return {
      trPos, valPos, yTr, yVal: valPos.map((i) => yTrain[i]),
      Xtr: Xtrain, Xval: transformForModel(pre, table, valRows, config),
    };
  });
  const { pre: fullPre, Xtrain: Xfull } = fitPreprocessor(table, trainRows, yTrain, config, classes);
  const Xtest = transformForModel(fullPre, table, testRows, config);
  const featureNames = selectedFeatureNames(fullPre);

  const models = config.models.filter((m) => MODEL_NAMES[m]);
  if (!models.length) throw new Error('No models selected.');
  const budget = clamp(config.trialBudget, models.length, 120);
  const rand = rng(config.seed + 101);
  const trials: Trial[] = [];
  const bestByModel = new Map<string, { params: Params; cvScore: number; cvStd: number; oofProbs?: number[][]; oofPred: number[] }>();

  const evalConfig = (model: string, params: Params, seedOff: number, foldsToUse = foldData) => {
    const foldScores: number[] = [];
    const oofPred = Array(yTrain.length).fill(0);
    const oofProbs: number[][] = Array.from({ length: yTrain.length }, () => Array(Math.max(2, classes.length)).fill(0));
    foldsToUse.forEach((fd, fi) => {
      const over = oversampleIdx(fd.yTr, config.task, config.imbalance, config.seed + fi);
      const Xtr = over.map((i) => fd.Xtr[i]);
      const yTr = over.map((i) => fd.yTr[i]);
      const w = classWeights(yTr, config.task, config.imbalance);
      const art = trainModel(model, Xtr, yTr, config.task, classes, params, config.seed + seedOff + fi * 13, w);
      const { pred, probs } = predictArtifact(art, fd.Xval);
      foldScores.push(scoreMetric(config.metric, config.task, fd.yVal, pred, probs, classes.length));
      fd.valPos.forEach((pos, j) => {
        oofPred[pos] = pred[j];
        if (probs) oofProbs[pos] = probs[j];
      });
    });
    return { cvScore: mean(foldScores), cvStd: std(foldScores), oofPred, oofProbs };
  };

  let trialCount = 0;
  const perModel = Math.max(1, Math.floor(budget / models.length));
  for (const model of models) {
    const tries = model === 'dummy' || model === 'gnb' ? 1 : perModel;
    for (let t = 0; t < tries; t++) {
      if (isCancelled()) throw new Error('Training cancelled.');
      const params = sampleParams(model, config.hyperparameterRanges, rand, t === 0);
      const res = evalConfig(model, params, trialCount * 7, foldData.slice(0, Math.min(3, foldData.length)));
      trials.push({ model, params, cvScore: res.cvScore, cvStd: res.cvStd });
      const prev = bestByModel.get(model);
      if (!prev || res.cvScore > prev.cvScore) bestByModel.set(model, { params, ...res });
      trialCount++;
      onProgress(`Hyperparameter search: ${MODEL_NAMES[model]} trial ${t + 1}/${tries}`, 0.1 + 0.55 * (trialCount / Math.max(1, budget)));
    }
  }
  // Re-score each family's best config on all folds for honest reporting + OOF
  for (const model of models) {
    const best = bestByModel.get(model);
    if (best) bestByModel.set(model, { params: best.params, ...evalConfig(model, best.params, 31337) });
  }
  trials.sort((a, b) => b.cvScore - a.cvScore);

  // final fit per model on full train, evaluate holdout once
  const results: ModelResult[] = [];
  models.forEach((model, mi) => {
    if (isCancelled()) throw new Error('Training cancelled.');
    const best = bestByModel.get(model)!;
    const t0 = Date.now();
    const over = oversampleIdx(yTrain, config.task, config.imbalance, config.seed + 999);
    const Xtr = over.map((i) => Xfull[i]);
    const yTr = over.map((i) => yTrain[i]);
    const w = classWeights(yTr, config.task, config.imbalance);
    const artifact = trainModel(model, Xtr, yTr, config.task, classes, best.params, config.seed + 500 + mi, w);
    const { pred, probs } = predictArtifact(artifact, Xtest);
    const metrics = config.task === 'classification'
      ? classificationMetrics(yTest, pred, probs, classes.length)
      : regressionMetrics(yTest, pred);
    // permutation importance grouped by source column, on test set
    const baseScore = scoreMetric(config.metric, config.task, yTest, pred, probs, classes.length);
    const importance = permutationImportance(artifact, Xtest, yTest, config, classes.length, featureNames, fullPre, baseScore);
    results.push({
      id: model, name: MODEL_NAMES[model], params: best.params, artifact,
      trainMs: Date.now() - t0, cvScore: best.cvScore, cvStd: best.cvStd,
      metrics: metrics as Record<string, number>,
      confusion: config.task === 'classification' ? confusion(yTest, pred, classes.length) : undefined,
      classes: config.task === 'classification' ? classes : undefined,
      roc: config.task === 'classification' && classes.length === 2 && probs ? rocCurve(yTest, probs.map((p) => p[1])) : undefined,
      pr: config.task === 'classification' && classes.length === 2 && probs ? prCurve(yTest, probs.map((p) => p[1])) : undefined,
      testActual: config.task === 'classification' ? yTest.map((v) => classes[v]) : yTest,
      testPredicted: config.task === 'classification' ? pred.map((v) => classes[v]) : pred,
      testProbs: probs,
      oofProbs: config.task === 'classification' ? best.oofProbs : undefined,
      oofPred: config.task === 'classification' ? best.oofPred.map((v) => classes[v]) : best.oofPred,
      importance,
    });
    onProgress(`Final fit: ${MODEL_NAMES[model]}`, 0.7 + 0.15 * ((mi + 1) / models.length));
  });
  results.sort((a, b) => (b.cvScore ?? -Infinity) - (a.cvScore ?? -Infinity));
  const bestResult = results[0];

  // stacking on out-of-fold predictions of top models
  let stacking: TrainOutput['stacking'] = null;
  const stackCandidates = results.filter((r) => r.id !== 'dummy').slice(0, 4);
  if (stackCandidates.length >= 2) {
    try {
      stacking = buildStacking(stackCandidates, yTrain, yTest, config, classes);
    } catch (e) {
      warnings.push(`Stacking skipped: ${(e as Error).message}`);
    }
  }
  // calibration (binary) via Platt scaling fit on OOF, applied to test
  let calibration: TrainOutput['calibration'] = null;
  let thresholdCurve: TrainOutput['thresholdCurve'] = [];
  if (config.task === 'classification' && classes.length === 2 && bestResult.oofProbs && bestResult.testProbs) {
    calibration = calibrate(bestResult.oofProbs.map((p) => p[1]), yTrain, bestResult.testProbs.map((p) => p[1]), yTest);
    thresholdCurve = Array.from({ length: 19 }, (_, i) => (i + 1) / 20).map((t) => {
      const pred = bestResult.testProbs!.map((p) => (p[1] >= t ? 1 : 0));
      const m = classificationMetrics(yTest, pred, undefined, 2);
      const tp = yTest.filter((y, i) => y === 1 && pred[i] === 1).length;
      const fp = yTest.filter((y, i) => y === 0 && pred[i] === 1).length;
      const fn = yTest.filter((y, i) => y === 1 && pred[i] === 0).length;
      return { threshold: t, precision: tp + fp ? tp / (tp + fp) : 0, recall: tp + fn ? tp / (tp + fn) : 0, f1: m.f1 };
    });
  }
  // partial dependence for top features of best model
  const pdp = partialDependence(bestResult, Xtest, featureNames, config);
  // learning curve for best model
  const learningCurve = [0.25, 0.5, 0.75, 1].map((frac) => {
    const nSub = Math.max(40, Math.floor(yTrain.length * frac));
    const idx = shuffle(yTrain.map((_, i) => i), rng(config.seed + 7)).slice(0, nSub);
    const art = trainModel(bestResult.id, idx.map((i) => Xfull[i]), idx.map((i) => yTrain[i]),
      config.task, classes, bestResult.params, config.seed + 42, classWeights(idx.map((i) => yTrain[i]), config.task, config.imbalance));
    const tr = predictArtifact(art, idx.map((i) => Xfull[i]));
    const te = predictArtifact(art, Xtest);
    return { fraction: frac,
      trainScore: scoreMetric(config.metric, config.task, idx.map((i) => yTrain[i]), tr.pred, tr.probs, classes.length),
      testScore: scoreMetric(config.metric, config.task, yTest, te.pred, te.probs, classes.length) };
  });
  onProgress('Done', 1);
  const classBalance = config.task === 'classification'
    ? classes.map((label, c) => ({ label, count: useY.filter((v) => v === c).length })) : [];
  return {
    task: config.task, target: config.target, metric: config.metric,
    preprocessor: fullPre, results, trials, bestModelId: bestResult.id,
    stacking, calibration, thresholdCurve, pdp, learningCurve,
    nTrain: yTrain.length, nTest: yTest.length, nUsed: useRows.length, nDroppedTarget: dropped,
    classBalance, warnings,
    trainFeatureStats: featureStats(table, trainRows, fullPre),
  };
}

function permutationImportance(artifact: Artifact, X: number[][], y: number[], config: TrainConfig,
  nClasses: number, featureNames: string[], pre: Preprocessor, baseScore: number) {
  const rand = rng(config.seed + 1234);
  const cap = Math.min(X.length, 400);
  const idx = shuffle(X.map((_, i) => i), rand).slice(0, cap);
  const Xs = idx.map((i) => X[i]); const ys = idx.map((i) => y[i]);
  const base = predictArtifact(artifact, Xs);
  const baseS = scoreMetric(config.metric, config.task, ys, base.pred, base.probs, nClasses);
  void baseScore;
  const sources = new Map<string, number[]>();
  pre.selected.forEach((selIdx, k) => {
    const src = pre.featureSource[selIdx];
    sources.set(src, [...(sources.get(src) ?? []), k]);
  });
  const out: { feature: string; drop: number }[] = [];
  for (const [src, cols] of sources) {
    const perm = shuffle(Xs.map((_, i) => i), rand);
    const Xp = Xs.map((r, i) => r.map((v, k) => (cols.includes(k) ? Xs[perm[i]][k] : v)));
    const { pred, probs } = predictArtifact(artifact, Xp);
    out.push({ feature: src, drop: baseS - scoreMetric(config.metric, config.task, ys, pred, probs, nClasses) });
  }
  void featureNames;
  return out.sort((a, b) => b.drop - a.drop).slice(0, 20);
}

function buildStacking(candidates: ModelResult[], yTrain: number[], yTest: number[],
  config: TrainConfig, classes: string[]): TrainOutput['stacking'] {
  const task = config.task;
  const metaFeatures = (which: 'oof' | 'test') => {
    const n = which === 'oof' ? yTrain.length : yTest.length;
    const cols: number[][] = [];
    for (const r of candidates) {
      if (task === 'classification') {
        const probs = which === 'oof' ? r.oofProbs! : r.testProbs!;
        if (classes.length === 2) cols.push(probs.map((p) => { const q = clamp(p[1], 1e-4, 1 - 1e-4); return Math.log(q / (1 - q)); }));
        else for (let c = 0; c < classes.length; c++) cols.push(probs.map((p) => p[c] ?? 0));
      } else {
        const preds = which === 'oof' ? (r.oofPred as number[]) : (r.testPredicted as number[]);
        cols.push(preds);
      }
    }
    return Array.from({ length: n }, (_, i) => cols.map((c) => c[i]));
  };
  const Xmeta = metaFeatures('oof');
  const classCounts = classes.map((_, c) => yTrain.filter((v) => v === c).length || 1);
  const metaWeights = yTrain.map((v) => yTrain.length / (classes.length * classCounts[v]));
  const XmetaTest = metaFeatures('test');
  // honest meta score via 5-fold on OOF features
  const rand = rng(config.seed + 55);
  const foldOf = shuffle(yTrain.map((_, i) => i), rand);
  const metaOofPred = Array(yTrain.length).fill(0);
  const metaOofProbs: number[][] = Array.from({ length: yTrain.length }, () => Array(Math.max(2, classes.length)).fill(0));
  for (let f = 0; f < 5; f++) {
    const val = foldOf.filter((_, i) => i % 5 === f);
    const tr = foldOf.filter((_, i) => i % 5 !== f);
    const art = task === 'classification'
      ? trainLogistic(tr.map((i) => Xmeta[i]), tr.map((i) => yTrain[i]), classes, { iterations: 900, learningRate: 0.5, alpha: 0.01 }, tr.map((i) => metaWeights[i]))
      : trainRidge(tr.map((i) => Xmeta[i]), tr.map((i) => yTrain[i]), { alpha: 1 }, tr.map(() => 1));
    const { pred, probs } = predictArtifact(art, val.map((i) => Xmeta[i]));
    val.forEach((pos, j) => { metaOofPred[pos] = pred[j]; if (probs) metaOofProbs[pos] = probs[j]; });
  }
  const oofScore = scoreMetric(config.metric, task, yTrain, metaOofPred, task === 'classification' ? metaOofProbs : undefined, classes.length);
  const meta = task === 'classification'
    ? trainLogistic(Xmeta, yTrain, classes, { iterations: 900, learningRate: 0.5, alpha: 0.01 }, metaWeights)
    : trainRidge(Xmeta, yTrain, { alpha: 1 }, yTrain.map(() => 1));
  const { pred, probs } = predictArtifact(meta, XmetaTest);
  const metrics = task === 'classification'
    ? classificationMetrics(yTest, pred, probs, classes.length) : regressionMetrics(yTest, pred);
  const weights = candidates.map((r, i) => {
    let weight = 0;
    if (meta.kind === 'logistic') {
      weight = classes.length === 2
        ? (meta.weights[1]?.[i] ?? 0) - (meta.weights[0]?.[i] ?? 0)
        : mean(meta.weights.map((coef) => Math.abs(coef[i * classes.length] ?? 0)));
    }
    else if (meta.kind === 'ridge') weight = meta.weights[i] ?? 0;
    return { model: r.name, weight };
  });
  return {
    metrics: metrics as Record<string, number>, testProbs: probs,
    testPredicted: task === 'classification' ? pred.map((v) => classes[v]) : pred,
    weights, oofScore,
  };
}

function calibrate(oofScores: number[], yTrain: number[], testScores: number[], yTest: number[]) {
  // Platt scaling: logistic on logit(score), fit on OOF
  const logit = (p: number) => Math.log(clamp(p, 1e-6, 1 - 1e-6) / (1 - clamp(p, 1e-6, 1 - 1e-6)));
  const X = oofScores.map((s) => [logit(s)]);
  const art = trainLogistic(X, yTrain, ['0', '1'], { iterations: 400, learningRate: 0.2, alpha: 0.001 }, yTrain.map(() => 1));
  let a = 1, b = 0;
  if (art.kind === 'logistic') { a = art.weights[1][0] - art.weights[0][0]; b = art.bias[1] - art.bias[0]; }
  const apply = (s: number) => sigmoid(a * logit(s) + b);
  const calTest = testScores.map(apply);
  const brier = (scores: number[]) => mean(yTest.map((y, i) => (scores[i] - y) ** 2));
  const ll = (scores: number[]) => -mean(yTest.map((y, i) => {
    const p = clamp(scores[i], 1e-9, 1 - 1e-9);
    return y ? Math.log(p) : Math.log(1 - p);
  }));
  const curve = Array.from({ length: 10 }, (_, bin) => {
    const inBin = calTest.map((s, i) => ({ s, y: yTest[i] })).filter((x) => x.s >= bin / 10 && x.s < (bin + 1) / 10);
    return { bin: bin / 10 + 0.05, predicted: inBin.length ? mean(inBin.map((x) => x.s)) : bin / 10 + 0.05,
      observed: inBin.length ? mean(inBin.map((x) => x.y)) : 0, count: inBin.length };
  });
  return { curve, brierBefore: brier(testScores), brierAfter: brier(calTest),
    logLossBefore: ll(testScores), logLossAfter: ll(calTest), platt: { a, b } };
}

function partialDependence(best: ModelResult, Xtest: number[][], featureNames: string[], config: TrainConfig) {
  const top = best.importance.slice(0, 3).map((i) => i.feature);
  const out: TrainOutput['pdp'] = [];
  for (const src of top) {
    const colIdx = featureNames.findIndex((n) => n === src || n.startsWith(src + '=') || n.startsWith(src + '_'));
    if (colIdx < 0) continue;
    const vals = Xtest.map((r) => r[colIdx]).sort((a, b) => a - b);
    const grid = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95].map((q) => quantile(vals, q));
    const sample = Xtest.slice(0, 400);
    const points = grid.map((g) => {
      const Xm = sample.map((r) => r.map((v, k) => (k === colIdx ? g : v)));
      const { pred, probs } = predictArtifact(best.artifact, Xm);
      const effect = config.task === 'classification' && probs
        ? mean(probs.map((p) => p[p.length - 1])) : mean(pred);
      return { value: g, effect };
    });
    out.push({ feature: featureNames[colIdx], points });
  }
  return out;
}

function featureStats(table: Table, trainRows: number[], pre: Preprocessor) {
  return pre.specs.map((spec) => {
    const ci = table.columns.indexOf(spec.column);
    const vals = trainRows.map((i) => table.rows[i][ci]);
    const nums = vals.map((v) => parseNumber(v)).filter((n): n is number => n !== null);
    const sorted = nums.slice().sort((a, b) => a - b);
    const bins = nums.length ? [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((q) => quantile(sorted, q)) : [];
    const binShares = Array(10).fill(0);
    if (nums.length) {
      nums.forEach((n) => { binShares[bins.filter((b) => n > b).length]++; });
      for (let i = 0; i < 10; i++) binShares[i] /= nums.length;
    }
    const categories: Record<string, number> = {};
    if (!nums.length || spec.kind === 'categorical') {
      vals.forEach((v) => { if (!isMissing(v)) categories[String(v)] = (categories[String(v)] ?? 0) + 1; });
      const tot = Object.values(categories).reduce((s, x) => s + x, 0) || 1;
      Object.keys(categories).forEach((k) => { categories[k] /= tot; });
    }
    return { feature: spec.column, mean: mean(nums), std: std(nums), bins, binShares, categories, kind: spec.kind };
  });
}

// ---------------- prediction / drift / explanation ----------------
export function predictTable(
  pre: Preprocessor, artifact: Artifact, table: Table, config: TrainConfig,
): { pred: (string | number)[]; probs?: number[][]; schema: { missing: string[]; extra: string[] } } {
  const missing = pre.columns.filter((c) => !table.columns.includes(c));
  const extra = table.columns.filter((c) => !pre.columns.includes(c) && c !== pre.target);
  const rowIdx = table.rows.map((_, i) => i);
  const X = transformForModel(pre, table, rowIdx, config);
  const { pred, probs } = predictArtifact(artifact, X);
  return {
    pred: pre.task === 'classification' ? pred.map((v) => pre.classes[v]) : pred,
    probs, schema: { missing, extra },
  };
}

export function driftReport(
  trainStats: TrainOutput['trainFeatureStats'], table: Table,
): { feature: string; psi: number | null; level: string; detail: string }[] {
  return trainStats.map((s) => {
    const ci = table.columns.indexOf(s.feature);
    if (ci < 0) return { feature: s.feature, psi: null, level: 'missing', detail: 'Column missing in new data.' };
    const vals = table.rows.map((r) => r[ci]);
    if (s.kind === 'date' || s.kind === 'text' || s.kind === 'embedding') {
      return { feature: s.feature, psi: null, level: 'not scored', detail: `${s.kind} columns are not PSI-scored; check date range / text length manually.` };
    }
    if (s.bins.length) {
      const nums = vals.map((v) => parseNumber(v)).filter((n): n is number => n !== null);
      if (!nums.length) return { feature: s.feature, psi: null, level: 'unknown', detail: 'No numeric values in new data.' };
      const shares = Array(10).fill(0);
      nums.forEach((n) => { shares[s.bins.filter((b) => n > b).length]++; });
      for (let i = 0; i < 10; i++) shares[i] /= nums.length;
      let psi = 0;
      for (let i = 0; i < 10; i++) {
        const a = Math.max(shares[i], 0.0001), e = Math.max(s.binShares[i], 0.0001);
        psi += (a - e) * Math.log(a / e);
      }
      const level = psi < 0.1 ? 'stable' : psi < 0.25 ? 'moderate shift' : 'large shift';
      return { feature: s.feature, psi, level, detail: `PSI ${psi.toFixed(3)} vs training distribution.` };
    }
    const cats: Record<string, number> = {};
    vals.forEach((v) => { if (!isMissing(v)) cats[String(v)] = (cats[String(v)] ?? 0) + 1; });
    const tot = Object.values(cats).reduce((sum, x) => sum + x, 0) || 1;
    Object.keys(cats).forEach((k) => { cats[k] /= tot; });
    const keys = new Set([...Object.keys(s.categories), ...Object.keys(cats)]);
    let psi = 0;
    for (const k of keys) {
      const a = Math.max(cats[k] ?? 0, 0.0001), e = Math.max(s.categories[k] ?? 0, 0.0001);
      psi += (a - e) * Math.log(a / e);
    }
    const unseen = Object.keys(cats).filter((k) => !(k in s.categories));
    const level = psi < 0.1 ? 'stable' : psi < 0.25 ? 'moderate shift' : 'large shift';
    return { feature: s.feature, psi, level,
      detail: `Category PSI ${psi.toFixed(3)}.${unseen.length ? ` Unseen categories: ${unseen.slice(0, 5).join(', ')}.` : ''}` };
  }).sort((a, b) => (b.psi ?? 0) - (a.psi ?? 0));
}

/** Occlusion explanation for one row: replace each source column with a
 *  baseline (median/mode from preprocessor) and measure output change. */
export function occlusionExplain(
  pre: Preprocessor, artifact: Artifact, table: Table, row: Cell[], config: TrainConfig,
): { feature: string; delta: number; baselineValue: string }[] {
  const single: Table = { columns: table.columns, rows: [row] };
  const base = predictTable(pre, artifact, single, config);
  const baseVal = pre.task === 'classification' && base.probs
    ? base.probs[0][base.probs[0].indexOf(Math.max(...base.probs[0]))]
    : Number(base.pred[0]);
  const out: { feature: string; delta: number; baselineValue: string }[] = [];
  for (const spec of pre.specs) {
    const ci = table.columns.indexOf(spec.column);
    if (ci < 0) continue;
    const baseline: Cell = spec.kind === 'numeric' ? spec.median : spec.mode;
    const modified = row.slice();
    modified[ci] = baseline;
    const res = predictTable(pre, artifact, { columns: table.columns, rows: [modified] }, config);
    const val = pre.task === 'classification' && res.probs
      ? res.probs[0][base.probs![0].indexOf(Math.max(...base.probs![0]))]
      : Number(res.pred[0]);
    out.push({ feature: spec.column, delta: baseVal - val, baselineValue: String(baseline) });
  }
  return out.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));
}
