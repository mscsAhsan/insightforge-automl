// Training planner for InsightForge.
//
// Two planners produce the same TrainingPlan shape:
// - localPlan: deterministic rules over column profiles. No network, no key.
// - coherePlan: asks Cohere for a plan, then validates every field against
//   the allowed sets and the actual columns before anything can use it.
//
// Privacy: buildPlanPayload sends column metadata only by default. Sample
// rows are included only when the caller opts in, capped at 20 rows. The
// API key is passed in by the caller, used for the Authorization header,
// and never stored, logged, or returned by this module.
//
// Note: there is no audit.ts in this codebase yet, so PlanContext carries
// the audit result as a plain summary string plus an issues list instead
// of importing an AuditReport type.

import type { Cell, ColumnProfile, Table, Task } from './core';
import { fmt, isMissing, parseNumber, pct } from './core';

export interface TrainingPlan {
  source: 'cohere' | 'local';
  problemType: Task;
  targetColumn: string;
  targetRationale: string;
  dropColumns: { column: string; reason: string }[];
  leakageWarnings: string[];
  featureEngineering: string[];
  candidateModels: { model: string; rationale: string }[];
  primaryMetric: string;
  validationScheme: 'stratified' | 'group' | 'time' | 'random';
  groupColumn: string | null;
  timeColumn: string | null;
  hyperparameterRanges: Record<string, [number, number]>;
  classImbalanceStrategy: 'none' | 'class-weight' | 'oversample';
  risks: string[];
}

export const ALLOWED_MODELS = ['gbdt', 'forest', 'logistic', 'ridge', 'knn', 'tree', 'gnb', 'dummy'] as const;
export const ALLOWED_FEATURE_ENGINEERING = ['date-parts', 'text-tfidf', 'target-encoding', 'interactions', 'log-transform', 'binning'] as const;
export const ALLOWED_METRICS = ['f1', 'accuracy', 'roc-auc', 'precision', 'recall', 'rmse', 'mae', 'r2'] as const;

export interface PlanContext {
  fileName: string;
  table: Table;
  profiles: ColumnProfile[];
  auditSummary: string;
  issues: string[];
  includeSampleRows: boolean;
}

type AllowedModel = (typeof ALLOWED_MODELS)[number];
type ValidationScheme = TrainingPlan['validationScheme'];
type ImbalanceStrategy = TrainingPlan['classImbalanceStrategy'];

const CLASSIFICATION_METRICS = ['f1', 'accuracy', 'roc-auc', 'precision', 'recall'];
const REGRESSION_METRICS = ['rmse', 'mae', 'r2'];
const CLASSIFICATION_ONLY_MODELS = ['logistic', 'gnb'];
const REGRESSION_ONLY_MODELS = ['ridge'];

/* ------------------------------------------------------------------ */
/* Name heuristics                                                     */
/* ------------------------------------------------------------------ */

function normName(name: string): string {
  return name.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
}

function tokens(name: string): string[] {
  return normName(name).split('_').filter(Boolean);
}

const CLASS_TARGET_HINTS = [
  'target', 'label', 'class', 'churn', 'default', 'fraud', 'converted',
  'conversion', 'approved', 'outcome', 'diagnosis', 'survived', 'purchased',
  'subscribed', 'clicked', 'spam', 'sentiment', 'category', 'grade',
  'pass', 'failed', 'readmitted', 'disease', 'positive',
];
const REG_TARGET_HINTS = [
  'price', 'amount', 'revenue', 'sales', 'salary', 'income', 'cost',
  'demand', 'temperature', 'duration', 'rating', 'value', 'count',
  'quantity', 'consumption', 'energy', 'weight', 'height', 'score',
];
const GENERIC_TARGET_HINTS = ['y', 'output', 'result', 'response', 'dependent'];

function hintKind(name: string): 'classification' | 'regression' | 'generic' | null {
  const t = tokens(name);
  const n = normName(name);
  if (t.some((x) => CLASS_TARGET_HINTS.includes(x))) return 'classification';
  if (t.some((x) => REG_TARGET_HINTS.includes(x))) return 'regression';
  if (GENERIC_TARGET_HINTS.includes(n)) return 'generic';
  if (n.startsWith('is_') || n.startsWith('has_') || n.startsWith('will_')) return 'classification';
  return null;
}

function isIdLike(p: ColumnProfile): boolean {
  const n = normName(p.name);
  const t = tokens(p.name);
  const nameSaysId =
    t.includes('id') || t.includes('uuid') || t.includes('guid') ||
    n === 'index' || n === 'row_number' || n === 'rownumber' || n.endsWith('_key');
  return nameSaysId && p.uniquePct > 0.8;
}

function isIdentifierText(p: ColumnProfile): boolean {
  const t = tokens(p.name);
  const words = ['email', 'phone', 'mobile', 'address', 'url', 'website', 'username', 'passport', 'ssn'];
  if (t.some((x) => words.includes(x))) return true;
  // A free-text name column is an identifier, not a feature.
  return (t.includes('name') || t.includes('fullname')) && p.kind !== 'numeric' && p.uniquePct > 0.5;
}

const LEAK_NAME_WORDS = [
  'leakage', 'future', 'actual', 'realized', 'realised', 'post', 'after',
  'final', 'refund', 'cancellation', 'cancelled', 'canceled', 'chargeback',
  'outcome', 'label', 'target',
];

function leakNameSuspect(p: ColumnProfile, target: string): boolean {
  if (p.name === target) return false;
  const t = tokens(p.name);
  const targetTokens = tokens(target).filter((x) => x.length > 2);
  // Column name containing the target name (for example churn_date next to
  // a churn target) is a classic post-outcome leak.
  if (targetTokens.length > 0 && targetTokens.every((x) => t.includes(x)) && t.length > targetTokens.length) {
    return true;
  }
  return t.some((x) => LEAK_NAME_WORDS.includes(x));
}

/* ------------------------------------------------------------------ */
/* Target and task selection                                           */
/* ------------------------------------------------------------------ */

function integerLike(table: Table, index: number): boolean {
  let seen = 0;
  for (const row of table.rows) {
    const v = parseNumber(row[index]);
    if (v === null) continue;
    seen++;
    if (!Number.isInteger(v)) return false;
    if (seen >= 2000) break;
  }
  return seen > 0;
}

function taskFor(p: ColumnProfile, table: Table): Task {
  const hint = hintKind(p.name);
  if (p.kind === 'boolean' || p.kind === 'categorical') return 'classification';
  if (p.kind === 'numeric') {
    if (p.unique <= 2) return 'classification';
    if (hint === 'classification' && p.unique <= 50) return 'classification';
    if (hint === 'regression') return 'regression';
    if (p.unique > 20) return 'regression';
    return integerLike(table, p.index) ? 'classification' : 'regression';
  }
  // Date or text targets are unusual; treat low-cardinality as classes.
  return p.unique <= 20 ? 'classification' : 'regression';
}

function targetScore(p: ColumnProfile, isLast: boolean, rows: number): number {
  if (p.kind === 'empty' || p.unique <= 1) return -1000;
  let s = 0;
  const hint = hintKind(p.name);
  if (hint === 'classification' || hint === 'regression') s += 50;
  else if (hint === 'generic') s += 35;
  if (isLast) s += 15;
  if (p.kind === 'boolean') s += 20;
  else if (p.kind === 'categorical' && p.unique >= 2 && p.unique <= 20) s += 15;
  else if (p.kind === 'numeric' && p.unique > 20) s += 10;
  else if (p.kind === 'numeric' && p.unique >= 2) s += 5;
  if (p.kind === 'date' || p.kind === 'text') s -= 40;
  if (isIdLike(p)) s -= 60;
  if (isIdentifierText(p)) s -= 40;
  if (p.uniquePct > 0.95 && p.kind !== 'numeric') s -= 30;
  s -= Math.round(p.missingPct * 30);
  if (rows > 0 && p.unique > rows * 0.9 && p.kind === 'categorical') s -= 20;
  return s;
}

function pickTarget(ctx: PlanContext): { profile: ColumnProfile; rationale: string } {
  const rows = ctx.table.rows.length;
  let best: ColumnProfile | null = null;
  let bestScore = -Infinity;
  ctx.profiles.forEach((p, i) => {
    const s = targetScore(p, i === ctx.profiles.length - 1, rows);
    if (s > bestScore) { bestScore = s; best = p; }
  });
  // profiles should never be empty for a loaded table, but stay total.
  const chosen: ColumnProfile = best ?? ctx.profiles[0] ?? {
    name: ctx.table.columns[0] ?? 'target', index: 0, kind: 'categorical',
    missing: 0, missingPct: 0, unique: 0, uniquePct: 0, numericShare: 0,
    dateShare: 0, topValues: [], examples: [], avgTextLen: 0,
  };
  const reasons: string[] = [];
  const hint = hintKind(chosen.name);
  if (hint) reasons.push(`its name suggests an outcome variable`);
  if (chosen.index === ctx.profiles.length - 1) reasons.push('it is the last column, the usual target position');
  if (chosen.kind === 'boolean') reasons.push('it is binary');
  else if (chosen.kind === 'categorical') reasons.push(`it has ${fmt(chosen.unique, 0)} distinct categories`);
  else if (chosen.kind === 'numeric') reasons.push(`it is numeric with ${fmt(chosen.unique, 0)} distinct values`);
  if (reasons.length === 0) reasons.push('it is the most plausible outcome among the columns');
  return {
    profile: chosen,
    rationale: `Chose "${chosen.name}" as the target because ${reasons.join(' and ')}. Confirm this is the outcome you want to predict before training.`,
  };
}

/* ------------------------------------------------------------------ */
/* Leakage and duplicate checks                                        */
/* ------------------------------------------------------------------ */

function matchShare(table: Table, a: number, b: number): number {
  const limit = Math.min(table.rows.length, 5000);
  let compared = 0;
  let matched = 0;
  for (let i = 0; i < limit; i++) {
    const va = table.rows[i][a];
    const vb = table.rows[i][b];
    if (isMissing(va) || isMissing(vb)) continue;
    compared++;
    if (String(va).trim().toLowerCase() === String(vb).trim().toLowerCase()) matched++;
  }
  return compared >= 20 ? matched / compared : 0;
}

function pearson(table: Table, a: number, b: number): number | null {
  const limit = Math.min(table.rows.length, 5000);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < limit; i++) {
    const x = parseNumber(table.rows[i][a]);
    const y = parseNumber(table.rows[i][b]);
    if (x === null || y === null) continue;
    xs.push(x); ys.push(y);
  }
  if (xs.length < 20) return null;
  const mx = xs.reduce((s, x) => s + x, 0) / xs.length;
  const my = ys.reduce((s, y) => s + y, 0) / ys.length;
  let cov = 0, vx = 0, vy = 0;
  for (let i = 0; i < xs.length; i++) {
    cov += (xs[i] - mx) * (ys[i] - my);
    vx += (xs[i] - mx) ** 2;
    vy += (ys[i] - my) ** 2;
  }
  if (vx === 0 || vy === 0) return null;
  return cov / Math.sqrt(vx * vy);
}

/* ------------------------------------------------------------------ */
/* Local deterministic planner                                         */
/* ------------------------------------------------------------------ */

export function localPlan(ctx: PlanContext): TrainingPlan {
  const rows = ctx.table.rows.length;
  const { profile: target, rationale } = pickTarget(ctx);
  const task = taskFor(target, ctx.table);
  const features = ctx.profiles.filter((p) => p.name !== target.name);

  const dropColumns: { column: string; reason: string }[] = [];
  const leakageWarnings: string[] = [];
  const risks: string[] = [];
  const dropped = new Set<string>();

  const drop = (p: ColumnProfile, reason: string) => {
    if (dropped.has(p.name)) return;
    dropped.add(p.name);
    dropColumns.push({ column: p.name, reason });
  };

  for (const p of features) {
    if (p.kind === 'empty' || p.unique === 0) {
      drop(p, 'Column is empty, so it carries no signal.');
      continue;
    }
    if (p.unique <= 1) {
      drop(p, 'Column is constant, so it cannot help separate outcomes.');
      continue;
    }
    if (isIdLike(p)) {
      drop(p, 'Looks like a row identifier (near-unique ID column); keeping it invites memorisation instead of learning.');
      continue;
    }
    if (isIdentifierText(p)) {
      drop(p, 'Looks like a personal identifier (name, contact, or address style column); dropped for privacy and to avoid memorisation.');
      continue;
    }
    if (p.missingPct > 0.9) {
      drop(p, `Missing in ${pct(p.missingPct)} of rows, too sparse to learn from reliably.`);
      continue;
    }
    // Near-copy of the target is leakage until proven otherwise.
    const share = matchShare(ctx.table, p.index, target.index);
    const corr = p.kind === 'numeric' && target.kind === 'numeric'
      ? pearson(ctx.table, p.index, target.index)
      : null;
    if (share > 0.98 || (corr !== null && Math.abs(corr) > 0.98)) {
      const detail = share > 0.98
        ? `matches the target in ${pct(share)} of compared rows`
        : `correlates with the target at r = ${fmt(corr ?? 0)}`;
      drop(p, `Near-copy of the target: it ${detail}. This is treated as leakage.`);
      leakageWarnings.push(`"${p.name}" ${detail}; it was dropped as a leakage suspect. If it is genuinely known before the outcome, re-add it deliberately.`);
      continue;
    }
    if (share > 0.9 || (corr !== null && Math.abs(corr) > 0.9)) {
      leakageWarnings.push(`"${p.name}" is very close to the target (${share > 0.9 ? `${pct(share)} identical values` : `r = ${fmt(corr ?? 0)}`}). Check it is known at prediction time before trusting the score.`);
    }
    if (leakNameSuspect(p, target.name)) {
      leakageWarnings.push(`"${p.name}" has a post-outcome sounding name. Verify it would be available at prediction time; if not, drop it.`);
    }
    if (p.kind === 'text' && p.uniquePct > 0.98 && p.avgTextLen < 18) {
      drop(p, 'Near-unique short text, which behaves like an identifier rather than a learnable feature.');
      continue;
    }
  }

  const kept = features.filter((p) => !dropped.has(p.name));
  const numericKept = kept.filter((p) => p.kind === 'numeric');
  const categoricalKept = kept.filter((p) => p.kind === 'categorical' || p.kind === 'boolean');
  const dateKept = kept.filter((p) => p.kind === 'date');
  const textKept = kept.filter((p) => p.kind === 'text');

  /* Validation scheme: time beats group beats stratified/random. */
  const timeProfile = dateKept
    .slice()
    .sort((a, b) => {
      const score = (p: ColumnProfile) => {
        const t = tokens(p.name);
        let s = 0;
        if (t.some((x) => ['date', 'time', 'created', 'timestamp', 'day', 'month', 'year'].includes(x))) s += 2;
        if (t.some((x) => ['end', 'close', 'closed', 'cancel', 'expiry', 'due'].includes(x))) s -= 2;
        return s;
      };
      return score(b) - score(a);
    })[0];

  const groupProfile = categoricalKept.find((p) => {
    const t = tokens(p.name);
    const nameSaysGroup = t.some((x) =>
      ['customer', 'patient', 'user', 'store', 'household', 'group', 'account', 'client', 'school', 'hospital', 'branch', 'device'].includes(x));
    if (!nameSaysGroup) return false;
    if (p.unique < 10 || rows === 0) return false;
    // Repeated entities: average rows per group at least 3.
    return rows / p.unique >= 3 && p.unique < rows * 0.9;
  });

  let validationScheme: ValidationScheme;
  let groupColumn: string | null = null;
  let timeColumn: string | null = null;
  if (timeProfile && rows >= 100) {
    validationScheme = 'time';
    timeColumn = timeProfile.name;
    if (groupProfile) {
      risks.push(`Rows repeat per "${groupProfile.name}" and a date column exists. Time-based validation was chosen; also check that the same entity appearing on both sides of the split is acceptable for your use case.`);
    }
  } else if (groupProfile) {
    validationScheme = 'group';
    groupColumn = groupProfile.name;
  } else if (task === 'classification') {
    validationScheme = 'stratified';
  } else {
    validationScheme = 'random';
  }

  /* Class balance, metric, imbalance strategy. */
  let primaryMetric: string;
  let classImbalanceStrategy: ImbalanceStrategy = 'none';
  if (task === 'classification') {
    const counts = target.topValues.map((t) => t.count);
    const total = counts.reduce((s, c) => s + c, 0);
    const minorityShare = total > 0 && counts.length > 0 ? Math.min(...counts) / total : 0.5;
    const maxShare = total > 0 && counts.length > 0 ? Math.max(...counts) / total : 0.5;
    const ratio = maxShare > 0 ? minorityShare / maxShare : 1;
    if (target.unique === 2) {
      primaryMetric = minorityShare < 0.35 ? 'f1' : 'roc-auc';
    } else {
      primaryMetric = ratio < 0.5 ? 'f1' : 'accuracy';
    }
    if (minorityShare < 0.05) classImbalanceStrategy = 'oversample';
    else if (minorityShare < 0.3) classImbalanceStrategy = 'class-weight';
    if (minorityShare < 0.1 && total > 0) {
      risks.push(`The smallest class is only ${pct(minorityShare)} of labelled rows, so accuracy alone would be misleading; ${primaryMetric} is the primary metric.`);
    }
    const smallestCount = counts.length ? Math.min(...counts) : 0;
    if (smallestCount > 0 && smallestCount < 10) {
      risks.push(`The smallest class has only ${fmt(smallestCount, 0)} examples in the profiled data; cross-validation folds may contain almost none of it.`);
    }
    if (target.unique > 50) {
      risks.push(`The target has ${fmt(target.unique, 0)} distinct values, which is a lot of classes; check whether some labels should be merged.`);
    }
  } else {
    const skewed = Math.abs(target.skew ?? 0) > 2;
    primaryMetric = skewed ? 'mae' : 'rmse';
    if (skewed) {
      risks.push(`The target is strongly skewed (skew ${fmt(target.skew ?? 0)}), so MAE is the primary metric and RMSE will be dominated by large errors.`);
    }
  }

  /* Feature engineering from column kinds. */
  const featureEngineering: string[] = [];
  if (dateKept.length > 0) featureEngineering.push('date-parts');
  if (textKept.length > 0) featureEngineering.push('text-tfidf');
  if (categoricalKept.some((p) => p.unique >= 20 && p.unique <= 500)) {
    featureEngineering.push('target-encoding');
    risks.push('Target encoding must be computed inside each cross-validation fold; computing it on the full data first would leak the target.');
  }
  if (numericKept.some((p) => Math.abs(p.skew ?? 0) > 2 && (p.min ?? 0) >= 0)) {
    featureEngineering.push('log-transform');
  }
  if (numericKept.length >= 3 && rows >= 500 && kept.length <= 30) {
    featureEngineering.push('interactions');
  }
  if (numericKept.some((p) => (p.outliers ?? 0) > rows * 0.05 && rows > 0)) {
    if (!featureEngineering.includes('log-transform')) featureEngineering.push('binning');
  }

  /* Candidate models by task and size. Dummy is always the floor. */
  const candidateModels: { model: string; rationale: string }[] = [];
  const addModel = (model: AllowedModel, rationale: string) => {
    if (!candidateModels.some((m) => m.model === model)) candidateModels.push({ model, rationale });
  };
  const nCols = kept.length;
  if (task === 'classification') {
    if (rows >= 200) addModel('gbdt', `Gradient boosting usually leads on tabular data of this size (${fmt(rows, 0)} rows, ${fmt(nCols, 0)} usable columns) and handles mixed feature types after encoding.`);
    if (rows <= 50000) addModel('forest', 'Random forest is a strong, low-tuning baseline that is robust to outliers and unscaled features.');
    addModel('logistic', 'Logistic regression is a fast, interpretable linear baseline; if it matches the trees, prefer the simpler model.');
    if (rows < 2000 && numericKept.length >= 3) addModel('gnb', 'Gaussian naive Bayes trains instantly and can do well on small, mostly numeric data.');
    if (rows <= 5000 && nCols <= 30 && numericKept.length >= Math.max(1, nCols * 0.5)) {
      addModel('knn', 'k-nearest neighbours is worth trying at this size, provided features are scaled.');
    }
    if (rows < 200) addModel('tree', 'A single decision tree is easy to inspect on a small dataset, though it overfits easily.');
  } else {
    if (rows >= 200) addModel('gbdt', `Gradient boosting usually leads on tabular regression of this size (${fmt(rows, 0)} rows, ${fmt(nCols, 0)} usable columns).`);
    if (rows <= 50000) addModel('forest', 'Random forest is a robust non-linear baseline, though it cannot extrapolate beyond the training target range.');
    addModel('ridge', 'Ridge regression is a fast, interpretable linear baseline with built-in regularisation.');
    if (rows <= 5000 && nCols <= 30 && numericKept.length >= Math.max(1, nCols * 0.5)) {
      addModel('knn', 'k-nearest neighbours can capture local structure at this size, provided features are scaled.');
    }
    if (rows < 200) addModel('tree', 'A single decision tree is easy to inspect on a small dataset, though it overfits easily.');
  }
  addModel('dummy', task === 'classification'
    ? 'Dummy (majority class) sets the floor every real model must beat.'
    : 'Dummy (mean predictor) sets the floor every real model must beat.');

  /* Hyperparameter ranges, scaled to dataset size. */
  const hyperparameterRanges: Record<string, [number, number]> = {};
  const modelIds = candidateModels.map((m) => m.model);
  if (modelIds.includes('gbdt') || modelIds.includes('forest')) {
    hyperparameterRanges.n_estimators = rows > 20000 ? [100, 300] : [200, 600];
    hyperparameterRanges.max_depth = rows < 500 ? [2, 6] : [3, 10];
    hyperparameterRanges.min_samples_leaf = [1, 20];
  }
  if (modelIds.includes('gbdt')) hyperparameterRanges.learning_rate = [0.01, 0.2];
  if (modelIds.includes('logistic')) hyperparameterRanges.C = [0.01, 10];
  if (modelIds.includes('ridge')) hyperparameterRanges.alpha = [0.001, 10];
  if (modelIds.includes('knn')) hyperparameterRanges.n_neighbors = [3, 31];
  if (modelIds.includes('tree')) hyperparameterRanges.max_depth = [2, 12];

  /* Risks from shape, missingness, and the audit. */
  if (rows > 0 && rows < 200) {
    risks.push(`Only ${fmt(rows, 0)} rows: scores will be noisy and small changes in the split can reorder the leaderboard.`);
  }
  if (kept.length > 0 && rows > 0 && kept.length > rows / 5) {
    risks.push(`${fmt(kept.length, 0)} usable columns for ${fmt(rows, 0)} rows is a wide table; regularised or tree models are safer than unregularised ones.`);
  }
  const sparse = kept.filter((p) => p.missingPct > 0.4);
  if (sparse.length > 0) {
    risks.push(`Columns missing in over 40% of rows (${sparse.map((p) => p.name).join(', ')}) may add noise; imputation choices will matter.`);
  }
  if (target.missingPct > 0) {
    risks.push(`The target is missing in ${pct(target.missingPct)} of rows; those rows cannot be used for supervised training.`);
  }
  if (textKept.length > 0) {
    risks.push('Free-text columns are planned as TF-IDF features; check the text does not contain the outcome in words.');
  }
  for (const issue of ctx.issues.slice(0, 5)) {
    if (issue.trim()) risks.push(`Audit: ${issue.trim()}`);
  }

  return {
    source: 'local',
    problemType: task,
    targetColumn: target.name,
    targetRationale: rationale,
    dropColumns,
    leakageWarnings,
    featureEngineering,
    candidateModels,
    primaryMetric,
    validationScheme,
    groupColumn,
    timeColumn,
    hyperparameterRanges,
    classImbalanceStrategy,
    risks,
  };
}

/* ------------------------------------------------------------------ */
/* Cohere payload (exact text, for UI preview)                         */
/* ------------------------------------------------------------------ */

function truncate(s: string, max: number): string {
  return s.length > max ? s.slice(0, max - 3) + '...' : s;
}

function profileLine(p: ColumnProfile, includeValues: boolean): string {
  const parts = [
    `- "${p.name}" kind=${p.kind} unique=${p.unique} missing=${pct(p.missingPct)}`,
  ];
  if (p.mean !== undefined) {
    parts.push(`mean=${fmt(p.mean)} median=${fmt(p.median ?? 0)} min=${fmt(p.min ?? 0)} max=${fmt(p.max ?? 0)} skew=${fmt(p.skew ?? 0)}`);
  }
  if (includeValues && p.topValues.length > 0) {
    const tops = p.topValues.slice(0, 5)
      .map((t) => `${truncate(t.value, 40)} (${t.count})`)
      .join(', ');
    parts.push(`top values: ${tops}`);
  }
  return parts.join(' ');
}

export function buildPlanPayload(ctx: PlanContext): { system: string; user: string } {
  const system = [
    'You are a careful machine learning planner for tabular data.',
    'Reply with ONE JSON object only. No markdown, no code fences, no commentary before or after.',
    'Use only column names that appear in the column list, copied exactly.',
    'Choose the most plausible target column and say why in targetRationale.',
    'Drop identifier columns, constant columns, and any column that would not be known at prediction time. List leakage suspects in leakageWarnings.',
    `candidateModels[].model must be one of: ${ALLOWED_MODELS.join(', ')}.`,
    `featureEngineering entries must be chosen from: ${ALLOWED_FEATURE_ENGINEERING.join(', ')}.`,
    `primaryMetric must be one of: ${ALLOWED_METRICS.join(', ')}, and must fit the problem type.`,
    'validationScheme must be one of: stratified, group, time, random. Use time when a date column orders the rows, group when rows repeat per entity, stratified for classification otherwise, random for regression otherwise. Set groupColumn or timeColumn to an existing column when the scheme needs one, else null.',
    'classImbalanceStrategy must be one of: none, class-weight, oversample. Use none for regression.',
    'hyperparameterRanges maps a parameter name to a [low, high] numeric pair with low <= high.',
    'Do not invent columns, values, or facts that are not in the input. If unsure, prefer the simpler, safer plan.',
    'JSON shape:',
    '{"problemType":"classification|regression","targetColumn":"...","targetRationale":"...","dropColumns":[{"column":"...","reason":"..."}],"leakageWarnings":["..."],"featureEngineering":["..."],"candidateModels":[{"model":"...","rationale":"..."}],"primaryMetric":"...","validationScheme":"...","groupColumn":null,"timeColumn":null,"hyperparameterRanges":{"n_estimators":[100,500]},"classImbalanceStrategy":"none","risks":["..."]}',
  ].join('\n');

  const lines: string[] = [
    `File: ${ctx.fileName}`,
    `Rows: ${ctx.table.rows.length}, columns: ${ctx.table.columns.length}`,
  ];
  if (ctx.auditSummary.trim()) lines.push(`Data audit summary: ${truncate(ctx.auditSummary.trim(), 2000)}`);
  if (ctx.issues.length > 0) {
    lines.push('Known data issues:');
    for (const issue of ctx.issues.slice(0, 20)) lines.push(`- ${truncate(issue, 300)}`);
  }
  lines.push('Columns:');
  for (const p of ctx.profiles) lines.push(profileLine(p, ctx.includeSampleRows));

  if (ctx.includeSampleRows) {
    const sample = ctx.table.rows.slice(0, 20);
    lines.push(`Sample rows (first ${sample.length}, JSON arrays in column order ${JSON.stringify(ctx.table.columns)}):`);
    for (const row of sample) {
      const cells: Cell[] = row.map((c) => (typeof c === 'string' ? truncate(c, 80) : c));
      lines.push(JSON.stringify(cells));
    }
  } else {
    lines.push('No sample rows are included; plan from the column metadata above only.');
  }
  lines.push('Return the JSON plan now.');

  return { system, user: lines.join('\n') };
}

/* ------------------------------------------------------------------ */
/* Parsing and validating a model-returned plan                        */
/* ------------------------------------------------------------------ */

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v);
}

function cleanString(v: unknown, max = 600): string | null {
  if (typeof v !== 'string') return null;
  const s = v.trim();
  return s ? truncate(s, max) : null;
}

function cleanStringArray(v: unknown, cap: number): string[] | null {
  if (!Array.isArray(v)) return null;
  const out: string[] = [];
  for (const item of v) {
    const s = cleanString(item, 500);
    if (s && !out.includes(s)) out.push(s);
    if (out.length >= cap) break;
  }
  return out;
}

const RANGE_BOUNDS: Record<string, [number, number]> = {
  n_estimators: [10, 2000],
  max_depth: [1, 32],
  min_samples_leaf: [1, 200],
  min_samples_split: [2, 200],
  learning_rate: [0.001, 1],
  C: [0.0001, 1000],
  alpha: [0.00001, 1000],
  n_neighbors: [1, 200],
  max_features: [0.05, 1],
  subsample: [0.1, 1],
  colsample_bytree: [0.1, 1],
  reg_lambda: [0, 100],
  gamma: [0, 10],
};

export function parsePlanJson(raw: string, ctx: PlanContext): { plan: TrainingPlan; warnings: string[] } {
  const fallback = localPlan(ctx);
  const warnings: string[] = [];
  const columns = new Set(ctx.table.columns);

  const unfenced = raw.replace(/```(?:json)?/gi, '');
  const start = unfenced.indexOf('{');
  const end = unfenced.lastIndexOf('}');
  if (start === -1 || end <= start) {
    throw new Error('No JSON object found in the model response. The local planner can still produce a plan.');
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(unfenced.slice(start, end + 1));
  } catch {
    warnings.push('The model response contained a JSON-like block that could not be parsed, so the deterministic local plan was used instead.');
    return { plan: fallback, warnings };
  }
  if (!isRecord(parsed)) {
    warnings.push('The model response was not a JSON object, so the deterministic local plan was used instead.');
    return { plan: fallback, warnings };
  }

  // Target first: several other fields are checked against it.
  let targetColumn = fallback.targetColumn;
  const rawTarget = cleanString(parsed.targetColumn, 200);
  if (rawTarget && columns.has(rawTarget)) {
    targetColumn = rawTarget;
  } else if (rawTarget) {
    warnings.push(`Target column "${rawTarget}" does not exist in the data; kept the local choice "${fallback.targetColumn}".`);
  } else {
    warnings.push(`No target column was given; kept the local choice "${fallback.targetColumn}".`);
  }

  let problemType: Task = fallback.problemType;
  if (parsed.problemType === 'classification' || parsed.problemType === 'regression') {
    problemType = parsed.problemType;
  } else if (parsed.problemType !== undefined) {
    warnings.push(`problemType "${String(parsed.problemType)}" is not valid; kept "${fallback.problemType}".`);
  }
  // Trust the column kind over a mismatched problem type: a boolean or
  // categorical target cannot be regression, and a numeric target with
  // many distinct values cannot be classification.
  const targetProfile = ctx.profiles.find((p) => p.name === targetColumn);
  if (targetProfile) {
    const implied = taskFor(targetProfile, ctx.table);
    const hardMismatch =
      (problemType === 'regression' && (targetProfile.kind === 'boolean' || targetProfile.kind === 'categorical' || targetProfile.unique <= 2)) ||
      (problemType === 'classification' && targetProfile.kind === 'numeric' && targetProfile.unique > 50) ||
      (targetColumn !== fallback.targetColumn && implied !== problemType);
    if (hardMismatch && implied !== problemType) {
      warnings.push(`problemType "${problemType}" does not fit target "${targetColumn}" (${targetProfile.kind}, ${targetProfile.unique} distinct values); changed to "${implied}".`);
      problemType = implied;
    }
  }

  const targetRationale = cleanString(parsed.targetRationale)
    ?? (targetColumn === fallback.targetColumn
      ? fallback.targetRationale
      : `Target "${targetColumn}" was proposed by the AI planner without a rationale. Confirm it is the outcome you want to predict.`);
  if (!cleanString(parsed.targetRationale)) warnings.push('No target rationale was given; a default note was used.');

  const dropColumns: { column: string; reason: string }[] = [];
  if (Array.isArray(parsed.dropColumns)) {
    for (const item of parsed.dropColumns) {
      let column: string | null = null;
      let reason = 'Dropped by the AI planner (no reason given).';
      if (typeof item === 'string') column = cleanString(item, 200);
      else if (isRecord(item)) {
        column = cleanString(item.column, 200);
        reason = cleanString(item.reason) ?? reason;
      }
      if (!column) continue;
      if (!columns.has(column)) {
        warnings.push(`Drop column "${column}" does not exist and was ignored.`);
        continue;
      }
      if (column === targetColumn) {
        warnings.push(`The plan tried to drop the target column "${column}"; that was ignored.`);
        continue;
      }
      if (!dropColumns.some((d) => d.column === column)) dropColumns.push({ column, reason });
    }
  } else {
    warnings.push('No dropColumns list was given; kept the local drop list.');
    dropColumns.push(...fallback.dropColumns);
  }

  const leakageWarnings = cleanStringArray(parsed.leakageWarnings, 20) ?? fallback.leakageWarnings;
  if (!Array.isArray(parsed.leakageWarnings)) warnings.push('No leakage warnings were given; kept the local ones.');

  let featureEngineering: string[] = [];
  if (Array.isArray(parsed.featureEngineering)) {
    for (const item of parsed.featureEngineering) {
      const s = cleanString(item, 60);
      if (!s) continue;
      if ((ALLOWED_FEATURE_ENGINEERING as readonly string[]).includes(s)) {
        if (!featureEngineering.includes(s)) featureEngineering.push(s);
      } else {
        warnings.push(`Feature engineering step "${s}" is not in the allowed set and was removed.`);
      }
    }
  } else {
    warnings.push('No feature engineering list was given; kept the local list.');
    featureEngineering = fallback.featureEngineering.slice();
  }

  const candidateModels: { model: string; rationale: string }[] = [];
  if (Array.isArray(parsed.candidateModels)) {
    for (const item of parsed.candidateModels) {
      let model: string | null = null;
      let rationale = 'Proposed by the AI planner (no rationale given).';
      if (typeof item === 'string') model = cleanString(item, 60);
      else if (isRecord(item)) {
        model = cleanString(item.model, 60);
        rationale = cleanString(item.rationale) ?? rationale;
      }
      if (!model) continue;
      if (!(ALLOWED_MODELS as readonly string[]).includes(model)) {
        warnings.push(`Model "${model}" is not in the allowed set and was removed.`);
        continue;
      }
      if (problemType === 'classification' && REGRESSION_ONLY_MODELS.includes(model)) {
        warnings.push(`Model "${model}" is regression-only and was removed from a classification plan.`);
        continue;
      }
      if (problemType === 'regression' && CLASSIFICATION_ONLY_MODELS.includes(model)) {
        warnings.push(`Model "${model}" is classification-only and was removed from a regression plan.`);
        continue;
      }
      if (!candidateModels.some((m) => m.model === model)) candidateModels.push({ model, rationale });
      if (candidateModels.length >= 8) break;
    }
  }
  if (candidateModels.length === 0) {
    warnings.push('No usable candidate models were given; kept the local candidate list.');
    candidateModels.push(...fallback.candidateModels);
  }

  let primaryMetric = fallback.primaryMetric;
  const rawMetric = cleanString(parsed.primaryMetric, 40);
  const metricFits = (m: string) =>
    problemType === 'classification' ? CLASSIFICATION_METRICS.includes(m) : REGRESSION_METRICS.includes(m);
  if (rawMetric && (ALLOWED_METRICS as readonly string[]).includes(rawMetric) && metricFits(rawMetric)) {
    primaryMetric = rawMetric;
  } else if (rawMetric) {
    primaryMetric = metricFits(fallback.primaryMetric)
      ? fallback.primaryMetric
      : (problemType === 'classification' ? 'f1' : 'rmse');
    warnings.push(`Primary metric "${rawMetric}" is not allowed for ${problemType}; using "${primaryMetric}" instead.`);
  } else {
    primaryMetric = metricFits(fallback.primaryMetric)
      ? fallback.primaryMetric
      : (problemType === 'classification' ? 'f1' : 'rmse');
    warnings.push(`No primary metric was given; using "${primaryMetric}".`);
  }

  let validationScheme: ValidationScheme = fallback.validationScheme;
  let groupColumn: string | null = null;
  let timeColumn: string | null = null;
  const schemes: ValidationScheme[] = ['stratified', 'group', 'time', 'random'];
  if (typeof parsed.validationScheme === 'string' && schemes.includes(parsed.validationScheme as ValidationScheme)) {
    validationScheme = parsed.validationScheme as ValidationScheme;
  } else if (parsed.validationScheme !== undefined) {
    warnings.push(`validationScheme "${String(parsed.validationScheme)}" is not valid; kept "${fallback.validationScheme}".`);
    validationScheme = fallback.validationScheme;
  }
  const rawGroup = cleanString(parsed.groupColumn, 200);
  const rawTime = cleanString(parsed.timeColumn, 200);
  if (validationScheme === 'group') {
    if (rawGroup && columns.has(rawGroup) && rawGroup !== targetColumn) groupColumn = rawGroup;
    else if (fallback.groupColumn) groupColumn = fallback.groupColumn;
    else {
      validationScheme = problemType === 'classification' ? 'stratified' : 'random';
      warnings.push(`Group validation needs an existing group column; switched to "${validationScheme}".`);
    }
  }
  if (validationScheme === 'time') {
    if (rawTime && columns.has(rawTime) && rawTime !== targetColumn) timeColumn = rawTime;
    else if (fallback.timeColumn) timeColumn = fallback.timeColumn;
    else {
      validationScheme = problemType === 'classification' ? 'stratified' : 'random';
      warnings.push(`Time validation needs an existing date column; switched to "${validationScheme}".`);
    }
  }
  if (validationScheme === 'stratified' && problemType === 'regression') {
    validationScheme = 'random';
    warnings.push('Stratified validation does not apply to regression; switched to "random".');
  }

  const hyperparameterRanges: Record<string, [number, number]> = {};
  if (isRecord(parsed.hyperparameterRanges)) {
    for (const [key, value] of Object.entries(parsed.hyperparameterRanges)) {
      if (!Array.isArray(value) || value.length !== 2) {
        warnings.push(`Hyperparameter range "${key}" was not a [low, high] pair and was ignored.`);
        continue;
      }
      const lo = typeof value[0] === 'number' ? value[0] : Number(value[0]);
      const hi = typeof value[1] === 'number' ? value[1] : Number(value[1]);
      if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
        warnings.push(`Hyperparameter range "${key}" contained non-numeric bounds and was ignored.`);
        continue;
      }
      const bounds = RANGE_BOUNDS[key] ?? [-1e6, 1e6];
      let a = Math.min(Math.max(lo, bounds[0]), bounds[1]);
      let b = Math.min(Math.max(hi, bounds[0]), bounds[1]);
      if (a > b) { const t = a; a = b; b = t; }
      if (a !== lo || b !== hi) {
        warnings.push(`Hyperparameter range "${key}" was clamped from [${lo}, ${hi}] to [${a}, ${b}].`);
      }
      hyperparameterRanges[key] = [a, b];
    }
  }
  if (Object.keys(hyperparameterRanges).length === 0) {
    warnings.push('No usable hyperparameter ranges were given; kept the local ranges.');
    Object.assign(hyperparameterRanges, fallback.hyperparameterRanges);
  }

  let classImbalanceStrategy: ImbalanceStrategy = fallback.classImbalanceStrategy;
  const strategies: ImbalanceStrategy[] = ['none', 'class-weight', 'oversample'];
  if (typeof parsed.classImbalanceStrategy === 'string' && strategies.includes(parsed.classImbalanceStrategy as ImbalanceStrategy)) {
    classImbalanceStrategy = parsed.classImbalanceStrategy as ImbalanceStrategy;
  } else if (parsed.classImbalanceStrategy !== undefined) {
    warnings.push(`classImbalanceStrategy "${String(parsed.classImbalanceStrategy)}" is not valid; kept "${fallback.classImbalanceStrategy}".`);
  }
  if (problemType === 'regression' && classImbalanceStrategy !== 'none') {
    classImbalanceStrategy = 'none';
    warnings.push('Class imbalance strategy does not apply to regression; set to "none".');
  }

  const risks = cleanStringArray(parsed.risks, 20) ?? fallback.risks;
  if (!Array.isArray(parsed.risks)) warnings.push('No risks were given; kept the local risk list.');

  return {
    plan: {
      source: 'cohere',
      problemType,
      targetColumn,
      targetRationale,
      dropColumns,
      leakageWarnings,
      featureEngineering,
      candidateModels,
      primaryMetric,
      validationScheme,
      groupColumn,
      timeColumn,
      hyperparameterRanges,
      classImbalanceStrategy,
      risks,
    },
    warnings,
  };
}

/* ------------------------------------------------------------------ */
/* Cohere API calls                                                    */
/* ------------------------------------------------------------------ */

const COHERE_BASE = 'https://api.cohere.com/v2';

async function coherePost(apiKey: string, path: string, body: unknown): Promise<Record<string, unknown>> {
  const key = apiKey.trim();
  if (!key) {
    throw new Error('No Cohere API key was provided. Add a key in settings, or use the local planner which needs no key.');
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 60000);
  let response: Response;
  try {
    response = await fetch(`${COHERE_BASE}${path}`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${key}`,
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('The Cohere request timed out after 60 seconds. Check your connection and try again, or use the local planner.');
    }
    throw new Error(
      'Could not reach the Cohere API from the browser. This can happen when the network is down or when a direct browser call is blocked (for example by CORS or a firewall); in that case a small serverless proxy that forwards the request may be needed. The local planner still works without any network call.',
    );
  } finally {
    clearTimeout(timer);
  }

  const text = await response.text().catch(() => '');
  if (!response.ok) {
    if (response.status === 401 || response.status === 403) {
      throw new Error('Cohere rejected the API key (HTTP ' + response.status + '). Check the key is correct and active, then try again.');
    }
    if (response.status === 429) {
      throw new Error('Cohere rate limit reached (HTTP 429). Wait a little and try again, or use the local planner.');
    }
    const detail = truncate(text.replace(/\s+/g, ' ').trim(), 300);
    throw new Error(`Cohere request failed (HTTP ${response.status})${detail ? ': ' + detail : ''}.`);
  }
  try {
    const data: unknown = JSON.parse(text);
    if (!isRecord(data)) throw new Error('not an object');
    return data;
  } catch {
    throw new Error('Cohere returned a response that was not valid JSON. Try again, or use the local planner.');
  }
}

function extractChatText(data: Record<string, unknown>): string {
  const message = data.message;
  if (isRecord(message)) {
    const content = message.content;
    if (typeof content === 'string' && content.trim()) return content;
    if (Array.isArray(content)) {
      const parts: string[] = [];
      for (const part of content) {
        if (isRecord(part) && typeof part.text === 'string') parts.push(part.text);
      }
      if (parts.join('').trim()) return parts.join('');
    }
  }
  if (typeof data.text === 'string' && data.text.trim()) return data.text;
  return '';
}

export async function coherePlan(
  apiKey: string,
  model: string,
  ctx: PlanContext,
): Promise<{ plan: TrainingPlan; warnings: string[]; raw: string }> {
  const payload = buildPlanPayload(ctx);
  const data = await coherePost(apiKey, '/chat', {
    model,
    messages: [
      { role: 'system', content: payload.system },
      { role: 'user', content: payload.user },
    ],
    temperature: 0.2,
  });
  const raw = extractChatText(data);
  if (!raw.trim()) {
    throw new Error('Cohere returned an empty response. Try again, or use the local planner.');
  }
  const { plan, warnings } = parsePlanJson(raw, ctx);
  return { plan, warnings, raw };
}

export async function cohereExplain(
  apiKey: string,
  model: string,
  metricsSummary: string,
): Promise<string> {
  const system = [
    'You explain machine learning results to a non-specialist reader.',
    'Use only the numbers and facts in the summary you are given. Never invent, estimate, or round-trip a number that is not in the summary.',
    'If the summary does not contain something, say it was not provided instead of guessing.',
    'Label your reading of the results with the heading "Interpretation:" and keep it separate from the reported numbers.',
    'Do not make causal claims. A metric shows how the model scored on held-out data, not why.',
    'Use short hyphens only, never em dashes. Keep it under 300 words.',
  ].join('\n');
  const data = await coherePost(apiKey, '/chat', {
    model,
    messages: [
      { role: 'system', content: system },
      { role: 'user', content: `Metrics summary:\n${metricsSummary}\n\nExplain what these results mean.` },
    ],
    temperature: 0.2,
  });
  const text = extractChatText(data).trim();
  if (!text) throw new Error('Cohere returned an empty explanation. Try again.');
  return text;
}

export async function cohereEmbed(
  apiKey: string,
  texts: string[],
  model?: string,
): Promise<number[][]> {
  if (texts.length === 0) return [];
  const embedModel = model && model.trim() ? model.trim() : 'embed-v4.0';
  const out: number[][] = [];
  const batchSize = 96;
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize).map((t) => (t.trim() ? t : ' '));
    const data = await coherePost(apiKey, '/embed', {
      model: embedModel,
      texts: batch,
      input_type: 'classification',
      embedding_types: ['float'],
    });
    const embeddings = isRecord(data.embeddings) ? data.embeddings.float : undefined;
    if (!Array.isArray(embeddings) || embeddings.length !== batch.length) {
      throw new Error('Cohere returned embeddings in an unexpected shape. Try again, or check the embedding model name.');
    }
    for (const vector of embeddings) {
      if (!Array.isArray(vector) || !vector.every((v) => typeof v === 'number' && Number.isFinite(v))) {
        throw new Error('Cohere returned an embedding that was not a list of numbers.');
      }
      out.push(vector as number[]);
    }
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Markdown rendering                                                  */
/* ------------------------------------------------------------------ */

function escapePipe(s: string): string {
  return s.replace(/\|/g, '\\|');
}

export function planToMarkdown(plan: TrainingPlan): string {
  const lines: string[] = [];
  lines.push('# Training plan');
  lines.push('');
  lines.push(plan.source === 'cohere'
    ? 'Source: Cohere AI copilot. Every field was validated against the allowed model, metric, and feature-engineering sets and against the actual column names before use.'
    : 'Source: deterministic local planner (rules over column profiles, no network call).');
  lines.push('');
  lines.push(`- Problem type: ${plan.problemType}`);
  lines.push(`- Target column: ${plan.targetColumn}`);
  lines.push(`- Target rationale: ${plan.targetRationale}`);
  lines.push(`- Primary metric: ${plan.primaryMetric}`);
  lines.push(`- Validation: ${plan.validationScheme}` +
    (plan.groupColumn ? ` (group column: ${plan.groupColumn})` : '') +
    (plan.timeColumn ? ` (time column: ${plan.timeColumn})` : ''));
  lines.push(`- Class imbalance strategy: ${plan.classImbalanceStrategy}`);
  lines.push('');
  lines.push('## Columns to drop');
  lines.push('');
  if (plan.dropColumns.length === 0) {
    lines.push('None.');
  } else {
    lines.push('| Column | Reason |');
    lines.push('| --- | --- |');
    for (const d of plan.dropColumns) lines.push(`| ${escapePipe(d.column)} | ${escapePipe(d.reason)} |`);
  }
  lines.push('');
  lines.push('## Leakage warnings');
  lines.push('');
  if (plan.leakageWarnings.length === 0) lines.push('None flagged. That is not a guarantee; still check each feature is known at prediction time.');
  else for (const w of plan.leakageWarnings) lines.push(`- ${w}`);
  lines.push('');
  lines.push('## Feature engineering');
  lines.push('');
  if (plan.featureEngineering.length === 0) lines.push('None planned beyond standard imputation and encoding.');
  else for (const f of plan.featureEngineering) lines.push(`- ${f}`);
  lines.push('');
  lines.push('## Candidate models');
  lines.push('');
  lines.push('| Model | Rationale |');
  lines.push('| --- | --- |');
  for (const m of plan.candidateModels) lines.push(`| ${escapePipe(m.model)} | ${escapePipe(m.rationale)} |`);
  lines.push('');
  lines.push('## Hyperparameter ranges');
  lines.push('');
  const rangeEntries = Object.entries(plan.hyperparameterRanges);
  if (rangeEntries.length === 0) lines.push('None specified.');
  else {
    lines.push('| Parameter | Low | High |');
    lines.push('| --- | --- | --- |');
    for (const [k, v] of rangeEntries) lines.push(`| ${escapePipe(k)} | ${fmt(v[0], 4)} | ${fmt(v[1], 4)} |`);
  }
  lines.push('');
  lines.push('## Risks');
  lines.push('');
  if (plan.risks.length === 0) lines.push('None flagged.');
  else for (const r of plan.risks) lines.push(`- ${r}`);
  lines.push('');
  return lines.join('\n');
}
