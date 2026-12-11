import type { ColumnInfo, TrainOutput } from './types';
import { fmt } from './stats';

export interface InsightContext {
  datasetName: string;
  nRows: number;
  infos: ColumnInfo[];
  target: string;
  correlations: { cols: string[]; matrix: number[][] };
  output: TrainOutput | null;
}

/**
 * Rule-grounded analyst: every sentence is generated only from computed
 * statistics and metrics. There is no LLM and no external API involved.
 */
export function generateInsights(ctx: InsightContext): string[] {
  const out: string[] = [];
  const { infos, nRows } = ctx;
  out.push(`Dataset "${ctx.datasetName}" has ${nRows.toLocaleString()} rows and ${infos.length} columns (${infos.filter((c) => c.kind === 'numeric').length} numeric, ${infos.filter((c) => c.kind === 'categorical').length} categorical).`);

  const missing = infos.filter((c) => c.missingPct > 0).sort((a, b) => b.missingPct - a.missingPct);
  if (missing.length) {
    out.push(`Missing values: ${missing.slice(0, 3).map((c) => `${c.name} ${fmt(c.missingPct, 1)}%`).join(', ')}${missing.length > 3 ? ` and ${missing.length - 3} more column(s)` : ''}. The pipeline imputes numeric columns with the training median and categorical columns with the training mode.`);
  } else {
    out.push('No missing values were found in any column.');
  }

  const skewed = infos.filter((c) => c.kind === 'numeric' && Math.abs(c.skew ?? 0) > 1).sort((a, b) => Math.abs(b.skew!) - Math.abs(a.skew!));
  if (skewed.length) out.push(`Strongly skewed numeric columns (|skew| > 1): ${skewed.slice(0, 3).map((c) => `${c.name} (skew ${fmt(c.skew, 2)})`).join(', ')}. Tree-based models handle skew naturally; linear models may benefit from a log transform before upload.`);

  const outCols = infos.filter((c) => (c.outliers ?? 0) > 0).sort((a, b) => (b.outliers ?? 0) - (a.outliers ?? 0));
  if (outCols.length) out.push(`IQR outliers are most common in ${outCols[0].name} (${outCols[0].outliers} values outside 1.5 x IQR). They are kept in training - check whether they are data errors or genuine extremes.`);

  // Strongest correlation with a numeric target, and strongest pair overall.
  const { cols, matrix } = ctx.correlations;
  const ti = cols.indexOf(ctx.target);
  if (ti >= 0) {
    const ranked = cols.map((c, i) => ({ c, r: matrix[ti][i] })).filter((x) => x.c !== ctx.target).sort((a, b) => Math.abs(b.r) - Math.abs(a.r));
    if (ranked.length) out.push(`Strongest linear correlation with target "${ctx.target}": ${ranked[0].c} (r = ${fmt(ranked[0].r, 3)}). Correlation is linear only - tree models can still use features with r near 0.`);
  }
  let bestPair: { a: string; b: string; r: number } | null = null;
  for (let i = 0; i < cols.length; i++) for (let j = i + 1; j < cols.length; j++) {
    if (!bestPair || Math.abs(matrix[i][j]) > Math.abs(bestPair.r)) bestPair = { a: cols[i], b: cols[j], r: matrix[i][j] };
  }
  if (bestPair && Math.abs(bestPair.r) > 0.85) {
    out.push(`Multicollinearity warning: ${bestPair.a} and ${bestPair.b} correlate at r = ${fmt(bestPair.r, 3)}. Linear coefficients for these two will be unstable; consider dropping one or using Ridge.`);
  }

  const o = ctx.output;
  if (o) {
    const best = o.results.find((r) => r.id === o.bestModelId)!;
    const primary = o.task === 'classification' ? `macro F1 ${fmt(best.metrics.f1, 3)} (accuracy ${fmt(best.metrics.accuracy, 3)})` : `R2 ${fmt(best.metrics.r2, 3)} (RMSE ${fmt(best.metrics.rmse, 3)})`;
    out.push(`Best model on the held-out test set (${o.nTest.toLocaleString()} rows): ${best.name} with ${primary}.`);
    if (best.cvScore !== null) out.push(`${best.name} cross-validation score is ${fmt(best.cvScore, 3)} +/- ${fmt(best.cvStd ?? 0, 3)} on the training split, which estimates how stable that result is across data folds.`);
    if (o.classBalance && o.classBalance.length > 1) {
      const sorted = [...o.classBalance].sort((a, b) => b.count - a.count);
      const ratio = sorted[0].count / Math.max(sorted[sorted.length - 1].count, 1);
      out.push(`Class balance: ${sorted.map((c) => `${c.label} ${c.count.toLocaleString()}`).join(', ')} (majority/minority ratio ${fmt(ratio, 2)}). ${ratio > 3 ? 'This imbalance means accuracy alone is misleading - compare macro F1 and the confusion matrix.' : 'Classes are reasonably balanced.'}`);
    }
    const imp = best.importance.filter((i) => i.drop > 0);
    if (imp.length) out.push(`Permutation importance (test-set metric drop when shuffled): ${imp.slice(0, 3).map((i) => `${i.feature} (${fmt(i.drop, 3)})`).join(', ')}. Features near 0 add little beyond the others.`);
    const useless = best.importance.filter((i) => i.drop <= 0.0005);
    if (useless.length) out.push(`${useless.length} feature(s) show no measurable permutation importance for ${best.name} (${useless.slice(0, 4).map((i) => i.feature).join(', ')}${useless.length > 4 ? ', ...' : ''}). Feature selection or dropping them may simplify the model.`);
    for (const w of o.warnings) out.push(`Note: ${w}`);
  } else {
    out.push('Train models in the Train tab to unlock model-based insights (best model, importance, cross-validation).');
  }
  return out;
}

/** Small deterministic question parser over computed results. */
export function answerQuestion(qRaw: string, ctx: InsightContext): string {
  const q = qRaw.toLowerCase().trim();
  const o = ctx.output;
  const best = o?.results.find((r) => r.id === o.bestModelId);
  const has = (...words: string[]) => words.some((w) => q.includes(w));

  if (has('most important', 'important feature', 'top feature', 'key feature', 'which feature')) {
    if (!best) return 'Train a model first - feature importance is computed from the trained model on the test set (permutation importance).';
    const top = best.importance.slice(0, 3);
    return `For ${best.name}, permutation importance ranks: ${top.map((i) => `${i.feature} (drop ${fmt(i.drop, 3)})`).join(', ')}. Shuffling the top feature hurts the test metric most.`;
  }
  if (has('accuracy', 'f1', 'score', 'performance', 'how good', 'rmse', 'r2', 'r-squared', 'error')) {
    if (!o || !best) return 'No model has been trained yet. Use the Train tab, then ask again.';
    const all = o.results.map((r) => o.task === 'classification'
      ? `${r.name}: accuracy ${fmt(r.metrics.accuracy, 3)}, macro F1 ${fmt(r.metrics.f1, 3)}${r.metrics.rocAuc !== undefined ? `, ROC-AUC ${fmt(r.metrics.rocAuc, 3)}` : ''}`
      : `${r.name}: R2 ${fmt(r.metrics.r2, 3)}, RMSE ${fmt(r.metrics.rmse, 3)}, MAE ${fmt(r.metrics.mae, 3)}`).join('; ');
    return `Test-set results - ${all}. Best by ${o.task === 'classification' ? 'macro F1' : 'R2'}: ${best.name}.`;
  }
  if (has('best model', 'which model', 'recommend')) {
    if (!o || !best) return 'Train at least one model first, then I can compare them on the held-out test set.';
    return `${best.name} is best on the test set (${o.task === 'classification' ? `macro F1 ${fmt(best.metrics.f1, 3)}` : `R2 ${fmt(best.metrics.r2, 3)}`})${best.cvScore !== null ? ` with cross-validation ${fmt(best.cvScore, 3)} +/- ${fmt(best.cvStd ?? 0, 3)}` : ''}. Check the Results tab for the full comparison before deciding.`;
  }
  if (has('missing', 'null', 'empty values')) {
    const missing = ctx.infos.filter((c) => c.missingPct > 0);
    if (!missing.length) return 'There are no missing values in this dataset.';
    return `Missing values by column: ${missing.map((c) => `${c.name} ${fmt(c.missingPct, 1)}% (${c.missing} rows)`).join(', ')}. Training imputes median (numeric) / mode (categorical) from the training split only.`;
  }
  if (has('correlat')) {
    const { cols, matrix } = ctx.correlations;
    const mentioned = cols.filter((c) => q.includes(c.toLowerCase()));
    if (mentioned.length >= 2) {
      const r = matrix[cols.indexOf(mentioned[0])][cols.indexOf(mentioned[1])];
      return `Pearson correlation between ${mentioned[0]} and ${mentioned[1]} is r = ${fmt(r, 3)} (pairwise complete rows).`;
    }
    const ti = cols.indexOf(ctx.target);
    if (ti >= 0) {
      const ranked = cols.map((c, i) => ({ c, r: matrix[ti][i] })).filter((x) => x.c !== ctx.target).sort((a, b) => Math.abs(b.r) - Math.abs(a.r)).slice(0, 3);
      return `Top linear correlations with "${ctx.target}": ${ranked.map((x) => `${x.c} r = ${fmt(x.r, 3)}`).join(', ')}.`;
    }
    return `Target "${ctx.target}" is not numeric, so Pearson correlation with it is not defined. After training, use permutation importance instead - ask "which feature is most important".`;
  }
  if (has('outlier')) {
    const cols = ctx.infos.filter((c) => (c.outliers ?? 0) > 0).sort((a, b) => (b.outliers ?? 0) - (a.outliers ?? 0));
    if (!cols.length) return 'No IQR outliers (outside 1.5 x IQR) were found in numeric columns.';
    return `IQR outlier counts: ${cols.map((c) => `${c.name} ${c.outliers}`).join(', ')}.`;
  }
  if (has('rows', 'columns', 'size', 'shape', 'how many')) {
    return `The dataset has ${ctx.nRows.toLocaleString()} rows and ${ctx.infos.length} columns. Target is "${ctx.target}".${o ? ` Last training used ${o.nTrain.toLocaleString()} train / ${o.nTest.toLocaleString()} test rows.` : ''}`;
  }
  if (has('class balance', 'imbalance', 'distribution of target', 'target distribution')) {
    if (o?.classBalance) return `Class counts: ${o.classBalance.map((c) => `${c.label} ${c.count.toLocaleString()}`).join(', ')}.`;
    const info = ctx.infos.find((c) => c.name === ctx.target);
    if (info?.topValues) return `Top values of "${ctx.target}": ${info.topValues.map((t) => `${t.value} ${t.count.toLocaleString()}`).join(', ')}.`;
    return `"${ctx.target}" is numeric - see its mean/median/std in the Explore tab.`;
  }
  // Column-specific stat question, e.g. "mean of age" / "what is tenure_months"
  const colMention = ctx.infos.find((c) => q.includes(c.name.toLowerCase()));
  if (colMention) {
    const c = colMention;
    if (c.kind === 'numeric') return `${c.name}: mean ${fmt(c.mean)}, median ${fmt(c.median)}, std ${fmt(c.std)}, min ${fmt(c.min)}, max ${fmt(c.max)}, skew ${fmt(c.skew, 2)}, missing ${fmt(c.missingPct, 1)}%, ${c.outliers} IQR outliers.`;
    return `${c.name}: categorical, ${c.unique} distinct values, missing ${fmt(c.missingPct, 1)}%. Top values: ${(c.topValues ?? []).map((t) => `${t.value} (${t.count})`).join(', ')}.`;
  }
  return 'I answer only from computed statistics and metrics (no LLM). Try: "which feature is most important", "what is the accuracy", "missing values", "correlation with target", "outliers", "class balance", "best model", or ask about a column by name, e.g. "mean of ' + (ctx.infos[0]?.name ?? 'age') + '".';
}
