// Data quality audit and user-approved cleaning for InsightForge.
//
// The audit only inspects and proposes. It never modifies the table.
// Cleaning happens exclusively in applyCleaning, and only for operation
// ids the user approved.

import {
  cloneTable,
  dateKind,
  isMissing,
  isoDate,
  median,
  parseDate,
  parseNumber,
  profileTable,
  quantile,
} from './core';
import type { Cell, ColumnProfile, Table } from './core';

export interface AuditIssue { id: string; column: string | null; severity: 'high'|'medium'|'low'; title: string; detail: string; affected: number }
export type CleanOpKind = 'trim'|'normalize-categories'|'parse-numbers'|'parse-dates'|'dedupe'|'drop-column'|'impute-median'|'impute-mode'|'drop-rows-missing'|'clip-outliers'|'flag-outliers'|'fix-headers'|'type-conflicts-to-null';
export interface CleanOp { id: string; kind: CleanOpKind; column: string | null; title: string; reason: string; affected: number; risk: 'low'|'medium'|'high'; defaultApproved: boolean; mapping?: Record<string,string> }
export interface AuditReport { issues: AuditIssue[]; ops: CleanOp[]; duplicateRows: number; qualityScore: number; summary: string }
export interface CleanResult { table: Table; applied: { op: CleanOp; changedCells: number; removedRows: number }[]; log: string[] }

type Severity = AuditIssue['severity'];

const LEAK_WORDS = ['outcome', 'result', 'final', 'after', 'cancelled', 'refund', 'leak'];
const NUMBER_AS_TEXT = /[$€£¥,]|\d\s*%|\b(?:rs\.?|pkr|usd)\b|^\s*\(.*\)\s*$/i;

function slug(s: string): string {
  return s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '') || 'table';
}

function nameTokens(name: string): string[] {
  return name
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

function isIdName(name: string): boolean {
  const tokens = nameTokens(name);
  return tokens.some((t) => t === 'id' || t === 'code' || t === 'key' || t === 'uuid' || t === 'guid' || t === 'identifier');
}

function leakWordInName(name: string): string | null {
  const lower = name.toLowerCase();
  if (lower.includes('churned_date') || lower.includes('churned-date') || lower.includes('churned date')) {
    return 'churned_date';
  }
  const tokens = nameTokens(name);
  for (const w of LEAK_WORDS) if (tokens.includes(w)) return w;
  return null;
}

function rowKey(row: Cell[]): string {
  return row.map((v) => (v === null ? 'n:' : typeof v === 'number' ? `d:${v}` : `s:${v}`)).join('');
}

function normalizeLabel(v: string): string {
  return v.trim().toLowerCase().replace(/\s+/g, ' ');
}

function levenshtein(a: string, b: string): number {
  if (a === b) return 0;
  const prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = tmp;
    }
  }
  return prev[b.length];
}

function nearDuplicate(a: string, b: string): boolean {
  if (a === b) return false;
  // Labels that differ in their digits (city1 vs city2, grade_1 vs
  // grade_2) are distinct categories, not spelling variants.
  const digitsA = a.match(/\d+/g)?.join(',') ?? '';
  const digitsB = b.match(/\d+/g)?.join(',') ?? '';
  if (digitsA !== digitsB) return false;
  const minLen = Math.min(a.length, b.length);
  const maxLen = Math.max(a.length, b.length);
  if (minLen < 3) return false;
  // Prefix variants such as "cat" / "cats" or "yes" / "yess".
  if ((a.startsWith(b) || b.startsWith(a)) && maxLen - minLen <= 2) return true;
  // Simple normalized edit similarity.
  const dist = levenshtein(a, b);
  return dist <= 2 && 1 - dist / maxLen >= 0.8;
}

function pearson(xs: number[], ys: number[]): number | null {
  const n = xs.length;
  if (n < 8) return null;
  const mx = xs.reduce((s, x) => s + x, 0) / n;
  const my = ys.reduce((s, y) => s + y, 0) / n;
  let sxy = 0;
  let sxx = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxy += dx * dy;
    sxx += dx * dx;
    syy += dy * dy;
  }
  if (sxx === 0 || syy === 0) return null;
  return sxy / Math.sqrt(sxx * syy);
}

function pctText(share: number): string {
  return `${(share * 100).toFixed(1)}%`;
}

export function auditTable(table: Table, target?: string | null): AuditReport {
  const issues: AuditIssue[] = [];
  const ops: CleanOp[] = [];
  const nRows = table.rows.length;
  const nCols = table.columns.length;
  const profiles = profileTable(table);
  const targetIndex = target ? table.columns.indexOf(target) : -1;

  let issueSeq = 0;
  let opSeq = 0;

  const addIssue = (
    column: string | null,
    severity: Severity,
    title: string,
    detail: string,
    affected: number,
  ): void => {
    issueSeq += 1;
    issues.push({
      id: `issue-${issueSeq}-${slug(column ?? 'table')}-${slug(title)}`,
      column,
      severity,
      title,
      detail,
      affected,
    });
  };

  // Operation ids encode the column index (kind:index:seq) so that
  // applyCleaning can still find the right column when two columns share
  // a name or a header is blank. Ops built elsewhere fall back to a
  // lookup by column name.
  const addOp = (op: Omit<CleanOp, 'id'>, columnIndex: number | null): CleanOp => {
    const existing = ops.find((o) => o.kind === op.kind && o.column === op.column &&
      o.id.split(':')[1] === String(columnIndex ?? -1));
    if (existing) {
      if (!existing.reason.includes(op.reason)) existing.reason = `${existing.reason} ${op.reason}`;
      existing.affected = Math.max(existing.affected, op.affected);
      return existing;
    }
    opSeq += 1;
    const full: CleanOp = { ...op, id: `${op.kind}:${columnIndex ?? -1}:${opSeq}` };
    ops.push(full);
    return full;
  };

  const proposeDropColumn = (p: ColumnProfile, reason: string, affected: number): void => {
    if (p.index === targetIndex) return; // never propose dropping the target
    addOp({
      kind: 'drop-column',
      column: p.name,
      title: `Drop column "${p.name}"`,
      reason,
      affected,
      risk: 'high',
      defaultApproved: false,
    }, p.index);
  };

  if (nRows === 0 || nCols === 0) {
    addIssue(null, 'high', 'Empty table',
      `The table has ${nRows} rows and ${nCols} columns, so there is nothing to model yet.`, 0);
  }

  // ---- Headers: blank, whitespace-padded, duplicated ----
  const seenHeader = new Map<string, number>();
  let blankHeaders = 0;
  let duplicateHeaders = 0;
  let paddedHeaders = 0;
  table.columns.forEach((name) => {
    if (name.trim() === '') blankHeaders += 1;
    else if (name !== name.trim()) paddedHeaders += 1;
    const key = normalizeLabel(name);
    if (key !== '') {
      if (seenHeader.has(key)) duplicateHeaders += 1;
      else seenHeader.set(key, 1);
    }
  });
  if (blankHeaders > 0 || duplicateHeaders > 0 || paddedHeaders > 0) {
    const parts: string[] = [];
    if (blankHeaders > 0) parts.push(`${blankHeaders} blank header(s)`);
    if (duplicateHeaders > 0) parts.push(`${duplicateHeaders} duplicated header(s)`);
    if (paddedHeaders > 0) parts.push(`${paddedHeaders} header(s) padded with whitespace`);
    addIssue(null, duplicateHeaders > 0 ? 'medium' : 'low', 'Header problems',
      `Found ${parts.join(', ')}. Blank or repeated names make columns ambiguous to reference.`,
      blankHeaders + duplicateHeaders + paddedHeaders);
    addOp({
      kind: 'fix-headers',
      column: null,
      title: 'Fix column headers',
      reason: 'Renames blank headers to col_n, gives duplicated headers a _2, _3 suffix, and trims padded headers. No data cells change.',
      affected: blankHeaders + duplicateHeaders + paddedHeaders,
      risk: 'low',
      defaultApproved: true,
    }, null);
  }

  // ---- Exact duplicate rows and empty rows ----
  const seenRows = new Set<string>();
  let duplicateRows = 0;
  let emptyRows = 0;
  for (const row of table.rows) {
    const key = rowKey(row);
    if (seenRows.has(key)) duplicateRows += 1;
    else seenRows.add(key);
    if (row.every((v) => isMissing(v))) emptyRows += 1;
  }
  if (duplicateRows > 0) {
    addIssue(null, nRows > 0 && duplicateRows / nRows > 0.05 ? 'medium' : 'low',
      'Exact duplicate rows',
      `${duplicateRows} row(s) are exact copies of an earlier row (${pctText(nRows ? duplicateRows / nRows : 0)} of the table). Duplicates overweight those records in training and can leak across a train/test split.`,
      duplicateRows);
    addOp({
      kind: 'dedupe',
      column: null,
      title: 'Remove exact duplicate rows',
      reason: `Keeps the first copy of each row and removes ${duplicateRows} exact duplicate(s).`,
      affected: duplicateRows,
      risk: 'low',
      defaultApproved: true,
    }, null);
  }
  if (emptyRows > 0) {
    addIssue(null, 'medium', 'Empty rows',
      `${emptyRows} row(s) have no value in any column.`,
      emptyRows);
    addOp({
      kind: 'drop-rows-missing',
      column: null,
      title: 'Drop completely empty rows',
      reason: `Removes ${emptyRows} row(s) that are empty in every column. Note: imputation runs before row drops, so if imputation is also approved it may fill these rows first and this drop then finds none left.`,
      affected: emptyRows,
      risk: 'low',
      defaultApproved: true,
    }, null);
  }

  // ---- Per-column checks ----
  for (const p of profiles) {
    const vals = table.rows.map((r) => r[p.index]);
    const nonMissing = vals.filter((v) => !isMissing(v));
    const isTarget = p.index === targetIndex;

    // Empty column.
    if (nonMissing.length === 0 && nRows > 0) {
      addIssue(p.name, 'high', 'Empty column',
        `Column "${p.name}" has no values at all (${p.missing} missing of ${nRows}). It carries no signal.`,
        p.missing);
      proposeDropColumn(p, 'The column is completely empty, so dropping it loses no information.', p.missing);
      continue;
    }

    // Missing values, with impute and drop-rows as alternatives.
    if (p.missing > 0) {
      const severity: Severity = p.missingPct > 0.4 ? 'high' : p.missingPct > 0.1 ? 'medium' : 'low';
      addIssue(p.name, severity, 'Missing values',
        `Column "${p.name}" is missing ${p.missing} of ${nRows} values (${pctText(p.missingPct)}).` +
          (p.missingPct > 0.4 ? ' More than 40% missing - imputation would invent most of this column.' : ''),
        p.missing);
      const numericish = p.kind === 'numeric' || (p.numericShare >= 0.5 && p.kind !== 'date');
      if (numericish) {
        addOp({
          kind: 'impute-median',
          column: p.name,
          title: `Impute missing "${p.name}" with the median`,
          reason: `Fills ${p.missing} missing value(s) with the column median${p.median !== undefined ? ` (${p.median})` : ''}. Alternative to dropping those rows - approve one of the two; if both are approved, imputation runs first and the drop then finds no missing values left in this column.`,
          affected: p.missing,
          risk: p.missingPct > 0.4 ? 'high' : p.missingPct > 0.1 ? 'medium' : 'low',
          defaultApproved: p.missingPct <= 0.4,
        }, p.index);
      } else {
        const mode = p.topValues[0];
        addOp({
          kind: 'impute-mode',
          column: p.name,
          title: `Impute missing "${p.name}" with the mode`,
          reason: `Fills ${p.missing} missing value(s) with the most frequent value${mode ? ` ("${mode.value}")` : ''}. Alternative to dropping those rows - approve one of the two; if both are approved, imputation runs first and the drop then finds no missing values left in this column.`,
          affected: p.missing,
          risk: p.missingPct > 0.4 ? 'high' : p.missingPct > 0.1 ? 'medium' : 'low',
          defaultApproved: p.missingPct <= 0.4,
        }, p.index);
      }
      addOp({
        kind: 'drop-rows-missing',
        column: p.name,
        title: `Drop rows missing "${p.name}"`,
        reason: `Removes the ${p.missing} row(s) where "${p.name}" is missing. Alternative to imputation - approve one of the two; if both are approved, imputation runs first and this drop then finds no missing values left in this column.`,
        affected: p.missing,
        risk: p.missingPct > 0.1 ? 'high' : 'medium',
        defaultApproved: false,
      }, p.index);
    }

    // Constant / near-constant.
    const topShare = nonMissing.length && p.topValues[0] ? p.topValues[0].count / nonMissing.length : 0;
    if (p.unique <= 1 && nonMissing.length > 0) {
      addIssue(p.name, 'medium', 'Constant column',
        `Column "${p.name}" has a single value ("${p.topValues[0]?.value ?? ''}") in all ${nonMissing.length} non-missing rows. It cannot help a model separate anything.`,
        nonMissing.length);
      proposeDropColumn(p, 'The column is constant, so it carries no signal.', nonMissing.length);
    } else if (topShare >= 0.95) {
      addIssue(p.name, 'low', 'Near-constant column',
        `Column "${p.name}" is "${p.topValues[0].value}" in ${pctText(topShare)} of non-missing rows (${p.unique} distinct values). It is close to constant and may add noise rather than signal.`,
        p.topValues[0].count);
      proposeDropColumn(p, 'The column is near-constant (one value in at least 95% of rows).', nonMissing.length);
    }

    // ID-like columns.
    let sequential = false;
    if (p.numericShare >= 0.95 && nonMissing.length >= 5) {
      // Plain integers only - currency or percent text that happens to
      // form a consecutive run is a measurement, not an identifier.
      const plainIntegers = nonMissing.every((v) =>
        (typeof v === 'number' && Number.isInteger(v)) ||
        (typeof v === 'string' && /^[+-]?\d+$/.test(v.trim())));
      const nums = nonMissing.map((v) => parseNumber(v)).filter((x): x is number => x !== null);
      if (plainIntegers && nums.length === nonMissing.length) {
        const sorted = [...new Set(nums)].sort((a, b) => a - b);
        const consecutive = sorted.length > 1 &&
          sorted[sorted.length - 1] - sorted[0] === sorted.length - 1;
        let stepOne = 0;
        for (let i = 1; i < nums.length; i++) if (nums[i] - nums[i - 1] === 1) stepOne += 1;
        const rowOrderSequential = nums.length > 1 && stepOne / (nums.length - 1) >= 0.95;
        sequential = consecutive && (sorted[0] === 0 || sorted[0] === 1 || rowOrderSequential);
      }
    }
    if (!isTarget && p.uniquePct > 0.95 && nonMissing.length >= 5 && (isIdName(p.name) || sequential)) {
      addIssue(p.name, 'medium', 'ID-like column',
        `Column "${p.name}" is ${pctText(p.uniquePct)} unique (${p.unique} distinct values in ${nonMissing.length} rows)` +
          (sequential ? ' and its values form a consecutive integer sequence' : ' and its name looks like an identifier') +
          '. Identifiers memorize rows instead of generalizing and should normally not be model features.',
        nonMissing.length);
      proposeDropColumn(p, 'The column looks like a row identifier, not a predictive feature.', nonMissing.length);
    }

    // Numbers stored as text (currency, commas, percent, accounting).
    let numbersAsText = 0;
    for (const v of nonMissing) {
      if (typeof v === 'string' && NUMBER_AS_TEXT.test(v) && parseNumber(v) !== null) numbersAsText += 1;
    }
    if (numbersAsText > 0) {
      addIssue(p.name, 'low', 'Numbers stored as text',
        `${numbersAsText} value(s) in "${p.name}" are numbers written as text with currency symbols, thousands commas, percent signs, or accounting brackets. They will be treated as categories until parsed.`,
        numbersAsText);
      addOp({
        kind: 'parse-numbers',
        column: p.name,
        title: `Parse numbers in "${p.name}"`,
        reason: `Converts ${numbersAsText} currency/comma/percent string(s) to real numbers. Percent values become fractions, so 12% becomes 0.12.`,
        affected: numbersAsText,
        risk: 'low',
        defaultApproved: true,
      }, p.index);
    }

    // Type conflicts in a mostly-numeric column.
    if (p.kind !== 'date' && p.numericShare >= 0.7 && p.numericShare < 1) {
      const conflicts = nonMissing.filter((v) => parseNumber(v) === null);
      if (conflicts.length > 0) {
        const examples = [...new Set(conflicts.map((v) => String(v)))].slice(0, 4)
          .map((v) => `"${v}"`).join(', ');
        addIssue(p.name, conflicts.length / Math.max(1, nonMissing.length) > 0.1 ? 'medium' : 'low',
          'Type conflicts in numeric column',
          `Column "${p.name}" is ${pctText(p.numericShare)} numeric but ${conflicts.length} value(s) do not parse as numbers (for example ${examples}). Mixed types usually mean data-entry errors or sentinel codes.`,
          conflicts.length);
        addOp({
          kind: 'type-conflicts-to-null',
          column: p.name,
          title: `Set non-numeric values in "${p.name}" to missing`,
          reason: `Replaces ${conflicts.length} non-numeric value(s) in this mostly-numeric column with missing, so they can then be imputed or dropped. The original text is lost, so check the examples first.`,
          affected: conflicts.length,
          risk: 'medium',
          defaultApproved: false,
        }, p.index);
      }
    }

    // Whitespace-padded values.
    let padded = 0;
    for (const v of vals) {
      if (typeof v === 'string' && v !== v.trim() && !isMissing(v)) padded += 1;
    }
    if (padded > 0) {
      addIssue(p.name, 'low', 'Whitespace-padded values',
        `${padded} value(s) in "${p.name}" have leading or trailing whitespace, which splits one category into several.`,
        padded);
      addOp({
        kind: 'trim',
        column: p.name,
        title: `Trim whitespace in "${p.name}"`,
        reason: `Removes leading and trailing whitespace from ${padded} value(s).`,
        affected: padded,
        risk: 'low',
        defaultApproved: true,
      }, p.index);
    }

    // Inconsistent categories: case/whitespace variants and near-duplicates.
    if ((p.kind === 'categorical' || p.kind === 'boolean') && p.unique >= 2) {
      const variantCounts = new Map<string, number>();
      for (const v of nonMissing) {
        if (typeof v !== 'string') continue;
        variantCounts.set(v, (variantCounts.get(v) ?? 0) + 1);
      }
      // Group original variants by their normalized label.
      const byNormalized = new Map<string, string[]>();
      for (const variant of variantCounts.keys()) {
        const key = normalizeLabel(variant);
        const group = byNormalized.get(key);
        if (group) group.push(variant);
        else byNormalized.set(key, [variant]);
      }
      // Union-find over normalized labels to cluster near-duplicates.
      const labels = [...byNormalized.keys()];
      const parent = new Map<string, string>(labels.map((l) => [l, l]));
      const find = (x: string): string => {
        let root = x;
        while (parent.get(root) !== root) root = parent.get(root) as string;
        return root;
      };
      let nearPairs = 0;
      if (labels.length <= 300) {
        for (let i = 0; i < labels.length; i++) {
          for (let j = i + 1; j < labels.length; j++) {
            if (nearDuplicate(labels[i], labels[j])) {
              nearPairs += 1;
              parent.set(find(labels[i]), find(labels[j]));
            }
          }
        }
      }
      const clusters = new Map<string, string[]>();
      for (const label of labels) {
        const root = find(label);
        const cluster = clusters.get(root);
        if (cluster) cluster.push(label);
        else clusters.set(root, [label]);
      }
      const mapping: Record<string, string> = {};
      const clusterDescriptions: string[] = [];
      let affectedCells = 0;
      for (const clusterLabels of clusters.values()) {
        const variants = clusterLabels.flatMap((l) => byNormalized.get(l) ?? []);
        if (variants.length < 2) continue;
        // Canonical form is the most frequent spelling, with whitespace
        // cleaned up so a padded variant never becomes the standard.
        // Counts are aggregated over spellings that clean up to the same
        // form; ties prefer the shorter form, then alphabetical order.
        const cleanedCounts = new Map<string, number>();
        for (const variant of variants) {
          const cleaned = variant.trim().replace(/\s+/g, ' ');
          cleanedCounts.set(cleaned, (cleanedCounts.get(cleaned) ?? 0) + (variantCounts.get(variant) ?? 0));
        }
        const canonical = [...cleanedCounts.keys()].sort((a, b) => {
          const byCount = (cleanedCounts.get(b) ?? 0) - (cleanedCounts.get(a) ?? 0);
          if (byCount !== 0) return byCount;
          if (a.length !== b.length) return a.length - b.length;
          return a < b ? -1 : 1;
        })[0];
        for (const variant of variants) {
          if (variant !== canonical) {
            mapping[variant] = canonical;
            affectedCells += variantCounts.get(variant) ?? 0;
          }
        }
        if (clusterDescriptions.length < 4) {
          clusterDescriptions.push(variants.map((v) => `"${v}"`).join(' / '));
        }
      }
      if (Object.keys(mapping).length > 0) {
        addIssue(p.name, 'medium', 'Inconsistent category labels',
          `Column "${p.name}" spells the same categories several ways (${clusterDescriptions.join('; ')}). ` +
            'Variants that differ only by case or whitespace, and near-duplicate labels, are treated as separate categories until merged.',
          affectedCells);
        addOp({
          kind: 'normalize-categories',
          column: p.name,
          title: `Normalize category labels in "${p.name}"`,
          reason: `Rewrites ${affectedCells} cell(s) to the most frequent spelling of each category, using the variant-to-canonical mapping attached to this operation.` +
            (nearPairs > 0 ? ' The mapping also merges near-duplicate labels, so review it before approving.' : ''),
          affected: affectedCells,
          risk: nearPairs > 0 ? 'medium' : 'low',
          defaultApproved: nearPairs === 0,
          mapping,
        }, p.index);
      }
    }

    // Date formats.
    const formatCounts = new Map<string, number>();
    let nonIsoDates = 0;
    for (const v of nonMissing) {
      const kind = dateKind(v);
      if (kind) {
        formatCounts.set(kind, (formatCounts.get(kind) ?? 0) + 1);
        const ms = parseDate(v);
        if (ms !== null && typeof v === 'string' && v.trim() !== isoDate(ms)) nonIsoDates += 1;
      }
    }
    if (formatCounts.size >= 2 && p.dateShare >= 0.5) {
      const formats = [...formatCounts.entries()].map(([k, c]) => `${k} (${c})`).join(', ');
      addIssue(p.name, 'medium', 'Multiple date formats',
        `Column "${p.name}" mixes ${formatCounts.size} date formats: ${formats}. Mixed formats sort and parse inconsistently, and day/month order can be misread.`,
        [...formatCounts.values()].reduce((s, c) => s + c, 0));
    } else if (formatCounts.size === 1 && nonIsoDates > 0 && p.dateShare >= 0.8) {
      addIssue(p.name, 'low', 'Non-ISO date format',
        `Column "${p.name}" uses the ${[...formatCounts.keys()][0]} format rather than ISO yyyy-mm-dd. Standardizing avoids day/month ambiguity downstream.`,
        nonIsoDates);
    }
    if (nonIsoDates > 0 && p.dateShare >= 0.5) {
      addOp({
        kind: 'parse-dates',
        column: p.name,
        title: `Convert "${p.name}" to ISO dates`,
        reason: `Rewrites ${nonIsoDates} date value(s) as ISO yyyy-mm-dd. Ambiguous day/month values are read day-first, and any time-of-day part is dropped.`,
        affected: nonIsoDates,
        risk: formatCounts.size >= 2 ? 'medium' : 'low',
        defaultApproved: true,
      }, p.index);
    }

    // IQR outliers in numeric columns.
    if (p.kind === 'numeric' && p.outliers !== undefined && p.outliers > 0 &&
        p.q1 !== undefined && p.q3 !== undefined) {
      const iqr = p.q3 - p.q1;
      const lo = p.q1 - 1.5 * iqr;
      const hi = p.q3 + 1.5 * iqr;
      const share = p.outliers / Math.max(1, nonMissing.length);
      addIssue(p.name, share > 0.05 ? 'medium' : 'low', 'Outliers (IQR rule)',
        `${p.outliers} value(s) in "${p.name}" fall outside the IQR fences [${lo.toFixed(3)}, ${hi.toFixed(3)}] (${pctText(share)} of non-missing values). They may be real extremes or entry errors.`,
        p.outliers);
      addOp({
        kind: 'clip-outliers',
        column: p.name,
        title: `Clip outliers in "${p.name}" to the IQR fences`,
        reason: `Winsorizes ${p.outliers} outlier value(s) to the fences [${lo.toFixed(3)}, ${hi.toFixed(3)}]. Alternative to flagging them - clipping changes the data, flagging only marks it.`,
        affected: p.outliers,
        risk: 'medium',
        defaultApproved: false,
      }, p.index);
      addOp({
        kind: 'flag-outliers',
        column: p.name,
        title: `Flag outliers in "${p.name}"`,
        reason: `Adds a "${p.name}_outlier" 0/1 column marking the ${p.outliers} value(s) outside the IQR fences. The original values stay untouched. Alternative to clipping.`,
        affected: p.outliers,
        risk: 'low',
        defaultApproved: true,
      }, p.index);
    }

    // High-cardinality categorical.
    if (p.kind === 'categorical' && p.unique > 50) {
      addIssue(p.name, 'medium', 'High-cardinality categorical',
        `Column "${p.name}" has ${p.unique} distinct categories across ${nonMissing.length} non-missing rows. One-hot encoding it would add ${p.unique} sparse columns; consider grouping rare levels or target/frequency encoding at modelling time.`,
        p.unique);
    }

    // Leakage suspect by name.
    if (!isTarget) {
      const word = leakWordInName(p.name);
      if (word) {
        addIssue(p.name, 'medium', 'Possible leakage (column name)',
          `Column "${p.name}" contains "${word}", which suggests it may only be known after the outcome. This is a suspect only - verify the value exists at prediction time before using it as a feature.`,
          nonMissing.length);
        proposeDropColumn(p, `The name suggests post-outcome information ("${word}"). Drop it if it is not available at prediction time.`, nonMissing.length);
      }
    }
  }

  // ---- Target checks: imbalance and leakage by correlation ----
  if (target) {
    if (targetIndex < 0) {
      addIssue(null, 'high', 'Target column not found',
        `The selected target "${target}" is not a column in this table.`, 0);
    } else {
      const tp = profiles[targetIndex];
      const targetVals = table.rows.map((r) => r[targetIndex]).filter((v) => !isMissing(v));
      const counts = new Map<string, number>();
      for (const v of targetVals) counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
      const categoricalTarget =
        tp.kind === 'categorical' || tp.kind === 'boolean' || (counts.size >= 2 && counts.size <= 10);
      if (categoricalTarget && counts.size >= 2 && targetVals.length > 0) {
        const sortedCounts = [...counts.entries()].sort((a, b) => b[1] - a[1]);
        const minority = sortedCounts[sortedCounts.length - 1];
        const minorityShare = minority[1] / targetVals.length;
        const balancedShare = 1 / counts.size;
        if (minorityShare < 0.5 * balancedShare) {
          const ratio = minorityShare / balancedShare;
          addIssue(target, ratio < 0.2 ? 'high' : ratio < 0.35 ? 'medium' : 'low',
            'Target class imbalance',
            `Target "${target}" has ${counts.size} classes; the smallest, "${minority[0]}", is only ${minority[1]} of ${targetVals.length} rows (${pctText(minorityShare)}). Distribution: ` +
              sortedCounts.slice(0, 6).map(([v, c]) => `"${v}" ${c}`).join(', ') +
              '. Use stratified splits and class weighting or resampling at modelling time - no cleaning operation fixes imbalance.',
            minority[1]);
        }
      }

      // Numeric encoding of the target for correlation screening.
      let targetNums: (number | null)[] | null = null;
      if (tp.numericShare >= 0.85) {
        targetNums = table.rows.map((r) => parseNumber(r[targetIndex]));
      } else if (counts.size === 2) {
        const classes = [...counts.keys()].sort();
        targetNums = table.rows.map((r) => {
          const v = r[targetIndex];
          return isMissing(v) ? null : String(v) === classes[1] ? 1 : 0;
        });
      }
      if (targetNums) {
        for (const p of profiles) {
          if (p.index === targetIndex || p.numericShare < 0.85) continue;
          const xs: number[] = [];
          const ys: number[] = [];
          table.rows.forEach((row, i) => {
            const x = parseNumber(row[p.index]);
            const y = targetNums ? targetNums[i] : null;
            if (x !== null && y !== null) {
              xs.push(x);
              ys.push(y);
            }
          });
          const r = pearson(xs, ys);
          if (r !== null && Math.abs(r) > 0.98) {
            addIssue(p.name, 'medium', 'Possible leakage (near-perfect correlation)',
              `Column "${p.name}" correlates with target "${target}" at r = ${r.toFixed(3)} over ${xs.length} paired rows. A feature this close to the target is often derived from the outcome - suspect only, verify it is known at prediction time.`,
              xs.length);
            proposeDropColumn(p, `Near-perfect correlation with the target (r = ${r.toFixed(3)}) suggests leakage. Drop it if it is derived from the outcome.`, xs.length);
          }
        }
      }
    }
  }

  // Quality score formula: start at 100 and subtract a per-issue penalty
  // (high 10, medium 5, low 2), with penalties sorted largest first and
  // each subsequent penalty scaled by 0.85^i so that many small issues
  // cannot drive the score below what a few serious ones would. The
  // result is rounded and clamped to 0-100. An empty table scores 0.
  const penalties = issues
    .map((i) => (i.severity === 'high' ? 10 : i.severity === 'medium' ? 5 : 2))
    .sort((a, b) => b - a);
  let deduction = 0;
  penalties.forEach((penalty, i) => {
    deduction += penalty * Math.pow(0.85, i);
  });
  const qualityScore = nRows === 0 || nCols === 0
    ? 0
    : Math.max(0, Math.min(100, Math.round(100 - deduction)));

  const severityRank: Record<Severity, number> = { high: 0, medium: 1, low: 2 };
  issues.sort((a, b) => severityRank[a.severity] - severityRank[b.severity] || b.affected - a.affected);

  const high = issues.filter((i) => i.severity === 'high').length;
  const medium = issues.filter((i) => i.severity === 'medium').length;
  const low = issues.filter((i) => i.severity === 'low').length;
  const summary =
    `${nRows} rows x ${nCols} columns. Quality score ${qualityScore}/100. ` +
    `${issues.length} issue(s) found (${high} high, ${medium} medium, ${low} low), ` +
    `including ${duplicateRows} exact duplicate row(s). ` +
    `${ops.length} cleaning operation(s) proposed - nothing is changed until you approve operations.`;

  return { issues, ops, duplicateRows, qualityScore, summary };
}

// Safe application order: headers first so later ops see stable names,
// then text normalization, parsing, conflict removal, imputation,
// outlier handling, row removal, and column drops last so column
// indices stay valid throughout.
const OP_ORDER: Record<CleanOpKind, number> = {
  'fix-headers': 0,
  'trim': 1,
  'normalize-categories': 2,
  'parse-numbers': 3,
  'parse-dates': 4,
  'type-conflicts-to-null': 5,
  'impute-median': 6,
  'impute-mode': 6,
  'clip-outliers': 7,
  'flag-outliers': 8,
  'dedupe': 9,
  'drop-rows-missing': 10,
  'drop-column': 11,
};

export function applyCleaning(table: Table, ops: CleanOp[], approvedIds: Set<string>): CleanResult {
  const work = cloneTable(table);
  // Normalize ragged rows to the header width on the copy only.
  work.rows = work.rows.map((row) => {
    const copy = row.slice(0, work.columns.length);
    while (copy.length < work.columns.length) copy.push(null);
    return copy;
  });
  const originalColumns = table.columns.slice();
  const log: string[] = [];
  const applied: CleanResult['applied'] = [];
  const dropColumnIndices = new Set<number>();

  const seenIds = new Set<string>();
  const approved = ops
    .filter((op) => approvedIds.has(op.id) && !seenIds.has(op.id) && (seenIds.add(op.id), true))
    .map((op, i) => ({ op, i }))
    .sort((a, b) => OP_ORDER[a.op.kind] - OP_ORDER[b.op.kind] || a.i - b.i)
    .map((entry) => entry.op);

  const resolveColumn = (op: CleanOp): number => {
    if (op.column === null) return -1;
    const match = op.id.match(/^[^:]+:(-?\d+):\d+$/);
    if (match) {
      const idx = Number(match[1]);
      if (idx >= 0 && idx < originalColumns.length && originalColumns[idx] === op.column) return idx;
    }
    return work.columns.indexOf(op.column);
  };

  for (const op of approved) {
    let changedCells = 0;
    let removedRows = 0;
    const colIdx = resolveColumn(op);
    const needsColumn = op.column !== null;

    if (needsColumn && colIdx < 0) {
      log.push(`Skipped "${op.title}": column "${op.column}" was not found.`);
      applied.push({ op, changedCells: 0, removedRows: 0 });
      continue;
    }

    switch (op.kind) {
      case 'fix-headers': {
        const seen = new Set<string>();
        work.columns = work.columns.map((name, i) => {
          let next = name.trim() === '' ? `col_${i + 1}` : name.trim();
          if (seen.has(normalizeLabel(next))) {
            let suffix = 2;
            while (seen.has(normalizeLabel(`${next}_${suffix}`))) suffix += 1;
            next = `${next}_${suffix}`;
          }
          seen.add(normalizeLabel(next));
          if (next !== name) changedCells += 1;
          return next;
        });
        log.push(`Fixed headers: renamed ${changedCells} header(s) (blank names become col_n, duplicates get a _2 suffix).`);
        break;
      }
      case 'trim': {
        const targets = colIdx >= 0 ? [colIdx] : work.columns.map((_, i) => i);
        for (const row of work.rows) {
          for (const c of targets) {
            const v = row[c];
            if (typeof v === 'string' && v !== v.trim()) {
              row[c] = v.trim() === '' ? null : v.trim();
              changedCells += 1;
            }
          }
        }
        log.push(`Trimmed whitespace${op.column ? ` in "${op.column}"` : ''}: ${changedCells} cell(s) changed.`);
        break;
      }
      case 'normalize-categories': {
        const mapping = op.mapping ?? {};
        // Also index by trimmed variant so the op still works when a
        // trim operation ran first and removed the padding the audit saw.
        const lookup = new Map<string, string>();
        for (const [variant, canonical] of Object.entries(mapping)) {
          lookup.set(variant, canonical);
          if (!lookup.has(variant.trim())) lookup.set(variant.trim(), canonical.trim());
        }
        if (lookup.size === 0) {
          log.push(`Skipped "${op.title}": the operation carries no category mapping.`);
          break;
        }
        for (const row of work.rows) {
          const v = row[colIdx];
          if (typeof v === 'string') {
            const canonical = lookup.get(v) ?? lookup.get(v.trim());
            if (canonical !== undefined && canonical !== v) {
              row[colIdx] = canonical;
              changedCells += 1;
            }
          }
        }
        log.push(`Normalized categories in "${op.column}": ${changedCells} cell(s) rewritten to their canonical label.`);
        break;
      }
      case 'parse-numbers': {
        for (const row of work.rows) {
          const v = row[colIdx];
          if (typeof v === 'string' && NUMBER_AS_TEXT.test(v)) {
            const n = parseNumber(v);
            if (n !== null) {
              row[colIdx] = n;
              changedCells += 1;
            }
          }
        }
        log.push(`Parsed numbers in "${op.column}": ${changedCells} currency/comma/percent string(s) converted to numbers (percent values become fractions).`);
        break;
      }
      case 'parse-dates': {
        for (const row of work.rows) {
          const v = row[colIdx];
          if (typeof v === 'string' && dateKind(v) !== null) {
            const ms = parseDate(v);
            if (ms !== null) {
              const iso = isoDate(ms);
              if (iso !== v.trim()) {
                row[colIdx] = iso;
                changedCells += 1;
              }
            }
          }
        }
        log.push(`Converted dates in "${op.column}" to ISO yyyy-mm-dd: ${changedCells} cell(s) changed.`);
        break;
      }
      case 'type-conflicts-to-null': {
        const nonMissing = work.rows.map((r) => r[colIdx]).filter((v) => !isMissing(v));
        const numericShare = nonMissing.length
          ? nonMissing.filter((v) => parseNumber(v) !== null).length / nonMissing.length
          : 0;
        if (numericShare < 0.5) {
          log.push(`Skipped "${op.title}": "${op.column}" is no longer mostly numeric (${pctText(numericShare)}), so nulling its text values would destroy the column.`);
          break;
        }
        for (const row of work.rows) {
          const v = row[colIdx];
          if (!isMissing(v) && parseNumber(v) === null) {
            row[colIdx] = null;
            changedCells += 1;
          }
        }
        log.push(`Set type conflicts in "${op.column}" to missing: ${changedCells} non-numeric cell(s) nulled.`);
        break;
      }
      case 'impute-median': {
        const nums = work.rows
          .map((r) => parseNumber(r[colIdx]))
          .filter((x): x is number => x !== null);
        if (nums.length === 0) {
          log.push(`Skipped "${op.title}": "${op.column}" has no numeric values to take a median from.`);
          break;
        }
        const fill = median(nums);
        for (const row of work.rows) {
          if (isMissing(row[colIdx])) {
            row[colIdx] = fill;
            changedCells += 1;
          }
        }
        log.push(`Imputed missing "${op.column}" with the median (${fill}): ${changedCells} cell(s) filled.`);
        break;
      }
      case 'impute-mode': {
        const counts = new Map<string, { value: Cell; count: number; firstSeen: number }>();
        work.rows.forEach((row, i) => {
          const v = row[colIdx];
          if (isMissing(v)) return;
          const key = `${typeof v}:${String(v)}`;
          const entry = counts.get(key);
          if (entry) entry.count += 1;
          else counts.set(key, { value: v, count: 1, firstSeen: i });
        });
        const mode = [...counts.values()].sort((a, b) => b.count - a.count || a.firstSeen - b.firstSeen)[0];
        if (!mode) {
          log.push(`Skipped "${op.title}": "${op.column}" has no values to take a mode from.`);
          break;
        }
        for (const row of work.rows) {
          if (isMissing(row[colIdx])) {
            row[colIdx] = mode.value;
            changedCells += 1;
          }
        }
        log.push(`Imputed missing "${op.column}" with the mode ("${String(mode.value)}"): ${changedCells} cell(s) filled.`);
        break;
      }
      case 'clip-outliers':
      case 'flag-outliers': {
        const nums = work.rows
          .map((r) => parseNumber(r[colIdx]))
          .filter((x): x is number => x !== null)
          .sort((a, b) => a - b);
        const q1 = quantile(nums, 0.25);
        const q3 = quantile(nums, 0.75);
        const iqr = q3 - q1;
        const lo = q1 - 1.5 * iqr;
        const hi = q3 + 1.5 * iqr;
        if (op.kind === 'clip-outliers') {
          if (iqr === 0) {
            log.push(`Skipped "${op.title}": the IQR of "${op.column}" is zero, so there are no fences to clip to.`);
            break;
          }
          for (const row of work.rows) {
            const n = parseNumber(row[colIdx]);
            if (n !== null && (n < lo || n > hi)) {
              row[colIdx] = n < lo ? lo : hi;
              changedCells += 1;
            }
          }
          log.push(`Clipped outliers in "${op.column}" to the IQR fences [${lo.toFixed(3)}, ${hi.toFixed(3)}]: ${changedCells} cell(s) winsorized.`);
        } else {
          let flagName = `${work.columns[colIdx]}_outlier`;
          let suffix = 2;
          while (work.columns.includes(flagName)) {
            flagName = `${work.columns[colIdx]}_outlier_${suffix}`;
            suffix += 1;
          }
          let flagged = 0;
          work.columns.push(flagName);
          for (const row of work.rows) {
            const n = parseNumber(row[colIdx]);
            const isOutlier = iqr > 0 && n !== null && (n < lo || n > hi) ? 1 : 0;
            if (isOutlier === 1) flagged += 1;
            row.push(isOutlier);
            changedCells += 1;
          }
          log.push(`Flagged outliers in "${op.column}": added "${flagName}" with ${flagged} row(s) marked 1 (${changedCells} new cell(s)).`);
        }
        break;
      }
      case 'dedupe': {
        const seen = new Set<string>();
        const kept: Cell[][] = [];
        for (const row of work.rows) {
          const key = rowKey(row);
          if (seen.has(key)) removedRows += 1;
          else {
            seen.add(key);
            kept.push(row);
          }
        }
        work.rows = kept;
        log.push(`Removed exact duplicate rows: ${removedRows} row(s) removed, first copy of each row kept.`);
        break;
      }
      case 'drop-rows-missing': {
        const beforeCount = work.rows.length;
        work.rows = work.rows.filter((row) =>
          colIdx >= 0 ? !isMissing(row[colIdx]) : !row.every((v) => isMissing(v)));
        removedRows = beforeCount - work.rows.length;
        log.push(colIdx >= 0
          ? `Dropped rows missing "${op.column}": ${removedRows} row(s) removed.`
          : `Dropped completely empty rows: ${removedRows} row(s) removed.`);
        break;
      }
      case 'drop-column': {
        if (dropColumnIndices.has(colIdx)) {
          log.push(`Column "${op.column}" was already marked for dropping; skipped the duplicate request.`);
          break;
        }
        dropColumnIndices.add(colIdx);
        changedCells = work.rows.length;
        log.push(`Dropped column "${work.columns[colIdx]}": ${changedCells} cell(s) removed with it.`);
        break;
      }
    }

    applied.push({ op, changedCells, removedRows });
  }

  if (dropColumnIndices.size > 0) {
    work.columns = work.columns.filter((_, i) => !dropColumnIndices.has(i));
    work.rows = work.rows.map((row) => row.filter((_, i) => !dropColumnIndices.has(i)));
  }

  if (approved.length === 0) {
    log.push('No cleaning operations were approved, so the table is unchanged.');
  } else {
    log.push(
      `Cleaning finished: ${table.rows.length} x ${table.columns.length} became ` +
      `${work.rows.length} x ${work.columns.length} after ${applied.length} approved operation(s).`,
    );
  }

  return { table: work, applied, log };
}

function mdEscape(s: string): string {
  return s.replace(/\|/g, '\\|').replace(/`/g, "'");
}

export function cleaningLogMarkdown(fileName: string, before: Table, result: CleanResult): string {
  const lines: string[] = [];
  lines.push(`# Cleaning log - ${mdEscape(fileName)}`);
  lines.push('');
  lines.push(`- Before: ${before.rows.length} rows x ${before.columns.length} columns`);
  lines.push(`- After: ${result.table.rows.length} rows x ${result.table.columns.length} columns`);
  lines.push(`- Operations applied: ${result.applied.length} (only user-approved operations run)`);
  lines.push('');
  if (result.applied.length > 0) {
    lines.push('| Operation | Kind | Column | Changed cells | Removed rows |');
    lines.push('| --- | --- | --- | ---: | ---: |');
    for (const entry of result.applied) {
      lines.push(
        `| ${mdEscape(entry.op.title)} | ${entry.op.kind} | ${entry.op.column ? mdEscape(entry.op.column) : '-'} | ${entry.changedCells} | ${entry.removedRows} |`,
      );
    }
    lines.push('');
  } else {
    lines.push('No operations were approved, so the data is unchanged.');
    lines.push('');
  }
  if (result.log.length > 0) {
    lines.push('## Details');
    lines.push('');
    for (const line of result.log) lines.push(`- ${mdEscape(line)}`);
    lines.push('');
  }
  return lines.join('\n');
}
