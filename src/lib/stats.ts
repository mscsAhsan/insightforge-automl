import type { Cell, ColumnInfo, Row, Task } from './types';

export function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle<T>(arr: T[], rng: () => number): T[] {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export const isMissing = (v: Cell | undefined): boolean =>
  v === null || v === undefined || (typeof v === 'string' && (v.trim() === '' || /^(na|n\/a|null|nan|none|\?)$/i.test(v.trim())));

export const toNumber = (v: Cell | undefined): number | null => {
  if (isMissing(v)) return null;
  const n = typeof v === 'number' ? v : Number(String(v).replace(/,/g, ''));
  return Number.isFinite(n) ? n : null;
};

export function columnsOf(rows: Row[]): string[] {
  const seen = new Set<string>();
  const cols: string[] = [];
  for (const r of rows.slice(0, 200)) for (const k of Object.keys(r)) if (!seen.has(k)) { seen.add(k); cols.push(k); }
  return cols;
}

export function quantile(sorted: number[], q: number): number {
  if (!sorted.length) return NaN;
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return sorted[base + 1] !== undefined ? sorted[base] + rest * (sorted[base + 1] - sorted[base]) : sorted[base];
}

export function mean(xs: number[]): number { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN; }
export function std(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}

export function describeColumns(rows: Row[], cols: string[]): ColumnInfo[] {
  return cols.map((name) => {
    let missing = 0;
    const nums: number[] = [];
    const counts = new Map<string, number>();
    let numericCount = 0; let present = 0;
    for (const r of rows) {
      const v = r[name];
      if (isMissing(v)) { missing++; continue; }
      present++;
      const n = toNumber(v);
      if (n !== null) { numericCount++; nums.push(n); }
      const key = String(v);
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    const kind: 'numeric' | 'categorical' = present > 0 && numericCount / present >= 0.9 ? 'numeric' : 'categorical';
    const base: ColumnInfo = {
      name, kind, missing,
      missingPct: rows.length ? (missing / rows.length) * 100 : 0,
      unique: counts.size,
    };
    if (kind === 'numeric' && nums.length) {
      const s = [...nums].sort((a, b) => a - b);
      const m = mean(nums); const sd = std(nums);
      const q1 = quantile(s, 0.25); const q3 = quantile(s, 0.75); const iqr = q3 - q1;
      base.mean = m; base.median = quantile(s, 0.5); base.std = sd;
      base.min = s[0]; base.max = s[s.length - 1]; base.q1 = q1; base.q3 = q3;
      base.skew = sd > 0 ? mean(nums.map((x) => ((x - m) / sd) ** 3)) : 0;
      base.outliers = nums.filter((x) => x < q1 - 1.5 * iqr || x > q3 + 1.5 * iqr).length;
    } else {
      base.topValues = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([value, count]) => ({ value, count }));
    }
    return base;
  });
}

export function pearson(xs: number[], ys: number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return 0;
  const mx = mean(xs.slice(0, n)); const my = mean(ys.slice(0, n));
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) { num += (xs[i] - mx) * (ys[i] - my); dx += (xs[i] - mx) ** 2; dy += (ys[i] - my) ** 2; }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

/** Correlation matrix over numeric columns (pairwise complete). */
export function correlationMatrix(rows: Row[], infos: ColumnInfo[]): { cols: string[]; matrix: number[][] } {
  const cols = infos.filter((c) => c.kind === 'numeric').map((c) => c.name);
  const series = cols.map((c) => rows.map((r) => toNumber(r[c])));
  const matrix = cols.map((_, i) => cols.map((_, j) => {
    if (i === j) return 1;
    const xs: number[] = []; const ys: number[] = [];
    for (let k = 0; k < rows.length; k++) {
      const a = series[i][k]; const b = series[j][k];
      if (a !== null && b !== null) { xs.push(a); ys.push(b); }
    }
    return pearson(xs, ys);
  }));
  return { cols, matrix };
}

export function detectTask(rows: Row[], target: string, infos: ColumnInfo[]): { task: Task; reason: string } {
  const info = infos.find((c) => c.name === target);
  if (!info) return { task: 'classification', reason: 'No column info yet.' };
  if (info.kind === 'categorical') return { task: 'classification', reason: `"${target}" is categorical with ${info.unique} distinct values.` };
  const vals = rows.map((r) => toNumber(r[target])).filter((v): v is number => v !== null);
  const uniq = new Set(vals);
  const allInt = vals.every((v) => Number.isInteger(v));
  if (uniq.size <= 10 && allInt) return { task: 'classification', reason: `"${target}" has only ${uniq.size} distinct integer values, so it looks like class labels.` };
  if (uniq.size <= 20 && uniq.size / Math.max(vals.length, 1) < 0.05) return { task: 'classification', reason: `"${target}" has few distinct values relative to row count.` };
  return { task: 'regression', reason: `"${target}" is numeric with ${uniq.size} distinct values.` };
}

export const fmt = (n: number | undefined | null, digits = 3): string => {
  if (n === undefined || n === null || !Number.isFinite(n)) return '-';
  if (Math.abs(n) >= 10000) return n.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return n.toFixed(digits).replace(/\.?0+$/, '') || '0';
};
