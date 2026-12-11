// Shared core types and small utilities for InsightForge.
// Data model: a Table is column names plus row arrays of cells.
// Everything in the app (ingestion, audit, cleaning, planning, training,
// prediction, export) speaks this one shape.

export type Cell = string | number | null;
export type Task = 'classification' | 'regression';

export interface Table {
  columns: string[];
  rows: Cell[][];
}

export const MAX_FILE_BYTES = 25 * 1024 * 1024;
export const MAX_ROWS = 100000;
export const MAX_COLS = 200;

export function isMissing(v: Cell | undefined): boolean {
  if (v === null || v === undefined) return true;
  if (typeof v === 'string') {
    const s = v.trim().toLowerCase();
    return s === '' || s === 'na' || s === 'n/a' || s === 'null' || s === 'none' || s === 'nan' || s === '-' || s === '?';
  }
  return Number.isNaN(v);
}

/** Parse a cell as a number, tolerating currency, commas, percent, spaces. */
export function parseNumber(v: Cell | undefined): number | null {
  if (v === null || v === undefined) return null;
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  let s = v.trim();
  if (isMissing(s)) return null;
  let pct = false;
  if (s.endsWith('%')) { pct = true; s = s.slice(0, -1).trim(); }
  s = s.replace(/^(rs\.?|pkr|usd|\$|€|£|¥)\s*/i, '').replace(/\s*(rs\.?|pkr|usd)$/i, '');
  s = s.replace(/,/g, '').replace(/\s+/g, '');
  if (/^\(.*\)$/.test(s)) s = '-' + s.slice(1, -1); // accounting negative
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return null;
  const n = Number(s);
  if (!Number.isFinite(n)) return null;
  return pct ? n / 100 : n;
}

export function looksNumeric(v: Cell | undefined): boolean {
  return parseNumber(v) !== null;
}

const DATE_RES: { re: RegExp; kind: string }[] = [
  { re: /^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?$/, kind: 'ISO' },
  { re: /^\d{4}\/\d{2}\/\d{2}$/, kind: 'Y/m/d' },
  { re: /^\d{1,2}[-/]\d{1,2}[-/]\d{4}$/, kind: 'd/m/Y or m/d/Y' },
  { re: /^\d{1,2}[- ](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[- ]\d{4}$/i, kind: 'd Mon Y' },
  { re: /^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}$/i, kind: 'Mon d, Y' },
];

export function dateKind(v: Cell | undefined): string | null {
  if (typeof v !== 'string') return null;
  const s = v.trim();
  for (const d of DATE_RES) if (d.re.test(s)) return d.kind;
  return null;
}

const MONTHS: Record<string, number> = { jan: 0, feb: 1, mar: 2, apr: 3, may: 4, jun: 5, jul: 6, aug: 7, sep: 8, oct: 9, nov: 10, dec: 11 };

/** Parse a date cell to epoch ms (UTC). Ambiguous d/m vs m/d: day-first
 *  unless first part > 12 is impossible for month, handled by swap logic. */
export function parseDate(v: Cell | undefined): number | null {
  if (typeof v === 'number') return null;
  if (!v) return null;
  const s = String(v).trim();
  let m = s.match(/^(\d{4})-(\d{2})-(\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?$/);
  if (m) return Date.UTC(+m[1], +m[2] - 1, +m[3], +(m[4] ?? 0), +(m[5] ?? 0), +(m[6] ?? 0));
  m = s.match(/^(\d{4})\/(\d{2})\/(\d{2})$/);
  if (m) return Date.UTC(+m[1], +m[2] - 1, +m[3]);
  m = s.match(/^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$/);
  if (m) {
    let a = +m[1], b = +m[2];
    const y = +m[3];
    if (a > 12 && b <= 12) { /* a is day */ }
    else if (b > 12 && a <= 12) { const t = a; a = b; b = t; }
    // default day-first
    if (b < 1 || b > 12 || a < 1 || a > 31) return null;
    return Date.UTC(y, b - 1, a);
  }
  m = s.match(/^(\d{1,2})[- ]([A-Za-z]{3,9})[- ](\d{4})$/);
  if (m && MONTHS[m[2].slice(0, 3).toLowerCase()] !== undefined)
    return Date.UTC(+m[3], MONTHS[m[2].slice(0, 3).toLowerCase()], +m[1]);
  m = s.match(/^([A-Za-z]{3,9}) (\d{1,2}),? (\d{4})$/);
  if (m && MONTHS[m[1].slice(0, 3).toLowerCase()] !== undefined)
    return Date.UTC(+m[3], MONTHS[m[1].slice(0, 3).toLowerCase()], +m[2]);
  return null;
}

export function isoDate(ms: number): string {
  return new Date(ms).toISOString().slice(0, 10);
}

/** Deterministic RNG (mulberry32). */
export function rng(seed: number): () => number {
  let a = seed >>> 0 || 1;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffle<T>(arr: T[], rand: () => number): T[] {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

export function mean(xs: number[]): number {
  return xs.length ? xs.reduce((s, x) => s + x, 0) / xs.length : 0;
}
export function median(xs: number[]): number {
  if (!xs.length) return 0;
  const s = xs.slice().sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}
export function std(xs: number[]): number {
  if (xs.length < 2) return 0;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1));
}
export function quantile(sortedAsc: number[], q: number): number {
  if (!sortedAsc.length) return 0;
  const pos = q * (sortedAsc.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  if (lo === hi) return sortedAsc[lo];
  return sortedAsc[lo] + (sortedAsc[hi] - sortedAsc[lo]) * (pos - lo);
}
export function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}
export function fmt(n: number, digits = 3): string {
  if (!Number.isFinite(n)) return '-';
  if (Math.abs(n) >= 10000) return n.toLocaleString('en-US', { maximumFractionDigits: 0 });
  return n.toFixed(digits).replace(/\.?0+$/, '') || '0';
}
export function pct(n: number, digits = 1): string {
  return (n * 100).toFixed(digits) + '%';
}

export type ColKind = 'numeric' | 'categorical' | 'date' | 'text' | 'boolean' | 'empty';

export interface ColumnProfile {
  name: string;
  index: number;
  kind: ColKind;
  missing: number;
  missingPct: number;
  unique: number;
  uniquePct: number;
  numericShare: number; // share of non-missing that parse as numbers
  dateShare: number;
  mean?: number; median?: number; std?: number; min?: number; max?: number;
  q1?: number; q3?: number; skew?: number; outliers?: number;
  topValues: { value: string; count: number }[];
  examples: string[];
  avgTextLen: number;
}

export function profileColumn(table: Table, index: number): ColumnProfile {
  const name = table.columns[index];
  const vals = table.rows.map((r) => r[index]);
  const nonMissing = vals.filter((v) => !isMissing(v));
  const missing = vals.length - nonMissing.length;
  const counts = new Map<string, number>();
  for (const v of nonMissing) counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
  const nums: number[] = [];
  let dates = 0, bools = 0, textLen = 0;
  for (const v of nonMissing) {
    const n = parseNumber(v);
    if (n !== null) nums.push(n);
    if (dateKind(v)) dates++;
    const s = String(v).trim().toLowerCase();
    if (s === 'true' || s === 'false' || s === 'yes' || s === 'no') bools++;
    textLen += String(v).length;
  }
  const denom = Math.max(1, nonMissing.length);
  const numericShare = nums.length / denom;
  const dateShare = dates / denom;
  const avgTextLen = textLen / denom;
  let kind: ColKind = 'categorical';
  if (nonMissing.length === 0) kind = 'empty';
  else if (dateShare >= 0.8) kind = 'date';
  else if (numericShare >= 0.85) kind = 'numeric';
  else if (bools / denom >= 0.9 && counts.size <= 4) kind = 'boolean';
  else if (avgTextLen > 40 || (counts.size / denom > 0.7 && avgTextLen > 18)) kind = 'text';
  const topValues = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8)
    .map(([value, count]) => ({ value, count }));
  const p: ColumnProfile = {
    name, index, kind, missing, missingPct: vals.length ? missing / vals.length : 0,
    unique: counts.size, uniquePct: denom ? counts.size / denom : 0,
    numericShare, dateShare, topValues,
    examples: nonMissing.slice(0, 4).map((v) => String(v)),
    avgTextLen,
  };
  if (nums.length) {
    const sorted = nums.slice().sort((a, b) => a - b);
    const m = mean(nums), sd = std(nums);
    p.mean = m; p.median = median(nums); p.std = sd;
    p.min = sorted[0]; p.max = sorted[sorted.length - 1];
    p.q1 = quantile(sorted, 0.25); p.q3 = quantile(sorted, 0.75);
    p.skew = sd > 0 ? mean(nums.map((x) => ((x - m) / sd) ** 3)) : 0;
    const iqr = (p.q3 ?? 0) - (p.q1 ?? 0);
    p.outliers = iqr > 0 ? nums.filter((x) => x < (p.q1 ?? 0) - 1.5 * iqr || x > (p.q3 ?? 0) + 1.5 * iqr).length : 0;
  }
  return p;
}

export function profileTable(table: Table): ColumnProfile[] {
  return table.columns.map((_, i) => profileColumn(table, i));
}

export function cloneTable(t: Table): Table {
  return { columns: t.columns.slice(), rows: t.rows.map((r) => r.slice()) };
}

export function tableToCsv(t: Table): string {
  const esc = (v: Cell) => {
    if (v === null || v === undefined) return '';
    const s = String(v);
    return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  };
  return [t.columns.map(esc).join(','), ...t.rows.map((r) => r.map(esc).join(','))].join('\n');
}

export function download(name: string, content: string, type = 'text/plain'): void {
  const blob = new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
