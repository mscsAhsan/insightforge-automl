// Universal data ingestion for InsightForge.
//
// Every supported source (delimited text, spreadsheets, JSON, PDF, image
// OCR, Parquet, HTML tables, pasted text) is converted into the shared
// Table shape from core.ts, together with honest warnings and a parse
// confidence estimate whose basis is stated in confidenceNote.
//
// Heavy parsers (SheetJS, pdf.js, Tesseract, hyparquet) are loaded with
// dynamic import() so they only download when a file of that kind is used.

import Papa from 'papaparse';
import {
  MAX_COLS,
  MAX_FILE_BYTES,
  MAX_ROWS,
  isMissing,
  parseNumber,
  type Cell,
  type Table,
} from './core';

export interface IngestResult {
  table: Table;
  format: string; // e.g. 'CSV', 'TSV', 'TXT (semicolon)', 'Excel XLSX', 'JSON', 'JSONL', 'PDF table', 'PDF text', 'Image OCR', 'Parquet', 'Pasted text'
  fileName: string;
  warnings: string[];
  rawPreview: string; // first ~2000 chars of raw/extracted text
  sheets?: string[]; // for spreadsheets
  activeSheet?: string;
  confidence: number; // 0..1 parse confidence estimate with honest basis
  confidenceNote: string;
}

export const ACCEPTED_EXTENSIONS: string[] = [
  '.csv', '.tsv', '.txt',
  '.xlsx', '.xls', '.ods',
  '.json', '.jsonl', '.ndjson',
  '.pdf',
  '.png', '.jpg', '.jpeg', '.webp', '.bmp',
  '.parquet', '.pq',
  '.html', '.htm',
];

type ProgressFn = (msg: string, frac?: number) => void;

const PREVIEW_CHARS = 2000;
const MAX_PDF_PAGES = 50;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

function extOf(fileName: string): string {
  const base = fileName.split(/[\\/]/).pop() ?? fileName;
  const dot = base.lastIndexOf('.');
  return dot > 0 ? base.slice(dot).toLowerCase() : '';
}

function preview(text: string): string {
  return text.length > PREVIEW_CHARS ? text.slice(0, PREVIEW_CHARS) : text;
}

function clamp01(n: number): number {
  return Math.min(1, Math.max(0, n));
}

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

/**
 * Convert one raw value into a Cell.
 * - null / undefined / empty string become null.
 * - Dates become ISO strings (date only when the time is exactly midnight UTC).
 * - BigInts become numbers when safely representable, else strings.
 * - Booleans become 'true' / 'false' strings (Cell has no boolean).
 * - Nested objects and arrays become JSON strings, so nothing is silently lost.
 * - Plain numeric strings become numbers only when convertNumericStrings is
 *   set (delimited text, PDF, OCR, HTML). Currency and percent strings stay
 *   strings on purpose, so the audit step can flag them. Leading-zero codes
 *   such as 00123 also stay strings, so identifiers are not mangled.
 */
function coerceCell(value: unknown, convertNumericStrings: boolean): Cell {
  if (value === null || value === undefined) return null;
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'bigint') {
    return value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER)
      ? Number(value)
      : value.toString();
  }
  if (value instanceof Date) {
    if (Number.isNaN(value.getTime())) return null;
    const iso = value.toISOString();
    return iso.endsWith('T00:00:00.000Z') ? iso.slice(0, 10) : iso;
  }
  if (value instanceof Uint8Array) {
    try {
      return new TextDecoder('utf-8', { fatal: true }).decode(value);
    } catch {
      return Array.from(value.slice(0, 64), (b) => b.toString(16).padStart(2, '0')).join(' ');
    }
  }
  if (typeof value === 'object') {
    try {
      return JSON.stringify(value, (_k, v: unknown) => (typeof v === 'bigint' ? v.toString() : v));
    } catch {
      return String(value);
    }
  }
  const s = String(value).trim();
  if (s === '') return null;
  if (convertNumericStrings && isPlainNumber(s)) return Number(s);
  return s;
}

function isPlainNumber(s: string): boolean {
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(s)) return false;
  if (/^[+-]?0\d/.test(s)) return false; // leading-zero code, keep as text
  const digits = s.replace(/[^0-9]/g, '');
  if (digits.length > 15 && !/[.eE]/.test(s)) return false; // long ID, keep exact
  return Number.isFinite(Number(s));
}

/** Apply the row and column caps, warning about anything truncated. */
function capTable(table: Table, warnings: string[]): Table {
  let { columns, rows } = table;
  if (columns.length > MAX_COLS) {
    warnings.push(
      `Truncated to the first ${MAX_COLS} columns (${columns.length - MAX_COLS} dropped).`,
    );
    columns = columns.slice(0, MAX_COLS);
    rows = rows.map((r) => r.slice(0, MAX_COLS));
  }
  if (rows.length > MAX_ROWS) {
    warnings.push(
      `Truncated to the first ${MAX_ROWS.toLocaleString('en-US')} rows (${(rows.length - MAX_ROWS).toLocaleString('en-US')} dropped).`,
    );
    rows = rows.slice(0, MAX_ROWS);
  }
  return { columns, rows };
}

/** Warn about blank or duplicate header names. They are kept as-is here;
 *  the cleaning step is responsible for fixing them. */
function warnAboutHeaders(columns: string[], warnings: string[]): void {
  const blank = columns.filter((c) => c.trim() === '').length;
  if (blank > 0) {
    warnings.push(`${blank} column header${blank === 1 ? ' is' : 's are'} blank. Kept as-is - fix them in the cleaning step.`);
  }
  const seen = new Map<string, number>();
  for (const c of columns) {
    const key = c.trim().toLowerCase();
    if (key) seen.set(key, (seen.get(key) ?? 0) + 1);
  }
  const dupes = [...seen.entries()].filter(([, n]) => n > 1).map(([name]) => name);
  if (dupes.length > 0) {
    warnings.push(`Duplicate column header${dupes.length === 1 ? '' : 's'}: ${dupes.slice(0, 5).join(', ')}. Kept as-is - fix them in the cleaning step.`);
  }
}

// ---------------------------------------------------------------------------
// Header detection and table building from raw row arrays
// ---------------------------------------------------------------------------

/**
 * Heuristic header detection. A first row looks like a header when its cells
 * are mostly distinct non-numeric strings and the rows below it differ in
 * kind (numeric cells appear below string headers, or the header cells are
 * short labels unlike the data below).
 */
function detectHeader(rows: unknown[][]): boolean {
  if (rows.length < 2) return false;
  const first = rows[0].map((v) => (v === null || v === undefined ? '' : String(v).trim()));
  const nonEmpty = first.filter((s) => s !== '');
  if (nonEmpty.length === 0) return false;
  if (nonEmpty.length < Math.ceil(first.length / 2)) return false;

  const distinct = new Set(nonEmpty.map((s) => s.toLowerCase())).size;
  const distinctShare = distinct / nonEmpty.length;
  const numericShare = nonEmpty.filter((s) => parseNumber(s) !== null).length / nonEmpty.length;
  if (distinctShare < 0.8 || numericShare > 0.34) return false;

  // Compare each column: header string above mostly-numeric data is strong
  // evidence. Count how many columns show that pattern.
  const sample = rows.slice(1, 51);
  let typeMismatchCols = 0;
  let checkedCols = 0;
  for (let c = 0; c < first.length; c++) {
    if (!first[c] || parseNumber(first[c]) !== null) continue;
    const below = sample
      .map((r) => r[c])
      .filter((v) => v !== null && v !== undefined && String(v).trim() !== '');
    if (below.length === 0) continue;
    checkedCols++;
    const numericBelow = below.filter((v) => parseNumber(v as Cell) !== null).length;
    if (numericBelow / below.length >= 0.6) typeMismatchCols++;
  }
  if (checkedCols > 0 && typeMismatchCols / checkedCols >= 0.4) return true;

  // All-text table: accept as header when the first row cells are short
  // label-like strings, distinct, and none of them reappear as data values
  // in the same column below (a real first data row often would not repeat
  // either, so this stays a heuristic - the user can override hasHeader).
  const labelLike = nonEmpty.every((s) => s.length <= 40 && !/[.!?]$/.test(s));
  if (!labelLike) return false;
  let reappears = 0;
  for (let c = 0; c < first.length; c++) {
    if (!first[c]) continue;
    const head = first[c].toLowerCase();
    if (sample.some((r) => String(r[c] ?? '').trim().toLowerCase() === head)) reappears++;
  }
  return reappears === 0;
}

interface BuildOptions {
  hasHeader?: boolean;
  convertNumericStrings: boolean;
  /** When true, a missing hasHeader override means "assume header" (spreadsheets). */
  defaultHeader?: boolean;
}

/**
 * Turn raw row arrays into a Table: drop fully blank rows, normalise ragged
 * rows to the most common width (padding with null, truncating extras, with
 * a warning), decide on a header row, coerce cells, and apply caps.
 */
function buildTable(rawRows: unknown[][], warnings: string[], opts: BuildOptions): Table {
  const rows = rawRows.filter(
    (r) => Array.isArray(r) && r.some((v) => v !== null && v !== undefined && String(v).trim() !== ''),
  );
  const blankDropped = rawRows.length - rows.length;
  if (blankDropped > 0) {
    warnings.push(`Skipped ${blankDropped} blank row${blankDropped === 1 ? '' : 's'}.`);
  }
  if (rows.length === 0) return { columns: [], rows: [] };

  // Most common row width wins; ties go to the wider row so data is kept.
  const widthCounts = new Map<number, number>();
  for (const r of rows) widthCounts.set(r.length, (widthCounts.get(r.length) ?? 0) + 1);
  let width = 0;
  let bestCount = -1;
  for (const [w, n] of widthCounts) {
    if (n > bestCount || (n === bestCount && w > width)) {
      width = w;
      bestCount = n;
    }
  }
  if (width === 0) return { columns: [], rows: [] };

  let ragged = 0;
  const normalised = rows.map((r) => {
    if (r.length !== width) ragged++;
    const out = r.slice(0, width);
    while (out.length < width) out.push(null);
    return out;
  });
  if (ragged > 0) {
    warnings.push(
      `${ragged} ragged row${ragged === 1 ? '' : 's'} padded or truncated to ${width} columns.`,
    );
  }

  const hasHeader = opts.hasHeader ?? (opts.defaultHeader ? true : detectHeader(normalised));
  let columns: string[];
  let dataRows: unknown[][];
  if (hasHeader) {
    columns = normalised[0].map((v) => (v === null || v === undefined ? '' : String(v).trim()));
    dataRows = normalised.slice(1);
    warnAboutHeaders(columns, warnings);
  } else {
    columns = Array.from({ length: width }, (_v, i) => `col_${i + 1}`);
    dataRows = normalised;
  }

  const table: Table = {
    columns,
    rows: dataRows.map((r) => r.map((v) => coerceCell(v, opts.convertNumericStrings))),
  };
  return capTable(table, warnings);
}

/** Build a Table from an array of record objects (JSON, JSONL, Parquet).
 *  Nested plain objects are flattened one level with dot keys; deeper
 *  structures become JSON strings via coerceCell. */
function tableFromRecords(
  records: Record<string, unknown>[],
  warnings: string[],
  convertNumericStrings: boolean,
): Table {
  const columns: string[] = [];
  const seen = new Set<string>();
  let flattened = 0;
  let stringified = 0;

  const flatRows: Map<string, unknown>[] = records.map((rec) => {
    const flat = new Map<string, unknown>();
    for (const [key, value] of Object.entries(rec)) {
      if (value !== null && typeof value === 'object' && !Array.isArray(value) && !(value instanceof Date) && !(value instanceof Uint8Array)) {
        flattened++;
        for (const [subKey, subValue] of Object.entries(value as Record<string, unknown>)) {
          const col = `${key}.${subKey}`;
          if (subValue !== null && typeof subValue === 'object') stringified++;
          flat.set(col, subValue);
          if (!seen.has(col)) { seen.add(col); columns.push(col); }
        }
      } else {
        if (Array.isArray(value)) stringified++;
        flat.set(key, value);
        if (!seen.has(key)) { seen.add(key); columns.push(key); }
      }
    }
    return flat;
  });

  if (flattened > 0) {
    warnings.push(`Flattened ${flattened} nested object${flattened === 1 ? '' : 's'} one level with dot keys (for example address.city).`);
  }
  if (stringified > 0) {
    warnings.push(`${stringified} nested array or deep object value${stringified === 1 ? '' : 's'} kept as JSON text in a single cell.`);
  }

  const table: Table = {
    columns,
    rows: flatRows.map((flat) =>
      columns.map((c) => coerceCell(flat.has(c) ? flat.get(c) : null, convertNumericStrings)),
    ),
  };
  return capTable(table, warnings);
}

// ---------------------------------------------------------------------------
// Delimited text (CSV / TSV / TXT / pasted text / OCR output)
// ---------------------------------------------------------------------------

const DELIMITERS: { char: string; name: string }[] = [
  { char: ',', name: 'comma' },
  { char: ';', name: 'semicolon' },
  { char: '\t', name: 'tab' },
  { char: '|', name: 'pipe' },
];

/** Count occurrences of a delimiter in one line, ignoring quoted sections. */
function countOutsideQuotes(line: string, delim: string): number {
  let count = 0;
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') i++; // escaped quote
      else inQuotes = !inQuotes;
    } else if (ch === delim && !inQuotes) {
      count++;
    }
  }
  return count;
}

interface DelimiterGuess {
  char: string;
  name: string;
  /** Share of sampled lines that use the modal delimiter count. */
  consistency: number;
  columns: number;
}

/**
 * Sniff the delimiter by scoring consistency across the first lines: a good
 * delimiter appears the same number of times on most lines. The file
 * extension breaks ties (tab for .tsv, comma for .csv).
 */
function sniffDelimiter(text: string, ext: string): DelimiterGuess | null {
  const lines = text
    .split(/\r\n|\r|\n/)
    .filter((l) => l.trim() !== '')
    .slice(0, 25);
  if (lines.length === 0) return null;

  let best: (DelimiterGuess & { score: number }) | null = null;
  for (const { char, name } of DELIMITERS) {
    const counts = lines.map((l) => countOutsideQuotes(l, char));
    const positive = counts.filter((n) => n > 0);
    if (positive.length === 0) continue;
    // Modal positive count.
    const freq = new Map<number, number>();
    for (const n of positive) freq.set(n, (freq.get(n) ?? 0) + 1);
    let modal = 0;
    let modalFreq = 0;
    for (const [n, f] of freq) {
      if (f > modalFreq || (f === modalFreq && n > modal)) { modal = n; modalFreq = f; }
    }
    const consistency = modalFreq / lines.length;
    const coverage = positive.length / lines.length;
    let score = consistency * 2 + coverage + Math.min(modal, 10) * 0.05;
    if ((ext === '.tsv' && char === '\t') || (ext === '.csv' && char === ',')) score += 0.25;
    if (!best || score > best.score) {
      best = { char, name, consistency, columns: modal + 1, score };
    }
  }
  if (!best || best.consistency < 0.4) return null;
  return best;
}

interface TextParseOutcome {
  table: Table;
  delimiterName: string | null;
  consistency: number;
  columns: number;
}

/**
 * Parse delimited or line-based text. Falls back to splitting on runs of
 * 2+ spaces (common in OCR output and fixed-width text) when no delimiter
 * is consistent, and finally to a single text column.
 */
function parseDelimitedText(
  text: string,
  ext: string,
  hasHeader: boolean | undefined,
  warnings: string[],
): TextParseOutcome {
  const guess = sniffDelimiter(text, ext);
  if (guess) {
    const result = Papa.parse<string[]>(text, {
      delimiter: guess.char,
      skipEmptyLines: 'greedy',
    });
    if (result.errors.length > 0) {
      const first = result.errors[0];
      warnings.push(
        `CSV parser reported ${result.errors.length} issue${result.errors.length === 1 ? '' : 's'} (first: ${first.message}). Rows were still read where possible.`,
      );
    }
    const table = buildTable(result.data, warnings, {
      hasHeader,
      convertNumericStrings: true,
    });
    return { table, delimiterName: guess.name, consistency: guess.consistency, columns: guess.columns };
  }

  // No consistent delimiter: try fixed-width style splitting on 2+ spaces.
  const lines = text.split(/\r\n|\r|\n/).filter((l) => l.trim() !== '');
  const splitRows = lines.map((l) => l.trim().split(/\s{2,}|\t+/).map((s) => s.trim()));
  const multi = splitRows.filter((r) => r.length >= 2);
  if (lines.length >= 3 && multi.length / lines.length >= 0.7) {
    warnings.push('No standard delimiter found - split columns on runs of 2 or more spaces. Check the columns carefully.');
    const table = buildTable(splitRows, warnings, { hasHeader, convertNumericStrings: true });
    return { table, delimiterName: 'spaces', consistency: multi.length / lines.length, columns: table.columns.length };
  }

  if (lines.length > 0) {
    warnings.push('No column delimiter detected - imported as a single text column, one line per row.');
  }
  const table = buildTable(lines.map((l) => [l.trim()]), warnings, {
    hasHeader: false,
    convertNumericStrings: false,
  });
  // A single-column import reads better with a meaningful name than col_1.
  if (table.columns.length === 1) table.columns = ['text'];
  return { table, delimiterName: null, consistency: 0, columns: 1 };
}

function delimitedFormatLabel(ext: string, delimiterName: string | null): string {
  if (ext === '.csv') {
    return delimiterName === 'comma' || delimiterName === null ? 'CSV' : `CSV (${delimiterName})`;
  }
  if (ext === '.tsv') {
    return delimiterName === 'tab' || delimiterName === null ? 'TSV' : `TSV (${delimiterName})`;
  }
  const base = ext === '.txt' || ext === '.log' ? 'TXT' : 'Text';
  return delimiterName ? `${base} (${delimiterName})` : base;
}

function delimitedConfidence(outcome: TextParseOutcome): { confidence: number; note: string } {
  if (outcome.delimiterName === null) {
    return {
      confidence: 0.55,
      note: 'No delimiter was detected, so each line became one text row. Structure is uncertain.',
    };
  }
  const confidence = clamp01(0.6 + 0.38 * outcome.consistency);
  return {
    confidence,
    note: `Delimiter "${outcome.delimiterName}" was consistent on ${Math.round(outcome.consistency * 100)}% of sampled lines, giving ${outcome.columns} columns.`,
  };
}

// ---------------------------------------------------------------------------
// JSON and JSONL
// ---------------------------------------------------------------------------

function tableFromJsonValue(value: unknown, warnings: string[]): Table {
  if (Array.isArray(value)) {
    if (value.length === 0) throw new Error('JSON array is empty - there are no rows to import.');
    const objects = value.filter(
      (v) => v !== null && typeof v === 'object' && !Array.isArray(v),
    ) as Record<string, unknown>[];
    const arrays = value.filter((v) => Array.isArray(v)) as unknown[][];
    if (objects.length === value.length) {
      return tableFromRecords(objects, warnings, false);
    }
    if (arrays.length === value.length) {
      return buildTable(arrays, warnings, { convertNumericStrings: false });
    }
    if (objects.length > 0) {
      warnings.push('JSON array mixes objects with other values - non-object entries were placed in a "value" column.');
      const records = value.map((v) =>
        v !== null && typeof v === 'object' && !Array.isArray(v)
          ? (v as Record<string, unknown>)
          : { value: v },
      );
      return tableFromRecords(records, warnings, false);
    }
    // Array of primitives.
    return capTable(
      { columns: ['value'], rows: value.map((v) => [coerceCell(v, false)]) },
      warnings,
    );
  }

  if (value !== null && typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    const arrayProps = Object.entries(obj).filter(([, v]) => Array.isArray(v) && (v as unknown[]).length > 0);
    if (arrayProps.length === 1) {
      warnings.push(`JSON object held one array property "${arrayProps[0][0]}" - imported that array as the table.`);
      return tableFromJsonValue(arrayProps[0][1], warnings);
    }
    if (arrayProps.length > 1) {
      const [name, arr] = arrayProps.sort(
        (a, b) => (b[1] as unknown[]).length - (a[1] as unknown[]).length,
      )[0];
      warnings.push(
        `JSON object held ${arrayProps.length} array properties - imported the largest, "${name}". Others were ignored.`,
      );
      return tableFromJsonValue(arr, warnings);
    }
    warnings.push('JSON object had no array property - imported it as a single row.');
    return tableFromRecords([obj], warnings, false);
  }

  throw new Error('JSON value is a single primitive - there is no table to import.');
}

function parseJsonText(text: string, warnings: string[]): Table {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch (err) {
    throw new Error(`Could not parse JSON: ${errorMessage(err)}`);
  }
  return tableFromJsonValue(value, warnings);
}

function parseJsonLines(text: string, warnings: string[]): Table {
  const lines = text.split(/\r\n|\r|\n/);
  const values: unknown[] = [];
  const badLines: number[] = [];
  lines.forEach((line, i) => {
    const trimmed = line.trim();
    if (trimmed === '') return;
    try {
      values.push(JSON.parse(trimmed));
    } catch {
      badLines.push(i + 1);
    }
  });
  if (badLines.length > 0) {
    warnings.push(
      `Skipped ${badLines.length} line${badLines.length === 1 ? '' : 's'} that were not valid JSON (line${badLines.length === 1 ? '' : 's'} ${badLines.slice(0, 5).join(', ')}${badLines.length > 5 ? ', ...' : ''}).`,
    );
  }
  if (values.length === 0) throw new Error('No valid JSON lines found in this file.');
  return tableFromJsonValue(values, warnings);
}

// ---------------------------------------------------------------------------
// Spreadsheets (XLSX / XLS / ODS via SheetJS, lazy-loaded)
// ---------------------------------------------------------------------------

async function ingestSpreadsheet(
  file: File,
  ext: string,
  opts: { sheet?: string; hasHeader?: boolean },
  warnings: string[],
  onProgress?: ProgressFn,
): Promise<IngestResult> {
  onProgress?.('Loading spreadsheet parser...', 0.1);
  const XLSX = await import('xlsx');
  const buffer = await file.arrayBuffer();
  let workbook;
  try {
    workbook = XLSX.read(buffer, { type: 'array', cellDates: true });
  } catch (err) {
    throw new Error(`Could not read this spreadsheet: ${errorMessage(err)}`);
  }
  const sheets = workbook.SheetNames;
  if (sheets.length === 0) throw new Error('This spreadsheet contains no sheets.');

  let activeSheet = sheets[0];
  if (opts.sheet !== undefined) {
    if (sheets.includes(opts.sheet)) {
      activeSheet = opts.sheet;
    } else {
      warnings.push(`Sheet "${opts.sheet}" was not found - imported the first sheet "${activeSheet}" instead.`);
    }
  }
  if (sheets.length > 1) {
    warnings.push(`Workbook has ${sheets.length} sheets (${sheets.join(', ')}). Imported "${activeSheet}" - re-import with a different sheet if needed.`);
  }

  onProgress?.(`Reading sheet "${activeSheet}"...`, 0.6);
  const worksheet = workbook.Sheets[activeSheet];
  const rawRows = XLSX.utils.sheet_to_json<unknown[]>(worksheet, {
    header: 1,
    defval: null,
    blankrows: false,
    raw: true,
  });

  const format = ext === '.ods' ? 'ODS spreadsheet' : ext === '.xls' ? 'Excel XLS' : 'Excel XLSX';
  const rawPreview = preview(
    rawRows
      .slice(0, 40)
      .map((r) => r.map((v) => (v === null || v === undefined ? '' : String(coerceCell(v, false) ?? ''))).join('\t'))
      .join('\n'),
  );

  if (rawRows.length === 0) {
    warnings.push(`Sheet "${activeSheet}" is empty. Pick another sheet if the workbook has one.`);
    return {
      table: { columns: [], rows: [] },
      format,
      fileName: file.name,
      warnings,
      rawPreview,
      sheets,
      activeSheet,
      confidence: 0.2,
      confidenceNote: 'The chosen sheet contained no cells, so there is nothing to be confident about.',
    };
  }

  // Spreadsheets conventionally carry a header row; hasHeader can override.
  const table = buildTable(rawRows, warnings, {
    hasHeader: opts.hasHeader,
    defaultHeader: true,
    convertNumericStrings: false,
  });
  return {
    table,
    format,
    fileName: file.name,
    warnings,
    rawPreview,
    sheets,
    activeSheet,
    confidence: 0.95,
    confidenceNote: `Sheet "${activeSheet}" was read cell by cell with its stored types (dates converted to ISO text, empty cells to null).`,
  };
}

// ---------------------------------------------------------------------------
// PDF (pdf.js, lazy-loaded): coordinate-based line and cell clustering
// ---------------------------------------------------------------------------

interface PdfTextItem {
  str: string;
  x: number;
  y: number;
  width: number;
  height: number;
}

interface PdfLine {
  cells: string[];
  text: string;
}

/** Split one clustered line of text items into cells at large x gaps. */
function splitLineIntoCells(items: PdfTextItem[]): string[] {
  const sorted = items.slice().sort((a, b) => a.x - b.x);
  const cells: string[] = [];
  let current = '';
  for (let i = 0; i < sorted.length; i++) {
    const item = sorted[i];
    if (i > 0) {
      const prev = sorted[i - 1];
      const gap = item.x - (prev.x + prev.width);
      const charWidth = prev.str.length > 0 ? prev.width / prev.str.length : 5;
      // A gap well beyond a word space marks a column boundary.
      if (gap > Math.max(9, charWidth * 2.5)) {
        cells.push(current.trim());
        current = '';
      } else if (gap > charWidth * 0.4 && current !== '' && !current.endsWith(' ')) {
        current += ' ';
      }
    }
    current += item.str;
  }
  if (current.trim() !== '') cells.push(current.trim());
  return cells.filter((c) => c !== '');
}

/** Cluster text items into lines by y coordinate (tolerance from font size). */
function clusterPdfLines(items: PdfTextItem[]): PdfLine[] {
  const sorted = items
    .filter((it) => it.str.trim() !== '')
    .sort((a, b) => b.y - a.y || a.x - b.x);
  const lines: { y: number; items: PdfTextItem[] }[] = [];
  for (const item of sorted) {
    const tolerance = Math.max(2, item.height * 0.5);
    const line = lines.find((l) => Math.abs(l.y - item.y) <= tolerance);
    if (line) {
      line.items.push(item);
      line.y = (line.y * (line.items.length - 1) + item.y) / line.items.length;
    } else {
      lines.push({ y: item.y, items: [item] });
    }
  }
  return lines
    .sort((a, b) => b.y - a.y)
    .map((l) => {
      const cells = splitLineIntoCells(l.items);
      return { cells, text: cells.join(' | ') };
    })
    .filter((l) => l.text !== '');
}

async function ingestPdf(
  file: File,
  opts: { hasHeader?: boolean },
  warnings: string[],
  onProgress?: ProgressFn,
): Promise<IngestResult> {
  onProgress?.('Loading PDF parser...', 0.05);
  const pdfjs = await import('pdfjs-dist/legacy/build/pdf.mjs');
  if (typeof window !== 'undefined') {
    pdfjs.GlobalWorkerOptions.workerSrc = new URL(
      'pdfjs-dist/legacy/build/pdf.worker.min.mjs',
      import.meta.url,
    ).toString();
  }

  const data = new Uint8Array(await file.arrayBuffer());
  const loadingTask = pdfjs.getDocument({ data });
  let doc;
  try {
    doc = await loadingTask.promise;
  } catch (err) {
    await loadingTask.destroy().catch(() => undefined);
    throw new Error(`Could not open this PDF: ${errorMessage(err)}`);
  }

  try {
    const totalPages = doc.numPages;
    const pagesToRead = Math.min(totalPages, MAX_PDF_PAGES);
    if (totalPages > MAX_PDF_PAGES) {
      warnings.push(`PDF has ${totalPages} pages - only the first ${MAX_PDF_PAGES} were read.`);
    }

    const allLines: PdfLine[] = [];
    for (let p = 1; p <= pagesToRead; p++) {
      onProgress?.(`Extracting text from page ${p} of ${pagesToRead}...`, 0.1 + 0.85 * (p / pagesToRead));
      const page = await doc.getPage(p);
      const content = await page.getTextContent();
      const items: PdfTextItem[] = [];
      for (const item of content.items) {
        if (!('str' in item)) continue; // marked-content markers carry no text
        items.push({
          str: item.str,
          x: item.transform[4] as number,
          y: item.transform[5] as number,
          width: item.width,
          height: item.height || Math.abs(item.transform[3] as number) || 10,
        });
      }
      allLines.push(...clusterPdfLines(items));
    }

    const extractedText = allLines.map((l) => l.text).join('\n');
    const rawPreview = preview(extractedText);

    if (allLines.length === 0) {
      warnings.push('No extractable text was found. This looks like a scanned PDF - save a page as an image and import it for OCR instead.');
      return {
        table: { columns: ['text'], rows: [] },
        format: 'PDF text',
        fileName: file.name,
        warnings,
        rawPreview,
        confidence: 0.1,
        confidenceNote: 'The PDF contained no embedded text, so nothing could be extracted.',
      };
    }

    // Table detection: at least 3 lines sharing a similar cell count (>= 2).
    const countFreq = new Map<number, number>();
    for (const l of allLines) {
      if (l.cells.length >= 2) countFreq.set(l.cells.length, (countFreq.get(l.cells.length) ?? 0) + 1);
    }
    let modalCells = 0;
    let modalCount = 0;
    for (const [cells, n] of countFreq) {
      if (n > modalCount || (n === modalCount && cells > modalCells)) {
        modalCells = cells;
        modalCount = n;
      }
    }

    if (modalCount >= 3 && modalCells >= 2) {
      const tableLines = allLines.filter(
        (l) => l.cells.length >= 2 && Math.abs(l.cells.length - modalCells) <= 1,
      );
      const excluded = allLines.length - tableLines.length;
      if (excluded > 0) {
        warnings.push(
          `${excluded} line${excluded === 1 ? '' : 's'} did not fit the ${modalCells}-column table shape and ${excluded === 1 ? 'was' : 'were'} excluded (titles, footers, or wrapped text).`,
        );
      }
      // First table row is the header unless the caller said otherwise.
      const table = buildTable(tableLines.map((l) => l.cells), warnings, {
        hasHeader: opts.hasHeader ?? true,
        convertNumericStrings: true,
      });
      const regularity = modalCount / Math.max(1, tableLines.length);
      return {
        table,
        format: 'PDF table',
        fileName: file.name,
        warnings,
        rawPreview,
        confidence: clamp01(0.45 + 0.5 * regularity),
        confidenceNote: `${modalCount} of ${tableLines.length} table lines had exactly ${modalCells} cells when split at large horizontal gaps. Wrapped or merged cells can still be misread - check the preview.`,
      };
    }

    warnings.push('No regular table structure was found in the PDF - imported as a single text column, one line per row.');
    const table = capTable(
      { columns: ['text'], rows: allLines.map((l) => [l.text] as Cell[]) },
      warnings,
    );
    return {
      table,
      format: 'PDF text',
      fileName: file.name,
      warnings,
      rawPreview,
      confidence: 0.6,
      confidenceNote: 'Text was extracted line by line from embedded PDF text, but no consistent column structure was detected.',
    };
  } finally {
    await loadingTask.destroy().catch(() => undefined);
  }
}

// ---------------------------------------------------------------------------
// Image OCR (Tesseract.js, lazy-loaded)
// ---------------------------------------------------------------------------

async function ingestImage(
  file: File,
  opts: { hasHeader?: boolean },
  warnings: string[],
  onProgress?: ProgressFn,
): Promise<IngestResult> {
  onProgress?.('Loading OCR engine...', 0.05);
  const mod = await import('tesseract.js');
  // tesseract.js is CommonJS with export = Tesseract; depending on the
  // bundler the API arrives on the namespace or on its default export.
  type CreateWorker = typeof mod.createWorker;
  const holder = mod as unknown as { createWorker?: CreateWorker; default?: { createWorker: CreateWorker } };
  const createWorker = holder.createWorker ?? holder.default?.createWorker;
  if (!createWorker) {
    throw new Error('OCR engine failed to load - tesseract.js did not expose createWorker.');
  }

  // Prefer vendored OCR assets (full offline package ships them under
  // /vendor/tesseract); fall back to the tesseract.js CDN defaults.
  let vendorOpts: Record<string, string> = {};
  if (typeof window !== 'undefined') {
    try {
      const probe = await fetch('/vendor/tesseract/worker.min.js', { method: 'HEAD' });
      if (probe.ok) {
        vendorOpts = {
          workerPath: '/vendor/tesseract/worker.min.js',
          corePath: '/vendor/tesseract/core',
          langPath: '/vendor/tesseract/lang',
        };
      }
    } catch { /* CDN fallback */ }
  }
  const worker = await createWorker('eng', 1, {
    ...vendorOpts,
    logger: (m) => {
      onProgress?.(`OCR: ${m.status}`, typeof m.progress === 'number' ? m.progress : undefined);
    },
  });
  try {
    const result = await worker.recognize(file);
    const text = result.data.text ?? '';
    const meanConfidence = result.data.confidence;
    if (text.trim() === '') {
      warnings.push('OCR found no readable text in this image. Try a sharper, higher-contrast image.');
      return {
        table: { columns: ['text'], rows: [] },
        format: 'Image OCR',
        fileName: file.name,
        warnings,
        rawPreview: '',
        confidence: 0.1,
        confidenceNote: 'OCR returned no text for this image.',
      };
    }

    const outcome = parseDelimitedText(text, '.txt', opts.hasHeader, warnings);
    const hasMean = typeof meanConfidence === 'number' && meanConfidence > 0;
    return {
      table: outcome.table,
      format: 'Image OCR',
      fileName: file.name,
      warnings,
      rawPreview: preview(text),
      confidence: hasMean ? clamp01(meanConfidence / 100) : 0.5,
      confidenceNote: hasMean
        ? `Tesseract mean word confidence was ${Math.round(meanConfidence)}%. Digits and column boundaries are the most common OCR errors - verify values against the image.`
        : 'Tesseract did not report a mean confidence, so 0.50 is a neutral placeholder. Verify values against the image.',
    };
  } finally {
    await worker.terminate().catch(() => undefined);
  }
}

// ---------------------------------------------------------------------------
// Parquet (hyparquet, lazy-loaded)
// ---------------------------------------------------------------------------

async function ingestParquet(
  file: File,
  warnings: string[],
  onProgress?: ProgressFn,
): Promise<IngestResult> {
  onProgress?.('Loading Parquet parser...', 0.1);
  const hyparquet = await import('hyparquet');
  if (typeof hyparquet.parquetReadObjects !== 'function' || typeof hyparquet.asyncBufferFromBlob !== 'function') {
    throw new Error('Parquet support is unavailable - the installed hyparquet version does not expose parquetReadObjects.');
  }

  const buffer = hyparquet.asyncBufferFromBlob(file);
  let totalRows: number | null = null;
  try {
    const metadata = await hyparquet.parquetMetadataAsync(buffer);
    totalRows = Number(metadata.num_rows);
  } catch {
    // Metadata is only used for the truncation warning; reading may still work.
    totalRows = null;
  }
  if (totalRows !== null && totalRows > MAX_ROWS) {
    warnings.push(
      `Parquet file holds ${totalRows.toLocaleString('en-US')} rows - only the first ${MAX_ROWS.toLocaleString('en-US')} were read.`,
    );
  }

  onProgress?.('Reading Parquet rows...', 0.4);
  let records: Record<string, unknown>[];
  try {
    records = (await hyparquet.parquetReadObjects({
      file: buffer,
      rowEnd: MAX_ROWS,
    })) as Record<string, unknown>[];
  } catch (err) {
    throw new Error(
      `Could not read this Parquet file: ${errorMessage(err)}. The file may be corrupt or use a compression codec this browser build cannot decode.`,
    );
  }

  if (records.length === 0) {
    warnings.push('Parquet file contained no rows.');
    return {
      table: { columns: [], rows: [] },
      format: 'Parquet',
      fileName: file.name,
      warnings,
      rawPreview: '',
      confidence: 0.3,
      confidenceNote: 'The Parquet file parsed but held no rows.',
    };
  }

  const table = tableFromRecords(records, warnings, false);
  const rawPreview = preview(
    JSON.stringify(
      records.slice(0, 5),
      (_k, v: unknown) => (typeof v === 'bigint' ? v.toString() : v),
      2,
    ),
  );
  return {
    table,
    format: 'Parquet',
    fileName: file.name,
    warnings,
    rawPreview,
    confidence: 0.98,
    confidenceNote: 'Parquet is a typed columnar format, so values were read with their stored types (big integers beyond the safe range and timestamps were converted to text).',
  };
}

// ---------------------------------------------------------------------------
// HTML tables
// ---------------------------------------------------------------------------

function ingestHtml(
  text: string,
  fileName: string,
  hasHeader: boolean | undefined,
  warnings: string[],
): IngestResult {
  if (typeof DOMParser === 'undefined') {
    throw new Error('HTML import needs a browser DOM, which is not available here.');
  }
  const doc = new DOMParser().parseFromString(text, 'text/html');
  const tables = doc.querySelectorAll('table');
  if (tables.length === 0) {
    throw new Error('No <table> element was found in this HTML file.');
  }
  if (tables.length > 1) {
    warnings.push(`HTML file contains ${tables.length} tables - imported the first one only.`);
  }
  const first = tables[0];
  const rowEls = Array.from(first.querySelectorAll('tr'));
  const rawRows: string[][] = rowEls.map((tr) =>
    Array.from(tr.querySelectorAll('th, td')).map((cell) =>
      (cell.textContent ?? '').replace(/\s+/g, ' ').trim(),
    ),
  );
  const firstRowHasTh = rowEls.length > 0 && rowEls[0].querySelectorAll('th').length > 0;
  const table = buildTable(rawRows, warnings, {
    hasHeader: hasHeader ?? (firstRowHasTh ? true : undefined),
    convertNumericStrings: true,
  });
  return {
    table,
    format: 'HTML table',
    fileName,
    warnings,
    rawPreview: preview(rawRows.slice(0, 40).map((r) => r.join('\t')).join('\n')),
    confidence: 0.9,
    confidenceNote: 'Cells were read directly from the first HTML table element; merged cells (colspan/rowspan) are not expanded.',
  };
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

export async function ingestFile(
  file: File,
  opts?: {
    sheet?: string;
    hasHeader?: boolean;
    onProgress?: (msg: string, frac?: number) => void;
  },
): Promise<IngestResult> {
  const warnings: string[] = [];
  const onProgress = opts?.onProgress;
  const ext = extOf(file.name);

  if (file.size === 0) {
    throw new Error(`"${file.name}" is empty (0 bytes) - there is nothing to import.`);
  }
  if (file.size > MAX_FILE_BYTES) {
    throw new Error(
      `"${file.name}" is ${fmtBytes(file.size)}, over the ${fmtBytes(MAX_FILE_BYTES)} import limit. Split the file or export a smaller extract and try again.`,
    );
  }

  onProgress?.(`Reading ${file.name}...`, 0.02);

  if (ext === '.xlsx' || ext === '.xls' || ext === '.ods') {
    return ingestSpreadsheet(file, ext, opts ?? {}, warnings, onProgress);
  }
  if (ext === '.pdf') {
    return ingestPdf(file, opts ?? {}, warnings, onProgress);
  }
  if (ext === '.png' || ext === '.jpg' || ext === '.jpeg' || ext === '.webp' || ext === '.bmp') {
    return ingestImage(file, opts ?? {}, warnings, onProgress);
  }
  if (ext === '.parquet' || ext === '.pq') {
    return ingestParquet(file, warnings, onProgress);
  }

  // Everything below is read as text.
  const text = await file.text();

  if (ext === '.json') {
    const table = parseJsonText(text, warnings);
    return {
      table,
      format: 'JSON',
      fileName: file.name,
      warnings,
      rawPreview: preview(text),
      confidence: 0.98,
      confidenceNote: 'JSON parsed cleanly into records; nested objects were flattened one level where present.',
    };
  }
  if (ext === '.jsonl' || ext === '.ndjson') {
    const table = parseJsonLines(text, warnings);
    return {
      table,
      format: 'JSONL',
      fileName: file.name,
      warnings,
      rawPreview: preview(text),
      confidence: warnings.some((w) => w.startsWith('Skipped')) ? 0.85 : 0.97,
      confidenceNote: 'Each line was parsed as one JSON record; invalid lines, if any, are listed in the warnings.',
    };
  }
  if (ext === '.html' || ext === '.htm') {
    return ingestHtml(text, file.name, opts?.hasHeader, warnings);
  }

  const knownText = ext === '.csv' || ext === '.tsv' || ext === '.txt' || ext === '.log';
  if (!knownText) {
    // Guard against binary files with unknown extensions being read as text.
    if (text.slice(0, 4096).includes('\u0000')) {
      throw new Error(
        `"${file.name}" looks like a binary file with an unsupported extension (${ext || 'none'}). Supported: ${ACCEPTED_EXTENSIONS.join(', ')}.`,
      );
    }
    warnings.push(
      `Unknown extension "${ext || '(none)'}" - tried reading the file as delimited text. Supported: ${ACCEPTED_EXTENSIONS.join(', ')}.`,
    );
  }

  const outcome = parseDelimitedText(text, ext, opts?.hasHeader, warnings);
  if (outcome.table.columns.length === 0) {
    throw new Error(`No readable rows were found in "${file.name}".`);
  }
  const { confidence, note } = delimitedConfidence(outcome);
  return {
    table: outcome.table,
    format: delimitedFormatLabel(ext, outcome.delimiterName),
    fileName: file.name,
    warnings,
    rawPreview: preview(text),
    confidence,
    confidenceNote: note,
  };
}

export function ingestText(text: string, fileName?: string, hasHeader?: boolean): IngestResult {
  const warnings: string[] = [];
  const name = fileName ?? 'Pasted text';
  if (text.trim() === '') {
    throw new Error('Nothing to import - the pasted text is empty.');
  }
  if (new Blob([text]).size > MAX_FILE_BYTES) {
    throw new Error(`Pasted text is over the ${fmtBytes(MAX_FILE_BYTES)} import limit. Paste a smaller extract.`);
  }

  // Pasted JSON is common enough to detect: only when it parses cleanly
  // as an array or object, otherwise fall through to delimited parsing.
  const trimmed = text.trimStart();
  const lowerName = name.toLowerCase();
  if (lowerName.endsWith('.jsonl') || lowerName.endsWith('.ndjson')) {
    const table = parseJsonLines(text, warnings);
    return { table, format: 'JSONL', fileName: name, warnings, rawPreview: preview(text),
      confidence: warnings.length ? 0.85 : 0.97,
      confidenceNote: 'Each line parsed as one JSON record; invalid lines are listed in warnings.' };
  }
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    try {
      const table = parseJsonText(text, warnings);
      warnings.push('Pasted text was detected as JSON and parsed as records.');
      return {
        table,
        format: 'Pasted text',
        fileName: name,
        warnings,
        rawPreview: preview(text),
        confidence: 0.95,
        confidenceNote: 'Pasted text parsed cleanly as JSON records.',
      };
    } catch {
      warnings.length = 0; // not JSON after all - parse as delimited text
    }
  }

  const outcome = parseDelimitedText(text, '.txt', hasHeader, warnings);
  if (outcome.table.columns.length === 0) {
    throw new Error('No readable rows were found in the pasted text.');
  }
  const { confidence, note } = delimitedConfidence(outcome);
  return {
    table: outcome.table,
    format: 'Pasted text',
    fileName: name,
    warnings,
    rawPreview: preview(text),
    confidence,
    confidenceNote: note,
  };
}

// ---------------------------------------------------------------------------
// Table join
// ---------------------------------------------------------------------------

/**
 * Hash join of two tables on one key column each. Keys are compared as
 * trimmed strings, so the number 7 matches the text "7". Missing keys never
 * match. Duplicate keys on the right produce one output row per match, as
 * in SQL. The right key column is dropped; other right columns that collide
 * with left names get a _right suffix.
 */
export function joinTables(
  left: Table,
  right: Table,
  leftKey: string,
  rightKey: string,
  how: 'inner' | 'left',
): { table: Table; matched: number; unmatchedLeft: number; warnings: string[] } {
  const warnings: string[] = [];
  const leftKeyIdx = left.columns.indexOf(leftKey);
  const rightKeyIdx = right.columns.indexOf(rightKey);
  if (leftKeyIdx === -1) throw new Error(`Left table has no column named "${leftKey}".`);
  if (rightKeyIdx === -1) throw new Error(`Right table has no column named "${rightKey}".`);

  const keyOf = (v: Cell | undefined): string | null => {
    if (isMissing(v)) return null;
    return String(v).trim();
  };

  // Index the right side by key.
  const rightIndex = new Map<string, Cell[][]>();
  let rightMissingKeys = 0;
  let duplicateRightKeys = 0;
  for (const row of right.rows) {
    const key = keyOf(row[rightKeyIdx]);
    if (key === null) {
      rightMissingKeys++;
      continue;
    }
    const bucket = rightIndex.get(key);
    if (bucket) {
      if (bucket.length === 1) duplicateRightKeys++;
      bucket.push(row);
    } else {
      rightIndex.set(key, [row]);
    }
  }
  if (rightMissingKeys > 0) {
    warnings.push(`${rightMissingKeys} right row${rightMissingKeys === 1 ? '' : 's'} had a missing join key and can never match.`);
  }
  if (duplicateRightKeys > 0) {
    warnings.push(`${duplicateRightKeys} key${duplicateRightKeys === 1 ? ' appears' : 's appear'} more than once on the right - each match produces its own output row.`);
  }

  // Output columns: all left columns, then right columns minus the key,
  // renamed with _right on collision.
  const rightColIdx: number[] = [];
  const outColumns = left.columns.slice();
  const usedNames = new Set(outColumns);
  const renamed: string[] = [];
  right.columns.forEach((col, i) => {
    if (i === rightKeyIdx) return;
    rightColIdx.push(i);
    let name = col;
    if (usedNames.has(name)) {
      name = `${col}_right`;
      let n = 2;
      while (usedNames.has(name)) name = `${col}_right${n++}`;
      renamed.push(`"${col}" to "${name}"`);
    }
    usedNames.add(name);
    outColumns.push(name);
  });
  if (renamed.length > 0) {
    warnings.push(`Renamed colliding right columns: ${renamed.join(', ')}.`);
  }

  const nullRight: Cell[] = rightColIdx.map(() => null);
  const outRows: Cell[][] = [];
  let matched = 0;
  let unmatchedLeft = 0;
  let leftMissingKeys = 0;
  let truncated = false;

  for (const leftRow of left.rows) {
    const key = keyOf(leftRow[leftKeyIdx]);
    if (key === null) leftMissingKeys++;
    const matches = key === null ? undefined : rightIndex.get(key);
    if (matches && matches.length > 0) {
      matched++;
      for (const rightRow of matches) {
        if (outRows.length >= MAX_ROWS) { truncated = true; break; }
        outRows.push([...leftRow, ...rightColIdx.map((i) => rightRow[i] ?? null)]);
      }
    } else {
      unmatchedLeft++;
      if (how === 'left') {
        if (outRows.length >= MAX_ROWS) truncated = true;
        else outRows.push([...leftRow, ...nullRight]);
      }
    }
    if (truncated) break;
  }
  if (leftMissingKeys > 0) {
    warnings.push(`${leftMissingKeys} left row${leftMissingKeys === 1 ? '' : 's'} had a missing join key and could not match.`);
  }
  if (truncated) {
    warnings.push(`Join output was truncated at ${MAX_ROWS.toLocaleString('en-US')} rows.`);
  }

  const table = capTable({ columns: outColumns, rows: outRows }, warnings);
  return { table, matched, unmatchedLeft, warnings };
}
