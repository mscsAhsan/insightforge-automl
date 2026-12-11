// InsightForge benchmark and validation harness.
// Generates messy synthetic datasets (in memory only, nothing shipped),
// runs ingestion parsers, audit, approved cleaning, local planning,
// leakage-safe training with hyperparameter search, stacking, calibration,
// batch prediction, drift, and notebook export. Prints measured metrics.
// Accuracy depends on the data-generating process; these numbers validate
// the pipeline, they are not a promise for any real dataset.
//
// Run: npm run benchmark
import { execSync } from 'node:child_process';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const tmp = mkdtempSync(join(process.cwd(), '.bench-tmp-'));
const bundle = join(tmp, 'lib.mjs');
execSync(
  `npx esbuild scripts/bench-entry.ts --bundle --platform=node --format=esm --outfile=${bundle} ` +
  `--external:xlsx --external:pdfjs-dist --external:tesseract.js --external:hyparquet --external:papaparse`,
  { stdio: 'inherit' },
);
const lib = await import(pathToFileURL(bundle).href);
const { ingestText, ingestFile, auditTable, applyCleaning, localPlan, parsePlanJson,
  trainAll, predictTable, driftReport, notebookJson, profileTable, rng } = lib;

let failures = 0;
function check(name, cond, detail = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' - ' + detail : ''}`);
  if (!cond) failures++;
}

// ---------- parser tests ----------
const csv = ingestText('name,age,churn\nAli,34,0\nSara,28,1\n', 't.csv', true);
check('CSV parse', csv.table.rows.length === 2 && csv.table.columns.length === 3, csv.format);
const semi = ingestText('name;age;churn\nAli;34;0\nSara;28;1\nOmar;41;0\n', 't.txt', true);
check('TXT semicolon sniffing', semi.table.columns.length === 3 && semi.table.rows.length === 3, semi.format);
const json = ingestText(JSON.stringify([{ a: 1, b: { c: 2 } }, { a: 3, b: { c: 4 } }]), 't.json', true);
check('JSON flatten', json.table.rows.length === 2 && json.table.columns.some((c) => c.includes('b')), json.table.columns.join(','));
const jsonl = ingestText('{"a":1}\n{"a":2}\nnot json\n{"a":3}\n', 't.jsonl', true);
check('JSONL with bad line', jsonl.table.rows.length === 3, `${jsonl.table.rows.length} rows, warnings: ${jsonl.warnings.length}`);

// XLSX generated with SheetJS, parsed back through ingestFile
const XLSX = await import('xlsx');
const ws = XLSX.utils.aoa_to_sheet([['city', 'sales', 'target'], ['Lahore', 120, 1], ['Karachi', 90, 0], ['Lahore', 140, 1]]);
const wb = XLSX.utils.book_new();
XLSX.utils.book_append_sheet(wb, ws, 'Data');
const xlsxBuf = XLSX.write(wb, { type: 'array', bookType: 'xlsx' });
const xlsxRes = await ingestFile(new File([xlsxBuf], 'book.xlsx'), { hasHeader: true });
check('XLSX parse', xlsxRes.table.rows.length === 3 && xlsxRes.table.columns.length === 3, xlsxRes.format);

// minimal text PDF with a table
function makePdf(lines) {
  const content = lines.map((l, i) => `BT /F1 12 Tf 50 ${750 - i * 22} Td (${l.replace(/[()\\]/g, '')}) Tj ET`).join('\n');
  const objs = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
    '<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>',
    `<< /Length ${content.length} >>\nstream\n${content}\nendstream`,
    '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
  ];
  let pdf = '%PDF-1.4\n';
  const offsets = [];
  objs.forEach((o, i) => { offsets.push(pdf.length); pdf += `${i + 1} 0 obj\n${o}\nendobj\n`; });
  const xref = pdf.length;
  pdf += `xref\n0 ${objs.length + 1}\n0000000000 65535 f \n`;
  offsets.forEach((o) => { pdf += String(o).padStart(10, '0') + ' 00000 n \n'; });
  pdf += `trailer\n<< /Size ${objs.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`;
  return new TextEncoder().encode(pdf);
}
try {
  const pdfRes = await ingestFile(new File([makePdf([
    'city     sales     churn', 'Lahore   120       1', 'Karachi  90        0',
    'Lahore   140       1', 'Multan   70        0', 'Karachi  110       1',
  ])], 'table.pdf'), { hasHeader: true });
  check('PDF extraction', pdfRes.table.rows.length >= 3, `${pdfRes.format}, ${pdfRes.table.rows.length} rows x ${pdfRes.table.columns.length} cols, confidence ${pdfRes.confidence.toFixed(2)}`);
} catch (e) {
  check('PDF extraction', false, e.message);
}

// ---------- messy classification benchmark ----------
function messyChurn(n, seed) {
  const rand = rng(seed);
  const rows = [];
  const cities = ['Lahore', 'lahore ', 'LAHORE', 'Karachi', 'karachi', 'Islamabad', 'Multan'];
  const contracts = ['Month-to-month', 'month-to-month', 'One year', 'Two year'];
  for (let i = 0; i < n; i++) {
    const tenure = Math.max(1, Math.round(-Math.log(1 - rand()) * 26));
    const monthly = Math.round(25 + rand() * 95);
    const support = Math.min(10, Math.floor(-Math.log(1 - rand()) * 2.2));
    const late = Math.min(6, Math.floor(-Math.log(1 - rand()) * 1.1));
    const satisfaction = Math.max(1, Math.min(10, Math.round(7.5 - support * 0.5 - late * 0.4 + (rand() - 0.5) * 3)));
    const contract = contracts[Math.floor(rand() * contracts.length)];
    const logit = -2.4 + (contract.toLowerCase().startsWith('month') ? 1.2 : contract === 'Two year' ? -0.6 : 0)
      - 0.035 * tenure + 0.02 * monthly + 0.38 * support + 0.45 * late - 0.4 * satisfaction + (rand() - 0.5);
    const churn = rand() < 1 / (1 + Math.exp(-logit)) ? 1 : 0;
    rows.push([
      i + 1,
      Math.round(20 + rand() * 50),
      cities[Math.floor(rand() * cities.length)],
      tenure,
      contract,
      rand() < 0.03 ? '' : `Rs ${monthly.toLocaleString()}`,
      rand() < 0.04 ? '' : satisfaction,
      support,
      late,
      `${String(1 + Math.floor(rand() * 28)).padStart(2, '0')}/${String(1 + Math.floor(rand() * 12)).padStart(2, '0')}/2025`,
      'Pakistan',
      churn,
    ]);
  }
  // plant duplicates
  for (let i = 0; i < 40; i++) rows.push(rows[Math.floor(rand() * rows.length)].slice());
  return {
    columns: ['customer_id', 'age', 'city', 'tenure_months', 'contract_type', 'monthly_charges',
      'satisfaction', 'support_calls', 'late_payments', 'signup_date', 'country', 'churn'],
    rows,
  };
}
const messy = messyChurn(3000, 42);
const audit = auditTable(messy, 'churn');
check('Audit finds planted issues', audit.issues.length >= 5 && audit.duplicateRows >= 30,
  `${audit.issues.length} issues, ${audit.duplicateRows} duplicates, quality ${audit.qualityScore}/100`);
const approved = new Set(audit.ops.filter((o) => o.defaultApproved).map((o) => o.id));
const beforeRows = messy.rows.length;
const cleaned = applyCleaning(messy, audit.ops, approved);
check('Cleaning only on approval', messy.rows.length === beforeRows && cleaned.table.rows.length < beforeRows,
  `${beforeRows} -> ${cleaned.table.rows.length} rows, ${cleaned.applied.length} ops applied`);

const ctx = {
  fileName: 'messy-churn.csv', table: cleaned.table, profiles: profileTable(cleaned.table),
  auditSummary: audit.summary, issues: audit.issues.map((i) => i.title), includeSampleRows: false,
};
const plan = localPlan(ctx);
check('Local planner picks churn classification', plan.targetColumn === 'churn' && plan.problemType === 'classification',
  `models: ${plan.candidateModels.map((m) => m.model).join(', ')}`);

// Cohere plan parser with mocked responses
const goodJson = JSON.stringify({
  problem_type: 'classification', target_column: 'churn', target_rationale: 'binary',
  drop_columns: [{ column: 'customer_id', reason: 'id' }, { column: 'nope', reason: 'ghost' }],
  leakage_warnings: [], feature_engineering: ['date-parts', 'bogus-fe'],
  candidate_models: [{ model: 'gbdt', rationale: 'strong tabular' }, { model: 'magic', rationale: 'x' }],
  primary_metric: 'f1', validation_scheme: 'stratified', group_column: null, time_column: null,
  hyperparameter_ranges: { learningRate: [0.01, 5] }, class_imbalance_strategy: 'class-weight', risks: [],
});
const parsed = parsePlanJson('```json\n' + goodJson + '\n```', ctx);
check('Cohere plan parser validates', parsed.plan.targetColumn === 'churn'
  && !parsed.plan.candidateModels.some((m) => m.model === 'magic')
  && !parsed.plan.dropColumns.some((d) => d.column === 'nope'),
  `warnings: ${parsed.warnings.length}`);
let threw = false;
try { parsePlanJson('no json here at all', ctx); } catch { threw = true; }
check('Cohere plan parser rejects non-JSON', threw);

const config = {
  target: plan.targetColumn, task: plan.problemType, dropColumns: plan.dropColumns.map((d) => d.column),
  models: plan.candidateModels.map((m) => m.model), metric: plan.primaryMetric,
  validation: plan.validationScheme, groupColumn: plan.groupColumn, timeColumn: plan.timeColumn,
  folds: 5, testPct: 20, seed: 42, trialBudget: 30, featureEngineering: plan.featureEngineering,
  imbalance: plan.classImbalanceStrategy, hyperparameterRanges: plan.hyperparameterRanges, embeddings: null,
};
const t0 = Date.now();
const out = trainAll(cleaned.table, config, () => {}, () => false);
const best = out.results[0];
console.log(`\nClassification benchmark (messy churn, ${out.nUsed} rows, ${((Date.now() - t0) / 1000).toFixed(1)}s):`);
for (const r of out.results)
  console.log(`  ${r.name.padEnd(30)} CV ${plan.primaryMetric} ${r.cvScore?.toFixed(4)}  holdout acc ${r.metrics.accuracy?.toFixed(4)} f1 ${r.metrics.f1?.toFixed(4)} auc ${r.metrics['roc-auc']?.toFixed(4)}`);
if (out.stacking) console.log(`  ${'Stacking Ensemble'.padEnd(30)} OOF ${out.stacking.oofScore.toFixed(4)}  holdout f1 ${out.stacking.metrics.f1?.toFixed(4)}`);
if (out.calibration) console.log(`  Calibration Brier ${out.calibration.brierBefore.toFixed(4)} -> ${out.calibration.brierAfter.toFixed(4)}`);
check('GBDT or forest beats dummy clearly', best.cvScore > (out.results.find((r) => r.id === 'dummy')?.cvScore ?? 0) + 0.1,
  `best ${best.name} CV ${best.cvScore?.toFixed(4)}`);
check('Stacking produced', !!out.stacking);
check('Calibration produced', !!out.calibration);
check('Trials searched', out.trials.length >= 20, `${out.trials.length} trials`);

// batch prediction + drift (shifted data)
const shifted = messyChurn(400, 99);
shifted.rows.forEach((r) => { r[1] = Number(r[1]) + 25; }); // age shift
const batchRes = predictTable(out.preprocessor, best.artifact, shifted, config);
const drift = driftReport(out.trainFeatureStats, shifted);
check('Batch prediction', batchRes.pred.length === shifted.rows.length, `schema missing: ${batchRes.schema.missing.join(',') || 'none'}`);
check('Drift detects age shift', drift.some((d) => d.feature === 'age' && (d.psi ?? 0) > 0.1),
  drift.slice(0, 3).map((d) => `${d.feature} PSI ${d.psi?.toFixed(3)}`).join(', '));

// ---------- regression benchmark ----------
function messyRegression(n, seed) {
  const rand = rng(seed);
  const rows = [];
  for (let i = 0; i < n; i++) {
    const area = 600 + rand() * 3400;
    const rooms = 1 + Math.floor(rand() * 6);
    const ageYears = Math.floor(rand() * 40);
    const city = ['Lahore', 'Karachi', 'Islamabad'][Math.floor(rand() * 3)];
    const cityEffect = city === 'Islamabad' ? 90000 : city === 'Karachi' ? 45000 : 0;
    const price = 40000 + area * 145 + rooms * 18000 - ageYears * 2600 + cityEffect + (rand() - 0.5) * 60000;
    rows.push([Math.round(area), rooms, ageYears, city, rand() < 0.03 ? '' : Math.round(price)]);
  }
  return { columns: ['area_sqft', 'rooms', 'age_years', 'city', 'price'], rows };
}
const reg = messyRegression(2500, 7);
const regCtx = {
  fileName: 'houses.csv', table: reg, profiles: profileTable(reg),
  auditSummary: '', issues: [], includeSampleRows: false,
};
const regPlan = localPlan(regCtx);
const regOut = trainAll(reg, {
  target: 'price', task: 'regression', dropColumns: [], models: ['gbdt', 'forest', 'ridge', 'dummy'],
  metric: 'rmse', validation: 'random', groupColumn: null, timeColumn: null,
  folds: 5, testPct: 20, seed: 42, trialBudget: 24, featureEngineering: regPlan.featureEngineering,
  imbalance: 'none', hyperparameterRanges: {}, embeddings: null,
}, () => {}, () => false);
console.log(`\nRegression benchmark (house price, ${regOut.nUsed} rows):`);
for (const r of regOut.results)
  console.log(`  ${r.name.padEnd(30)} CV -RMSE ${r.cvScore?.toFixed(0)}  holdout RMSE ${r.metrics.rmse?.toFixed(0)} R2 ${r.metrics.r2?.toFixed(4)}`);
check('Regression R2 strong', (regOut.results[0].metrics.r2 ?? 0) > 0.85, `best ${regOut.results[0].name} R2 ${regOut.results[0].metrics.r2?.toFixed(4)}`);

// notebook export validity
const nb = notebookJson({
  fileName: 'messy-churn.csv', rows: out.nUsed, cols: cleaned.table.columns.length, target: 'churn',
  task: 'classification', plan, cleaningLog: cleaned.log, bestModel: best.name, metrics: best.metrics,
  cvScore: best.cvScore, leaderboard: out.results.map((r) => ({ model: r.name, cvScore: r.cvScore, metrics: r.metrics })),
  importance: best.importance, warnings: out.warnings, seed: 42, validationScheme: plan.validationScheme,
});
let nbOk = false;
try { const parsedNb = JSON.parse(nb); nbOk = Array.isArray(parsedNb.cells) && parsedNb.cells.length >= 5; } catch { nbOk = false; }
check('Notebook export is valid ipynb JSON', nbOk);

console.log(failures ? `\n${failures} check(s) FAILED` : '\nAll benchmark checks passed.');
process.exit(failures ? 1 : 0);
