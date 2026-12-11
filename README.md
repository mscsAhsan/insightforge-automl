# InsightForge AutoML Workbench

A strictly Data Science web application that turns messy files into trained,
explained machine learning models - entirely in the browser. No backend, no
database, no pre-made dataset: you bring your own data.

**Workflow:** Ingest -> Audit and Clean -> AI Plan -> Train and Tune ->
Results and Explain -> Predict and Export.

## What it does

### 1. Universal ingestion
Drag and drop, browse, or paste data. Supported formats:

- CSV, TSV and TXT with delimiter sniffing (comma, semicolon, tab, pipe),
  quoted fields, ragged-row handling and a header-row toggle
- Excel XLSX / XLS and ODS via SheetJS, with a sheet selector
- JSON (array of objects, nested objects flattened one level) and JSONL
- PDF via PDF.js: text items are clustered by coordinates into lines and
  table-like rows, with an extracted-text preview and a parse-confidence note
- Images (PNG, JPG, WEBP, BMP) via Tesseract.js OCR, lazy-loaded with
  progress, then parsed as text/table
- Parquet via hyparquet (pure JavaScript reader, lazy-loaded)
- HTML tables
- Optional second file joined on a chosen key column (inner or left join)

Every import shows detected format, rows/columns, parse warnings and a raw
preview. Nothing proceeds until you confirm the extracted table. Guards:
25 MB per file, 100,000 rows, 200 columns.

### 2. Data quality audit - cleaning only on your command
The audit runs automatically but **never cleans automatically**. It reports,
with counts: missing values, exact duplicates, constant and near-constant
columns, ID-like columns, type conflicts, numbers stored as text (currency,
commas, percent, accounting negatives), inconsistent category spellings,
mixed date formats, IQR outliers, high-cardinality categoricals, padded
whitespace, blank/duplicate headers, target imbalance, and leakage suspects
(post-outcome sounding names and near-perfect target correlation - flagged as
suspects only, never auto-dropped).

The cleaning plan lists each proposed operation with its reason, affected
rows/cells and risk level, with an approve/reject checkbox per operation.
Drop-column operations default to not approved. Nothing is applied until you
click **Clean Data**. You get a before/after summary, version history with
undo, a cleaning-log export and a cleaned-CSV export.

### 3. Cohere AI copilot + training plan
Enter your own Cohere API key (password field). The key stays in memory /
sessionStorage by default; an optional "remember in this browser" checkbox
stores it in localStorage with a security warning, and there is a clear-key
button. The key is never hardcoded, logged, or included in any export.

- Privacy default is **metadata only**: column names, types, statistics and
  quality issues - no raw rows. Including up to 20 sample rows is an explicit
  opt-in. You can preview the exact payload before anything is sent.
- Cohere (default model `command-a-03-2025`) returns a structured JSON
  training plan: problem type, target and rationale, dropped columns,
  leakage warnings, feature engineering, candidate models with rationale,
  primary metric, validation scheme, hyperparameter ranges, imbalance
  strategy and risks.
- The plan is parsed defensively and validated against your actual columns:
  unknown columns/models are rejected, ranges are clamped, and every fix is
  shown as a warning. The plan is fully editable and must be approved by you
  before training.
- No key, API error, or invalid JSON: a deterministic **local planner**
  produces the same-shaped plan from profile rules, clearly labelled as not
  AI, with the error shown honestly.
- Optional Cohere Embed turns a text column into PCA-reduced embedding
  features. Optional post-training Cohere interpretation is grounded only in
  computed metrics and labelled as AI interpretation.

**CORS caveat:** the app calls the Cohere API directly from the browser. If
Cohere blocks cross-origin browser calls in your environment, the app shows a
clear error and the local planner keeps you unblocked; a small serverless
proxy would be needed for the AI path in that case. No backend is included.

### 4. Strong ML engine (Web Worker, progress + cancel)
Models, all implemented in TypeScript and trained on your data in a worker:

- Histogram Gradient Boosting (binned split search, second-order
  gradient/Hessian leaf values, L2, row/column subsampling, early stopping)
- Random Forest, CART Decision Tree
- Logistic Regression (one-vs-rest), Ridge Regression (closed form)
- Gaussian Naive Bayes, k-Nearest Neighbours, Dummy baseline

Boosting path note: `@wlearn/xgboost` was spike-tested (it trains in Node),
but its browser bundle is about 5.6 MB with a CommonJS entry and risky worker
integration, so this version ships an honest from-scratch Histogram Gradient
Boosting instead. It is never labelled XGBoost or LightGBM.

Correctness features:

- **Leakage-safe pipeline:** imputation, encoding, scaling, target encoding
  (out-of-fold for training rows), TF-IDF vocabulary, feature selection and
  embedding PCA are fit inside each CV fold and on the training split only.
- Feature engineering from the plan: date parts (with cyclical month),
  text TF-IDF, target encoding, numeric interactions/ratios, log transform
  for skewed columns, quantile binning - all fold-safe.
- Seeded random-search hyperparameter optimization with a trial budget
  selector (10/30/60/100), scored on up to 3 folds, best config per family
  re-scored on all folds, live trial leaderboard.
- Validation schemes: stratified k-fold, group k-fold, time split, random.
- Class imbalance: class weights or random oversampling inside training
  folds only, never before splitting.
- Stacking ensemble from out-of-fold predictions with a logistic/ridge
  meta-learner, scored honestly by cross-validation over the OOF features.
- Platt probability calibration with calibration curve, Brier and log-loss
  before/after. Threshold explorer with precision/recall/F1 and FP/FN cost
  inputs for binary classification.

### 5. Results and explain
Leaderboard ranked by CV score, hyperparameter trials table, ROC and
precision-recall curves, confusion-matrix heatmap, calibration curve,
actual-vs-predicted and residual charts, permutation importance (grouped by
source column), partial dependence for top features, learning curve,
threshold/cost explorer, and a grounded question box that answers only from
computed results.

### 6. Predict and export
- Prediction explorer with editable inputs, class probabilities and
  occlusion explanation (change one feature to baseline, measure the delta).
- Batch prediction from a new file (same parsers), schema-match report,
  predictions CSV, and a PSI drift report versus the training data.
- Experiment history in localStorage with a comparison table and CSV export.
- Exports: cleaned CSV, holdout predictions CSV, model JSON, Markdown model
  card, training plan, cleaning log, and a Jupyter notebook (.ipynb) with
  reproducible pandas + scikit-learn starting code mirroring the chosen
  preprocessing, model and metrics.

## Benchmark (measured, reproducible)

Run it yourself:

```bash
npm install
npm run benchmark
```

The harness (`scripts/benchmark.mjs`) generates messy datasets in memory
(nothing is shipped in the app), then checks parsers (CSV, semicolon TXT,
JSON flattening, JSONL with a bad line, XLSX round-trip, generated text PDF),
audit detection of planted issues, approval-only cleaning, the local planner,
mocked Cohere plan validation (fenced JSON, unknown columns/models rejected,
non-JSON rejected), full training with HPO, stacking, calibration, batch
prediction, drift detection, a regression run, and notebook validity.

Latest measured results (Node, this repo):

- Parsers: all passed. PDF table extraction: 5 rows x 2 cols, confidence
  0.87 on a generated text PDF.
- Audit on a planted-mess 3,040-row churn table: 15 issues found, 40 exact
  duplicates, quality 73/100. Approved cleaning: 3,040 -> 3,000 rows,
  12 operations applied; input table verified unmutated.
- Classification (messy churn, 3,000 rows, 30-trial budget, 5 folds):
  Random Forest CV F1 0.733, holdout accuracy 0.873, F1 0.720, ROC-AUC
  0.814. Histogram Gradient Boosting CV F1 0.697, ROC-AUC 0.827. Logistic
  Regression CV F1 0.675, ROC-AUC 0.862. Dummy baseline CV F1 0.467.
- Regression (house price, 2,427 rows): Ridge holdout R2 0.987, Random
  Forest R2 0.981, Histogram Gradient Boosting R2 0.964, Dummy R2 -0.002.

These numbers are on generated benchmark data. Accuracy on your data depends
on your data - the app reports honest cross-validated and holdout metrics for
every run and never guarantees a score.

## Run locally

```bash
npm install
npm run dev
```

Production build:

```bash
npm run build
npm run preview
```

No environment variables are required. The Cohere key is entered in the
browser only (Step 3) and is never part of the build.

## Deploy

The app is a static site (`dist/` after `npm run build`).

- **Vercel:** import the GitHub repo, framework preset Vite, build command
  `npm run build`, output directory `dist`. No env vars needed.
- **Cloudflare Pages:** build command `npm run build`, output directory
  `dist`. No env vars needed.

## Packages

Two ZIPs are produced for handover:

- `insightforge-automl.zip` - clean source for GitHub/Vercel (no
  `node_modules`, no `dist`). Builds with `npm install && npm run build`.
- `insightforge-automl-full.zip` - heavy full package: the same source plus
  the production build and vendored runtime assets the app actually uses
  (PDF.js worker, Tesseract OCR worker/core WASM and English language data
  under `public/vendor/tesseract/`, which the app prefers over the CDN when
  present), docs and the benchmark harness. See `MANIFEST.md` inside it.

## Limitations (honest)

- PDF table extraction is heuristic (coordinate clustering). Scanned PDFs
  need OCR; complex multi-column layouts may extract imperfectly. Always
  check the extracted-table preview before confirming.
- OCR accuracy and speed depend on image quality; English only in this
  version. First OCR use downloads the engine/language data unless the
  vendored full package is deployed.
- Browser limits: 25 MB files, 100,000 rows, 200 columns; training uses at
  most 30,000 seeded-sampled rows (with a warning). Large HPO budgets on
  large data take minutes - training runs in a worker with progress and
  cancel.
- Cohere usage costs and rate limits are on your own key. Direct browser
  calls may be CORS-blocked in some environments (see caveat above); the
  local planner is the fallback.
- Calibration is fit on out-of-fold scores and evaluated on the holdout; it
  does not always improve Brier score - the app shows before/after honestly.
- The exported notebook is a reproducible starting point, not a bit-exact
  replica of the in-browser engine.

## Tech

React + Vite + TypeScript + Tailwind, Recharts for charts, SheetJS (xlsx),
PDF.js (pdfjs-dist), Tesseract.js, hyparquet, PapaParse. ML engine, audit,
planner and exports are modular TypeScript under `src/lib/`, training runs in
`src/workers/train.worker.ts`.
