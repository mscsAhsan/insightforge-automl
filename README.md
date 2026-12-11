# InsightForge AutoML

A data science lab for tabular supervised learning that runs entirely in the browser: exploratory data analysis (EDA), preprocessing, feature engineering, model training, evaluation and explainability. There is no backend, no paid API and no account. Uploaded data never leaves the browser tab.

Built with React + Vite + TypeScript + Tailwind CSS. CSV parsing uses PapaParse, charts use Recharts, and all machine learning is implemented in TypeScript in a Web Worker (`src/workers/ml.worker.ts`) so training never blocks the UI.

## Why classical ML in a worker (and no Transformers.js / WebGPU)

For tabular supervised learning, classical algorithms (logistic regression, trees, forests, k-NN, Naive Bayes) are the right tool: they train in milliseconds-to-seconds on CPU, need zero model download, and produce serializable artifacts. This project deliberately does not use Transformers.js or WebGPU - claiming them would add a large download for no modelling benefit on tabular data.

## Features

### Data
- Bring your own CSV: drag-and-drop or file picker (PapaParse), with a 20 MB guard prompt and a 50,000-row warning. There is no pre-loaded or built-in dataset - the app starts empty and only ever analyses files you upload.
- In-app guidance on CSV structure: header row, one observation per row, one target column, feature columns, missing values, and why ID / leakage columns should be removed.
- Save / load / delete your own uploaded dataset in IndexedDB, so you can return to it later in the same browser. Settings and the last dataset summary persist in localStorage.
- Target column selector and classification vs regression auto-detection (with manual override).
- Clear four-step workflow (1 Upload Data, 2 Explore, 3 Train Models, 4 Results and Explain) with steps locked until their prerequisites are met. Light theme by default, with a dark theme toggle.

### Explore (EDA)
- Per-column type, missing %, unique count, mean, median, std, min, quartiles, max, skewness, IQR outlier count, top categorical values.
- Target distribution chart, missing-values chart, a column explorer (histogram for numeric columns, category bars for categorical columns), and a Pearson correlation heatmap with a colour scale (pairwise-complete). Every chart has labelled axes, a legend, tooltips and a plain-language caption.

### Train
- Preprocessing fit on the training split only (no leakage): median imputation (numeric), mode imputation (categorical), optional standardization, one-hot encoding capped at 12 categories per column (rest grouped as `__other__`).
- Optional feature selection: top-k encoded features by ANOVA F-statistic (classification) or absolute correlation with the target (regression).
- Train/test split %, random seed, k-fold cross-validation (0 = off).
- Models, all implemented from scratch in TypeScript:
  - Classification: Logistic Regression (one-vs-rest, gradient descent, L2), k-Nearest Neighbors, Decision Tree (Gini), Random Forest (bagging + feature subsampling), Gaussian Naive Bayes.
  - Regression: Ridge Regression (closed-form), k-NN regressor, Decision Tree regressor (variance reduction), Random Forest regressor.
- Training runs in a Web Worker with progress reporting and a working cancel button.

### Evaluate
- Classification: accuracy, macro precision / recall / F1, ROC-AUC (binary, or macro one-vs-rest for multiclass), confusion matrix, ROC curve (binary).
- Regression: RMSE, MAE, R2, MAPE, actual-vs-predicted and residual plots.
- Cross-validation mean +/- std per model, training time, model comparison chart.
- Explainability: permutation importance per original feature (grouped one-hot columns, measured on the test set) and linear coefficients for Logistic / Ridge.

### Predict
- Prediction explorer: edit feature values and get a live prediction (with class probabilities) from any trained model. It uses the same serializable artifact + preprocessing code as evaluation.

### Insights
- Rule-grounded analyst panel: natural-language statements generated only from computed statistics and metrics. This is not an LLM and makes no external calls.
- Question box with a deterministic parser (for example "which feature is most important", "what is the accuracy", "missing values", "correlation with target", "outliers", "class balance", or a column name). Unknown questions return honest guidance instead of invented numbers.

### Export
- Test-set predictions CSV, model JSON (preprocessor + serializable artifact + metrics), Markdown report.

## Architecture

```
src/
  App.tsx               UI: Upload Data / Explore / Train Models / Results and Explain
  lib/
    types.ts            shared types, serializable model artifacts
    stats.ts            descriptive statistics, correlation, task detection, seeded RNG
    ml.ts               preprocessing, algorithms, metrics, training pipeline, predictArtifact
    insights.ts         rule-grounded insights + question parser
    idb.ts              minimal IndexedDB wrapper
  workers/
    ml.worker.ts        runs runTraining off the main thread, posts progress
public/
  _redirects            SPA fallback for Cloudflare Pages / Netlify-style hosts
vercel.json             SPA rewrite + build settings for Vercel
```

Model artifacts are plain JSON: logistic weights, ridge weights, k-NN stored points (capped at 5,000), tree nodes, forest trees, Naive Bayes parameters. `predictArtifact` in `src/lib/ml.ts` is shared by the worker (evaluation) and the UI (live prediction), so both paths compute identical predictions.

## Run locally

```bash
npm install
npm run dev        # development server
npm run build      # typecheck + production build into dist/
npm run preview    # preview the production build
```

## Deploy (free tiers)

No environment variables are required (see `.env.example`). Free-tier terms change over time - check the provider's current limits before relying on them.

### Vercel
1. Push this folder to a Git repository (or use `npx vercel` from this folder).
2. In Vercel, choose "Add New Project" and import the repository. If this app is a subfolder of a larger repo, set the Root Directory to this folder.
3. Framework preset: Vite. Build command: `npm run build`. Output directory: `dist`. (These are already in `vercel.json`.)
4. Deploy. No environment variables needed.

### Cloudflare Pages
1. Push this folder to a Git repository.
2. In Cloudflare dashboard: Workers & Pages - Create - Pages - Connect to Git.
3. Build command: `npm run build`. Build output directory: `dist`. If this app is a subfolder, set the root directory accordingly.
4. Deploy. `public/_redirects` provides the SPA fallback. No environment variables needed.

## Limitations (honest)

- Browser memory is the hard limit. Files over 20 MB prompt first; training uses a seeded cap of 30,000 rows; k-NN artifacts store at most 5,000 training points; permutation importance uses at most 800 test rows.
- One-hot encoding caps each categorical column at 12 categories. Very high-cardinality columns (IDs, free text) should be dropped before upload - the app does not do text embeddings or target encoding.
- No class-weighting / resampling for severe imbalance, no hyperparameter search, no calibration, no time-series split. The split is a seeded shuffle; for time-ordered data, results can be optimistic.
- Logistic regression uses full-batch gradient descent; on very wide encoded data, reduce iterations or enable feature selection.
- Insights are rule-based statements over computed numbers, not an LLM. They cannot reason beyond the statistics the app computes.
- Free hosting tiers (Vercel / Cloudflare Pages) change their limits over time; the app itself needs only static file hosting.

## License

MIT - see `LICENSE`.
