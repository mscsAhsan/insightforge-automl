# InsightForge AutoML - Full Package Manifest

This heavy package contains everything needed to run, rebuild and verify
InsightForge AutoML Workbench with minimal downloads. No filler: every large
file is a runtime asset the app actually loads.

## Contents

- `src/` - full TypeScript source (about 7,500 lines): universal ingestion
  parsers, data-quality audit and approval-based cleaning, Cohere planner
  with local fallback, leakage-safe ML engine (Histogram Gradient Boosting,
  Random Forest, Logistic/Ridge, kNN, tree, Gaussian NB, dummy), HPO,
  stacking, calibration, explainability, drift, exports, 6-step UI.
- `scripts/benchmark.mjs` - benchmark/validation harness (`npm run benchmark`).
- `README.md` - features, measured benchmark results, deploy steps, limits.
- `package.json`, `package-lock.json`, Vite/Tailwind/TypeScript configs,
  `vercel.json`, `public/_redirects` - build and deploy configuration.
- `dist/` - production build, ready to deploy as a static site
  (Vercel / Cloudflare Pages / any static host). Includes the PDF.js worker
  (about 1.3 MB) and lazy chunks for SheetJS and PDF parsing.
- `public/vendor/tesseract/` - vendored OCR runtime assets. Vite copies
  `public/` into `dist/` on build, so after `npm run build` the deployed
  site serves them at `/vendor/tesseract/` and OCR works offline:
  - `worker.min.js` - Tesseract.js worker
  - `core/tesseract-core-lstm.js` + `.wasm` - OCR core (plain)
  - `core/tesseract-core-simd-lstm.js` + `.wasm` - OCR core (SIMD)
  - `core/tesseract-core-relaxedsimd-lstm.js` + `.wasm` - OCR core (relaxed SIMD)
  - `lang/eng.traineddata.gz` - English OCR language data (about 11 MB)
  The app probes `/vendor/tesseract/worker.min.js` and prefers these local
  assets; without them it falls back to the tesseract.js CDN defaults.
  The three core variants exist because the OCR runtime picks the best one
  the browser supports at load time.

## Not included

- `node_modules` (run `npm install` to rebuild from source)
- Any dataset - the app has no pre-made/sample data; you upload your own
- Any API key - the Cohere key is entered by the user in the browser only

## Use

- Deploy `dist/` directly, or
- `npm install && npm run build` to rebuild, `npm run dev` for development,
  `npm run benchmark` to reproduce the measured accuracy checks.
