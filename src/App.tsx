import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import Papa from 'papaparse';
import {
  Bar, BarChart, CartesianGrid, Cell, LabelList, Legend, Line, LineChart,
  ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts';
import type { Row, Task, TrainOutput, TrainSettings } from './lib/types';
import { columnsOf, correlationMatrix, describeColumns, detectTask, fmt, toNumber } from './lib/stats';
import { MODEL_DEFS, applySelection, predictArtifact, transformRow } from './lib/ml';
import { answerQuestion, generateInsights } from './lib/insights';
import { idbDelete, idbLoad, idbSave } from './lib/idb';

type Step = 'upload' | 'explore' | 'train' | 'results';
type ResultView = 'evaluation' | 'explain' | 'predict' | 'insights';

const DEFAULT_SETTINGS: Omit<TrainSettings, 'target' | 'task'> = {
  testPct: 25, seed: 42, folds: 5, scale: true, featureSelection: false, topK: 15,
  models: ['logistic', 'knn', 'tree', 'forest', 'gnb'],
  trees: 60, maxDepth: 8, neighbors: 7, iterations: 400, learningRate: 0.3, alpha: 0.01,
};

const COLORS = {
  indigo: '#6366f1', violet: '#8b5cf6', teal: '#14b8a6', sky: '#0ea5e9',
  amber: '#f59e0b', rose: '#f43f5e', slate: '#94a3b8',
};
const SERIES = [COLORS.indigo, COLORS.teal, COLORS.violet, COLORS.sky, COLORS.amber, COLORS.rose];

const MODEL_INFO: Record<string, string> = {
  logistic: 'Linear classifier trained with gradient descent and L2 regularization. Fast, calibrated-style probabilities, easy to interpret.',
  ridge: 'Linear regression with L2 regularization, solved in closed form. A strong, interpretable baseline.',
  knn: 'Predicts from the closest training rows in standardized feature space. Simple and non-parametric.',
  tree: 'A single decision tree that splits features to reduce impurity or variance. Very interpretable.',
  forest: 'An ensemble of bagged decision trees with feature subsampling. Usually the strongest tabular model here.',
  gnb: 'Gaussian Naive Bayes: models each feature distribution per class. Very fast, works well on smaller data.',
};

const METRIC_LABEL: Record<string, string> = {
  accuracy: 'Accuracy', precision: 'Precision (macro)', recall: 'Recall (macro)',
  f1: 'F1 (macro)', rocAuc: 'ROC-AUC', rmse: 'RMSE', mae: 'MAE', r2: 'R2', mape: 'MAPE %',
};

function download(filename: string, content: string, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

const abbrev = (s: string, n = 18) => (s.length > n ? `${s.slice(0, n - 1)}...` : s);

function ChartTooltip({ active, payload, label }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-slate-200 bg-white px-3.5 py-2.5 text-[13px] shadow-xl dark:border-slate-700 dark:bg-slate-900">
      {label !== undefined && label !== '' && <p className="mb-1 font-bold text-slate-900 dark:text-white">{String(label)}</p>}
      {payload.map((p: any, i: number) => (
        <p key={i} className="flex items-center gap-2 text-slate-600 dark:text-slate-300">
          <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: p.color || p.fill || COLORS.indigo }} />
          <span>{p.name}:</span>
          <strong className="text-slate-900 dark:text-white">{typeof p.value === 'number' ? fmt(p.value, 4) : String(p.value)}</strong>
        </p>
      ))}
    </div>
  );
}

function ChartCard({ title, subtitle, caption, action, children }: {
  title: string; subtitle: string; caption?: string; action?: ReactNode; children: ReactNode;
}) {
  return (
    <section className="card p-5 sm:p-6">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="chart-title">{title}</h3>
          <p className="chart-sub">{subtitle}</p>
        </div>
        {action}
      </div>
      {children}
      {caption && <p className="chart-caption"><strong>How to read it:</strong> {caption}</p>}
    </section>
  );
}

function Kpi({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="kpi">
      <p className="kpi-label">{label}</p>
      <p className="kpi-value" title={value}>{value}</p>
      <p className="kpi-sub">{sub}</p>
    </div>
  );
}

function EmptyState({ title, body, actionLabel, onAction }: {
  title: string; body: string; actionLabel: string; onAction: () => void;
}) {
  return (
    <section className="card px-6 py-14 text-center">
      <div className="mx-auto mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-100 text-2xl font-extrabold text-indigo-600 dark:bg-indigo-950 dark:text-indigo-300">?</div>
      <h2 className="text-xl font-bold">{title}</h2>
      <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-slate-500 dark:text-slate-400">{body}</p>
      <button className="btn-primary mt-6" onClick={onAction}>{actionLabel}</button>
    </section>
  );
}

export default function App() {
  const [dark, setDark] = useState(() => localStorage.getItem('if-theme-v2') === 'dark');
  const [step, setStep] = useState<Step>('upload');
  const [resultView, setResultView] = useState<ResultView>('evaluation');
  const [rows, setRows] = useState<Row[]>([]);
  const [datasetName, setDatasetName] = useState('');
  const [target, setTarget] = useState('');
  const [taskMode, setTaskMode] = useState<'auto' | Task>('auto');
  const [settings, setSettings] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem('if-settings') ?? 'null');
      return { ...DEFAULT_SETTINGS, ...(saved ?? {}) } as typeof DEFAULT_SETTINGS;
    } catch { return DEFAULT_SETTINGS; }
  });
  const [output, setOutput] = useState<TrainOutput | null>(null);
  const [selectedModel, setSelectedModel] = useState('');
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState<{ pct: number; label: string } | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [exploreCol, setExploreCol] = useState('');
  const [predictValues, setPredictValues] = useState<Record<string, string>>({});
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [savedNote, setSavedNote] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const workerRef = useRef<Worker | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const hasData = rows.length > 0;
  const tick = dark ? '#cbd5e1' : '#475569';
  const grid = dark ? '#1e293b' : '#e8ebf5';
  const axisLabel = (value: string) => ({ value, position: 'insideBottom' as const, offset: -6, fill: tick, fontSize: 12, fontWeight: 600 });
  const yLabel = (value: string) => ({ value, angle: -90, position: 'insideLeft' as const, fill: tick, fontSize: 12, fontWeight: 600, style: { textAnchor: 'middle' as const } });

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('if-theme-v2', dark ? 'dark' : 'light');
  }, [dark]);

  useEffect(() => { localStorage.setItem('if-settings', JSON.stringify(settings)); }, [settings]);
  useEffect(() => {
    if (hasData) {
      localStorage.setItem('if-dataset-summary', JSON.stringify({ name: datasetName, rows: rows.length, target, savedAt: new Date().toISOString() }));
    }
  }, [datasetName, rows.length, target, hasData]);

  const cols = useMemo(() => columnsOf(rows), [rows]);
  const infos = useMemo(() => describeColumns(rows, cols), [rows, cols]);
  const correlations = useMemo(() => correlationMatrix(rows, infos), [rows, infos]);
  const detected = useMemo(() => detectTask(rows, target, infos), [rows, target, infos]);
  const task: Task = taskMode === 'auto' ? detected.task : taskMode;
  const numericCols = infos.filter((c) => c.kind === 'numeric').map((c) => c.name);
  const targetInfo = infos.find((c) => c.name === target);
  const totalCells = rows.length * cols.length;
  const missingCells = infos.reduce((a, c) => a + c.missing, 0);
  const missingPctAll = totalCells ? (missingCells / totalCells) * 100 : 0;

  const setDataset = (newRows: Row[], name: string, note: string) => {
    if (!newRows.length) { setError('That file contained no data rows. Check that the CSV has a header row plus data rows.'); return; }
    const newCols = columnsOf(newRows);
    if (newCols.length < 2) { setError('Dataset needs at least 2 columns: one or more feature columns plus a target column.'); return; }
    const newInfos = describeColumns(newRows, newCols);
    setRows(newRows); setDatasetName(name); setOutput(null); setSelectedModel(''); setAnswer('');
    setTarget(newCols[newCols.length - 1]);
    setTaskMode('auto');
    setExploreCol(newInfos.find((c) => c.kind === 'numeric')?.name ?? newCols[0]);
    setError('');
    setNotice(note + (newRows.length > 50000
      ? ` Warning: ${newRows.length.toLocaleString()} rows - training will use a seeded 30,000-row subset to protect browser memory.`
      : ''));
    setStep('upload');
  };

  const onUpload = (file: File) => {
    if (!/\.csv$/i.test(file.name) && file.type && !file.type.includes('csv')) {
      setError(`"${file.name}" does not look like a CSV file. Please upload a .csv file with a header row.`);
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      if (!window.confirm(`"${file.name}" is ${(file.size / 1048576).toFixed(1)} MB (over the 20 MB guard). Parsing may be slow or run out of browser memory. Continue?`)) return;
    }
    Papa.parse<Row>(file, {
      header: true, dynamicTyping: true, skipEmptyLines: 'greedy',
      complete: (res) => {
        const clean = (res.data as Row[]).filter((r) => r && Object.values(r).some((v) => v !== null && v !== ''));
        if (res.errors.length && !clean.length) { setError(`CSV parse error: ${res.errors[0].message}`); return; }
        setDataset(clean, file.name, `Loaded ${clean.length.toLocaleString()} rows from your file "${file.name}". Your data never leaves this browser tab. Pick the target column below, then continue to Explore.`);
      },
      error: (err) => setError(`Could not read file: ${err.message}`),
    });
  };

  const clearDataset = () => {
    setRows([]); setDatasetName(''); setTarget(''); setExploreCol('');
    setOutput(null); setSelectedModel(''); setNotice(''); setError(''); setAnswer('');
    setStep('upload');
  };

  const saveToIdb = async () => {
    if (!hasData) return;
    try {
      await idbSave({ name: datasetName, rows, savedAt: new Date().toISOString() });
      setSavedNote(`Saved your dataset "${datasetName}" (${rows.length.toLocaleString()} rows) in this browser (IndexedDB).`);
    } catch (e) { setError(`IndexedDB save failed: ${e instanceof Error ? e.message : 'unknown error'}`); }
  };
  const loadFromIdb = async () => {
    try {
      const saved = await idbLoad();
      if (!saved) { setSavedNote('You have no saved dataset in this browser yet. Upload a CSV first, then use "Save my dataset".'); return; }
      setDataset(saved.rows, saved.name, `Restored your saved dataset "${saved.name}" from this browser (saved ${new Date(saved.savedAt).toLocaleString()}).`);
    } catch (e) { setError(`IndexedDB load failed: ${e instanceof Error ? e.message : 'unknown error'}`); }
  };
  const deleteFromIdb = async () => {
    try { await idbDelete(); setSavedNote('Your saved dataset was deleted from this browser.'); }
    catch (e) { setError(`IndexedDB delete failed: ${e instanceof Error ? e.message : 'unknown error'}`); }
  };

  const train = () => {
    if (!hasData) { setError('Upload your CSV first, then train.'); setStep('upload'); return; }
    const models = settings.models.filter((id) => MODEL_DEFS.some((m) => m.id === id && m.tasks.includes(task)));
    if (!models.length) { setError(`Select at least one ${task} model in step 3.`); setStep('train'); return; }
    setError(''); setTraining(true); setProgress({ pct: 0, label: 'Starting worker' });
    const worker = new Worker(new URL('./workers/ml.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (e: MessageEvent) => {
      const msg = e.data as { type: string; pct?: number; label?: string; output?: TrainOutput; message?: string };
      if (msg.type === 'progress') setProgress({ pct: msg.pct ?? 0, label: msg.label ?? '' });
      else if (msg.type === 'result' && msg.output) {
        setOutput(msg.output); setSelectedModel(msg.output.bestModelId);
        setTraining(false); setProgress(null); worker.terminate(); workerRef.current = null;
        setNotice(`Training complete: ${msg.output.results.length} model(s) on ${msg.output.nTrain.toLocaleString()} train / ${msg.output.nTest.toLocaleString()} test rows. Best model: ${msg.output.results.find((r) => r.id === msg.output!.bestModelId)?.name}.`);
        setResultView('evaluation'); setStep('results');
      } else if (msg.type === 'error') {
        setError(msg.message ?? 'Training failed.'); setTraining(false); setProgress(null);
        worker.terminate(); workerRef.current = null;
      }
    };
    worker.onerror = (e) => {
      setError(`Worker error: ${e.message || 'the training worker crashed - try fewer rows, trees or folds.'}`);
      setTraining(false); setProgress(null); workerRef.current = null;
    };
    const full: TrainSettings = { ...settings, target, task, models };
    worker.postMessage({ type: 'train', rows, settings: full });
  };

  const cancelTrain = () => {
    workerRef.current?.terminate(); workerRef.current = null;
    setTraining(false); setProgress(null); setNotice('Training cancelled. No partial results were kept.');
  };

  const result = output?.results.find((r) => r.id === selectedModel) ?? output?.results[0];
  const bestResult = output?.results.find((r) => r.id === output.bestModelId);

  const resetPredictValues = () => {
    if (!output) return;
    const init: Record<string, string> = {};
    for (const f of output.preprocessor.features) {
      init[f.name] = f.kind === 'numeric' ? String(Math.round(f.median * 100) / 100) : f.mode;
    }
    setPredictValues(init);
  };
  useEffect(() => { resetPredictValues(); }, [output]); // eslint-disable-line react-hooks/exhaustive-deps

  const livePrediction = useMemo(() => {
    if (!output || !result) return null;
    const row: Row = {};
    for (const f of output.preprocessor.features) {
      const raw = predictValues[f.name] ?? '';
      row[f.name] = f.kind === 'numeric' ? (raw === '' ? null : Number(raw)) : raw;
    }
    return predictArtifact(result.artifact, applySelection(output.preprocessor, transformRow(output.preprocessor, row)));
  }, [output, result, predictValues]);

  const insightCtx = { datasetName, nRows: rows.length, infos, target, correlations, output };
  const insights = useMemo(
    () => (hasData ? generateInsights(insightCtx) : []),
    [hasData, datasetName, rows.length, infos, target, correlations, output], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const exportPredictions = () => {
    if (!output || !result) return;
    const lines = [`actual_${output.target},predicted_${output.target}${result.classes ? ',' + result.classes.map((c) => `prob_${c}`).join(',') : ''}`];
    result.testActual.forEach((a, i) => {
      const probs = result.testProbs?.[i]?.map((p) => p.toFixed(6)).join(',');
      lines.push(`${a},${typeof result.testPredicted[i] === 'number' ? (result.testPredicted[i] as number).toFixed(6) : result.testPredicted[i]}${probs ? ',' + probs : ''}`);
    });
    download(`predictions-${result.id}.csv`, lines.join('\n'), 'text/csv');
  };

  const exportModel = () => {
    if (!output || !result) return;
    download(`model-${result.id}.json`, JSON.stringify({
      app: 'InsightForge AutoML', exportedAt: new Date().toISOString(),
      task: output.task, target: output.target, model: result.name,
      metrics: result.metrics, cvScore: result.cvScore, cvStd: result.cvStd,
      preprocessor: output.preprocessor, artifact: result.artifact,
      note: 'Serializable model artifact. Predict by applying the preprocessor (impute, one-hot, scale, select) then the artifact rules documented in the README.',
    }, null, 2), 'application/json');
  };

  const exportReport = () => {
    const lines: string[] = [
      '# InsightForge AutoML report', '',
      `- Dataset: ${datasetName} (${rows.length.toLocaleString()} rows, ${cols.length} columns)`,
      `- Target: ${target} (${task})`, `- Generated: ${new Date().toISOString()}`, '',
      '## Column summary', '',
      '| Column | Type | Missing % | Unique | Mean | Median | Std | Skew | Outliers |',
      '|---|---|---|---|---|---|---|---|---|',
      ...infos.map((c) => `| ${c.name} | ${c.kind} | ${fmt(c.missingPct, 1)} | ${c.unique} | ${fmt(c.mean)} | ${fmt(c.median)} | ${fmt(c.std)} | ${fmt(c.skew, 2)} | ${c.outliers ?? '-'} |`),
      '',
    ];
    if (output) {
      lines.push(`## Models (${output.nTrain.toLocaleString()} train / ${output.nTest.toLocaleString()} test)`, '');
      for (const r of output.results) {
        lines.push(`### ${r.name}`, '',
          Object.entries(r.metrics).map(([k, v]) => `- ${k}: ${fmt(v, 4)}`).join('\n'),
          r.cvScore !== null ? `- cross-validation: ${fmt(r.cvScore, 4)} +/- ${fmt(r.cvStd ?? 0, 4)}` : '- cross-validation: off',
          `- top features (permutation): ${r.importance.slice(0, 5).map((i) => `${i.feature} (${fmt(i.drop, 3)})`).join(', ')}`, '');
      }
    }
    lines.push('## Insights (rule-grounded, computed from the data)', '', ...insights.map((i) => `- ${i}`), '',
      'All computation ran locally in the browser. No data was sent to a server.');
    download('insightforge-report.md', lines.join('\n'), 'text/markdown');
  };

  /* ---------------- chart data ---------------- */
  const exploreInfo = infos.find((c) => c.name === exploreCol);
  const columnChart = useMemo(() => {
    if (!exploreInfo) return { kind: 'none' as const, data: [] as any[], caption: '' };
    if (exploreInfo.kind === 'numeric') {
      const vals = rows.map((r) => toNumber(r[exploreCol])).filter((v): v is number => v !== null);
      if (!vals.length) return { kind: 'none' as const, data: [], caption: '' };
      const min = Math.min(...vals); const max = Math.max(...vals);
      const bins = Math.min(24, Math.max(8, Math.round(Math.sqrt(vals.length))));
      const width = (max - min) / bins || 1;
      const data = Array.from({ length: bins }, (_, i) => ({
        center: min + (i + 0.5) * width,
        range: `${fmt(min + i * width, 2)} to ${fmt(min + (i + 1) * width, 2)}`,
        count: 0,
      }));
      for (const v of vals) data[Math.min(bins - 1, Math.floor((v - min) / width))].count++;
      const peak = data.reduce((a, b) => (b.count > a.count ? b : a), data[0]);
      return {
        kind: 'histogram' as const, data,
        caption: `Each bar counts rows whose ${exploreCol} falls in that value range. The tallest bar (${peak.range}) holds ${peak.count.toLocaleString()} rows. Mean ${fmt(exploreInfo.mean)}, median ${fmt(exploreInfo.median)}, skew ${fmt(exploreInfo.skew, 2)} - a mean far from the median signals a long tail.`,
      };
    }
    const data = (exploreInfo.topValues ?? []).map((t) => ({ name: abbrev(t.value, 22), full: t.value, count: t.count }));
    return {
      kind: 'categorical' as const, data,
      caption: data.length
        ? `Top categories of ${exploreCol} by row count. The most common value is "${data[0].full}" with ${data[0].count.toLocaleString()} rows (${fmt((data[0].count / Math.max(rows.length, 1)) * 100, 1)}% of the dataset).`
        : '',
    };
  }, [rows, exploreCol, exploreInfo]);

  const missingData = useMemo(
    () => infos.map((c) => ({ name: abbrev(c.name, 24), full: c.name, missingPct: Math.round(c.missingPct * 10) / 10, missing: c.missing }))
      .sort((a, b) => b.missingPct - a.missingPct),
    [infos],
  );

  const targetChart = useMemo(() => {
    if (!targetInfo) return { data: [] as any[], caption: '', isClass: false };
    const counts = new Map<string, number>();
    for (const r of rows) {
      const v = r[target];
      if (v === null || v === undefined || v === '') continue;
      counts.set(String(v), (counts.get(String(v)) ?? 0) + 1);
    }
    const isClass = task === 'classification' || counts.size <= 20;
    if (isClass) {
      const data = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 15)
        .map(([name, count]) => ({ name: abbrev(name, 20), full: name, count, pct: Math.round((count / Math.max(rows.length, 1)) * 1000) / 10 }));
      const top = data[0];
      return {
        data, isClass: true,
        caption: top ? `Class balance of the target "${target}". The largest class "${top.full}" is ${top.pct}% of rows. Strong imbalance means accuracy alone is misleading - compare macro F1 in step 4.` : '',
      };
    }
    const vals = rows.map((r) => toNumber(r[target])).filter((v): v is number => v !== null);
    const min = Math.min(...vals); const max = Math.max(...vals);
    const bins = 20; const width = (max - min) / bins || 1;
    const data = Array.from({ length: bins }, (_, i) => ({ center: min + (i + 0.5) * width, range: `${fmt(min + i * width, 2)} to ${fmt(min + (i + 1) * width, 2)}`, count: 0 }));
    for (const v of vals) data[Math.min(bins - 1, Math.floor((v - min) / width))].count++;
    return {
      data, isClass: false,
      caption: `Distribution of the numeric target "${target}" (mean ${fmt(targetInfo.mean)}, median ${fmt(targetInfo.median)}). A skewed target can make regression harder; RMSE will be dominated by large values.`,
    };
  }, [rows, target, targetInfo, task]);

  const strongestPair = useMemo(() => {
    let best: { a: string; b: string; r: number } | null = null;
    correlations.cols.forEach((a, i) => correlations.cols.forEach((b, j) => {
      if (j <= i) return;
      const r = correlations.matrix[i][j];
      if (!best || Math.abs(r) > Math.abs(best.r)) best = { a, b, r };
    }));
    return best as { a: string; b: string; r: number } | null;
  }, [correlations]);

  const comparisonData = useMemo(() => {
    if (!output) return [];
    return output.results.map((r) => output.task === 'classification'
      ? {
          name: abbrev(r.name, 20), full: r.name,
          Accuracy: r.metrics.accuracy, Precision: r.metrics.precision,
          Recall: r.metrics.recall, F1: r.metrics.f1,
          ...(r.metrics.rocAuc !== undefined ? { 'ROC-AUC': r.metrics.rocAuc } : {}),
        }
      : {
          name: abbrev(r.name, 20), full: r.name,
          R2: r.metrics.r2,
          ...(r.cvScore !== null ? { 'CV R2': r.cvScore } : {}),
        });
  }, [output]);

  const importanceData = useMemo(
    () => (result ? [...result.importance].sort((a, b) => b.drop - a.drop).slice(0, 12)
      .map((d) => ({ ...d, label: abbrev(d.feature, 26) })) : []),
    [result],
  );

  const scatterData = useMemo(() => {
    if (!output || !result || output.task !== 'regression') return { points: [] as any[], lo: 0, hi: 1 };
    const points = result.testActual.slice(0, 600).map((a, i) => ({
      actual: a as number, predicted: result.testPredicted[i] as number,
      residual: (a as number) - (result.testPredicted[i] as number),
    }));
    const all = points.flatMap((p) => [p.actual, p.predicted]);
    const lo = Math.min(...all); const hi = Math.max(...all);
    const pad = (hi - lo) * 0.05 || 1;
    return { points, lo: lo - pad, hi: hi + pad };
  }, [output, result]);

  const rocData = useMemo(
    () => (result?.roc ?? []).map((p) => ({ ...p, diagonal: p.fpr })),
    [result],
  );

  const numField = (label: string, key: keyof typeof DEFAULT_SETTINGS, min: number, max: number, stepSize = 1, help?: string) => (
    <div>
      <label className="label">{label}</label>
      <input type="number" className="input" min={min} max={max} step={stepSize}
        value={settings[key] as number}
        onChange={(e) => setSettings({ ...settings, [key]: Number(e.target.value) })} />
      {help && <p className="hint mt-1">{help}</p>}
    </div>
  );

  const steps: { id: Step; label: string; sub: string; enabled: boolean; done: boolean }[] = [
    { id: 'upload', label: 'Upload Data', sub: hasData ? `${rows.length.toLocaleString()} rows loaded` : 'Your CSV file', enabled: true, done: hasData && step !== 'upload' },
    { id: 'explore', label: 'Explore', sub: 'Statistics and charts', enabled: hasData, done: !!output && step !== 'explore' },
    { id: 'train', label: 'Train Models', sub: 'Compare algorithms', enabled: hasData, done: !!output && step !== 'train' },
    { id: 'results', label: 'Results and Explain', sub: 'Metrics, importance, predict', enabled: !!output, done: false },
  ];

  const fileInput = (
    <input ref={fileRef} type="file" accept=".csv,text/csv" className="hidden"
      onChange={(e) => { const f = e.target.files?.[0]; if (f) onUpload(f); e.target.value = ''; }} />
  );

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-40 border-b border-slate-200/80 bg-white/85 backdrop-blur-md dark:border-slate-800 dark:bg-[#0b1120]/85">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-600 to-teal-500 text-lg font-extrabold text-white shadow-lg">IF</div>
            <div>
              <h1 className="text-lg font-extrabold leading-tight tracking-tight sm:text-xl">
                InsightForge <span className="text-indigo-600 dark:text-indigo-400">AutoML</span>
              </h1>
              <p className="text-xs text-slate-500 dark:text-slate-400">Tabular machine learning on your own CSV - 100% in your browser</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {hasData && <span className="chip hidden sm:inline-flex">{datasetName} - {rows.length.toLocaleString()} rows</span>}
            <button className="btn-ghost px-3.5 py-2" onClick={() => setDark(!dark)} aria-label="Toggle theme">
              {dark ? 'Light theme' : 'Dark theme'}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 pb-14 pt-6 sm:px-6">
        <nav className="mb-6 grid grid-cols-2 gap-2.5 lg:grid-cols-4" aria-label="Workflow steps">
          {steps.map((s, i) => (
            <button key={s.id} disabled={!s.enabled}
              title={s.enabled ? s.label : s.id === 'results' ? 'Train a model first (step 3)' : 'Upload your CSV first (step 1)'}
              className={`step-btn ${step === s.id ? 'step-active' : !s.enabled ? 'step-disabled' : s.done ? 'step-done' : 'step-idle'}`}
              onClick={() => s.enabled && setStep(s.id)}>
              <span className={`step-num ${step === s.id ? 'bg-white/20 text-white' : s.done ? 'bg-teal-600 text-white' : 'bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300'}`}>
                {s.done ? 'OK' : i + 1}
              </span>
              <span className="min-w-0">
                <span className="block truncate text-sm font-bold">{s.label}</span>
                <span className={`block truncate text-xs ${step === s.id ? 'text-indigo-100' : 'text-slate-500 dark:text-slate-400'}`}>{s.sub}</span>
              </span>
            </button>
          ))}
        </nav>

        {error && (
          <div className="mb-5 rounded-2xl border border-rose-300 bg-rose-50 px-5 py-4 text-sm font-medium text-rose-800 dark:border-rose-900 dark:bg-rose-950/60 dark:text-rose-200">
            {error}
          </div>
        )}
        {notice && !error && (
          <div className="mb-5 rounded-2xl border border-teal-300 bg-teal-50 px-5 py-4 text-sm font-medium text-teal-900 dark:border-teal-900 dark:bg-teal-950/60 dark:text-teal-100">
            {notice}
          </div>
        )}
        {training && progress && (
          <div className="card mb-5 p-5">
            <div className="mb-2 flex items-center justify-between text-sm font-semibold">
              <span>{progress.label}...</span><span>{progress.pct}%</span>
            </div>
            <div className="h-3 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
              <div className="h-full rounded-full bg-gradient-to-r from-indigo-600 to-teal-500 transition-all" style={{ width: `${progress.pct}%` }} />
            </div>
            <button className="btn-ghost mt-3" onClick={cancelTrain}>Cancel training</button>
          </div>
        )}

        {step === 'upload' && !hasData && (
          <div className="space-y-5">
            <section className="overflow-hidden rounded-3xl bg-gradient-to-br from-indigo-700 via-indigo-600 to-teal-600 px-6 py-10 text-white shadow-xl sm:px-10">
              <p className="text-xs font-bold uppercase tracking-[0.18em] text-indigo-200">Data science - supervised learning</p>
              <h2 className="mt-2 max-w-2xl text-3xl font-extrabold leading-tight tracking-tight sm:text-4xl">
                Upload your CSV. Explore it, train models, and explain the results.
              </h2>
              <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-indigo-100">
                Classification or regression on your own tabular data: exploratory analysis, preprocessing,
                five algorithms compared with cross-validation, permutation importance and live predictions.
                Everything runs locally in this tab - no server, no account, no paid API.
              </p>
              <div className="mt-6 flex flex-wrap gap-2 text-xs font-semibold">
                {['Your data stays in your browser', 'No pre-loaded dataset', 'Free static hosting'].map((t) => (
                  <span key={t} className="rounded-full bg-white/15 px-3.5 py-1.5 ring-1 ring-white/30">{t}</span>
                ))}
              </div>
            </section>

            <div className="grid gap-5 lg:grid-cols-5">
              <section className="card p-5 sm:p-6 lg:col-span-3">
                <h3 className="chart-title">1. Choose your CSV file</h3>
                <p className="chart-sub mb-5">Drag and drop it here, or click to browse. Comma-separated, UTF-8, with a header row.</p>
                <div
                  role="button" tabIndex={0} aria-label="Upload your CSV file"
                  className={`dropzone ${dragOver ? 'dropzone-over' : 'dropzone-idle'}`}
                  onClick={() => fileRef.current?.click()}
                  onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') fileRef.current?.click(); }}
                  onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault(); setDragOver(false);
                    const f = e.dataTransfer.files?.[0];
                    if (f) onUpload(f);
                  }}>
                  <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-full bg-indigo-600 text-2xl font-extrabold text-white shadow-lg">CSV</div>
                  <p className="text-lg font-bold text-slate-900 dark:text-white">Drop your CSV here</p>
                  <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">or click anywhere in this box to pick a file</p>
                  <span className="btn-primary mt-5">Browse files</span>
                  <p className="hint mt-4">Files over 20 MB ask for confirmation first. Training uses at most 30,000 rows to protect browser memory.</p>
                </div>
                {fileInput}
                <div className="mt-5 flex flex-wrap items-center gap-2">
                  <button className="btn-ghost" onClick={loadFromIdb}>Load my saved dataset</button>
                  <button className="btn-ghost" onClick={deleteFromIdb}>Delete saved dataset</button>
                </div>
                {savedNote && <p className="mt-3 text-sm text-slate-500 dark:text-slate-400">{savedNote}</p>}
                <p className="hint mt-2">Saved datasets are only your own previously uploaded files, stored in this browser (IndexedDB). Nothing is pre-loaded for you.</p>
              </section>

              <section className="card p-5 sm:p-6 lg:col-span-2">
                <h3 className="chart-title">What a good dataset looks like</h3>
                <p className="chart-sub mb-4">Structure example only - this table is not loaded data.</p>
                <div className="table-wrap">
                  <table className="data-table">
                    <thead><tr><th>age</th><th className="num">income</th><th>city</th><th className="num">visits</th><th>target</th></tr></thead>
                    <tbody>
                      <tr><td className="num">34</td><td className="num">52000</td><td>Lahore</td><td className="num">7</td><td>Yes</td></tr>
                      <tr><td className="num">51</td><td className="num">86000</td><td>Karachi</td><td className="num">2</td><td>No</td></tr>
                      <tr><td className="num">27</td><td className="num">39000</td><td>Lahore</td><td className="num">11</td><td>Yes</td></tr>
                    </tbody>
                  </table>
                </div>
                <ul className="mt-5 space-y-2.5 text-sm leading-relaxed text-slate-600 dark:text-slate-300">
                  <li><strong className="text-slate-900 dark:text-white">Header row first</strong> - column names in row 1, one observation per row after that.</li>
                  <li><strong className="text-slate-900 dark:text-white">One target column (y)</strong> - the value you want to predict, such as a class label or a number.</li>
                  <li><strong className="text-slate-900 dark:text-white">Feature columns (X)</strong> - numeric or categorical columns that may explain the target.</li>
                  <li><strong className="text-slate-900 dark:text-white">Missing values are OK</strong> - empty cells are imputed during training.</li>
                  <li><strong className="text-slate-900 dark:text-white">Remove ID and leakage columns</strong> before upload if you can - row IDs and columns derived from the target mislead models.</li>
                  <li><strong className="text-slate-900 dark:text-white">More rows help</strong> - a few hundred rows or more gives much more reliable metrics.</li>
                </ul>
              </section>
            </div>
          </div>
        )}

        {step === 'upload' && hasData && (
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Kpi label="Rows" value={rows.length.toLocaleString()} sub={`from ${datasetName}`} />
              <Kpi label="Columns" value={String(cols.length)} sub={`${numericCols.length} numeric - ${cols.length - numericCols.length} categorical`} />
              <Kpi label="Missing cells" value={`${fmt(missingPctAll, 1)}%`} sub={`${missingCells.toLocaleString()} of ${totalCells.toLocaleString()} cells`} />
              <Kpi label="Target" value={target || '-'} sub={`${task} - ${targetInfo ? `${targetInfo.unique} distinct values` : ''}`} />
            </div>

            <section className="card p-5 sm:p-6">
              <h3 className="chart-title">Choose what to predict</h3>
              <p className="chart-sub mb-5">Pick the target column (y). Every other column becomes a feature (X).</p>
              <div className="grid gap-4 md:grid-cols-3">
                <div>
                  <label className="label">Target column (y)</label>
                  <select className="input" value={target} onChange={(e) => { setTarget(e.target.value); setOutput(null); }}>
                    {cols.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                </div>
                <div>
                  <label className="label">Task type</label>
                  <select className="input" value={taskMode} onChange={(e) => { setTaskMode(e.target.value as 'auto' | Task); setOutput(null); }}>
                    <option value="auto">Auto-detect ({detected.task})</option>
                    <option value="classification">Classification (predict a class)</option>
                    <option value="regression">Regression (predict a number)</option>
                  </select>
                </div>
                <div className="flex items-end gap-2">
                  <button className="btn-primary flex-1 py-3" onClick={() => setStep('explore')}>Continue to Explore</button>
                  <button className="btn-secondary flex-1 py-3" onClick={() => setStep('train')}>Skip to Train</button>
                </div>
              </div>
              <p className="hint mt-3">Detection: {detected.reason} Change the task type above if that is wrong. Regression needs a numeric target.</p>
              <div className="mt-6 flex flex-wrap gap-2 border-t border-slate-100 pt-5 dark:border-slate-800">
                <button className="btn-ghost" onClick={() => fileRef.current?.click()}>Replace with another CSV</button>
                {fileInput}
                <button className="btn-ghost" onClick={saveToIdb}>Save my dataset in this browser</button>
                <button className="btn-ghost" onClick={loadFromIdb}>Load my saved dataset</button>
                <button className="btn-ghost" onClick={deleteFromIdb}>Delete saved dataset</button>
                <button className="btn-ghost" onClick={clearDataset}>Clear dataset</button>
              </div>
              {savedNote && <p className="mt-3 text-sm text-slate-500 dark:text-slate-400">{savedNote}</p>}
            </section>

            <section className="card p-5 sm:p-6">
              <h3 className="chart-title">Data preview</h3>
              <p className="chart-sub mb-4">First 12 rows of your file. The target column is highlighted.</p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>{cols.map((c) => (
                      <th key={c} className={infos.find((i) => i.name === c)?.kind === 'numeric' ? 'num' : ''}>
                        <span className={c === target ? 'text-indigo-600 dark:text-indigo-400' : ''}>{c}{c === target ? ' (y)' : ''}</span>
                      </th>
                    ))}</tr>
                  </thead>
                  <tbody>
                    {rows.slice(0, 12).map((r, i) => (
                      <tr key={i}>
                        {cols.map((c) => (
                          <td key={c} className={infos.find((x) => x.name === c)?.kind === 'numeric' ? 'num' : ''}>
                            {r[c] === null || r[c] === undefined || r[c] === ''
                              ? <span className="italic text-slate-400">missing</span> : String(r[c])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </div>
        )}

        {step === 'explore' && !hasData && (
          <EmptyState title="No dataset yet" body="Exploration needs your data first. Upload a CSV in step 1 and the statistics and charts will appear here."
            actionLabel="Go to Upload Data" onAction={() => setStep('upload')} />
        )}

        {step === 'explore' && hasData && (
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Kpi label="Rows" value={rows.length.toLocaleString()} sub={datasetName} />
              <Kpi label="Features + target" value={String(cols.length)} sub={`${numericCols.length} numeric - ${cols.length - numericCols.length} categorical`} />
              <Kpi label="Missing data" value={`${fmt(missingPctAll, 1)}%`} sub="of all cells - imputed at training time" />
              <Kpi label="Target" value={target} sub={`${task} - ${targetInfo?.unique ?? 0} distinct values`} />
            </div>

            <div className="grid gap-5 xl:grid-cols-2">
              <ChartCard
                title={`Target distribution - ${target}`}
                subtitle={targetChart.isClass ? 'Rows per class in your target column' : 'Histogram of your numeric target'}
                caption={targetChart.caption}>
                <ResponsiveContainer width="100%" height={330}>
                  {targetChart.isClass ? (
                    <BarChart data={targetChart.data} margin={{ top: 24, right: 16, bottom: 28, left: 8 }}>
                      <CartesianGrid stroke={grid} vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 12, fill: tick }} interval={0} angle={targetChart.data.length > 6 ? -25 : 0} textAnchor={targetChart.data.length > 6 ? 'end' : 'middle'} height={targetChart.data.length > 6 ? 64 : 40} label={axisLabel('Class')} />
                      <YAxis tick={{ fontSize: 12, fill: tick }} label={yLabel('Rows')} />
                      <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(99,102,241,0.12)' : 'rgba(99,102,241,0.07)' }} />
                      <Legend wrapperStyle={{ fontSize: 13 }} />
                      <Bar dataKey="count" name="Rows" radius={[8, 8, 0, 0]}>
                        {targetChart.data.map((_: any, i: number) => <Cell key={i} fill={SERIES[i % SERIES.length]} />)}
                        <LabelList dataKey="pct" position="top" formatter={(v: any) => `${v}%`} style={{ fontSize: 12, fontWeight: 700, fill: tick }} />
                      </Bar>
                    </BarChart>
                  ) : (
                    <BarChart data={targetChart.data} margin={{ top: 16, right: 16, bottom: 28, left: 8 }} barCategoryGap={1}>
                      <CartesianGrid stroke={grid} vertical={false} />
                      <XAxis dataKey="center" type="number" domain={['dataMin', 'dataMax']} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={axisLabel(target)} />
                      <YAxis tick={{ fontSize: 12, fill: tick }} label={yLabel('Rows')} />
                      <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(99,102,241,0.12)' : 'rgba(99,102,241,0.07)' }} />
                      <Legend wrapperStyle={{ fontSize: 13 }} />
                      <Bar dataKey="count" name="Rows per bin" fill={COLORS.indigo} radius={[5, 5, 0, 0]} />
                    </BarChart>
                  )}
                </ResponsiveContainer>
              </ChartCard>

              <ChartCard
                title="Missing values by column"
                subtitle="Percentage of empty cells in each column, worst first"
                caption={missingData[0] && missingData[0].missingPct > 0
                  ? `"${missingData[0].full}" has the most missing data at ${missingData[0].missingPct}%. Missing numeric values are filled with the training median and categorical values with the mode, so training still works - but very high missingness weakens a feature.`
                  : 'Your dataset has no missing values. Nothing needs imputation.'}>
                <ResponsiveContainer width="100%" height={Math.max(330, missingData.length * 30)}>
                  <BarChart data={missingData} layout="vertical" margin={{ top: 8, right: 56, bottom: 28, left: 8 }}>
                    <CartesianGrid stroke={grid} horizontal={false} />
                    <XAxis type="number" domain={[0, Math.max(10, Math.ceil(Math.max(...missingData.map((d) => d.missingPct), 0) * 1.15))]} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => `${v}%`} label={axisLabel('Missing (%)')} />
                    <YAxis type="category" dataKey="name" width={150} tick={{ fontSize: 12, fill: tick }} />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(20,184,166,0.10)' : 'rgba(20,184,166,0.06)' }} />
                    <Legend wrapperStyle={{ fontSize: 13 }} />
                    <Bar dataKey="missingPct" name="Missing %" fill={COLORS.teal} radius={[0, 8, 8, 0]}>
                      <LabelList dataKey="missingPct" position="right" formatter={(v: any) => `${v}%`} style={{ fontSize: 12, fontWeight: 700, fill: tick }} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </ChartCard>
            </div>

            <ChartCard
              title="Column explorer"
              subtitle="Pick any column to see its distribution"
              caption={columnChart.caption}
              action={(
                <select className="input w-60" value={exploreCol} onChange={(e) => setExploreCol(e.target.value)} aria-label="Column to explore">
                  {cols.map((c) => <option key={c} value={c}>{c}{c === target ? ' (target)' : ''}</option>)}
                </select>
              )}>
              {columnChart.kind === 'histogram' ? (
                <ResponsiveContainer width="100%" height={340}>
                  <BarChart data={columnChart.data} margin={{ top: 16, right: 16, bottom: 28, left: 8 }} barCategoryGap={1}>
                    <CartesianGrid stroke={grid} vertical={false} />
                    <XAxis dataKey="center" type="number" domain={['dataMin', 'dataMax']} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={axisLabel(exploreCol)} />
                    <YAxis tick={{ fontSize: 12, fill: tick }} label={yLabel('Rows')} />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(99,102,241,0.12)' : 'rgba(99,102,241,0.07)' }} />
                    <Legend wrapperStyle={{ fontSize: 13 }} />
                    <Bar dataKey="count" name="Rows per bin" fill={COLORS.violet} radius={[5, 5, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              ) : columnChart.kind === 'categorical' ? (
                <ResponsiveContainer width="100%" height={340}>
                  <BarChart data={columnChart.data} margin={{ top: 24, right: 16, bottom: 28, left: 8 }}>
                    <CartesianGrid stroke={grid} vertical={false} />
                    <XAxis dataKey="name" tick={{ fontSize: 12, fill: tick }} interval={0} angle={columnChart.data.length > 5 ? -25 : 0} textAnchor={columnChart.data.length > 5 ? 'end' : 'middle'} height={columnChart.data.length > 5 ? 70 : 40} label={axisLabel(exploreCol)} />
                    <YAxis tick={{ fontSize: 12, fill: tick }} label={yLabel('Rows')} />
                    <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(20,184,166,0.10)' : 'rgba(20,184,166,0.06)' }} />
                    <Legend wrapperStyle={{ fontSize: 13 }} />
                    <Bar dataKey="count" name="Rows" radius={[8, 8, 0, 0]}>
                      {columnChart.data.map((_: any, i: number) => <Cell key={i} fill={SERIES[i % SERIES.length]} />)}
                      <LabelList dataKey="count" position="top" formatter={(v: any) => Number(v).toLocaleString()} style={{ fontSize: 12, fontWeight: 700, fill: tick }} />
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <p className="py-10 text-center text-sm text-slate-500">No values to chart in this column.</p>
              )}
              {exploreInfo && (
                <div className="mt-4 grid grid-cols-2 gap-3 text-center sm:grid-cols-4">
                  {[
                    ['Type', exploreInfo.kind],
                    ['Missing', `${fmt(exploreInfo.missingPct, 1)}%`],
                    ['Distinct values', String(exploreInfo.unique)],
                    exploreInfo.kind === 'numeric'
                      ? ['IQR outliers', String(exploreInfo.outliers ?? 0)]
                      : ['Top value', exploreInfo.topValues?.[0] ? `${exploreInfo.topValues[0].value} (${exploreInfo.topValues[0].count})` : '-'],
                  ].map(([k, v]) => (
                    <div key={k} className="rounded-2xl bg-slate-50 px-3 py-3 dark:bg-slate-800/60">
                      <p className="text-[11px] font-bold uppercase tracking-wide text-slate-500">{k}</p>
                      <p className="mt-0.5 truncate font-bold" title={v}>{v}</p>
                    </div>
                  ))}
                </div>
              )}
            </ChartCard>

            <ChartCard
              title="Correlation heatmap (numeric columns)"
              subtitle="Pearson correlation between every pair of numeric columns"
              caption={strongestPair
                ? `Indigo means the columns rise together, rose means one rises as the other falls, pale means little linear relationship. Strongest pair: ${strongestPair.a} and ${strongestPair.b} at r = ${fmt(strongestPair.r, 2)}. Correlation is not causation, and near-duplicate features (r close to 1 or -1) add little extra signal.`
                : 'Need at least two numeric columns to compute correlations.'}>
              {correlations.cols.length > 1 ? (
                <>
                  <div className="overflow-auto pb-2">
                    <div className="inline-block min-w-full">
                      <div className="grid" style={{ gridTemplateColumns: `150px repeat(${correlations.cols.length}, minmax(58px, 1fr))` }}>
                        <div />
                        {correlations.cols.map((c) => (
                          <div key={c} className="flex h-24 items-end justify-center pb-2">
                            <span className="max-w-[90px] origin-bottom-left -rotate-45 truncate text-xs font-semibold text-slate-500 dark:text-slate-400" title={c}>{abbrev(c, 16)}</span>
                          </div>
                        ))}
                        {correlations.cols.map((rowName, i) => (
                          <Fragment key={rowName}>
                            <div key={`${rowName}-label`} className="flex items-center truncate pr-3 text-[13px] font-semibold" title={rowName}>{abbrev(rowName, 20)}</div>
                            {correlations.matrix[i].map((r, j) => (
                              <div key={`${i}-${j}`} title={`${rowName} vs ${correlations.cols[j]}: r = ${fmt(r, 3)}`}
                                className="m-[2px] flex h-12 items-center justify-center rounded-lg text-[13px] font-bold tabular-nums transition hover:scale-[1.04]"
                                style={{
                                  backgroundColor: r >= 0
                                    ? `rgba(99,102,241,${0.08 + Math.abs(r) * 0.88})`
                                    : `rgba(244,63,94,${0.08 + Math.abs(r) * 0.88})`,
                                  color: Math.abs(r) > 0.45 ? '#ffffff' : dark ? '#e2e8f0' : '#334155',
                                }}>
                                {fmt(r, 2)}
                              </div>
                            ))}
                          </Fragment>
                        ))}
                      </div>
                    </div>
                  </div>
                  <div className="mt-3 flex items-center gap-3 text-xs font-semibold text-slate-500 dark:text-slate-400">
                    <span>-1 (opposite)</span>
                    <div className="h-3 flex-1 rounded-full" style={{ background: 'linear-gradient(90deg, rgba(244,63,94,0.95), rgba(244,63,94,0.12), rgba(99,102,241,0.12), rgba(99,102,241,0.95))' }} />
                    <span>0</span>
                    <span className="sr-only">colour scale from -1 to +1</span>
                    <span>+1 (together)</span>
                  </div>
                </>
              ) : (
                <p className="py-8 text-center text-sm text-slate-500">Your dataset has fewer than two numeric columns, so there is no correlation matrix to draw.</p>
              )}
            </ChartCard>

            <section className="card p-5 sm:p-6">
              <h3 className="chart-title">Column statistics</h3>
              <p className="chart-sub mb-4">Descriptive statistics for every column in your file.</p>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Column</th><th>Type</th><th className="num">Missing %</th><th className="num">Unique</th>
                      <th className="num">Mean</th><th className="num">Median</th><th className="num">Std</th>
                      <th className="num">Min</th><th className="num">Q1</th><th className="num">Q3</th><th className="num">Max</th>
                      <th className="num">Skew</th><th className="num">IQR outliers</th><th>Top values</th>
                    </tr>
                  </thead>
                  <tbody>
                    {infos.map((c) => (
                      <tr key={c.name}>
                        <td className="font-semibold">{c.name}{c.name === target ? <span className="text-indigo-600 dark:text-indigo-400"> (y)</span> : ''}</td>
                        <td><span className="chip">{c.kind}</span></td>
                        <td className="num">{fmt(c.missingPct, 1)}</td><td className="num">{c.unique}</td>
                        <td className="num">{fmt(c.mean)}</td><td className="num">{fmt(c.median)}</td><td className="num">{fmt(c.std)}</td>
                        <td className="num">{fmt(c.min)}</td><td className="num">{fmt(c.q1)}</td><td className="num">{fmt(c.q3)}</td>
                        <td className="num">{fmt(c.max)}</td><td className="num">{fmt(c.skew, 2)}</td><td className="num">{c.outliers ?? '-'}</td>
                        <td>{c.topValues ? c.topValues.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(', ') : '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="mt-6 flex flex-wrap gap-2">
                <button className="btn-primary px-6 py-3" onClick={() => setStep('train')}>Continue to Train Models</button>
                <button className="btn-ghost" onClick={() => setStep('upload')}>Back to Upload Data</button>
              </div>
            </section>
          </div>
        )}

        {step === 'train' && !hasData && (
          <EmptyState title="Nothing to train on yet" body="Upload your CSV in step 1 first. Training, cross-validation and model comparison will run here in a Web Worker."
            actionLabel="Go to Upload Data" onAction={() => setStep('upload')} />
        )}

        {step === 'train' && hasData && (
          <div className="space-y-5">
            <section className="rounded-3xl bg-gradient-to-r from-indigo-700 to-teal-600 px-6 py-6 text-white shadow-lg">
              <h2 className="text-xl font-extrabold">Train models on {datasetName}</h2>
              <p className="mt-1 text-sm text-indigo-100">
                Predicting <strong>{target}</strong> ({task}) from {cols.length - 1} feature columns and {rows.length.toLocaleString()} rows.
                Preprocessing is fit on the training split only, so test metrics stay honest.
              </p>
            </section>

            <div className="grid gap-5 xl:grid-cols-2">
              <section className="card p-5 sm:p-6">
                <h3 className="chart-title">Experiment settings</h3>
                <p className="chart-sub mb-5">Defaults work well for most tabular datasets. Change them to run a different experiment.</p>
                <div className="grid grid-cols-2 gap-4 sm:grid-cols-3">
                  {numField('Test split %', 'testPct', 10, 50, 1, 'Held out for honest metrics')}
                  {numField('Random seed', 'seed', 0, 999999, 1, 'Same seed = same split')}
                  {numField('CV folds (0 = off)', 'folds', 0, 10, 1, 'Cross-validation retrains per fold')}
                  {numField('Forest trees', 'trees', 5, 300)}
                  {numField('Max tree depth', 'maxDepth', 2, 20)}
                  {numField('k for k-NN', 'neighbors', 1, 51)}
                  {numField('Logistic iterations', 'iterations', 50, 3000, 50)}
                  {numField('Learning rate', 'learningRate', 0.01, 2, 0.01)}
                  {numField('L2 alpha', 'alpha', 0, 1, 0.001)}
                </div>
                <div className="mt-6 space-y-3 border-t border-slate-100 pt-5 text-sm dark:border-slate-800">
                  <label className="flex cursor-pointer items-start gap-3">
                    <input type="checkbox" className="mt-0.5" checked={settings.scale}
                      onChange={(e) => setSettings({ ...settings, scale: e.target.checked })} />
                    <span><strong>Standardize numeric features</strong> (mean 0, std 1). Recommended for Logistic, Ridge, k-NN and Naive Bayes.</span>
                  </label>
                  <label className="flex cursor-pointer items-start gap-3">
                    <input type="checkbox" className="mt-0.5" checked={settings.featureSelection}
                      onChange={(e) => setSettings({ ...settings, featureSelection: e.target.checked })} />
                    <span><strong>Feature selection</strong> - keep only the top-k encoded features ({task === 'classification' ? 'ANOVA F-statistic' : 'absolute correlation with the target'}).</span>
                  </label>
                  {settings.featureSelection && <div className="w-44 pl-7">{numField('Top-k features', 'topK', 1, 200)}</div>}
                </div>
                <p className="hint mt-5">
                  Pipeline: median imputation for numeric columns, mode imputation for categorical columns,
                  one-hot encoding capped at 12 categories per column, then optional scaling and feature selection.
                </p>
              </section>

              <section className="card p-5 sm:p-6">
                <h3 className="chart-title">Models to compare ({task})</h3>
                <p className="chart-sub mb-5">Tick the algorithms to train. All of them run in a Web Worker, so the page stays responsive.</p>
                <div className="space-y-3">
                  {MODEL_DEFS.filter((m) => m.tasks.includes(task)).map((m) => {
                    const on = settings.models.includes(m.id);
                    return (
                      <label key={m.id} className={`model-card ${on ? 'model-on' : 'model-off'}`}>
                        <input type="checkbox" className="mt-1" checked={on}
                          onChange={(e) => setSettings({
                            ...settings,
                            models: e.target.checked ? [...settings.models, m.id] : settings.models.filter((x) => x !== m.id),
                          })} />
                        <span>
                          <span className="block font-bold">{m.name}</span>
                          <span className="mt-0.5 block text-[13px] leading-relaxed text-slate-500 dark:text-slate-400">{MODEL_INFO[m.id]}</span>
                        </span>
                      </label>
                    );
                  })}
                </div>
                <button className="btn-primary mt-6 w-full py-3.5 text-base" disabled={training} onClick={train}>
                  {training ? 'Training in worker...' : `Train ${settings.models.filter((id) => MODEL_DEFS.some((m) => m.id === id && m.tasks.includes(task))).length} model(s) now`}
                </button>
                {output && (
                  <button className="btn-ghost mt-2.5 w-full" onClick={() => setStep('results')}>View previous results</button>
                )}
                <p className="hint mt-4">
                  Classical ML in TypeScript is deliberate for tabular data: no model download, no GPU needed,
                  and every trained model exports as a small JSON artifact.
                </p>
              </section>
            </div>
          </div>
        )}

        {step === 'results' && (!output || !result) && (
          <EmptyState title="No results yet" body="Train at least one model in step 3. Metrics, charts, feature importance, live predictions and insights will appear here."
            actionLabel={hasData ? 'Go to Train Models' : 'Go to Upload Data'}
            onAction={() => setStep(hasData ? 'train' : 'upload')} />
        )}

        {step === 'results' && output && result && (
          <div className="space-y-5">
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
              <Kpi label="Best model" value={bestResult?.name ?? '-'}
                sub={output.task === 'classification' ? 'ranked by macro F1 on the test set' : 'ranked by R2 on the test set'} />
              <Kpi label={output.task === 'classification' ? 'Best macro F1' : 'Best R2'}
                value={fmt(output.task === 'classification' ? bestResult?.metrics.f1 : bestResult?.metrics.r2, 3)}
                sub={`on ${output.nTest.toLocaleString()} held-out test rows`} />
              <Kpi label="Train / test rows" value={`${output.nTrain.toLocaleString()} / ${output.nTest.toLocaleString()}`}
                sub={output.nDroppedTarget > 0 ? `${output.nDroppedTarget} rows dropped for missing target` : 'no rows dropped'} />
              <Kpi label="Encoded features" value={String(output.preprocessor.selectedNames.length)}
                sub={`of ${output.preprocessor.outputNames.length} after preprocessing`} />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="segmented" role="tablist" aria-label="Result views">
                {([
                  ['evaluation', 'Evaluation'],
                  ['explain', 'Explain'],
                  ['predict', 'Predict'],
                  ['insights', 'Insights'],
                ] as [ResultView, string][]).map(([id, label]) => (
                  <button key={id} role="tab" aria-selected={resultView === id}
                    className={resultView === id ? 'seg-active' : ''} onClick={() => setResultView(id)}>
                    {label}
                  </button>
                ))}
              </div>
              <div className="flex flex-wrap gap-2">
                <button className="btn-ghost" onClick={exportPredictions}>Predictions CSV</button>
                <button className="btn-ghost" onClick={exportModel}>Model JSON</button>
                <button className="btn-ghost" onClick={exportReport}>Markdown report</button>
              </div>
            </div>

            {resultView === 'evaluation' && (
              <div className="space-y-5">
                <ChartCard
                  title="Model comparison"
                  subtitle={output.task === 'classification'
                    ? 'Grouped test-set metrics per model - higher is better for every bar'
                    : 'Test R2 and cross-validation R2 per model - higher is better'}
                  caption={output.task === 'classification'
                    ? `Each group is one model and each colour is one metric. ${bestResult?.name} leads on macro F1 (${fmt(bestResult?.metrics.f1, 3)}), which balances precision and recall across all classes - more trustworthy than accuracy when classes are imbalanced.`
                    : `R2 is the share of target variance the model explains on unseen rows; 1.0 is perfect and 0 means no better than predicting the mean. ${bestResult?.name} leads at R2 ${fmt(bestResult?.metrics.r2, 3)}. Error size in target units is in the table below (RMSE, MAE).`}>
                  <ResponsiveContainer width="100%" height={380}>
                    <BarChart data={comparisonData} margin={{ top: 28, right: 16, bottom: 34, left: 8 }}>
                      <CartesianGrid stroke={grid} vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 12, fill: tick }} interval={0}
                        angle={comparisonData.length > 4 ? -18 : 0}
                        textAnchor={comparisonData.length > 4 ? 'end' : 'middle'}
                        height={comparisonData.length > 4 ? 62 : 42} label={axisLabel('Model')} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={yLabel('Score (0 to 1)')} />
                      <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(99,102,241,0.12)' : 'rgba(99,102,241,0.07)' }} />
                      <Legend wrapperStyle={{ fontSize: 13 }} />
                      {(output.task === 'classification'
                        ? ['Accuracy', 'Precision', 'Recall', 'F1', ...(output.results.some((r) => r.metrics.rocAuc !== undefined) ? ['ROC-AUC'] : [])]
                        : ['R2', ...(output.results.some((r) => r.cvScore !== null) ? ['CV R2'] : [])]
                      ).map((key, i) => (
                        <Bar key={key} dataKey={key} name={key} fill={SERIES[i % SERIES.length]} radius={[6, 6, 0, 0]}>
                          <LabelList dataKey={key} position="top" formatter={(v: any) => fmt(Number(v), 2)} style={{ fontSize: 11, fontWeight: 700, fill: tick }} />
                        </Bar>
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </ChartCard>

                <section className="card p-5 sm:p-6">
                  <h3 className="chart-title">All metrics (held-out test set)</h3>
                  <p className="chart-sub mb-4">
                    {output.nTrain.toLocaleString()} train / {output.nTest.toLocaleString()} test rows, seed {settings.seed}.
                    Click Inspect to explain a model in detail.
                  </p>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          {Object.keys(result.metrics).map((k) => <th key={k} className="num">{METRIC_LABEL[k] ?? k}</th>)}
                          <th className="num">CV {output.task === 'classification' ? 'F1' : 'R2'}</th>
                          <th className="num">Train time</th><th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {output.results.map((r) => (
                          <tr key={r.id} className={r.id === output.bestModelId ? 'bg-indigo-50 font-semibold dark:bg-indigo-950/40' : ''}>
                            <td>{r.name}{r.id === output.bestModelId && <span className="chip ml-2">best</span>}</td>
                            {Object.keys(result.metrics).map((k) => <td key={k} className="num">{fmt(r.metrics[k], 4)}</td>)}
                            <td className="num">{r.cvScore !== null ? `${fmt(r.cvScore, 3)} +/- ${fmt(r.cvStd ?? 0, 3)}` : 'off'}</td>
                            <td className="num">{r.trainMs} ms</td>
                            <td>
                              <button className="btn-ghost px-3 py-1.5 text-xs"
                                onClick={() => { setSelectedModel(r.id); setResultView('explain'); }}>
                                Inspect
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div className="mt-5 flex flex-wrap gap-2">
                    <button className="btn-primary" onClick={() => setResultView('explain')}>Explain {result.name}</button>
                    <button className="btn-secondary" onClick={() => setResultView('predict')}>Try live predictions</button>
                    <button className="btn-ghost" onClick={() => setStep('train')}>Train again with new settings</button>
                  </div>
                </section>
              </div>
            )}

            {resultView === 'explain' && (
              <div className="space-y-5">
                <section className="card flex flex-wrap items-end gap-4 p-5 sm:p-6">
                  <div className="min-w-64 flex-1">
                    <label className="label">Model to explain</label>
                    <select className="input" value={result.id} onChange={(e) => setSelectedModel(e.target.value)}>
                      {output.results.map((r) => (
                        <option key={r.id} value={r.id}>{r.name}{r.id === output.bestModelId ? ' (best)' : ''}</option>
                      ))}
                    </select>
                  </div>
                  <p className="hint max-w-xl pb-2">
                    All charts below describe <strong>{result.name}</strong> on the held-out test set
                    ({output.nTest.toLocaleString()} rows it never saw during training).
                  </p>
                </section>

                <ChartCard
                  title={`Permutation importance - ${result.name}`}
                  subtitle={`Drop in test ${output.task === 'classification' ? 'macro F1' : 'R2'} when each feature is shuffled`}
                  caption={importanceData[0]
                    ? `Longer bars matter more: shuffling "${importanceData[0].feature}" costs ${fmt(importanceData[0].drop, 3)} of score, making it the most influential feature for this model. Bars near zero or negative mean the model barely uses that feature. Importance shows reliance, not causation.`
                    : 'No importance values were computed.'}>
                  <ResponsiveContainer width="100%" height={Math.max(340, importanceData.length * 34)}>
                    <BarChart data={importanceData} layout="vertical" margin={{ top: 8, right: 64, bottom: 30, left: 8 }}>
                      <CartesianGrid stroke={grid} horizontal={false} />
                      <XAxis type="number" tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 2)}
                        label={axisLabel(`Score drop when shuffled (${output.task === 'classification' ? 'macro F1' : 'R2'})`)} />
                      <YAxis type="category" dataKey="label" width={170} tick={{ fontSize: 12, fill: tick }} />
                      <Tooltip content={<ChartTooltip />} cursor={{ fill: dark ? 'rgba(20,184,166,0.10)' : 'rgba(20,184,166,0.06)' }} />
                      <Legend wrapperStyle={{ fontSize: 13 }} />
                      <ReferenceLine x={0} stroke={tick} />
                      <Bar dataKey="drop" name="Score drop" radius={[0, 8, 8, 0]}>
                        {importanceData.map((d, i) => (
                          <Cell key={d.feature} fill={d.drop < 0 ? COLORS.rose : i === 0 ? COLORS.indigo : COLORS.teal} />
                        ))}
                        <LabelList dataKey="drop" position="right" formatter={(v: any) => fmt(Number(v), 3)} style={{ fontSize: 12, fontWeight: 700, fill: tick }} />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </ChartCard>

                <div className="grid gap-5 xl:grid-cols-2">
                  {output.task === 'classification' && result.confusion && result.classes && (
                    <ChartCard
                      title={`Confusion matrix - ${result.name}`}
                      subtitle="Rows are the true class, columns are the predicted class"
                      caption={`Diagonal cells (teal) are correct predictions; off-diagonal cells (rose) are mistakes. Percentages are within each true-class row, so a row shows where that class gets confused. Overall accuracy is ${fmt((result.metrics.accuracy ?? 0) * 100, 1)}%.`}>
                      <div className="overflow-auto">
                        <div className="grid min-w-[420px]" style={{ gridTemplateColumns: `130px repeat(${result.classes.length}, minmax(84px, 1fr))` }}>
                          <div className="flex items-end pb-2 text-xs font-bold uppercase tracking-wide text-slate-500">Actual \ Predicted</div>
                          {result.classes.map((c) => (
                            <div key={c} className="truncate px-1 pb-2 text-center text-[13px] font-bold" title={c}>{abbrev(c, 14)}</div>
                          ))}
                          {result.confusion.map((rowVals, i) => {
                            const rowTotal = rowVals.reduce((a, b) => a + b, 0) || 1;
                            return (
                              <Fragment key={i}>
                                <div key={`row-${i}`} className="flex items-center truncate pr-3 text-[13px] font-bold" title={result.classes![i]}>
                                  {abbrev(result.classes![i], 16)}
                                </div>
                                {rowVals.map((v, j) => {
                                  const pct = (v / rowTotal) * 100;
                                  return (
                                    <div key={`${i}-${j}`} title={`Actual ${result.classes![i]}, predicted ${result.classes![j]}: ${v} rows (${fmt(pct, 1)}% of this class)`}
                                      className="m-[3px] flex h-[76px] flex-col items-center justify-center rounded-2xl transition hover:scale-[1.03]"
                                      style={{
                                        backgroundColor: i === j
                                          ? `rgba(20,184,166,${0.15 + (pct / 100) * 0.8})`
                                          : v > 0 ? `rgba(244,63,94,${0.12 + (pct / 100) * 0.75})` : dark ? 'rgba(148,163,184,0.12)' : 'rgba(148,163,184,0.14)',
                                        color: pct > 45 ? '#ffffff' : dark ? '#e2e8f0' : '#1e293b',
                                      }}>
                                      <span className="text-xl font-extrabold tabular-nums">{v.toLocaleString()}</span>
                                      <span className="text-xs font-semibold opacity-90">{fmt(pct, 1)}% of class</span>
                                    </div>
                                  );
                                })}
                              </Fragment>
                            );
                          })}
                        </div>
                      </div>
                      {output.classBalance && (
                        <p className="hint mt-4">Class balance in the training data: {output.classBalance.map((c) => `${c.label} ${c.count.toLocaleString()}`).join(' - ')}</p>
                      )}
                    </ChartCard>
                  )}

                  {output.task === 'classification' && result.roc && result.roc.length > 1 && (
                    <ChartCard
                      title={`ROC curve - ${result.name}`}
                      subtitle={`AUC ${fmt(result.metrics.rocAuc, 3)} - ranking quality across all thresholds`}
                      caption="The indigo curve traces true positive rate against false positive rate as the decision threshold moves. The dashed diagonal is random guessing (AUC 0.5). A curve pushed toward the top-left corner, with AUC close to 1, separates the classes well.">
                      <ResponsiveContainer width="100%" height={340}>
                        <LineChart data={rocData} margin={{ top: 16, right: 20, bottom: 30, left: 8 }}>
                          <CartesianGrid stroke={grid} />
                          <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={axisLabel('False positive rate')} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={yLabel('True positive rate')} />
                          <Tooltip content={<ChartTooltip />} />
                          <Legend wrapperStyle={{ fontSize: 13 }} />
                          <Line type="linear" dataKey="diagonal" name="Random guessing (AUC 0.5)" stroke={COLORS.slate} strokeDasharray="6 6" dot={false} strokeWidth={2} />
                          <Line type="monotone" dataKey="tpr" name={`${result.name} (AUC ${fmt(result.metrics.rocAuc, 3)})`} stroke={COLORS.indigo} dot={false} strokeWidth={3} />
                        </LineChart>
                      </ResponsiveContainer>
                    </ChartCard>
                  )}

                  {output.task === 'regression' && (
                    <>
                      <ChartCard
                        title={`Actual vs predicted - ${result.name}`}
                        subtitle={`Each dot is one test row - R2 ${fmt(result.metrics.r2, 3)}, RMSE ${fmt(result.metrics.rmse, 3)}`}
                        caption="Dots on the dashed y = x line are perfect predictions. Dots above the line are under-predictions and dots below it are over-predictions. A tight band along the line means the model tracks the target well across its whole range.">
                        <ResponsiveContainer width="100%" height={340}>
                          <ScatterChart margin={{ top: 16, right: 20, bottom: 30, left: 8 }}>
                            <CartesianGrid stroke={grid} />
                            <XAxis type="number" dataKey="actual" name="Actual" domain={[scatterData.lo, scatterData.hi]} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={axisLabel(`Actual ${output.target}`)} />
                            <YAxis type="number" dataKey="predicted" name="Predicted" domain={[scatterData.lo, scatterData.hi]} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={yLabel(`Predicted ${output.target}`)} />
                            <Tooltip content={<ChartTooltip />} cursor={{ strokeDasharray: '4 4' }} />
                            <Legend wrapperStyle={{ fontSize: 13 }} />
                            <ReferenceLine segment={[{ x: scatterData.lo, y: scatterData.lo }, { x: scatterData.hi, y: scatterData.hi }]}
                              stroke={COLORS.rose} strokeDasharray="6 6" strokeWidth={2} label={{ value: 'y = x (perfect)', fill: COLORS.rose, fontSize: 12, fontWeight: 700, position: 'insideTopLeft' }} />
                            <Scatter name="Test rows" data={scatterData.points} fill={COLORS.indigo} fillOpacity={0.55} />
                          </ScatterChart>
                        </ResponsiveContainer>
                      </ChartCard>

                      <ChartCard
                        title={`Residuals - ${result.name}`}
                        subtitle="Prediction error (actual minus predicted) against the predicted value"
                        caption="Residuals should scatter randomly around the red zero line with no pattern. A funnel shape means errors grow with the predicted value; a curve means the model is missing a non-linear effect.">
                        <ResponsiveContainer width="100%" height={340}>
                          <ScatterChart margin={{ top: 16, right: 20, bottom: 30, left: 8 }}>
                            <CartesianGrid stroke={grid} />
                            <XAxis type="number" dataKey="predicted" name="Predicted" domain={['dataMin', 'dataMax']} tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={axisLabel(`Predicted ${output.target}`)} />
                            <YAxis type="number" dataKey="residual" name="Residual" tick={{ fontSize: 12, fill: tick }} tickFormatter={(v: number) => fmt(v, 1)} label={yLabel('Residual (actual - predicted)')} />
                            <Tooltip content={<ChartTooltip />} cursor={{ strokeDasharray: '4 4' }} />
                            <Legend wrapperStyle={{ fontSize: 13 }} />
                            <ReferenceLine y={0} stroke={COLORS.rose} strokeWidth={2}
                              label={{ value: 'zero error', fill: COLORS.rose, fontSize: 12, fontWeight: 700, position: 'insideTopRight' }} />
                            <Scatter name="Test rows" data={scatterData.points} fill={COLORS.teal} fillOpacity={0.55} />
                          </ScatterChart>
                        </ResponsiveContainer>
                      </ChartCard>
                    </>
                  )}

                  {result.coefficients && (
                    <section className="card p-5 sm:p-6">
                      <h3 className="chart-title">Linear coefficients - {result.name}</h3>
                      <p className="chart-sub mb-4">
                        Weights on standardized features, so magnitudes are comparable.
                        {result.id === 'logistic' ? ' Mean weight across one-vs-rest class heads.' : ''}
                      </p>
                      <div className="table-wrap">
                        <table className="data-table">
                          <thead><tr><th>Encoded feature</th><th className="num">Coefficient</th><th>Direction</th></tr></thead>
                          <tbody>
                            {result.coefficients.slice(0, 20).map((c) => (
                              <tr key={c.feature}>
                                <td className="font-medium">{c.feature}</td>
                                <td className="num font-bold">{fmt(c.value, 4)}</td>
                                <td>{c.value > 0 ? 'pushes prediction up' : c.value < 0 ? 'pushes prediction down' : 'no effect'}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </section>
                  )}
                </div>
              </div>
            )}

            {resultView === 'predict' && (
              <div className="grid gap-5 xl:grid-cols-3">
                <section className="card p-5 sm:p-6 xl:col-span-2">
                  <h3 className="chart-title">Try a prediction</h3>
                  <p className="chart-sub mb-5">Edit any feature value and watch the prediction update live. Starting values are the training median / mode.</p>
                  <div className="grid gap-4 sm:grid-cols-2">
                    {output.preprocessor.features.map((f) => (
                      <div key={f.name}>
                        <label className="label">{f.name}</label>
                        {f.kind === 'numeric' ? (
                          <input type="number" step="any" className="input" value={predictValues[f.name] ?? ''}
                            onChange={(e) => setPredictValues({ ...predictValues, [f.name]: e.target.value })} />
                        ) : (
                          <select className="input" value={predictValues[f.name] ?? f.mode}
                            onChange={(e) => setPredictValues({ ...predictValues, [f.name]: e.target.value })}>
                            {f.categories.filter((c) => c !== '__other__').map((c) => <option key={c} value={c}>{c}</option>)}
                          </select>
                        )}
                      </div>
                    ))}
                  </div>
                  <button className="btn-ghost mt-6" onClick={resetPredictValues}>Reset to training median / mode</button>
                </section>

                <section className="card h-fit p-5 sm:p-6">
                  <label className="label">Model</label>
                  <select className="input" value={result.id} onChange={(e) => setSelectedModel(e.target.value)}>
                    {output.results.map((r) => (
                      <option key={r.id} value={r.id}>{r.name}{r.id === output.bestModelId ? ' (best)' : ''}</option>
                    ))}
                  </select>
                  <div className="mt-5 rounded-3xl bg-gradient-to-br from-indigo-600 to-teal-600 p-6 text-white shadow-lg">
                    <p className="text-xs font-bold uppercase tracking-[0.14em] text-indigo-200">Predicted {output.target}</p>
                    <p className="mt-1.5 break-words text-4xl font-extrabold tracking-tight">
                      {livePrediction ? (livePrediction.label ?? fmt(livePrediction.value, 3)) : '-'}
                    </p>
                    {livePrediction?.probs && result.classes && (
                      <div className="mt-5 space-y-2.5">
                        {result.classes.map((c, i) => (
                          <div key={c} className="flex items-center gap-2.5 text-sm">
                            <span className="w-24 truncate font-semibold" title={c}>{c}</span>
                            <div className="h-2.5 flex-1 overflow-hidden rounded-full bg-white/25">
                              <div className="h-full rounded-full bg-white transition-all" style={{ width: `${(livePrediction.probs![i] ?? 0) * 100}%` }} />
                            </div>
                            <span className="w-16 text-right font-bold tabular-nums">{fmt((livePrediction.probs![i] ?? 0) * 100, 1)}%</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                  <p className="hint mt-4">
                    This runs the exact preprocessing and model artifact used in evaluation - the same code path,
                    so the prediction is what the exported model would produce.
                  </p>
                </section>
              </div>
            )}

            {resultView === 'insights' && (
              <div className="grid gap-5 xl:grid-cols-2">
                <section className="card p-5 sm:p-6">
                  <h3 className="chart-title">Analyst insights</h3>
                  <p className="chart-sub mb-4">
                    Rule-grounded analyst: every statement is generated from computed statistics and metrics only.
                    No LLM, no external API, no invented numbers.
                  </p>
                  <ul className="space-y-2.5 text-sm leading-relaxed">
                    {insights.map((s, i) => (
                      <li key={i} className="rounded-2xl bg-slate-50 px-4 py-3 dark:bg-slate-800/60">{s}</li>
                    ))}
                  </ul>
                  <button className="btn-ghost mt-5" onClick={exportReport}>Download Markdown report</button>
                </section>

                <section className="card h-fit p-5 sm:p-6">
                  <h3 className="chart-title">Ask about your data and model</h3>
                  <p className="chart-sub mb-4">
                    A deterministic parser answers from the computed results. Questions it cannot answer get honest guidance.
                  </p>
                  <div className="flex flex-wrap gap-2">
                    {[
                      'Which feature is most important?', 'What is the accuracy?', 'Missing values?',
                      'Correlation with target?', 'Best model?', 'Class balance?',
                      ...(numericCols[0] ? [`Mean of ${numericCols[0]}?`] : []),
                    ].map((q) => (
                      <button key={q} className="btn-ghost px-3 py-1.5 text-xs"
                        onClick={() => { setQuestion(q); setAnswer(answerQuestion(q, insightCtx)); }}>
                        {q}
                      </button>
                    ))}
                  </div>
                  <div className="mt-4 flex gap-2">
                    <input className="input" placeholder="Ask about outliers, a column, the best model..."
                      value={question} onChange={(e) => setQuestion(e.target.value)}
                      onKeyDown={(e) => { if (e.key === 'Enter') setAnswer(answerQuestion(question, insightCtx)); }} />
                    <button className="btn-primary" onClick={() => setAnswer(answerQuestion(question, insightCtx))}>Ask</button>
                  </div>
                  {answer && (
                    <div className="mt-5 rounded-2xl bg-indigo-50 px-5 py-4 text-sm leading-relaxed text-indigo-950 dark:bg-indigo-950/50 dark:text-indigo-100">
                      {answer}
                    </div>
                  )}
                </section>
              </div>
            )}
          </div>
        )}

        <footer className="mt-12 border-t border-slate-200 pt-6 text-center text-xs leading-relaxed text-slate-400 dark:border-slate-800">
          InsightForge AutoML - classical machine learning in a Web Worker, zero backend.
          Your CSV is processed only in this browser tab; settings persist in localStorage and a dataset you choose to save persists in IndexedDB.
        </footer>
      </main>
    </div>
  );
}
