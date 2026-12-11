import { useEffect, useMemo, useRef, useState } from 'react';
import Papa from 'papaparse';
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer,
  Scatter, ScatterChart, Tooltip, XAxis, YAxis, ReferenceLine,
} from 'recharts';
import type { Row, Task, TrainOutput, TrainSettings } from './lib/types';
import { columnsOf, correlationMatrix, describeColumns, detectTask, fmt, toNumber } from './lib/stats';
import { sampleChurn } from './lib/sample';
import { MODEL_DEFS, applySelection, predictArtifact, transformRow } from './lib/ml';
import { answerQuestion, generateInsights } from './lib/insights';
import { idbDelete, idbLoad, idbSave } from './lib/idb';

type Tab = 'data' | 'explore' | 'train' | 'results' | 'predict' | 'insights';

const DEFAULT_SETTINGS: Omit<TrainSettings, 'target' | 'task'> = {
  testPct: 25, seed: 42, folds: 5, scale: true, featureSelection: false, topK: 15,
  models: ['logistic', 'knn', 'tree', 'forest', 'gnb'],
  trees: 60, maxDepth: 8, neighbors: 7, iterations: 400, learningRate: 0.3, alpha: 0.01,
};

function download(filename: string, content: string, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

export default function App() {
  const [dark, setDark] = useState(() => localStorage.getItem('if-theme') !== 'light');
  const [tab, setTab] = useState<Tab>('data');
  const [rows, setRows] = useState<Row[]>(() => sampleChurn());
  const [datasetName, setDatasetName] = useState('sample-churn.csv (synthetic sample)');
  const [target, setTarget] = useState('churn');
  const [taskMode, setTaskMode] = useState<'auto' | Task>('auto');
  const [settings, setSettings] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem('if-settings') ?? 'null');
      return { ...DEFAULT_SETTINGS, ...(saved ?? {}) } as typeof DEFAULT_SETTINGS;
    } catch { return DEFAULT_SETTINGS; }
  });
  const [output, setOutput] = useState<TrainOutput | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>('');
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState<{ pct: number; label: string } | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('Synthetic sample dataset loaded. Upload your own CSV or train on the sample - everything runs locally in your browser.');
  const [histCol, setHistCol] = useState('monthly_charge');
  const [predictValues, setPredictValues] = useState<Record<string, string>>({});
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [savedNote, setSavedNote] = useState('');
  const workerRef = useRef<Worker | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('if-theme', dark ? 'dark' : 'light');
  }, [dark]);

  useEffect(() => {
    localStorage.setItem('if-settings', JSON.stringify(settings));
    localStorage.setItem('if-dataset-summary', JSON.stringify({ name: datasetName, rows: rows.length, target, savedAt: new Date().toISOString() }));
  }, [settings, datasetName, rows.length, target]);

  const cols = useMemo(() => columnsOf(rows), [rows]);
  const infos = useMemo(() => describeColumns(rows, cols), [rows, cols]);
  const correlations = useMemo(() => correlationMatrix(rows, infos), [rows, infos]);
  const detected = useMemo(() => detectTask(rows, target, infos), [rows, target, infos]);
  const task: Task = taskMode === 'auto' ? detected.task : taskMode;
  const numericCols = infos.filter((c) => c.kind === 'numeric').map((c) => c.name);

  const setDataset = (newRows: Row[], name: string, note: string) => {
    if (!newRows.length) { setError('That file contained no data rows.'); return; }
    const newCols = columnsOf(newRows);
    if (newCols.length < 2) { setError('Dataset needs at least 2 columns (features + target).'); return; }
    setRows(newRows); setDatasetName(name); setOutput(null); setSelectedModel('');
    setTarget(newCols.includes('churn') ? 'churn' : newCols[newCols.length - 1]);
    setHistCol(newCols[0]); setError('');
    setNotice(note + (newRows.length > 50000 ? ` Warning: ${newRows.length.toLocaleString()} rows - training will use a seeded 30,000-row cap to protect browser memory.` : ''));
    setTab('data');
  };

  const onUpload = (file: File) => {
    if (file.size > 20 * 1024 * 1024) {
      if (!window.confirm(`"${file.name}" is ${(file.size / 1048576).toFixed(1)} MB (over the 20 MB guard). Parsing may be slow or run out of browser memory. Continue?`)) return;
    }
    Papa.parse<Row>(file, {
      header: true, dynamicTyping: true, skipEmptyLines: 'greedy',
      complete: (res) => {
        const clean = (res.data as Row[]).filter((r) => r && Object.values(r).some((v) => v !== null && v !== ''));
        if (res.errors.length && !clean.length) { setError(`CSV parse error: ${res.errors[0].message}`); return; }
        setDataset(clean, file.name, `Loaded ${clean.length.toLocaleString()} rows from ${file.name}. Data never leaves this browser tab.`);
      },
      error: (err) => setError(`Could not read file: ${err.message}`),
    });
  };

  const loadSample = () => setDataset(sampleChurn(), 'sample-churn.csv (synthetic sample)',
    'Synthetic sample reloaded: 900 generated rows, features + churn target. It is simulated data for trying the workflow, not real customers.');

  const downloadSampleCsv = async () => {
    try {
      const res = await fetch('/sample-churn.csv');
      if (!res.ok) throw new Error('not found');
      download('sample-churn.csv', await res.text(), 'text/csv');
    } catch {
      download('sample-churn.csv', Papa.unparse(sampleChurn()), 'text/csv');
    }
  };

  const saveToIdb = async () => {
    try {
      await idbSave({ name: datasetName, rows, savedAt: new Date().toISOString() });
      setSavedNote(`Saved "${datasetName}" (${rows.length.toLocaleString()} rows) to IndexedDB in this browser.`);
    } catch (e) { setError(`IndexedDB save failed: ${e instanceof Error ? e.message : 'unknown error'}`); }
  };
  const loadFromIdb = async () => {
    try {
      const saved = await idbLoad();
      if (!saved) { setSavedNote('No dataset saved in IndexedDB yet. Use "Save dataset" first.'); return; }
      setDataset(saved.rows, saved.name, `Restored "${saved.name}" from IndexedDB (saved ${new Date(saved.savedAt).toLocaleString()}).`);
    } catch (e) { setError(`IndexedDB load failed: ${e instanceof Error ? e.message : 'unknown error'}`); }
  };
  const deleteFromIdb = async () => {
    try { await idbDelete(); setSavedNote('Saved dataset deleted from IndexedDB.'); }
    catch (e) { setError(`IndexedDB delete failed: ${e instanceof Error ? e.message : 'unknown error'}`); }
  };

  const train = () => {
    const models = settings.models.filter((id) => MODEL_DEFS.some((m) => m.id === id && m.tasks.includes(task)));
    if (!models.length) { setError(`Select at least one ${task} model in the Train tab.`); setTab('train'); return; }
    setError(''); setTraining(true); setProgress({ pct: 0, label: 'Starting worker' });
    const worker = new Worker(new URL('./workers/ml.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (e: MessageEvent) => {
      const msg = e.data as { type: string; pct?: number; label?: string; output?: TrainOutput; message?: string };
      if (msg.type === 'progress') setProgress({ pct: msg.pct ?? 0, label: msg.label ?? '' });
      else if (msg.type === 'result' && msg.output) {
        setOutput(msg.output); setSelectedModel(msg.output.bestModelId);
        setTraining(false); setProgress(null); worker.terminate(); workerRef.current = null;
        setNotice(`Training complete: ${msg.output.results.length} model(s), ${msg.output.nTrain.toLocaleString()} train / ${msg.output.nTest.toLocaleString()} test rows. Best: ${msg.output.results.find((r) => r.id === msg.output!.bestModelId)?.name}.`);
        setTab('results');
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

  // Prediction explorer: initialise form from first row / medians after training.
  useEffect(() => {
    if (!output) return;
    const init: Record<string, string> = {};
    for (const f of output.preprocessor.features) {
      init[f.name] = f.kind === 'numeric' ? String(Math.round(f.median * 100) / 100) : f.mode;
    }
    setPredictValues(init);
  }, [output]);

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
  const insights = useMemo(() => generateInsights(insightCtx), [datasetName, rows.length, infos, target, correlations, output]); // eslint-disable-line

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
      `# InsightForge AutoML report`, '',
      `- Dataset: ${datasetName} (${rows.length.toLocaleString()} rows, ${cols.length} columns)`,
      `- Target: ${target} (${task})`, `- Generated: ${new Date().toISOString()}`, '',
      `## Column summary`, '',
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

  const histogram = useMemo(() => {
    const vals = rows.map((r) => toNumber(r[histCol])).filter((v): v is number => v !== null);
    if (!vals.length) return [];
    const min = Math.min(...vals); const max = Math.max(...vals);
    const bins = 20; const width = (max - min) / bins || 1;
    const out = Array.from({ length: bins }, (_, i) => ({ bin: fmt(min + i * width, 1), count: 0 }));
    for (const v of vals) out[Math.min(bins - 1, Math.floor((v - min) / width))].count++;
    return out;
  }, [rows, histCol]);

  const num = (label: string, key: keyof typeof DEFAULT_SETTINGS, min: number, max: number, step = 1) => (
    <div>
      <label className="label">{label}</label>
      <input type="number" className="input" min={min} max={max} step={step}
        value={settings[key] as number}
        onChange={(e) => setSettings({ ...settings, [key]: Number(e.target.value) })} />
    </div>
  );

  const tabs: { id: Tab; label: string }[] = [
    { id: 'data', label: '1. Data' }, { id: 'explore', label: '2. Explore (EDA)' },
    { id: 'train', label: '3. Train' }, { id: 'results', label: '4. Evaluate' },
    { id: 'predict', label: '5. Predict' }, { id: 'insights', label: '6. Insights' },
  ];

  return (
    <div className="mx-auto max-w-7xl px-4 py-6">
      <header className="mb-5 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">InsightForge <span className="text-accent">AutoML</span></h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-500 dark:text-slate-400">
            A data science lab for tabular supervised learning: exploratory analysis, preprocessing,
            model training, evaluation and explainability - entirely in your browser. No backend, no paid API, your data never leaves this tab.
          </p>
        </div>
        <button className="btn-ghost" onClick={() => setDark(!dark)}>{dark ? 'Light mode' : 'Dark mode'}</button>
      </header>

      <nav className="mb-4 flex flex-wrap gap-1.5" aria-label="Workflow">
        {tabs.map((t) => (
          <button key={t.id} className={`tab ${tab === t.id ? 'tab-active' : ''}`} onClick={() => setTab(t.id)}>{t.label}</button>
        ))}
      </nav>

      {error && <div className="mb-4 rounded-xl border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-800 dark:bg-red-950 dark:text-red-200">{error}</div>}
      {notice && !error && <div className="mb-4 rounded-xl border border-teal-300 bg-teal-50 px-4 py-3 text-sm text-teal-900 dark:border-teal-800 dark:bg-teal-950 dark:text-teal-100">{notice}</div>}
      {training && progress && (
        <div className="card mb-4 p-4">
          <div className="mb-2 flex items-center justify-between text-sm">
            <span>{progress.label}...</span><span>{progress.pct}%</span>
          </div>
          <div className="h-2.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
            <div className="h-full bg-accent transition-all" style={{ width: `${progress.pct}%` }} />
          </div>
          <button className="btn-ghost mt-3" onClick={cancelTrain}>Cancel training</button>
        </div>
      )}

      {tab === 'data' && (
        <div className="space-y-4">
          <section className="card p-5">
            <h2 className="mb-3 font-semibold">Dataset</h2>
            <div className="flex flex-wrap gap-2">
              <button className="btn-primary" onClick={() => fileRef.current?.click()}>Upload CSV</button>
              <input ref={fileRef} type="file" accept=".csv,text/csv" className="hidden"
                onChange={(e) => { const f = e.target.files?.[0]; if (f) onUpload(f); e.target.value = ''; }} />
              <button className="btn-ghost" onClick={loadSample}>Load synthetic sample</button>
              <button className="btn-ghost" onClick={downloadSampleCsv}>Download sample CSV</button>
              <button className="btn-ghost" onClick={saveToIdb}>Save dataset (IndexedDB)</button>
              <button className="btn-ghost" onClick={loadFromIdb}>Load saved dataset</button>
              <button className="btn-ghost" onClick={deleteFromIdb}>Delete saved</button>
            </div>
            {savedNote && <p className="mt-2 text-sm text-slate-500">{savedNote}</p>}
            <p className="mt-3 text-sm">
              <strong>{datasetName}</strong> - {rows.length.toLocaleString()} rows x {cols.length} columns.
              Guard: files over 20 MB ask first; training caps at 30,000 rows to protect browser memory.
            </p>
            <div className="mt-4 grid gap-4 sm:grid-cols-3">
              <div>
                <label className="label">Target column (y)</label>
                <select className="input" value={target} onChange={(e) => { setTarget(e.target.value); setOutput(null); }}>
                  {cols.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <div>
                <label className="label">Task</label>
                <select className="input" value={taskMode} onChange={(e) => setTaskMode(e.target.value as 'auto' | Task)}>
                  <option value="auto">Auto-detect ({detected.task})</option>
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </div>
              <div className="flex items-end">
                <button className="btn-primary w-full" onClick={() => setTab('explore')}>Explore data</button>
              </div>
            </div>
            <p className="mt-2 text-xs text-slate-500">Detection: {detected.reason} Override above if the detection is wrong (regression needs a numeric target).</p>
          </section>

          <section className="card overflow-x-auto p-5">
            <h2 className="mb-3 font-semibold">Preview (first 12 rows)</h2>
            <table className="min-w-full">
              <thead><tr>{cols.map((c) => <th key={c} className={`th ${c === target ? 'text-accent' : ''}`}>{c}{c === target ? ' (y)' : ''}</th>)}</tr></thead>
              <tbody>
                {rows.slice(0, 12).map((r, i) => (
                  <tr key={i} className="border-t border-slate-100 dark:border-slate-800">
                    {cols.map((c) => <td key={c} className="td">{r[c] === null || r[c] === undefined || r[c] === '' ? <span className="text-slate-400">missing</span> : String(r[c])}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </div>
      )}

      {tab === 'explore' && (
        <div className="space-y-4">
          <section className="card overflow-x-auto p-5">
            <h2 className="mb-3 font-semibold">Column statistics</h2>
            <table className="min-w-full">
              <thead><tr>{['Column', 'Type', 'Missing %', 'Unique', 'Mean', 'Median', 'Std', 'Min', 'Q1', 'Q3', 'Max', 'Skew', 'IQR outliers', 'Top values'].map((h) => <th key={h} className="th">{h}</th>)}</tr></thead>
              <tbody>
                {infos.map((c) => (
                  <tr key={c.name} className="border-t border-slate-100 dark:border-slate-800">
                    <td className="td font-medium">{c.name}{c.name === target ? ' (y)' : ''}</td>
                    <td className="td">{c.kind}</td><td className="td">{fmt(c.missingPct, 1)}</td><td className="td">{c.unique}</td>
                    <td className="td">{fmt(c.mean)}</td><td className="td">{fmt(c.median)}</td><td className="td">{fmt(c.std)}</td>
                    <td className="td">{fmt(c.min)}</td><td className="td">{fmt(c.q1)}</td><td className="td">{fmt(c.q3)}</td>
                    <td className="td">{fmt(c.max)}</td><td className="td">{fmt(c.skew, 2)}</td><td className="td">{c.outliers ?? '-'}</td>
                    <td className="td">{c.topValues ? c.topValues.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(', ') : '-'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <div className="grid gap-4 lg:grid-cols-2">
            <section className="card p-5">
              <div className="mb-3 flex items-center justify-between gap-3">
                <h2 className="font-semibold">Distribution</h2>
                <select className="input w-52" value={histCol} onChange={(e) => setHistCol(e.target.value)}>
                  {numericCols.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              {histogram.length ? (
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={histogram}>
                    <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="bin" tick={{ fontSize: 11 }} interval={3} />
                    <YAxis tick={{ fontSize: 11 }} /><Tooltip />
                    <Bar dataKey="count" fill="#6d5cff" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              ) : <p className="text-sm text-slate-500">No numeric values in this column.</p>}
            </section>

            <section className="card p-5">
              <h2 className="mb-3 font-semibold">Missing values by column (%)</h2>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={infos.map((c) => ({ name: c.name, missingPct: Math.round(c.missingPct * 10) / 10 }))} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" /><XAxis type="number" tick={{ fontSize: 11 }} />
                  <YAxis type="category" dataKey="name" width={130} tick={{ fontSize: 11 }} /><Tooltip />
                  <Bar dataKey="missingPct" fill="#00b8a9" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </section>
          </div>

          <section className="card overflow-x-auto p-5">
            <h2 className="mb-1 font-semibold">Pearson correlation matrix (numeric columns)</h2>
            <p className="mb-3 text-xs text-slate-500">Pairwise-complete rows. Values near +1 / -1 mean a strong linear relationship.</p>
            {correlations.cols.length > 1 ? (
              <table>
                <thead><tr><th className="th"></th>{correlations.cols.map((c) => <th key={c} className="th">{c}</th>)}</tr></thead>
                <tbody>
                  {correlations.cols.map((rowName, i) => (
                    <tr key={rowName}>
                      <td className="td font-medium">{rowName}</td>
                      {correlations.matrix[i].map((r, j) => (
                        <td key={j} className="td text-center" style={{
                          backgroundColor: r >= 0 ? `rgba(109,92,255,${Math.abs(r) * 0.75})` : `rgba(230,80,80,${Math.abs(r) * 0.75})`,
                          color: Math.abs(r) > 0.55 ? '#fff' : undefined,
                        }}>{fmt(r, 2)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : <p className="text-sm text-slate-500">Need at least two numeric columns for correlations.</p>}
          </section>
        </div>
      )}

      {tab === 'train' && (
        <div className="grid gap-4 lg:grid-cols-2">
          <section className="card p-5">
            <h2 className="mb-1 font-semibold">Experiment setup</h2>
            <p className="mb-4 text-sm text-slate-500">Target <strong>{target}</strong> - {task}. Preprocessing is fit on the training split only (no leakage): median/mode imputation, one-hot encoding capped at 12 categories per column.</p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
              {num('Test split %', 'testPct', 10, 50)}
              {num('Random seed', 'seed', 0, 999999)}
              {num('CV folds (0 = off)', 'folds', 0, 10)}
              {num('Forest trees', 'trees', 5, 300)}
              {num('Max tree depth', 'maxDepth', 2, 20)}
              {num('k for k-NN', 'neighbors', 1, 51)}
              {num('Logistic iterations', 'iterations', 50, 3000, 50)}
              {num('Learning rate', 'learningRate', 0.01, 2, 0.01)}
              {num('L2 alpha', 'alpha', 0, 1, 0.001)}
            </div>
            <div className="mt-4 space-y-2 text-sm">
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={settings.scale} onChange={(e) => setSettings({ ...settings, scale: e.target.checked })} />
                Standardize numeric features (mean 0, std 1) - recommended for Logistic, Ridge, k-NN, Naive Bayes
              </label>
              <label className="flex items-center gap-2">
                <input type="checkbox" checked={settings.featureSelection} onChange={(e) => setSettings({ ...settings, featureSelection: e.target.checked })} />
                Feature selection: keep top-k encoded features ({task === 'classification' ? 'ANOVA F-statistic' : 'absolute correlation with y'})
              </label>
              {settings.featureSelection && (
                <div className="w-40">{num('Top-k features', 'topK', 1, 200)}</div>
              )}
            </div>
          </section>

          <section className="card p-5">
            <h2 className="mb-3 font-semibold">Models ({task})</h2>
            <div className="space-y-2">
              {MODEL_DEFS.filter((m) => m.tasks.includes(task)).map((m) => (
                <label key={m.id} className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-sm dark:border-slate-800">
                  <input type="checkbox" checked={settings.models.includes(m.id)}
                    onChange={(e) => setSettings({
                      ...settings,
                      models: e.target.checked ? [...settings.models, m.id] : settings.models.filter((x) => x !== m.id),
                    })} />
                  {m.name}
                </label>
              ))}
            </div>
            <p className="mt-3 text-xs text-slate-500">
              Classical ML is implemented in TypeScript and trained in a Web Worker, so the page stays responsive.
              For tabular data this needs no model download and no GPU. Cross-validation retrains each model per fold - lower folds or trees for large datasets.
            </p>
            <button className="btn-primary mt-4 w-full py-3 text-base" disabled={training} onClick={train}>
              {training ? 'Training in worker...' : 'Train selected models'}
            </button>
            {output && <button className="btn-ghost mt-2 w-full" onClick={() => setTab('results')}>View last results</button>}
          </section>
        </div>
      )}

      {tab === 'results' && (
        !output || !result ? (
          <section className="card p-8 text-center">
            <p className="mb-4 text-slate-500">No trained models yet.</p>
            <button className="btn-primary" onClick={() => setTab('train')}>Go to Train</button>
          </section>
        ) : (
          <div className="space-y-4">
            <section className="card overflow-x-auto p-5">
              <h2 className="mb-1 font-semibold">Model comparison (held-out test set, {output.nTest.toLocaleString()} rows)</h2>
              <p className="mb-3 text-xs text-slate-500">
                {output.nTrain.toLocaleString()} train / {output.nTest.toLocaleString()} test, seed {settings.seed}
                {output.nDroppedTarget > 0 ? `, ${output.nDroppedTarget} rows dropped for missing target` : ''}.
                Encoded features used: {output.preprocessor.selectedNames.length} of {output.preprocessor.outputNames.length}.
              </p>
              <table className="min-w-full">
                <thead><tr>
                  <th className="th">Model</th>
                  {Object.keys(result.metrics).map((k) => <th key={k} className="th">{k}</th>)}
                  <th className="th">CV {output.task === 'classification' ? 'F1' : 'R2'}</th>
                  <th className="th">Train time</th><th className="th"></th>
                </tr></thead>
                <tbody>
                  {output.results.map((r) => (
                    <tr key={r.id} className={`border-t border-slate-100 dark:border-slate-800 ${r.id === output.bestModelId ? 'bg-indigo-50 dark:bg-indigo-950/40' : ''}`}>
                      <td className="td font-medium">{r.name}{r.id === output.bestModelId ? ' (best)' : ''}</td>
                      {Object.keys(result.metrics).map((k) => <td key={k} className="td">{fmt(r.metrics[k], 4)}</td>)}
                      <td className="td">{r.cvScore !== null ? `${fmt(r.cvScore, 3)} +/- ${fmt(r.cvStd ?? 0, 3)}` : 'off'}</td>
                      <td className="td">{r.trainMs} ms</td>
                      <td className="td"><button className="btn-ghost px-2 py-1 text-xs" onClick={() => setSelectedModel(r.id)}>Inspect</button></td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-4 flex flex-wrap gap-2">
                <button className="btn-ghost" onClick={exportPredictions}>Export predictions CSV ({result.name})</button>
                <button className="btn-ghost" onClick={exportModel}>Export model JSON</button>
                <button className="btn-ghost" onClick={exportReport}>Export Markdown report</button>
                <button className="btn-primary" onClick={() => setTab('predict')}>Open prediction explorer</button>
              </div>
            </section>

            <div className="grid gap-4 lg:grid-cols-2">
              <section className="card p-5">
                <h3 className="mb-3 font-semibold">{output.task === 'classification' ? 'Macro F1 by model' : 'R2 by model'}</h3>
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={output.results.map((r) => ({ name: r.name, score: output.task === 'classification' ? r.metrics.f1 : r.metrics.r2 }))}>
                    <CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="name" tick={{ fontSize: 10 }} interval={0} angle={-18} textAnchor="end" height={60} />
                    <YAxis tick={{ fontSize: 11 }} /><Tooltip />
                    <Bar dataKey="score" radius={[4, 4, 0, 0]}>
                      {output.results.map((r) => <Cell key={r.id} fill={r.id === output.bestModelId ? '#6d5cff' : '#94a3b8'} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </section>

              <section className="card p-5">
                <h3 className="mb-1 font-semibold">Permutation importance - {result.name}</h3>
                <p className="mb-2 text-xs text-slate-500">Drop in test {output.task === 'classification' ? 'macro F1' : 'R2'} when the feature is shuffled. Negative means shuffling helped by chance.</p>
                <ResponsiveContainer width="100%" height={240}>
                  <BarChart data={result.importance.slice(0, 12)} layout="vertical">
                    <CartesianGrid strokeDasharray="3 3" /><XAxis type="number" tick={{ fontSize: 11 }} />
                    <YAxis type="category" dataKey="feature" width={140} tick={{ fontSize: 11 }} /><Tooltip />
                    <Bar dataKey="drop" fill="#00b8a9" radius={[0, 4, 4, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </section>

              {output.task === 'classification' && result.confusion && result.classes && (
                <section className="card overflow-x-auto p-5">
                  <h3 className="mb-3 font-semibold">Confusion matrix - {result.name} (rows = actual, columns = predicted)</h3>
                  <table>
                    <thead><tr><th className="th"></th>{result.classes.map((c) => <th key={c} className="th">{c}</th>)}</tr></thead>
                    <tbody>
                      {result.confusion.map((rowVals, i) => (
                        <tr key={i}>
                          <td className="td font-medium">{result.classes![i]}</td>
                          {rowVals.map((v, j) => (
                            <td key={j} className="td text-center font-semibold" style={{
                              backgroundColor: i === j ? 'rgba(0,184,169,0.35)' : v > 0 ? 'rgba(230,80,80,0.25)' : undefined,
                            }}>{v}</td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {output.classBalance && <p className="mt-3 text-sm text-slate-500">Class balance: {output.classBalance.map((c) => `${c.label} ${c.count.toLocaleString()}`).join(', ')}</p>}
                </section>
              )}

              {output.task === 'classification' && result.roc && result.roc.length > 1 && (
                <section className="card p-5">
                  <h3 className="mb-3 font-semibold">ROC curve - {result.name} (AUC {fmt(result.metrics.rocAuc, 3)})</h3>
                  <ResponsiveContainer width="100%" height={260}>
                    <LineChart data={result.roc}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'False positive rate', position: 'insideBottom', offset: -4, fontSize: 11 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} label={{ value: 'True positive rate', angle: -90, position: 'insideLeft', fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="tpr" stroke="#6d5cff" dot={false} strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                </section>
              )}

              {output.task === 'regression' && (
                <>
                  <section className="card p-5">
                    <h3 className="mb-3 font-semibold">Actual vs predicted - {result.name}</h3>
                    <ResponsiveContainer width="100%" height={260}>
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis type="number" dataKey="actual" name="Actual" tick={{ fontSize: 11 }} />
                        <YAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 11 }} />
                        <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                        <Scatter data={result.testActual.slice(0, 500).map((a, i) => ({ actual: a as number, predicted: result.testPredicted[i] as number }))} fill="#6d5cff" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </section>
                  <section className="card p-5">
                    <h3 className="mb-3 font-semibold">Residuals vs predicted - {result.name}</h3>
                    <ResponsiveContainer width="100%" height={260}>
                      <ScatterChart>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis type="number" dataKey="predicted" name="Predicted" tick={{ fontSize: 11 }} />
                        <YAxis type="number" dataKey="residual" name="Residual" tick={{ fontSize: 11 }} />
                        <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                        <ReferenceLine y={0} stroke="#e65050" />
                        <Scatter data={result.testActual.slice(0, 500).map((a, i) => ({ predicted: result.testPredicted[i] as number, residual: (a as number) - (result.testPredicted[i] as number) }))} fill="#00b8a9" />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </section>
                </>
              )}

              {result.coefficients && (
                <section className="card overflow-x-auto p-5">
                  <h3 className="mb-1 font-semibold">Linear coefficients - {result.name}</h3>
                  <p className="mb-3 text-xs text-slate-500">On standardized features, so magnitudes are comparable. {result.id === 'logistic' ? 'Mean weight across one-vs-rest heads.' : ''}</p>
                  <table className="min-w-full">
                    <thead><tr><th className="th">Encoded feature</th><th className="th">Coefficient</th></tr></thead>
                    <tbody>
                      {result.coefficients.slice(0, 20).map((c) => (
                        <tr key={c.feature} className="border-t border-slate-100 dark:border-slate-800">
                          <td className="td">{c.feature}</td><td className="td">{fmt(c.value, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
              )}
            </div>
          </div>
        )
      )}

      {tab === 'predict' && (
        !output || !result ? (
          <section className="card p-8 text-center">
            <p className="mb-4 text-slate-500">Train a model first - the explorer uses the real trained artifact for live predictions.</p>
            <button className="btn-primary" onClick={() => setTab('train')}>Go to Train</button>
          </section>
        ) : (
          <div className="grid gap-4 lg:grid-cols-3">
            <section className="card p-5 lg:col-span-2">
              <h2 className="mb-3 font-semibold">Feature values</h2>
              <div className="grid gap-3 sm:grid-cols-2">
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
              <button className="btn-ghost mt-4" onClick={() => {
                const init: Record<string, string> = {};
                for (const f of output.preprocessor.features) init[f.name] = f.kind === 'numeric' ? String(Math.round(f.median * 100) / 100) : f.mode;
                setPredictValues(init);
              }}>Reset to training median / mode</button>
            </section>
            <section className="card p-5">
              <label className="label">Model</label>
              <select className="input" value={result.id} onChange={(e) => setSelectedModel(e.target.value)}>
                {output.results.map((r) => <option key={r.id} value={r.id}>{r.name}{r.id === output.bestModelId ? ' (best)' : ''}</option>)}
              </select>
              <div className="mt-5 rounded-xl bg-indigo-50 p-4 dark:bg-indigo-950/40">
                <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">Predicted {output.target}</p>
                <p className="mt-1 text-3xl font-bold">{livePrediction ? (livePrediction.label ?? fmt(livePrediction.value, 3)) : '-'}</p>
                {livePrediction?.probs && result.classes && (
                  <div className="mt-3 space-y-1.5">
                    {result.classes.map((c, i) => (
                      <div key={c} className="flex items-center gap-2 text-sm">
                        <span className="w-24 truncate">{c}</span>
                        <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                          <div className="h-full bg-accent" style={{ width: `${(livePrediction.probs![i] ?? 0) * 100}%` }} />
                        </div>
                        <span className="w-14 text-right">{fmt((livePrediction.probs![i] ?? 0) * 100, 1)}%</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
              <p className="mt-3 text-xs text-slate-500">Prediction runs the same preprocessing + artifact code used in evaluation. Edit any feature to see the effect live.</p>
            </section>
          </div>
        )
      )}

      {tab === 'insights' && (
        <div className="grid gap-4 lg:grid-cols-2">
          <section className="card p-5">
            <h2 className="mb-1 font-semibold">Analyst insights</h2>
            <p className="mb-3 text-xs text-slate-500">Rule-grounded analyst: every statement is generated from computed statistics and metrics only. No LLM, no external API.</p>
            <ul className="space-y-2.5 text-sm">
              {insights.map((s, i) => <li key={i} className="rounded-lg bg-slate-50 px-3 py-2 dark:bg-slate-800/60">{s}</li>)}
            </ul>
            <button className="btn-ghost mt-4" onClick={exportReport}>Download Markdown report</button>
          </section>
          <section className="card p-5">
            <h2 className="mb-1 font-semibold">Ask about this dataset / model</h2>
            <p className="mb-3 text-xs text-slate-500">A deterministic parser answers from computed results. Unknown questions get honest guidance, never invented numbers.</p>
            <div className="flex flex-wrap gap-2">
              {['Which feature is most important?', 'What is the accuracy?', 'Missing values?', 'Correlation with target?', 'Best model?', 'Class balance?'].map((q) => (
                <button key={q} className="btn-ghost px-2.5 py-1.5 text-xs" onClick={() => { setQuestion(q); setAnswer(answerQuestion(q, insightCtx)); }}>{q}</button>
              ))}
            </div>
            <div className="mt-3 flex gap-2">
              <input className="input" placeholder="e.g. outliers, mean of monthly_charge..." value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={(e) => { if (e.key === 'Enter') setAnswer(answerQuestion(question, insightCtx)); }} />
              <button className="btn-primary" onClick={() => setAnswer(answerQuestion(question, insightCtx))}>Ask</button>
            </div>
            {answer && <div className="mt-4 rounded-xl bg-indigo-50 px-4 py-3 text-sm dark:bg-indigo-950/40">{answer}</div>}
          </section>
        </div>
      )}

      <footer className="mt-8 text-center text-xs text-slate-400">
        InsightForge AutoML - classical ML in a Web Worker, zero backend. Settings persist in localStorage; datasets can be saved to IndexedDB. Nothing is uploaded anywhere.
      </footer>
    </div>
  );
}
