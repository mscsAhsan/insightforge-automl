import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Bar, BarChart, CartesianGrid, Cell as RCell, Legend, Line, LineChart,
  ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts';
import {
  Cell, Table, download, fmt, isMissing, parseNumber, pct, profileTable, tableToCsv,
} from './lib/core';
import { ACCEPTED_EXTENSIONS, IngestResult, ingestFile, ingestText, joinTables } from './lib/ingest';
import { AuditReport, CleanResult, applyCleaning, auditTable, cleaningLogMarkdown } from './lib/audit';
import {
  ALLOWED_FEATURE_ENGINEERING, ALLOWED_METRICS, ALLOWED_MODELS, PlanContext, TrainingPlan,
  buildPlanPayload, cohereEmbed, cohereExplain, coherePlan, localPlan, planToMarkdown,
} from './lib/planner';
import {
  MODEL_NAMES, TrainConfig, TrainOutput, corr, driftReport, occlusionExplain, predictTable,
} from './lib/engine';
import { experimentCsv, modelCardMarkdown, notebookJson } from './lib/exports';
import { idbDelete, idbLoad, idbSave } from './lib/idb';

const STEPS = ['Ingest', 'Audit and Clean', 'AI Plan', 'Train and Tune', 'Results and Explain', 'Predict and Export'];
const COHERE_MODELS = ['command-a-03-2025', 'command-r7b-12-2024', 'command-a-reasoning-08-2025'];
const PALETTE = ['#6366f1', '#14b8a6', '#f59e0b', '#ec4899', '#0ea5e9', '#84cc16', '#a855f7', '#f43f5e'];

interface Experiment {
  timestamp: string; fileName: string; target: string; bestModel: string;
  primaryMetric: string; cvScore: number | null; testScore: number | null; planSource: string;
}

function ChartCard({ title, sub, caption, children }: { title: string; sub: string; caption?: string; children: React.ReactNode }) {
  return (
    <div className="card p-5">
      <div className="chart-title">{title}</div>
      <div className="chart-sub">{sub}</div>
      <div className="mt-4">{children}</div>
      {caption && <div className="chart-caption"><strong>How to read it:</strong> {caption}</div>}
    </div>
  );
}
function DataTable({ table, maxRows = 12 }: { table: Table; maxRows?: number }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead><tr>{table.columns.map((c, i) => <th key={i}>{c || '(blank header)'}</th>)}</tr></thead>
        <tbody>
          {table.rows.slice(0, maxRows).map((r, i) => (
            <tr key={i}>{r.map((v, j) => (
              <td key={j} className={typeof v === 'number' ? 'num' : ''}>
                {isMissing(v) ? <span className="text-rose-500">missing</span> : String(v).slice(0, 60)}
              </td>))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
const axisTick = { fontSize: 12, fill: '#64748b' };

export default function App() {
  const [dark, setDark] = useState(() => localStorage.getItem('insightforge-theme-v3') === 'dark');
  const [step, setStep] = useState(0);
  const [ingest, setIngest] = useState<IngestResult | null>(null);
  const [secondIngest, setSecondIngest] = useState<IngestResult | null>(null);
  const [joinLeftKey, setJoinLeftKey] = useState('');
  const [joinRightKey, setJoinRightKey] = useState('');
  const [joinHow, setJoinHow] = useState<'inner' | 'left'>('left');
  const [joinMsg, setJoinMsg] = useState('');
  const [hasHeader, setHasHeader] = useState(true);
  const [pasteText, setPasteText] = useState('');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [dragOver, setDragOver] = useState(false);
  const [table, setTable] = useState<Table | null>(null);
  const [fileName, setFileName] = useState('');
  const [versions, setVersions] = useState<{ label: string; table: Table }[]>([]);
  const [audit, setAudit] = useState<AuditReport | null>(null);
  const [approvedOps, setApprovedOps] = useState<Set<string>>(new Set());
  const [cleanResult, setCleanResult] = useState<CleanResult | null>(null);
  const [auditTarget, setAuditTarget] = useState('');
  const [apiKey, setApiKey] = useState(() => sessionStorage.getItem('cohere-key') ?? localStorage.getItem('cohere-key-remembered') ?? '');
  const [rememberKey, setRememberKey] = useState(() => !!localStorage.getItem('cohere-key-remembered'));
  const [cohereModel, setCohereModel] = useState(COHERE_MODELS[0]);
  const [includeSamples, setIncludeSamples] = useState(false);
  const [useEmbeddings, setUseEmbeddings] = useState(false);
  const [embedStatus, setEmbedStatus] = useState('');
  const [embeddings, setEmbeddings] = useState<{ column: string; vectors: number[][] } | null>(null);
  const [plan, setPlan] = useState<TrainingPlan | null>(null);
  const [planWarnings, setPlanWarnings] = useState<string[]>([]);
  const [planApproved, setPlanApproved] = useState(false);
  const [showPayload, setShowPayload] = useState(false);
  const [trialBudget, setTrialBudget] = useState(30);
  const [folds, setFolds] = useState(5);
  const [testPct, setTestPct] = useState(20);
  const [seed, setSeed] = useState(42);
  const [training, setTraining] = useState(false);
  const [progress, setProgress] = useState<{ text: string; frac: number } | null>(null);
  const [output, setOutput] = useState<TrainOutput | null>(null);
  const [selectedModel, setSelectedModel] = useState('');
  const [threshold, setThreshold] = useState(0.5);
  const [fpCost, setFpCost] = useState(1);
  const [fnCost, setFnCost] = useState(5);
  const [cohereExplanation, setCohereExplanation] = useState('');
  const [question, setQuestion] = useState('');
  const [answer, setAnswer] = useState('');
  const [predictInputs, setPredictInputs] = useState<Record<string, string>>({});
  const [batch, setBatch] = useState<{ table: Table; pred: (string | number)[]; probs?: number[][]; schema: { missing: string[]; extra: string[] }; drift: ReturnType<typeof driftReport> } | null>(null);
  const [experiments, setExperiments] = useState<Experiment[]>(() => {
    try { return JSON.parse(localStorage.getItem('insightforge-experiments') ?? '[]'); } catch { return []; }
  });
  const [savedExists, setSavedExists] = useState(false);
  const workerRef = useRef<Worker | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const lastFileRef = useRef<File | null>(null);
  const secondFileRef = useRef<HTMLInputElement>(null);
  const batchFileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark);
    localStorage.setItem('insightforge-theme-v3', dark ? 'dark' : 'light');
  }, [dark]);
  useEffect(() => { idbLoad().then((d) => setSavedExists(!!d)).catch(() => setSavedExists(false)); }, []);
  useEffect(() => {
    if (apiKey) sessionStorage.setItem('cohere-key', apiKey); else sessionStorage.removeItem('cohere-key');
    if (rememberKey && apiKey) localStorage.setItem('cohere-key-remembered', apiKey);
    else localStorage.removeItem('cohere-key-remembered');
  }, [apiKey, rememberKey]);

  const profiles = useMemo(() => (table ? profileTable(table) : []), [table]);
  const planCtx: PlanContext | null = useMemo(() => table && audit ? {
    fileName, table, profiles, auditSummary: audit.summary,
    issues: audit.issues.map((i) => `${i.title}: ${i.detail}`), includeSampleRows: includeSamples,
  } : null, [table, audit, fileName, profiles, includeSamples]);
  const stepEnabled = [true, !!table, !!audit, !!planApproved, !!output, !!output];
  const stepDone = [!!table, !!cleanResult, !!planApproved, !!output, !!output, false];
  const selected = output?.results.find((r) => r.id === selectedModel) ?? output?.results[0];

  async function handleFile(file: File, second = false) {
    if (!second) lastFileRef.current = file;
    setBusy(`Reading ${file.name}...`); setError('');
    try {
      const res = await ingestFile(file, {
        hasHeader,
        onProgress: (msg, frac) => setBusy(frac !== undefined ? `${msg} ${Math.round(frac * 100)}%` : msg),
      });
      if (second) { setSecondIngest(res); setJoinLeftKey(table?.columns[0] ?? ''); setJoinRightKey(res.table.columns[0] ?? ''); }
      else setIngest(res);
    } catch (e) { setError((e as Error).message); } finally { setBusy(''); }
  }
  function confirmTable(res: IngestResult) {
    setTable(res.table); setFileName(res.fileName);
    setVersions([{ label: 'Original extracted table', table: res.table }]);
    setCleanResult(null); setPlan(null); setPlanApproved(false); setOutput(null); setBatch(null);
    rerunAudit(res.table, '');
    setStep(1);
  }
  function rerunAudit(t: Table, target: string) {
    const rep = auditTable(t, target || null);
    setAudit(rep);
    setApprovedOps(new Set(rep.ops.filter((o) => o.defaultApproved).map((o) => o.id)));
  }
  function applyClean() {
    if (!table || !audit) return;
    const res = applyCleaning(table, audit.ops, approvedOps);
    setVersions((v) => [...v, { label: `Cleaned (${res.applied.length} operations)`, table: res.table }]);
    setTable(res.table); setCleanResult(res);
    rerunAudit(res.table, auditTarget);
  }
  function undoVersion() {
    if (versions.length < 2) return;
    const prev = versions[versions.length - 2];
    setVersions(versions.slice(0, -1));
    setTable(prev.table); setCleanResult(null);
    rerunAudit(prev.table, auditTarget);
  }
  async function makePlan(useCohere: boolean) {
    if (!planCtx) return;
    setBusy(useCohere ? 'Asking Cohere for a training plan...' : 'Building local plan...');
    setError(''); setPlanWarnings([]);
    try {
      if (useCohere) {
        if (!apiKey.trim()) throw new Error('Enter your Cohere API key first, or use the local planner.');
        const { plan: p, warnings } = await coherePlan(apiKey.trim(), cohereModel, planCtx);
        setPlan(p); setPlanWarnings(warnings);
      } else setPlan(localPlan(planCtx));
      setPlanApproved(false); setEmbeddings(null); setEmbedStatus('');
    } catch (e) {
      setError(`${(e as Error).message} Falling back to the local planner so you are not blocked.`);
      setPlan(localPlan(planCtx)); setPlanApproved(false);
    } finally { setBusy(''); }
  }
  async function prepareEmbeddings() {
    if (!plan || !table) return;
    const textCol = profiles.find((p) => p.kind === 'text' && p.name !== plan.targetColumn);
    if (!textCol) { setEmbedStatus('No text column found to embed.'); return; }
    if (!apiKey.trim()) { setEmbedStatus('Cohere key required for embeddings.'); return; }
    setBusy('Embedding text column with Cohere...');
    try {
      const cap = Math.min(table.rows.length, 2000);
      const texts = table.rows.slice(0, cap).map((r) => String(r[textCol.index] ?? ''));
      const vectors = await cohereEmbed(apiKey.trim(), texts);
      const full = table.rows.map((_, i) => vectors[i] ?? Array(vectors[0]?.length ?? 0).fill(0));
      setEmbeddings({ column: textCol.name, vectors: full });
      setEmbedStatus(`Embedded ${cap} rows of "${textCol.name}" (${vectors[0]?.length ?? 0} dims, PCA-reduced inside each training fold).${table.rows.length > cap ? ' Rows beyond 2000 get zero vectors.' : ''}`);
    } catch (e) {
      setEmbedStatus(`Embedding failed: ${(e as Error).message}`);
      setEmbeddings(null);
    } finally { setBusy(''); }
  }
  function currentConfig(): TrainConfig | null {
    if (!plan) return null;
    return {
      target: plan.targetColumn, task: plan.problemType,
      dropColumns: plan.dropColumns.map((d) => d.column),
      models: plan.candidateModels.map((m) => m.model),
      metric: plan.primaryMetric, validation: plan.validationScheme,
      groupColumn: plan.groupColumn, timeColumn: plan.timeColumn,
      folds, testPct, seed, trialBudget, featureEngineering: plan.featureEngineering,
      imbalance: plan.classImbalanceStrategy, hyperparameterRanges: plan.hyperparameterRanges,
      embeddings: useEmbeddings ? embeddings : null,
    };
  }
  function train() {
    if (!table || !plan) return;
    const config = currentConfig()!;
    setTraining(true); setError(''); setOutput(null);
    setProgress({ text: 'Starting worker...', frac: 0 });
    const worker = new Worker(new URL('./workers/train.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (e: MessageEvent) => {
      const msg = e.data;
      if (msg.type === 'progress') setProgress({ text: msg.text, frac: msg.frac });
      else if (msg.type === 'done') {
        const out = msg.output as TrainOutput;
        setOutput(out); setSelectedModel(out.bestModelId);
        setTraining(false); setProgress(null); worker.terminate();
        const best = out.results[0];
        const exp: Experiment = {
          timestamp: new Date().toISOString(), fileName, target: out.target,
          bestModel: best.name, primaryMetric: out.metric, cvScore: best.cvScore,
          testScore: best.metrics[out.metric] ?? null, planSource: plan.source,
        };
        setExperiments((prev) => {
          const next = [exp, ...prev].slice(0, 30);
          localStorage.setItem('insightforge-experiments', JSON.stringify(next));
          return next;
        });
        setStep(4);
      } else if (msg.type === 'error') {
        setError(msg.message); setTraining(false); setProgress(null); worker.terminate();
      }
    };
    worker.onerror = (e) => { setError(`Worker error: ${e.message}`); setTraining(false); };
    worker.postMessage({ type: 'train', table, config });
  }
  async function handleBatch(file: File) {
    if (!output || !selected) return;
    setBusy('Reading batch file...'); setError('');
    try {
      const res = await ingestFile(file, { hasHeader: true });
      const cfg = currentConfig()!;
      if (cfg.embeddings && apiKey.trim()) {
        const ci = res.table.columns.indexOf(cfg.embeddings.column);
        if (ci >= 0) {
          setBusy('Embedding batch text column with Cohere...');
          const vectors = await cohereEmbed(apiKey.trim(), res.table.rows.map((r) => String(r[ci] ?? '')));
          cfg.embeddings = { column: cfg.embeddings.column, vectors };
        } else cfg.embeddings = null;
      } else if (cfg.embeddings) {
        cfg.embeddings = null;
        setError('Note: this model uses Cohere embedding features but no key is entered, so batch rows were scored with neutral embedding values. Enter the key in Step 3 for exact batch scoring.');
      }
      const { pred, probs, schema } = predictTable(output.preprocessor, selected.artifact, res.table, cfg);
      setBatch({ table: res.table, pred, probs, schema, drift: driftReport(output.trainFeatureStats, res.table) });
    } catch (e) { setError((e as Error).message); } finally { setBusy(''); }
  }
  function answerQuestion() {
    const q = question.toLowerCase();
    if (!output) { setAnswer('Train a model first, then ask about the results.'); return; }
    const best = output.results[0];
    if (q.includes('best') || q.includes('which model'))
      setAnswer(`${best.name} ranked first by cross-validated ${output.metric} (${best.cvScore !== null ? fmt(best.cvScore) : '-'}). Holdout ${output.metric}: ${fmt(best.metrics[output.metric] ?? 0)}.`);
    else if (q.includes('important') || q.includes('feature'))
      setAnswer(`Most important features by permutation drop: ${best.importance.slice(0, 5).map((i) => `${i.feature} (${fmt(i.drop)})`).join(', ')}.`);
    else if (q.includes('accuracy') || q.includes('score') || q.includes('metric'))
      setAnswer(Object.entries(best.metrics).map(([k, v]) => `${k}: ${fmt(v)}`).join(', ') + ` on ${output.nTest} holdout rows.`);
    else if (q.includes('stack'))
      setAnswer(output.stacking ? `Stacking metrics: ${Object.entries(output.stacking.metrics).map(([k, v]) => `${k}: ${fmt(v)}`).join(', ')}. Out-of-fold meta score: ${fmt(output.stacking.oofScore)}.` : 'Stacking was not available for this run.');
    else if (q.includes('calibr'))
      setAnswer(output.calibration ? `Brier score before calibration ${fmt(output.calibration.brierBefore)}, after Platt scaling ${fmt(output.calibration.brierAfter)}. Lower is better.` : 'Calibration applies to binary classification only.');
    else if (q.includes('data') || q.includes('rows'))
      setAnswer(`Used ${output.nUsed} rows (${output.nTrain} train, ${output.nTest} holdout), dropped ${output.nDroppedTarget} rows with missing target.`);
    else
      setAnswer('I can answer from computed results about: best model, important features, metrics, stacking, calibration, and data size. For open-ended interpretation, use the Cohere explanation button if you have a key.');
  }
  async function explainWithCohere() {
    if (!output || !apiKey.trim()) { setError('Enter a Cohere key in Step 3 first.'); return; }
    setBusy('Asking Cohere to interpret computed results...');
    try {
      const best = output.results[0];
      const summary = [
        `Task: ${output.task}, target: ${output.target}, primary metric: ${output.metric}`,
        `Rows used: ${output.nUsed}, train ${output.nTrain}, holdout ${output.nTest}`,
        `Leaderboard: ${output.results.map((r) => `${r.name} CV ${r.cvScore !== null ? fmt(r.cvScore) : '-'} holdout ${fmt(r.metrics[output.metric] ?? 0)}`).join('; ')}`,
        `Best model metrics: ${Object.entries(best.metrics).map(([k, v]) => `${k}=${fmt(v)}`).join(', ')}`,
        `Top features: ${best.importance.slice(0, 8).map((i) => `${i.feature} drop ${fmt(i.drop)}`).join(', ')}`,
        output.stacking ? `Stacking OOF score ${fmt(output.stacking.oofScore)}` : 'No stacking',
        output.calibration ? `Brier before ${fmt(output.calibration.brierBefore)} after ${fmt(output.calibration.brierAfter)}` : '',
        `Warnings: ${output.warnings.join('; ') || 'none'}`,
      ].join('\n');
      setCohereExplanation(await cohereExplain(apiKey.trim(), cohereModel, summary));
    } catch (e) { setError((e as Error).message); } finally { setBusy(''); }
  }

  const missingChart = profiles.filter((p) => p.missing > 0)
    .map((p) => ({ name: p.name, missing: +(p.missingPct * 100).toFixed(1) }))
    .sort((a, b) => b.missing - a.missing).slice(0, 15);
  const numericProfiles = profiles.filter((p) => p.kind === 'numeric').slice(0, 10);
  const corrMatrix = useMemo(() => {
    if (!table) return [];
    return numericProfiles.map((a) => numericProfiles.map((b) => {
      const pairs = table.rows.map((r) => [parseNumber(r[a.index]), parseNumber(r[b.index])] as const)
        .filter(([x, y]) => x !== null && y !== null);
      return corr(pairs.map((p) => p[0]!), pairs.map((p) => p[1]!));
    }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [table, profiles.length]);

  return (
    <div className="mx-auto min-h-screen max-w-7xl px-4 pb-16 sm:px-6">
      <header className="sticky top-0 z-40 -mx-4 border-b border-slate-200/70 bg-white/80 px-4 py-3 backdrop-blur dark:border-slate-800 dark:bg-slate-950/80 sm:-mx-6 sm:px-6">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-indigo-600 text-lg font-extrabold text-white">IF</div>
          <div className="min-w-0 flex-1">
            <div className="truncate text-lg font-extrabold tracking-tight">InsightForge AutoML Workbench</div>
            <div className="truncate text-xs text-slate-500 dark:text-slate-400">
              Any-format data in, AI-planned training, honest validation. Data stays in your browser unless you send a profile to Cohere.
            </div>
          </div>
          {table && <span className="chip">{fileName} - {table.rows.length.toLocaleString()} rows x {table.columns.length} cols - v{versions.length}</span>}
          <button className="btn-ghost" onClick={() => setDark(!dark)} aria-label="Toggle theme">{dark ? 'Light' : 'Dark'}</button>
        </div>
        <nav className="mt-3 flex gap-2 overflow-x-auto pb-1" aria-label="Workflow steps">
          {STEPS.map((label, i) => (
            <button key={label} disabled={!stepEnabled[i]} onClick={() => setStep(i)}
              title={!stepEnabled[i] ? 'Complete the previous step first' : label}
              className={`step-btn ${step === i ? 'step-active' : stepDone[i] ? 'step-done' : stepEnabled[i] ? 'step-idle' : 'step-disabled'}`}>
              <span className={`step-num ${step === i ? 'bg-white/20 text-white' : stepDone[i] ? 'bg-teal-600 text-white' : 'bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300'}`}>
                {stepDone[i] && step !== i ? '✓' : i + 1}
              </span>
              <span className="whitespace-nowrap text-sm font-bold">{label}</span>
            </button>
          ))}
        </nav>
      </header>

      {error && <div className="mt-4 rounded-2xl border border-rose-300 bg-rose-50 px-4 py-3 text-sm text-rose-800 dark:border-rose-900 dark:bg-rose-950/50 dark:text-rose-200" role="alert">{error}</div>}
      {busy && <div className="mt-4 rounded-2xl border border-indigo-200 bg-indigo-50 px-4 py-3 text-sm font-semibold text-indigo-800 dark:border-indigo-900 dark:bg-indigo-950/50 dark:text-indigo-200">{busy}</div>}

      {step === 0 && (
        <main className="mt-6 space-y-6">
          <section className="card overflow-hidden">
            <div className="bg-gradient-to-r from-indigo-600 via-violet-600 to-teal-500 px-6 py-8 text-white sm:px-10">
              <h1 className="text-3xl font-extrabold tracking-tight sm:text-4xl">Bring messy data in any format.</h1>
              <p className="mt-2 max-w-3xl text-sm leading-relaxed text-indigo-50">
                CSV, TXT, Excel, JSON, PDF tables, scanned images, Parquet - InsightForge extracts a table,
                audits its quality, and only cleans when you say so. Then an AI copilot (your Cohere key) or the
                local planner designs the training strategy, and a tuned gradient boosting engine trains it with
                leakage-safe cross-validation.
              </p>
            </div>
            <div className="grid gap-6 p-6 sm:p-8 lg:grid-cols-5">
              <div className="lg:col-span-3">
                <div role="button" tabIndex={0} aria-label="Upload a data file"
                  className={`dropzone ${dragOver ? 'dropzone-over' : 'dropzone-idle'}`}
                  onClick={() => fileRef.current?.click()}
                  onKeyDown={(e) => { if (e.key === 'Enter') fileRef.current?.click(); }}
                  onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => { e.preventDefault(); setDragOver(false); const f = e.dataTransfer.files[0]; if (f) void handleFile(f); }}>
                  <div className="text-5xl">⇪</div>
                  <div className="mt-3 text-lg font-extrabold">Drop your data file here</div>
                  <div className="hint mt-1">or click to browse. Formats: {ACCEPTED_EXTENSIONS.join(', ')}</div>
                  <div className="hint">Up to 25 MB. Nothing is uploaded to a server.</div>
                </div>
                <input ref={fileRef} type="file" className="hidden" accept={ACCEPTED_EXTENSIONS.join(',')}
                  onChange={(e) => { const f = e.target.files?.[0]; if (f) void handleFile(f); e.target.value = ''; }} />
                <label className="mt-4 flex items-center gap-2 text-sm font-semibold">
                  <input type="checkbox" checked={hasHeader} onChange={(e) => setHasHeader(e.target.checked)} />
                  First row is a header row
                </label>
                {savedExists && (
                  <div className="mt-4 flex flex-wrap gap-2">
                    <button className="btn-ghost" onClick={async () => {
                      const saved = await idbLoad();
                      if (saved) confirmTable({ table: saved.table, format: 'Saved dataset', fileName: saved.name, warnings: [], rawPreview: '', confidence: 1, confidenceNote: 'Your previously saved table.' });
                    }}>Load my saved dataset</button>
                    <button className="btn-ghost" onClick={async () => { await idbDelete(); setSavedExists(false); }}>Delete saved dataset</button>
                  </div>
                )}
              </div>
              <div className="lg:col-span-2">
                <label className="label" htmlFor="paste">Or paste data</label>
                <textarea id="paste" className="input h-44 font-mono text-xs" value={pasteText}
                  onChange={(e) => setPasteText(e.target.value)}
                  placeholder={'name,age,city,churn\nAli,34,Lahore,0\nSara,28,Karachi,1'} />
                <button className="btn-primary mt-3 w-full" disabled={!pasteText.trim()}
                  onClick={() => { try { setIngest(ingestText(pasteText, 'pasted-data', hasHeader)); setError(''); } catch (e) { setError((e as Error).message); } }}>
                  Parse pasted data
                </button>
                <div className="chart-caption">
                  Messy is fine: currency symbols, inconsistent categories, missing values, duplicate rows,
                  mixed date formats. The audit step will find them and propose fixes - nothing is cleaned
                  until you approve it.
                </div>
              </div>
            </div>
          </section>

          {ingest && (
            <section className="card p-6">
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="text-xl font-extrabold">Extracted table - please confirm</h2>
                <span className="chip">{ingest.format}</span>
                <span className="chip">{ingest.table.rows.length.toLocaleString()} rows x {ingest.table.columns.length} cols</span>
                <span className="chip">Parse confidence {pct(ingest.confidence, 0)}</span>
              </div>
              <p className="hint mt-2">{ingest.confidenceNote}</p>
              {ingest.sheets && ingest.sheets.length > 1 && (
                <div className="mt-3 flex items-center gap-2">
                  <label className="label mb-0" htmlFor="sheet">Sheet</label>
                  <select id="sheet" className="input w-auto" value={ingest.activeSheet ?? ingest.sheets[0]}
                    onChange={async (e) => {
                      setBusy('Reading sheet...');
                      try {
                        const file = lastFileRef.current;
                        if (file) setIngest(await ingestFile(file, { hasHeader, sheet: e.target.value }));
                        else setError('Re-select the file to switch sheets.');
                      } catch (err) { setError((err as Error).message); } finally { setBusy(''); }
                    }}>
                    {ingest.sheets.map((s) => <option key={s} value={s}>{s}</option>)}
                  </select>
                </div>
              )}
              {ingest.warnings.length > 0 && (
                <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-amber-700 dark:text-amber-300">
                  {ingest.warnings.map((w, i) => <li key={i}>{w}</li>)}
                </ul>
              )}
              <div className="mt-4"><DataTable table={ingest.table} /></div>
              {ingest.rawPreview && (
                <details className="mt-4">
                  <summary className="cursor-pointer text-sm font-bold text-indigo-700 dark:text-indigo-300">Raw extracted text preview</summary>
                  <pre className="mt-2 max-h-56 overflow-auto rounded-2xl bg-slate-50 p-4 text-xs dark:bg-slate-800">{ingest.rawPreview}</pre>
                </details>
              )}
              <div className="mt-5 flex flex-wrap gap-3">
                <button className="btn-primary" onClick={() => confirmTable(ingest)}>Confirm table and run quality audit</button>
                <button className="btn-ghost" onClick={() => setIngest(null)}>Discard</button>
              </div>
            </section>
          )}

          {table && (
            <section className="card p-6">
              <h2 className="text-lg font-extrabold">Add a second file and join (optional)</h2>
              <p className="hint mt-1">Join another table onto the current one on a key column, for example orders joined to customers.</p>
              <div className="mt-4 flex flex-wrap items-end gap-3">
                <button className="btn-ghost" onClick={() => secondFileRef.current?.click()}>Choose second file</button>
                <input ref={secondFileRef} type="file" className="hidden" accept={ACCEPTED_EXTENSIONS.join(',')}
                  onChange={(e) => { const f = e.target.files?.[0]; if (f) void handleFile(f, true); e.target.value = ''; }} />
                {secondIngest && (
                  <>
                    <span className="chip">{secondIngest.fileName}: {secondIngest.table.rows.length} rows</span>
                    <div><label className="label">Left key</label>
                      <select className="input w-auto" value={joinLeftKey} onChange={(e) => setJoinLeftKey(e.target.value)}>
                        {table.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select></div>
                    <div><label className="label">Right key</label>
                      <select className="input w-auto" value={joinRightKey} onChange={(e) => setJoinRightKey(e.target.value)}>
                        {secondIngest.table.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                      </select></div>
                    <div><label className="label">Join type</label>
                      <select className="input w-auto" value={joinHow} onChange={(e) => setJoinHow(e.target.value as 'inner' | 'left')}>
                        <option value="left">Left (keep all current rows)</option>
                        <option value="inner">Inner (matched only)</option>
                      </select></div>
                    <button className="btn-secondary" onClick={() => {
                      const res = joinTables(table, secondIngest.table, joinLeftKey, joinRightKey, joinHow);
                      setTable(res.table);
                      setVersions((v) => [...v, { label: `Joined with ${secondIngest.fileName}`, table: res.table }]);
                      setJoinMsg(`Joined: ${res.matched} matched, ${res.unmatchedLeft} unmatched left rows. ${res.warnings.join(' ')}`);
                      rerunAudit(res.table, auditTarget);
                      setSecondIngest(null);
                    }}>Join tables</button>
                  </>
                )}
              </div>
              {joinMsg && <p className="hint mt-3">{joinMsg}</p>}
            </section>
          )}
        </main>
      )}

      {step === 1 && table && audit && (
        <main className="mt-6 space-y-6">
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="kpi"><div className="kpi-label">Data quality score</div><div className="kpi-value">{audit.qualityScore}/100</div><div className="kpi-sub">{audit.summary}</div></div>
            <div className="kpi"><div className="kpi-label">Issues found</div><div className="kpi-value">{audit.issues.length}</div><div className="kpi-sub">{audit.issues.filter((i) => i.severity === 'high').length} high severity</div></div>
            <div className="kpi"><div className="kpi-label">Duplicate rows</div><div className="kpi-value">{audit.duplicateRows}</div><div className="kpi-sub">Exact duplicates</div></div>
            <div className="kpi"><div className="kpi-label">Table version</div><div className="kpi-value">v{versions.length}</div><div className="kpi-sub">{versions[versions.length - 1]?.label}</div></div>
          </section>

          <section className="card p-6">
            <div className="flex flex-wrap items-end gap-3">
              <div className="min-w-56 flex-1">
                <label className="label" htmlFor="audit-target">Target column (optional, for imbalance and leakage checks)</label>
                <select id="audit-target" className="input" value={auditTarget}
                  onChange={(e) => { setAuditTarget(e.target.value); rerunAudit(table, e.target.value); }}>
                  <option value="">Not chosen yet</option>
                  {table.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                </select>
              </div>
              <button className="btn-ghost" disabled={versions.length < 2} onClick={undoVersion}>Undo to previous version</button>
              <button className="btn-ghost" onClick={() => download('cleaned-data.csv', tableToCsv(table), 'text/csv')}>Download current table CSV</button>
              <button className="btn-ghost" onClick={async () => {
                await idbSave({ name: fileName, table, savedAt: new Date().toISOString() });
                setSavedExists(true);
              }}>Save my dataset in this browser</button>
            </div>
            <div className="mt-4"><DataTable table={table} maxRows={8} /></div>
          </section>

          <section className="grid gap-6 lg:grid-cols-2">
            <ChartCard title="Missing values by column" sub="Share of missing cells, worst first"
              caption="Columns with heavy missingness need imputation or removal. The cleaning plan below proposes a strategy per column - you approve each one.">
              {missingChart.length ? (
                <ResponsiveContainer width="100%" height={Math.max(240, missingChart.length * 30)}>
                  <BarChart data={missingChart} layout="vertical" margin={{ left: 30, right: 30 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" domain={[0, 100]} tick={axisTick} label={{ value: 'Missing %', position: 'insideBottom', offset: -4, fontSize: 12 }} />
                    <YAxis type="category" dataKey="name" tick={axisTick} width={130} />
                    <Tooltip formatter={(v: number) => [`${v}%`, 'Missing']} />
                    <Bar dataKey="missing" fill="#f43f5e" radius={[0, 6, 6, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              ) : <p className="hint">No missing values. Excellent.</p>}
            </ChartCard>
            <ChartCard title="Correlation heatmap" sub="Pearson correlation between numeric columns"
              caption="Values near +1 or -1 mean two columns move together. A feature correlated above 0.98 with the target is a leakage suspect and gets flagged in the audit.">
              {numericProfiles.length >= 2 ? (
                <div className="overflow-auto">
                  <table className="border-collapse text-center text-xs">
                    <thead><tr><th className="p-1" />{numericProfiles.map((p) => <th key={p.name} className="max-w-16 truncate p-1 font-bold" title={p.name}>{p.name}</th>)}</tr></thead>
                    <tbody>
                      {numericProfiles.map((a, i) => (
                        <tr key={a.name}>
                          <th className="max-w-24 truncate p-1 text-left font-bold" title={a.name}>{a.name}</th>
                          {numericProfiles.map((b, j) => {
                            const v = corrMatrix[i]?.[j] ?? 0;
                            const bg = v >= 0 ? `rgba(99,102,241,${Math.abs(v) * 0.85})` : `rgba(244,63,94,${Math.abs(v) * 0.85})`;
                            return <td key={b.name} className="h-9 w-14 rounded font-semibold" style={{ background: bg, color: Math.abs(v) > 0.55 ? '#fff' : undefined }}>{v.toFixed(2)}</td>;
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : <p className="hint">At least two numeric columns are needed for a correlation heatmap.</p>}
            </ChartCard>
          </section>

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Column profiles</h2>
            <div className="table-wrap mt-4">
              <table className="data-table">
                <thead><tr><th>Column</th><th>Type</th><th className="num">Missing</th><th className="num">Unique</th><th className="num">Mean</th><th className="num">Median</th><th className="num">Std</th><th>Top values / examples</th></tr></thead>
                <tbody>
                  {profiles.map((p) => (
                    <tr key={p.name}>
                      <td className="font-bold">{p.name || '(blank)'}</td><td>{p.kind}</td>
                      <td className="num">{p.missing} ({pct(p.missingPct)})</td><td className="num">{p.unique}</td>
                      <td className="num">{p.mean !== undefined ? fmt(p.mean) : '-'}</td>
                      <td className="num">{p.median !== undefined ? fmt(p.median) : '-'}</td>
                      <td className="num">{p.std !== undefined ? fmt(p.std) : '-'}</td>
                      <td>{p.topValues.slice(0, 3).map((t) => `${t.value} (${t.count})`).join(', ')}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Audit issues</h2>
            <p className="hint mt-1">Nothing has been changed yet. Review the issues, approve cleaning operations, then click Clean Data.</p>
            <div className="mt-4 space-y-2">
              {audit.issues.length === 0 && <p className="hint">No issues detected. This table looks clean.</p>}
              {audit.issues.map((issue) => (
                <div key={issue.id} className="flex flex-wrap items-start gap-3 rounded-2xl border border-slate-200 px-4 py-3 dark:border-slate-800">
                  <span className={`chip ${issue.severity === 'high' ? '!border-rose-300 !bg-rose-50 !text-rose-700' : issue.severity === 'medium' ? '!border-amber-300 !bg-amber-50 !text-amber-700' : ''}`}>{issue.severity}</span>
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-bold">{issue.title}{issue.column ? ` - ${issue.column}` : ''}</div>
                    <div className="hint">{issue.detail} Affected: {issue.affected.toLocaleString()}.</div>
                  </div>
                </div>
              ))}
            </div>
          </section>

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Cleaning plan - your approval required</h2>
            <p className="hint mt-1">Tick the operations you approve. High-risk operations start unticked. Cleaning runs only when you click the button.</p>
            <div className="mt-4 space-y-2">
              {audit.ops.length === 0 && <p className="hint">No cleaning operations proposed.</p>}
              {audit.ops.map((op) => (
                <label key={op.id} className="flex cursor-pointer items-start gap-3 rounded-2xl border border-slate-200 px-4 py-3 transition hover:border-indigo-300 dark:border-slate-800">
                  <input type="checkbox" className="mt-1" checked={approvedOps.has(op.id)}
                    onChange={(e) => setApprovedOps((prev) => {
                      const next = new Set(prev);
                      if (e.target.checked) next.add(op.id); else next.delete(op.id);
                      return next;
                    })} />
                  <span className="min-w-0 flex-1">
                    <span className="block text-sm font-bold">{op.title}</span>
                    <span className="hint block">{op.reason} Affected: {op.affected.toLocaleString()}. Risk: {op.risk}.</span>
                    {op.mapping && Object.keys(op.mapping).length > 0 && (
                      <span className="hint block">Mapping: {Object.entries(op.mapping).slice(0, 8).map(([a, b]) => `"${a}" to "${b}"`).join(', ')}</span>
                    )}
                  </span>
                </label>
              ))}
            </div>
            <div className="mt-5 flex flex-wrap gap-3">
              <button className="btn-primary" disabled={approvedOps.size === 0} onClick={applyClean}>
                Clean Data ({approvedOps.size} approved)
              </button>
              <button className="btn-ghost" onClick={() => setStep(2)}>Skip cleaning, go to AI Plan</button>
              {cleanResult && (
                <button className="btn-ghost" onClick={() => download('cleaning-log.md',
                  cleaningLogMarkdown(fileName, versions[versions.length - 2]?.table ?? table, cleanResult), 'text/markdown')}>
                  Download cleaning log
                </button>
              )}
            </div>
            {cleanResult && (
              <div className="chart-caption">
                <strong>Cleaning applied:</strong> {cleanResult.applied.map((a) => `${a.op.title} (${a.changedCells} cells, ${a.removedRows} rows removed)`).join('; ')}.
                Table is now {cleanResult.table.rows.length.toLocaleString()} rows x {cleanResult.table.columns.length} cols. Undo is available above.
              </div>
            )}
          </section>
        </main>
      )}

      {step === 2 && table && audit && (
        <main className="mt-6 space-y-6">
          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Cohere AI Copilot</h2>
            <p className="hint mt-1">
              Enter your own Cohere API key. The AI receives a dataset profile (not your full data, unless you
              opt in to sample rows) and returns a structured training plan with reasons. The plan is validated
              against your actual columns, you edit and approve it, and only then does training run. Predictions
              always come from trained ML models, never from the LLM.
            </p>
            <div className="mt-4 grid gap-4 sm:grid-cols-2">
              <div>
                <label className="label" htmlFor="cohere-key">Cohere API key</label>
                <input id="cohere-key" type="password" className="input" value={apiKey} autoComplete="off"
                  onChange={(e) => setApiKey(e.target.value)} placeholder="Paste your key - it stays in this browser" />
                <div className="mt-2 flex flex-wrap items-center gap-4">
                  <label className="flex items-center gap-2 text-sm font-semibold">
                    <input type="checkbox" checked={rememberKey} onChange={(e) => setRememberKey(e.target.checked)} />
                    Remember in this browser
                  </label>
                  <button className="text-sm font-bold text-rose-600" onClick={() => { setApiKey(''); setRememberKey(false); }}>Clear key</button>
                </div>
                <p className="hint mt-2">
                  Security: a key used in a browser can be seen by anyone with access to this browser profile.
                  Use a trial or restricted key, never commit it to GitHub, and rotate it if shared.
                  {rememberKey ? ' Remembered keys are stored in localStorage on this device.' : ' By default the key lives only in session storage.'}
                </p>
              </div>
              <div>
                <label className="label" htmlFor="cohere-model">Cohere model</label>
                <select id="cohere-model" className="input" value={cohereModel} onChange={(e) => setCohereModel(e.target.value)}>
                  {COHERE_MODELS.map((m) => <option key={m} value={m}>{m}</option>)}
                </select>
                <label className="mt-4 flex items-start gap-2 text-sm font-semibold">
                  <input type="checkbox" className="mt-0.5" checked={includeSamples} onChange={(e) => setIncludeSamples(e.target.checked)} />
                  Include up to 20 sample rows in the AI request (off = metadata only)
                </label>
                <label className="mt-3 flex items-start gap-2 text-sm font-semibold">
                  <input type="checkbox" className="mt-0.5" checked={useEmbeddings} onChange={(e) => setUseEmbeddings(e.target.checked)} />
                  Use Cohere Embed features for text columns (extra API calls, capped at 2000 rows)
                </label>
              </div>
            </div>
            <div className="mt-5 flex flex-wrap gap-3">
              <button className="btn-primary" disabled={!!busy} onClick={() => void makePlan(true)}>Ask Cohere for a training plan</button>
              <button className="btn-secondary" disabled={!!busy} onClick={() => void makePlan(false)}>Use local planner (no key needed)</button>
              <button className="btn-ghost" onClick={() => setShowPayload(!showPayload)}>{showPayload ? 'Hide' : 'Show'} exactly what will be sent</button>
            </div>
            {showPayload && planCtx && (
              <div className="mt-4 space-y-3">
                <div><div className="label">System prompt</div>
                  <pre className="max-h-40 overflow-auto rounded-2xl bg-slate-50 p-4 text-xs dark:bg-slate-800">{buildPlanPayload(planCtx).system}</pre></div>
                <div><div className="label">User payload ({includeSamples ? 'metadata + sample rows' : 'metadata only'})</div>
                  <pre className="max-h-72 overflow-auto rounded-2xl bg-slate-50 p-4 text-xs dark:bg-slate-800">{buildPlanPayload(planCtx).user}</pre></div>
              </div>
            )}
            {planWarnings.length > 0 && (
              <ul className="mt-4 list-disc space-y-1 pl-5 text-sm text-amber-700 dark:text-amber-300">
                {planWarnings.map((w, i) => <li key={i}>{w}</li>)}
              </ul>
            )}
          </section>

          {plan && (
            <section className="card p-6">
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="text-xl font-extrabold">Training plan</h2>
                <span className="chip">{plan.source === 'cohere' ? 'Designed by Cohere AI' : 'Designed by local planner (not AI)'}</span>
                <span className="chip">{plan.problemType}</span>
              </div>
              <p className="hint mt-2"><strong>Target rationale:</strong> {plan.targetRationale}</p>
              {plan.leakageWarnings.length > 0 && (
                <div className="mt-3 rounded-2xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
                  <strong>Leakage warnings:</strong> {plan.leakageWarnings.join(' ')}
                </div>
              )}
              <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                <div><label className="label">Target column</label>
                  <select className="input" value={plan.targetColumn}
                    onChange={(e) => { setPlan({ ...plan, targetColumn: e.target.value }); setPlanApproved(false); }}>
                    {table.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select></div>
                <div><label className="label">Problem type</label>
                  <select className="input" value={plan.problemType}
                    onChange={(e) => { setPlan({ ...plan, problemType: e.target.value as TrainingPlan['problemType'] }); setPlanApproved(false); }}>
                    <option value="classification">Classification</option>
                    <option value="regression">Regression</option>
                  </select></div>
                <div><label className="label">Primary metric</label>
                  <select className="input" value={plan.primaryMetric}
                    onChange={(e) => { setPlan({ ...plan, primaryMetric: e.target.value }); setPlanApproved(false); }}>
                    {ALLOWED_METRICS.map((m) => <option key={m} value={m}>{m}</option>)}
                  </select></div>
                <div><label className="label">Validation scheme</label>
                  <select className="input" value={plan.validationScheme}
                    onChange={(e) => { setPlan({ ...plan, validationScheme: e.target.value as TrainingPlan['validationScheme'] }); setPlanApproved(false); }}>
                    <option value="stratified">Stratified k-fold</option>
                    <option value="group">Group k-fold</option>
                    <option value="time">Time split (no shuffle)</option>
                    <option value="random">Random k-fold</option>
                  </select></div>
                <div><label className="label">Group column</label>
                  <select className="input" value={plan.groupColumn ?? ''}
                    onChange={(e) => { setPlan({ ...plan, groupColumn: e.target.value || null }); setPlanApproved(false); }}>
                    <option value="">None</option>
                    {table.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select></div>
                <div><label className="label">Time column</label>
                  <select className="input" value={plan.timeColumn ?? ''}
                    onChange={(e) => { setPlan({ ...plan, timeColumn: e.target.value || null }); setPlanApproved(false); }}>
                    <option value="">None</option>
                    {table.columns.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select></div>
                <div><label className="label">Class imbalance strategy</label>
                  <select className="input" value={plan.classImbalanceStrategy}
                    onChange={(e) => { setPlan({ ...plan, classImbalanceStrategy: e.target.value as TrainingPlan['classImbalanceStrategy'] }); setPlanApproved(false); }}>
                    <option value="none">None</option>
                    <option value="class-weight">Class weights</option>
                    <option value="oversample">Oversample minority (inside folds)</option>
                  </select></div>
              </div>

              <h3 className="mt-6 font-extrabold">Candidate models (with rationale)</h3>
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                {ALLOWED_MODELS.map((m) => {
                  const cand = plan.candidateModels.find((c) => c.model === m);
                  return (
                    <label key={m} className={`model-card ${cand ? 'model-on' : 'model-off'}`}>
                      <input type="checkbox" className="mt-1" checked={!!cand}
                        onChange={(e) => {
                          const next = e.target.checked
                            ? [...plan.candidateModels, { model: m, rationale: 'Added by you.' }]
                            : plan.candidateModels.filter((c) => c.model !== m);
                          setPlan({ ...plan, candidateModels: next }); setPlanApproved(false);
                        }} />
                      <span>
                        <span className="block text-sm font-bold">{MODEL_NAMES[m]}</span>
                        <span className="hint block">{cand?.rationale ?? 'Not in plan.'}</span>
                      </span>
                    </label>
                  );
                })}
              </div>

              <h3 className="mt-6 font-extrabold">Feature engineering</h3>
              <div className="mt-3 flex flex-wrap gap-2">
                {ALLOWED_FEATURE_ENGINEERING.map((fe) => {
                  const on = plan.featureEngineering.includes(fe);
                  return (
                    <button key={fe} className={on ? 'btn-primary !px-3 !py-1.5 text-xs' : 'btn-ghost !px-3 !py-1.5 text-xs'}
                      onClick={() => {
                        setPlan({ ...plan, featureEngineering: on ? plan.featureEngineering.filter((x) => x !== fe) : [...plan.featureEngineering, fe] });
                        setPlanApproved(false);
                      }}>{fe}</button>
                  );
                })}
              </div>

              {plan.dropColumns.length > 0 && (
                <div className="mt-6">
                  <h3 className="font-extrabold">Columns to drop</h3>
                  <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
                    {plan.dropColumns.map((d) => <li key={d.column}><strong>{d.column}</strong> - {d.reason}</li>)}
                  </ul>
                </div>
              )}
              {plan.risks.length > 0 && (
                <div className="mt-4">
                  <h3 className="font-extrabold">Risks noted</h3>
                  <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">{plan.risks.map((r, i) => <li key={i}>{r}</li>)}</ul>
                </div>
              )}
              <details className="mt-4">
                <summary className="cursor-pointer text-sm font-bold text-indigo-700 dark:text-indigo-300">Hyperparameter search ranges</summary>
                <pre className="mt-2 rounded-2xl bg-slate-50 p-4 text-xs dark:bg-slate-800">{JSON.stringify(plan.hyperparameterRanges, null, 2)}</pre>
              </details>
              {useEmbeddings && (
                <div className="mt-4 flex flex-wrap items-center gap-3">
                  <button className="btn-ghost" disabled={!!busy} onClick={() => void prepareEmbeddings()}>Prepare Cohere embeddings</button>
                  {embedStatus && <span className="hint">{embedStatus}</span>}
                </div>
              )}
              <div className="mt-6 flex flex-wrap gap-3">
                <button className="btn-primary" disabled={plan.candidateModels.length === 0}
                  onClick={() => { setPlanApproved(true); setStep(3); }}>
                  Approve plan and continue to training
                </button>
                <button className="btn-ghost" onClick={() => download('training-plan.md', planToMarkdown(plan), 'text/markdown')}>Download plan</button>
              </div>
            </section>
          )}
        </main>
      )}

      {step === 3 && plan && (
        <main className="mt-6 space-y-6">
          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Train and tune</h2>
            <p className="hint mt-1">
              {plan.candidateModels.map((m) => MODEL_NAMES[m.model]).join(', ')} will be tuned by seeded random
              search scored with {folds}-fold {plan.validationScheme} cross-validation. Preprocessing is refit
              inside every fold, so validation scores are leakage-safe. The holdout test set is touched once.
            </p>
            <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div><label className="label">Hyperparameter trial budget</label>
                <select className="input" value={trialBudget} onChange={(e) => setTrialBudget(+e.target.value)}>
                  <option value={10}>10 trials (fast)</option>
                  <option value={30}>30 trials (balanced)</option>
                  <option value={60}>60 trials (thorough)</option>
                  <option value={100}>100 trials (slow)</option>
                </select></div>
              <div><label className="label">CV folds</label>
                <select className="input" value={folds} onChange={(e) => setFolds(+e.target.value)}>
                  {[3, 5, 10].map((f) => <option key={f} value={f}>{f} folds</option>)}
                </select></div>
              <div><label className="label">Holdout test %</label>
                <input type="number" className="input" min={10} max={40} value={testPct}
                  onChange={(e) => setTestPct(Math.min(40, Math.max(10, +e.target.value || 20)))} /></div>
              <div><label className="label">Random seed</label>
                <input type="number" className="input" value={seed} onChange={(e) => setSeed(+e.target.value || 42)} /></div>
            </div>
            <div className="mt-6 flex flex-wrap gap-3">
              <button className="btn-primary" disabled={training} onClick={train}>
                {training ? 'Training...' : 'Start training'}
              </button>
              {training && (
                <button className="btn-ghost" onClick={() => workerRef.current?.postMessage({ type: 'cancel' })}>Cancel</button>
              )}
            </div>
            {progress && (
              <div className="mt-5">
                <div className="flex justify-between text-sm font-semibold"><span>{progress.text}</span><span>{Math.round(progress.frac * 100)}%</span></div>
                <div className="mt-2 h-3 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                  <div className="h-full rounded-full bg-gradient-to-r from-indigo-600 to-teal-500 transition-all" style={{ width: `${progress.frac * 100}%` }} />
                </div>
              </div>
            )}
          </section>
          <section className="card p-6">
            <h3 className="font-extrabold">What makes this training honest</h3>
            <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm leading-relaxed">
              <li>Imputation, encoding, scaling, TF-IDF vocabulary, target encoding and feature selection are fit on training folds only.</li>
              <li>Target encoding for training rows uses out-of-fold means, so a row never encodes its own label.</li>
              <li>Oversampling and class weights apply inside training folds only, never before splitting.</li>
              <li>Model ranking uses cross-validation; the holdout set only reports final metrics.</li>
              <li>A dummy baseline is included so you can see whether models beat predicting the majority class or mean.</li>
            </ul>
          </section>
        </main>
      )}

      {step === 4 && output && selected && (
        <main className="mt-6 space-y-6">
          <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="kpi"><div className="kpi-label">Best model (by CV)</div><div className="kpi-value !text-xl">{output.results[0].name}</div><div className="kpi-sub">CV {output.metric}: {output.results[0].cvScore !== null ? fmt(output.results[0].cvScore) : '-'}</div></div>
            <div className="kpi"><div className="kpi-label">Holdout {output.metric}</div><div className="kpi-value">{fmt(output.results[0].metrics[output.metric] ?? 0)}</div><div className="kpi-sub">{output.nTest} untouched test rows</div></div>
            <div className="kpi"><div className="kpi-label">Trials searched</div><div className="kpi-value">{output.trials.length}</div><div className="kpi-sub">Seeded random search, CV scored</div></div>
            <div className="kpi"><div className="kpi-label">Rows used</div><div className="kpi-value">{output.nUsed.toLocaleString()}</div><div className="kpi-sub">{output.nTrain} train / {output.nTest} test, {output.nDroppedTarget} dropped (missing target)</div></div>
          </section>
          {output.warnings.length > 0 && (
            <div className="rounded-2xl border border-amber-300 bg-amber-50 px-4 py-3 text-sm text-amber-800 dark:border-amber-900 dark:bg-amber-950/40 dark:text-amber-200">
              {output.warnings.join(' ')}
            </div>
          )}
          {output.classBalance.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {output.classBalance.map((c) => <span key={c.label} className="chip">{c.label}: {c.count.toLocaleString()} ({pct(c.count / Math.max(1, output.nUsed))})</span>)}
            </div>
          )}

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Model leaderboard</h2>
            <p className="hint mt-1">Ranked by cross-validated {output.metric}. Click a model to inspect it below.</p>
            <div className="table-wrap mt-4">
              <table className="data-table">
                <thead><tr><th>Model</th><th className="num">CV {output.metric}</th><th className="num">CV std</th>
                  {Object.keys(output.results[0].metrics).slice(0, 6).map((m) => <th key={m} className="num">Holdout {m}</th>)}
                  <th className="num">Train ms</th></tr></thead>
                <tbody>
                  {output.results.map((r) => (
                    <tr key={r.id} className={`cursor-pointer ${r.id === selected.id ? '!bg-indigo-50 dark:!bg-indigo-950/50' : ''}`}
                      onClick={() => setSelectedModel(r.id)}>
                      <td className="font-bold">{r.name}{r.id === output.bestModelId ? ' ★' : ''}</td>
                      <td className="num">{r.cvScore !== null ? fmt(r.cvScore) : '-'}</td>
                      <td className="num">{r.cvStd !== null ? fmt(r.cvStd) : '-'}</td>
                      {Object.keys(output.results[0].metrics).slice(0, 6).map((m) => <td key={m} className="num">{r.metrics[m] !== undefined ? fmt(r.metrics[m]) : '-'}</td>)}
                      <td className="num">{r.trainMs}</td>
                    </tr>
                  ))}
                  {output.stacking && (
                    <tr>
                      <td className="font-bold">Stacking Ensemble</td>
                      <td className="num">{fmt(output.stacking.oofScore)} (OOF meta)</td><td className="num">-</td>
                      {Object.keys(output.results[0].metrics).slice(0, 6).map((m) => <td key={m} className="num">{output.stacking!.metrics[m] !== undefined ? fmt(output.stacking!.metrics[m]) : '-'}</td>)}
                      <td className="num">-</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
            {output.stacking && (
              <p className="hint mt-3">Stacking meta-learner weights: {output.stacking.weights.map((w) => `${w.model} ${fmt(w.weight)}`).join(', ')}. Trained on out-of-fold predictions only.</p>
            )}
            <details className="mt-4">
              <summary className="cursor-pointer text-sm font-bold text-indigo-700 dark:text-indigo-300">Hyperparameter trials ({output.trials.length})</summary>
              <div className="table-wrap mt-3 max-h-80">
                <table className="data-table">
                  <thead><tr><th>Model</th><th className="num">CV {output.metric}</th><th>Parameters</th></tr></thead>
                  <tbody>
                    {output.trials.map((t, i) => (
                      <tr key={i}><td className="font-bold">{MODEL_NAMES[t.model]}</td><td className="num">{fmt(t.cvScore)}</td>
                        <td className="font-mono text-xs">{Object.entries(t.params).map(([k, v]) => `${k}=${fmt(v)}`).join(', ')}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </section>

          <section className="grid gap-6 lg:grid-cols-2">
            <ChartCard title="Cross-validated score by model" sub={`Primary metric: ${output.metric} (higher is better)`}
              caption="Cross-validation scores estimate performance on unseen data. If the dummy baseline is close to the best model, the features carry little signal.">
              <ResponsiveContainer width="100%" height={320}>
                <BarChart data={output.results.map((r) => ({ name: r.name, cv: +(r.cvScore ?? 0).toFixed(4) }))} margin={{ bottom: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ ...axisTick, fontSize: 11 }} angle={-18} textAnchor="end" interval={0} />
                  <YAxis tick={axisTick} />
                  <Tooltip />
                  <Bar dataKey="cv" name={`CV ${output.metric}`} radius={[6, 6, 0, 0]}>
                    {output.results.map((r, i) => <RCell key={r.id} fill={PALETTE[i % PALETTE.length]} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
            <ChartCard title={`Permutation importance - ${selected.name}`} sub="Drop in score when a column is shuffled on the holdout set"
              caption="Bigger drop means the model relies more on that column. Negative drops mean shuffling helped, usually noise features.">
              <ResponsiveContainer width="100%" height={Math.max(300, selected.importance.length * 26)}>
                <BarChart data={selected.importance.map((i) => ({ name: i.feature, drop: +i.drop.toFixed(4) }))} layout="vertical" margin={{ left: 40, right: 30 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis type="number" tick={axisTick} label={{ value: `Drop in ${output.metric}`, position: 'insideBottom', offset: -4, fontSize: 12 }} />
                  <YAxis type="category" dataKey="name" tick={axisTick} width={140} />
                  <Tooltip />
                  <ReferenceLine x={0} stroke="#94a3b8" />
                  <Bar dataKey="drop" name="Importance drop" radius={[0, 6, 6, 0]}>
                    {selected.importance.map((i, k) => <RCell key={k} fill={i.drop >= 0 ? '#6366f1' : '#f43f5e'} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </section>

          {output.task === 'classification' && selected.confusion && (
            <section className="grid gap-6 lg:grid-cols-2">
              <ChartCard title={`Confusion matrix - ${selected.name}`} sub="Rows are actual classes, columns are predicted"
                caption="Diagonal cells are correct. Off-diagonal cells show exactly which classes get confused with each other.">
                <div className="overflow-auto">
                  <table className="border-collapse text-center text-sm">
                    <thead><tr><th className="p-2" />{selected.classes!.map((c) => <th key={c} className="p-2 font-bold">Pred {c}</th>)}</tr></thead>
                    <tbody>
                      {selected.confusion.map((row, i) => {
                        const rowSum = row.reduce((s, x) => s + x, 0) || 1;
                        return (
                          <tr key={i}>
                            <th className="p-2 text-left font-bold">Actual {selected.classes![i]}</th>
                            {row.map((v, j) => (
                              <td key={j} className="h-14 w-24 rounded-xl font-bold"
                                style={{ background: i === j ? `rgba(20,184,166,${0.15 + 0.75 * (v / rowSum)})` : `rgba(244,63,94,${0.08 + 0.7 * (v / rowSum)})`, color: v / rowSum > 0.55 ? '#fff' : undefined }}>
                                {v}<div className="text-xs font-semibold opacity-80">{pct(v / rowSum)}</div>
                              </td>
                            ))}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </ChartCard>
              {selected.roc && (
                <ChartCard title="ROC and precision-recall curves" sub={`Binary classification, positive class: ${selected.classes![1]}`}
                  caption="ROC shows true positive rate against false positive rate across thresholds; the dashed diagonal is random guessing. Precision-recall is more informative when the positive class is rare.">
                  <ResponsiveContainer width="100%" height={320}>
                    <LineChart margin={{ bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis type="number" dataKey="x" domain={[0, 1]} tick={axisTick} label={{ value: 'False positive rate / Recall', position: 'insideBottom', offset: -8, fontSize: 12 }} />
                      <YAxis type="number" domain={[0, 1]} tick={axisTick} label={{ value: 'TPR / Precision', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                      <Tooltip />
                      <Legend />
                      <Line data={selected.roc.map((p) => ({ x: p.fpr, roc: p.tpr }))} dataKey="roc" name={`ROC (AUC ${fmt(selected.metrics['roc-auc'] ?? 0)})`} stroke="#6366f1" dot={false} strokeWidth={2.5} />
                      {selected.pr && <Line data={selected.pr.map((p) => ({ x: p.recall, pr: p.precision }))} dataKey="pr" name="Precision-Recall" stroke="#14b8a6" dot={false} strokeWidth={2.5} />}
                      <Line data={[{ x: 0, diag: 0 }, { x: 1, diag: 1 }]} dataKey="diag" name="Random" stroke="#94a3b8" strokeDasharray="5 5" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </ChartCard>
              )}
            </section>
          )}

          {output.task === 'regression' && (
            <section className="grid gap-6 lg:grid-cols-2">
              <ChartCard title={`Actual vs predicted - ${selected.name}`} sub="Each point is a holdout row"
                caption="Points on the dashed diagonal are perfect predictions. Systematic curves away from the line show bias at low or high values.">
                <ResponsiveContainer width="100%" height={340}>
                  <ScatterChart margin={{ bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="actual" name="Actual" tick={axisTick} label={{ value: `Actual ${output.target}`, position: 'insideBottom', offset: -8, fontSize: 12 }} />
                    <YAxis type="number" dataKey="predicted" name="Predicted" tick={axisTick} label={{ value: 'Predicted', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                    <Tooltip />
                    <Scatter data={selected.testActual.map((a, i) => ({ actual: Number(a), predicted: Number(selected.testPredicted[i]) })).slice(0, 600)} fill="#6366f1" fillOpacity={0.55} />
                  </ScatterChart>
                </ResponsiveContainer>
              </ChartCard>
              <ChartCard title="Residuals" sub="Actual minus predicted, against predicted value"
                caption="Residuals should scatter randomly around zero. Funnels or curves mean the model misses structure or variance changes with magnitude.">
                <ResponsiveContainer width="100%" height={340}>
                  <ScatterChart margin={{ bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="predicted" name="Predicted" tick={axisTick} label={{ value: 'Predicted', position: 'insideBottom', offset: -8, fontSize: 12 }} />
                    <YAxis type="number" dataKey="residual" name="Residual" tick={axisTick} />
                    <Tooltip />
                    <ReferenceLine y={0} stroke="#f43f5e" strokeWidth={2} />
                    <Scatter data={selected.testActual.map((a, i) => ({ predicted: Number(selected.testPredicted[i]), residual: Number(a) - Number(selected.testPredicted[i]) })).slice(0, 600)} fill="#14b8a6" fillOpacity={0.55} />
                  </ScatterChart>
                </ResponsiveContainer>
              </ChartCard>
            </section>
          )}

          <section className="grid gap-6 lg:grid-cols-2">
            {output.calibration && (
              <ChartCard title="Probability calibration" sub="Platt scaling fit on out-of-fold scores, shown on holdout"
                caption={`Brier score ${fmt(output.calibration.brierBefore)} before and ${fmt(output.calibration.brierAfter)} after calibration. Points on the diagonal mean predicted probabilities match observed frequencies.`}>
                <ResponsiveContainer width="100%" height={320}>
                  <LineChart margin={{ bottom: 16 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis type="number" dataKey="predicted" domain={[0, 1]} tick={axisTick} label={{ value: 'Predicted probability', position: 'insideBottom', offset: -8, fontSize: 12 }} />
                    <YAxis type="number" domain={[0, 1]} tick={axisTick} label={{ value: 'Observed frequency', angle: -90, position: 'insideLeft', fontSize: 12 }} />
                    <Tooltip />
                    <Legend />
                    <Line data={output.calibration.curve} dataKey="observed" name="Observed" stroke="#6366f1" strokeWidth={2.5} />
                    <Line data={[{ predicted: 0, perfect: 0 }, { predicted: 1, perfect: 1 }]} dataKey="perfect" name="Perfect" stroke="#94a3b8" strokeDasharray="5 5" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>
            )}
            <ChartCard title="Learning curve" sub={`Best model trained on growing fractions of the training set`}
              caption="If the test score is still rising at 100%, more data would likely help. A large train-test gap signals overfitting.">
              <ResponsiveContainer width="100%" height={320}>
                <LineChart data={output.learningCurve.map((p) => ({ fraction: `${Math.round(p.fraction * 100)}%`, train: +p.trainScore.toFixed(4), test: +p.testScore.toFixed(4) }))} margin={{ bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="fraction" tick={axisTick} label={{ value: 'Training data used', position: 'insideBottom', offset: -8, fontSize: 12 }} />
                  <YAxis tick={axisTick} />
                  <Tooltip />
                  <Legend />
                  <Line dataKey="train" name={`Train ${output.metric}`} stroke="#f59e0b" strokeWidth={2.5} />
                  <Line dataKey="test" name={`Holdout ${output.metric}`} stroke="#6366f1" strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </ChartCard>
          </section>

          {output.pdp.length > 0 && (
            <section className="grid gap-6 lg:grid-cols-3">
              {output.pdp.map((p) => (
                <ChartCard key={p.feature} title={`Partial dependence: ${p.feature}`} sub="Average model output as this feature varies"
                  caption="Shows the direction and shape of this feature's effect, averaged over holdout rows. Flat means little effect.">
                  <ResponsiveContainer width="100%" height={260}>
                    <LineChart data={p.points.map((pt) => ({ value: +pt.value.toFixed(3), effect: +pt.effect.toFixed(4) }))} margin={{ bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="value" tick={axisTick} />
                      <YAxis tick={axisTick} domain={['auto', 'auto']} />
                      <Tooltip />
                      <Line dataKey="effect" name="Average output" stroke="#14b8a6" strokeWidth={2.5} />
                    </LineChart>
                  </ResponsiveContainer>
                </ChartCard>
              ))}
            </section>
          )}

          {output.thresholdCurve.length > 0 && (
            <section className="card p-6">
              <h2 className="text-xl font-extrabold">Decision threshold and cost</h2>
              <p className="hint mt-1">Move the threshold and set error costs. The recommended threshold minimizes total cost on the holdout set - validate it on fresh data before using it for real decisions.</p>
              <div className="mt-4 grid gap-4 sm:grid-cols-3">
                <div>
                  <label className="label">Threshold: {threshold.toFixed(2)}</label>
                  <input type="range" min={0.05} max={0.95} step={0.01} value={threshold} className="w-full accent-indigo-600"
                    onChange={(e) => setThreshold(+e.target.value)} />
                </div>
                <div><label className="label">False positive cost</label>
                  <input type="number" className="input" min={0} value={fpCost} onChange={(e) => setFpCost(Math.max(0, +e.target.value || 0))} /></div>
                <div><label className="label">False negative cost</label>
                  <input type="number" className="input" min={0} value={fnCost} onChange={(e) => setFnCost(Math.max(0, +e.target.value || 0))} /></div>
              </div>
              {(() => {
                const best = output.results[0];
                if (!best.testProbs) return null;
                const evalAt = (t: number) => {
                  let tp = 0, fp = 0, fn = 0, tn = 0;
                  best.testActual.forEach((a, i) => {
                    const actual = a === best.classes![1] ? 1 : 0;
                    const pred = best.testProbs![i][1] >= t ? 1 : 0;
                    if (actual && pred) tp++; else if (!actual && pred) fp++;
                    else if (actual && !pred) fn++; else tn++;
                  });
                  return { tp, fp, fn, tn, cost: fp * fpCost + fn * fnCost,
                    precision: tp + fp ? tp / (tp + fp) : 0, recall: tp + fn ? tp / (tp + fn) : 0 };
                };
                const cur = evalAt(threshold);
                const candidates = output.thresholdCurve.map((p) => ({ t: p.threshold, ...evalAt(p.threshold) }));
                const optimal = candidates.reduce((a, b) => (b.cost < a.cost ? b : a), candidates[0]);
                return (
                  <div className="mt-4 grid gap-4 sm:grid-cols-4">
                    <div className="kpi"><div className="kpi-label">Precision</div><div className="kpi-value">{pct(cur.precision)}</div><div className="kpi-sub">TP {cur.tp}, FP {cur.fp}</div></div>
                    <div className="kpi"><div className="kpi-label">Recall</div><div className="kpi-value">{pct(cur.recall)}</div><div className="kpi-sub">FN {cur.fn}, TN {cur.tn}</div></div>
                    <div className="kpi"><div className="kpi-label">Total cost</div><div className="kpi-value">{fmt(cur.cost, 0)}</div><div className="kpi-sub">At threshold {threshold.toFixed(2)}</div></div>
                    <div className="kpi"><div className="kpi-label">Cost-optimal threshold</div><div className="kpi-value">{optimal.t.toFixed(2)}</div>
                      <div className="kpi-sub">Cost {fmt(optimal.cost, 0)} on holdout</div>
                      <button className="btn-ghost mt-2 !px-3 !py-1 text-xs" onClick={() => setThreshold(optimal.t)}>Use it</button></div>
                  </div>
                );
              })()}
            </section>
          )}

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Ask about these results</h2>
            <p className="hint mt-1">Local answers come only from computed results. Cohere interpretation is labelled as AI interpretation, grounded in the same numbers.</p>
            <div className="mt-4 flex flex-wrap gap-3">
              <input className="input min-w-64 flex-1" value={question} onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g. Which model is best? What are the important features?"
                onKeyDown={(e) => { if (e.key === 'Enter') answerQuestion(); }} />
              <button className="btn-primary" onClick={answerQuestion}>Answer from results</button>
              <button className="btn-secondary" disabled={!!busy} onClick={() => void explainWithCohere()}>Cohere interpretation</button>
            </div>
            {answer && <div className="chart-caption">{answer}</div>}
            {cohereExplanation && (
              <div className="mt-4 rounded-2xl border border-violet-200 bg-violet-50 px-4 py-3 text-sm leading-relaxed dark:border-violet-900 dark:bg-violet-950/40">
                <strong>AI interpretation (Cohere, grounded in computed metrics):</strong>
                <div className="mt-2 whitespace-pre-wrap">{cohereExplanation}</div>
              </div>
            )}
            <button className="btn-primary mt-6" onClick={() => setStep(5)}>Continue to Predict and Export</button>
          </section>
        </main>
      )}

      {step === 5 && output && selected && table && (
        <main className="mt-6 space-y-6">
          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Prediction explorer - {selected.name}</h2>
            <p className="hint mt-1">Edit feature values and watch the prediction change. The explanation replaces each column with its training baseline and measures the change (occlusion).</p>
            <div className="mt-5 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {output.preprocessor.specs.map((spec) => (
                <div key={spec.column}>
                  <label className="label">{spec.column} ({spec.kind})</label>
                  {spec.kind === 'categorical' && spec.categories.length ? (
                    <select className="input" value={predictInputs[spec.column] ?? spec.mode}
                      onChange={(e) => setPredictInputs({ ...predictInputs, [spec.column]: e.target.value })}>
                      {spec.categories.map((c) => <option key={c} value={c}>{c}</option>)}
                    </select>
                  ) : (
                    <input className="input" value={predictInputs[spec.column] ?? (spec.kind === 'numeric' ? String(spec.median) : spec.mode)}
                      onChange={(e) => setPredictInputs({ ...predictInputs, [spec.column]: e.target.value })} />
                  )}
                </div>
              ))}
            </div>
            {(() => {
              const row: Cell[] = table.columns.map((c) => {
                const spec = output.preprocessor.specs.find((s) => s.column === c);
                if (!spec) return null;
                const raw = predictInputs[c] ?? (spec.kind === 'numeric' ? String(spec.median) : spec.mode);
                return spec.kind === 'numeric' ? (parseNumber(raw) ?? spec.median) : raw;
              });
              const cfg = currentConfig()!;
              const res = predictTable(output.preprocessor, selected.artifact, { columns: table.columns, rows: [row] }, cfg);
              const occ = occlusionExplain(output.preprocessor, selected.artifact, table, row, cfg).slice(0, 10);
              return (
                <div className="mt-6 grid gap-6 lg:grid-cols-2">
                  <div className="kpi">
                    <div className="kpi-label">Predicted {output.target}</div>
                    <div className="kpi-value">{String(res.pred[0])}</div>
                    {res.probs && selected.classes && (
                      <div className="mt-3 space-y-2">
                        {selected.classes.map((c, i) => (
                          <div key={c}>
                            <div className="flex justify-between text-xs font-bold"><span>{c}</span><span>{pct(res.probs![0][i])}</span></div>
                            <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                              <div className="h-full rounded-full" style={{ width: `${res.probs![0][i] * 100}%`, background: PALETTE[i % PALETTE.length] }} />
                            </div>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                  <div>
                    <div className="label">Occlusion explanation (change vs baseline)</div>
                    <div className="space-y-1.5">
                      {occ.map((o) => (
                        <div key={o.feature} className="flex items-center gap-3 text-sm">
                          <span className="w-40 truncate font-semibold" title={o.feature}>{o.feature}</span>
                          <span className={`font-bold ${o.delta >= 0 ? 'text-teal-600' : 'text-rose-600'}`}>{o.delta >= 0 ? '+' : ''}{fmt(o.delta)}</span>
                          <span className="hint">baseline: {o.baselineValue}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              );
            })()}
          </section>

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Batch prediction with drift check</h2>
            <p className="hint mt-1">Upload a new file with the same feature columns. You get predictions, a schema match report, and a drift check (PSI) against the training distribution.</p>
            <div className="mt-4 flex flex-wrap gap-3">
              <button className="btn-primary" onClick={() => batchFileRef.current?.click()}>Upload batch file</button>
              <input ref={batchFileRef} type="file" className="hidden" accept={ACCEPTED_EXTENSIONS.join(',')}
                onChange={(e) => { const f = e.target.files?.[0]; if (f) void handleBatch(f); e.target.value = ''; }} />
              {batch && (
                <button className="btn-secondary" onClick={() => {
                  const cols = [...batch.table.columns, `predicted_${output.target}`, ...(batch.probs && selected.classes ? selected.classes.map((c) => `prob_${c}`) : [])];
                  const rows = batch.table.rows.map((r, i) => [...r, batch.pred[i], ...(batch.probs ? batch.probs[i].map((p) => +p.toFixed(4)) : [])]);
                  download('batch-predictions.csv', tableToCsv({ columns: cols, rows }), 'text/csv');
                }}>Download predictions CSV</button>
              )}
            </div>
            {batch && (
              <div className="mt-5 space-y-4">
                <div className="flex flex-wrap gap-2">
                  <span className="chip">{batch.table.rows.length} rows predicted</span>
                  {batch.schema.missing.length > 0 && <span className="chip !border-rose-300 !bg-rose-50 !text-rose-700">Missing columns: {batch.schema.missing.join(', ')}</span>}
                  {batch.schema.extra.length > 0 && <span className="chip">Extra columns ignored: {batch.schema.extra.join(', ')}</span>}
                  {batch.schema.missing.length === 0 && <span className="chip">Schema matches training data</span>}
                </div>
                <DataTable maxRows={10} table={{
                  columns: [...batch.table.columns.slice(0, 6), `predicted_${output.target}`],
                  rows: batch.table.rows.slice(0, 10).map((r, i) => [...r.slice(0, 6), batch.pred[i]]),
                }} />
                <div>
                  <h3 className="font-extrabold">Drift report (PSI vs training data)</h3>
                  <div className="table-wrap mt-3 max-h-80">
                    <table className="data-table">
                      <thead><tr><th>Feature</th><th className="num">PSI</th><th>Level</th><th>Detail</th></tr></thead>
                      <tbody>
                        {batch.drift.map((d) => (
                          <tr key={d.feature}>
                            <td className="font-bold">{d.feature}</td>
                            <td className="num">{d.psi !== null ? fmt(d.psi) : '-'}</td>
                            <td><span className={`chip ${d.level === 'large shift' ? '!border-rose-300 !bg-rose-50 !text-rose-700' : d.level === 'moderate shift' ? '!border-amber-300 !bg-amber-50 !text-amber-700' : ''}`}>{d.level}</span></td>
                            <td>{d.detail}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <p className="hint mt-2">PSI under 0.1 is stable, 0.1-0.25 is a moderate shift, above 0.25 is a large shift. Large drift means predictions may no longer be trustworthy - consider retraining.</p>
                </div>
              </div>
            )}
          </section>

          <section className="card p-6">
            <h2 className="text-xl font-extrabold">Exports</h2>
            <div className="mt-4 flex flex-wrap gap-3">
              <button className="btn-ghost" onClick={() => download('cleaned-data.csv', tableToCsv(table), 'text/csv')}>Cleaned data CSV</button>
              <button className="btn-ghost" onClick={() => {
                const cols = ['actual', 'predicted', ...(selected.testProbs && selected.classes ? selected.classes.map((c) => `prob_${c}`) : [])];
                const rows = selected.testActual.map((a, i) => [a, selected.testPredicted[i], ...(selected.testProbs ? selected.testProbs[i].map((p) => +p.toFixed(4)) : [])]);
                download('holdout-predictions.csv', tableToCsv({ columns: cols, rows }), 'text/csv');
              }}>Holdout predictions CSV</button>
              <button className="btn-ghost" onClick={() => download('model.json', JSON.stringify({
                model: selected.name, params: selected.params, preprocessor: output.preprocessor,
                artifact: selected.artifact, metrics: selected.metrics, cvScore: selected.cvScore,
              }, null, 2), 'application/json')}>Model JSON</button>
              <button className="btn-ghost" onClick={() => download('model-card.md', modelCardMarkdown({
                fileName, rows: output.nUsed, cols: table.columns.length, target: output.target, task: output.task,
                plan, cleaningLog: cleanResult?.log ?? ['No cleaning applied.'],
                bestModel: output.results[0].name, metrics: output.results[0].metrics,
                cvScore: output.results[0].cvScore,
                leaderboard: output.results.map((r) => ({ model: r.name, cvScore: r.cvScore, metrics: r.metrics })),
                importance: output.results[0].importance, warnings: output.warnings,
                seed, validationScheme: plan?.validationScheme ?? 'stratified',
              }), 'text/markdown')}>Model card (Markdown)</button>
              <button className="btn-ghost" onClick={() => download('insightforge-reproducible.ipynb', notebookJson({
                fileName, rows: output.nUsed, cols: table.columns.length, target: output.target, task: output.task,
                plan, cleaningLog: cleanResult?.log ?? [], bestModel: output.results[0].name,
                metrics: output.results[0].metrics, cvScore: output.results[0].cvScore,
                leaderboard: output.results.map((r) => ({ model: r.name, cvScore: r.cvScore, metrics: r.metrics })),
                importance: output.results[0].importance, warnings: output.warnings,
                seed, validationScheme: plan?.validationScheme ?? 'stratified',
              }), 'application/json')}>Jupyter notebook (.ipynb)</button>
              {plan && <button className="btn-ghost" onClick={() => download('training-plan.md', planToMarkdown(plan), 'text/markdown')}>Training plan</button>}
              {cleanResult && (
                <button className="btn-ghost" onClick={() => download('cleaning-log.md',
                  cleaningLogMarkdown(fileName, versions[0]?.table ?? table, cleanResult), 'text/markdown')}>
                  Cleaning log
                </button>
              )}
            </div>
          </section>

          <section className="card p-6">
            <div className="flex flex-wrap items-center gap-3">
              <h2 className="flex-1 text-xl font-extrabold">Experiment history</h2>
              <button className="btn-ghost" disabled={!experiments.length}
                onClick={() => download('experiments.csv', experimentCsv(experiments), 'text/csv')}>Download history CSV</button>
              <button className="btn-ghost" disabled={!experiments.length}
                onClick={() => { setExperiments([]); localStorage.removeItem('insightforge-experiments'); }}>Clear history</button>
            </div>
            {experiments.length ? (
              <div className="table-wrap mt-4 max-h-80">
                <table className="data-table">
                  <thead><tr><th>Time</th><th>File</th><th>Target</th><th>Best model</th><th>Metric</th><th className="num">CV</th><th className="num">Holdout</th><th>Plan</th></tr></thead>
                  <tbody>
                    {experiments.map((e, i) => (
                      <tr key={i}>
                        <td>{new Date(e.timestamp).toLocaleString()}</td><td>{e.fileName}</td><td>{e.target}</td>
                        <td className="font-bold">{e.bestModel}</td><td>{e.primaryMetric}</td>
                        <td className="num">{e.cvScore !== null ? fmt(e.cvScore) : '-'}</td>
                        <td className="num">{e.testScore !== null ? fmt(e.testScore) : '-'}</td>
                        <td>{e.planSource}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : <p className="hint mt-3">No experiments logged yet in this browser.</p>}
          </section>
        </main>
      )}

      <footer className="mt-10 text-center text-xs text-slate-500 dark:text-slate-400">
        InsightForge AutoML Workbench - strictly data science. Training runs in your browser; Cohere is contacted
        only when you ask for a plan, embeddings, or interpretation with your own key.
      </footer>
    </div>
  );
}
