import { ArrowRight, ScanSearch } from "lucide-react";
import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError } from "../api";
import ModelStatus from "../components/ModelStatus";
import Notice from "../components/Notice";
import { dateTime, labelName, pct } from "../lib/format";
import type { AnalysisSummary, ModelInfo, Stats } from "../types";

export default function Dashboard() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [recent, setRecent] = useState<AnalysisSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.stats(), api.models(), api.analyses({ limit: 6 })])
      .then(([s, m, r]) => { setStats(s); setModels(m); setRecent(r.items); })
      .catch((e: ApiError) => setError(e.message));
  }, []);

  const secs = stats?.avg_inference_ms != null ? `${(stats.avg_inference_ms / 1000).toFixed(1)} s` : "-";
  const facts = [
    ["Analyses", stats ? String(stats.total_analyses) : "-"],
    ["Last 7 days", stats ? String(stats.last_7_days) : "-"],
    ["Tumour region found", stats ? String(stats.tumor_detected) : "-"],
    ["Average analysis time", secs],
  ];

  return (
    <div className="space-y-6">
      <section className="rounded-2xl bg-navy-900 px-8 py-9 text-white">
        <h1 className="text-3xl font-semibold md:text-4xl">Brain MRI analysis</h1>
        <p className="mt-2 max-w-xl text-slate-300">Upload a scan to classify the tumour type and outline the tumour region. Every result comes from the trained models, with the evaluation behind them on the performance page.</p>
        <Link to="/analyze" className="btn btn-signal mt-6"><ScanSearch size={18} aria-hidden="true" />New analysis</Link>
      </section>

      {error && <Notice tone="error" title="Could not load the dashboard">{error}</Notice>}
      {models && !models.some((m) => m.available) && (
        <Notice tone="warn" title="No trained models are loaded">Analyses are disabled until model weights exist in <code>models/</code>. See the README for the training steps.</Notice>
      )}

      <section className="panel grid grid-cols-2 divide-line md:grid-cols-4 md:divide-x" aria-label="Summary">
        {facts.map(([k, v]) => (
          <div key={k} className="px-5 py-4">
            <p className="font-display text-2xl font-semibold tabular-nums">{v}</p>
            <p className="text-sm text-slate-500">{k}</p>
          </div>
        ))}
      </section>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.6fr)_minmax(0,1fr)]">
        <section className="panel p-5">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-lg font-semibold">Recent analyses</h2>
            <Link to="/history" className="inline-flex items-center gap-1 text-sm font-semibold text-deep-600 hover:underline">All history<ArrowRight size={14} aria-hidden="true" /></Link>
          </div>
          {recent && recent.length === 0 && <p className="py-6 text-sm text-slate-500">No analyses yet. Upload a scan to get started.</p>}
          <ul className="divide-y divide-line">
            {recent?.map((a) => (
              <li key={a.id}>
                <Link to={`/analyses/${a.id}`} className="flex items-center justify-between gap-4 py-3 hover:bg-canvas/60 -mx-2 px-2 rounded">
                  <span className="min-w-0"><span className="block truncate text-sm font-semibold">{a.filename}</span><span className="text-xs text-slate-500">{dateTime(a.created_at)}</span></span>
                  <span className="shrink-0 text-right text-sm">{a.label ? labelName(a.label) : "Segmentation only"}{a.confidence != null && <span className="block text-xs text-slate-500">{pct(a.confidence)}</span>}</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>

        <div className="space-y-6">
          <section className="panel p-5">
            <h2 className="mb-1 text-lg font-semibold">Models</h2>
            {models ? <ModelStatus models={models} /> : !error && <p className="text-sm text-slate-500">Loading...</p>}
          </section>
          {stats && Object.keys(stats.by_label).length > 0 && (
            <section className="panel p-5">
              <h2 className="mb-3 text-lg font-semibold">Predicted classes</h2>
              <ul className="space-y-2 text-sm">
                {Object.entries(stats.by_label).sort((a, b) => b[1] - a[1]).map(([k, n]) => (
                  <li key={k} className="flex justify-between"><span>{labelName(k)}</span><span className="tabular-nums">{n}</span></li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
