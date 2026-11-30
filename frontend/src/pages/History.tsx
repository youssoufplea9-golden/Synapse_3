import { ChevronLeft, ChevronRight, Search, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api, ApiError } from "../api";
import Notice from "../components/Notice";
import { dateTime, labelName, pct } from "../lib/format";
import type { AnalysisList } from "../types";

const LIMIT = 15;
const LABELS = ["glioma", "meningioma", "pituitary", "notumor"];

export default function History() {
  const [q, setQ] = useState("");
  const [label, setLabel] = useState("");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<AnalysisList | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api.analyses({ limit: LIMIT, offset, q, label }).then((d) => { setData(d); setError(null); }).catch((e: ApiError) => setError(e.message));
  }, [offset, q, label]);
  useEffect(() => { const t = setTimeout(load, 250); return () => clearTimeout(t); }, [load]);

  async function del(id: string) {
    if (!window.confirm("Delete this analysis and its stored images?")) return;
    await api.remove(id);
    load();
  }

  return (
    <div className="space-y-5">
      <h1 className="text-3xl font-semibold">Analysis history</h1>
      <div className="flex flex-wrap gap-3">
        <label className="relative">
          <span className="sr-only">Search by file name</span>
          <Search size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-400" aria-hidden="true" />
          <input value={q} onChange={(e) => { setQ(e.target.value); setOffset(0); }} placeholder="Search by file name" className="rounded-md border border-line bg-white py-2 pl-9 pr-3 text-sm" />
        </label>
        <label>
          <span className="sr-only">Filter by predicted class</span>
          <select value={label} onChange={(e) => { setLabel(e.target.value); setOffset(0); }} className="rounded-md border border-line bg-white px-3 py-2 text-sm">
            <option value="">All classes</option>
            {LABELS.map((l) => <option key={l} value={l}>{labelName(l)}</option>)}
          </select>
        </label>
      </div>

      {error && <Notice tone="error" title="Could not load history">{error}</Notice>}
      <div className="panel overflow-x-auto">
        <table className="w-full min-w-[640px]">
          <thead><tr><th className="th">File</th><th className="th">Analysed</th><th className="th">Prediction</th><th className="th">Tumour region</th><th className="th"><span className="sr-only">Actions</span></th></tr></thead>
          <tbody>
            {data?.items.map((a) => (
              <tr key={a.id} className="hover:bg-canvas/50">
                <td className="td"><Link to={`/analyses/${a.id}`} className="font-semibold text-deep-600 hover:underline">{a.filename}</Link><span className="block text-xs text-slate-500">{a.file_format.toUpperCase()}</span></td>
                <td className="td whitespace-nowrap">{dateTime(a.created_at)}</td>
                <td className="td">{a.label ? <>{labelName(a.label)} <span className="text-slate-500">{a.confidence != null && pct(a.confidence)}</span></> : "-"}</td>
                <td className="td">{a.tumor_detected == null ? "-" : a.tumor_detected ? "Detected" : "Not detected"}</td>
                <td className="td text-right"><button className="btn btn-quiet !p-2" aria-label={`Delete ${a.filename}`} onClick={() => del(a.id)}><Trash2 size={15} /></button></td>
              </tr>
            ))}
            {data && data.items.length === 0 && <tr><td className="td py-10 text-center text-slate-500" colSpan={5}>{q || label ? "No analyses match these filters." : "No analyses yet."}</td></tr>}
          </tbody>
        </table>
      </div>
      {data && data.total > LIMIT && (
        <div className="flex items-center justify-between text-sm">
          <span className="text-slate-500">{offset + 1}-{Math.min(offset + LIMIT, data.total)} of {data.total}</span>
          <div className="flex gap-2">
            <button className="btn btn-quiet" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - LIMIT))}><ChevronLeft size={16} aria-hidden="true" />Previous</button>
            <button className="btn btn-quiet" disabled={offset + LIMIT >= data.total} onClick={() => setOffset(offset + LIMIT)}>Next<ChevronRight size={16} aria-hidden="true" /></button>
          </div>
        </div>
      )}
    </div>
  );
}
