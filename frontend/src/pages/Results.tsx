import { ArrowLeft, Download, Trash2 } from "lucide-react";
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ApiError, url } from "../api";
import ConfidenceGauge from "../components/ConfidenceGauge";
import Notice from "../components/Notice";
import ProbabilityBars from "../components/ProbabilityBars";
import Viewer from "../components/Viewer";
import { bytes, dateTime, labelName, pct } from "../lib/format";
import type { AnalysisDetail } from "../types";

export default function Results() {
  const { id = "" } = useParams();
  const nav = useNavigate();
  const [a, setA] = useState<AnalysisDetail | null>(null);
  const [error, setError] = useState<ApiError | null>(null);

  useEffect(() => { api.analysis(id).then(setA).catch(setError); }, [id]);

  async function del() {
    if (!window.confirm("Delete this analysis and its stored images?")) return;
    await api.remove(id);
    nav("/history");
  }

  if (error) return (
    <div className="space-y-4">
      <Notice tone="error" title={error.status === 404 ? "Analysis not found" : "Could not load the analysis"}>{error.message}</Notice>
      <Link to="/history" className="btn btn-quiet">Back to history</Link>
    </div>
  );
  if (!a) return <p className="text-slate-500">Loading...</p>;

  const c = a.classification, s = a.segmentation;
  const noTumourScore = c?.probabilities.notumor;
  const tumourScore = c
    ? Object.entries(c.probabilities)
        .filter(([label]) => label !== "notumor")
        .reduce((sum, [, score]) => sum + score, 0)
    : null;
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <Link to="/history" className="inline-flex items-center gap-1 text-sm text-deep-600 hover:underline"><ArrowLeft size={14} aria-hidden="true" />History</Link>
          <h1 className="truncate text-3xl font-semibold">Analysis results</h1>
          <p className="text-sm text-slate-500">{a.filename}, analysed {dateTime(a.created_at)}</p>
        </div>
        <div className="flex gap-2">
          <a className="btn btn-primary" href={url(a.report_url)} download><Download size={16} aria-hidden="true" />Download report</a>
          <button className="btn btn-quiet" onClick={del}><Trash2 size={16} aria-hidden="true" />Delete</button>
        </div>
      </div>

      {a.warnings.length > 0 && <Notice tone="warn" title="Read before relying on this result"><ul className="list-disc pl-4">{a.warnings.map((w) => <li key={w}>{w}</li>)}</ul></Notice>}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
        {a.images.preview ? (
          <Viewer previewUrl={url(a.images.preview)} overlayUrl={a.images.overlay ? url(a.images.overlay) : undefined}
            tumorDetected={s?.tumor_detected} alt={`Axial MRI slice${a.slice_index != null ? ` ${a.slice_index + 1}` : ""} of ${a.filename}`} />
        ) : <Notice tone="warn">No image is stored for this analysis.</Notice>}

        <div className="space-y-6">
          <section className="panel p-5">
            <h2 className="mb-3 text-lg font-semibold">Classification</h2>
            {c ? (
              <div className="flex flex-col gap-5 sm:flex-row sm:items-center">
                <ConfidenceGauge value={c.confidence} />
                <div className="min-w-0 flex-1">
                  <p className="font-display text-2xl font-semibold">{labelName(c.label)}</p>
                  <p className="mb-4 text-sm text-slate-500">Model confidence {pct(c.confidence)}</p>
                  {tumourScore !== null && noTumourScore !== undefined && (
                    <div className="mb-4 rounded-lg bg-canvas p-3">
                      <p className="mb-2 text-sm font-semibold">Tumour vs no-tumour model score</p>
                      <dl className="grid grid-cols-2 gap-2 text-sm">
                        <div><dt className="text-slate-500">Tumour classes</dt><dd className="font-semibold tabular-nums">{pct(tumourScore)}</dd></div>
                        <div><dt className="text-slate-500">No-tumour class</dt><dd className="font-semibold tabular-nums">{pct(noTumourScore)}</dd></div>
                      </dl>
                      <p className="mt-2 text-xs text-slate-500">Uncalibrated classifier scores, not diagnostic probabilities.</p>
                    </div>
                  )}
                  <ProbabilityBars probabilities={c.probabilities} />
                </div>
              </div>
            ) : <p className="text-sm text-slate-500">Tumour likelihood is unavailable because the classification model was not loaded.</p>}
          </section>

          <section className="panel p-5">
            <h2 className="mb-3 text-lg font-semibold">Segmentation</h2>
            {s ? (
              <dl className="grid grid-cols-2 gap-y-3 text-sm">
                <dt className="text-slate-500">Tumour region</dt><dd className="font-semibold">{s.tumor_detected ? "Detected" : "Not detected"}</dd>
                <dt className="text-slate-500">Slices with tumour</dt><dd className="tabular-nums">{s.tumor_slices} of {s.num_slices}</dd>
                <dt className="text-slate-500">Share of brain on shown slice</dt><dd className="tabular-nums">{pct(s.peak_area_fraction_of_brain_slice, 2)}</dd>
                <dt className="text-slate-500">Share of brain volume</dt><dd className="tabular-nums">{pct(s.tumor_fraction_of_brain_volume, 2)}</dd>
                <dt className="text-slate-500">Model</dt><dd>{s.model_name ?? "Segmentation U-Net"}</dd>
                <dt className="text-slate-500">Trained on</dt>
                <dd>
                  {s.modality_trained_on ?? "-"}
                  {s.modalities?.length ? ` (${s.modalities.join(", ")})` : ""}
                  {s.label ? `, ${s.label}` : ""}
                </dd>
                {s.in_channels != null && (
                  <><dt className="text-slate-500">Input channels</dt><dd>{s.in_channels}</dd></>
                )}
              </dl>
            ) : <p className="text-sm text-slate-500">The segmentation model was not loaded for this analysis.</p>}
          </section>

          <section className="panel p-5">
            <h2 className="mb-3 text-lg font-semibold">Details</h2>
            <dl className="grid grid-cols-2 gap-y-2 text-sm">
              <dt className="text-slate-500">Format</dt><dd>{a.file_format.toUpperCase()}, {bytes(a.file_size)}</dd>
              <dt className="text-slate-500">Analysis time</dt><dd className="tabular-nums">{a.inference_ms != null ? `${(a.inference_ms / 1000).toFixed(2)} s` : "-"}</dd>
              <dt className="text-slate-500">Models used</dt><dd>{a.models_used.join(", ") || "-"}</dd>
              <dt className="text-slate-500">Stored until</dt><dd>{a.expires_at ? dateTime(a.expires_at) : "Until deleted"}</dd>
            </dl>
          </section>
        </div>
      </div>
      <p className="text-xs text-slate-500">Research prototype output. Not clinically validated; do not use for diagnosis or treatment decisions.</p>
    </div>
  );
}
