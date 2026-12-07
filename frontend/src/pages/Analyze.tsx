import { FileImage, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { analyzeFile, api, ApiError } from "../api";
import Dropzone from "../components/Dropzone";
import Notice from "../components/Notice";
import { bytes, isBrowserImage } from "../lib/format";
import type { ModelInfo } from "../types";

type Phase = "idle" | "uploading" | "analyzing" | "error";

function getAnalysisId(error: ApiError | null): string | null {
  if (!error || error.code !== "inference_failed" || typeof error.detail !== "object" || error.detail === null) {
    return null;
  }
  const id = "analysis_id" in error.detail ? error.detail.analysis_id : null;
  return typeof id === "string" ? id : null;
}

export default function Analyze() {
  const nav = useNavigate();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [phase, setPhase] = useState<Phase>("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<ApiError | null>(null);
  const [models, setModels] = useState<ModelInfo[] | null>(null);
  const [backendError, setBackendError] = useState<ApiError | null>(null);
  const [checkingBackend, setCheckingBackend] = useState(true);
  const ctl = useRef<AbortController | null>(null);

  const checkBackend = useCallback(async () => {
    setCheckingBackend(true);
    try {
      setModels(await api.models());
      setBackendError(null);
    } catch (e) {
      setModels(null);
      setBackendError(e instanceof ApiError ? e : new ApiError(0, "network", "The API request failed."));
    } finally {
      setCheckingBackend(false);
    }
  }, []);

  useEffect(() => { void checkBackend(); }, [checkBackend]);
  useEffect(() => {
    if (file && isBrowserImage(file.name)) {
      const u = URL.createObjectURL(file);
      setPreview(u);
      return () => URL.revokeObjectURL(u);
    }
    setPreview(null);
  }, [file]);

  const busy = phase === "uploading" || phase === "analyzing";
  const noModels = models !== null && !models.some((m) => m.available);
  const failedAnalysisId = getAnalysisId(error);

  async function run() {
    if (!file) return;
    setError(null); setProgress(0); setPhase("uploading");
    ctl.current = new AbortController();
    try {
      const res = await analyzeFile(file, (f) => { setProgress(f); if (f >= 1) setPhase("analyzing"); }, ctl.current.signal);
      nav(`/analyses/${res.id}`);
    } catch (e) {
      if (e instanceof ApiError && e.code === "aborted") { setPhase("idle"); return; }
      setError(e instanceof ApiError ? e : new ApiError(0, "error", "Unexpected error."));
      setPhase("error");
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-3xl font-semibold">MRI analysis</h1>
      {backendError && (
        <Notice tone="error" title="SYNAPSE API cannot be reached">
          <p>{backendError.message}</p>
          <p className="mt-2">The frontend does not start the API. For local development, start the backend from the repository root with <code>python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload</code>, or start the full Docker Compose stack as described in the README.</p>
          <button className="btn btn-quiet mt-3" onClick={() => void checkBackend()} disabled={checkingBackend}>
            {checkingBackend ? "Checking connection..." : "Retry connection"}
          </button>
        </Notice>
      )}
      {noModels && (
        <Notice tone="warn" title="No trained models are loaded">
          This GitHub clone does not include model checkpoint files. Provide at least one trained checkpoint at <code>models/classification/model.pt</code> or <code>models/segmentation/model.pt</code> before scans can be analysed. See the README for model setup.
        </Notice>
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,1.5fr)_minmax(0,1fr)]">
        <section>
          {!file ? (
            <Dropzone onFile={(f) => { setFile(f); setPhase("idle"); setError(null); }} />
          ) : (
            <div className="panel p-5">
              <div className="flex items-start gap-4">
                <div className="relative h-40 w-40 shrink-0 overflow-hidden rounded-lg bg-navy-950">
                  {preview ? <img src={preview} alt="Selected scan preview" className="h-full w-full object-contain" /> : <FileImage className="m-auto mt-14 text-slate-400" size={40} aria-hidden="true" />}
                  {phase === "analyzing" && <div className="pointer-events-none absolute inset-x-0 top-0 h-3 bg-gradient-to-b from-signal-400/70 to-transparent motion-safe:animate-scan" aria-hidden="true" />}
                </div>
                <div className="min-w-0 flex-1">
                  <p className="truncate font-semibold">{file.name}</p>
                  <p className="text-sm text-slate-500">{bytes(file.size)}</p>
                  {!preview && <p className="mt-2 text-sm text-slate-500">Preview is not available for this format. The analysed slice is shown in the results.</p>}
                </div>
                {!busy && <button className="btn btn-quiet !p-2" aria-label="Remove file" onClick={() => { setFile(null); setPhase("idle"); setError(null); }}><X size={16} /></button>}
              </div>

              {busy && (
                <div className="mt-5" role="status" aria-live="polite">
                  <div className="mb-1.5 flex justify-between text-sm"><span>{phase === "uploading" ? "Uploading" : "Running the models"}</span>{phase === "uploading" && <span className="tabular-nums">{Math.round(progress * 100)}%</span>}</div>
                  <div className="h-2 overflow-hidden rounded-full bg-canvas">
                    <div className={`h-2 rounded-full bg-signal-500 ${phase === "analyzing" ? "w-full motion-safe:animate-pulse" : ""}`} style={phase === "uploading" ? { width: `${progress * 100}%`, transition: "width .2s" } : undefined} />
                  </div>
                </div>
              )}
              {error && (
                <div className="mt-5">
                  <Notice tone="error" title="Analysis failed">
                    <p>{error.message}</p>
                    {error.status >= 500 && (
                      <p className="mt-2">
                        Check the backend terminal for the server error{failedAnalysisId ? ` (analysis ${failedAnalysisId})` : ""}.
                      </p>
                    )}
                  </Notice>
                </div>
              )}

              <div className="mt-5 flex gap-3">
                {busy ? (
                  <button className="btn btn-quiet" onClick={() => ctl.current?.abort()}>Cancel</button>
                ) : (
                  <button className="btn btn-primary" onClick={run} disabled={checkingBackend || backendError !== null || noModels}>Analyze scan</button>
                )}
              </div>
            </div>
          )}
        </section>

        <aside className="panel space-y-3 p-5 text-sm leading-relaxed">
          <h2 className="text-lg font-semibold">Before you upload</h2>
          <p>Accepted: JPG, PNG, DICOM (single .dcm file) and NIfTI (.nii, .nii.gz).</p>
          <p>For a 3D volume, every slice is segmented and the slice with the largest predicted tumour is classified and shown.</p>
          <p>The segmentation model expects four aligned MRI sequences: FLAIR, T1w, T1gd and T2w. Single-channel files use a fallback and may be unreliable. The classifier was trained on 2D images from a public Kaggle dataset; other sequences and photographs of films are not validated.</p>
          <p>Uploaded files are stored on the server and deleted automatically after the retention period, or immediately when you delete the analysis.</p>
        </aside>
      </div>
    </div>
  );
}
