import type { AnalysisDetail, AnalysisList, ModelInfo, Performance, Stats } from "./types";

const BASE: string = import.meta.env.VITE_API_BASE ?? "";

export class ApiError extends Error {
  constructor(public status: number, public code: string, message: string, public detail?: unknown) {
    super(message);
  }
}

function toError(status: number, body: unknown): ApiError {
  const d = (body as { detail?: unknown } | null)?.detail;
  if (d && typeof d === "object" && !Array.isArray(d) && "message" in d) {
    const o = d as { code?: string; message: string };
    return new ApiError(status, o.code ?? "error", o.message, d);
  }
  if (typeof d === "string") return new ApiError(status, "error", d);
  if (Array.isArray(d)) return new ApiError(status, "validation_error", "The request was not valid.", d);
  return new ApiError(status, "error", `Request failed (${status}).`);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(BASE + path, init);
  } catch {
    throw new ApiError(0, "network", "Cannot reach the SYNAPSE API. Check that the backend is running.");
  }
  if (!res.ok) throw toError(res.status, await res.json().catch(() => null));
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

export const url = (path: string) => BASE + path;

export const api = {
  models: () => request<ModelInfo[]>("/api/v1/models"),
  stats: () => request<Stats>("/api/v1/stats"),
  performance: () => request<Performance>("/api/v1/models/performance"),
  analyses: (p: { limit?: number; offset?: number; q?: string; label?: string } = {}) => {
    const s = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => v !== undefined && v !== "" && s.set(k, String(v)));
    return request<AnalysisList>(`/api/v1/analyses?${s}`);
  },
  analysis: (id: string) => request<AnalysisDetail>(`/api/v1/analyses/${id}`),
  remove: (id: string) => request<void>(`/api/v1/analyses/${id}`, { method: "DELETE" }),
};

/** Upload with progress (fetch cannot report upload progress). */
export function analyzeFile(file: File, onUpload: (fraction: number) => void, signal?: AbortSignal): Promise<AnalysisDetail> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", BASE + "/api/v1/analyze");
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => e.lengthComputable && onUpload(e.loaded / e.total);
    xhr.onload = () =>
      xhr.status >= 200 && xhr.status < 300 ? resolve(xhr.response as AnalysisDetail) : reject(toError(xhr.status, xhr.response));
    xhr.onerror = () => reject(new ApiError(0, "network", "Cannot reach the SYNAPSE API. Check that the backend is running."));
    signal?.addEventListener("abort", () => {
      xhr.abort();
      reject(new ApiError(0, "aborted", "Analysis cancelled."));
    });
    const form = new FormData();
    form.append("file", file);
    xhr.send(form);
  });
}
