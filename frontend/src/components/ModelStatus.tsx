import { CheckCircle2, CircleOff } from "lucide-react";
import type { ModelInfo } from "../types";

const TITLES: Record<string, string> = { classification: "Tumour classification", segmentation: "Tumour segmentation" };

export default function ModelStatus({ models }: { models: ModelInfo[] }) {
  return (
    <ul className="divide-y divide-line">
      {models.map((m) => (
        <li key={m.task} className="flex gap-3 py-3">
          {m.available ? <CheckCircle2 size={18} className="mt-0.5 text-signal-500" aria-label="Loaded" /> : <CircleOff size={18} className="mt-0.5 text-danger" aria-label="Not loaded" />}
          <div className="min-w-0">
            <p className="text-sm font-semibold">{TITLES[m.task] ?? m.task}</p>
            {m.available ? (
              <>
                <p className="text-sm text-slate-500">{m.name} on {m.device}</p>
                {m.task === "segmentation" && m.meta && (
                  <p className="text-xs text-slate-500">
                    {m.meta.modality && <>Modality: {m.meta.modality}</>}
                    {m.meta.modalities?.length ? ` (${m.meta.modalities.join(", ")})` : ""}
                    {m.meta.config?.in_channels != null && ` · ${m.meta.config.in_channels} input channels`}
                  </p>
                )}
              </>
            ) : (
              <p className="text-sm text-slate-500">{m.error ?? "Not loaded."}</p>
            )}
          </div>
        </li>
      ))}
    </ul>
  );
}
