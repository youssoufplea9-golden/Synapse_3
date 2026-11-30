import { useState } from "react";

interface Props { previewUrl: string; overlayUrl?: string; tumorDetected?: boolean | null; alt: string }

export default function Viewer({ previewUrl, overlayUrl, tumorDetected, alt }: Props) {
  const [opacity, setOpacity] = useState(1);
  return (
    <figure className="rounded-2xl bg-navy-950 p-4 text-slate-200">
      <div className="relative mx-auto w-full max-w-[520px] overflow-hidden rounded-lg bg-black">
        <img src={previewUrl} alt={alt} className="block w-full" />
        {overlayUrl && <img src={overlayUrl} alt="" aria-hidden="true" className="absolute inset-0 w-full" style={{ opacity }} />}
      </div>
      {overlayUrl && (
        <div className="mx-auto mt-4 max-w-[520px]">
          <label className="flex items-center gap-3 text-sm">
            <span className="w-32 shrink-0">Segmentation overlay</span>
            <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))}
              className="w-full accent-[#2fd6f2]" aria-valuetext={`${Math.round(opacity * 100)} percent`} />
            <span className="w-10 text-right tabular-nums">{Math.round(opacity * 100)}%</span>
          </label>
          <figcaption className="mt-3 flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-slate-400">
            {tumorDetected === false ? (
              <span>No tumour region predicted on this slice.</span>
            ) : (
              <>
                <span className="inline-flex items-center gap-1.5"><i className="inline-block h-2.5 w-2.5 rounded-sm bg-[#ff4646]" />Predicted tumour region</span>
                <span className="inline-flex items-center gap-1.5"><i className="inline-block h-0.5 w-4 bg-signal-400" />Region contour</span>
              </>
            )}
          </figcaption>
        </div>
      )}
    </figure>
  );
}
