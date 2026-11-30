import { UploadCloud } from "lucide-react";
import { useRef, useState } from "react";
import { ACCEPTED_EXT, isAcceptedFile } from "../lib/format";

export default function Dropzone({ onFile, disabled = false }: { onFile: (f: File) => void; disabled?: boolean }) {
  const [over, setOver] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  const pick = (f?: File | null) => {
    if (!f) return;
    if (!isAcceptedFile(f.name)) {
      setError(`"${f.name}" is not supported. Use JPG, PNG, DICOM (.dcm) or NIfTI (.nii, .nii.gz).`);
      return;
    }
    setError(null);
    onFile(f);
  };

  return (
    <div>
      <div
        role="button"
        tabIndex={disabled ? -1 : 0}
        aria-label="Upload an MRI scan"
        aria-disabled={disabled}
        onClick={() => !disabled && input.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !disabled) {
            e.preventDefault();
            input.current?.click();
          }
        }}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) pick(e.dataTransfer.files?.[0]); }}
        className={`flex cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-16 text-center transition-colors ${
          over ? "border-signal-500 bg-signal-400/10" : "border-line bg-white hover:border-deep-500"
        } ${disabled ? "opacity-50 cursor-not-allowed" : ""}`}
      >
        <UploadCloud size={36} className="text-deep-600" aria-hidden="true" />
        <p className="font-display text-xl font-semibold">Drop an MRI scan here, or choose a file</p>
        <p className="text-sm text-slate-500">JPG, PNG, DICOM or NIfTI</p>
        <input
          ref={input}
          type="file"
          className="hidden"
          data-testid="file-input"
          accept={ACCEPTED_EXT.join(",")}
          onChange={(e) => { pick(e.target.files?.[0]); e.target.value = ""; }}
        />
      </div>
      {error && <p role="alert" className="mt-3 text-sm text-danger">{error}</p>}
    </div>
  );
}
