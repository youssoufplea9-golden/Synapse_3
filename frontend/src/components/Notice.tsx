import { AlertTriangle, Info, XCircle } from "lucide-react";
import type { ReactNode } from "react";

const TONES = {
  info: { cls: "border-deep-500/30 bg-deep-500/5 text-ink", Icon: Info },
  warn: { cls: "border-amber-400/50 bg-amber-50 text-ink", Icon: AlertTriangle },
  error: { cls: "border-danger/40 bg-danger/5 text-ink", Icon: XCircle },
};

export default function Notice({ tone = "info", title, children }: { tone?: keyof typeof TONES; title?: string; children?: ReactNode }) {
  const { cls, Icon } = TONES[tone];
  return (
    <div role={tone === "error" ? "alert" : "status"} className={`flex gap-3 rounded-lg border px-4 py-3 text-sm ${cls}`}>
      <Icon size={18} className="mt-0.5 shrink-0" aria-hidden="true" />
      <div>{title && <p className="font-semibold">{title}</p>}<div className="leading-relaxed">{children}</div></div>
    </div>
  );
}
