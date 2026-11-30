import { labelName, pct } from "../lib/format";

export default function ProbabilityBars({ probabilities }: { probabilities: Record<string, number> }) {
  const rows = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <ul className="space-y-2.5">
      {rows.map(([k, p], i) => (
        <li key={k}>
          <div className="mb-1 flex justify-between text-sm"><span className={i === 0 ? "font-semibold" : ""}>{labelName(k)}</span><span className="tabular-nums">{pct(p)}</span></div>
          <div className="h-2 rounded-full bg-canvas" role="meter" aria-label={labelName(k)} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)}>
            <div className={`h-2 rounded-full ${i === 0 ? "bg-signal-500" : "bg-deep-500/50"}`} style={{ width: `${Math.max(p * 100, 0.5)}%` }} />
          </div>
        </li>
      ))}
    </ul>
  );
}
