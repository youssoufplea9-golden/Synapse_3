export default function ConfidenceGauge({ value, size = 112 }: { value: number; size?: number }) {
  const v = Math.max(0, Math.min(1, value));
  const r = 44, c = 2 * Math.PI * r;
  const color = v >= 0.8 ? "#12b9d8" : v >= 0.6 ? "#2a63d4" : "#d8455a";
  return (
    <svg width={size} height={size} viewBox="0 0 100 100" role="img" aria-label={`Confidence ${(v * 100).toFixed(1)} percent`}>
      <circle cx="50" cy="50" r={r} fill="none" stroke="#e3ebf6" strokeWidth="9" />
      <circle cx="50" cy="50" r={r} fill="none" stroke={color} strokeWidth="9" strokeLinecap="round"
        strokeDasharray={`${c * v} ${c}`} transform="rotate(-90 50 50)" style={{ transition: "stroke-dasharray .6s ease" }} />
      <text x="50" y="55" textAnchor="middle" fontSize="19" fontWeight="600" fill="#0b1b33" fontFamily="inherit">{(v * 100).toFixed(1)}%</text>
    </svg>
  );
}
