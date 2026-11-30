import { labelName } from "../lib/format";

export default function ConfusionMatrix({ classes, matrix }: { classes: string[]; matrix: number[][] }) {
  return (
    <div className="overflow-x-auto">
      <table className="text-sm" aria-label="Confusion matrix">
        <thead>
          <tr><th className="th" scope="col">True / predicted</th>{classes.map((c) => <th key={c} className="th text-center" scope="col">{labelName(c)}</th>)}</tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const total = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={classes[i]}>
                <th scope="row" className="td text-left font-semibold">{labelName(classes[i])}</th>
                {row.map((v, j) => {
                  const f = v / total;
                  return (
                    <td key={j} title={`${(f * 100).toFixed(1)}% of ${labelName(classes[i])}`}
                      className="td text-center tabular-nums" style={{ background: `rgba(29,79,176,${0.05 + 0.85 * f})`, color: f > 0.45 ? "#fff" : "#0b1b33" }}>
                      {v}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
