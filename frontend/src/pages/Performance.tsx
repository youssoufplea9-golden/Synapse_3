import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, ApiError } from "../api";
import ConfusionMatrix from "../components/ConfusionMatrix";
import Notice from "../components/Notice";
import { histogram, labelName, pct } from "../lib/format";
import type { Performance as Perf } from "../types";

const C = { cyan: "#12b9d8", blue: "#2a63d4", navy: "#0e2a5c", red: "#d8455a" };
const ROC_COLORS = [C.cyan, C.blue, C.navy, C.red];

function Chart({ title, note, children, height = 260 }: { title: string; note?: string; children: React.ReactElement; height?: number }) {
  return (
    <section className="panel p-5">
      <h3 className="text-base font-semibold">{title}</h3>
      {note && <p className="mb-2 text-xs text-slate-500">{note}</p>}
      <div style={{ height }} className="mt-2"><ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer></div>
    </section>
  );
}

function Empty({ what, cmd }: { what: string; cmd: string }) {
  return <Notice tone="info" title={`No ${what} report yet`}>Measured results appear here once the model is trained and evaluated. Run <code>{cmd}</code>.</Notice>;
}

export default function Performance() {
  const [p, setP] = useState<Perf | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.performance().then(setP).catch((e: ApiError) => setError(e.message)); }, []);
  if (error) return <Notice tone="error" title="Could not load performance data">{error}</Notice>;
  if (!p) return <p className="text-slate-500">Loading...</p>;

  const cm = p.classification?.metrics, sm = p.segmentation?.metrics;
  const perClass = cm ? cm.classes.map((c) => ({ name: labelName(c), Precision: cm.per_class[c].precision, Recall: cm.per_class[c].recall, F1: cm.per_class[c]["f1-score"] })) : [];
  const segBars = sm ? [{ name: "Dice", v: sm.dice }, { name: "IoU", v: sm.iou }, { name: "Sensitivity", v: sm.sensitivity }, { name: "Specificity", v: sm.specificity }] : [];

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-semibold">Model performance</h1>
        <p className="mt-1 max-w-2xl text-slate-500">All numbers below are read from the evaluation reports written by the evaluation scripts on held-out test data.</p>
      </div>

      <section className="space-y-4">
        <h2 className="text-2xl font-semibold">Classification</h2>
        {!cm ? <Empty what="classification evaluation" cmd="python -m ml.evaluation.evaluate_classifier" /> : (
          <>
            <dl className="panel grid grid-cols-2 gap-4 p-5 md:grid-cols-4">
              {[["Accuracy", pct(cm.accuracy)], ["Macro F1", pct(cm.macro["f1-score"])], ["ROC-AUC (macro, one-vs-rest)", cm.roc_auc_macro_ovr.toFixed(3)], ["Test images", String(cm.test_samples)]].map(([k, v]) => (
                <div key={k}><dd className="font-display text-2xl font-semibold tabular-nums">{v}</dd><dt className="text-sm text-slate-500">{k}</dt></div>
              ))}
            </dl>
            <p className="text-sm text-slate-500">Architecture: {cm.model.arch}{cm.model.pretrained_init === false ? " (trained from scratch)" : ""}. {cm.split_note}</p>
            <div className="grid gap-4 lg:grid-cols-2">
              <Chart title="Precision, recall and F1 per class">
                <BarChart data={perClass}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" fontSize={12} /><YAxis domain={[0, 1]} fontSize={12} /><Tooltip formatter={(v: number) => pct(v)} /><Legend />
                  <Bar dataKey="Precision" fill={C.cyan} /><Bar dataKey="Recall" fill={C.blue} /><Bar dataKey="F1" fill={C.navy} /></BarChart>
              </Chart>
              <section className="panel p-5"><h3 className="mb-3 text-base font-semibold">Confusion matrix</h3><ConfusionMatrix classes={cm.classes} matrix={cm.confusion_matrix} /></section>
              <Chart title="ROC curves (one-vs-rest)">
                <LineChart><CartesianGrid strokeDasharray="3 3" /><XAxis type="number" dataKey="fpr" domain={[0, 1]} fontSize={12} label={{ value: "False positive rate", position: "insideBottom", offset: -2, fontSize: 12 }} />
                  <YAxis type="number" domain={[0, 1]} fontSize={12} /><Tooltip formatter={(v: number) => v.toFixed(3)} /><Legend />
                  {cm.classes.map((c, i) => <Line key={c} name={`${labelName(c)} (AUC ${cm.roc[c].auc.toFixed(3)})`} data={cm.roc[c].fpr.map((f, k) => ({ fpr: f, tpr: cm.roc[c].tpr[k] }))} dataKey="tpr" stroke={ROC_COLORS[i % 4]} dot={false} strokeWidth={2} />)}</LineChart>
              </Chart>
              {p.classification?.history && (
                <Chart title="Training curves" note="Validation split, per epoch">
                  <LineChart data={p.classification.history}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="epoch" fontSize={12} /><YAxis fontSize={12} /><Tooltip /><Legend />
                    <Line dataKey="train_loss" stroke={C.navy} dot={false} /><Line dataKey="val_loss" stroke={C.red} dot={false} /><Line dataKey="val_f1" stroke={C.cyan} dot={false} /></LineChart>
                </Chart>
              )}
            </div>
            {p.classification?.architectures && p.classification.architectures.length > 1 && (
              <section className="panel overflow-x-auto p-5">
                <h3 className="mb-2 text-base font-semibold">Architecture comparison (validation macro F1)</h3>
                <table className="w-full"><thead><tr><th className="th">Architecture</th><th className="th">Val macro F1</th><th className="th">Epochs</th><th className="th">Batch size</th><th className="th">Pretrained init</th></tr></thead>
                  <tbody>{p.classification.architectures.map((a) => <tr key={a.arch}><td className="td">{a.arch}</td><td className="td tabular-nums">{pct(a.best_val_macro_f1)}</td><td className="td">{a.epochs_run}</td><td className="td">{a.batch_size}</td><td className="td">{a.pretrained_init ? "Yes" : "No"}</td></tr>)}</tbody></table>
              </section>
            )}
          </>
        )}
      </section>

      <section className="space-y-4">
        <h2 className="text-2xl font-semibold">Segmentation</h2>
        {!sm ? <Empty what="segmentation evaluation" cmd="python -m ml.evaluation.evaluate_segmentation" /> : (
          <>
            <p className="text-sm text-slate-500">
              Checkpoint epoch {sm.model.epoch ?? "-"}; modality {sm.model.modality ?? "-"}
              {sm.model.in_channels != null && `, ${sm.model.in_channels} input channels`}
              {sm.model.modalities?.length ? ` (${sm.model.modalities.join(", ")})` : ""}
              {sm.model.threshold != null && `; threshold ${sm.model.threshold}`}
              {sm.model.min_3d_voxels != null && `; minimum 3D component ${sm.model.min_3d_voxels} voxels`}.
              {" "}{sm.test_patients} test patients, {sm.test_slices} slices. Global Dice {sm.dice.toFixed(4)}.
              Per-patient Dice: mean {sm.per_patient_dice.mean.toFixed(3)}, median {sm.per_patient_dice.median.toFixed(3)},
              standard deviation {sm.per_patient_dice.std.toFixed(3)}. {sm.note}
            </p>
            <div className="grid gap-4 lg:grid-cols-2">
              <Chart title="Pooled test metrics"><BarChart data={segBars}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="name" fontSize={12} /><YAxis domain={[0, 1]} fontSize={12} /><Tooltip formatter={(v: number) => v.toFixed(3)} /><Bar dataKey="v" name="Score" fill={C.cyan} /></BarChart></Chart>
              <Chart title="Per-patient Dice distribution" note="Number of test patients per Dice range"><BarChart data={histogram(sm.per_patient_dice.values)}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="range" fontSize={11} /><YAxis allowDecimals={false} fontSize={12} /><Tooltip /><Bar dataKey="count" name="Patients" fill={C.blue} /></BarChart></Chart>
              {p.segmentation?.history && (
                <Chart title="Training curves" note="Validation split, per epoch">
                  <LineChart data={p.segmentation.history}><CartesianGrid strokeDasharray="3 3" /><XAxis dataKey="epoch" fontSize={12} /><YAxis fontSize={12} /><Tooltip /><Legend />
                    <Line dataKey="train_loss" stroke={C.navy} dot={false} /><Line dataKey="val_loss" stroke={C.red} dot={false} /><Line dataKey="val_dice" stroke={C.cyan} dot={false} /></LineChart>
                </Chart>
              )}
            </div>
          </>
        )}
      </section>
    </div>
  );
}
