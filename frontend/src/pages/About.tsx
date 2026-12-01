import { useEffect, useState } from "react";
import { api } from "../api";
import Notice from "../components/Notice";
import type { Performance } from "../types";

export default function About() {
  const [datasets, setDatasets] = useState<Performance["datasets"]>(null);
  useEffect(() => { api.performance().then((p) => setDatasets(p.datasets)).catch(() => setDatasets(null)); }, []);

  return (
    <div className="max-w-3xl space-y-8">
      <div>
        <h1 className="text-3xl font-semibold">About SYNAPSE 2.0</h1>
        <p className="mt-2 leading-relaxed text-slate-600">SYNAPSE 2.0 analyses brain MRI scans in two independent steps: a classifier predicts the tumour type, and a U-Net outlines the tumour region. It is a university project that shows how such a system can be built end to end, from data preparation to a containerised web application.</p>
      </div>
      <Notice tone="warn" title="Academic research prototype">This system is not clinically validated and is not a medical device. Never use it to diagnose, rule out or treat any condition. Talk to a qualified clinician about any medical concern.</Notice>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">How it works</h2>
        <p className="leading-relaxed text-slate-600">An uploaded JPG, PNG, DICOM or NIfTI file is validated, normalised and resized. For a volume, the segmentation model runs on every slice and the slice with the largest predicted tumour is passed to the classifier. Results, images and metadata are saved so they can be reviewed or deleted later.</p>
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">Models</h2>
        <ul className="list-disc space-y-1 pl-5 text-slate-600">
          <li>Classification: a convolutional network (ResNet50, EfficientNet-B0 or DenseNet121, chosen by validation F1) for glioma, meningioma, pituitary tumour and no tumour.</li>
          <li>Segmentation: a 2D U-Net (MONAI) producing a whole-tumour mask from four aligned modalities: FLAIR, T1w, T1gd and T2w.</li>
        </ul>
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">Datasets</h2>
        {datasets && datasets.length > 0 ? (
          <ul className="space-y-2 text-slate-600">
            {datasets.map((d) => <li key={d.name}><a className="font-semibold text-deep-600 hover:underline" href={d.source} target="_blank" rel="noreferrer">{d.name}</a>, {d.task}. License: {d.license}.</li>)}
          </ul>
        ) : <p className="text-slate-600">Dataset details appear here after <code>scripts/inspect_datasets.py</code> has been run.</p>}
      </section>

      <section className="space-y-2">
        <h2 className="text-xl font-semibold">Limitations</h2>
        <ul className="list-disc space-y-1 pl-5 text-slate-600">
          <li>The two models are trained on different public datasets; results on other scanners, sequences or populations are untested.</li>
          <li>Segmentation is slice by slice in 2D, and reported tumour sizes are shares of the brain, not millimetres.</li>
          <li>The classification dataset has no patient identifiers, so patient-level separation between its splits cannot be guaranteed.</li>
          <li>Confidence scores are model outputs, not calibrated probabilities of disease.</li>
        </ul>
      </section>
    </div>
  );
}
