export interface Classification {
  label: string;
  confidence: number;
  probabilities: Record<string, number>;
}
export interface Segmentation {
  tumor_detected: boolean;
  peak_slice_index: number;
  num_slices: number;
  tumor_slices: number;
  peak_area_px: number;
  peak_area_fraction_of_brain_slice: number;
  tumor_fraction_of_brain_volume: number;
  model_resolution: number;
  modality_trained_on?: string | null;
  modalities?: string[] | null;
  in_channels?: number | null;
  model_name?: string | null;
  label?: string | null;
}
export interface AnalysisSummary {
  id: string;
  created_at: string;
  filename: string;
  file_format: string;
  status: string;
  label: string | null;
  confidence: number | null;
  tumor_detected: boolean | null;
}
export interface AnalysisDetail {
  id: string;
  created_at: string;
  expires_at: string | null;
  filename: string;
  file_format: string;
  file_size: number;
  status: string;
  classification: Classification | null;
  segmentation: Segmentation | null;
  warnings: string[];
  models_used: string[];
  slice_index: number | null;
  inference_ms: number | null;
  error: string | null;
  images: Record<string, string>;
  report_url: string;
}
export interface AnalysisList {
  items: AnalysisSummary[];
  total: number;
  limit: number;
  offset: number;
}
export interface ModelInfo {
  task: string;
  available: boolean;
  name: string | null;
  path?: string | null;
  sha256?: string | null;
  device?: string | null;
  meta?: ModelMetadata | null;
  error?: string | null;
}
export interface ModelMetadata {
  modality?: string | null;
  modalities?: string[] | null;
  config?: { in_channels?: number | null } | null;
  epoch?: number | null;
  threshold?: number | null;
  min_3d_voxels?: number | null;
  [key: string]: unknown;
}
export interface Stats {
  total_analyses: number;
  last_7_days: number;
  tumor_detected: number;
  avg_inference_ms: number | null;
  by_label: Record<string, number>;
  models_available: Record<string, boolean>;
}
export interface ClassMetrics {
  model: { arch: string; epoch: number | null; pretrained_init: boolean | null };
  test_samples: number;
  classes: string[];
  accuracy: number;
  macro: { precision: number; recall: number; "f1-score": number };
  roc_auc_macro_ovr: number;
  per_class: Record<string, { precision: number; recall: number; "f1-score": number; support: number }>;
  confusion_matrix: number[][];
  roc: Record<string, { fpr: number[]; tpr: number[]; auc: number }>;
  split_note: string;
}
export interface SegMetrics {
  model: {
    epoch: number | null;
    modality: string | null;
    modalities?: string[] | null;
    in_channels?: number | null;
    threshold?: number | null;
    min_3d_voxels?: number | null;
    label: string | null;
  };
  evaluation_mode?: string;
  test_patients: number;
  test_slices: number;
  dice: number;
  iou: number;
  sensitivity: number;
  specificity: number;
  per_patient_dice: { mean: number; std: number; median: number; values: number[] };
  note: string;
}
export interface Performance {
  classification: {
    metrics: ClassMetrics;
    history: Record<string, number>[] | null;
    architectures: { arch: string; best_val_macro_f1: number; epochs_run: number; batch_size: number; pretrained_init: boolean; seconds: number }[] | null;
  } | null;
  segmentation: { metrics: SegMetrics; history: Record<string, number>[] | null } | null;
  datasets: { name: string; source: string; license: string; task: string; num_samples?: number }[] | null;
}
