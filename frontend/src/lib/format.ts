export const pct = (n: number, digits = 1) => `${(n * 100).toFixed(digits)}%`;

export function bytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

export const dateTime = (iso: string) =>
  new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short" }).format(new Date(iso));

const NAMES: Record<string, string> = {
  glioma: "Glioma",
  meningioma: "Meningioma",
  pituitary: "Pituitary tumour",
  notumor: "No tumour",
};
export const labelName = (l: string) => NAMES[l] ?? l.charAt(0).toUpperCase() + l.slice(1);

export const ACCEPTED_EXT = [".jpg", ".jpeg", ".png", ".dcm", ".dicom", ".nii", ".nii.gz"];
export function isAcceptedFile(name: string): boolean {
  const n = name.toLowerCase();
  return ACCEPTED_EXT.some((e) => n.endsWith(e));
}
export const isBrowserImage = (name: string) => /\.(jpe?g|png)$/i.test(name);

export function histogram(values: number[], bins = 10) {
  const out = Array.from({ length: bins }, (_, i) => ({
    range: `${(i / bins).toFixed(1)}-${((i + 1) / bins).toFixed(1)}`,
    count: 0,
  }));
  for (const v of values) out[Math.min(bins - 1, Math.max(0, Math.floor(v * bins)))].count += 1;
  return out;
}
