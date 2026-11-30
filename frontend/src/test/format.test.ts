import { bytes, histogram, isAcceptedFile, isBrowserImage, labelName, pct } from "../lib/format";

describe("format helpers", () => {
  it("formats percentages and sizes", () => {
    expect(pct(0.9876)).toBe("98.8%");
    expect(pct(0.5, 0)).toBe("50%");
    expect(bytes(512)).toBe("512 B");
    expect(bytes(5 * 1024 ** 2)).toBe("5.0 MB");
  });
  it("names known and unknown classes", () => {
    expect(labelName("notumor")).toBe("No tumour");
    expect(labelName("cyst")).toBe("Cyst");
  });
  it("accepts the supported MRI formats only", () => {
    for (const n of ["a.jpg", "A.JPEG", "b.png", "c.dcm", "d.nii", "e.nii.gz"]) expect(isAcceptedFile(n)).toBe(true);
    for (const n of ["a.gif", "b.pdf", "c.nii.zip", "noext"]) expect(isAcceptedFile(n)).toBe(false);
    expect(isBrowserImage("x.PNG")).toBe(true);
    expect(isBrowserImage("x.dcm")).toBe(false);
  });
  it("bins values into a histogram", () => {
    const h = histogram([0.05, 0.95, 1.0, 0.55], 10);
    expect(h).toHaveLength(10);
    expect(h[0].count).toBe(1);
    expect(h[9].count).toBe(2);
    expect(h.reduce((s, b) => s + b.count, 0)).toBe(4);
  });
});
