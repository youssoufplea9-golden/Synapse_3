import { render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { api } from "../api";
import Results from "../pages/Results";
import type { AnalysisDetail } from "../types";

vi.mock("../api", () => ({
  api: { analysis: vi.fn(), remove: vi.fn() },
  url: (path: string) => path,
}));

describe("analysis result metadata", () => {
  it("renders the v3 multimodal model name and input modalities", async () => {
    const analysis: AnalysisDetail = {
      id: "analysis-1",
      created_at: "2026-01-01T00:00:00Z",
      expires_at: null,
      filename: "scan.nii.gz",
      file_format: "nifti",
      file_size: 100,
      status: "completed",
      classification: {
        label: "glioma",
        confidence: 0.5,
        probabilities: { glioma: 0.5, meningioma: 0.1, pituitary: 0.15, notumor: 0.25 },
      },
      segmentation: {
        tumor_detected: true,
        peak_slice_index: 12,
        num_slices: 155,
        tumor_slices: 70,
        peak_area_px: 500,
        peak_area_fraction_of_brain_slice: 0.05,
        tumor_fraction_of_brain_volume: 0.03,
        model_resolution: 160,
        modality_trained_on: "ALL",
        modalities: ["FLAIR", "T1w", "T1gd", "T2w"],
        in_channels: 4,
        model_name: "unet2d_multimodal",
        label: "whole tumour",
      },
      warnings: [],
      models_used: ["segmentation"],
      slice_index: 12,
      inference_ms: 100,
      error: null,
      images: {},
      report_url: "/api/v1/analyses/analysis-1/report",
    };
    vi.mocked(api.analysis).mockResolvedValue(analysis);

    render(
      <MemoryRouter initialEntries={["/analyses/analysis-1"]}>
        <Routes>
          <Route path="/analyses/:id" element={<Results />} />
        </Routes>
      </MemoryRouter>,
    );

    await waitFor(() => expect(screen.getByText("unet2d_multimodal")).toBeInTheDocument());
    expect(screen.getByText(/ALL \(FLAIR, T1w, T1gd, T2w\)/)).toBeInTheDocument();
    expect(screen.getByText("4")).toBeInTheDocument();
    const likelihood = screen.getByText("Estimated tumour likelihood").parentElement;
    expect(likelihood).toHaveTextContent("75.0%");
    expect(likelihood).toHaveTextContent("25.0%");
    expect(screen.getByText(/Uncalibrated classifier scores/)).toBeInTheDocument();
  });
});
