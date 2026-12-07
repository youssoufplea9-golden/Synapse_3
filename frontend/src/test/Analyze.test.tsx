import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { analyzeFile, ApiError, api } from "../api";
import Analyze from "../pages/Analyze";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return { ...actual, analyzeFile: vi.fn(), api: { ...actual.api, models: vi.fn() } };
});

describe("analysis setup guidance", () => {
  beforeEach(() => vi.clearAllMocks());

  it("explains how to start the backend and lets users retry when the API is unreachable", async () => {
    vi.mocked(api.models)
      .mockRejectedValueOnce(new ApiError(0, "network", "Cannot reach the SYNAPSE API."))
      .mockResolvedValueOnce([{ task: "classification", available: true, name: "efficientnet_b0" }]);

    render(<MemoryRouter><Analyze /></MemoryRouter>);

    expect(await screen.findByRole("alert")).toHaveTextContent("start the backend");
    fireEvent.click(screen.getByRole("button", { name: "Retry connection" }));

    await waitFor(() => expect(screen.queryByRole("alert")).not.toBeInTheDocument());
    expect(api.models).toHaveBeenCalledTimes(2);
  });

  it("explains that checkpoint files are not included in a GitHub clone", async () => {
    vi.mocked(api.models).mockResolvedValue([
      { task: "classification", available: false, name: null },
      { task: "segmentation", available: false, name: null },
    ]);

    render(<MemoryRouter><Analyze /></MemoryRouter>);

    expect(await screen.findByRole("status")).toHaveTextContent("This GitHub clone does not include model checkpoint files.");
    fireEvent.change(screen.getByTestId("file-input"), { target: { files: [new File(["scan"], "scan.nii")] } });
    expect(screen.getByRole("button", { name: "Analyze scan" })).toBeDisabled();
  });

  it("shows the analysis ID to find the matching backend error when inference returns HTTP 500", async () => {
    vi.mocked(api.models).mockResolvedValue([{ task: "classification", available: true, name: "efficientnet_b0" }]);
    vi.mocked(analyzeFile).mockRejectedValueOnce(
      new ApiError(500, "inference_failed", "Analysis failed.", { analysis_id: "analysis-123" }),
    );

    render(<MemoryRouter><Analyze /></MemoryRouter>);
    fireEvent.change(await screen.findByTestId("file-input"), { target: { files: [new File(["scan"], "scan.nii")] } });
    fireEvent.click(await screen.findByRole("button", { name: "Analyze scan" }));

    expect(await screen.findByText(/Check the backend terminal/)).toHaveTextContent("analysis-123");
  });
});
