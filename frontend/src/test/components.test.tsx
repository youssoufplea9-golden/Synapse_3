import { fireEvent, render, screen } from "@testing-library/react";
import ConfidenceGauge from "../components/ConfidenceGauge";
import ConfusionMatrix from "../components/ConfusionMatrix";
import Dropzone from "../components/Dropzone";
import ModelStatus from "../components/ModelStatus";
import ProbabilityBars from "../components/ProbabilityBars";

describe("components", () => {
  it("shows confidence in the gauge label", () => {
    render(<ConfidenceGauge value={0.874} />);
    expect(screen.getByRole("img", { name: /Confidence 87.4 percent/ })).toBeInTheDocument();
  });
  it("orders probabilities from highest to lowest", () => {
    render(<ProbabilityBars probabilities={{ glioma: 0.1, meningioma: 0.7, notumor: 0.2 }} />);
    const items = screen.getAllByRole("listitem").map((li) => li.textContent);
    expect(items[0]).toContain("Meningioma");
    expect(items[2]).toContain("Glioma");
  });
  it("renders every confusion matrix cell", () => {
    render(<ConfusionMatrix classes={["glioma", "notumor"]} matrix={[[9, 1], [2, 8]]} />);
    expect(screen.getByText("9")).toBeInTheDocument();
    expect(screen.getAllByRole("row")).toHaveLength(3);
  });
  it("shows multimodal segmentation checkpoint metadata", () => {
    render(<ModelStatus models={[{
      task: "segmentation",
      available: true,
      name: "unet2d_multimodal",
      device: "cuda",
      meta: {
        modality: "ALL",
        modalities: ["FLAIR", "T1w", "T1gd", "T2w"],
        config: { in_channels: 4 },
      },
    }]} />);
    expect(screen.getByText("unet2d_multimodal on cuda")).toBeInTheDocument();
    expect(screen.getByText(/Modality: ALL \(FLAIR, T1w, T1gd, T2w\) · 4 input channels/)).toBeInTheDocument();
  });
  it("rejects unsupported files and passes supported ones", () => {
    const onFile = vi.fn();
    render(<Dropzone onFile={onFile} />);
    const input = screen.getByTestId("file-input");
    fireEvent.change(input, { target: { files: [new File(["x"], "scan.gif")] } });
    expect(screen.getByRole("alert")).toHaveTextContent("scan.gif");
    expect(onFile).not.toHaveBeenCalled();
    fireEvent.change(input, { target: { files: [new File(["x"], "scan.nii.gz")] } });
    expect(onFile).toHaveBeenCalledTimes(1);
  });
});
