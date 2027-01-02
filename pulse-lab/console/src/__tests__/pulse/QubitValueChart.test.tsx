import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import QubitValueChart from "../../pulse/calibration/QubitValueChart";

describe("QubitValueChart", () => {
  afterEach(() => { vi.restoreAllMocks(); });

  it("scrolls an offscreen selected qudit into view", () => {
    const bounds = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (this.classList.contains("qubit-chart__plot")) {
        return { left: 100, right: 366, top: 0, bottom: 100, width: 266, height: 100, x: 100, y: 0, toJSON: () => ({}) };
      }
      if (this.classList.contains("qubit-chart__dot")) {
        return { left: 420, right: 448, top: 0, bottom: 28, width: 28, height: 28, x: 420, y: 0, toJSON: () => ({}) };
      }
      return { left: 0, right: 0, top: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0, toJSON: () => ({}) };
    });
    const { container } = render(<QubitValueChart
      fields={[{ field: "frequency", label: "Frequency", unit: "Hz", values: new Map([[0, 5], [1, 6], [2, 7]]) }]}
      ids={[0, 1, 2]}
      labels={new Map([[0, "D1"], [1, "D2"], [2, "X1"]])}
      selected={2}
      onSelect={vi.fn()}
    />);

    expect(container.querySelector(".qubit-chart__plot")?.scrollLeft).toBe(82);
    expect(bounds).toHaveBeenCalled();
  });

  it("shows the scroll hint only while columns remain past the right edge", () => {
    const width = (name: "scrollWidth" | "clientWidth", value: number) =>
      vi.spyOn(HTMLElement.prototype, name, "get").mockImplementation(function (this: HTMLElement) {
        return this.classList.contains("qubit-chart__plot") ? value : 0;
      });
    width("scrollWidth", 473);
    width("clientWidth", 266);
    const { container } = render(<QubitValueChart
      fields={[{ field: "frequency", label: "Frequency", unit: "Hz", values: new Map([[0, 5], [1, 6]]) }]}
      ids={[0, 1]}
      labels={new Map([[0, "D1"], [1, "D2"]])}
      onSelect={vi.fn()}
    />);
    expect(screen.getByText("Scroll to see more qudits")).toBeInTheDocument();
    const plot = container.querySelector(".qubit-chart__plot")!;
    plot.scrollLeft = 207;
    fireEvent.scroll(plot);
    expect(screen.queryByText("Scroll to see more qudits")).not.toBeInTheDocument();
  });
});
