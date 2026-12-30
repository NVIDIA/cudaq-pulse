import ParameterTimeline from "./ParameterTimeline";
import FitPanel from "./FitPanel";
import PulseSketchpad from "./PulseSketchpad";
import DataOperations from "./DataOperations";
import MultiPanelGraph from "./MultiPanelGraph";

/**
 * Calibration tracking tab with timelines and fit tools.
 *
 * @returns Calibration tab layout.
 */
const CalibrationTab = () => {
  return (
    <div className="space-y-6">
      <section id="sketchpad" className="scroll-mt-24">
        <div className="mb-2">
          <div className="text-xs uppercase tracking-wide text-[var(--muted)]">
            Pulse Sketchpad
          </div>
          <div className="text-sm font-semibold">Draft and adjust pulses</div>
        </div>
        <PulseSketchpad />
      </section>

      <section id="graphs" className="scroll-mt-24">
        <div className="mb-2">
          <div className="text-xs uppercase tracking-wide text-[var(--muted)]">
            Multi-panel Graphs
          </div>
          <div className="text-sm font-semibold">Track calibration signals</div>
        </div>
        <MultiPanelGraph />
      </section>

      <div className="grid grid-cols-12 gap-4 md:gap-5 xl:gap-6">
        <section
          id="timeline"
          className="col-span-12 lg:col-span-8 xl:col-span-9 scroll-mt-24"
        >
          <div className="mb-2">
            <div className="text-xs uppercase tracking-wide text-[var(--muted)]">
              Parameter Timeline
            </div>
            <div className="text-sm font-semibold">Drift and stability view</div>
          </div>
          <ParameterTimeline />
        </section>

        <section
          id="fit"
          className="col-span-12 lg:col-span-4 xl:col-span-3 scroll-mt-24"
        >
          <div className="mb-2">
            <div className="text-xs uppercase tracking-wide text-[var(--muted)]">
              Fit Panel
            </div>
            <div className="text-sm font-semibold">Model selection and residuals</div>
          </div>
          <FitPanel />
        </section>
      </div>

      <section id="operations" className="scroll-mt-24">
        <div className="mb-2">
          <div className="text-xs uppercase tracking-wide text-[var(--muted)]">
            Data Operations
          </div>
          <div className="text-sm font-semibold">Export and adjust datasets</div>
        </div>
        <DataOperations />
      </section>
    </div>
  );
};

export default CalibrationTab;
