import { useState } from "react";
import PulseSketchpad from "./PulseSketchpad";
import ParameterTimeline from "./ParameterTimeline";
import FitPanel from "./FitPanel";
import DataOperations from "./DataOperations";
import MultiPanelGraph from "./MultiPanelGraph";
import SectionHeader from "../common/SectionHeader";
import DataBrowser from "../history/DataBrowser";
import DiffView from "../history/DiffView";

const CalibrationTabNew = () => {
  const [historyView, setHistoryView] = useState<"browser" | "diff">("browser");

  return (
    <div className="space-y-6">
      <div className="mb-4">
        <h1 className="text-lg font-black tracking-tight">Calibration Lab</h1>
        <p className="mt-1 text-sm text-[var(--muted)]">Design control pulses, run standard calibration experiments (T1, T2, Rabi, spectroscopy), and fit results.</p>
      </div>

      <section id="sketchpad" className="scroll-mt-24">
        <SectionHeader label="Pulse Sketchpad" title="Draft and adjust pulse envelopes" />
        <PulseSketchpad />
      </section>

      <section id="graphs" className="scroll-mt-24">
        <SectionHeader label="Calibration Curves" title="Track calibration signals" />
        <MultiPanelGraph />
      </section>

      <div className="grid grid-cols-12 gap-4 md:gap-5 xl:gap-6">
        <section id="timeline" className="col-span-12 lg:col-span-8 xl:col-span-9 scroll-mt-24">
          <SectionHeader label="Parameter Timeline" title="Drift and stability view" />
          <ParameterTimeline />
        </section>
        <section id="fit" className="col-span-12 lg:col-span-4 xl:col-span-3 scroll-mt-24">
          <SectionHeader label="Fit Panel" title="Model selection and residuals" />
          <FitPanel />
        </section>
      </div>

      <section id="operations" className="scroll-mt-24">
        <SectionHeader label="Data Operations" title="Export and adjust datasets" />
        <DataOperations />
      </section>

      <section id="archive" className="scroll-mt-24">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <SectionHeader label="History & Compare" title="Browse experiment archive or diff two runs" />
          <select
            value={historyView}
            onChange={(e) => setHistoryView(e.target.value as "browser" | "diff")}
            className="rounded-md border border-[var(--border)] bg-[var(--panel)] px-3 py-1.5 text-xs font-medium text-[var(--text)]"
            aria-label="History view"
          >
            <option value="browser">Experiment Archive</option>
            <option value="diff">Compare / Diff</option>
          </select>
        </div>
        <div className="grid grid-cols-12 gap-4 md:gap-5 xl:gap-6">
          {historyView === "browser" ? (
            <div className="col-span-12">
              <DataBrowser />
            </div>
          ) : (
            <div className="col-span-12">
              <DiffView />
            </div>
          )}
        </div>
      </section>
    </div>
  );
};

export default CalibrationTabNew;
