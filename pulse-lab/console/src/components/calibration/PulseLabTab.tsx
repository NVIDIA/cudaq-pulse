import SectionHeader from "../common/SectionHeader";
import PulseSketchpad from "./PulseSketchpad";

const PulseLabTab = () => (
  <div className="space-y-6">
    <div className="mb-4">
      <h1 className="text-lg font-black tracking-tight">Pulse Lab</h1>
      <p className="mt-1 text-sm text-[var(--muted)]">Design, visualize, and characterize control pulse envelopes for single- and two-qubit gates.</p>
    </div>

    <section id="sketchpad" className="scroll-mt-24">
      <SectionHeader label="Pulse Sketchpad" title="Design and visualize control pulses" />
      <PulseSketchpad />
    </section>
  </div>
);

export default PulseLabTab;
