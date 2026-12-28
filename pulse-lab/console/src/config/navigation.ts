import type { IconName } from "../design/icons";

export const NAV_TABS: Array<{ label: string; to: string; icon: IconName; hint: string; keywords: string }> = [
  { label: "Compiler", to: "/", icon: "compiler", hint: "Edit and compile pulse programs", keywords: "compiler explorer source code builder mlir timeline" },
  { label: "Device", to: "/device", icon: "device", hint: "Inspect the QPU and wire controllers", keywords: "hardware topology instruments control composition device setup" },
  { label: "Run", to: "/run", icon: "run", hint: "Run an experiment and inspect its output", keywords: "execute simulator hardware readout measurements results" },
  { label: "Calibration", to: "/calibration", icon: "calibration", hint: "Sweep, fit, and save calibrations", keywords: "scan rabi ramsey parameter fit sweep calibration" },
  { label: "QEC", to: "/qec", icon: "qec", hint: "Check decoders and detector evidence", keywords: "quantum error correction qec syndrome memory checks" },
];

export function workspaceRecipeSearch(to: string, recipe: string) {
  return recipe && to !== "/" && to !== "/qec" ? new URLSearchParams({ recipe }).toString() : "";
}

export const SECTION_NAV: Record<string, Array<{ id: string; label: string; keywords?: string }>> = {
  "/device": [
    { id: "target", label: "Device profile", keywords: "target simulator setup" },
    { id: "topology", label: "Topology" },
    { id: "resources", label: "Channels", keywords: "control resources carriers drive readout" },
    { id: "control-composition", label: "Control wiring", keywords: "electronics controller composition rack DAC ADC feedback" },
    { id: "adapters", label: "Hardware adapters", keywords: "instrument control partner" },
  ],
  "/run": [
    { id: "run", label: "Run setup", keywords: "execute experiment" },
    { id: "recorded-run", label: "Recorded runs" },
    { id: "measurements", label: "Readout" },
    { id: "pulse-timeline", label: "Pulse schedule", keywords: "timeline timing gantt" },
    { id: "core", label: "Artifacts" },
  ],
  "/calibration": [
    { id: "calibration-database", label: "Qubit calibrations", keywords: "database profile MLIR" },
    { id: "builder", label: "Sweep setup", keywords: "builder scan axes parameter" },
    { id: "heatmap", label: "Sweep results", keywords: "heatmap plot" },
    { id: "optimizer", label: "Fits" },
    { id: "archive", label: "Saved calibrations", keywords: "revisions approvals archive" },
    { id: "queue", label: "Sweep history" },
  ],
  "/qec": [
    { id: "decoder", label: "Decoder health" },
    { id: "detector-simulation", label: "Memory simulation" },
    { id: "detector-examples", label: "Detector examples" },
    { id: "telemetry", label: "Telemetry" },
    { id: "decoder-artifacts", label: "Artifacts" },
  ],
};
