// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const transmonRabiChevronRecipe = "experiments/surface17-chevron.lab.json";

const titles: Record<string, string> = {
  "transmon-drive": "Rabi sweep",
  "transmon-ramsey": "Ramsey fringe",
  "transmon-hahn-echo": "Hahn echo",
  "rabi": "Rabi drive",
  "chevron": "Rabi chevron",
  "surface17-rabi": "Surface-17 Rabi",
  "visual_rabi": "Rabi sweep",
  "visual_chevron": "Rabi chevron",
  "active-reset": "Active reset",
  "visual_active_reset": "Active reset",
  "classical-reset": "Classical reset",
  "classical-wait": "Adaptive delay",
  "visual_adaptive_delay": "Adaptive delay",
  "rydberg-rabi": "Rydberg chevron",
  "rydberg-chevron": "A0 Rabi chevron",
  "rydberg-ramsey": "Rydberg Ramsey",
  "rydberg-spin-echo": "Rydberg spin echo",
  "rydberg-composite-drive": "Two-axis drive",
  "rydberg-chain-rabi": "Chain Rabi",
  "rydberg-array-transport": "Atom transport",
  "storage-displacement": "Displacement",
  "displacement-cancellation": "Cancel displacement",
  "storage-spectroscopy": "Storage spectroscopy",
  "phase-space-loop": "Phase-space loop",
  "storage-two-photon-population": "Two-photon population",
  "storage-checkpoints": "Storage checkpoints",
  "cat-register-displacement": "Cat register sweep",
  "cat-displacement-interference": "Displacement fringes",
  "visual_displacement": "Displacement",
  "browser-python-drive": "Repeated drive",
  "browser-python-independent-pair": "Independent pair",
  "browser-python-synchronized-pair": "Synchronized pair",
  "browser-python-waveform-suite": "Waveform envelopes",
  "browser-python-flux-pair": "Flux-tuned pair",
  "browser-python-readout": "Terminal readout",
  "browser-python-probe": "Terminal probe",
  "browser-python-active-reset": "Active reset",
  "browser-python-two-arm-feedback": "Two-arm readout feedback",
  "browser-python-joint-readout-feedback": "Joint readout feedback",
  "browser-python-inverted-reply": "Inverted reply",
  "browser-python-retained-reset": "Looped readout reset",
  "browser-python-retained-probe": "Looped probe reset",
};

export function starterExampleTitle(path: string, starter?: string) {
  const match = /^(?:routines|examples|programs|visuals)\/([^/]+)\.(?:py|mlir|pulse\.json)$/.exec(path);
  if (!starter || !match) return undefined;
  if (match[1] === "pulse") {
    if (starter === "neutral-atoms") return "Rydberg Rabi";
    if (starter === "cat-qubits") return "Displacement";
  }
  if (match[1] === "visual_rabi" && starter === "neutral-atoms") return "Rydberg Rabi";
  return Object.prototype.hasOwnProperty.call(titles, match[1]) ? titles[match[1]] : undefined;
}
