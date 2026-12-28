// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const titles: Record<string, string> = {
  "transmon-drive": "Transmon Rabi amplitude sweep",
  "transmon-ramsey": "Transmon Ramsey fringe",
  "transmon-hahn-echo": "Transmon Hahn echo",
  "rabi": "Transmon Rabi amplitude sweep",
  "chevron": "Transmon Rabi chevron",
  "surface17-rabi": "Surface-17 Rabi sweep",
  "visual_rabi": "Rabi amplitude sweep",
  "visual_chevron": "Transmon Rabi chevron",
  "active-reset": "Active reset from readout",
  "visual_active_reset": "Active reset from readout",
  "classical-reset": "Active reset with a classical reply",
  "classical-wait": "Wait controlled by a classical reply",
  "visual_adaptive_delay": "Adaptive wait from a classical reply",
  "rydberg-rabi": "Rydberg Rabi chevron",
  "rydberg-chevron": "A0 Rydberg Rabi chevron",
  "rydberg-ramsey": "Rydberg Ramsey fringe",
  "rydberg-spin-echo": "Rydberg spin echo",
  "rydberg-composite-drive": "Rydberg two-axis drive",
  "rydberg-chain-rabi": "Rydberg chain Rabi sweep",
  "rydberg-array-transport": "Rydberg array transport",
  "storage-displacement": "Storage-mode displacement",
  "displacement-cancellation": "Storage displacement cancellation",
  "storage-spectroscopy": "Storage-mode spectroscopy",
  "phase-space-loop": "Closed loop in storage phase space",
  "storage-two-photon-population": "Two-photon occupation in a storage mode",
  "storage-checkpoints": "Storage-state checkpoints",
  "cat-register-displacement": "Cat register displacement sweep",
  "cat-displacement-interference": "C0 storage displacement interference",
  "visual_displacement": "Storage-mode displacement",
  "browser-python-drive": "Repeated transmon drive",
  "browser-python-independent-pair": "Independent drive on two transmons",
  "browser-python-synchronized-pair": "Synchronized drive on two transmons",
  "browser-python-waveform-suite": "Waveform envelopes",
  "browser-python-flux-pair": "Flux tuning on a transmon pair",
  "browser-python-readout": "Terminal readout",
  "browser-python-probe": "Terminal probe",
  "browser-python-active-reset": "Active reset from readout",
  "browser-python-two-arm-feedback": "Two-arm readout feedback",
  "browser-python-joint-readout-feedback": "Joint readout feedback",
  "browser-python-inverted-reply": "Reset from an inverted readout reply",
  "browser-python-retained-reset": "Reset from a retained measurement",
  "browser-python-retained-probe": "Reset from a retained probe",
  "browser-python-mlir": "Run Pulse MLIR from Python",
};

export function starterExampleTitle(path: string, starter?: string) {
  const match = /^(?:routines|examples|programs|visuals)\/([^/]+)\.(?:py|mlir|pulse\.json)$/.exec(path);
  if (!starter || !match) return undefined;
  if (match[1] === "pulse") {
    if (starter === "neutral-atoms") return "Rydberg Rabi pulse";
    if (starter === "cat-qubits") return "Storage-mode displacement";
  }
  if (match[1] === "visual_rabi" && starter === "neutral-atoms") return "Rydberg Rabi pulse";
  return Object.prototype.hasOwnProperty.call(titles, match[1]) ? titles[match[1]] : undefined;
}
