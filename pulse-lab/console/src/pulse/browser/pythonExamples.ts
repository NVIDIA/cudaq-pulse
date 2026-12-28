// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const pair = "devices/browser-python-independent-pair.json";
const flux = "devices/browser-python-flux-pair.json";
const readout = "devices/browser-python-readout.json";
const joint = "devices/browser-python-joint-readout.json";
const mlirScript = "routines/browser-python-mlir.py";
const sources: Array<{ asset: string; path: string; device?: string }> = [
  { asset: "repeated-drive.py", path: "routines/browser-python-drive.py" },
  { asset: "waveform-suite.py", path: "routines/browser-python-waveform-suite.py" },
  { asset: "independent-pair.py", path: "routines/browser-python-independent-pair.py", device: pair },
  { asset: "synchronized-pair.py", path: "routines/browser-python-synchronized-pair.py", device: pair },
  { asset: "flux-pair.py", path: "routines/browser-python-flux-pair.py", device: flux },
  { asset: "terminal-readout.py", path: "routines/browser-python-readout.py", device: readout },
  { asset: "terminal-probe.py", path: "routines/browser-python-probe.py", device: readout },
  { asset: "active-reset.py", path: "routines/browser-python-active-reset.py", device: readout },
  { asset: "two-arm-feedback.py", path: "routines/browser-python-two-arm-feedback.py", device: readout },
  { asset: "joint-readout-feedback.py", path: "routines/browser-python-joint-readout-feedback.py", device: joint },
  { asset: "inverted-readout-reply.py", path: "routines/browser-python-inverted-reply.py", device: readout },
  { asset: "retained-readout-reset.py", path: "routines/browser-python-retained-reset.py", device: readout },
  { asset: "retained-probe-reset.py", path: "routines/browser-python-retained-probe.py", device: readout },
];

export const browserPythonExampleKernels = new Set(sources.map(({ path }) => path));
export const browserPythonExampleDevices = new Map(sources.flatMap(({ path, device }) => device ? [[path, device] as const] : []));

export const browserPythonExampleAssets = [
  ...sources,
  { asset: "mlir-script.py", path: mlirScript },
  { asset: "independent-pair-system.json", path: pair },
  { asset: "flux-pair-system.json", path: flux },
  { asset: "terminal-readout-system.json", path: readout },
  { asset: "joint-readout-system.json", path: joint },
].map(({ path, asset }) => ({ path, asset: `python-examples/${asset}` }));
