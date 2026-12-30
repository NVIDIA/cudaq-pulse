// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PortableExperiment } from "./portable";
import type { PackedMlirReply, PythonCaptureReply, PythonCaptureRequest, WarmPythonCapture, WorkspacePythonImports } from "./pythonCapture";
import adapter from "./pythonCapture.py?raw";
import provenance from "../../../../pulselab/python_provenance.py?raw";
import { pythonMlirLocations, type PythonTracedOperation } from "./pythonMlirLocations";
import { loadPythonSdk, type PythonRuntime } from "./pythonSdk";

interface PythonRecording {
  name: string;
  schedule: "asap" | "alap";
  max_duration_cycles: number | null;
  words: string[];
  locations: PythonTracedOperation[];
  parameters: Record<string, number>;
  durations: string[];
  device: {
    name: string;
    clock: number;
    carriers: { frequency: number; scale: number; readout?: number; anharmonicity?: number;
      levels?: number; t1_us?: number; t2_us?: number; thermal_population?: number }[];
    flux?: { carrier: number; flux_tunings: unknown[]; exchange_couplings: unknown[] };
  };
  measurement: "readout" | "acquire" | null;
  measurement_loop: boolean;
  handlers: Record<string, { kind: "not_bit" }>;
}

const encoder = new TextEncoder();

async function digest(text: string) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", encoder.encode(text)));
  return Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
}

class CaptureInputError extends Error {}

let interpreter: Promise<{ python: PythonRuntime; version: string | undefined }> | undefined;

function openInterpreter(base: string) {
  interpreter ??= loadPythonSdk(base).then(python => {
    // Only the validated kernel tracer runs here. It creates a fresh Python
    // namespace and removes every staged calibration module after each capture.
    python.runPython(provenance);
    python.runPython(adapter);
    return { python, version: python.runPython("sys.version.split()[0]") };
  }).catch(error => {
    interpreter = undefined;
    throw error;
  });
  return interpreter;
}

function requestHost<T>(request: PythonCaptureReply) {
  return new Promise<T>(resolve => {
    self.addEventListener("message", (event: MessageEvent<T>) => resolve(event.data), { once: true });
    self.postMessage(request);
  });
}

function callPython<T>(python: PythonRuntime, functionName: "workspace_imports" | "capture", args: unknown[]) {
  python.globals.set("_pulse_lab_capture_input", JSON.stringify(args));
  try {
    return JSON.parse(python.runPython(`${functionName}(*json.loads(_pulse_lab_capture_input))`) ?? "null") as T | null;
  } finally {
    python.globals.delete("_pulse_lab_capture_input");
  }
}

async function capture({
  source, path, base, device: deviceText, inventory, bindings, recipe,
}: PythonCaptureRequest) {
  const { python, version } = await openInterpreter(base);
  const requested = callPython<{ modules: string[] } | { error: string }>(python, "workspace_imports", [source, path]);
  if (!requested) throw new Error("The Python frontend returned no import list.");
  if ("error" in requested) throw new CaptureInputError(requested.error);
  const imports = requested.modules.length
    ? await requestHost<WorkspacePythonImports>({ imports: requested.modules })
    : { modules: {} };
  if ("error" in imports) throw new CaptureInputError(imports.error);
  const recording = callPython<PythonRecording | { error: string }>(python, "capture", [
    source, deviceText ?? null, JSON.stringify(imports.modules), path, JSON.stringify(bindings ?? {}), recipe?.projection ?? null,
  ]);
  if (!recording) throw new Error("The Python frontend returned no recording.");
  if ("error" in recording) throw new CaptureInputError(recording.error);
  const { clock, carriers, flux } = recording.device;
  const decoded = await requestHost<PackedMlirReply>({ packed: {
    words: recording.words.map(word => BigInt(word)), clock, quditCount: carriers.length, slotCount: 0,
    carriers: carriers.map(({ frequency, readout }) => ({ frequency, readout: readout ?? frequency })),
    parameters: Object.keys(recording.parameters).map(name => ({ name, type: "f64" })),
  } });
  if ("error" in decoded) throw new Error(decoded.error);
  const { mlir } = decoded;
  if (recording.measurement_loop && !/\bscf\.for\b/.test(mlir)) {
    throw new CaptureInputError("The measurement loop was unrolled. Lower unroll_threshold or set it to 0 to retain the loop.");
  }
  const previewSamples = /\bpulse\.(?:drag|cosine|gaussian_square|tanh_ramp|custom_samples|derivative|scale|add|sub|mul|neg)\b/.test(mlir);
  const modes = carriers.map((_, index) => index);
  const frequencies = carriers.map(carrier => carrier.frequency);
  const readout = carriers.map(carrier => carrier.readout ?? carrier.frequency);
  const axes = recipe?.axes.filter(axis => Object.prototype.hasOwnProperty.call(recording.parameters, axis.name)) ?? [];
  const axisNames = new Set(axes.map(axis => axis.name));
  const parameters = Object.fromEntries(Object.entries(recording.parameters).filter(([name]) => !axisNames.has(name)));
  const imported = Object.values(imports.modules);
  const [sourceRevision, deviceRevision, importRevisions] = await Promise.all([
    digest(source), deviceText === undefined ? undefined : digest(deviceText),
    Promise.all(imported.map(async ({ path, source }) => ({ path, revision: await digest(source) }))),
  ]);
  const experiment: PortableExperiment & { recipe: { version: 1 } } = {
    format: "cudaq-pulse.lab.experiment/1",
    source: mlir,
    python_capture: {
      source_revision: sourceRevision, device_revision: deviceRevision,
      imports: importRevisions.length ? importRevisions : undefined,
      cpython: version, pyodide: python.version, packed_schema: "1.1",
    },
    target: deviceText,
    inventory,
    recipe: {
      version: 1, name: `${recording.name} · Browser Python`, target: recipe?.target ?? recording.device.name,
      backend: "simulator", axes, parameters, shots: 0,
      routine: { kind: "mlir", source: "recorded-python.mlir", entry: "main", options: {
        clock_ghz: clock, schedule: recording.schedule,
        carriers: modes, modes, level_counts: carriers.map(carrier => carrier.levels ?? 2),
        drive_scale_rad_per_ns: carriers.map(carrier => carrier.scale), dt_ns: recipe?.dt ?? 0.025, place_qudits: false,
        qudit_frequency_hz: frequencies, drive_frequencies_hz: frequencies, readout_frequencies_hz: readout,
        ...(carriers[0]?.levels !== undefined && {
          population_level: recipe?.metricLevel ?? 1,
          anharmonicity_hz: carriers.map(carrier => carrier.anharmonicity ?? 0),
          t1_ns: carriers.map(carrier => (carrier.t1_us ?? 0) * 1000),
          t2_ns: carriers.map(carrier => (carrier.t2_us ?? 0) * 1000),
          thermal_populations: carriers.map(carrier => carrier.thermal_population ?? 0),
        }),
        ...(previewSamples && { sample_rate_ghz: clock }),
        ...(recording.measurement && { readout_depletion_ns: carriers.map(() => 0) }),
        ...(recording.measurement === "acquire" && { controller_export: false }),
        ...(recording.measurement_loop && recording.measurement === "readout" && { controller: { version: 2 } }),
        ...(Object.keys(recording.handlers).length && { classical_handlers: recording.handlers }),
        ...(recording.max_duration_cycles !== null && { max_duration_cycles: recording.max_duration_cycles }),
        ...(flux ? {
          anharmonicity_hz: carriers.map(carrier => carrier.anharmonicity ?? 0),
          exchange_couplings: flux.exchange_couplings, flux_tunings: flux.flux_tunings,
          population_qudit: flux.carrier, simulation: { record_density_matrix: true },
        } : carriers.length > 1 && { population_level: 2 ** carriers.length - 1 }),
        ...(recording.durations.length > 0 && { waveform_duration_parameters: recording.durations }),
      } },
    },
  };
  return { experiment, locations: pythonMlirLocations(experiment.source, recording.locations) };
}

self.onmessage = async ({ data }: MessageEvent<PythonCaptureRequest | WarmPythonCapture | WorkspacePythonImports | PackedMlirReply>) => {
  if ("warm" in data) {
    void openInterpreter(data.base).catch(() => undefined);
    return;
  }
  if (!("source" in data)) return;
  let response: PythonCaptureReply;
  try {
    response = { result: await capture(data) };
  } catch (error) {
    response = { error: error instanceof Error ? error.message : String(error), reusable: error instanceof CaptureInputError };
  }
  self.postMessage(response);
};
