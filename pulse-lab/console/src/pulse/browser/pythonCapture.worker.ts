// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PortableExperiment } from "./portable";
import type { PythonCaptureRequest, WorkspacePythonImports } from "./pythonCapture";
import adapter from "./pythonCapture.py?raw";
import { buildPackedMlir } from "./buildPackedMlir";

interface PythonRuntime {
  globals: { set: (name: string, value: string | null) => void };
  runPython: (source: string) => string | undefined;
  unpackArchive: (archive: ArrayBuffer, format: string, options: { extractDir: string }) => void;
  version: string;
}

interface PythonRecording {
  name: string;
  words: string[];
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

async function digest(text: string) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
  return Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
}

async function capture({
  source, path, base, device: deviceText, inventory, bindings, recipe,
}: PythonCaptureRequest): Promise<PortableExperiment> {
  const assets = new URL("engine/python/", base);
  const loader = new URL("pyodide.mjs", assets);
  const [module, archive] = await Promise.all([
    import(/* @vite-ignore */ loader.href) as Promise<{
      loadPyodide: (options: { indexURL: string }) => Promise<PythonRuntime>;
    }>,
    fetch(new URL("pulse-frontend.tar.gz", assets)),
  ]);
  if (!archive.ok) throw new Error("This browser build is missing the Python SDK frontend.");
  const python = await module.loadPyodide({ indexURL: assets.href });
  python.unpackArchive(await archive.arrayBuffer(), "gztar", { extractDir: "/sdk" });
  python.runPython('import sys; sys.path.insert(0, "/sdk")');
  python.runPython(adapter);
  python.globals.set("editor_source", source);
  python.globals.set("editor_path", path);
  python.globals.set("device_source", deviceText ?? null);
  const requested = JSON.parse(python.runPython("workspace_imports(editor_source, editor_path)") ?? "null") as
    { modules: string[] } | { error: string } | null;
  if (!requested) throw new Error("The Python frontend returned no import list.");
  if ("error" in requested) throw new Error(requested.error);
  const imports = requested.modules.length
    ? await new Promise<WorkspacePythonImports>(resolve => {
        self.addEventListener("message", (event: MessageEvent<WorkspacePythonImports>) => resolve(event.data), { once: true });
        self.postMessage({ imports: requested.modules });
      })
    : { modules: {} };
  if ("error" in imports) throw new Error(imports.error);
  python.globals.set("workspace_modules", JSON.stringify(imports.modules));
  python.globals.set("scalar_bindings", JSON.stringify(bindings ?? {}));
  python.globals.set("device_projection", recipe?.projection ?? null);
  const json = python.runPython("capture(editor_source, device_source, workspace_modules, editor_path, scalar_bindings, device_projection)");
  if (!json) throw new Error("The Python frontend returned no recording.");
  const recording = JSON.parse(json) as PythonRecording | { error: string };
  if ("error" in recording) throw new Error(recording.error);
  const { clock, carriers, flux } = recording.device;
  const mlir = await buildPackedMlir(base, {
    words: recording.words.map(word => BigInt(word)), clock, quditCount: carriers.length, slotCount: 0,
    carriers: carriers.map(({ frequency, readout }) => ({ frequency, readout: readout ?? frequency })),
    parameters: Object.keys(recording.parameters).map(name => ({ name, type: "f64" })),
  });
  if (recording.measurement_loop && !/\bscf\.for\b/.test(mlir)) {
    throw new Error("The SDK recording did not preserve the requested measurement loop.");
  }
  const previewSamples = /\bpulse\.(?:drag|cosine|gaussian_square|tanh_ramp|custom_samples|derivative|scale|add|sub|mul|neg)\b/.test(mlir);
  const modes = carriers.map((_, index) => index);
  const frequencies = carriers.map(carrier => carrier.frequency);
  const readout = carriers.map(carrier => carrier.readout ?? carrier.frequency);
  const axes = recipe?.axes.filter(axis => Object.prototype.hasOwnProperty.call(recording.parameters, axis.name)) ?? [];
  const parameters = Object.fromEntries(Object.entries(recording.parameters).filter(([name]) => !axes.some(axis => axis.name === name)));
  const deviceNote = deviceText === undefined ? "" : `// Python device SHA-256 ${await digest(deviceText)}\n`;
  const importNotes = (await Promise.all(Object.values(imports.modules).map(async ({ path, source }) =>
    `// Python import SHA-256 ${await digest(source)} ${JSON.stringify(path)}\n`,
  ))).join("");
  const version = python.runPython("sys.version.split()[0]");
  const experiment: PortableExperiment & { recipe: { version: 1 } } = {
    format: "cudaq-pulse.lab.experiment/1",
    source: `// Python source SHA-256 ${await digest(source)}\n${deviceNote}${importNotes}// CUDA-Q Pulse Python capture, CPython ${version} (Pyodide ${python.version}), packed schema 1.1\n${mlir}`,
    target: deviceText,
    inventory,
    recipe: {
      version: 1, name: `${recording.name} · Browser Python`, target: recipe?.target ?? recording.device.name,
      backend: "simulator", axes, parameters, shots: 0,
      routine: { kind: "mlir", source: "recorded-python.mlir", entry: "main", options: {
        clock_ghz: clock, schedule: "asap", carriers: modes, modes, level_counts: carriers.map(carrier => carrier.levels ?? 2),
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
        ...(flux ? {
          anharmonicity_hz: carriers.map(carrier => carrier.anharmonicity ?? 0),
          exchange_couplings: flux.exchange_couplings, flux_tunings: flux.flux_tunings,
          population_qudit: flux.carrier, simulation: { record_density_matrix: true },
        } : carriers.length > 1 && { population_level: 2 ** carriers.length - 1 }),
        ...(recording.durations.length > 0 && { waveform_duration_parameters: recording.durations }),
      } },
    },
  };
  return experiment;
}

self.onmessage = async ({ data }: MessageEvent<PythonCaptureRequest | WorkspacePythonImports>) => {
  if (!("source" in data)) return;
  try {
    self.postMessage({ result: await capture(data) });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  }
};
