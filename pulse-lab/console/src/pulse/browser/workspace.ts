// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AxisValue, Recipe, SweepAxis, SweepRun } from "../../components/sweeps/sweepData";
import type { RecordedSourceInput } from "../../components/controller/recordedTypes";
import { PulseRpcError, workspaceId } from "../rpc";
import { utf8ByteLength } from "../utf8";
import { notifyRunSettled } from "../runUpdates";
import { capturedSimulationModel, hasComparablePopulation } from "../simulationModel";
import { runEngine, type EnginePoint, type EngineRequest } from "./engine";
import { BrowserStore } from "./storage";
import { analyzePoints, requireRabiAmplitudeAxis } from "./analysis";
import { assistantPrompt, editPulse, editSweep, isPulseEdit } from "./assistant";
import { linearAreaDrives } from "./gaussianArea";
import { compositionControls } from "./compositionControls";
import { browserPythonExampleAssets } from "./pythonExamples";
import { annotateCapturedPythonMlir } from "./pythonMlirLocations";
import { starterPythonExamplePaths } from "./pythonStarters";
import { deriveElectronics } from "./electronics";
import { decodeShare, portableExperiment, sharedExperiment, starterExampleShare, validCaptureSettings, validPythonCapture,
  type PortableExperiment, type PythonCaptureProvenance, type PythonCaptureSettings, type SharedExperiment,
  type SharedFailure } from "./portable";
import { compositionExtension, starterCompositionFile, starterCompositionPath } from "../../components/topology/controlComposition";
import { parseTargetProfile, parseVisualChannels } from "../../components/topology/workspaceHardware";
import type { WorkspaceEntry } from "../Workspace";
import { isWorkspacePath, readWorkspaceBundle, recordedRunTransferLimit, workspaceFormat, type WorkspaceRecord } from "../workspaceTransfer";
import { decodeIqSamples, validateIqRecording, type IqRecording } from "../recordedIq";
import {
  browserVisualCatalog, emitGraph, encodeGraph, graphExtension, matchingVisualLink, parseGraph, sourceLinkPath,
  unifiedVisualDiff, visualLink, type VisualEmission, type VisualLink,
} from "./visualWorkspace";

const catalog = [
  { id: "transmon-rabi", name: "Transmons", root: "browser/transmons", starter: "transmons",
    description: "Map the Rabi response of D1 across drive amplitude and detuning on Surface-17.",
    experiment: "Surface-17 Rabi chevron · D1", default_recipe: "experiments/surface17-chevron.lab.json",
    default_calibration_recipe: "experiments/surface17-rabi.lab.json",
    files: ["experiments/surface17-rabi.lab.json", "routines/surface17-rabi.pulse.json",
      "experiments/browser-rabi.lab.json", "routines/rabi.mlir", "devices/transmon-system.json",
      "experiments/browser-visual-rabi.lab.json", "routines/visual_rabi.pulse.json",
      "experiments/surface17-chevron.lab.json",
      "experiments/browser-chevron.lab.json", "routines/chevron.mlir", "devices/chevron-target.json",
      "experiments/browser-visual-chevron.lab.json", "routines/visual_chevron.pulse.json",
      "experiments/browser-reset.lab.json", "routines/active-reset.mlir",
      "experiments/browser-visual-reset.lab.json", "routines/visual_active_reset.pulse.json",
      "experiments/browser-classical-reset.lab.json", "routines/classical-reset.mlir",
      "experiments/browser-classical-wait.lab.json", "routines/classical-wait.mlir",
      "experiments/browser-visual-wait.lab.json", "routines/visual_adaptive_delay.pulse.json"], directory: "",
    deviceFiles: ["surface17-system.json", "surface17-target.json", "surface17-d1-system.json", "surface17-d1-target.json"],
    pythonRoutines: ["transmon-drive", "transmon-ramsey"] },
  { id: "neutral-atoms", name: "Neutral Atoms", root: "browser/neutral-atoms", starter: "neutral-atoms",
    description: "Explore the 16-site atom chain and map the laser-driven Rydberg transition on A0.",
    experiment: "Rydberg Rabi chevron · A0", default_recipe: "experiments/rydberg-chevron.lab.json",
    default_calibration_recipe: "experiments/rydberg-chain-rabi.lab.json",
    files: ["experiments/rydberg-chain-rabi.lab.json", "routines/rydberg-chain-rabi.pulse.json",
      "experiments/rydberg-chevron.lab.json", "routines/rydberg-chevron.mlir",
      "experiments/starter.lab.json", "routines/pulse.mlir", "devices/system.json",
      "experiments/rydberg-array-transport.lab.json", "routines/rydberg-array-transport.pulse.json",
      "experiments/visual-rabi.lab.json", "routines/visual_rabi.pulse.json"], directory: "neutral-atoms/",
    deviceFiles: ["rydberg-array16-system.json", "rydberg-array16-target.json", "rydberg-array16-transport-target.json"],
    pythonRoutines: ["rydberg-rabi", "rydberg-ramsey"] },
  { id: "cat-qubits", name: "Cat Qubits", root: "browser/cat-qubits", starter: "cat-qubits",
    description: "Explore a five-storage-mode register and see two displacements add or cancel on C0.",
    experiment: "Storage displacement interference · C0", default_recipe: "experiments/cat-displacement-interference.lab.json",
    default_calibration_recipe: "experiments/cat-register-displacement.lab.json",
    files: ["experiments/cat-register-displacement.lab.json", "routines/cat-register-displacement.pulse.json",
      "experiments/cat-displacement-interference.lab.json", "routines/cat-displacement-interference.mlir",
      "experiments/starter.lab.json", "routines/pulse.mlir", "devices/system.json",
      "experiments/visual-displacement.lab.json", "routines/visual_displacement.pulse.json",
      "experiments/storage-checkpoints.lab.json", "routines/storage-checkpoints.mlir"], directory: "cat-qubits/",
    deviceFiles: ["cat-chain5-system.json", "cat-chain5-target.json"],
    pythonRoutines: ["storage-displacement", "displacement-cancellation"] },
];
const starter = workspaceId === null ? catalog[0] : catalog.find(project => project.id === workspaceId);
const registry = new BrowserStore();
const store = starter === catalog[0] ? registry : new BrowserStore(workspaceId ?? undefined);
const active = new Map<string, AbortController>();
const supportsControlComposition = import.meta.env.VITE_PULSE_PYTHON_RUNTIME === "1";
const runLock = (id: string) => `cudaq-pulse-lab:${import.meta.env.BASE_URL}:${id}`;
const cancellations = typeof BroadcastChannel === "function"
  ? new BroadcastChannel(runLock("cancellations")) : undefined;
if (cancellations) cancellations.onmessage = ({ data }) => {
  if (typeof data === "string") active.get(data)?.abort();
};
const encoder = new TextEncoder();
const bytes = (text: string) => encoder.encode(text);
const previousTransmonScript = "routines/browser-python-mlir.py";
const previousTransmonRevision = "921d3bbdda5eb735d67eae358cc2e9bdc0438c00fe07062ba67044683845cdf4";

interface SourceFile {
  path: string;
  text: string;
  revision: string;
}

type FileRevision = { path: string; revision: string | null };
interface BrowserProposal {
  id: string;
  state: "prepared" | "applied";
  path: string;
  experiment_path: string;
  base_revision: string;
  applied_revision?: string;
  created_at: number;
  summary: string;
  diff: string;
  recipe?: Recipe;
  visual_program?: ReturnType<typeof parseGraph>;
  preflight: { target: string; backend: string; point_count: number; check: string };
  checked: FileRevision[];
  change: SourceFile;
}

interface UserWorkspace extends WorkspaceEntry {
  default_recipe?: string;
  preferred_recipe?: string;
}

interface BrowserPoint extends EnginePoint {
  index: number;
  point: Record<string, unknown>;
  display_point: Record<string, AxisValue>;
}

interface BrowserRun {
  status: BrowserStatus;
  input_revision: string;
  source: SourceFile;
  recipe: SourceFile;
  pythonScript?: SourceFile;
  capture?: { key: string; files: RecordedSourceInput[] };
  python_capture?: PythonCaptureProvenance;
  profile?: SourceFile;
  inventory?: SourceFile;
  composition?: SourceFile;
  graph?: SourceFile;
  sourceLink?: SourceFile;
  visual?: Pick<VisualLink, "path" | "revision" | "source"> & { link: string };
  engine: EngineRequest;
  displayed: Array<Record<string, AxisValue>>;
  results: BrowserPoint[];
}

type ArchivedIq = Omit<IqRecording, "artifact"> & { id: string; artifact_size: number; artifact_revision: string };

type BrowserStatus = SweepRun & { point_index?: number; editor_draft?: boolean };
type BrowserRecipe = Recipe & {
  python_capture?: PythonCaptureProvenance & { mlir_revision: string; settings?: PythonCaptureSettings };
};
export interface BrowserDeviceProfile {
  path: string;
  name?: string;
  format: string;
  carriers: number[];
}

interface BrowserDeviceMode {
  carrier: number;
  levels: number;
  driveScale?: number;
}
interface BrowserCalibration {
  id: string; parameter: string; target: string; backend: string; status: "proposed" | "promoted";
  created_at: number; promoted_at?: number; run_id: string; recipe_revision: string; base_revision?: string;
  analysis: ReturnType<typeof analyzePoints>;
}

function fail(message: string, code = "invalid_request"): never {
  throw new PulseRpcError(message, code);
}

function calibrationOptions(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) fail(`${label} must be a JSON object.`);
  return value as Record<string, unknown>;
}

function projectPath(path: unknown): string {
  if (!isWorkspacePath(path)) fail("Choose a project-relative file path.");
  return path;
}

async function revision(text: string) {
  const hash = await crypto.subtle.digest("SHA-256", bytes(text));
  return Array.from(new Uint8Array(hash), value => value.toString(16).padStart(2, "0")).join("");
}

async function file(path: string, text: string): Promise<SourceFile> {
  if (text.includes("\0") || /\p{Surrogate}/u.test(text)) fail("Workspace files must contain readable UTF-8 text.");
  if (utf8ByteLength(text) > 2 * 1024 * 1024) fail("Workspace files can contain at most 2 MiB.", "too_large");
  return { path, text, revision: await revision(text) };
}

function sourceInput(input: SourceFile): RecordedSourceInput {
  return { path: input.path, revision: input.revision, size: utf8ByteLength(input.text) };
}

function captureKey(source: SourceFile) {
  return `source-capture/${source.revision}/${source.path}`;
}

async function capturedSources(value: unknown): Promise<SourceFile[]> {
  if (value === undefined) return [];
  if (!Array.isArray(value) || !value.length || value.length > 36) {
    fail("A source capture can contain 1 to 36 files.");
  }
  const paths = new Set<string>();
  let size = 0;
  const inputs = value.map(item => {
    const input = calibrationOptions(item, "Captured source");
    const path = projectPath(input.path);
    if (path.includes(String.fromCharCode(127)) || utf8ByteLength(path) > 512) {
      fail("Captured sources require a readable project-relative path.");
    }
    if (paths.has(path)) fail(`Duplicate captured source: ${path}.`);
    paths.add(path);
    if (typeof input.text !== "string" || /\p{Surrogate}/u.test(input.text)) {
      fail(`Captured source must be UTF-8 text: ${path}.`);
    }
    size += utf8ByteLength(input.text);
    return { path, text: input.text };
  });
  if (size > 6 * 1024 * 1024) fail("Captured source files can contain at most 6 MiB in total.", "too_large");
  for (const path of paths) {
    for (let slash = path.indexOf("/"); slash !== -1; slash = path.indexOf("/", slash + 1)) {
      if (paths.has(path.slice(0, slash))) fail("A captured source file conflicts with a folder of the same name.");
    }
  }
  return Promise.all(inputs.map(input => file(input.path, input.text)));
}

let seeded: Promise<void> | undefined;
const unavailableStarterFiles = new Set<string>();
type SharedOpening = { shared?: string; share_error?: string; shared_failure?: SharedFailure };
let sharedOpening: { link: string; result: Promise<SharedOpening> } | undefined;
const starterPacks = new Map<string, Promise<Record<string, string> | undefined>>();

function starterFiles(project: typeof catalog[number]) {
  return [
    ...project.files.map(path => ({ path, asset: project.directory + path })),
    ...(project.starter === "transmons" ? browserPythonExampleAssets : []),
    ...project.deviceFiles.map(name => ({ path: `devices/${name}`, asset: `sdk-devices/${project.starter}/${name}` })),
    { path: starterCompositionPath, asset: `sdk-devices/${project.starter}/${starterCompositionFile}` },
    ...project.pythonRoutines.map(name => ({
      path: `routines/${name}.py`,
      asset: `sdk-sources/${project.starter}/${name}.py`,
    })),
    ...starterPythonExamplePaths(project.starter).map(path => ({ path, asset: `sdk-sources/${project.starter}/${path}` })),
  ];
}

function starterAssetUrl(asset: string) {
  return new URL("starter/" + asset, new URL(import.meta.env.BASE_URL, location.href));
}

function isStarterResponse(response: Response) {
  // A development server or static host may serve its app shell with status 200.
  return response.ok && !/^text\/html\b/i.test(response.headers?.get("content-type") ?? "");
}

function starterPack(project: typeof catalog[number]) {
  const family = project.starter;
  let pack = starterPacks.get(family);
  if (!pack) {
    pack = fetch(starterAssetUrl(`packs/${family}.json`))
      .then(response => isStarterResponse(response) ? response.json() as Promise<Record<string, string>> : undefined)
      .catch(() => undefined)
      .then(loaded => {
        if (!loaded) starterPacks.delete(family);
        return loaded;
      });
    starterPacks.set(family, pack);
  }
  return pack;
}

async function readStarterAsset({ path, asset }: { path: string; asset: string }, pack?: Record<string, string>) {
  let text = pack?.[asset];
  if (typeof text !== "string") {
    const response = await fetch(starterAssetUrl(asset));
    if (isStarterResponse(response)) text = await response.text();
  }
  if (typeof text !== "string" || /^\s*<(?:!doctype|html)\b/i.test(text)) {
    fail(`The public lab is missing ${path}.`, "starter_unavailable");
  }
  return file(path, text);
}

function seed() {
  seeded ??= (async () => {
    if (!starter) return;
    const saved = new Set(await store.keys("file/"));
    const missing = starterFiles(starter).filter(({ path }) => !saved.has(path));
    unavailableStarterFiles.clear();
    if (!missing.length) return;
    const pack = await starterPack(starter);
    const prepared = await Promise.allSettled(missing.map(input => readStarterAsset(input, pack)));
    const files = prepared.flatMap((result, index) => {
      if (result.status === "fulfilled") return [result.value];
      unavailableStarterFiles.add(missing[index].path);
      return [];
    });
    if (files.length) await store.seedFiles(files);
    if (unavailableStarterFiles.size) seeded = undefined;
  })().catch(error => {
    seeded = undefined;
    throw error;
  });
  return seeded;
}

function sharedExperimentLink() {
  const query = location.hash.split("?")[1]?.split("#")[0];
  return new URLSearchParams(query).get("share");
}

async function openSharedExperiment(link: string | null) {
  if (!link) {
    sharedOpening = undefined;
    return {};
  }
  if (sharedOpening?.link !== link) {
    const opened = link === starterExampleShare ? openBundledStarter().then(shared => ({ shared }))
      : Promise.resolve().then(() => importDocument(decodeShare(link)));
    const result = opened.then(({ shared, failure }: { shared: string; failure?: SharedFailure }) =>
      ({ shared, ...(failure && { shared_failure: failure }) }))
      .catch(error => ({ share_error: error instanceof Error ? error.message : "Unable to open the shared experiment." }));
    sharedOpening = { link, result };
  }
  return sharedOpening.result;
}

async function bundledStarterInputs(project: typeof catalog[number]) {
  const files = new Map(starterFiles(project).map(asset => [asset.path, asset]));
  const pack = await starterPack(project);
  const asset = (path: unknown) => {
    const entry = typeof path === "string" ? files.get(path) : undefined;
    if (!entry) fail("A bundled starter input is unavailable.", "starter_unavailable");
    return readStarterAsset(entry, pack);
  };
  const saved = await asset(project.default_recipe);
  const recipe = recipeFrom(saved);
  const { backend, routine } = recipe;
  const options = routine?.options;
  if (backend !== "simulator" || routine?.kind !== "mlir" || !routine.source.endsWith(".mlir") ||
      "dependencies" in routine || options?.compile_only || options?.control_composition !== undefined) {
    fail("The published starter needs a self-contained simulation recipe.", "starter_unavailable");
  }
  const [source, target, inventory] = await Promise.all([
    asset(routine.source), asset(options?.target_profile), asset(options?.device_profile),
  ]);
  const inputs = [saved, source, target, inventory];
  const portable: PortableExperiment = {
    format: "cudaq-pulse.lab.experiment/1", recipe, source: source.text, target: target.text, inventory: inventory.text,
  };
  return { inputs, portable };
}

function matchesStarterInputs(expected: SourceFile[], actual: Array<SourceFile | undefined>) {
  return expected.every(({ path, revision, text }, index) => {
    const input = actual[index];
    return input !== undefined && input.path === path && input.revision === revision && input.text === text;
  });
}

async function openBundledStarter() {
  if (!starter) fail("Choose the starter workspace from the published experiment link.", "starter_unavailable");
  const bundled = await bundledStarterInputs(starter);
  const current = await Promise.all(bundled.inputs.map(input => store.get<SourceFile>("file/" + input.path)));
  return matchesStarterInputs(bundled.inputs, current) ? starter.default_recipe : importBundle(JSON.stringify(bundled.portable));
}

async function read(path: unknown): Promise<SourceFile> {
  const name = projectPath(path);
  const saved = await store.get<SourceFile>("file/" + name);
  if (saved) return saved;
  if (unavailableStarterFiles.has(name)) fail(`The starter file ${name} could not be loaded. Try again.`, "starter_unavailable");
  return fail(`Workspace file unavailable: ${name}.`, "not_found");
}

async function write(path: unknown, text: unknown, expected: unknown) {
  const name = projectPath(path);
  if (typeof text !== "string") fail("Workspace file content must be text.");
  const next = await file(name, text);
  return store.update<SourceFile>("file/" + name, saved => {
    if ((saved?.revision ?? null) !== (expected ?? null)) fail(`${name} changed. Reload the saved file before applying your edit.`, "conflict");
    return next;
  });
}

function visualPath(value: unknown) {
  const path = projectPath(value);
  if (!path.endsWith(graphExtension)) fail("Visual programs use the .pulse.json extension.", "visual_path");
  return path;
}

async function verifyGeneratedSource(params: Record<string, unknown>) {
  const graph = await read(visualPath(params.path));
  const graphConflict = () => fail("The visual program changed. Reload it before generating source.", "conflict");
  if (graph.revision !== params.revision) graphConflict();
  const context = await visualContext(graph.path, params.recipe_path);
  const emitted = emitProfileGraph(params.language, parseGraph(graph.text), context.options, context.profile);
  const path = projectPath(params.source || emitted.suggested_path);
  if (!path.endsWith(".mlir")) fail("Generated Pulse MLIR source requires a .mlir path.", "visual_source_path");
  const [current, link] = await Promise.all([
    store.get<SourceFile>("file/" + path), store.get<SourceFile>("file/" + sourceLinkPath(path)),
  ]);
  const linked = current && link ? matchingVisualLink(link.text, current) : undefined;
  const review = { ...emitted, path, visual_path: graph.path, visual_revision: graph.revision,
    current_revision: current?.revision ?? null, linked: linked?.path === graph.path,
    target_revision: context.revision,
    diff: unifiedVisualDiff(path, current?.text ?? "", emitted.text) };
  return { graph, graphConflict, context, review };
}

async function materializeVisual(params: Record<string, unknown>) {
  const { graph, graphConflict, context, review } = await verifyGeneratedSource(params);
  const sourceConflict = () => fail("The source exists or changed. Review the source diff before replacing it.", "conflict");
  const targetConflict = () => fail("The experiment or its profile changed. Review the generated source again.", "conflict");
  if ((params.source_revision ?? null) !== review.current_revision) sourceConflict();
  if (review.target_revision !== (params.target_revision ?? null)) targetConflict();
  const source = await file(review.path, review.text);
  const map = await file(sourceLinkPath(source.path), JSON.stringify(visualLink(review, graph, source), null, 2) + "\n");
  await store.writeFiles([
    { path: graph.path, revision: graph.revision, conflict: graphConflict },
    { path: source.path, revision: review.current_revision, conflict: sourceConflict },
    ...context.files.map(input => ({ path: input.path, revision: input.revision, conflict: targetConflict })),
  ], [source, map]);
  return { ...review, ...source, linked: true };
}

function deviceProfile(saved: Pick<SourceFile, "path" | "text">): BrowserDeviceProfile | undefined {
  if (!saved.path.toLowerCase().endsWith(".json")) return;
  try {
    const target = parseTargetProfile(JSON.parse(saved.text));
    if (!target) return;
    return { path: saved.path, name: target.name, format: target.format,
      carriers: (target.carriers ?? []).map(item => item.id).filter(id => typeof id === "number") };
  } catch { return undefined; }
}

async function deviceInventory(path: unknown, profile?: SourceFile) {
  if (path === undefined || (profile && path === profile.path)) return undefined;
  const saved = await read(path);
  if (!deviceProfile(saved)) fail("Choose a saved CUDA-Q Pulse system or target JSON for the physical device.");
  return saved;
}

function toneReference(document?: Record<string, unknown>) {
  const frequencies = Array.isArray(document?.qudits)
    ? document.qudits.map((row: { frequency_hz?: unknown } | null) => row?.frequency_hz) : [];
  const ownsFrequency = frequencies.length > 0 && frequencies.every(value => value == null);
  return {
    own_carrier: typeof document?.own_carrier === "boolean" ? document.own_carrier : ownsFrequency,
    frequency_frame: frequencies.some(value => value != null && typeof value === "object") ? "shared_reference" : undefined,
  };
}

async function composedOptions(document: unknown, settings: Record<string, unknown>, profile?: SourceFile, inventory = profile) {
  if (!supportsControlComposition) {
    fail("Control composition requires a Pulse Lab build with the browser Python runtime.", "capability_unavailable");
  }
  const derived = await deriveElectronics(document);
  const profileDocument = profile && JSON.parse(profile.text) as Record<string, unknown>;
  const target = profileDocument && parseTargetProfile(profileDocument);
  const fallback = typeof settings.clock_ghz === "number" ? settings.clock_ghz : target?.clockGHz;
  const control = compositionControls(derived.control_system, fallback);
  const carriers = [...new Set(control.control_attributes.lines.map(line => line.qudit))].sort((a, b) => a - b);
  const device = inventory && deviceProfile(inventory);
  if (device && carriers.some(carrier => !device.carriers.includes(carrier))) {
    fail("The rack contains carriers that are absent from the selected device profile.");
  }
  const control_system = { ...derived.control_system, controllers: derived.control_system.controllers?.map(limits => ({ limits })) };
  const options = { ...toneReference(profileDocument), ...settings, ...control, control_system };
  if (control.controller_sample_rates_ghz) delete options.sample_rate_ghz;
  else delete options.controller_sample_rates_ghz;
  if (!control.shared_drive_lines) delete options.shared_drive_lines;
  if (!control.shared_readout_lines) delete options.shared_readout_lines;
  return { derived, carriers, control, options };
}

async function compositionFile(path: unknown) {
  const name = projectPath(path);
  if (!name.endsWith(compositionExtension)) fail("Choose a saved .electronics.json composition.");
  return read(name);
}

function compositionDocument(saved: SourceFile): unknown {
  try { return JSON.parse(saved.text.replace(/^\uFEFF/, "")); }
  catch { return fail("The saved control composition must be valid JSON."); }
}

async function previewComposition(params: Record<string, unknown>) {
  const saved = typeof params.recipe_path === "string" ? await read(params.recipe_path) : undefined;
  const recipe = saved && recipeFrom(saved);
  const settings = recipe?.routine.options ?? {};
  const profile = typeof settings.target_profile === "string" ? await read(settings.target_profile) : undefined;
  const inventory = await deviceInventory(settings.device_profile, profile);
  const { derived, carriers, control } = await composedOptions(params.document, settings, profile, inventory);
  const program = "module { func.func @main() { return } }";
  const [compiled] = await runEngine({ action: "compile", source: program, entry: "main", points: [{}],
    options: { ...control, place_qudits: false, carriers: carriers.length ? carriers : [0] } }, new AbortController().signal);
  const mlir = compiled?.artifacts?.scheduled_mlir;
  if (!mlir) fail("The browser compiler returned no control system MLIR.");
  return { ...derived, device: { name: recipe?.target ?? "Composed control system", clock_ghz: control.clock_ghz, carriers },
    mlir };
}

async function attachComposition(params: Record<string, unknown>) {
  const [recipeFile, composition] = await Promise.all([read(params.path), compositionFile(params.composition)]);
  if (params.revision !== recipeFile.revision) fail("The experiment changed. Reload it before attaching a composition.", "conflict");
  if (params.composition_revision !== undefined && params.composition_revision !== composition.revision) {
    fail("The saved composition changed. Reopen it before attaching.", "conflict");
  }
  const recipe = recipeFrom(recipeFile);
  const options = { ...recipe.routine.options, control_composition: composition.path };
  const updated = { ...recipe, routine: { ...recipe.routine, options } };
  const validated = await plan(updated, undefined, undefined, composition);
  await runEngine({ action: "compile", target: recipe.target, points: validated.points.slice(0, 1),
    source: validated.emitted?.text ?? validated.source.text, entry: validated.emitted?.entry ?? recipe.routine.entry,
    options: validated.options }, new AbortController().signal);
  const next = await file(recipeFile.path, JSON.stringify(updated, null, 2) + "\n");
  const inputs = [recipeFile, composition, validated.source, validated.profile, validated.inventory]
    .filter((input): input is SourceFile => input !== undefined);
  await store.writeFiles(inputs.map(({ path, revision }) => ({ path, revision,
    conflict: () => fail(`${path} changed during validation. Reload it before attaching the composition.`, "conflict"),
  })), [next]);
  return { ...next, recipe: updated };
}

function emitProfileGraph(language: unknown, program: unknown, settings: Record<string, unknown>, profile?: SourceFile) {
  const document = profile && JSON.parse(profile.text) as Record<string, unknown>;
  const target = document && parseTargetProfile(document);
  const options = { ...settings };
  if (target) {
    const carriers = parseVisualChannels(program).flatMap(channel => channel.carriers ?? [])
      .filter((id): id is number => typeof id === "number" && id <= 1_000_000);
    const span = Math.max(-1, ...carriers) + 1;
    const channels = new Map(target.carriers?.map(carrier => [carrier.id, carrier] as const));
    if (carriers.some(carrier => !channels.has(carrier))) fail("The selected device profile does not contain every graph carrier.");
    if (settings.drive_frequencies_hz === undefined) {
      options.drive_frequencies_hz = Array.from({ length: span }, (_, id) => channels.get(id)?.frequencyHz ?? 0);
    }
    if (settings.readout_frequencies_hz === undefined) {
      options.readout_frequencies_hz = Array.from({ length: span }, (_, id) => channels.get(id)?.readoutFrequencyHz ?? 0);
    }
  }
  const controlSystem = document?.control_system as { links?: unknown } | undefined;
  const areaDrives = linearAreaDrives(document);
  if (options.area_drives !== undefined) {
    for (const [carrier, override] of Object.entries(calibrationOptions(options.area_drives, "Area drive calibrations"))) {
      if (!/^(0|[1-9]\d*)$/.test(carrier) || Number(carrier) > 2147483647) fail("Area drive calibrations need physical carrier IDs.");
      areaDrives[carrier] = {
        ...areaDrives[carrier] as object | undefined, ...calibrationOptions(override, `Drive calibration q${carrier}`),
      };
    }
  }
  const emitted = emitGraph(language, program, { clock_ghz: target?.clockGHz,
    gate_calibrations: document?.gate_calibrations, line_tones: document?.line_tones,
    derived_numeric: document?.derived_numeric, ...toneReference(document),
    control_system: controlSystem, classical_links: controlSystem?.links, ...options, area_drives: areaDrives });
  const resolved = { ...emitted.routine_options, ...options };
  if (emitted.routine_options.place_qudits === false) resolved.place_qudits = false;
  if (emitted.routine_options.classical_handlers) {
    resolved.classical_handlers = { ...emitted.routine_options.classical_handlers as object,
      ...options.classical_handlers as object | undefined };
  }
  return { ...emitted, routine_options: resolved };
}

async function visualContext(graphPath: unknown, recipePath: unknown) {
  const saved = typeof recipePath === "string" ? await read(recipePath) : undefined;
  const routine = saved && recipeFrom(saved).routine;
  if (!saved || routine?.kind !== "visual" || routine.source !== graphPath) {
    return { options: {}, profile: undefined, files: [] as SourceFile[], revision: null };
  }
  const { language: _language, visual_observations: _observations, ...settings } = routine.options ?? {};
  const profile = typeof settings.target_profile === "string" ? await read(settings.target_profile) : undefined;
  if (profile && !deviceProfile(profile)) fail("Choose a saved CUDA-Q Pulse target profile for this graph.");
  const inventory = await deviceInventory(settings.device_profile, profile);
  const composition = settings.control_composition === undefined ? undefined : await compositionFile(settings.control_composition);
  const options = composition ? (await composedOptions(compositionDocument(composition), settings, profile, inventory)).options : settings;
  const files = [saved, profile, inventory, composition].filter((input): input is SourceFile => input !== undefined);
  return { options, profile, files,
    revision: await revision(files.map(input => input.revision).join("")) };
}

function simulatorOptions(options: Record<string, unknown>, value: unknown) {
  if (!Array.isArray(value) || !value.length) fail("Choose at least one simulation carrier.");
  const modes = new Set<number>();
  const rows: BrowserDeviceMode[] = [];
  let dimension = 1;
  for (const mode of value) {
    const { carrier, levels, driveScale } = (mode ?? {}) as Partial<BrowserDeviceMode>;
    if (typeof carrier !== "number" || !Number.isSafeInteger(carrier) || carrier < 0 || modes.has(carrier)) {
      fail("Simulation carriers must be distinct nonnegative integers.");
    }
    if (carrier >= 1024 * 1024) fail("This carrier index exceeds the workspace file size limit for simulation settings.");
    if (typeof levels !== "number" || !Number.isSafeInteger(levels) || levels < 1 || !Number.isSafeInteger(dimension * levels) || dimension * levels > 81) {
      fail("Use positive integer level counts with a combined register dimension of at most 81.");
    }
    if (driveScale !== undefined && (typeof driveScale !== "number" || !Number.isFinite(driveScale))) fail("Drive scales must be finite numbers.");
    dimension *= levels;
    modes.add(carrier);
    rows.push({ carrier, levels, driveScale });
  }
  const hasScale = rows.some(row => row.driveScale !== undefined);
  if (hasScale && rows.some(row => row.driveScale === undefined)) fail("Enter a drive scale for each mode, or leave all drive scales blank to use the MLIR settings.");

  const levelCounts: number[] = Array.isArray(options.level_counts) ? [...options.level_counts] : [];
  const driveScales: number[] = Array.isArray(options.drive_scale_rad_per_ns) ? [...options.drive_scale_rad_per_ns] : [];
  for (const { carrier, levels, driveScale } of rows) {
    while (levelCounts.length <= carrier) levelCounts.push(1);
    levelCounts[carrier] = levels;
    if (driveScale !== undefined) {
      while (driveScales.length <= carrier) driveScales.push(1);
      driveScales[carrier] = driveScale;
    }
  }
  options.modes = [...modes];
  options.level_counts = levelCounts;
  if (hasScale) options.drive_scale_rad_per_ns = driveScales;
  else delete options.drive_scale_rad_per_ns;
}

async function configureDevice(params: Record<string, unknown>) {
  const saved = await read(params.path);
  if (params.revision !== saved.revision) fail("The experiment changed. Reload its device settings before saving.", "conflict");
  const recipe = recipeFrom(saved);
  const options = { ...recipe.routine.options };
  if (params.profile === null) delete options.target_profile;
  else if (params.profile !== undefined) {
    const profile = await read(params.profile);
    if (!deviceProfile(profile)) fail("Choose a saved CUDA-Q Pulse system or target profile.");
    options.target_profile = profile.path;
  }
  if (params.modes !== undefined) simulatorOptions(options, params.modes);
  const updated = { ...recipe, routine: { ...recipe.routine, options } };
  await plan(updated);
  return { ...await write(saved.path, JSON.stringify(updated, null, 2) + "\n", saved.revision), recipe: updated };
}

async function prepareBundle(payload: string, capture?: SourceFile[], suffix = "", settings?: PythonCaptureSettings) {
  const portable = portableExperiment(JSON.parse(payload));
  const inputs = capture?.length ? JSON.stringify(capture.map(({ path, revision }) => [path, revision])) : "";
  const hash = (await revision(inputs || suffix ? `${payload}\0${inputs}${suffix}` : payload)).slice(0, 16);
  const extension = portable.recipe.routine.kind === "visual" ? graphExtension : ".mlir";
  const sourcePath = `routines/shared-${hash}${extension}`;
  const targetPath = `devices/shared-${hash}.json`;
  const inventoryPath = `devices/shared-${hash}-inventory.json`;
  const compositionPath = `devices/shared-${hash}${compositionExtension}`;
  const recipePath = `experiments/shared-${hash}.lab.json`;
  const options = { ...portable.recipe.routine.options };
  if (portable.inventory !== undefined) options.device_profile = inventoryPath;
  else delete options.device_profile;
  delete options.system_file;
  if (portable.target !== undefined) options.target_profile = targetPath;
  else delete options.target_profile;
  if (portable.electronics !== undefined) options.control_composition = compositionPath;
  else delete options.control_composition;
  const source = await file(sourcePath, portable.source);
  const recipe: BrowserRecipe = {
    ...portable.recipe, routine: { ...portable.recipe.routine, source: sourcePath, options },
    python_capture: portable.python_capture && { ...portable.python_capture, mlir_revision: source.revision,
      ...(settings && { settings }) },
  };
  const target = portable.target === undefined ? undefined : await file(targetPath, portable.target);
  const inventory = portable.inventory === undefined ? undefined : await file(inventoryPath, portable.inventory);
  const composition = portable.electronics === undefined ? undefined : await file(compositionPath, portable.electronics);
  const validated = await plan(recipe, source, target, composition, inventory);
  const saved = await file(recipePath, JSON.stringify(recipe, null, 2) + "\n");
  return { recipePath, source, saved, validated,
    files: [source, target, inventory, composition, saved].filter((input): input is SourceFile => !!input) };
}

async function importBundle(payload: string, sources?: unknown, settings?: unknown) {
  const captured = await capturedSources(sources);
  const checked = settings === undefined ? undefined : captureSettings(settings, captured);
  // Preserve local edits, while reusing an unedited copy of this bundle when one exists.
  for (let attempt = 0; ; attempt++) {
    const prepared = await prepareBundle(payload, captured, attempt ? `\0${attempt}` : "", checked);
    const saved = await store.seedFiles(prepared.files, {
      requireMatch: true,
      capture: captured.length ? { key: captureKey(prepared.source), value: captured } : undefined,
    });
    if (saved) return prepared.recipePath;
  }
}

function captureSettings(value: unknown, captured: SourceFile[]): PythonCaptureSettings {
  if (!validCaptureSettings(value, new Set(captured.map(({ path }) => path)))) {
    fail("The Python capture settings must name the captured sources.");
  }
  return value;
}

/**
 * Import an experiment bundle or a shared experiment. A shared Python
 * experiment is captured again here from its source, so it opens with the
 * Pulse MLIR this Lab makes of it.
 */
async function importDocument(payload: string): Promise<{ shared: string; failure?: SharedFailure }> {
  const document = JSON.parse(payload);
  if (document?.format !== "cudaq-pulse.lab.share/2") return { shared: await importBundle(payload) };
  const shared = sharedExperiment(document);
  const { experiment, python, failure } = shared;
  if (!python) return { shared: await importBundle(JSON.stringify(experiment)), failure };
  const files = new Map(python.files.map(({ path, text }) => [path, text]));
  const { settings } = python;
  const { captureBrowserPython } = await import("./pythonCapture");
  const captured = await captureBrowserPython({
    source: files.get(settings.path)!, path: settings.path,
    device: settings.device === undefined ? undefined : files.get(settings.device),
    inventory: settings.inventory === undefined ? undefined : files.get(settings.inventory),
    bindings: settings.bindings, recipe: settings.recipe,
  }, AbortSignal.timeout(60_000), files);
  const sent = experiment.python_capture?.source_revision;
  if (sent && captured.experiment.python_capture?.source_revision !== sent) {
    fail("The shared Python source does not match the capture it was shared from.");
  }
  const reopened: PortableExperiment = { ...experiment, source: captured.experiment.source,
    python_capture: captured.experiment.python_capture };
  return { shared: await importBundle(JSON.stringify(reopened), python.files, settings), failure };
}

async function exportExperiment(path: unknown, includeStarter: boolean) {
  const saved = await read(path);
  const { python_capture: recorded, ...recipe } = recipeFrom(saved);
  const validated = await plan(recipe);
  const python_capture = pythonRevision(recorded, validated.source);
  let starter_workspace: string | undefined;
  if (includeStarter && starter?.default_recipe === saved.path && !recorded) {
    try {
      const { inputs } = await bundledStarterInputs(starter);
      if (matchesStarterInputs(inputs, [saved, validated.source, validated.profile, validated.inventory])) {
        starter_workspace = starter.id;
      }
    } catch { /* The complete experiment bundle remains available. */ }
  }
  const experiment: PortableExperiment = { format: "cudaq-pulse.lab.experiment/1", recipe,
    source: validated.source.text, target: validated.profile?.text, inventory: validated.inventory?.text,
    electronics: validated.composition?.text, ...(python_capture && { python_capture }) };
  return { saved, experiment, validated, recorded, starter_workspace };
}

/**
 * The shared form of the experiment at *path*: its Python source and capture
 * settings in place of its Pulse MLIR when it was captured from Python and the
 * source is kept, and the failure of its latest compile or run when that failed.
 */
async function shareExperiment(path: unknown) {
  const { saved, experiment, validated, recorded, starter_workspace } = await exportExperiment(path, true);
  const document: SharedExperiment = { format: "cudaq-pulse.lab.share/2", experiment };
  const settings = recorded?.settings;
  if (experiment.python_capture && settings) {
    const captured = await store.get<SourceFile[]>(captureKey(validated.source));
    const kernel = captured?.find(input => input.path === settings.path);
    if (captured && kernel && validCaptureSettings(settings, new Set(captured.map(input => input.path))) &&
        await revision(kernel.text) === experiment.python_capture.source_revision) {
      const recipeAndDevices: SharedExperiment["experiment"] = { ...experiment };
      delete recipeAndDevices.source;
      document.experiment = recipeAndDevices;
      document.python = { settings, files: captured.map(({ path, text }) => ({ path, text })) };
    }
  }
  const runs = (await listRunSummaries()).filter(run => run.recipe_path === saved.path)
    .sort((a, b) => (b.created_at ?? "").localeCompare(a.created_at ?? ""));
  const latest = runs[0];
  if (latest?.status === "failed" && latest.error) {
    document.failure = { stage: latest.action === "compile" ? "compile" : "run", message: latest.error.slice(0, 8 * 1024) };
  }
  return { document, ...(starter_workspace && !document.failure && { starter_workspace }) };
}

function checkedBundle(payload: unknown): string {
  if (typeof payload !== "string" || utf8ByteLength(payload) > 5 * 1024 * 1024) fail("Choose a Pulse Lab bundle under 5 MiB.");
  return payload;
}

function requiredName(name: unknown): string {
  if (typeof name !== "string" || !name.trim()) fail("Enter a project name.");
  return name.trim();
}

function userWorkspaceKey(id: unknown): string {
  if (typeof id !== "string" || !/^project-[0-9a-f-]{36}$/.test(id)) fail("Choose a custom browser project.", "workspace_not_found");
  return "workspace/" + id;
}

async function prepareFolder(inputs: unknown, allowEmpty = false, preferred?: string) {
  if (!Array.isArray(inputs) || (!allowEmpty && !inputs.length)) fail("Choose a folder containing readable project files.");
  const files: SourceFile[] = [];
  const paths = new Set<string>();
  for (const input of inputs) {
    const expected = input as { path?: unknown; text?: unknown; revision?: unknown } | null;
    const path = projectPath(expected?.path);
    if (paths.has(path)) fail(`The folder contains the same project path twice: ${path}.`);
    if (typeof expected?.text !== "string") fail(`The file ${path} must be readable UTF-8 text.`);
    paths.add(path);
    const saved = await file(path, expected.text);
    if (expected.revision !== undefined && saved.revision !== expected.revision) {
      fail(`Workspace file does not match its saved revision: ${path}.`, "conflict");
    }
    files.push(saved);
  }
  const recipes = files.filter(input => {
    if (!input.path.endsWith(".lab.json")) return false;
    try {
      const recipe = recipeFrom(input);
      return (recipe.routine?.kind === "mlir" || recipe.routine?.kind === "visual" && recipe.routine.options?.language === "mlir") &&
        paths.has(recipe.routine.source) &&
        (!recipe.backend || recipe.backend === "simulator");
    } catch { return false; }
  });
  const project = files.find(input => input.path === "pulse-lab.json");
  let requested: unknown;
  try { requested = project && JSON.parse(project.text.replace(/^\uFEFF/, ""))?.default_recipe; }
  catch { /* A project can still be opened to repair its configuration. */ }
  const choice = preferred ?? (typeof requested === "string" ? requested : undefined);
  const recipePath = (recipes.find(input => input.path === choice) ?? recipes[0])?.path;
  const preferredRecipe = choice?.endsWith(".lab.json") && paths.has(choice) ? choice : undefined;
  return { files, recipePath, preferredRecipe };
}

const digest = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const jobKey = /^job\/[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/;
const capturedSourceKey = /^source-capture\/[a-f0-9]{64}\/(.+)$/s;
const object = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
const count = (value: unknown) => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const timestamp = (value: unknown) => typeof value === "string" && Number.isFinite(Date.parse(value));

async function checkSavedFile(value: unknown) {
  if (!object(value) || typeof value.text !== "string" || !digest(value.revision)) fail("A recorded workspace file is invalid.");
  const saved = await file(projectPath(value.path), value.text);
  if (saved.revision !== value.revision) fail(`Recorded workspace file does not match its revision: ${saved.path}.`, "conflict");
  return saved;
}

function checkRunStatus(value: unknown, key: string) {
  const axes = (value: unknown) => Array.isArray(value) && value.every(axis => object(axis) && typeof axis.name === "string");
  if (!object(value) || value.id !== key.slice(4) ||
      typeof value.status !== "string" || !["queued", "running", "succeeded", "failed", "cancelled", "interrupted"].includes(value.status) ||
      (value.action !== "run" && value.action !== "compile") || !count(value.point_count) || !count(value.completed_points) ||
      (value.created_at !== undefined && !timestamp(value.created_at)) ||
      !object(value.recipe) || typeof value.recipe.name !== "string" || typeof value.recipe.target !== "string" ||
      !axes(value.recipe.axes) || (value.axes !== undefined && !axes(value.axes)) ||
      !object(value.recipe.routine) || typeof value.recipe.routine.kind !== "string") {
    fail("The workspace bundle contains an invalid browser run.");
  }
  projectPath(value.recipe_path);
}

async function restoredHistory(records: WorkspaceRecord[]) {
  const entries = new Map(records.map(({ key, value }) => [key, value]));
  if (entries.size !== records.length) fail("The workspace history contains duplicate records.");
  const restored: WorkspaceRecord[] = [];
  for (const { key, value } of records) {
    if (jobKey.test(key)) {
      const run = value as BrowserRun | null;
      checkRunStatus(run?.status, key);
      if (!run || !digest(run.input_revision) || !object(run.engine) || typeof run.engine.source !== "string" ||
          (run.python_capture !== undefined && !validPythonCapture(run.python_capture)) ||
          !Array.isArray(run.engine.points) || !Array.isArray(run.displayed) || !Array.isArray(run.results) ||
          run.results.some(point => !object(point) || !count(point.index) || !object(point.point) ||
            !object(point.display_point) || (point.artifacts !== undefined &&
              (!object(point.artifacts) || Object.values(point.artifacts).some(text => typeof text !== "string"))))) {
        fail("The workspace bundle contains an invalid browser run.");
      }
      await Promise.all([run.source, run.recipe, ...[run.pythonScript, run.profile, run.inventory, run.composition, run.graph, run.sourceLink]
        .filter(input => input !== undefined)].map(checkSavedFile));
      if (run.status.recipe_path !== run.recipe.path || run.status.recipe_revision !== run.recipe.revision) {
        fail("The workspace bundle contains a run with mismatched recipe inputs.");
      }
      if (run.capture) {
        const files = entries.get(run.capture.key);
        if (typeof run.capture.key !== "string" || !run.capture.key.startsWith("source-capture/") ||
            !Array.isArray(files) || !Array.isArray(run.capture.files) || run.capture.files.some(input =>
          !files.some(file => file?.path === input?.path && file?.revision === input?.revision))) {
          fail("The workspace bundle is missing captured inputs for a browser run.");
        }
      }
      restored.push({ key, value: interruptedRun(run) });
    } else if (capturedSourceKey.test(key)) {
      projectPath(key.match(capturedSourceKey)?.[1]);
      if (!Array.isArray(value) || !value.length || value.length > 36) fail("The workspace bundle contains invalid captured sources.");
      await Promise.all(value.map(checkSavedFile));
      restored.push({ key, value });
    } else if (/^archive\/iq-[a-f0-9]{32}$/.test(key)) {
      const recording = value as ArchivedIq | null;
      const id = key.slice("archive/".length);
      const artifact = entries.get("archive-artifact/" + id);
      if (!recording || !object(artifact) || recording.id !== id ||
          typeof artifact.text !== "string" || !digest(recording.artifact_revision) ||
          recording.artifact_revision !== artifact.revision || recording.artifact_size !== utf8ByteLength(artifact.text) ||
          !object(recording.origin) || typeof recording.origin.id !== "string" || !digest(recording.origin.input_revision) ||
          typeof recording.origin.name !== "string" || typeof recording.origin.target !== "string" ||
          !timestamp(recording.origin.created_at) || recording.origin.adapter !== "python" ||
          !object(recording.point) || !count(recording.point.index) || !object(recording.point.point) ||
          !object(recording.point.display_point) || !object(recording.point.metrics)) {
        fail("The workspace bundle contains an incomplete I/Q recording.");
      }
      restored.push({ key, value });
    } else if (/^archive-artifact\/iq-[a-f0-9]{32}$/.test(key)) {
      if (!object(value) || typeof value.text !== "string" || !digest(value.revision) ||
          !entries.has("archive/" + key.slice("archive-artifact/".length)) || utf8ByteLength(value.text) > 2 * 1024 * 1024 ||
          !decodeIqSamples(value.text) || await revision(value.text) !== value.revision) {
        fail("The workspace bundle contains an invalid I/Q artifact.");
      }
      restored.push({ key, value });
    } else if (key === "calibrations") {
      if (!Array.isArray(value) || value.some(entry => !object(entry) || typeof entry.id !== "string" ||
          typeof entry.parameter !== "string" || typeof entry.target !== "string" ||
          (entry.status !== "proposed" && entry.status !== "promoted") || typeof entry.run_id !== "string" ||
          !entries.has("job/" + entry.run_id) || !object(entry.analysis))) {
        fail("The workspace bundle contains an invalid calibration.");
      }
      restored.push({ key, value });
    } else {
      fail("The workspace bundle contains an unsupported browser history record.");
    }
  }
  return restored;
}

async function createWorkspace(params: Record<string, unknown>) {
  const name = requiredName(params.name);
  const id = "project-" + crypto.randomUUID();
  const transfer = params.mode === "workspace" ? readWorkspaceBundle(params.bundle) : undefined;
  const prepared: { files: SourceFile[]; recipePath?: string; preferredRecipe?: string } =
    transfer ? await prepareFolder(transfer.files, true, transfer.default_recipe) :
    params.mode === "folder" ? await prepareFolder(params.files) :
    params.mode === "bundle" ? await prepareBundle(checkedBundle(params.payload)) :
    params.mode === "blank" ? { files: [], recipePath: undefined } : fail("Choose how to initialize the browser workspace.");
  const workspace: UserWorkspace = { id, name, root: `browser/projects/${id}`, default_recipe: prepared.recipePath,
    preferred_recipe: prepared.preferredRecipe };
  const records = transfer?.history ? await restoredHistory(transfer.history) : [];
  const opening = transfer?.opening_run;
  if (opening) {
    const run = records.find(record => record.key === `job/${opening.id}`)?.value as BrowserRun | undefined;
    if (!run || run.status.action !== "run" || run.status.status !== "succeeded" ||
        opening.point !== undefined && !run.results.some(point => point.index === opening.point)) {
      fail("The workspace bundle is missing the selected recorded result.");
    }
  }
  await registry.createWorkspace(workspace, prepared.files, records);
  return workspace;
}

async function exportWorkspace(id: unknown) {
  let project: UserWorkspace;
  const currentStarter = starter?.id === id ? starter : undefined;
  if (currentStarter) await seed();
  else userWorkspaceKey(id);
  const { entry, files: snapshot, records } = await (currentStarter ? store.projectSnapshot<UserWorkspace, SourceFile>()
    : registry.projectSnapshot<UserWorkspace, SourceFile>(id as string));
  if (currentStarter) {
    project = currentStarter;
  } else {
    if (!entry) fail("This browser project was removed.", "workspace_not_found");
    project = entry;
  }
  const omitted: string[] = [];
  const files = snapshot.filter(saved => {
    if (saved.path.toLowerCase() === "pulse-lab.json") return false;
    if (isWorkspacePath(saved.path) && !saved.text.includes("\0") && !/\p{Surrogate}/u.test(saved.text)) return true;
    omitted.push(saved.path);
    return false;
  });
  const defaultRecipe = project.preferred_recipe ?? project.default_recipe;
  const bundle = readWorkspaceBundle({ format: workspaceFormat, name: project.name, files, ...(records.length && { history: records }),
    default_recipe: files.some(input => input.path === defaultRecipe) ? defaultRecipe : undefined });
  return { bundle, omitted };
}

async function exportRecordedRun(id: unknown, index: unknown) {
  const run = await getRun(id);
  if (run.status.action !== "run" || run.status.status !== "succeeded") fail("Choose a completed simulation run.");
  const point = index ?? run.results[0]?.index;
  if (point !== undefined && !run.results.some(result => result.index === point)) fail("Choose a recorded result point.");
  const files = [run.recipe, run.graph, run.source, run.profile, run.inventory, run.composition, run.sourceLink, run.pythonScript]
    .filter((input): input is SourceFile => input !== undefined);
  const history: WorkspaceRecord[] = [{ key: `job/${run.status.id}`, value: run }];
  if (run.capture) {
    const sources = await store.get<SourceFile[]>(run.capture.key);
    if (!sources) fail("The captured source inputs for this recording are unavailable.");
    history.push({ key: run.capture.key, value: sources });
  }
  const bundle = readWorkspaceBundle({
    format: workspaceFormat,
    name: `${run.status.recipe.name} · Recorded run`,
    files: [...new Map(files.map(input => [input.path, input])).values()],
    default_recipe: run.recipe.path,
    history,
    opening_run: { id: run.status.id, point },
  });
  const text = JSON.stringify(bundle);
  if (utf8ByteLength(text) > recordedRunTransferLimit) {
    fail("This recording exceeds the 32 MiB bundle limit. Use the individual output downloads for this run.", "too_large");
  }
  return text;
}

function recipeFrom(saved: SourceFile): BrowserRecipe {
  try { return JSON.parse(saved.text.replace(/^\uFEFF/, "")) as BrowserRecipe; }
  catch { return fail(`${saved.path} must contain a JSON experiment.`); }
}

function pythonRevision(capture: BrowserRecipe["python_capture"], source: SourceFile) {
  if (!capture || capture.mlir_revision !== source.revision || !validPythonCapture(capture)) return;
  const { source_revision, device_revision, imports, cpython, pyodide, packed_schema } = capture;
  return { source_revision, device_revision, imports, cpython, pyodide, packed_schema };
}

const scales: Record<string, number> = {
  Hz: 1, kHz: 1e3, MHz: 1e6, GHz: 1e9,
  ns: 1, us: 1e3, "µs": 1e3, ms: 1e6, s: 1e9,
  rad: 1, cycles: 1,
};

function axisSamples(axis: SweepAxis): AxisValue[] {
  if (axis.spacing === "values") {
    if (!axis.values?.length || axis.values.length > 10_000 || new Set(axis.values).size !== axis.values.length) {
      fail(`Choose distinct values for ${axis.name}.`);
    }
    return axis.values;
  }
  const { start, stop, count } = axis;
  if (typeof start !== "number" || typeof stop !== "number" || !Number.isFinite(start) || !Number.isFinite(stop) ||
      count === undefined || !Number.isInteger(count) || count < 1 || count > 10_000 ||
      (count === 1 ? start !== stop : start === stop)) fail(`Enter valid sweep bounds for ${axis.name}.`);
  if (axis.spacing === "log" && (start <= 0 || stop <= 0)) fail(`Choose positive log bounds for ${axis.name}.`);
  return Array.from({ length: count }, (_, index) => {
    if (index === 0) return start;
    if (index === count - 1) return stop;
    const fraction = index / (count - 1);
    return axis.spacing === "log" ? Math.exp(Math.log(start) * (1 - fraction) + Math.log(stop) * fraction)
      : start * (1 - fraction) + stop * fraction;
  });
}

function samplingOptions(recipe: Recipe, options: Record<string, unknown>) {
  const nested = options.simulation;
  if (nested !== undefined && (!nested || typeof nested !== "object" || Array.isArray(nested))) fail("Choose a simulation settings object.");
  const simulation = nested as Record<string, unknown> | undefined;
  if (simulation?.record_density_matrix !== undefined && typeof simulation.record_density_matrix !== "boolean") {
    fail("Choose true or false to record the final density matrix.");
  }
  const nestedShots = simulation?.shots_count;
  const shots = recipe.shots ?? nestedShots ?? 1;
  if (typeof shots !== "number" || !Number.isSafeInteger(shots) || shots < 0 || shots > 1_000_000) {
    fail("Choose an integer from 0 to 1,000,000 shots per point.");
  }
  if (recipe.shots !== undefined && nestedShots !== undefined && nestedShots !== null && nestedShots !== recipe.shots) {
    fail("Experiment shots and simulation.shots_count must agree.");
  }
  const mode = simulation?.branches;
  if (mode !== undefined && mode !== "all" && mode !== "sampled") fail("Choose all or sampled readout branches.");
  if (mode === "sampled" && shots === 0) fail("Sampled branches require at least one shot per point.");
  const seed = options.seed ?? simulation?.seed ?? undefined;
  if (seed !== undefined && (typeof seed !== "number" || !Number.isSafeInteger(seed) || seed < 0)) {
    fail("The shot seed must be a nonnegative safe integer.");
  }
  return { shots, seed };
}

async function plan(
  recipe: Recipe, suppliedSource?: SourceFile, suppliedProfile?: SourceFile, suppliedComposition?: SourceFile,
  suppliedInventory?: SourceFile,
) {
  if (!recipe?.name?.trim() || !recipe.target?.trim() || !recipe.routine?.source?.trim() ||
      !Array.isArray(recipe.axes) || recipe.axes.length > 12) fail("Give the experiment a name, target and routine.");
  const graphRoutine = recipe.routine.kind === "visual";
  if ((!graphRoutine && recipe.routine.kind !== "mlir") || (recipe.backend && recipe.backend !== "simulator")) {
    fail("The browser runs visual programs and Pulse MLIR on the CPU simulator. Select a host runtime for other routines or hardware.", "unsupported_adapter");
  }
  if (!graphRoutine && !recipe.routine.entry?.trim()) fail("Choose a Pulse MLIR entry point.");
  let options = { ...recipe.routine.options };
  if (options.compile_only !== undefined) {
    if (options.compile_only !== true) fail("Compile-only experiments must set compile_only to true.");
    const { bindings, clock_ghz: clock } = options;
    if (!graphRoutine && (recipe.routine.entry !== "main" ||
        options.concrete !== true || options.place_qudits !== false || options.control_composition !== undefined ||
        recipe.axes.length || Object.keys(recipe.parameters ?? {}).length ||
        !bindings || typeof bindings !== "object" || Array.isArray(bindings) || Object.keys(bindings).length ||
        typeof clock !== "number" || !Number.isFinite(clock) || clock <= 0)) {
      fail("A motion inspection bundle needs concrete Pulse MLIR at main, a positive clock, and empty sweep bindings.");
    }
  }
  const sourcePath = graphRoutine ? visualPath(recipe.routine.source) : recipe.routine.source;
  const source = suppliedSource ?? await read(sourcePath);
  const profilePath = options.target_profile;
  const candidate = suppliedProfile ?? (typeof profilePath === "string" ? await store.get<SourceFile>("file/" + projectPath(profilePath)) : undefined);
  const profile = candidate && deviceProfile(candidate) ? candidate : undefined;
  if (suppliedInventory && !deviceProfile(suppliedInventory)) fail("The bundle needs a valid physical device profile.");
  const inventory = suppliedInventory ?? await deviceInventory(options.device_profile, profile);
  const composition = options.control_composition === undefined ? undefined
    : suppliedComposition ?? await compositionFile(options.control_composition);
  if (composition) {
    if (options.concrete) fail("A saved composition needs an experiment that can be scheduled again.");
    if (profilePath !== undefined && !profile) fail("Choose a saved CUDA-Q Pulse target profile for this composition.");
    options = (await composedOptions(compositionDocument(composition), options, profile, inventory)).options;
  }
  let emitted: VisualEmission | undefined;
  let parameters = { ...recipe.parameters };
  if (graphRoutine) {
    if (options.concrete || options.place_qudits === false) fail("Visual Pulse MLIR requires compiler placement and scheduling.");
    const { language, visual_observations: _observations, ...settings } = options;
    if (typeof profilePath === "string" && !profile) fail("Choose a saved CUDA-Q Pulse target profile for this graph.");
    emitted = emitProfileGraph(language, parseGraph(source.text), settings, profile);
    if (settings.carriers !== undefined && JSON.stringify(settings.carriers) !== JSON.stringify(emitted.carriers)) {
      fail("The graph's physical channels determine its Pulse MLIR carrier bindings.");
    }
    options = emitted.routine_options;
    const bound = new Set([...Object.keys(parameters), ...recipe.axes.map(axis => axis.name)]);
    const used = new Set(emitted.parameters.map(parameter => parameter.name));
    const extra = [...bound].filter(name => !used.has(name));
    if (extra.length) fail("Bindings not used by this visual program: " + extra.join(", "));
    parameters = { ...Object.fromEntries(emitted.parameters.filter(parameter => !bound.has(parameter.name))
      .map(parameter => [parameter.name, parameter.default])), ...parameters };
  }
  const names = new Set(Object.keys(recipe.parameters ?? {}));
  const axes: Array<SweepAxis & { samples: AxisValue[] }> = [];
  let totalPoints = 1;
  for (let i = 0; i < recipe.axes.length; i++) {
    const axis = recipe.axes[i];
    if (!axis.name?.trim() || names.has(axis.name)) fail("Experiment parameter names must be distinct.");
    names.add(axis.name);
    const samples = axisSamples(axis);
    if (totalPoints * samples.length > 10_000) fail("The browser allows up to 10,000 points per run.");
    totalPoints *= samples.length;
    axes.push({ ...axis, samples });
  }
  const axisCount = axes.length;
  const axisScales = new Float64Array(axisCount);
  for (let i = 0; i < axisCount; i++) {
    const axis = axes[i];
    const scale = axis.unit ? scales[axis.unit] : 1;
    for (let j = 0; j < axis.samples.length; j++) {
      const value = axis.samples[j];
      if (typeof value !== "number" || !Number.isFinite(value)) fail("Pulse MLIR parameters must be numeric.");
      if (!scale || !Number.isFinite(value * scale)) fail(`Unsupported units for ${axis.name}.`);
    }
    axisScales[i] = scale;
  }
  const displayed: Array<Record<string, AxisValue>> = new Array(totalPoints);
  const points: Array<Record<string, unknown>> = new Array(totalPoints);
  const strides = new Int32Array(axisCount);
  let stride = 1;
  for (let i = axisCount - 1; i >= 0; i--) {
    strides[i] = stride;
    stride *= axes[i].samples.length;
  }
  for (let index = 0; index < totalPoints; index++) {
    const display: Record<string, AxisValue> = Object.create(null);
    const scaled: Record<string, unknown> = Object.assign(Object.create(null), parameters);
    for (let i = 0; i < axisCount; i++) {
      const axis = axes[i];
      const value = axis.samples[((index / strides[i]) | 0) % axis.samples.length] as number;
      display[axis.name] = value;
      scaled[axis.name] = value * axisScales[i];
    }
    displayed[index] = display;
    points[index] = scaled;
  }
  for (const parameter of emitted?.parameters ?? []) {
    if (points.some(point => {
      const value = point[parameter.name];
      return typeof value !== "number" || !Number.isFinite(value) || (parameter.type === "integer" && !Number.isSafeInteger(value));
    })) fail(`Visual parameter ${parameter.name} needs a ${parameter.type === "integer" ? "whole number" : "number"}.`);
  }
  if (options.waveform_duration_parameters !== undefined) {
    const names = options.waveform_duration_parameters;
    if (!Array.isArray(names) || !names.every(name => typeof name === "string")) fail("Choose named waveform duration parameters.");
    for (const name of names) {
      if (points.some(point => {
        const value = point[name];
        return typeof value !== "number" || !Number.isFinite(value) || value < 1 || value > 4096;
      })) fail(`Set waveform duration ${name} from 1 to 4,096 cycles at every point.`);
    }
  }
  if (options.concrete && points.some(point => Object.keys(point).length)) fail("A concrete Pulse MLIR program has no parameters to bind.");
  const { shots, seed } = samplingOptions(recipe, options);
  return {
    source, profile, inventory, candidateProfile: candidate, composition, emitted, axes, displayed, points, options, seed,
    execution: { mode: "simulator", backend: "simulator", target: recipe.target, shots,
      point_count: points.length, total_shots: points.length * shots },
  };
}

function explicitSimulationScope(options: Record<string, unknown>) {
  if (options.compile_only === true || options.modes === undefined) return;
  const modes = options.modes;
  if (!Array.isArray(modes) || modes.some(id => !Number.isSafeInteger(id) || id < 0) ||
      new Set(modes).size !== modes.length) {
    fail("Choose distinct physical qudit IDs in Device → Quantum → CPU simulation scope.", "simulation_scope");
  }
  if (modes.length) return new Set<number>(modes);
}

function scheduleScopeMismatch(schedule: EnginePoint["schedule"], modes: Set<number>) {
  const missing = new Set<number>();
  if (!Array.isArray(schedule?.events)) return missing;
  const events = schedule.events;
  const rootEnd = schedule.layout === "calls" && typeof schedule.root_end === "number"
    ? Math.min(events.length, schedule.root_end) : events.length;
  for (let index = 0; index < rootEnd; index++) {
    const event = events[index];
    if (event.node === "loop" && event.trips === 0 && event.subtree_end > index) {
      index = event.subtree_end - 1;
      continue;
    }
    // An idle wait or raw acquisition can live on another physical line.
    // Drives and projective readouts act on the simulator's register.
    if (event.operation !== "drive" && event.operation !== "readout") continue;
    const ids = Array.isArray(event.qudits) ? event.qudits : [event.qudit];
    for (const id of ids) {
      if (typeof id === "number" && Number.isSafeInteger(id) && id >= 0 && !modes.has(id)) missing.add(id);
    }
  }
  return missing;
}

type BrowserPlan = Awaited<ReturnType<typeof plan>>;

async function checkSimulationScope(recipe: Recipe, validated: BrowserPlan, modes: Set<number>) {
  // Use the normal placement and scheduling pipeline. In particular, a
  // logical qudit argument and its physical ID can differ after placement.
  const [compiled] = await runEngine({
    action: "compile", target: recipe.target, points: validated.points.slice(0, 1),
    source: validated.emitted?.text ?? validated.source.text,
    entry: validated.emitted?.entry ?? recipe.routine.entry,
    options: { ...validated.options, controller_export: false },
  }, new AbortController().signal);
  const missing = scheduleScopeMismatch(compiled?.schedule, modes);
  if (!missing.size) return;

  const labels = new Map<number, string>();
  for (const profile of [validated.profile, validated.inventory]) {
    if (!profile) continue;
    for (const { id, label } of parseTargetProfile(JSON.parse(profile.text))?.carriers ?? []) {
      if (typeof id === "number" && label) labels.set(id, label);
    }
  }
  const format = (ids: Set<number>) => [...ids].map(id =>
    labels.has(id) ? `${labels.get(id)} (physical ID ${id})` : `qudit ${id}`,
  ).join(", ");
  fail(`This pulse program uses ${format(missing)}. The active CPU scope contains ${format(modes)}. Include the required qudits in Device → Quantum → CPU simulation scope, or retarget the program.`,
    "simulation_scope");
}

const artifactIndex = (point?: BrowserPoint) => Object.fromEntries(Object.entries(point?.artifacts ?? {}).map(([name, text]) =>
  [name, { path: name, size: utf8ByteLength(text) }]));

function publicPoint(point: BrowserPoint) {
  return { ...point, metrics: point.metrics ?? {}, artifacts: artifactIndex(point) };
}

function runSimulationModel(run: BrowserRun) {
  const labels = new Map<number, string>();
  for (const input of [run.profile, run.inventory]) {
    if (!input) continue;
    try {
      const carriers = parseTargetProfile(JSON.parse(input.text))?.carriers ?? [];
      for (const item of carriers) if (typeof item.id === "number" && item.label) labels.set(item.id, item.label);
    } catch { /* Fall back to the physical IDs in the captured options. */ }
  }
  return capturedSimulationModel(run.engine.options ?? {}, labels);
}

function publicRun(run: BrowserRun, summary = false) {
  const first = run.results[0];
  const files = [run.source, run.recipe, run.pythonScript, run.profile, run.inventory, run.composition, run.graph, run.sourceLink].flatMap(input =>
    input ? [[input.path, { revision: input.revision, size: utf8ByteLength(input.text) }]] : []);
  const script = run.pythonScript;
  const inputs = summary ? [] : run.capture?.files.filter(input => input.path !== script?.path) ?? [];
  if (script && !summary) inputs.unshift(sourceInput(script));
  return { ...run.status, input_revision: run.input_revision,
    source_revision: (run.graph ?? run.source).revision, files: Object.fromEntries(files),
    ...(run.python_capture && { python_capture: run.python_capture }),
    ...(!summary && inputs.length > 0 && { source_inputs: inputs }),
    ...(run.visual && { visual_source: run.visual }),
    ...(!summary && run.status.action === "run" && { simulation_model: runSimulationModel(run) }),
    ...(!summary && { schedule: first?.schedule, artifacts: artifactIndex(first),
      results: run.results.map(({ index, display_point, point, metrics }) => ({ index, display_point, point, metrics })) }) };
}

function archivedIqRun(archived: ArchivedIq, summary = false) {
  const { id, origin, point, artifact_size } = archived;
  return {
    id, status: "succeeded", action: "run", created_at: origin.created_at, recorded_iq: origin,
    recipe: { name: origin.name, target: origin.target, routine: { kind: origin.adapter }, axes: [] },
    execution: { mode: "recorded", backend: "CUDA-Q Pulse CPU simulation" },
    point_count: 1, completed_points: 1, point_index: point.index,
    ...(!summary && { results: [point], artifacts: { iq_samples: { path: "iq_samples", size: artifact_size } } }),
  };
}

async function importIqRecording(value: unknown) {
  const { recording, metadata } = validateIqRecording(value);
  const { artifact, ...captured } = recording;
  const [artifactRevision, metadataRevision] = await Promise.all([revision(artifact.text), revision(metadata.text)]);
  if (artifactRevision !== artifact.revision || metadataRevision !== metadata.revision) {
    fail("The I/Q recording does not match its captured revisions.", "conflict");
  }
  const id = "iq-" + metadataRevision.slice(0, 32);
  await store.saveRecording<ArchivedIq>(id, {
    ...captured, id, artifact_size: utf8ByteLength(artifact.text), artifact_revision: artifact.revision,
  }, artifact);
  return { id, point: captured.point.index };
}

async function recordedIqRpc(method: string, params: Record<string, unknown>, id: string) {
  const archived = await store.get<ArchivedIq>("archive/" + id);
  if (!archived) fail("The recorded I/Q point is unavailable in this browser project.", "not_found");
  if (method === "get_run") return archivedIqRun(archived);
  if (method === "get_point" && params.index === archived.point.index) {
    return { ...archived.point, artifacts: { iq_samples: { path: "iq_samples", size: archived.artifact_size } } };
  }
  if (method === "read_artifact" && params.name === "iq_samples" && (params.index === undefined || params.index === archived.point.index)) {
    const artifact = await store.get<Pick<SourceFile, "text" | "revision">>("archive-artifact/" + id);
    if (!artifact || await revision(artifact.text) !== archived.artifact_revision) fail("The captured I/Q artifact is unavailable.", "not_found");
    const query = new URLSearchParams({ id, name: "iq_samples", index: String(archived.point.index) });
    return { name: "iq_samples", text: artifact.text, encoding: "utf-8", size: archived.artifact_size,
      downloadUrl: "/artifact?" + query };
  }
  if (["reproduce_run", "cancel_run", "propose_calibration"].includes(method)) {
    fail("Imported I/Q recordings are read-only.", "unsupported_action");
  }
  return fail("That detail was not included in the I/Q recording.", "not_found");
}

function currentCalibration(records: BrowserCalibration[], target: string, parameter: string) {
  return records.find(entry => entry.target === target && entry.parameter === parameter && entry.status === "promoted");
}

function coordinate(point: BrowserPoint) {
  return JSON.stringify(Object.entries(point.point ?? {}).sort(([left], [right]) => left.localeCompare(right)));
}

function interruptedRun(run: BrowserRun): BrowserRun {
  if (run.status.status !== "running" && run.status.status !== "queued") return run;
  return { ...run, status: { ...run.status, status: "interrupted", error: "The browser session closed before the run completed." } };
}

async function reconcileRun(run: BrowserRun) {
  const id = run.status.id;
  if (!navigator.locks || active.has(id) || interruptedRun(run) === run) return run;
  return navigator.locks.request(runLock(id), { ifAvailable: true }, lock => lock
    ? store.update<BrowserRun>("job/" + id, current => interruptedRun(current ?? run))
    : run);
}

async function getRun(id: unknown) {
  if (typeof id !== "string") fail("Choose a recorded run.");
  let loading = runReads.get(id);
  if (!loading) {
    loading = store.get<BrowserRun>("job/" + id).then(run =>
      reconcileRun(run ?? fail("Run unavailable in this browser.", "not_found")),
    ).finally(() => { runReads.delete(id); });
    runReads.set(id, loading);
  }
  return loading;
}

const runReads = new Map<string, Promise<BrowserRun>>();

async function listRunSummaries() {
  const [ids, saved] = await Promise.all([store.keys("job/"), store.runSummaries<ReturnType<typeof publicRun>>()]);
  const summaries = new Map(saved.map(summary => [summary.id, summary]));
  const missing = ids.filter(id => !summaries.has(id));
  if (missing.length) {
    const runs = await store.getMany<BrowserRun>(missing.map(id => "job/" + id));
    const completed: ReturnType<typeof publicRun>[] = [];
    await Promise.all(runs.map(async run => {
      if (!run) return;
      const summary = publicRun(await reconcileRun(run), true);
      summaries.set(summary.id, summary);
      // Terminal runs are immutable. Imported and older records are indexed when first listed.
      if (summary.status !== "running" && summary.status !== "queued") completed.push(summary);
    }));
    if (completed.length) void store.cacheRunSummaries(completed).catch(() => undefined);
  }
  return ids.flatMap(id => {
    const summary = summaries.get(id);
    return summary ? [summary] : [];
  });
}

function proposalKey(id: unknown) {
  if (typeof id !== "string" || !/^[a-f0-9]{32}$/.test(id)) fail("Enter a valid browser proposal ID.");
  return "assistant/" + id;
}

async function getProposal(id: unknown) {
  return await store.get<BrowserProposal>(proposalKey(id)) ??
    fail("Proposal unavailable in this browser workspace.", "not_found");
}

function publicProposal({ checked: _checked, change: _change, ...proposal }: BrowserProposal) {
  return proposal;
}

function proposalConflict(path: string): never {
  return fail(`${path} changed. Prepare a new proposal from the current workspace.`, "conflict");
}

function checkedInputs(saved: SourceFile, recipe: Recipe, input: SourceFile, validated: Awaited<ReturnType<typeof plan>>, map?: SourceFile) {
  const { candidateProfile, inventory, composition, emitted } = validated;
  const profilePath = recipe.routine.options?.target_profile;
  const revisions: FileRevision[] = [saved, input].map(({ path, revision }) => ({ path, revision }));
  if (typeof profilePath === "string") revisions.push({ path: profilePath, revision: candidateProfile?.revision ?? null });
  if (inventory) revisions.push({ path: inventory.path, revision: inventory.revision });
  if (composition) revisions.push({ path: composition.path, revision: composition.revision });
  if (!emitted && input.path.endsWith(".mlir")) {
    revisions.push({ path: sourceLinkPath(input.path), revision: map?.revision ?? null });
  }
  return revisions;
}

function checkedFiles(revisions: FileRevision[]) {
  return revisions.map(input => ({ ...input, conflict: () => proposalConflict(input.path) }));
}

async function prepareProposal(params: Record<string, unknown>) {
  const prompt = assistantPrompt(params.prompt);
  const saved = await read(params.path);
  if (!saved.path.endsWith(".lab.json")) fail("Choose a registered experiment.");
  if (params.revision !== saved.revision) proposalConflict(saved.path);
  let recipe = recipeFrom(saved);
  if (recipe.routine?.options?.compile_only) fail("Choose a simulatable experiment for the browser assistant.");
  const input = await read(recipe.routine?.source);
  const pulse = isPulseEdit(prompt);
  const base = pulse ? input : saved;
  let summary: string;
  let visual_program: BrowserProposal["visual_program"];
  let change: SourceFile;
  if (pulse) {
    if (recipe.routine.kind !== "visual") fail("Choose an experiment that uses a Pulse Builder program to edit an operation.");
    const result = editPulse(input.text, prompt);
    visual_program = result.program;
    summary = result.summary;
    change = await file(input.path, result.text);
  } else {
    let coordinates: Record<string, AxisValue> | undefined;
    if (params.run_id !== undefined || params.point_index !== undefined) {
      const run = await getRun(params.run_id);
      if (run.status.recipe_path !== saved.path) fail("The selected point belongs to another experiment.");
      const point = run.results.find(point => point.index === params.point_index);
      if (!point) fail("The selected result point has no recorded coordinates.");
      coordinates = point.display_point;
    }
    ({ recipe, summary } = editSweep(recipe, prompt, params.axis_name, coordinates));
    change = await file(saved.path, JSON.stringify(recipe, null, 2) + "\n");
  }
  const [validated, map] = await Promise.all([
    plan(recipe, pulse ? change : input),
    input.path.endsWith(".mlir") ? store.get<SourceFile>("file/" + sourceLinkPath(input.path)) : undefined,
  ]);
  const diff = unifiedVisualDiff(change.path, base.text, change.text);
  const proposal: BrowserProposal = {
    id: crypto.randomUUID().replace(/-/g, ""),
    state: "prepared", created_at: Date.now(), path: change.path, experiment_path: saved.path,
    base_revision: base.revision, checked: checkedInputs(saved, recipe, input, validated, map), change,
    summary, diff, ...(visual_program ? { visual_program } : { recipe }),
    preflight: { target: recipe.target, backend: "simulator", point_count: validated.points.length,
      check: visual_program ? "Visual program validated" : "Sweep inputs validated" },
  };
  await store.updateWithFiles<BrowserProposal, SourceFile>(
    proposalKey(proposal.id), () => proposal, checkedFiles(proposal.checked), [],
  );
  return publicProposal(proposal);
}

async function applyProposal(id: unknown) {
  const proposal = await getProposal(id);
  const saved = await store.updateWithFiles<BrowserProposal, SourceFile>(proposalKey(proposal.id), current => {
    if (current?.state !== "prepared") fail("This proposal has already been applied.", "conflict");
    return { ...current, state: "applied", applied_revision: proposal.change.revision };
  }, checkedFiles(proposal.checked), [proposal.change]);
  return { path: saved.path, revision: saved.applied_revision };
}

async function simulateProposal(id: unknown) {
  const proposal = await getProposal(id);
  if (proposal.state !== "applied") fail("Apply the reviewed change before simulating it.");
  const reviewed = proposal.checked.map(input => input.path === proposal.path
    ? { path: proposal.path, revision: proposal.change.revision } : input);
  return submit({ path: proposal.experiment_path, action: "run" }, false, reviewed);
}

async function start(
  input: Omit<BrowserRun, "status" | "results">,
  status: Omit<BrowserStatus, "id" | "status" | "completed_points">,
  reviewed?: FileRevision[],
  capturedMlir?: string,
) {
  const id = crypto.randomUUID();
  const engine = { ...input.engine, target: input.engine.target ?? status.recipe.target };
  const job: BrowserRun = { ...input, engine, status: { ...status, id, status: "running", completed_points: 0 }, results: [] };
  const key = "job/" + id;
  const controller = new AbortController();
  return new Promise<ReturnType<typeof publicRun>>((resolve, reject) => {
    const execute = async () => {
      if (reviewed) await store.updateWithFiles<BrowserRun, SourceFile>(key, () => job, checkedFiles(reviewed), []);
      else await store.update<BrowserRun>(key, () => job);
      active.set(id, controller);
      resolve(publicRun(job));
      await finish();
    };
    // The lock is released by the browser even when the tab closes without cleanup.
    void (navigator.locks ? navigator.locks.request(runLock(id), execute) : execute()).catch(reject);
  });

  async function finish() {
    try {
      let lastProgressWrite = -Infinity;
      const resolved = await runEngine(engine, controller.signal, completed => {
        const now = performance.now();
        if (now - lastProgressWrite < 150) return;
        lastProgressWrite = now;
        void store.update<BrowserRun>(key, existing => existing?.status.status === "running"
          ? { ...existing, status: { ...existing.status, completed_points: completed } } : existing ?? job)
          .catch(() => undefined);
      });
      if (resolved.length !== input.displayed.length) fail("The runtime returned an incomplete sweep.", "runtime_protocol");
      const results = resolved.map((point, index) => ({
        ...point, point: input.engine.points[index], index: status.action === "compile" ? status.point_index ?? 0 : index,
        display_point: input.displayed[index], artifacts: {
          ...(input.engine.options.concrete ? { scheduled_mlir: input.source.text } : {}),
          ...(point.schedule ? { schedule: JSON.stringify(point.schedule, null, 2) } : {}), ...point.artifacts,
          ...(capturedMlir ? { captured_mlir: capturedMlir } : {}),
        },
      }));
      await store.update<BrowserRun>(key, existing => existing?.status.status === "running"
        ? { ...existing, results, status: { ...existing.status, status: "succeeded", completed_points: results.length } }
        : existing ?? job);
    } catch (reason) {
      await store.update<BrowserRun>(key, existing => existing?.status.status === "running"
        ? { ...existing, status: { ...existing.status, status: "failed", error: reason instanceof Error ? reason.message : String(reason) } }
        : existing ?? job).catch(() => undefined);
    } finally {
      active.delete(id);
      notifyRunSettled(id);
    }
  }
}

async function submit(params: Record<string, unknown>, draft = false, reviewed?: FileRevision[],
  preview?: { prepared: Awaited<ReturnType<typeof prepareBundle>>; sources: SourceFile[] },
) {
  const saved = preview?.prepared.saved ?? await read(params.path);
  if (params.revision !== undefined && params.revision !== saved.revision) fail("The experiment changed.", "conflict");
  const recipe = recipeFrom(saved);
  const action = draft || params.action === "compile" ? "compile" : "run";
  if (action === "run" && recipe.routine?.options?.compile_only === true) {
    fail("This experiment is compile-only. Use Compile to inspect its schedule.", "unsupported_action");
  }
  const current = preview?.prepared.source ?? await read(recipe.routine?.source);
  let input = current;
  if (draft) {
    if (params.source !== current.path || params.source_revision !== current.revision || typeof params.text !== "string") {
      fail("The source changed. Reload it before compiling the draft.", "conflict");
    }
    input = await file(current.path, params.text);
  }
  let pythonScript: SourceFile | undefined;
  if (params.python_script !== undefined) {
    const snapshot = calibrationOptions(params.python_script, "Python script snapshot");
    const path = projectPath(snapshot.path);
    if (!/\.py$/i.test(path) || typeof snapshot.text !== "string" || !snapshot.text.trim()) {
      fail("Give the Python script snapshot its .py path and source text.");
    }
    pythonScript = await file(path, snapshot.text);
  }
  const validated = preview?.prepared.validated ?? await plan(recipe, input);
  if (action === "run") {
    const modes = explicitSimulationScope(validated.options);
    const { carriers, place_qudits, concrete } = validated.options;
    // Standard placement into a scope containing all assigned carriers needs
    // no second compile. Run still checks every point in the simulator.
    if (modes && !(place_qudits !== false && concrete !== true && Array.isArray(carriers) &&
        carriers.length > 0 && carriers.every(id => modes.has(id)))) {
      await checkSimulationScope(recipe, validated, modes);
    }
  }
  const index = action === "compile" ? Number(params.point_index ?? 0) : undefined;
  if (index !== undefined && (!Number.isInteger(index) || index < 0 || index >= validated.points.length)) fail("Choose a valid experiment point.");
  const points = index === undefined ? validated.points : [validated.points[index]];
  const displayed = index === undefined ? validated.displayed : [validated.displayed[index]];
  const { profile, inventory, composition, emitted } = validated;
  let source = input;
  let graph: SourceFile | undefined;
  let sourceLink: SourceFile | undefined;
  let origin: VisualLink | undefined;
  let possibleLink: SourceFile | undefined;
  if (emitted) {
    graph = input;
    const key = (await revision(graph.path)).slice(0, 16);
    source = await file(`pulse-lab-generated/${key}/${emitted.entry}.mlir`, emitted.text);
    origin = visualLink(emitted, graph, source);
    sourceLink = await file(sourceLinkPath(source.path), JSON.stringify(origin, null, 2) + "\n");
  } else if (source.path.endsWith(".mlir")) {
    possibleLink = await store.get<SourceFile>("file/" + sourceLinkPath(source.path));
    origin = possibleLink && matchingVisualLink(possibleLink.text, source);
    if (origin) sourceLink = possibleLink;
  }
  if (reviewed) {
    const currentInputs = new Map(checkedInputs(saved, recipe, input, validated, possibleLink)
      .map(({ path, revision }) => [path, revision]));
    for (const expected of reviewed) {
      if (currentInputs.get(expected.path) !== expected.revision) proposalConflict(expected.path);
    }
  }
  const visual = origin && sourceLink ? { path: origin.path, revision: origin.revision, source: origin.source, link: sourceLink.path } : undefined;
  const shots = validated.execution.shots;
  // Capture a generated seed with the run so an unseeded experiment can still be reproduced.
  const seed = action === "run" && shots > 0 ? validated.seed ?? crypto.getRandomValues(new Uint32Array(1))[0] : undefined;
  const options = seed === undefined ? validated.options : { ...validated.options, seed };
  const key = captureKey(input);
  const captured = preview?.sources ?? await store.get<SourceFile[]>(key);
  if (preview?.sources.length) await store.update<SourceFile[]>(key, () => preview.sources);
  const capture = captured?.length ? { key, files: captured.map(sourceInput) } : undefined;
  const python_capture = pythonRevision(recipe.python_capture, input);
  const capturedMlir = pythonScript && preview?.sources.some(input => input.path === pythonScript.path &&
    input.revision === pythonScript.revision) ? annotateCapturedPythonMlir(source.text, pythonScript, params.source_locations) : undefined;
  return start({
    source, recipe: saved, pythonScript, capture, python_capture, profile, inventory, composition, graph, sourceLink, visual,
    input_revision: await revision(saved.revision + source.revision + (profile?.revision ?? "") + (inventory?.revision ?? "") +
      (composition?.revision ?? "") + (graph?.revision ?? "") + (sourceLink?.revision ?? "") +
      (pythonScript?.revision ?? "") + (capture?.key ?? "") + (seed ?? "")), displayed,
    engine: { action, source: source.text, entry: emitted?.entry ?? recipe.routine.entry, options, points, shots },
  }, {
    recipe, recipe_path: saved.path, recipe_revision: saved.revision, action,
    point_index: index, editor_draft: draft || Boolean(preview), created_at: new Date().toISOString(), execution: validated.execution,
    point_count: points.length, axes: validated.axes,
  }, reviewed, capturedMlir);
}

type StarterShowcaseResult =
  | { id: string; status: BrowserStatus["status"] }
  | { skipped: "modified" | "unavailable" };

async function runStarterShowcase(project: typeof catalog[number]): Promise<StarterShowcaseResult> {
  if (!navigator.locks) return { skipped: "unavailable" };
  return navigator.locks.request(runLock("showcase:" + project.id), async () => {
    let bundled: SourceFile[];
    try {
      bundled = (await bundledStarterInputs(project)).inputs;
    } catch {
      return { skipped: "unavailable" };
    }

    const current = await Promise.all(bundled.map(input => store.get<SourceFile>("file/" + input.path)));
    if (current.some(input => !input)) return { skipped: "unavailable" };
    if (!matchesStarterInputs(bundled, current)) return { skipped: "modified" };
    const runs = await store.list<BrowserRun>("job/");
    const latest = runs.filter(run => {
      const inputs = [run.recipe, run.source, run.profile, run.inventory];
      return run.status.action === "run" && !run.composition && !run.pythonScript && bundled.every(
        ({ path, revision }, index) => inputs[index]?.path === path && inputs[index]?.revision === revision,
      );
    }).sort((left, right) => (right.status.created_at ?? "").localeCompare(left.status.created_at ?? ""))[0];
    if (latest) {
      const { status } = await reconcileRun(latest);
      return { id: status.id, status: status.status };
    }

    try {
      const run = await submit({ path: project.default_recipe, action: "run" }, false,
        bundled.map(({ path, revision }) => ({ path, revision })));
      return { id: run.id, status: run.status };
    } catch (cause) {
      if (cause instanceof PulseRpcError && cause.code === "conflict") return { skipped: "modified" };
      throw cause;
    }
  });
}

export async function browserRpc(method: string, params: Record<string, unknown>): Promise<unknown> {
  switch (method) {
    case "list_workspaces": return { default: catalog[0].id,
      workspaces: [...catalog.map(({ id, name, root, starter }) => ({ id, name, root, starter })),
        ...(await registry.list<UserWorkspace>("workspace/"))] };
    case "list_starters": return catalog.map(({ id, name, description, experiment }) =>
      ({ id, name, description, experiment, simulated: true, opened: id === starter?.id }));
    case "open_starter": return catalog.find(project => project.id === params.id) ?? fail("Choose a bundled QPU workspace.");
    case "create_browser_workspace": return createWorkspace(params);
    case "export_workspace_bundle": return exportWorkspace(params.id);
    case "rename_browser_workspace": return registry.update<UserWorkspace>(userWorkspaceKey(params.id), current => {
      if (!current) fail("This browser project was removed.", "workspace_not_found");
      return { ...current, name: requiredName(params.name) };
    });
    case "delete_browser_workspace": {
      userWorkspaceKey(params.id);
      const id = params.id as string;
      if (!await registry.removeWorkspace(id)) fail("This browser project was removed.", "workspace_not_found");
      if (id === workspaceId) active.forEach(controller => controller.abort());
      return { id };
    }
  }

  const workspace = starter ?? (workspaceId && await registry.get<UserWorkspace>(userWorkspaceKey(workspaceId)));
  if (!workspace) fail("This browser project is unavailable. Choose a workspace to continue.", "workspace_not_found");
  const link = sharedExperimentLink();
  if (method === "workspace") {
    const loading = seed();
    if (link) await loading;
    else void loading.catch(() => undefined);
    const { shared, share_error, shared_failure } = await openSharedExperiment(link);
    return { id: workspace.id, name: workspace.name, root: workspace.root,
      default_recipe: shared ?? workspace.default_recipe,
      default_calibration_recipe: starter?.default_calibration_recipe,
      share_error, ...(shared_failure && { shared_failure }), environment: {}, hardware_backends: {} };
  }
  await seed();
  const { shared, share_error } = await openSharedExperiment(link);
  if (typeof params.id === "string" && /^iq-[a-f0-9]{32}$/.test(params.id)) {
    return recordedIqRpc(method, params, params.id);
  }
  switch (method) {
    case "capabilities": return { api_version: 1, compiler_explorer: { source_drafts: true }, visual_program_version: 2,
      routine_adapters: { visual: { execution: "Pulse MLIR in WebAssembly", lowerings: ["mlir"], source_editing: true },
        mlir: { execution: "Pulse C ABI in WebAssembly", source_editing: true } },
      control_composition: supportsControlComposition,
      analysis: ["peak", "rabi"], sweep_types: ["float", "integer"], sweep_spacings: ["linear", "log", "values"] };
    case "visual_catalog": return browserVisualCatalog();
    case "list_visuals": return (await store.list<SourceFile>("file/")).filter(saved => saved.path.endsWith(graphExtension)).map(saved => {
      try {
        const program = parseGraph(saved.text);
        return { path: saved.path, name: typeof program.label === "string" && program.label ? program.label : program.name };
      } catch {
        return { path: saved.path, name: saved.path.slice(saved.path.lastIndexOf("/") + 1, -graphExtension.length) };
      }
    }).sort((a, b) => a.path.localeCompare(b.path));
    case "read_visual": {
      const saved = await read(visualPath(params.path));
      return { path: saved.path, revision: saved.revision, program: parseGraph(saved.text) };
    }
    case "save_visual": {
      const path = visualPath(params.path);
      const { program, text } = encodeGraph(params.program);
      const saved = await write(path, text, params.revision);
      return { path, revision: saved.revision, program };
    }
    case "generate_visual": {
      const context = await visualContext(params.graph_path, params.recipe_path);
      return emitProfileGraph(params.language, params.program, { ...context.options,
        ...(params.target_options as object | undefined) }, context.profile);
    }
    case "visual_diff": return (await verifyGeneratedSource(params)).review;
    case "materialize_visual": return materializeVisual(params);
    case "browser_device_profiles": return (await store.list<SourceFile>("file/", path => /\.json$/i.test(path)))
      .flatMap(saved => { const profile = deviceProfile(saved); return profile ? [profile] : []; });
    case "import_browser_device_profile": {
      const path = projectPath(params.path);
      if (!path.startsWith("devices/") || typeof params.text !== "string") fail("Import a JSON device profile into the devices folder.");
      const profile = deviceProfile({ path, text: params.text });
      if (!profile) fail("Choose a CUDA-Q Pulse system or target JSON profile.");
      await write(path, params.text, null);
      return profile;
    }
    case "configure_browser_device": return configureDevice(params);
    case "preview_control_composition": return previewComposition(params);
    case "attach_control_composition": return attachComposition(params);
    case "export_browser_experiment": {
      const { experiment, starter_workspace } = await exportExperiment(params.path, params.include_starter === true);
      return { ...experiment, ...(starter_workspace && { starter_workspace }) };
    }
    case "share_browser_experiment": return shareExperiment(params.path);
    case "export_browser_recording": return exportRecordedRun(params.id, params.index);
    case "import_browser_experiment": {
      const payload = checkedBundle(params.payload);
      const document = JSON.parse(payload);
      if (document?.format === "cudaq-pulse.lab.iq-recording/1") return importIqRecording(document);
      if (document?.format === "cudaq-pulse.lab.share/2") {
        const { shared, failure } = await importDocument(payload);
        return { path: shared, ...(failure && { failure }) };
      }
      return { path: await importBundle(payload, params.captured_sources, params.capture_settings) };
    }
    case "open_starter_iq_recording": {
      if (starter?.starter !== "transmons") fail("Open the Transmons starter to inspect this recording.");
      const root = new URL(import.meta.env.BASE_URL, location.href);
      const response = await fetch(new URL("starter/recordings/simulated-transmon-iq.json", root));
      if (!response.ok) fail("The simulated transmon I/Q recording is unavailable.", "starter_unavailable");
      return importIqRecording(await response.json());
    }
    case "list_files": {
      const isTransmons = starter?.starter === "transmons";
      if (params.paths_only === true) {
        const paths = await store.keys("file/");
        const previous = isTransmons && paths.includes(previousTransmonScript)
          ? await store.get<SourceFile>("file/" + previousTransmonScript) : undefined;
        return paths.filter(path => path !== previousTransmonScript || previous?.revision !== previousTransmonRevision)
          .map(path => ({ path }));
      }
      // Keep prior edits visible in workspaces that had the original bundled script.
      return (await store.list<SourceFile>("file/")).filter(saved =>
        !(isTransmons && saved.path === previousTransmonScript && saved.revision === previousTransmonRevision))
        .map(({ path, text }) => ({ path, size: utf8ByteLength(text) }));
    }
    case "read_file": return read(params.path);
    case "write_file": return write(params.path, params.text, params.revision);
    case "create_file": return write(params.path, params.text, null);
    case "list_recipes": return (await store.list<SourceFile>("file/", path => path.endsWith(".lab.json"))).flatMap(saved => {
      try { const recipe = recipeFrom(saved); return [{ path: saved.path, name: recipe.name, backend: recipe.backend, ...recipe.routine }]; }
      catch { return []; }
    });
    case "read_recipe": {
      const saved = await read(params.path);
      return { ...saved, recipe: recipeFrom(saved) };
    }
    case "create_recipe":
    case "write_recipe": {
      const recipe = params.recipe as Recipe;
      await plan(recipe);
      const path = projectPath(params.path);
      if (!path.endsWith(".lab.json")) fail("Experiment paths use the .lab.json extension.");
      const saved = await write(path, JSON.stringify(recipe, null, 2) + "\n", method === "create_recipe" ? null : params.revision);
      return { ...saved, recipe };
    }
    case "validate": {
      const recipe = params.recipe as Recipe ?? recipeFrom(await read(params.path));
      const validated = await plan(recipe);
      const modes = explicitSimulationScope(validated.options);
      if (modes) await checkSimulationScope(recipe, validated, modes);
      return { recipe, execution: validated.execution, point_count: validated.points.length,
        ...(modes && { scope_check: "first_point" }) };
    }
    case "toolchain_readiness": return { adapter: "mlir", status: "ready", checks: [] };
    case "run_starter_showcase": return starter && !shared && !share_error
      ? runStarterShowcase(starter) : { skipped: "unavailable" };
    case "submit": return submit(params);
    case "compile_source": return submit(params, true);
    case "compile_python_capture": {
      const sources = await capturedSources(params.captured_sources);
      const prepared = await prepareBundle(checkedBundle(params.payload), sources, "\0python-preview");
      return submit({ ...params, action: "compile" }, false, undefined, { prepared, sources });
    }
    case "list_runs": {
      const [runs, recordings] = await Promise.all([listRunSummaries(), store.list<ArchivedIq>("archive/")]);
      return [...runs, ...recordings.map(archived => archivedIqRun(archived, true))]
        .sort((a, b) => (b.created_at ?? "").localeCompare(a.created_at ?? ""));
    }
    case "get_run": return publicRun(await getRun(params.id));
    case "get_point": {
      const run = await getRun(params.id);
      const point = run.results.find(point => point.index === params.index);
      return point ? publicPoint(point) : fail("Requested point is unavailable.", "not_found");
    }
    case "read_snapshot_file": {
      const run = await getRun(params.id);
      if (params.source_input === true) {
        const script = run.pythonScript?.path === params.path ? run.pythonScript : undefined;
        const expected = script ?? run.capture?.files.find(input => input.path === params.path);
        if (!expected) fail("Captured source input unavailable.", "not_found");
        const captured = !script && run.capture ? await store.get<SourceFile[]>(run.capture.key) : undefined;
        const input = script ?? captured?.find(input => input.path === params.path);
        if (!input) fail("Captured source input unavailable.", "not_found");
        if (input.revision !== expected.revision || await revision(input.text) !== expected.revision) {
          fail("The captured source no longer matches its recorded revision.", "conflict");
        }
        return input;
      }
      return [run.source, run.recipe, run.pythonScript, run.profile, run.inventory, run.composition, run.graph, run.sourceLink].find(input => input?.path === params.path) ??
        fail("Captured file unavailable.", "not_found");
    }
    case "read_run_visual": {
      const run = await getRun(params.id);
      const link = run.sourceLink && matchingVisualLink(run.sourceLink.text, run.source);
      return link ?? fail("This run has no captured visual program for its exact source revision.", "not_found");
    }
    case "read_artifact": {
      const run = await getRun(params.id);
      const point = params.index === undefined ? run.results[0] : run.results.find(point => point.index === params.index);
      const name = String(params.name);
      const text = point?.artifacts?.[name] ?? fail("Artifact unavailable for this point.", "not_found");
      const query = new URLSearchParams({ id: run.status.id, name });
      if (params.index !== undefined) query.set("index", String(params.index));
      return { name, text, encoding: "utf-8", size: utf8ByteLength(text), downloadUrl: "/artifact?" + query };
    }
    case "cancel_run": {
      const run = await getRun(params.id);
      const updated = await store.update<BrowserRun>("job/" + run.status.id, current => current?.status.status === "running"
        ? { ...current, status: { ...current.status, status: "cancelled" } } : current ?? run);
      active.get(run.status.id)?.abort();
      cancellations?.postMessage(run.status.id);
      notifyRunSettled(run.status.id);
      return publicRun(updated);
    }
    case "reproduce_run": {
      const previous = await getRun(params.id);
      if (previous.status.status !== "succeeded" || previous.status.action !== "run" || params.input_revision !== previous.input_revision) {
        fail("Choose a completed simulation with its captured input revision.");
      }
      const { status, results: _results, ...input } = previous;
      return start(input, { ...status, created_at: new Date().toISOString(), reproduced_from: status.id });
    }
    case "analyze_run": {
      const run = await getRun(params.id);
      if (run.status.status !== "succeeded") fail("Select a completed run to analyze.");
      return analyzePoints(run.results, run.status.axes ?? [], params);
    }
    case "propose_calibration": {
      const run = await getRun(params.id);
      const parameter = params.parameter;
      if (run.status.status !== "succeeded") fail("Select a completed run to analyze.");
      if (typeof parameter !== "string" || !/^[A-Za-z][\w.-]{0,79}$/.test(parameter)) fail("Enter a calibration parameter name.");
      const analysis = analyzePoints(run.results, run.status.axes ?? [], params);
      if (typeof analysis.value !== "number" || !Number.isFinite(analysis.value)) fail("Choose a numeric sweep coordinate for calibration.");
      const proposed: BrowserCalibration = {
        id: crypto.randomUUID().replace(/-/g, ""), parameter, target: run.status.recipe.target, backend: "simulator",
        status: "proposed", created_at: Date.now() / 1000, run_id: run.status.id, recipe_revision: run.recipe.revision, analysis,
      };
      const records = await store.update<BrowserCalibration[]>("calibrations", (existing = []) => [{
        ...proposed, base_revision: currentCalibration(existing, proposed.target, proposed.parameter)?.id,
      }, ...existing]);
      return records[0];
    }
    case "promote_calibration": {
      const proposal = (await store.get<BrowserCalibration[]>("calibrations"))?.find(entry => entry.id === params.id);
      if (proposal?.status === "proposed" && proposal.analysis.method === "rabi") {
        const run = await getRun(proposal.run_id);
        requireRabiAmplitudeAxis(run.status.axes?.find(axis => axis.name === proposal.analysis.axis));
      }
      const records = await store.update<BrowserCalibration[]>("calibrations", (existing = []) => {
        const entry = existing.find(record => record.id === params.id);
        if (!entry || entry.status !== "proposed") fail("Choose a saved calibration proposal.");
        if (currentCalibration(existing, entry.target, entry.parameter)?.id !== entry.base_revision) {
          fail("This calibration changed after the proposal. Prepare a fresh proposal.", "conflict");
        }
        return [{ ...entry, status: "promoted", promoted_at: Date.now() / 1000 }, ...existing.filter(record => record !== entry)];
      });
      return records[0];
    }
    case "compare_runs": {
      const [first, second] = await Promise.all([getRun(params.first), getRun(params.second)]);
      if (first.status.status !== "succeeded" || second.status.status !== "succeeded") fail("Choose two completed runs to compare.");
      const comparePopulation = first.status.recipe.target === second.status.recipe.target &&
        hasComparablePopulation(runSimulationModel(first), runSimulationModel(second));
      const paired = new Map(second.results.map(point => [coordinate(point), point]));
      const points = first.results.flatMap(point => {
        const other = paired.get(coordinate(point));
        if (!other) return [];
        const delta = Object.fromEntries(Object.entries(point.metrics ?? {}).flatMap(([name, value]) => {
          if (name === "population" && !comparePopulation) return [];
          const rhs = other.metrics?.[name];
          return typeof value === "number" && typeof rhs === "number" ? [[name, value - rhs]] : [];
        }));
        return [{ index: point.index, point: point.point, delta }];
      });
      return { matched_points: points.length, points, ...(!comparePopulation && {
        population_warning: "Choose runs on the same target with the same recorded qudit level or basis state to compare population.",
      }) };
    }
    case "list_calibrations": return await store.get<BrowserCalibration[]>("calibrations") ?? [];
    case "agent_tools": return { protocol: "Browser", capabilities: ["agent_propose", "agent_list", "agent_status", "agent_apply", "agent_simulate"] };
    case "agent_propose": return prepareProposal(params);
    case "agent_status": return publicProposal(await getProposal(params.id));
    case "agent_list": return (await store.list<BrowserProposal>("assistant/"))
      .sort((left, right) => right.created_at - left.created_at)
      .map(({ id, path, state, summary }) => ({ id, path, state, summary }));
    case "agent_apply": return applyProposal(params.id);
    case "agent_simulate": return simulateProposal(params.id);
    default: return fail("This operation needs the Pulse Lab host runtime.", "unsupported_browser_operation");
  }
}
