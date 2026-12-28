// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import guestInit from "./guest-init.sh?raw";
import guestBuild from "./guest-build.sh?raw";
import { maxRustInputBytes, maxRustSourceBytes, type RustSourceBuild, validateRustBuildGraph } from "./rustSourceInputs";

const version = "cudaq-pulse.lab.rust-source-runtime/1";
const assets = ["v86.mjs", "v86.wasm", "seabios.bin", "vgabios.bin", "bzimage.bin", "toolchain.tar.gz"] as const;
type Asset = typeof assets[number];
type FileRecord = { bytes: number; sha256: string };
type Manifest = { format: string; tar_bytes: number; files: Record<Asset, FileRecord> };

interface Guest {
  add_listener(name: string, listener: (byte: number) => void): void;
  create_file(path: string, data: Uint8Array): Promise<void>;
  read_file(path: string): Promise<Uint8Array>;
  serial0_send(text: string): void;
  destroy(): Promise<void>;
}

interface EmulatorModule {
  V86: new (options: Record<string, unknown>) => Guest;
}

const encoder = new TextEncoder();
const outputLimit = 16 * 1024;
let guest: Guest | undefined;
let active = false;
let initialized = false;
let command: ((line: string) => void) | undefined;
let diagnostics = "";

async function readManifest(runtime: URL): Promise<Manifest> {
  const response = await fetch(new URL("manifest.json", runtime));
  if (!response.ok) throw new Error("The optional Rust source runtime is unavailable.");
  const document = await response.json() as Manifest;
  if (document?.format !== version || !Number.isSafeInteger(document.tar_bytes) || document.tar_bytes < 1 ||
      document.tar_bytes > 768 * 1024 * 1024 || !assets.every(name => {
        const file = document.files?.[name];
        return Number.isSafeInteger(file?.bytes) && file.bytes > 0 && file.bytes <= 384 * 1024 * 1024 &&
          /^[a-f0-9]{64}$/.test(file.sha256);
      })) throw new Error("The Rust source runtime manifest is invalid.");
  return document;
}

async function inflate(data: ArrayBuffer, size: number) {
  let pending = true;
  const source = new ReadableStream<BufferSource>({
    pull(controller) {
      if (pending) {
        controller.enqueue(new Uint8Array(data));
        pending = false;
      }
      controller.close();
    },
  });
  const reader = source.pipeThrough(new DecompressionStream("gzip")).getReader();
  const tar = new Uint8Array(size);
  let position = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (position + value.byteLength > size) throw new Error("The unpacked Rust toolchain exceeds its recorded length.");
      tar.set(value, position);
      position += value.byteLength;
    }
  } finally {
    await reader.cancel();
  }
  if (position !== size) throw new Error("The unpacked Rust toolchain has an unexpected length.");
  return tar;
}

async function fetchAsset(runtime: URL, name: Asset, record: FileRecord) {
  const response = await fetch(new URL(name, runtime));
  if (!response.ok) throw new Error(`Could not load the Rust runtime asset ${name}.`);
  const binary = await response.arrayBuffer();
  if (binary.byteLength !== record.bytes) throw new Error(`The Rust runtime asset ${name} has an unexpected length.`);
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", binary));
  const expected = Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("");
  if (expected !== record.sha256) throw new Error(`The Rust runtime asset ${name} did not match its checksum.`);
  return binary;
}

function shell(text: string) {
  if (!guest || command) throw new Error("The local Rust compiler is busy.");
  const mark = "PULSE_LAB_" + crypto.randomUUID().replace(/-/g, "");
  diagnostics = "";
  return new Promise<void>((resolve, reject) => {
    command = line => {
      const match = new RegExp(`^${mark}=(\\d+)$`).exec(line);
      if (!match) {
        diagnostics = (diagnostics + line + "\n").slice(-outputLimit);
        return;
      }
      command = undefined;
      if (match[1] === "0") resolve();
      else reject(new Error(diagnostics.trim() || `Rust compiler exited with status ${match[1]}.`));
    };
    guest?.serial0_send(`${text}; printf '${mark}=%s\\n' "$?"\n`);
  });
}

async function initialize(runtime: URL, onProgress: (message: string) => void) {
  const manifest = await readManifest(runtime);
  onProgress("Loading the pinned Rust toolchain…");
  // The bundle validates this module alongside the binary assets at packaging time.
  const [module, wasm, bios, vga, kernel, compressed] = await Promise.all([
    import(/* @vite-ignore */ new URL("v86.mjs", runtime).href) as Promise<EmulatorModule>,
    fetchAsset(runtime, "v86.wasm", manifest.files["v86.wasm"]),
    fetchAsset(runtime, "seabios.bin", manifest.files["seabios.bin"]),
    fetchAsset(runtime, "vgabios.bin", manifest.files["vgabios.bin"]),
    fetchAsset(runtime, "bzimage.bin", manifest.files["bzimage.bin"]),
    fetchAsset(runtime, "toolchain.tar.gz", manifest.files["toolchain.tar.gz"]),
  ]);
  onProgress("Starting the offline Rust compiler…");
  const local = new module.V86({
    wasm_fn: async (imports: WebAssembly.Imports) => (await WebAssembly.instantiate(wasm, imports)).instance.exports,
    bios: { buffer: bios },
    vga_bios: { buffer: vga },
    bzimage: { buffer: kernel },
    memory_size: 1024 * 1024 * 1024,
    cmdline: "console=tty0 console=ttyS0 tsc=reliable mitigations=off random.trust_cpu=on",
    filesystem: {},
    disable_speaker: true,
    autostart: true,
  });
  guest = local;
  let line = "";
  let prompted = false;
  let onReady: () => void = () => undefined;
  const ready = new Promise<void>(resolve => { onReady = resolve; });
  local.add_listener("serial0-output-byte", byte => {
    if (byte === 13) return;
    if (byte === 10) {
      command?.(line);
      line = "";
      return;
    }
    line = (line + String.fromCharCode(byte)).slice(-outputLimit);
    if (!prompted && /[#%] $/.test(line)) {
      prompted = true;
      onReady();
    }
  });
  const [tar] = await Promise.all([inflate(compressed, manifest.tar_bytes), ready]);
  onProgress("Unpacking the pinned Rust toolchain…");
  await local.create_file("pulse-toolchain.tar", tar);
  await local.create_file("pulse-init.sh", encoder.encode(guestInit));
  await local.create_file("pulse-build.sh", encoder.encode(guestBuild));
  await shell("sh /mnt/pulse-init.sh && rm -f /mnt/pulse-toolchain.tar /mnt/pulse-init.sh");
  initialized = true;
}

async function discardGuest() {
  const failed = guest;
  guest = undefined;
  command = undefined;
  initialized = false;
  await failed?.destroy();
}

async function stageAndCompile(guest: Guest, data: RustSourceBuild, paths: string[], onProgress: (message: string) => void) {
  const nonce = crypto.randomUUID().replace(/-/g, "");
  const sources = `source-${nonce}`;
  const manifest = `sources-${nonce}.txt`;
  const target = `target-${nonce}.json`;
  const output = `recorder-${nonce}.wasm`;
  try {
    for (const [index, file] of data.files.entries()) {
      await guest.create_file(`${sources}-${index}.rs`, file.bytes);
    }
    const instructions = [data.targetPath, String(paths.length), ...paths, String(data.crates.length)];
    for (const { entry, manifest: cargo, settings, dependencies } of data.crates) {
      const { edition, crate, packageName, packageVersion } = settings;
      instructions.push(entry, cargo ?? "", edition, crate, packageName, packageVersion, String(dependencies.length));
      for (const { alias, library } of dependencies) {
        const archive = typeof library === "number" ? `lib${data.crates[library].settings.crate}-lab${library}.rlib` : library;
        instructions.push(alias, archive);
      }
    }
    await guest.create_file(manifest, encoder.encode(instructions.join("\n") + "\n"));
    await guest.create_file(target, data.target);
    onProgress(data.crates.length > 1 ? "Compiling workspace libraries and linking the Rust recorder…" : "Compiling and linking the Rust recorder…");
    await shell(`sh /mnt/pulse-build.sh ${nonce}`);
    const file = await guest.read_file(output);
    if (!file.byteLength || file.byteLength > maxRustInputBytes) throw new Error("The compiled Rust recorder must fit in 1 MiB.");
    return file.slice().buffer;
  } finally {
    try {
      await shell(`rm -f /mnt/${sources}-*.rs /mnt/${manifest} /mnt/${target} /mnt/${output}`);
    } catch {
      await discardGuest();
    }
  }
}

self.onmessage = async ({ data }: MessageEvent<RustSourceBuild>) => {
  if (active) return;
  active = true;
  const sendProgress = (progress: string) => self.postMessage({ id: data.id, progress });
  try {
    const runtime = new URL(data.runtime);
    if (runtime.origin !== location.origin) throw new Error("The Rust runtime must be served by this Lab.");
    const paths = data.files.map(file => file.path);
    validateRustBuildGraph(data, paths);
    const totalBytes = data.files.reduce((total, file) => total + file.bytes.length, 0);
    const entries = new Set(data.crates.map(crate => crate.entry));
    if (!data.target.length || data.target.length > maxRustInputBytes || totalBytes > maxRustSourceBytes ||
        data.files.some(file => file.bytes.length > maxRustInputBytes || entries.has(file.path) && !file.bytes.length)) {
      throw new Error("Choose nonempty Rust libraries and a target, with files up to 1 MiB each and up to 4 MiB before the target.");
    }
    if (!initialized) await initialize(runtime, sendProgress);
    if (!guest) throw new Error("Could not start the Rust compiler.");
    const wasm = await stageAndCompile(guest, data, paths, sendProgress);
    self.postMessage({ id: data.id, wasm }, { transfer: [wasm] });
  } catch (error) {
    if (!initialized && guest) await discardGuest();
    self.postMessage({ id: data.id, error: error instanceof Error ? error.message : String(error) });
  } finally {
    active = false;
  }
};
