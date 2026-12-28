// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const maxRustBuildFiles = 32;
export const maxRustInputBytes = 1024 * 1024;
export const maxRustSourceBytes = 4 * maxRustInputBytes;
export const maxRustCrates = 8;

export type RustBuildSettings = { edition: string; crate: string; packageName: string; packageVersion: string };
export type RustLibrary = "cudaq_pulse" | "serde_json" | number;
export type RustDependency = { alias: string; library: RustLibrary };
export type RustBuildUnit = {
  entry: string; manifest?: string; settings: RustBuildSettings; dependencies: RustDependency[];
};
export type RustBuildGraph = { crates: RustBuildUnit[]; targetPath: string };
export type RustSourceInput = { path: string; bytes: Uint8Array<ArrayBuffer> };
export type RustSourceBuild = RustBuildGraph & {
  id: number; runtime: string; files: RustSourceInput[]; target: Uint8Array<ArrayBuffer>;
};

const encoder = new TextEncoder();
const decoder = new TextDecoder();
const identifier = /^[a-zA-Z_][a-zA-Z0-9_]{0,63}$/;

export const bundledDependencies: RustDependency[] = [
  { alias: "cudaq_pulse", library: "cudaq_pulse" },
  { alias: "serde_json", library: "serde_json" },
];

export function validateRustBuildSettings(settings: RustBuildSettings) {
  if (!/^(2015|2018|2021|2024)$/.test(settings.edition) || !identifier.test(settings.crate) ||
      (settings.packageName && !/^[a-zA-Z_][a-zA-Z0-9_-]{0,63}$/.test(settings.packageName)) ||
      (settings.packageName && (settings.packageVersion.length > 128 ||
        !/^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-[\w-]+(?:\.[\w-]+)*)?(?:\+[\w-]+(?:\.[\w-]+)*)?$/.test(settings.packageVersion))) ||
      (!settings.packageName && settings.packageVersion)) {
    throw new Error("Choose a Rust library name, a supported edition, and an explicit Cargo package version.");
  }
}

export function validateRustInputPath(path: string) {
  const bytes = encoder.encode(path);
  if (/[\\\x00-\x1f\x7f]/.test(path) ||
      path.split("/").some(part => !part || part.startsWith(".") || encoder.encode(part).length > 255) ||
      bytes.length > 512 || decoder.decode(bytes) !== path) {
    throw new Error(`Invalid Rust build path ${JSON.stringify(path)}.`);
  }
}

function validateRustBuildPaths(paths: string[], target: string) {
  if (!paths.length || paths.length > maxRustBuildFiles) {
    throw new Error(`A browser Rust build can stage up to ${maxRustBuildFiles} source and data files.`);
  }
  validateRustInputPath(target);
  const names = new Set([...paths, target]);
  if (names.size !== paths.length + 1) throw new Error("Rust build paths must be distinct from each other and target.json.");
  for (const path of paths) {
    validateRustInputPath(path);
    const parts = path.split("/");
    for (let end = 1; end < parts.length; end++) {
      if (names.has(parts.slice(0, end).join("/"))) {
        throw new Error(`The Rust build path ${JSON.stringify(path)} overlaps another input.`);
      }
    }
  }
}

export function validateRustBuildGraph({ crates, targetPath }: RustBuildGraph, paths: string[]) {
  validateRustBuildPaths(paths, targetPath);
  if (!crates.length || crates.length > maxRustCrates) {
    throw new Error(`A browser Rust build supports up to ${maxRustCrates} workspace crates.`);
  }
  const files = new Set(paths);
  for (const [index, crate] of crates.entries()) {
    validateRustBuildSettings(crate.settings);
    if (!/\.rs$/i.test(crate.entry) || !files.has(crate.entry)) throw new Error("The Rust library entry is missing.");
    if (crate.manifest === undefined ? crate.settings.packageName || index !== crates.length - 1 :
      !crate.settings.packageName || !crate.manifest.endsWith("/Cargo.toml") || !files.has(crate.manifest) ||
      !crate.entry.startsWith(crate.manifest.slice(0, -10))) {
      throw new Error("The Rust library needs its saved Cargo.toml.");
    }
    const aliases = new Set<string>();
    for (const { alias, library } of crate.dependencies) {
      if (!identifier.test(alias) || aliases.has(alias) ||
          !(library === "cudaq_pulse" || library === "serde_json" ||
            typeof library === "number" && Number.isInteger(library) && library >= 0 && library < index)) {
        throw new Error("The Rust dependency graph contains an invalid or unresolved library.");
      }
      aliases.add(alias);
    }
  }
  const root = crates[crates.length - 1];
  const rootDirectory = root.manifest?.slice(0, -10) ?? "";
  if (targetPath !== rootDirectory + "target.json") throw new Error("Stage the selected Rust target at the recorder root.");
}
