// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { parse } from "smol-toml";
import {
  bundledDependencies, maxRustCrates, type RustBuildGraph, type RustBuildUnit, type RustDependency,
  validateRustBuildGraph, validateRustBuildSettings, validateRustInputPath,
} from "./rustSourceInputs";

type Table = Record<string, unknown>;
type FilePlan = { path: string; guestPath: string };
type BuildPlan = RustBuildGraph & { files: FilePlan[] };

const directoryOf = (path: string) => path.slice(0, path.lastIndexOf("/") + 1);
const cargoName = "Cargo.toml";
// The prelinked runtime is built from tools/pages/rust-recorder/Cargo.lock.
const dependencies = {
  "cudaq-pulse": { version: [0, 0, 0], features: ["macros"] },
  "serde_json": { version: [1, 0, 157], features: ["alloc", "arbitrary_precision", "float_roundtrip", "preserve_order", "raw_value", "std"] },
};

export function cargoManifestPath(source: string, paths: string[]) {
  const files = new Set(paths);
  const pieces = source.split("/");
  for (let end = pieces.length - 1; end >= 0; end--) {
    const path = [...pieces.slice(0, end), cargoName].join("/");
    if (files.has(path)) return path;
  }
}

function table(value: unknown, label: string): Table {
  if (value === undefined) return {};
  if (value === null || typeof value !== "object" || Array.isArray(value) ||
      ![Object.prototype, null].includes(Object.getPrototypeOf(value))) {
    throw new Error(`Cargo.toml requires an explicit ${label} table.`);
  }
  return value as Table;
}

function compatibleVersion(requirement: string, pinned: number[]) {
  if (requirement === "*") return true;
  const match = /^([=~^]?)(\d+(?:\.\d+){0,2})(\.\*)?$/.exec(requirement.trim());
  if (!match) return false;
  const [, operator, version, wildcard] = match;
  const parts = version.split(".").map(Number);
  if (wildcard || operator === "=") {
    return (!wildcard || !operator && parts.length < 3) && parts.every((part, index) => part === pinned[index]);
  }
  const firstDifference = pinned.findIndex((part, index) => part !== (parts[index] ?? 0));
  if (firstDifference >= 0 && pinned[firstDifference] < (parts[firstDifference] ?? 0)) return false;
  const requiredPrefix = operator === "~" ? Math.min(2, parts.length) :
    parts[0] > 0 || parts.length === 1 ? 1 : parts[1] > 0 || parts.length === 2 ? 2 : 3;
  return parts.slice(0, requiredPrefix).every((part, index) => part === pinned[index]);
}

function localManifest(directory: string, path: string) {
  if (!path.trim() || /^(?:\/|[a-zA-Z]:)|[\\\x00-\x1f\x7f]/.test(path)) {
    throw new Error(`Use a workspace-relative Cargo path for ${JSON.stringify(path)}.`);
  }
  const parts = directory.split("/").filter(Boolean);
  for (const part of path.split("/")) {
    if (!part || part === ".") continue;
    if (part !== "..") parts.push(part);
    else if (parts.pop() === undefined) throw new Error(`Cargo dependency path ${JSON.stringify(path)} leaves the workspace.`);
  }
  const manifest = [...parts, cargoName].join("/");
  validateRustInputPath(manifest);
  return manifest;
}

export async function planRustBuild(source: string, paths: string[], readManifest: (path: string) => Promise<string>): Promise<BuildPlan> {
  const workspace = new Set([...paths, source]);
  const root = cargoManifestPath(source, paths);
  if (root === undefined) {
    const directory = directoryOf(source);
    const relatives = [...workspace].filter(path => path !== source && path.startsWith(directory) && /\.rs$/i.test(path)).sort();
    const files = [source, ...relatives].map(path => ({ path, guestPath: `src/${path.slice(directory.length)}` }));
    const settings = { edition: "2024", crate: "pulse_lab_browser_recorder", packageName: "", packageVersion: "" };
    const plan = { files, targetPath: "target.json",
      crates: [{ entry: files[0].guestPath, settings, dependencies: bundledDependencies }] };
    validatePlan(plan);
    return plan;
  }

  const crates: RustBuildUnit[] = [];
  const packageFiles: FilePlan[][] = [];
  const active = new Set<string>();
  const built = new Map<string, number>();

  async function visit(manifest: string): Promise<number> {
    const cached = built.get(manifest);
    if (cached !== undefined) return cached;
    if (active.has(manifest)) throw new Error(`Cargo path dependency cycle at ${manifest}.`);
    if (active.size + built.size >= maxRustCrates) throw new Error(`A browser Rust build supports up to ${maxRustCrates} workspace crates.`);
    if (!workspace.has(manifest)) throw new Error(`Save the Cargo path dependency manifest at ${manifest}.`);
    active.add(manifest);
    const directory = directoryOf(manifest);
    const document: Table = parse(await readManifest(manifest));
    const pkg = table(document.package, "[package]");
    const lib = table(document.lib, "[lib]");
    if (typeof pkg.name !== "string" || (pkg.edition !== undefined && typeof pkg.edition !== "string") ||
        (pkg.version !== undefined && typeof pkg.version !== "string") || (lib.name !== undefined && typeof lib.name !== "string") ||
        (lib.path !== undefined && typeof lib.path !== "string")) {
      throw new Error("Use an explicit Cargo package name and library settings for browser Rust.");
    }
    if ((pkg.build !== undefined && pkg.build !== false) ||
        (pkg.build !== false && workspace.has(directory + "build.rs")) ||
        Object.keys(table(document["build-dependencies"], "[build-dependencies]")).length ||
        Object.keys(table(document.target, "[target]")).length ||
        Object.entries(table(document.features, "[features]")).some(([key, value]) =>
          key !== "default" || !Array.isArray(value) || value.length)) {
      throw new Error("The browser Rust compiler supports libraries with fixed dependencies and no Cargo build scripts or custom features.");
    }
    const crateTypes = lib["crate-type"];
    if (lib["proc-macro"] || (crateTypes !== undefined && (!Array.isArray(crateTypes) ||
        !(manifest === root ? crateTypes.includes("cdylib") : crateTypes.includes("rlib") || crateTypes.includes("lib"))))) {
      throw new Error(manifest === root ? "Use a Cargo library with the cdylib crate type for a browser recorder."
        : `The Cargo path dependency ${manifest} must produce a Rust library.`);
    }
    const settings = {
      edition: pkg.edition ?? "2015",
      crate: (lib.name ?? pkg.name).replace(/-/g, "_"),
      packageName: pkg.name,
      packageVersion: pkg.version ?? "0.0.0",
    };
    validateRustBuildSettings(settings);
    const entry = (lib.path ?? "src/lib.rs").replace(/^(?:\.\/)+/, "");
    if (!/\.rs$/i.test(entry)) throw new Error("Choose a Rust library source file in Cargo.toml.");
    validateRustInputPath(entry);
    if (!workspace.has(directory + entry)) throw new Error(`Save the Cargo library source ${directory + entry}.`);
    const inDirectory = [...workspace].filter(path => path.startsWith(directory)).sort();
    const nestedPackages = inDirectory.filter(path => path !== manifest && path.endsWith("/Cargo.toml")).map(directoryOf);
    const relativePaths = inDirectory.filter(path => path !== directory + entry &&
      !(manifest === root && path === directory + "target.json") && !path.startsWith(directory + "target/") &&
      !nestedPackages.some(nested => path.startsWith(nested)));
    const files = [directory + entry, ...relativePaths].map(path => ({ path, guestPath: "workspace/" + path }));
    const links = await resolveDependencies(document.dependencies, directory);
    const index = crates.length;
    crates.push({
      entry: files[0].guestPath, manifest: "workspace/" + manifest, settings,
      dependencies: manifest === root
        ? [...links, ...bundledDependencies.filter(({ alias }) => !links.some(link => link.alias === alias))]
        : links,
    });
    packageFiles.push(files);
    built.set(manifest, index);
    active.delete(manifest);
    return index;
  }

  async function resolveDependencies(value: unknown, directory: string) {
    const links: RustDependency[] = [];
    for (const [key, declaration] of Object.entries(table(value, "[dependencies]"))) {
      const spec = typeof declaration === "string" ? { version: declaration } : table(declaration, `[dependencies.${key}]`);
      const supported = ["version", "path", "features", "default-features", "package"];
      const name = spec.package ?? key;
      const features = spec.features ?? [];
      if (typeof name !== "string" || Object.keys(spec).some(field => !supported.includes(field)) ||
          (spec.path !== undefined && (typeof spec.path !== "string" || !spec.path.trim())) ||
          (spec["default-features"] !== undefined && spec["default-features"] !== true) || !Array.isArray(features)) {
        throw new Error(`Use a saved Cargo library path or a bundled dependency for ${key}.`);
      }
      const alias = key.replace(/-/g, "_");
      const pinned = Object.prototype.hasOwnProperty.call(dependencies, name) ? dependencies[name as keyof typeof dependencies] : undefined;
      if (pinned && (name === "cudaq-pulse" || spec.path === undefined)) {
        if (features.some(feature => typeof feature !== "string" || !pinned.features.includes(feature)) ||
            (spec.version === undefined ? typeof spec.path !== "string" :
              typeof spec.version !== "string" || !compatibleVersion(spec.version, pinned.version))) {
          throw new Error(`Cargo dependency ${name} must use the bundled ${pinned.version.join(".")} package and features.`);
        }
        links.push({ alias, library: name === "cudaq-pulse" ? "cudaq_pulse" : "serde_json" });
      } else {
        if (typeof spec.path !== "string") throw new Error(`The browser Rust compiler does not bundle Cargo dependency ${JSON.stringify(name)}.`);
        if (features.length) throw new Error(`Workspace Cargo dependency ${key} must use the library's default settings.`);
        const index = await visit(localManifest(directory, spec.path));
        const { crate, packageName, packageVersion } = crates[index].settings;
        if (packageName !== name) throw new Error(`Cargo dependency ${key} resolves to package ${packageName}. Set package = ${JSON.stringify(packageName)} to use an alias.`);
        if (spec.version !== undefined && (typeof spec.version !== "string" ||
            (packageVersion.includes("-") ? spec.version.trim().replace(/^=/, "") !== packageVersion :
              !compatibleVersion(spec.version, packageVersion.split("+")[0].split(".").map(Number))))) {
          throw new Error(`Cargo dependency ${key} has workspace version ${packageVersion}.`);
        }
        links.push({ alias: spec.package === undefined ? crate : alias, library: index });
      }
    }
    return links;
  }

  const main = await visit(root);
  if (!packageFiles[main].some(file => file.path === source)) throw new Error("Choose a Rust source in the Cargo library package.");
  const files = [...packageFiles[main], ...packageFiles.slice(0, main).flat()];
  const plan = { files, crates, targetPath: "workspace/" + directoryOf(root) + "target.json" };
  validatePlan(plan);
  return plan;
}

function validatePlan(plan: BuildPlan) {
  for (const file of plan.files) validateRustInputPath(file.path);
  validateRustBuildGraph(plan, plan.files.map(file => file.guestPath));
}
