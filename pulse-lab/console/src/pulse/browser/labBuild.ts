// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** The Pulse Lab build that made a share: the Lab commit, and the compiler revision and C ABI of its engine. */
export interface LabBuild {
  lab: string;
  compiler: string;
  abi: number;
}

const revisionPattern = /^[0-9a-f]{40}$/;

/** This Lab's build, or undefined when it was built without its commit or engine pin (a development server). */
export function labBuild(): LabBuild | undefined {
  const { VITE_PULSE_LAB_COMMIT: lab, VITE_PULSE_COMPILER_REVISION: compiler, VITE_PULSE_COMPILER_ABI: abi } = import.meta.env;
  const build = { lab, compiler, abi: Number(abi) };
  return validLabBuild(build) ? build : undefined;
}

export function validLabBuild(value: unknown): value is LabBuild {
  const build = value as Partial<LabBuild> | null;
  return Boolean(build && typeof build.lab === "string" && revisionPattern.test(build.lab) &&
    typeof build.compiler === "string" && revisionPattern.test(build.compiler) &&
    Number.isInteger(build.abi) && build.abi! >= 0 && build.abi! < 1000);
}

export function sameBuild(a: LabBuild, b: LabBuild) {
  return a.lab === b.lab && a.compiler === b.compiler && a.abi === b.abi;
}

/** The source tree of a Lab commit or compiler revision. */
export function buildSource(revision: string) {
  return `https://github.com/NVIDIA/cudaq-pulse/tree/${revision}`;
}

/**
 * The stamped build of a shared bundle, and the bundle without it. A bundle
 * without a stamp is returned as it is, so it imports as it always has.
 */
export function unstampBundle(payload: string): { payload: string; build?: LabBuild } {
  const document = JSON.parse(payload);
  if (!document || typeof document !== "object" || !("build" in document)) return { payload };
  const { build, ...rest } = document;
  return { payload: JSON.stringify(rest), ...(validLabBuild(build) && { build }) };
}
