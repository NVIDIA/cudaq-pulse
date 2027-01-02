// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/* eslint-env node */

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

/**
 * Set the build stamp that shares carry: the Lab commit (GITHUB_SHA in CI,
 * else the checkout's HEAD) and the compiler revision and C ABI that the
 * browser engine is pinned to. Values already in the environment win.
 */
export function setLabBuildEnv() {
  const env = process.env;
  if (!env.VITE_PULSE_LAB_COMMIT) {
    let commit = env.GITHUB_SHA;
    if (!commit) {
      try {
        commit = execFileSync("git", ["rev-parse", "HEAD"], { cwd: fileURLToPath(new URL(".", import.meta.url)), encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
      } catch { /* Not a checkout: shares go out without a stamp. */ }
    }
    if (commit) env.VITE_PULSE_LAB_COMMIT = commit;
  }
  const engine = readFileSync(new URL("../tools/pages/build-browser-engine.sh", import.meta.url), "utf8");
  env.VITE_PULSE_COMPILER_REVISION ||= engine.match(/^pulse_revision=([0-9a-f]{40})$/m)?.[1] ?? "";
  env.VITE_PULSE_COMPILER_ABI ||= engine.match(/^pulse_abi=(\d+)$/m)?.[1] ?? "";
}
