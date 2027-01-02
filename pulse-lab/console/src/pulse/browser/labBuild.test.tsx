// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { labBuild, sameBuild, unstampBundle, validLabBuild } from "./labBuild";
import { SharedBuildBanner } from "./LabBuildNotes";

const lab = "a".repeat(40);
const compiler = "b".repeat(40);

function stamp(build: { lab?: string; compiler?: string; abi?: string }) {
  vi.stubEnv("VITE_PULSE_LAB_COMMIT", build.lab ?? "");
  vi.stubEnv("VITE_PULSE_COMPILER_REVISION", build.compiler ?? "");
  vi.stubEnv("VITE_PULSE_COMPILER_ABI", build.abi ?? "");
}

afterEach(() => { vi.unstubAllEnvs(); });

describe("the Lab build stamp", () => {
  it("reads this Lab's build from the environment it was built with", () => {
    stamp({ lab, compiler, abi: "58" });
    expect(labBuild()).toEqual({ lab, compiler, abi: 58 });
    stamp({ compiler, abi: "58" });
    expect(labBuild()).toBeUndefined();
  });

  it("checks stamps", () => {
    expect(validLabBuild({ lab, compiler, abi: 58 })).toBe(true);
    expect(validLabBuild({ lab: "main", compiler, abi: 58 })).toBe(false);
    expect(validLabBuild({ lab, compiler, abi: 58.5 })).toBe(false);
    expect(validLabBuild(null)).toBe(false);
    expect(sameBuild({ lab, compiler, abi: 58 }, { lab, compiler, abi: 59 })).toBe(false);
  });

  it("leaves an unstamped bundle as it is and takes the stamp off a stamped one", () => {
    const bundle = '{ "format": "cudaq-pulse.lab.experiment/1", "source": "" }';
    expect(unstampBundle(bundle)).toEqual({ payload: bundle });
    const build = { lab, compiler, abi: 58 };
    expect(unstampBundle(JSON.stringify({ format: "f", build, source: "" })))
      .toEqual({ payload: JSON.stringify({ format: "f", source: "" }), build });
    expect(unstampBundle(JSON.stringify({ format: "f", build: { lab: "x" } }))).toEqual({ payload: '{"format":"f"}' });
  });

  it("names both builds and links their sources", () => {
    stamp({ lab, compiler, abi: "58" });
    render(<SharedBuildBanner build={{ lab: "c".repeat(40), compiler, abi: 57 }} />);
    const banner = screen.getByRole("status", { name: "Shared from another build" });
    expect(banner.textContent).toMatch(/Made with: Lab cccccccc.*C ABI 57\..*This Lab: Lab aaaaaaaaa.*C ABI 58\./);
    expect(screen.getAllByRole("link").map(link => link.getAttribute("href"))).toEqual([
      `https://github.com/NVIDIA/cudaq-pulse/tree/${"c".repeat(40)}`, `https://github.com/NVIDIA/cudaq-pulse/tree/${compiler}`,
      `https://github.com/NVIDIA/cudaq-pulse/tree/${lab}`, `https://github.com/NVIDIA/cudaq-pulse/tree/${compiler}`,
    ]);
  });
});
