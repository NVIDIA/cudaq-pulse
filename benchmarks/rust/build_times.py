# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure builds of a small Rust application against a prebuilt C library."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "rust"
TARGET = RUST / "cudaq-pulse-bench/fixtures/target.json"
PROGRAM = ROOT / "tests/parity/fixtures/load_width.mlir"
CLEAN_LIMIT = 30
EDIT_LIMIT = 2
MACROS_LIMIT = 12

LOADED_APPLICATION = """\
use cudaq_pulse::{LoadOptions, LoadValue, Target, compiler::load};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!("target.json"))?;
    let values = [("width", LoadValue::Integer(@DURATION@))]; // remnant-ok: Rust loader value
    let options = LoadOptions {
        schedule: Some("asap"),
        values: &values,
        ..LoadOptions::new("shot", target.clock_ghz(), 2)
    };
    let scheduled = load(include_bytes!("pulse.mlir"), &target, &[0, 1], &options)?;
    println!("{}", scheduled.duration_cycles()?);
    Ok(())
}
"""

MACRO_KERNEL = """\
#[cudaq_pulse::kernel]
fn pulse() -> cudaq_pulse::BuildResult<()> {
    let qudit = qudit(0)?;
    let mut line = drive_line(&qudit)?;
    let waveform = square(@DURATION@, 0.05)?;
    drive(&mut line, waveform)?;
    Ok(())
}
"""

MACRO_APPLICATION = """\
use cudaq_pulse::{CompileOptions, Target, compile};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::from_json(include_str!("target.json"))?;
    let kernel = pulse(&target)?;
    let scheduled = compile(&kernel, &CompileOptions::default())?.lower(&[])?;
    println!("{}", scheduled.duration_cycles()?);
    Ok(())
}

"""


def measure(application: Path, output: Path, mode: str, macros: bool) -> dict[str, float]:
    application.mkdir()
    source = application / "src"
    source.mkdir()
    shutil.copyfile(TARGET, source / "target.json")
    if not macros:
        shutil.copyfile(PROGRAM, source / "pulse.mlir")
    shutil.copyfile(RUST / "Cargo.lock", application / "Cargo.lock")
    manifest = application / "Cargo.toml"
    package = json.dumps(str(RUST / "cudaq-pulse"))
    manifest.write_text(
        '[package]\nname = "pulse-build-benchmark"\nversion = "0.1.0"\nedition = "2024"\n'
        "[dependencies.cudaq-pulse]\n"
        f"path = {package}\ndefault-features = {str(macros).lower()}\n"
    )
    main = source / "main.rs"
    template = MACRO_APPLICATION + MACRO_KERNEL if macros else LOADED_APPLICATION
    main.write_text(template.replace("@DURATION@", "40"))

    # Keep the workspace lockfile's dependency versions while resolving the
    # external application's package. Both builds run offline after this.
    args = ["--manifest-path", str(manifest), "--offline"]
    subprocess.run(
        ["cargo", "metadata", "--format-version=1", *args],
        cwd=RUST,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    target_dir = application / "target"
    command = ["cargo", "build", "--timings", "--locked", "--target-dir", str(target_dir), *args]

    def timed_build(phase: str) -> float:
        start = perf_counter()
        subprocess.run(command, cwd=RUST, check=True)
        elapsed = perf_counter() - start
        shutil.copyfile(
            target_dir / "cargo-timings/cargo-timing.html", output / f"{mode}-{phase}.html"
        )
        return elapsed

    clean = timed_build("clean")
    main.write_text(template.replace("@DURATION@", "42"))
    return {"clean": clean, "edit": timed_build("edit")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for Cargo timings and summary.json")
    parser.add_argument("--strict", action="store_true", help="fail when a build exceeds a budget")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cargo", "fetch", "--locked"], cwd=RUST, check=True)
    with tempfile.TemporaryDirectory(prefix="cudaq-pulse-build-") as directory:
        workspace = Path(directory)
        plain = measure(workspace / "loaded", args.output, "loaded", macros=False)
        macros = measure(workspace / "macros", args.output, "macros", macros=True)

    budgets = {
        "Load-only clean": (plain["clean"], CLEAN_LIMIT),
        "Load-only one-line edit": (plain["edit"], EDIT_LIMIT),
        "Macros clean": (macros["clean"], CLEAN_LIMIT),
        "Macros one-line edit": (macros["edit"], EDIT_LIMIT),
        "Macros added clean build time": (macros["clean"] - plain["clean"], MACROS_LIMIT),
    }
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    cargo = subprocess.check_output(["cargo", "--version"], cwd=RUST, text=True).strip()
    checks = {
        name: {"seconds": elapsed, "limit_seconds": limit, "pass": elapsed <= limit}
        for name, (elapsed, limit) in budgets.items()
    }
    summary = {"commit": commit, "cargo": cargo, "checks": checks}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("### Rust user build time\n")
    print("| Build | Seconds | Budget | Result |\n| --- | ---: | ---: | --- |")
    for name, (elapsed, limit) in budgets.items():
        result = "pass" if checks[name]["pass"] else "over budget"
        print(f"| {name} | {elapsed:.3f} | {limit} | {result} |")
    return int(args.strict and any(not check["pass"] for check in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
