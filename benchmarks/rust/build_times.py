# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure builds of a small Rust application against a prebuilt C library."""

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "rust"
TARGET = RUST / "cudaq-pulse-bench/fixtures/target.json"
PROGRAM = ROOT / "tests/parity/fixtures/load_width.mlir"
BUDGETS = {
    "Load-only clean": 30,
    "Load-only one-line edit": 2,
    "Macros clean": 30,
    "Macros one-line edit": 2,
    "Macros added clean build time": 12,
}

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
    edit = timed_build("edit")
    executable = target_dir / "debug/pulse-build-benchmark"
    duration = subprocess.check_output([executable], cwd=RUST, text=True).strip()
    if duration != "42":
        raise ValueError(f"{mode} application returned {duration!r}, expected 42 cycles")
    return {"clean": clean, "edit": edit}


def read_build_times(summary: Path, commit: str) -> dict[str, float]:
    """Validate the revision, all measured durations, and their recorded budgets."""
    data = json.loads(summary.read_bytes())
    if not isinstance(data, dict) or data.get("commit") != commit:
        raise ValueError("Rust build timings identify a different commit")
    checks = data.get("checks")
    if not isinstance(checks, dict) or checks.keys() != BUDGETS.keys():
        raise ValueError("Rust build timings must include all five budget checks")
    durations = {}
    for name, limit in BUDGETS.items():
        row = checks[name]
        if not isinstance(row, dict) or row.get("limit_seconds") != limit:
            raise ValueError(f"Rust build timing has the wrong budget for {name}")
        elapsed = row.get("seconds")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed):
            raise ValueError(f"Rust build timing has an invalid duration for {name}")
        durations[name] = elapsed
    added = "Macros added clean build time"
    if any(elapsed <= 0 for name, elapsed in durations.items() if name != added):
        raise ValueError("Measured Rust build durations must be positive")
    if not math.isclose(
        durations[added], durations["Macros clean"] - durations["Load-only clean"], abs_tol=1e-9
    ):
        raise ValueError("Reported Rust macros build overhead does not match the clean timings")
    return durations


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

    durations = {
        "Load-only clean": plain["clean"],
        "Load-only one-line edit": plain["edit"],
        "Macros clean": macros["clean"],
        "Macros one-line edit": macros["edit"],
        "Macros added clean build time": macros["clean"] - plain["clean"],
    }
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    cargo = subprocess.check_output(["cargo", "--version"], cwd=RUST, text=True).strip()
    checks = {
        name: {"seconds": elapsed, "limit_seconds": BUDGETS[name], "pass": elapsed <= BUDGETS[name]}
        for name, elapsed in durations.items()
    }
    summary = {"commit": commit, "cargo": cargo, "checks": checks}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("### Rust user build time\n")
    print("| Build | Seconds | Budget | Result |\n| --- | ---: | ---: | --- |")
    for name, elapsed in durations.items():
        limit = BUDGETS[name]
        result = "pass" if checks[name]["pass"] else "over budget"
        print(f"| {name} | {elapsed:.3f} | {limit} | {result} |")
    return int(args.strict and any(not check["pass"] for check in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
