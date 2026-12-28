# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a registered Rust kernel in its selected Cargo environment."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

from capi import PulseABI
from worker import capabilities, locate_library, resolve_source


def locate_rust_library(profile):
    if value := profile.get("rust_capi_library"):
        return locate_library({"capi_library": value})
    return locate_library(profile)


def build_environment(profile, library, cargo):
    environment = os.environ.copy()
    if library.parent.name == "lib":
        environment["CUDAQ_PULSE_C_DIR"] = str(library.parent.parent)
    elif library.parent.name == "capi" and library.parent.parent.name == "core":
        environment["CUDAQ_PULSE_BUILD_DIR"] = str(library.parent.parent.parent)
        environment.pop("CUDAQ_PULSE_C_DIR", None)
    else:
        raise ValueError(
            "Rust workers require the library under an install's lib/ or a CMake build's core/capi/"
        )
    for field, cargo_variable in (
        ("cargo_home", "CARGO_HOME"),
        ("cargo_target_dir", "CARGO_TARGET_DIR"),
    ):
        if profile.get(field):
            environment[cargo_variable] = str(Path(profile[field]).expanduser().resolve())
    if profile.get("rustup_toolchain"):
        environment["RUSTUP_TOOLCHAIN"] = profile["rustup_toolchain"]
    if Path(cargo).is_absolute() and (Path(cargo).parent / "rustc").is_file():
        environment["PATH"] = str(Path(cargo).parent) + os.pathsep + environment.get("PATH", "")
    runtime_library = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
    environment[runtime_library] = os.pathsep.join(
        filter(None, (str(library.parent), environment.get(runtime_library)))
    )
    return environment


def derive_composed_target(request, profile, root):
    from pulselab.toolchain import python_command

    payload = {
        "action": "derive_rust_target",
        "root": str(root),
        "target": request["target"],
        "options": request["routine"]["options"],
    }
    try:
        process = subprocess.run(
            [python_command(profile, root), "-m", "pulselab.electronics_worker"],
            cwd=root,
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError(
            "The workspace Python SDK timed out deriving the Rust electronics target"
        ) from error
    if process.stderr:
        print(process.stderr, end="", file=sys.stderr)
    if process.returncode:
        raise ValueError("The workspace Python SDK could not derive the Rust electronics target")
    try:
        response = json.loads(process.stdout)
    except json.JSONDecodeError as error:
        raise ValueError(
            "The workspace Python SDK returned an invalid Rust electronics target"
        ) from error
    if "error" in response:
        raise ValueError(response["error"])
    return response["result"]


def execute(request):
    if request.get("version") != 1 or request.get("action") not in {"describe", "compile", "run"}:
        raise ValueError("Expected Pulse Lab worker protocol v1 describe, compile, or run")
    profile = request.get("environment", {})
    cargo = profile.get("cargo", "cargo")
    library = locate_rust_library(profile)
    declared = capabilities(PulseABI(library))
    declared.update(
        engine="CUDA-Q Pulse Rust frontend",
        inputs=["rust-kernel"],
        simulation="Rust frontend CPU simulation, including its modeled branches",
    )
    if request["action"] == "describe":
        return {"version": 1, "ok": True, "capabilities": declared}

    root = Path(request["project_root"]).resolve(strict=True)
    routine = request["routine"]
    source = resolve_source(root, routine["source"])
    entry = routine.get("entry") or "lab_kernel"
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
        raise ValueError("The Rust worker requires the name of a public Rust entry function")
    options = routine.get("options", {})
    simulation = options.get("simulation")
    iq = isinstance(simulation, dict) and simulation.get("iq", False)
    if request["action"] == "run" and type(iq) is not bool:
        raise ValueError("routine.options.simulation.iq must be a boolean")
    system_file = options.get("system_file")
    target_json = options.get("target_json")
    if not system_file and not target_json:
        raise ValueError(
            "Set routine.options.system_file or target_json to a project-relative CUDA-Q "
            "Pulse system or target file"
        )
    resolve_source(root, system_file or target_json)
    if composition := options.get("control_composition"):
        if not system_file:
            raise ValueError("A Rust electronics composition needs routine.options.system_file")
        resolve_source(root, composition)
        request = {**request, "composed_target": derive_composed_target(request, profile, root)}
    crate_value = profile.get("rust_crate") or os.environ.get("PULSE_LAB_RUST_CRATE")
    if not crate_value:
        raise ValueError("Set environment.rust_crate to the CUDA-Q Pulse Rust package directory")
    crate = Path(crate_value).expanduser().resolve(strict=True)
    if not (crate / "Cargo.toml").is_file():
        raise ValueError("environment.rust_crate must contain the CUDA-Q Pulse package Cargo.toml")

    environment = build_environment(profile, library, cargo)
    with tempfile.TemporaryDirectory(prefix="pulselab-rust-") as directory:
        package = Path(directory)
        # Distinct harnesses need distinct Cargo identities even when they share a dependency cache.
        name = f"pulse-lab-rust-kernel-{uuid4().hex}"
        result_file = package / "response.json"
        environment["PULSE_LAB_RUST_RESULT"] = str(result_file)
        (package / "src").mkdir()
        manifest = (
            f'[package]\nname = "{name}"\nversion = "0.0.0"\nedition = "2024"\n'
            "[features]\nreadout-iq = []\n"
            '[dependencies]\nserde = "1"\nserde_json = "1"\n'
            f"cudaq-pulse = {{ path = {json.dumps(str(crate), ensure_ascii=False)} }}\n"
        )
        (package / "Cargo.toml").write_text(manifest, encoding="utf-8")
        template = Path(__file__).with_name("rust_runner.rs.in").read_text(encoding="utf-8")
        harness = re.sub(
            r"__SOURCE_PATH__|__ENTRY__",
            lambda match: (
                json.dumps(str(source), ensure_ascii=False)
                if match.group() == "__SOURCE_PATH__"
                else entry
            ),
            template,
        )
        (package / "src" / "main.rs").write_text(harness, encoding="utf-8")
        manifest_arguments = ["--manifest-path", str(package / "Cargo.toml"), "--quiet"]
        command = [cargo, "run", *manifest_arguments, "--bin", name]
        if request["action"] == "run" and iq:
            command.extend(("--features", "readout-iq"))
        if profile.get("offline", True):
            command.append("--offline")
        completed = subprocess.run(
            command,
            cwd=root,
            env=environment,
            text=True,
            input=json.dumps(request),
            capture_output=True,
            check=False,
        )
        # Cargo removes only this invocation's runner and retains compiled SDK dependencies.
        try:
            cleaned = subprocess.run(
                [cargo, "clean", *manifest_arguments, "--package", name, "--offline"],
                cwd=root,
                env=environment,
                text=True,
                errors="replace",
                capture_output=True,
                check=False,
            )
            if cleaned.returncode:
                print(
                    f"Could not clean the Rust worker package: {cleaned.stderr.strip()}",
                    file=sys.stderr,
                )
        except OSError as error:
            print(f"Could not clean the Rust worker package: {error}", file=sys.stderr)
        for log in (completed.stdout, completed.stderr):
            if log:
                print(log, end="", file=sys.stderr)
        if completed.returncode != 0:
            detail = (completed.stderr.strip() or completed.stdout.strip())[-12000:]
            if any(
                pattern in completed.stderr
                for pattern in (
                    "no method named `readout_line_named`",
                    "cannot find function `readout_line_named`",
                )
            ):
                detail = (
                    "The selected CUDA-Q Pulse Rust crate lacks named readout support. "
                    "Select a crate with Recorder::readout_line_named in the "
                    "workspace environment.\n\n" + detail
                )
            if iq and any(
                pattern in completed.stderr
                for pattern in (
                    "unresolved imports `cudaq_pulse::simulation::Iq",
                    "no method named `iq`",
                    "has no field named `iq`",
                )
            ):
                detail = (
                    "The selected CUDA-Q Pulse Rust crate lacks simulator IQ support. "
                    "Select a crate with SimOptions::iq and SimulationResult::iq in the "
                    "workspace environment.\n\n" + detail
                )
            raise ValueError(f"Cargo run failed ({completed.returncode}): {detail}")
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError("The Rust entry exited without a valid Pulse Lab response") from error
    if result.get("ok"):
        result["capabilities"] = declared
    return result


def main():
    try:
        response = execute(json.load(sys.stdin))
    except (OSError, ValueError, TypeError, KeyError) as error:
        response = {
            "version": 1,
            "ok": False,
            "error": str(error),
            "diagnostics": [{"severity": "error", "message": str(error)}],
        }
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
