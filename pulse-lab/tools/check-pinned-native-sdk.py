# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and test the native CUDA-Q Pulse CPU SDK, using the browser pin by default."""

import argparse
import ctypes
import json
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]


def executable(name, parser):
    path = shutil.which(str(name))
    if not path:
        parser.error(f"Executable unavailable: {name}")
    # Retain virtual-environment wrappers and rustup proxies.
    return Path(path).absolute()


def export_source(repository, revision, destination):
    destination.mkdir()
    command = ["git", "-C", str(repository), "archive", revision]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as export:
        with tarfile.open(fileobj=export.stdout, mode="r|") as archive:
            archive.extractall(destination, filter="data")
        if export.wait():
            raise subprocess.CalledProcessError(export.returncode, command)


def sdk_abi(source, library):
    header = (source / "core/capi/include/cudaq-pulse-c/cudaq_pulse.h").read_text(encoding="utf-8")
    expected = tuple(
        int(re.search(rf"^#define CQP_ABI_{part}\s+(\d+)", header, re.MULTILINE).group(1))
        for part in ("MAJOR", "MINOR")
    )
    get_version = ctypes.CDLL(str(library)).cqp_abi_version
    get_version.argtypes = ()
    get_version.restype = ctypes.c_uint32
    encoded = get_version()
    actual = (encoded >> 16, encoded & 0xFFFF)
    if actual != expected:
        raise ValueError(
            f"Loaded Pulse ABI {actual[0]}.{actual[1]} disagrees with "
            f"source ABI {expected[0]}.{expected[1]}."
        )
    return f"{actual[0]}.{actual[1]}"


def build_sdk(python, mlir, source, build, jobs, *, frontend):
    subprocess.run(
        [
            "cmake",
            "-G",
            "Ninja",
            "-S",
            str(source),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DMLIR_DIR={mlir}",
            f"-DLLVM_DIR={mlir.with_name('llvm')}",
            f"-DPython3_EXECUTABLE={python}",
            f"-DCUDAQ_PULSE_BUILD_PYTHON={'ON' if frontend else 'OFF'}",
            "-DCUDAQ_PULSE_BUILD_CAPI=ON",
            "-DCUDAQ_PULSE_BUILD_OPT=OFF",
            "-DCUDAQ_PULSE_BUILD_TESTS=OFF",
            "-DCUDAQ_PULSE_BUILD_DOCS=OFF",
            "-DCUDAQ_PULSE_ENABLE_GPU=OFF",
        ],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build), "--parallel", str(jobs), "--target", "pulse"],
        check=True,
    )
    suffix = "dylib" if sys.platform == "darwin" else "so"
    library = (build / "core" / "capi" / f"libcudaq_pulse_c.{suffix}").resolve(strict=True)
    return library, sdk_abi(source, library)


def run_acceptance(python, work, library, sdk_info, environment, parity_args, flags):
    checks = (
        ("check_visual_parity", parity_args, "visual-parity.json"),
        ("check_rust_motion", flags, None),
        ("check_visual_transitions", flags, None),
        ("check_visual_observations", flags, None),
        ("check_visual_pump", flags, "visual-pump.json"),
        ("check_visual_mlir", flags, "visual-mlir.json"),
        ("check_readout_iq", flags, None),
        ("check_native_couplings", flags, None),
        ("check_native_expectation_stops", ["--capi", str(library)], None),
        ("check_native_feedback", flags, None),
        ("check_controller_v2", flags, None),
        ("check_source_starters", flags, None),
    )
    results = {}
    report = {
        "format": "cudaq-pulse.lab.native-acceptance/1",
        **sdk_info,
        "status": "running",
        "checks": results,
    }
    report_path = work / "native-acceptance.json"

    def write_report():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    write_report()
    for index, (name, options, detail_report) in enumerate(checks, start=1):
        log_path = work / f"{name}.log"
        command = [str(python), "-u", "-B", "-m", f"tests.{name}", *options]
        if detail_report:
            command.extend(["--report", str(work / detail_report)])
        print(f"[{index}/{len(checks)}] {name}", flush=True)
        start = time.monotonic()
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen(
                command,
                cwd=APP,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            ) as check:
                for line in check.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                returncode = check.wait()
        status = "failed" if returncode else "passed"
        results[name] = {
            "status": status,
            "returncode": returncode,
            "seconds": round(time.monotonic() - start, 2),
            "log": log_path.name,
        }
        if detail_report and (work / detail_report).is_file():
            results[name]["report"] = detail_report
        write_report()
        print(f"{name} {status}. Log: {log_path}", flush=True)

    failed = [name for name, result in results.items() if result["status"] == "failed"]
    report["status"] = "failed" if failed else "passed"
    write_report()
    print(
        f"Native Pulse SDK acceptance for {sdk_info['pulse_revision']}: "
        f"{len(checks) - len(failed)}/{len(checks)} passed. "
        f"Report: {report_path}",
        flush=True,
    )
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pulse-repository",
        type=Path,
        required=True,
        help="Local CUDA-Q Pulse Git repository containing the selected SDK commit",
    )
    parser.add_argument(
        "--rust-repository",
        type=Path,
        help="Repository containing the pinned Rust SDK, if separate from --pulse-repository",
    )
    parser.add_argument(
        "--revision", help="Full native SDK commit SHA. Defaults to the checked-in browser pin."
    )
    parser.add_argument(
        "--work-dir", type=Path, required=True, help="New directory for source, build and reports"
    )
    parser.add_argument(
        "--mlir-dir",
        type=Path,
        required=True,
        help="Pinned native LLVM/MLIR lib/cmake/mlir directory",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python 3.12 or newer with the pinned build and runtime dependencies",
    )
    parser.add_argument(
        "--cargo", default="cargo", help="Cargo executable from the intended Rust toolchain"
    )
    parser.add_argument(
        "--cargo-home",
        type=Path,
        help="Cargo cache directory. Defaults to a fresh cache under work-dir.",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Use existing cached Rust dependencies"
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument(
        "--case", action="append", help="Select explicit cases within the visual parity check"
    )
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help="Run the native acceptance suite and write logs and native-acceptance.json",
    )
    args = parser.parse_args()

    if sys.platform not in {"darwin", "linux"} or args.jobs < 1:
        parser.error("Use Linux or macOS and a positive build parallelism.")
    python = executable(args.python, parser)
    cargo = executable(args.cargo, parser)
    mlir = args.mlir_dir.resolve()
    llvm = mlir.with_name("llvm")
    if not (mlir / "MLIRConfig.cmake").is_file() or not (llvm / "LLVMConfig.cmake").is_file():
        parser.error("Choose the native MLIR CMake directory with its sibling LLVM directory.")
    revision_path = APP / "tools" / "pages" / "build-browser-engine.sh"
    rust_revision = runpy.run_path(str(revision_path.with_name("prepare-browser-rust.py")))[
        "RUST_SDK_REVISION"
    ]
    if args.revision and not re.fullmatch(r"[0-9a-fA-F]{40}", args.revision):
        parser.error("Use a full 40-character Git commit SHA for --revision.")
    revision = (
        args.revision.lower()
        if args.revision
        else re.search(
            r"^pulse_revision=([0-9a-f]{40})$", revision_path.read_text(), re.MULTILINE
        ).group(1)
    )
    repository = args.pulse_repository.resolve(strict=True)
    rust_repository = (args.rust_repository or repository).resolve(strict=True)
    for checkout, pin in ((repository, revision), (rust_repository, rust_revision)):
        subprocess.run(
            ["git", "-C", str(checkout), "cat-file", "-e", pin + "^{commit}"], check=True
        )
    work = args.work_dir.resolve()
    if work.exists():
        parser.error("Choose a new work directory.")
    work.mkdir(parents=True)
    source = work / "source"
    build = work / "build"
    export_source(repository, revision, source)
    library, abi = build_sdk(python, mlir, source, build, args.jobs, frontend=True)
    print(f"Loaded Pulse C ABI {abi} built from {revision}.", flush=True)
    rust_source, rust_library, rust_abi = source, library, abi
    if rust_revision != revision:
        rust_source = work / "rust-source"
        export_source(rust_repository, rust_revision, rust_source)
        rust_library, rust_abi = build_sdk(
            python, mlir, rust_source, work / "rust-build", args.jobs, frontend=False
        )
    print(f"Loaded Rust SDK C ABI {rust_abi} built from {rust_revision}.", flush=True)
    sdk_info = {
        "pulse_revision": revision,
        "capi_abi": abi,
        "rust_revision": rust_revision,
        "rust_capi_abi": rust_abi,
    }

    cargo_home = args.cargo_home.resolve() if args.cargo_home else work / "cargo-home"
    cargo_target = work / "cargo-target"
    rust_environment = {
        **os.environ,
        "CARGO_HOME": str(cargo_home),
        "CARGO_TARGET_DIR": str(cargo_target),
        "PATH": str(cargo.parent) + os.pathsep + os.environ.get("PATH", ""),
    }
    rust_info = subprocess.check_output(["rustc", "-vV"], text=True, env=rust_environment)
    host = next(
        line.removeprefix("host: ") for line in rust_info.splitlines() if line.startswith("host: ")
    )
    fetch = [
        str(cargo),
        "fetch",
        "--locked",
        "--target",
        host,
        "--manifest-path",
        str(rust_source / "rust" / "Cargo.toml"),
    ]
    if args.offline:
        fetch.append("--offline")
    subprocess.run(fetch, env=rust_environment, check=True)

    python_path = str(build / "python")
    if args.acceptance and os.environ.get("PYTHONPATH"):
        python_path += os.pathsep + os.environ["PYTHONPATH"]
    profile = work / "pulse-lab.json"
    sdk_environment = {
        "python": str(python),
        "cargo": str(cargo),
        "capi_library": str(library),
        "rust_capi_library": str(rust_library),
        "rust_crate": str(rust_source / "rust" / "cudaq-pulse"),
        "cargo_home": str(cargo_home),
        "cargo_target_dir": str(cargo_target),
        "offline": True,
        "variables": {"PYTHONPATH": python_path},
    }
    if toolchain := os.environ.get("RUSTUP_TOOLCHAIN"):
        sdk_environment["rustup_toolchain"] = toolchain
    profile.write_text(
        json.dumps({**sdk_info, "environment": sdk_environment}, indent=2) + "\n",
        encoding="utf-8",
    )

    flags = ["--profile", str(profile), "--scratch", str(work)]
    cases = [flag for case in args.case or () for flag in ("--case", case)]
    parity_args = [*flags, *cases, "--include-abi-035"]
    if tuple(map(int, abi.split("."))) >= (0, 57):
        parity_args.append("--include-named-readout")
    if args.acceptance:
        environment = {**rust_environment, "PYTHONPATH": python_path}
        return run_acceptance(python, work, library, sdk_info, environment, parity_args, flags)
    subprocess.run(
        [
            str(python),
            "-B",
            "-m",
            "tests.check_visual_parity",
            *parity_args,
            "--report",
            str(work / "visual-parity.json"),
        ],
        cwd=APP,
        check=True,
    )
    subprocess.run(
        [str(python), "-B", "-m", "tests.check_rust_motion", *flags], cwd=APP, check=True
    )
    print(f"Native Pulse SDK parity passed for {revision}. Reports and profile are in {work}.")


if __name__ == "__main__":
    raise SystemExit(main())
