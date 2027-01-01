# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report what this cudaq-pulse installation contains and whether it works.

    python -m cudaq_pulse.doctor                     # exit 0 if CPU simulation works and
                                                     # GPU simulation works or is not set up
    python -m cudaq_pulse.doctor --json              # the same report as one JSON object
    python -m cudaq_pulse.doctor --allow-no-gpu      # also exit 0 if a CUDA extra is
                                                     # installed but no device is usable
    python -m cudaq_pulse.doctor --expect-no-device  # exit 0 if GPU libraries load
                                                     # but no GPU device exists
    python -m cudaq_pulse.doctor --setup-editor      # configure mypy and ruff for
                                                     # the kernel language
    python -m cudaq_pulse.doctor --system transmon_lattice:4
    python -m cudaq_pulse.doctor --system lab.json   # check a quantum system file
    python -m cudaq_pulse.doctor --system lab.json --json

The compiler and CPU simulation checks always run; any failure there exits
non-zero. So does one of the cudaq-pulse-opt MLIR driver, from the
cudaq-pulse-tools distribution, which an installed cudaq-pulse requires at
its own version, and whose ``--version`` must print it. GPU simulation is set
up once a CUDA extra is installed or ``CUDAQ_PULSE_CUDA`` or
``CUDM_RUNTIME_LIB`` is set; then it must work too, so that a driver too old
for the extra, or both extras installed, exits non-zero. ``--json`` prints the
same report as one JSON object, a key for each line, with the same exit code.
``--system NAME|FILE`` instead checks a registered quantum system or a system
file, as accepted by ``--quantum-system``. It shows the controllers, links
and whether each controller's backend is installed. File diagnostics include
the line and column. With ``--json`` the report is one JSON object. A problem
with the system or a missing backend gives a non-zero exit code.
``--setup-editor`` instead shows the change to the mypy and ruff
configuration of the project in the current directory (or ``--project``)
and writes it only when confirmed, or with ``--yes``.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import importlib.metadata
import os
import platform
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from . import _build_config
from ._errors import UNSET, Problem, PulseError, _count, _hide
from .runtime import gpu

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["main"]

_DISTRIBUTION = "cudaq-pulse"


def _distribution(name: str) -> importlib.metadata.Distribution | None:
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class _Report:
    """The installation report. Each field is kept under its key for ``--json``
    and written as the text lines made from the same value; ``write`` is
    ``None`` for ``--json``."""

    def __init__(self, write: Callable[[str], None] | None) -> None:
        self._write = write
        self.fields: dict[str, Any] = {}

    def add(self, key: str, value: Any, *lines: str) -> None:
        self.fields[key] = value
        if self._write is not None:
            for line in lines:
                self._write(line)


def _check_driver(report: _Report, version: str | None) -> str | None:
    """Locate and run cudaq-pulse-opt; return an error message on failure.

    An installed cudaq-pulse needs the cudaq-pulse-tools distribution of its
    version (pip installs it unless told ``--no-deps``); a source or build
    tree is only reported.
    """
    import shutil

    command, tools = "cudaq-pulse-opt", "cudaq-pulse-tools"
    heading = f"MLIR driver ({command})"
    on_path = shutil.which(command)
    if version is None:
        report.add(
            "mlir_driver",
            {"ok": True, "checked": False, "path": on_path, "error": None},
            f"{heading}: {on_path or 'not on PATH'} (source or build tree; not checked)",
        )
        return None
    install = f"pip install {tools}=={version}"
    driver = _distribution(tools)
    error = None
    executable = None
    if driver is None:
        error = (
            f"{tools} is not installed, and cudaq-pulse {version} requires it "
            f"(installed with --no-deps?): {install}"
        )
    elif driver.version != version:
        error = (
            f"{tools} {driver.version} is installed, and cudaq-pulse {version} "
            f"requires {version}: {install}"
        )
    else:
        files = [f for f in driver.files or () if f.name == command]
        executable = Path(str(driver.locate_file(files[0]))).resolve() if files else None
        if executable is None or not executable.is_file():
            error = (
                f"the {tools} {version} distribution has no {command} executable: "
                f"pip install --force-reinstall {tools}=={version}"
            )
    if error is not None or executable is None:
        error = error or f"{command} has no executable"
        report.add(
            "mlir_driver",
            {"ok": False, "checked": True, "path": None, "error": error},
            f"{heading}: FAILED",
            f"  {error}",
        )
        return error
    import re
    import subprocess

    failure: str | None = None
    llvm = ""
    try:
        result = subprocess.run(
            [str(executable), "--version"], capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        failure = f"{executable} --version failed: {exc}"
    else:
        output = result.stdout.strip()
        printed = re.fullmatch(rf"{command} (\S+) \(LLVM (\S+)\)", output)
        if result.returncode != 0:
            output = result.stderr.strip() or output
            failure = f"{executable} --version exited with {result.returncode}: {output}"
        elif printed is None:
            failure = (
                f"{executable} --version printed {output!r}, not "
                f"'{command} <version> (LLVM <version>)'"
            )
        elif printed.group(1) != version:
            failure = (
                f"{executable} reports version {printed.group(1)}, but its distribution is "
                f"{version}: pip install --force-reinstall {tools}=={version}"
            )
        else:
            llvm = printed.group(2)
    if failure is not None:
        report.add(
            "mlir_driver",
            {"ok": False, "checked": True, "path": str(executable), "error": failure},
            f"{heading}: FAILED",
            f"  {failure}",
        )
        return failure
    notes = []
    if on_path is None:
        notes.append(f"not on PATH; add {executable.parent} to PATH to run it by name")
    elif Path(on_path).resolve() != executable:
        notes.append(f"PATH runs another {command} first: {on_path}")
    report.add(
        "mlir_driver",
        {
            "ok": True,
            "checked": True,
            "version": version,
            "llvm": llvm,
            "path": str(executable),
            "on_path": on_path,
            "notes": notes,
            "error": None,
        },
        f"{heading}: {version} (LLVM {llvm}) at {executable}",
        *(f"  {note}" for note in notes),
    )
    return None


def _check_compiler() -> str | None:
    """JIT a trivial LLVM-dialect module; return an error message on failure."""
    try:
        from ._native._cudaq_pulse_native import MLIRPipeline

        module = MLIRPipeline().jit_llvm_dialect(
            "llvm.func @answer() -> i64 {\n"
            "  %0 = llvm.mlir.constant(42 : i64) : i64\n"
            "  llvm.return %0 : i64\n"
            "}",
            [],
        )
        answer = ctypes.CFUNCTYPE(ctypes.c_int64)(module.lookup("answer"))()
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    if answer != 42:
        return f"the JIT-compiled check returned {answer}, expected 42"
    return None


def _check_cpu_simulation() -> str | None:
    """Simulate a short pulse with the NumPy reference; return an error message on failure."""
    try:
        import numpy as np

        import cudaq_pulse as pulse

        from ._device import Qudit
        from .ops import drive, get_drive_line, square

        @pulse.kernel
        def probe(q: Qudit) -> None:
            drive(get_drive_line(q), square(4, 0.1))

        qudit = pulse.quantum_system("transmon_surface17").qudits[0]
        result = pulse.simulate(pulse.compile(probe).lower(qudit), backend="cpu", levels=2)
        trace = complex(np.trace(result.density_matrix))
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    if not abs(trace - 1) < 1e-9:
        return f"the simulated density matrix has trace {trace}, expected 1"
    return None


def _context_budget(report: _Report) -> bool:
    """Report the shared MLIR context limits; return False if they are invalid."""
    from ._native import _cudaq_pulse_native as native

    try:
        modules, words = native.shared_context_budget()
    except ValueError as error:
        report.add(
            "mlir_context",
            {"ok": False, "error": str(error)},
            "MLIR context reuse: INVALID",
            f"  {error}",
        )
        return False
    sources = [
        f"{name}={os.environ[name]}"
        for name in ("CUDAQ_PULSE_CONTEXT_MAX_MODULES", "CUDAQ_PULSE_CONTEXT_MAX_WORDS")
        if os.environ.get(name)
    ]
    report.add(
        "mlir_context",
        {"ok": True, "max_modules": modules, "max_words": words, "sources": sources},
        f"MLIR context reuse: up to {modules} modules or {words} packed words per "
        f"context ({', '.join(sources) if sources else 'defaults'})",
    )
    return True


def _kernel_settings(report: _Report) -> bool:
    """Report the quantum systems, backends, process quantum system and cache size;
    return False if the process quantum system or the cache size is invalid."""
    from . import backends
    from .kernel._kernel import CACHE_SIZE_ENV, _cache_size
    from .quantum_systems._registry import (
        ENV_VAR,
        available_quantum_systems,
        current_quantum_system,
    )

    ok = True
    systems = list(available_quantum_systems())
    report.add("quantum_systems", systems, f"Quantum systems available: {', '.join(systems)}")
    installed = list(backends.available())
    report.add(
        "controller_backends",
        installed,
        f"Controller backends installed: {', '.join(installed) or 'none'}",
    )
    if not os.environ.get(ENV_VAR):
        report.add(
            "process_quantum_system",
            {"ok": True, "name": None},
            f"Process quantum system: none ({ENV_VAR} is not set; "
            "kernels run on their qudits' quantum system)",
        )
    else:
        try:
            quantum_system = current_quantum_system()
        except Exception as error:
            report.add(
                "process_quantum_system",
                {"ok": False, "error": str(error)},
                "Process quantum system: INVALID",
                f"  {error}",
            )
            ok = False
        else:
            qudits = len(quantum_system.layout)
            report.add(
                "process_quantum_system",
                {
                    "ok": True,
                    "name": quantum_system.name,
                    "source": quantum_system.source,
                    "qudits": qudits,
                },
                f"Process quantum system: {quantum_system.name} "
                f"({quantum_system.source}, {_count(qudits, 'qudit')})",
            )
    try:
        size = _cache_size(None)
    except ValueError as error:
        report.add(
            "kernel_cache",
            {"ok": False, "error": str(error)},
            "Kernel cache: INVALID",
            f"  {error}",
        )
        return False
    source = (
        f"{CACHE_SIZE_ENV}={os.environ[CACHE_SIZE_ENV]}"
        if os.environ.get(CACHE_SIZE_ENV)
        else "default"
    )
    report.add(
        "kernel_cache",
        {"ok": True, "size": size, "source": source},
        f"Kernel cache: {size} specializations per kernel ({source})",
    )
    return ok


def _installed_extras() -> list[str]:
    installed = []
    for major in gpu._SUPPORTED_MAJORS:
        name = f"cudensitymat-cu{major}"
        try:
            installed.append(f"[cu{major}] ({name} {importlib.metadata.version(name)})")
        except importlib.metadata.PackageNotFoundError:
            pass
    return installed


def _report_libraries(major: int, report: _Report) -> None:
    libraries = gpu._CUDA_WHEEL_LIBRARIES[major]
    found, _ = gpu._locate_cuda_wheel_libraries(libraries, gpu._installed_package_roots)
    by_name = {path.name: path for path in found}
    values: dict[str, dict[str, str | None]] = {}
    lines = [f"  CUDA {major} libraries:"]
    for relative in libraries:
        name = relative.rsplit("/", 1)[1]
        path = by_name.get(name)
        if path is None:
            values[name] = {"path": None, "error": None}
            lines.append(f"    {name:<24} not installed as a Python package")
            continue
        try:
            ctypes.CDLL(str(path), mode=ctypes.RTLD_LOCAL)
        except OSError as error:
            values[name] = {"path": str(path), "error": str(error)}
            lines.append(f"    {name:<24} FAILED: {error}")
        else:
            values[name] = {"path": str(path), "error": None}
            lines.append(f"    {name:<24} {path}")
    report.add("cuda_libraries", {"cuda_major": major, "libraries": values}, *lines)


def _gpu_setup() -> str | None:
    """What asks for GPU simulation: an installed CUDA extra or a runtime
    variable; ``None`` if nothing does."""
    installed = gpu._installed_cuda_majors()
    if installed:
        names = " and ".join(f"cudaq-pulse[cu{major}]" for major in installed)
        return f"{names} {'is' if len(installed) == 1 else 'are'} installed"
    for name in (gpu._SELECT_ENV, gpu._OVERRIDE_ENV):
        if os.environ.get(name):
            return f"{name} is set"
    return None


def _gpu_hint() -> str:
    extras = " or ".join(
        f'pip install "cudaq-pulse[cu{major}]" (NVIDIA driver {release} or newer)'
        for major, (_, release) in gpu._MINIMUM_DRIVER.items()
    )
    where = "" if sys.platform.startswith("linux") else ", on Linux with an NVIDIA GPU"
    return f"To enable GPU simulation{where}: {extras}."


def _diagnose_gpu(report: _Report) -> gpu.GpuRuntimeError | None:
    """Report the GPU path step by step; return its outcome (``None`` if usable)."""
    built = sorted(_build_config.GPU_RUNTIME_LIBRARIES)
    runtimes = {
        str(major): {
            "library": _build_config.GPU_RUNTIME_LIBRARIES[major],
            "cuda": _build_config.CUDA_VERSIONS.get(major, "?"),
            "cudensitymat": _build_config.CUDENSITYMAT_VERSIONS.get(major, "?"),
        }
        for major in built
    }
    report.add(
        "gpu_runtime",
        {"built_in": bool(_build_config.GPU_RUNTIME_ENABLED), "runtimes": runtimes},
        f"GPU runtime built in: {'yes' if _build_config.GPU_RUNTIME_ENABLED else 'no'}",
        *(
            f"  CUDA {major}: {runtime['library']} "
            f"(CUDA {runtime['cuda']}, cuDensityMat {runtime['cudensitymat']})"
            for major, runtime in runtimes.items()
        ),
    )
    extras = _installed_extras()
    report.add(
        "cuda_extra", extras, f"CUDA extra installed: {', '.join(extras) if extras else 'none'}"
    )

    if _build_config.GPU_RUNTIME_ENABLED and sys.platform.startswith("linux"):
        try:
            major = gpu._select_cuda_major()
        except gpu.GpuRuntimeError:
            pass
        else:
            _report_libraries(major, report)

    if sys.platform.startswith("linux"):
        driver = gpu._driver_version()
        cuda = gpu._format_cuda_version(driver) if driver is not None else None
        report.add(
            "nvidia_driver",
            {"cuda": cuda},
            "NVIDIA driver: "
            + (
                f"supports CUDA {cuda}"
                if cuda is not None
                else "not found (libcuda.so.1 is not loadable)"
            ),
        )

    try:
        runtime = gpu.require_gpu_runtime()
    except gpu.GpuRuntimeError as error:
        set_up = _gpu_setup() is not None
        status = "unavailable" if set_up else "not set up"
        advice = None if set_up else _gpu_hint()
        report.add(
            "gpu_simulation",
            {
                "status": status,
                "error_class": type(error).__name__,
                "error": str(error),
                "advice": advice,
            },
            f"GPU simulation: {status} ({type(error).__name__})",
            f"  {error}",
            *([f"  {advice}"] if advice is not None else []),
        )
        return error
    report.add(
        "gpu_simulation",
        {
            "status": "ready",
            "cuda_major": runtime.cuda_major,
            "runtime": str(runtime.path),
            "devices": runtime.device_count,
        },
        f"GPU simulation: ready, CUDA {runtime.cuda_major} runtime {runtime.path}",
        f"  devices: {runtime.device_count}",
    )
    return None


def _exit_code(
    outcome: gpu.GpuRuntimeError | None,
    *,
    allow_no_gpu: bool,
    expect_no_device: bool,
    write: Callable[[str], None],
) -> int:
    if expect_no_device:
        if isinstance(outcome, gpu.GpuDeviceUnavailableError):
            write("Result: OK, every GPU library loads and, as expected, no device is usable.")
            return 0
        if outcome is None:
            write("Result: FAILED, --expect-no-device was given but a GPU device is usable.")
        else:
            write(
                "Result: FAILED, the GPU libraries did not load (expected only a missing device)."
            )
        return 1
    if outcome is None:
        write("Result: OK, compilation, CPU simulation and GPU simulation work.")
        return 0
    setup = _gpu_setup()
    if setup is None:
        write("Result: OK, compilation and CPU simulation work; GPU simulation is not set up.")
        return 0
    if allow_no_gpu and (
        isinstance(outcome, (gpu.GpuSupportNotBuiltError, gpu.GpuDeviceUnavailableError))
        or not gpu._installed_cuda_majors()
    ):
        write(
            "Result: OK, compilation and CPU simulation work; "
            "GPU simulation is unavailable (allowed)."
        )
        return 0
    write(f"Result: FAILED, {setup} but GPU simulation does not work (CPU simulation does).")
    return 1


def _problem_line(problem: Problem) -> str:
    text = str(dataclasses.replace(problem, file=None))
    if problem.file is None:
        return f"error: {text}"
    where = [problem.file]
    if problem.line is not None:
        where.append(str(problem.line))
        if problem.column is not None:
            where.append(str(problem.column))
    return f"{':'.join(where)}: error: {text}"


def _problem_json(problem: Problem) -> dict[str, Any]:
    import json

    fields = dataclasses.asdict(problem)
    if not fields["source"]:
        del fields["source"]
    value = fields.pop("value")
    if value is not UNSET:
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            value = repr(value)
        fields["value"] = value
    return fields


def _unreadable(error: OSError, file: str) -> Problem:
    return Problem(f"cannot read the file: {error.strerror or error}", file=file)


def _check_system(spec: str, as_json: bool, write: Callable[[str], None]) -> int:
    """Check a registered quantum system or system file and its controller backends."""
    from ._device import QuantumSystem, quantum_system
    from .quantum_systems._registry import names_system_file, system_directory_error

    problems: tuple[Problem, ...] = ()
    summary: dict[str, Any] | None = None
    dir_error = system_directory_error(spec)
    if dir_error is not None:
        problems = (Problem(dir_error, file=spec),)
    else:
        try:
            dev = QuantumSystem.load(spec) if names_system_file(spec) else quantum_system(spec)
        except PulseError as error:
            problems = error.problems or (Problem(str(error), file=spec),)
            # QuantumSystem.load raises NotFoundError from the OSError of a missing file.
            if isinstance(error.__cause__, OSError):
                problems = (_unreadable(error.__cause__, spec),)
        except OSError as error:
            problems = (_unreadable(error, spec),)
        else:
            summary = {"name": dev.name, "qudits": len(dev.layout), "layout": list(dev.layout)}
            if dev.control_system is not None:
                summary["control_system"], problems = _control_summary(dev.control_system, spec)
    if as_json:
        import json

        report = {
            "file": spec,
            "ok": not problems,
            "quantum_system": summary,
            "problems": [_problem_json(p) for p in problems],
        }
        write(json.dumps(report, indent=2))
        return 1 if problems else 0
    if summary is not None:
        state = "ok" if not problems else "loads"
        qudits = _count(summary["qudits"], "qudit")
        write(f"{spec}: {state}, quantum system {summary['name']} with {qudits}")
        for line in _control_lines(summary.get("control_system")):
            write(f"  {line}")
    for problem in problems:
        write(_problem_line(problem))
    if problems:
        write(f"{spec}: {len(problems)} problem{'' if len(problems) == 1 else 's'}")
    return 1 if problems else 0


def _control_summary(system: Any, spec: str) -> tuple[dict[str, Any], tuple[Problem, ...]]:
    """The controllers and links of *system* as data, and a problem for each
    backend of a controller that is not installed."""
    from . import backends

    installed = set(backends.available())
    controllers = []
    missing = []
    for index, controller in enumerate(system.controllers):
        entry: dict[str, Any] = {
            "model": controller.model,
            "version": controller.version,
            "drive_lines": [q for line in controller.drive_lines for q in line.qudits]
            if system._shares
            else [line[0] for line in controller.drive_lines],
            "readout_lines": [q for line in controller.readout_lines for q in line.qudits]
            if system._shares
            else [line[0] for line in controller.readout_lines],
            "backend": getattr(controller.backend, "name", controller.backend),
        }
        if controller.backend.__class__ is str:
            entry["backend_installed"] = controller.backend in installed
            if not entry["backend_installed"]:
                missing.append(
                    Problem(
                        f"backend {controller.backend!r} is not installed",
                        path=f"control_system.controllers[{index}].backend",
                        value=controller.backend,
                        file=spec,
                        fix="install the package that provides it; python -m "
                        "cudaq_pulse.doctor lists the installed backends",
                    )
                )
        controllers.append(entry)
    links = {
        name: None if link.controllers is None else [system._index(c) for c in link.controllers]
        for name, link in system.links.items()
    }
    return {"controllers": controllers, "links": links}, tuple(missing)


def _control_lines(summary: dict[str, Any] | None) -> list[str]:
    if summary is None:
        return []
    from ._errors import _ranges

    lines = []
    for index, c in enumerate(summary["controllers"]):
        name = c["model"] or "unnamed"
        version = f" version {c['version']}" if c["version"] else ""
        text = (
            f"controllers[{index}]: {name}{version}, drive lines "
            f"{_ranges(c['drive_lines']) if c['drive_lines'] else 'none'}, readout lines "
            f"{_ranges(c['readout_lines']) if c['readout_lines'] else 'none'}"
        )
        if c["backend"] is not None:
            found = (
                "given"
                if "backend_installed" not in c
                else "installed"
                if c["backend_installed"]
                else "not installed"
            )
            text += f", backend {c['backend']} ({found})"
        lines.append(text)
    for name, reached in summary["links"].items():
        whom = "every controller" if reached is None else f"controllers {reached}"
        lines.append(f"link {name!r}: reaches {whom}")
    return lines


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    """Run the diagnostics and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m cudaq_pulse.doctor",
        description="Report what this cudaq-pulse installation contains and whether it works.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--allow-no-gpu",
        action="store_true",
        help="succeed when compilation and CPU simulation work, even if GPU simulation "
        "is set up but unavailable because the build has no GPU runtime or no usable "
        "device or driver exists",
    )
    modes.add_argument(
        "--expect-no-device",
        action="store_true",
        help="succeed only if every GPU library loads and the sole problem is that "
        "no usable GPU device exists",
    )
    modes.add_argument(
        "--setup-editor",
        action="store_true",
        help="show the mypy and ruff configuration the kernel language needs, and "
        "write it when confirmed (pyright-based editors need none)",
    )
    modes.add_argument(
        "--system",
        metavar="NAME|FILE",
        help="check a registered quantum system (e.g. transmon_lattice:4) or a system file, "
        "including its controllers, links and installed backends",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the installation or --system report as one JSON object",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="project directory for --setup-editor (default: the current directory)",
    )
    parser.add_argument(
        "--yes", action="store_true", help="with --setup-editor, write without asking"
    )
    args = parser.parse_args(argv)
    stream = out if out is not None else sys.stdout
    if (args.yes or args.project is not None) and not args.setup_editor:
        parser.error("--yes and --project apply to --setup-editor")
    if args.json and args.setup_editor:
        parser.error("--json does not apply to --setup-editor")
    if args.project is not None and not args.project.is_dir():
        parser.error(f"--project {args.project} is not a directory")
    if args.system is not None:
        return _check_system(args.system, args.json, lambda line: print(line, file=stream))
    if args.setup_editor:
        from ._editor_setup import setup_editor

        def confirm(prompt: str) -> bool:
            return input(prompt).strip().lower() in ("y", "yes")

        return setup_editor(
            args.project if args.project is not None else Path.cwd(),
            assume_yes=args.yes,
            out=stream,
            confirm=confirm if out is None and sys.stdin.isatty() else None,
        )

    def write(line: str) -> None:
        print(line, file=stream)

    report = _Report(None if args.json else write)
    code = _installation_report(
        report, allow_no_gpu=args.allow_no_gpu, expect_no_device=args.expect_no_device
    )
    if args.json:
        import json

        write(json.dumps({**report.fields, "exit_code": code}, indent=2, default=str))
    return code


def _installation_report(report: _Report, *, allow_no_gpu: bool, expect_no_device: bool) -> int:
    """Fill *report* with the installation report; return the exit code."""

    def result(line: str) -> None:
        report.add(
            "result",
            {"ok": line.startswith("Result: OK"), "message": line.removeprefix("Result: ")},
            line,
        )

    package = _distribution(_DISTRIBUTION)
    if package is not None:
        version = package.version
    else:
        from . import __version__

        version = f"{__version__} (not installed as a distribution; source or build tree)"
    report.add("cudaq_pulse", version, f"cudaq-pulse {version}")
    python = (
        f"{platform.python_version()} ({sys.implementation.name}) on "
        f"{platform.system()} {platform.machine()}"
    )
    report.add("python", python, f"Python {python}")
    wheel = package.read_text("WHEEL") if package is not None else None
    if wheel:
        tags = [
            line.split(":", 1)[1].strip() for line in wheel.splitlines() if line.startswith("Tag:")
        ]
        report.add("wheel_tags", tags, f"Wheel tags: {', '.join(tags) or 'unknown'}")
    else:
        report.add("wheel_tags", None, "Wheel tags: none (not installed from a wheel)")

    compiler_error = _check_compiler()
    report.add(
        "compiler",
        {"ok": compiler_error is None, "error": compiler_error},
        f"Compiler (MLIR JIT): {'ok' if compiler_error is None else 'FAILED'}",
        *([f"  {compiler_error}"] if compiler_error is not None else []),
    )
    if not _context_budget(report) and compiler_error is None:
        compiler_error = "invalid MLIR context limits"
    if not _kernel_settings(report) and compiler_error is None:
        compiler_error = "invalid kernel settings"
    driver_error = _check_driver(report, None if package is None else package.version)
    if compiler_error is None:
        cpu_error = _check_cpu_simulation()
        report.add(
            "cpu_simulation",
            {"checked": True, "ok": cpu_error is None, "error": cpu_error},
            f"CPU simulation (NumPy reference): {'ok' if cpu_error is None else 'FAILED'}",
            *([f"  {cpu_error}"] if cpu_error is not None else []),
        )
    else:
        cpu_error = None
        report.add(
            "cpu_simulation",
            {"checked": False, "ok": None, "error": None},
            "CPU simulation (NumPy reference): not checked (the compiler does not work)",
        )

    outcome = _diagnose_gpu(report)
    if compiler_error is not None:
        settings = compiler_error.startswith("invalid ")
        result(f"Result: FAILED, {compiler_error if settings else 'the compiler does not work'}.")
        return 1
    if driver_error is not None:
        result("Result: FAILED, cudaq-pulse-opt does not work.")
        return 1
    if cpu_error is not None:
        result("Result: FAILED, CPU simulation does not work.")
        return 1
    return _exit_code(
        outcome,
        allow_no_gpu=allow_no_gpu,
        expect_no_device=expect_no_device,
        write=result,
    )


if __name__ == "__main__":
    sys.exit(main())
