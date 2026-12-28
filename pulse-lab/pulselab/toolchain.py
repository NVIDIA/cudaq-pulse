# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect the selected recipe's toolchain without launching it."""

from __future__ import annotations

import os
import re
import shutil
import site
import sys
from pathlib import Path

UNCHANGED_ENV = {
    "LANG",
    "PATH",
    "HOME",
    "TMPDIR",
    "SYSTEMROOT",
    "USERPROFILE",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "CUDAQ_PULSE_CAPI_LIBRARY",
}


def worker_environment(profile):
    environment = {
        name: value
        for name, value in os.environ.items()
        if name in UNCHANGED_ENV or name.startswith("LC_")
    }
    environment.update(profile.get("variables", {}))
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def adapter_host_environment(names):
    """Resolve explicitly named host variables for a hardware subprocess."""
    values = {name: os.environ.get(name) for name in names}
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError(
            "Set these variables in the Pulse Lab host environment: " + ", ".join(missing) + "."
        )
    return values


def worker_profile(profile, root):
    selected = {key: value for key, value in profile.items() if key != "variables"}
    for key in (
        "capi_library",
        "rust_capi_library",
        "rust_crate",
        "cargo_home",
        "cargo_target_dir",
        "cargo",
        "python",
    ):
        if selected.get(key) and (key not in {"cargo", "python"} or "/" in selected[key]):
            selected[key] = str(root / Path(selected[key]).expanduser())
    return selected


def python_command(profile, root, *, interpreter="python"):
    python = profile.get(interpreter, profile.get("python", sys.executable))
    return str(root / Path(python).expanduser()) if "/" in python else python


def _check(identifier, label, status, message):
    check = {"id": identifier, "label": label, "status": status, "message": message}
    if status == "missing":
        check["field"] = "python" if identifier == "python_extension" else identifier
    return check


def _executable(command, environment):
    search = os.pathsep.join(
        path
        for path in environment.get("PATH", os.defpath).split(os.pathsep)
        if Path(path).is_absolute()
    )
    # Relative PATH entries would resolve in a future job's captured workspace.
    executable = (
        shutil.which(command, path=search) if search or Path(command).is_absolute() else None
    )
    return Path(executable) if executable else None


def check_hardware_command(adapter, profile):
    """Inspect the process entry point without starting the adapter."""
    environment = worker_environment(profile)
    try:
        environment.update(adapter_host_environment(adapter.get("host_environment", [])))
    except ValueError as error:
        return _check("hardware", "Adapter command", "missing", str(error))
    executable = adapter["command"][0]
    if executable in ("{source}", "{entry}", "{project_root}", "{artifacts_dir}"):
        return _check(
            "hardware",
            "Adapter command",
            "unchecked",
            "The executable resolves from the selected experiment at run time.",
        )
    if "/" in executable and not Path(executable).is_absolute():
        return _check(
            "hardware",
            "Adapter command",
            "unchecked",
            (
                "A relative executable resolves inside the captured workspace. Use its "
                "interpreter or an absolute executable to check it here."
            ),
        )
    found = _executable(executable, environment)
    if found:
        return _check(
            "hardware",
            "Adapter command",
            "ready",
            "Found the executable on the lab host. Device readiness is managed by the adapter.",
        )
    return _check(
        "hardware",
        "Adapter command",
        "missing",
        (
            "Executable unavailable on the lab host. Set its absolute path or add it to the "
            "workspace PATH."
        ),
    )


def _python_package_paths(executable, environment):
    configured = [
        Path(path) for path in environment.get("PYTHONPATH", "").split(os.pathsep) if path
    ]
    paths = [path for path in configured if path.is_absolute()]
    known = not environment.get("PYTHONHOME") and len(paths) == len(configured)
    prefix = executable.parent.parent
    venv = prefix / "pyvenv.cfg"
    actual = executable.resolve()
    version = re.fullmatch(r"python(\d+\.\d+)[a-z]*", actual.name)
    tag = version[1].replace(".", "") if version else None
    if executable == Path(sys.executable):
        paths.extend(Path(path) for path in site.getsitepackages())
        if site.ENABLE_USER_SITE and not environment.get("PYTHONNOUSERSITE"):
            paths.append(Path(site.getusersitepackages()))
        tag = f"{sys.version_info.major}{sys.version_info.minor}"
        return paths, tag, known
    if venv.is_file() and version:
        paths.append(prefix / "lib" / f"python{version[1]}" / "site-packages")
        with venv.open(encoding="utf-8", errors="replace") as stream:
            settings = stream.read(8192).lower()
        isolated = re.search(r"(?m)^include-system-site-packages\s*=\s*false\s*$", settings)
        if isolated:
            return paths, tag, known
    if version:
        for root in dict.fromkeys((prefix, actual.parent.parent)):
            paths.extend(
                root / "lib" / f"python{version[1]}" / folder
                for folder in ("site-packages", "dist-packages")
            )
    return paths, tag, False


def _python_extension(executable, environment):
    label = "CUDA-Q Pulse Python extension"
    try:
        paths, tag, known = _python_package_paths(executable, environment)
        for path in paths:
            if any(path.glob("*cudaq*.pth")):
                known = False
            package = path / "cudaq_pulse"
            if not (package / "__init__.py").is_file():
                continue
            for binary in (package / "_native").glob("_cudaq_pulse_native*.so"):
                version = re.search(r"\.cpython-(\d+)", binary.name)
                if binary.is_file() and (tag is None or version is None or version[1] == tag):
                    return _check(
                        "python_extension",
                        label,
                        "ready",
                        "Found the CUDA-Q Pulse package and its native extension.",
                    )
    except (OSError, RuntimeError):
        known = False
    if not known:
        return _check(
            "python_extension",
            label,
            "unchecked",
            (
                "Confirm that the selected interpreter can import cudaq_pulse. Its package "
                "paths could not be fully checked."
            ),
        )
    return _check(
        "python_extension",
        label,
        "missing",
        (
            "Select a Python interpreter with cudaq_pulse installed, or set PYTHONPATH to the "
            "built Python package in the project environment."
        ),
    )


def _capi_check(profile, environment, rust):
    key = "rust_capi_library" if rust else "capi_library"
    label = "CUDA-Q Pulse Rust C ABI library" if rust else "CUDA-Q Pulse C ABI library"
    value = (
        profile.get(key)
        or profile.get("capi_library")
        or environment.get("CUDAQ_PULSE_CAPI_LIBRARY")
    )
    if not value:
        return _check(
            key,
            label,
            "missing",
            "Select the CUDA-Q Pulse shared library in the project environment.",
        )
    library = Path(value).expanduser()
    try:
        library = library.resolve(strict=True) if library.is_absolute() else None
    except (OSError, RuntimeError):
        library = None
    if library is None or not library.is_file():
        return _check(
            key,
            label,
            "missing",
            "Select an existing CUDA-Q Pulse shared library file in the project environment.",
        )
    if rust and library.parent.name != "lib" and library.parent.parts[-2:] != ("core", "capi"):
        return _check(
            key,
            label,
            "missing",
            (
                "Select a library under an installation's lib directory or a CMake build's "
                "core/capi directory for Rust."
            ),
        )
    return _check(
        key,
        label,
        "ready",
        "Found the shared library file. The worker checks ABI compatibility during execution.",
    )


def _rust_checks(profile, environment):
    crate = profile.get("rust_crate") or environment.get("PULSE_LAB_RUST_CRATE")
    if crate and not Path(crate).expanduser().is_absolute():
        crate_check = _check(
            "rust_crate",
            "CUDA-Q Pulse Rust crate",
            "unchecked",
            "Set the Rust crate directory in the project environment to check its Cargo.toml.",
        )
    elif crate and (Path(crate).expanduser() / "Cargo.toml").is_file():
        crate_check = _check(
            "rust_crate", "CUDA-Q Pulse Rust crate", "ready", "Found the crate's Cargo.toml."
        )
    else:
        crate_check = _check(
            "rust_crate",
            "CUDA-Q Pulse Rust crate",
            "missing",
            "Set Rust crate to the CUDA-Q Pulse package directory containing Cargo.toml.",
        )
    cargo = profile.get("cargo", "cargo")
    cargo_check = (
        _check("cargo", "Cargo", "ready", "Found the Cargo executable.")
        if _executable(cargo, environment)
        else _check(
            "cargo",
            "Cargo",
            "missing",
            "Select a Cargo executable or add Cargo to the project PATH.",
        )
    )
    return [crate_check, cargo_check]


def check_toolchain(recipe, profile, root, action):
    routine = recipe["routine"]
    adapter = routine["options"]["language"] if routine["kind"] == "visual" else routine["kind"]
    if action == "run" and recipe.get("backend", "simulator").startswith("hardware:"):
        adapter = "hardware"
    selected = worker_profile(profile, root)
    environment = worker_environment(profile)
    if adapter == "python":
        python = _executable(python_command(selected, root), environment)
        if python is None:
            checks = [
                _check(
                    "python",
                    "Python interpreter",
                    "missing",
                    "Select an executable Python interpreter in the project environment.",
                )
            ]
        else:
            checks = [
                _check(
                    "python",
                    "Python interpreter",
                    "ready",
                    "Found the selected Python interpreter.",
                )
            ]
            if routine.get("options", {}).get("mode") == "protocol":
                checks.append(
                    _check(
                        "python_protocol",
                        "Python protocol routine",
                        "unchecked",
                        "The routine manages its own dependencies.",
                    )
                )
            else:
                checks.append(_python_extension(python, environment))
    elif adapter in {"native", "mlir", "packed", "rust"}:
        checks = [_capi_check(selected, environment, adapter == "rust")]
        if adapter == "rust":
            checks.extend(_rust_checks(selected, environment))
            if routine.get("options", {}).get("control_composition"):
                python = _executable(python_command(selected, root), environment)
                checks.append(
                    _python_extension(python, environment)
                    if python
                    else _check(
                        "python",
                        "Python SDK for electronics composition",
                        "missing",
                        "Select a Python interpreter with the CUDA-Q Pulse SDK installed.",
                    )
                )
    else:
        checks = [
            _check(
                adapter,
                "Hardware adapter" if adapter == "hardware" else "External worker",
                "unchecked",
                "The adapter manages its own toolchain and dependencies.",
            )
        ]
    statuses = {item["status"] for item in checks}
    status = (
        "missing" if "missing" in statuses else "unchecked" if "unchecked" in statuses else "ready"
    )
    return {"adapter": adapter, "status": status, "checks": checks}
