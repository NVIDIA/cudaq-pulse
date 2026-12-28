# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a portable Rust recorder from a saved local workspace revision."""

from __future__ import annotations

import base64
import json
import os
import re
import runpy
import signal
import subprocess
import tarfile
import zipfile
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from .workspace import WorkspaceError, format_json, json_object, mapping, string

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "tools" / "pages"
TEMPLATE = TOOLS / "rust-recorder"
SOURCE_PATH = "routines/rust-browser-recorder.rs"
TARGET_PATH = "devices/rust-recorder-target.json"
TARGET = "wasm32-unknown-unknown"
MAX_WASM_BYTES = 1024 * 1024
SDK_PATHS = (
    "LICENSE",
    "NOTICE",
    "rust",
    "docs/rust",
    "examples/rust",
    "core/frontend/cudaq_pulse/controllers/reference/controller.toml",
    "core/frontend/cudaq_pulse/quantum_systems/calibrations",
    "tests/parity/systems",
    "tests/parity/targets",
)
RUST_VERSION = "1.101.0"


@dataclass(frozen=True)
class Toolchain:
    cargo: Path
    rustc: Path
    cargo_home: Path
    sdk_repository: Path
    sysroot: Path | None

    @classmethod
    def read(cls, workspace):
        environment = workspace._read_config().get("environment", {})
        raw = mapping(environment.get("rust_recorder"), "Rust recorder toolchain")

        def path(key, *, directory=False):
            if key not in raw:
                raise WorkspaceError(
                    f"Register environment.rust_recorder.{key} in pulse-lab.json.",
                    "recorder_toolchain",
                )
            value = Path(string(raw[key], f"Rust recorder {key}")).expanduser()
            selected = (workspace.root / value).resolve()
            if directory:
                if selected.is_dir():
                    return selected
            elif selected.is_file() and os.access(selected, os.X_OK):
                return selected
            raise WorkspaceError(
                f"Check the registered Rust recorder {key} path.", "recorder_toolchain"
            )

        return cls(
            path("cargo"),
            path("rustc"),
            path("cargo_home", directory=True),
            path("sdk_repository", directory=True),
            path("sysroot", directory=True) if "sysroot" in raw else None,
        )


def _command(argv, cwd, env, *, timeout=120, output=None):
    """Bound diagnostics and terminate the whole local tool process on timeout."""
    diagnostic = cwd / "recorder-command.log"
    try:
        with diagnostic.open("w+b") as errors:
            with subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output or errors,
                stderr=errors,
                start_new_session=True,
            ) as process:
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise WorkspaceError(
                        "The Rust recorder build tool exceeded its time limit.", "recorder_timeout"
                    ) from error
            if returncode:
                errors.seek(max(0, errors.tell() - 8192))
                reason = errors.read().decode("utf-8", errors="replace").strip()
                label = Path(argv[0]).name
                raise WorkspaceError(
                    reason or f"{label} could not build the Rust recorder.", "recorder_compile"
                )
    except OSError as error:
        raise WorkspaceError(
            f"Could not start a registered Rust recorder build tool. {error}", "recorder_toolchain"
        ) from error


def _output(argv, directory, environment):
    with (directory / "recorder-command.out").open("w+b") as output:
        _command(argv, directory, environment, output=output, timeout=30)
        output.seek(0)
        return output.read().decode("utf-8")


def _put_example(workspace, path, original):
    try:
        return workspace.read_file(path)
    except WorkspaceError as error:
        if error.code != "not_found":
            raise
        return workspace.create_file(path, original.read_text(encoding="utf-8"))


def install_example(workspace):
    target = _put_example(
        workspace, TARGET_PATH, APP / "browser-starter" / "devices" / "chevron-target.json"
    )
    source = _put_example(workspace, SOURCE_PATH, APP / "examples" / "rust-browser-recorder.rs")
    return {"source": source, "target": target}


def status(workspace):
    try:
        Toolchain.read(workspace)
    except WorkspaceError as error:
        return {
            "ready": False,
            "message": str(error),
            "example_source": SOURCE_PATH,
            "example_target": TARGET_PATH,
        }
    return {"ready": True, "example_source": SOURCE_PATH, "example_target": TARGET_PATH}


def snapshot(workspace, source, source_revision, target, target_revision):
    if (
        not isinstance(source, str)
        or not source.endswith(".rs")
        or not isinstance(target, str)
        or not target.endswith(".json")
    ):
        raise WorkspaceError("Choose a saved Rust source and a saved target JSON file.")
    selected = workspace.read_file(source)
    device = workspace.read_file(target)
    if selected["revision"] != source_revision or device["revision"] != target_revision:
        raise WorkspaceError(
            "The recorder source or target changed. Reload the files before building.", "conflict"
        )
    json_object(device["text"], "Rust recorder target")
    return Toolchain.read(workspace), selected, device


def _sdk(directory, repository, environment, revision, patch):
    with (directory / "sdk.tar").open("wb") as output:
        _command(
            ["git", "-C", str(repository), "archive", revision, *SDK_PATHS],
            directory,
            environment,
            output=output,
            timeout=30,
        )
    sdk = directory / "cudaq-pulse"
    sdk.mkdir()
    with tarfile.open(directory / "sdk.tar") as archive:
        archive.extractall(sdk, filter="data")
    git = ["git", "-C", str(sdk), "--git-dir", str(directory / "sdk.git"), "--work-tree", str(sdk)]
    _command([*git, "init", "--quiet"], directory, environment, timeout=15)
    _command([*git, "apply", str(patch)], directory, environment, timeout=15)
    return sdk


def _stored_zip(entries):
    result = BytesIO()
    with zipfile.ZipFile(result, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, value in sorted(entries.items()):
            member = zipfile.ZipInfo(name)
            member.external_attr = 0o100644 << 16
            archive.writestr(member, value)
    return result.getvalue()


def _notices(sdk, metadata):
    notices = {
        f"licenses/cudaq-pulse/{name}": (sdk / name).read_bytes() for name in ("LICENSE", "NOTICE")
    }
    standard = TOOLS / "electronics-wasm" / "licenses" / f"rust-std-{RUST_VERSION}"
    notices.update(
        {
            f"licenses/{standard.name}/{path.name}": path.read_bytes()
            for path in sorted(standard.iterdir())
        }
    )
    for package in metadata["packages"]:
        if not package["source"]:
            continue
        root = Path(package["manifest_path"]).parent
        files = {
            path
            for path in root.iterdir()
            if path.is_file()
            and re.match(r"^(license|licence|notice|copying|copyright)", path.name, re.I)
        }
        if package["license_file"]:
            files.add(root / package["license_file"])
        if not files:
            raise WorkspaceError(
                f"The local Cargo cache lacks license notices for {package['name']}.",
                "recorder_notices",
            )
        for path in files:
            notices[f"licenses/{package['name']}-{package['version']}/{path.name}"] = (
                path.read_bytes()
            )
    return notices


def _wasm_export_names(wasm):
    def read_u32(cursor, end):
        value = 0
        for shift in range(0, 35, 7):
            if cursor == end:
                break
            byte = wasm[cursor]
            cursor += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80 and value <= 0xFFFFFFFF:
                return value, cursor
        raise ValueError("Invalid Wasm field")

    exports = set()
    cursor = 8
    while cursor < len(wasm):
        kind = wasm[cursor]
        size, cursor = read_u32(cursor + 1, len(wasm))
        end = cursor + size
        if end > len(wasm):
            raise ValueError("Invalid Wasm section size")
        if kind == 2 and read_u32(cursor, end)[0]:
            raise ValueError("The Rust recorder must have no Wasm imports")
        if kind == 7:
            count, cursor = read_u32(cursor, end)
            for _ in range(count):
                length, cursor = read_u32(cursor, end)
                stop = cursor + length
                if stop >= end:
                    raise ValueError("Invalid Wasm export")
                exports.add((wasm[cursor:stop], wasm[stop]))
                _, cursor = read_u32(stop + 1, end)
        cursor = end
    return exports


def _digest(value):
    return sha256(value).hexdigest()


def _build(directory, tools, source, device):
    revision = runpy.run_path(str(TOOLS / "prepare-browser-rust.py"))["RUST_SDK_REVISION"]
    patch = TOOLS / "cudaq-pulse-electronics-wasm.patch"
    environment = {
        key: value
        for key, value in os.environ.items()
        if key in {"HOME", "PATH", "TMPDIR", "USERPROFILE", "SYSTEMROOT"}
    }
    environment.update(
        RUSTC=str(tools.rustc),
        CARGO_HOME=str(tools.cargo_home),
        CARGO_TARGET_DIR=str(directory / "target"),
        CUDAQ_PULSE_SYS_NO_LINK="1",
        CARGO_NET_OFFLINE="true",
        GIT_NO_REPLACE_OBJECTS="1",
        PULSE_RECORDER_BUILD=str(directory),
        PULSE_RECORDER_SYSROOT=str(tools.sysroot) if tools.sysroot else "",
    )
    rustc = _output([str(tools.rustc), "--version"], directory, environment).strip()
    cargo = _output([str(tools.cargo), "--version"], directory, environment).strip()
    if not rustc.startswith(f"rustc {RUST_VERSION} ") or not cargo.startswith(
        f"cargo {RUST_VERSION} "
    ):
        raise WorkspaceError(
            f"Register Rust and Cargo {RUST_VERSION} for this recorder.", "recorder_toolchain"
        )
    sdk = _sdk(directory, tools.sdk_repository, environment, revision, patch)
    recorder = directory / "recorder"
    files = {
        "Cargo.toml": (TEMPLATE / "Cargo.toml").read_bytes(),
        "Cargo.lock": (TEMPLATE / "Cargo.lock").read_bytes(),
        "rustc-wrapper.py": (TEMPLATE / "rustc-wrapper.py").read_bytes(),
        "src/lib.rs": source["text"].encode("utf-8"),
        "target.json": device["text"].encode("utf-8"),
    }
    (recorder / "src").mkdir(parents=True)
    for name, value in files.items():
        (recorder / name).write_bytes(value)
    wrapper = recorder / "rustc-wrapper.py"
    wrapper.chmod(0o700)
    environment["RUSTC_WRAPPER"] = str(wrapper)
    command = [
        str(tools.cargo),
        "rustc",
        "--offline",
        "--locked",
        "--release",
        "--target",
        TARGET,
        "--manifest-path",
        str(recorder / "Cargo.toml"),
        "--",
        "-C",
        "link-arg=--max-memory=67108864",
    ]
    _command(command, directory, environment)
    binary = directory / "target" / TARGET / "release" / "pulse_lab_browser_recorder.wasm"
    with binary.open("rb") as stream:
        wasm = stream.read(MAX_WASM_BYTES + 1)
    if len(wasm) > MAX_WASM_BYTES or not wasm.startswith(b"\0asm\x01\0\0\0"):
        raise WorkspaceError("Build a Wasm recorder under 1 MiB.", "recorder_format")
    try:
        exports = _wasm_export_names(wasm)
    except ValueError as error:
        raise WorkspaceError(str(error), "recorder_format") from error
    if not {(b"record_pulse", 0), (b"memory", 2)}.issubset(exports):
        raise WorkspaceError(
            "Export record_pulse and memory from the recorder source.", "recorder_format"
        )
    metadata = json.loads(
        _output(
            [
                str(tools.cargo),
                "metadata",
                "--offline",
                "--locked",
                "--format-version",
                "1",
                "--filter-platform",
                TARGET,
                "--manifest-path",
                str(recorder / "Cargo.toml"),
            ],
            directory,
            environment,
        )
    )
    manifest = {
        "format": "cudaq-pulse.lab.rust-recorder-build/1",
        "core_revision": revision,
        "rustc": rustc,
        "cargo": cargo,
        "target": TARGET,
        "sdk_patch_sha256": _digest(patch.read_bytes()),
        "wasm_sha256": _digest(wasm),
        "workspace_inputs": [
            {"path": item["path"], "sha256": item["revision"]} for item in (source, device)
        ],
        "source_sha256": {name: _digest(value) for name, value in sorted(files.items())},
    }
    archive = _stored_zip(
        {
            **{f"recorder/{name}": value for name, value in files.items()},
            **_notices(sdk, metadata),
            "README.md": (TEMPLATE / "REBUILD.md").read_bytes(),
            "sdk-portability.patch": patch.read_bytes(),
            "recorder-source.json": format_json(manifest).encode("utf-8"),
            "pulse-recorder.wasm": wasm,
        }
    )
    return {
        "manifest": manifest,
        "wasm": base64.b64encode(wasm).decode("ascii"),
        "archive": base64.b64encode(archive).decode("ascii"),
    }


class RecorderBuilder:
    def __init__(self):
        self.lock = Lock()

    def build(self, tools, source, device):
        if not self.lock.acquire(blocking=False):
            raise WorkspaceError(
                "A Rust recorder is already building in this workspace.", "recorder_busy"
            )
        try:
            with TemporaryDirectory(prefix="pulse-recorder-") as temp:
                return _build(Path(temp).resolve(), tools, source, device)
        finally:
            self.lock.release()
