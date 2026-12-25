# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture or compare every format /2 export reached by a pytest run."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
from collections.abc import Mapping
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import pytest

GOLDENS = Path(__file__).with_name("golden")
COMPRESS_ABOVE = 64 * 1024
MAX_FIXTURE_FILE = 448 * 1024
CHUNK_SIZE = 256 * 1024
_CHILD_MODE = "CUDAQ_PULSE_TEST_EXPORT_V2_MODE"
_CHILD_GOLDENS = "CUDAQ_PULSE_TEST_EXPORT_V2_GOLDENS"


def canonical(program):
    return json.dumps(program, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def golden_path(directory, payload):
    name = hashlib.sha256(payload).hexdigest() + ".json"
    return directory / (name if len(payload) <= COMPRESS_ABOVE else name + ".gz")


def record_golden(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    stored = gzip.compress(payload, compresslevel=3, mtime=0) if path.suffix == ".gz" else payload
    if len(stored) > MAX_FIXTURE_FILE:
        temporary = Path(mkdtemp(dir=path.parent))
        try:
            for index, offset in enumerate(range(0, len(payload), CHUNK_SIZE)):
                chunk = payload[offset : offset + CHUNK_SIZE]
                part = temporary / f"{index:08}.gz"
                part.write_bytes(gzip.compress(chunk, compresslevel=3, mtime=0))
            try:
                temporary.rename(path)
            except OSError:
                if not path.is_dir():
                    raise
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(stored)
    Path(temporary.name).replace(path)


def compare_golden(path, payload):
    if not path.exists():
        raise AssertionError(f"missing format /2 golden {path}")
    view = memoryview(payload)
    offset = 0
    parts = sorted(path.iterdir()) if path.is_dir() else [path]
    for part in parts:
        opener = gzip.open if part.suffix == ".gz" else open
        with opener(part, "rb") as reader:
            while chunk := reader.read(CHUNK_SIZE):
                if chunk != view[offset : offset + len(chunk)]:
                    raise AssertionError(f"changed format /2 golden {path} at byte {offset}")
                offset += len(chunk)
    if offset != len(payload):
        raise AssertionError(f"changed format /2 golden {path}")


def compare_values(expected, actual, path=()):
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        if expected.keys() != actual.keys():
            raise AssertionError(f"{path!r} has different fields for format /2")
        for name in expected:
            compare_values(expected[name], actual[name], (*path, name))
    elif isinstance(expected, (tuple, list)) and isinstance(actual, (tuple, list)):
        if len(expected) != len(actual):
            raise AssertionError(f"{path!r} has different lengths for format /2")
        for index, (python, native) in enumerate(zip(expected, actual, strict=True)):
            compare_values(python, native, (*path, index))
    elif type(expected) is not type(actual) or expected != actual:
        raise AssertionError(
            f"{path!r} differs for format /2. Python has {expected!r} ({type(expected).__name__}), "
            f"native has {actual!r} ({type(actual).__name__})"
        )


def install(mode, directory, report=None):
    from cudaq_pulse import controller
    from cudaq_pulse._errors import UnsupportedError

    public_export = controller.export
    seen = set()
    python_writer = hasattr(controller, "_export_structured")
    if mode == "record" and not python_writer:
        raise RuntimeError("recording format /2 fixtures requires the Python writer")
    shadow = mode == "compare" and python_writer
    if shadow:
        from cudaq_pulse._export_v2_native import export as native_export
    if mode == "compare":
        from cudaq_pulse._native._cudaq_pulse_native import controller_export_v2_canonical

    @wraps(public_export)
    def export(lowered, sample_rate_ghz=None, controller=None, version=1):
        try:
            program = public_export(lowered, sample_rate_ghz, controller, version)
        except UnsupportedError as refusal:
            if shadow and version == 2:
                with pytest.raises(type(refusal)) as shadow_refusal:
                    native_export(lowered, sample_rate_ghz, controller)
                assert str(refusal) == str(shadow_refusal.value)
            raise
        if version != 2:
            return program
        payload = canonical(program)
        path = golden_path(directory, payload)
        if mode == "record":
            record_golden(path, payload)
        else:
            compare_golden(path, payload)
            native = program
            if shadow:
                native = native_export(lowered, sample_rate_ghz, controller)
                compare_values(program, native)
                assert program == native, "format /2 dictionaries differ"
                assert list(program) == list(native), "format /2 field order differs"
            assert controller_export_v2_canonical(native) == payload, (
                "format /2 canonical bytes differ"
            )
        seen.add(path.name)
        return program

    controller.export = export

    def finish():
        controller.export = public_export
        if report is not None:
            report.write_text("".join(name + "\n" for name in sorted(seen)), encoding="utf-8")

    return finish


def install_child():
    """Install the parent's export checks in a subprocess that exports /2."""
    mode = os.environ.get(_CHILD_MODE)
    if mode is None:
        return False
    install(mode, Path(os.environ[_CHILD_GOLDENS]))
    return True


def child_hook():
    """Set up a child script only when the parent is checking exports."""
    if _CHILD_MODE in os.environ:
        return "from tests.export_v2.plugin import install_child\ninstall_child()\n"
    return ""


def pytest_addoption(parser):
    parser.addoption("--export-v2-goldens", type=Path, default=GOLDENS)
    parser.addoption("--export-v2-mode", choices=("record", "compare"))
    parser.addoption("--export-v2-report", type=Path)


def pytest_configure(config):
    mode = config.getoption("--export-v2-mode")
    if mode is not None:
        directory = config.getoption("--export-v2-goldens").resolve()
        finish = install(mode, directory, config.getoption("--export-v2-report"))
        config.add_cleanup(finish)
        child = pytest.MonkeyPatch()
        child.setenv(_CHILD_MODE, mode)
        child.setenv(_CHILD_GOLDENS, str(directory))
        config.add_cleanup(child.undo)
