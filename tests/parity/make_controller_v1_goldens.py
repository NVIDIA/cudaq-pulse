# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the Python controller format /1 corpus for P11.

From the checkout root, use the dev build's Python package on PYTHONPATH
and run ``CUDAQ_PULSE_UPDATE_GOLDENS=1 python -m tests.parity.make_controller_v1_goldens``.
"""

from __future__ import annotations

import gzip
import os
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem, _validation
from cudaq_pulse.controller import Event

from tests._tools import in_ci
from tests.export_v2.plugin import COMPRESS_ABOVE, canonical
from tests.parity.controller_program import packed_program
from tests.parity.make_goldens import UPDATE_VAR, corpus

GOLDENS = Path(__file__).with_name("controller_v1")
FORMAT = "cudaq-pulse.controller/1"


def _packed_export(name: str) -> dict[str, Any]:
    return packed_program(name).export_to_controller()


def _validation_export(
    name: str,
    system: ControlSystem,
    controller: int | None = None,
    rate: float | None = None,
) -> dict[str, Any]:
    target = _validation._device(system, 0.0 if name in _validation._ONE_FREQUENCY else 1.5e8)
    compiled = pulse.compile(
        _validation._corpus()[name], quantum_system=target, control_system=system
    )
    return compiled.lower(*target.qudits[: _validation._QUDITS]).export_to_controller(
        rate, controller=controller
    )


def export_cases() -> dict[str, Callable[[], dict[str, Any]]]:
    cases = {
        f"packed--{name}": partial(_packed_export, name)
        for name, case in corpus().items()
        if "error" not in case
    }
    base = ControlSystem(controllers=[Controller(clock_ghz=1.0)])
    for name in _validation._corpus():
        wire = _validation._WIRED.get(name)
        system = base if wire is None else wire(base)
        if len(system.controllers) == 1:
            cases[f"validation--{name}"] = partial(_validation_export, name, system)
        else:
            for index in range(len(system.controllers)):
                cases[f"validation--{name}--controller-{index}"] = partial(
                    _validation_export, name, system, index
                )

    cases["validation--readout--sampled"] = partial(
        _validation_export, Event.READOUT, base, rate=2.0
    )
    mixed = ControlSystem(
        controllers=[
            Controller(clock_ghz=1.0, drive_lines=[0], readout_lines=[0]),
            Controller(clock_ghz=0.5, drive_lines=[1], readout_lines=[1]),
        ],
        reference_clock_ghz=0.5,
    )
    for index in range(len(mixed.controllers)):
        cases[f"validation--mixed-clocks--controller-{index}"] = partial(
            _validation_export, "several_controllers", mixed, index
        )
    return cases


def payload(case: Callable[[], dict[str, Any]]) -> bytes:
    program = case()
    if program["format"] != FORMAT:
        raise ValueError(f"expected {FORMAT}, got {program['format']}")
    return canonical(program)


def golden_path(name: str, data: bytes) -> Path:
    suffix = ".json" if len(data) <= COMPRESS_ABOVE else ".json.gz"
    return GOLDENS / (name + suffix)


def compare(path: Path, data: bytes) -> None:
    assert path.is_file(), f"missing format /1 golden at {path}"
    expected = path.read_bytes()
    if path.suffix == ".gz":
        expected = gzip.decompress(expected)
    assert expected == data, f"format /1 bytes differ for {path.name}"


def main() -> None:
    if in_ci() or os.environ.get(UPDATE_VAR) != "1":
        raise SystemExit(f"Set {UPDATE_VAR}=1 locally to record format /1 goldens.")
    records = {}
    for name, case in export_cases().items():
        data = payload(case)
        path = golden_path(name, data)
        records[path] = (
            gzip.compress(data, compresslevel=3, mtime=0) if path.suffix == ".gz" else data
        )
    GOLDENS.mkdir(exist_ok=True)
    for path, stored in records.items():
        if not path.is_file() or path.read_bytes() != stored:
            path.write_bytes(stored)
            print(path.name)
    for path in (*GOLDENS.glob("*.json"), *GOLDENS.glob("*.json.gz")):
        if path not in records:
            path.unlink()


if __name__ == "__main__":
    main()
