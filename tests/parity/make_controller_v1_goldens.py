# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the Python controller format /1 corpus for P11.

From the checkout root, use the dev build's Python package on PYTHONPATH
and run ``CUDAQ_PULSE_UPDATE_GOLDENS=1 python -m tests.parity.make_controller_v1_goldens``.

The ABI index names the packed corpus records and supplies the scheduled
Pulse MLIR, target, and pre-placement role for the validation programs.
A controller index of -1 selects the default export. The successful rows
name canonical golden files and the refusal rows give the expected status
and Python message.
"""

from __future__ import annotations

import gzip
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path
from typing import Any

import cudaq_pulse as pulse
from cudaq_pulse import Controller, ControlSystem, _validation
from cudaq_pulse._target import export as export_target
from cudaq_pulse.compiler import ScheduledKernel
from cudaq_pulse.controller import Event

from tests._tools import in_ci
from tests.export_v2.plugin import COMPRESS_ABOVE, canonical
from tests.parity.controller_program import packed_program
from tests.parity.make_goldens import UPDATE_VAR, corpus

GOLDENS = Path(__file__).with_name("controller_v1")
ABI_CASES = GOLDENS.with_name("controller_v1_abi.json")
FORMAT = "cudaq-pulse.controller/1"
REFUSALS = {
    "CQP_ERR_INVALID_VALUE": pulse.InvalidValueError,
    "CQP_ERR_UNSUPPORTED": pulse.UnsupportedError,
}


@dataclass(frozen=True)
class ExportCase:
    source: str
    program: Callable[[], ScheduledKernel]
    controller: int = -1
    sample_rate_ghz: float | None = None
    expected_status: str = "CQP_OK"

    def execute(self) -> dict[str, Any]:
        return self.program().export_to_controller(
            self.sample_rate_ghz, controller=None if self.controller == -1 else self.controller
        )


def _validation_program(name: str, system: ControlSystem) -> ScheduledKernel:
    target = _validation._device(system, 0.0 if name in _validation._ONE_FREQUENCY else 1.5e8)
    compiled = pulse.compile(
        _validation._corpus()[name], quantum_system=target, control_system=system
    )
    return compiled.lower(*target.qudits[: _validation._QUDITS])


def _probe_program() -> ScheduledKernel:
    from tests.test_probe_acquire import acquired, load

    return load(acquired(4))


def export_cases() -> dict[str, ExportCase]:
    cases = {
        f"packed--{name}": ExportCase(f"golden/{name}.json", partial(packed_program, name))
        for name, case in corpus().items()
        if "error" not in case
    }
    base = ControlSystem(controllers=[Controller(clock_ghz=1.0)])
    for name in _validation._corpus():
        wire = _validation._WIRED.get(name)
        system = base if wire is None else wire(base)
        source = f"validation--{name}"
        program = cache(partial(_validation_program, name, system))
        if len(system.controllers) == 1:
            cases[source] = ExportCase(source, program)
        else:
            for index in range(len(system.controllers)):
                cases[f"{source}--controller-{index}"] = ExportCase(source, program, index)

    cases["validation--readout--sampled"] = replace(
        cases[f"validation--{Event.READOUT}"], sample_rate_ghz=2.0
    )
    mixed = ControlSystem(
        controllers=[
            Controller(clock_ghz=1.0, drive_lines=[0], readout_lines=[0]),
            Controller(clock_ghz=0.5, drive_lines=[1], readout_lines=[1]),
        ],
        reference_clock_ghz=0.5,
    )
    mixed_program = cache(partial(_validation_program, "several_controllers", mixed))
    source = "validation--mixed-clocks"
    for index in range(len(mixed.controllers)):
        cases[f"{source}--controller-{index}"] = ExportCase(source, mixed_program, index)
    return cases


def abi_cases() -> dict[str, ExportCase]:
    cases = export_cases()
    readout = cases[f"validation--{Event.READOUT}"]
    split = cases["validation--mixed-clocks--controller-0"]
    invalid = "CQP_ERR_INVALID_VALUE"
    cases["invalid--negative-rate"] = replace(
        readout, sample_rate_ghz=-1.0, expected_status=invalid
    )
    cases["invalid--nonmultiple-rate"] = replace(
        readout, sample_rate_ghz=1.5, expected_status=invalid
    )
    cases["invalid--missing-controller"] = replace(split, controller=-1, expected_status=invalid)
    cases["invalid--controller-index"] = replace(split, controller=2, expected_status=invalid)
    cases["invalid--negative-controller-index"] = replace(
        split, controller=-2, expected_status=invalid
    )
    cases["unsupported--probe-acquire"] = ExportCase(
        "validation--probe-acquire", cache(_probe_program), expected_status="CQP_ERR_UNSUPPORTED"
    )
    return cases


def payload(case: ExportCase) -> bytes:
    program = case.execute()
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


def abi_fixture() -> bytes:
    inputs = {}
    expected = {}
    for name, case in abi_cases().items():
        row: dict[str, Any] = {
            "source": case.source,
            "controller": case.controller,
            "sample_rate_ghz": case.sample_rate_ghz,
            "status": case.expected_status,
        }
        if case.expected_status == "CQP_OK":
            data = payload(case)
            row["golden"] = str(golden_path(name, data).relative_to(GOLDENS.parent))
            row["sha256"] = hashlib.sha256(data).hexdigest()
            row["byte_count"] = len(data)
        else:
            try:
                case.execute()
            except REFUSALS[case.expected_status] as error:
                row["message"] = str(error)
            else:
                raise ValueError(f"{name} unexpectedly exported a program")
        expected[name] = row
        if case.source.startswith("validation--") and case.source not in inputs:
            program = case.program()
            machine = program.options.machine
            control = machine._system if machine._system is not None else machine.controller
            source = {
                "carriers": list(program.carriers or program.qudits),
                "mlir": program.mlir(),
                "quantum_system": program.quantum_system.name,
                "qudits": list(program.qudits),
                "schedule": program.options.schedule,
                "target": export_target(program.quantum_system, control),
            }
            role = program._role
            if role is not None:
                source["role"] = {
                    "arguments": list(program.arguments),
                    "program_id": role.program_id,
                    "slot_carriers": list(program.carriers),
                    "slots": role.slots,
                    "symbolic_mlir": program._module.print(),
                    "symbols": list(role.symbols),
                }
            inputs[case.source] = source
    return canonical({"cases": expected, "validation_programs": inputs})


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
    records[ABI_CASES] = abi_fixture()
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
