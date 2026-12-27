# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python oracle for diagnostic kinds, codes, and messages checked in Rust."""

import json
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.classical import calibration
from cudaq_pulse.ops import (
    custom,
    custom_samples,
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    wait,
)
from cudaq_pulse.quantum_systems import ReadoutPulse

from tests.test_load import MODULE

FIXTURES = Path(__file__).with_name("fixtures")
EXPECTED = json.loads((FIXTURES / "frontend_diagnostics.json").read_bytes())


def calibration_gamma_prior(_system):
    calibration.t1_update(-0.0, 10.0, True, 5.0)


def calibration_gaussian_prior(_system):
    calibration.frequency_update(0.0, -1e-5, 1, 5.0, 0.0)


def compile_missing_value(system):
    @pulse.kernel
    def rabi(qudit: pulse.Qudit, amplitude: float):
        drive(get_drive_line(qudit), square(40, amplitude))

    pulse.compile(rabi).lower(system.qudits[0])


def compile_duplicate_qudit(system):
    @pulse.kernel
    def pair(first: pulse.Qudit, second: pulse.Qudit):
        drive(get_drive_line(first), square(40, 0.1))
        drive(get_drive_line(second), square(40, 0.1))

    qudit = system.qudits[0]
    pulse.compile(pair).lower(qudit, qudit)


def compile_minimum_pulse(system):
    @pulse.kernel
    def short(qudit: pulse.Qudit):
        line = get_drive_line(qudit)
        drive(line, square(16, 0.1))
        wait(line, 8)
        drive(line, square(16, 0.1))

    machine = ControlSystem(controllers=[Controller(clock_ghz=1.0, min_pulse_cycles=16)])
    pulse.compile(short, control_system=machine).lower(system.qudits[0])


def compile_duration_budget(system):
    @pulse.kernel(max_duration_cycles=100)
    def run(qudit: pulse.Qudit):
        line = get_drive_line(qudit)
        drive(line, square(80, 0.1))
        drive(line, square(80, 0.1))

    run.lower(system.qudits[0])


def resource_constrained_schedule_block(system):
    @pulse.kernel(schedule="asap")
    def own_schedule(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), square(80, 0.1))

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        own_schedule(qudit)

    pulse.compile(run, schedule="rcp").lower(system.qudits[0])


def classical_link_slot_overflow(system):
    @pulse.classical(max_latency_ns=1, name="f")
    def f(a: float, b: float) -> None:
        pass

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        f.submit(0.1, 0.2)

    machine = ControlSystem(links={"host": pulse.Link(slot_bytes=32)})
    pulse.compile(run, control_system=machine).lower(system.qudits[0])


def load_duplicate_carrier(system):
    pulse.load(MODULE, entry="round", qudits=[system.qudits[0], system.qudits[0]])


def load_missing_entry(system):
    pulse.load(MODULE, entry="missing", qudits=system.qudits[:2])


def load_overlapping_events(system):
    module = MODULE.replace("start_cycles = 16 : i64", "start_cycles = 0 : i64").replace(
        "%db1, %tb1 = pulse.drive %db, %w, %tb", "%db1, %tb1 = pulse.drive %da1, %w, %ta1"
    )
    pulse.load(module, entry="round", qudits=system.qudits[:2])


def load_unscheduled_entry(system):
    pulse.load(
        (FIXTURES / "load_width.mlir").read_bytes(),
        entry="shot",
        qudits=system.qudits[:2],
        values={"width": 16},
    )


def lookup_qudit_index(system):
    pulse.quantum_system(system.name, layout=[4, 5]).qudits[2]


def lookup_qudit_label(system):
    pulse.quantum_system(system.name, layout=[4, 5]).qudit("d6")


def lookup_omitted_qudit(system):
    pulse.quantum_system(system.name, layout=[4, 5]).qudit("D1")


def system_data_type(system):
    pulse.QuantumSystem.from_dict([1])


def unknown_system_name(system):
    pulse.quantum_system("transmon_17")


def record_negative_duration(system):
    @pulse.kernel
    def run(qudit: pulse.Qudit):
        wait(get_drive_line(qudit), -1)

    run.lower(system.qudits[0])


def record_empty_envelope(system):
    @pulse.kernel
    def run(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), custom_samples([]))

    run.lower(system.qudits[0])


def _flat_envelope(_):
    return 0.1


def record_oversized_envelope(system):
    @pulse.kernel
    def run(qudit: pulse.Qudit):
        drive(get_drive_line(qudit), custom(256, _flat_envelope))

    run.lower(system.qudits[0])


def record_incomplete_calibration(system):
    calibration = ReadoutPulse()

    @pulse.kernel
    def run(qudit: pulse.Qudit):
        readout(get_readout_line(qudit), calibration)

    run.lower(system.qudits[0])


@pytest.mark.parametrize(
    "case",
    [
        calibration_gamma_prior,
        calibration_gaussian_prior,
        compile_missing_value,
        compile_duplicate_qudit,
        compile_minimum_pulse,
        compile_duration_budget,
        resource_constrained_schedule_block,
        classical_link_slot_overflow,
        load_duplicate_carrier,
        load_missing_entry,
        load_overlapping_events,
        load_unscheduled_entry,
        lookup_qudit_index,
        lookup_qudit_label,
        lookup_omitted_qudit,
        system_data_type,
        unknown_system_name,
        record_negative_duration,
        record_empty_envelope,
        record_oversized_envelope,
        record_incomplete_calibration,
    ],
    ids=lambda case: case.__name__,
)
def test_frontend_diagnostic_oracle(case):
    system = pulse.quantum_system("transmon_surface17")
    with pytest.raises((pulse.PulseError, TypeError)) as raised:
        case(system)
    error = raised.value
    expected = EXPECTED[case.__name__]
    assert type(error).__name__ == expected["kind"]
    assert getattr(error, "code", None) == expected["code"]
    if "message" in expected:
        assert expected["message"] in str(error)
