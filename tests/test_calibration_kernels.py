# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration definitions written as kernels:
``QuantumSystem.replace(mlir_definitions={"x": kernel})``.

A ``@pulse.kernel`` whose parameters are ``float`` values and ``Qudit``
qudits is lowered on the quantum system to the Pulse MLIR text a system
file's ``"calibrations"`` block keeps: its function named after the gate,
taking the kernel's parameters in order and returning the measurements the
kernel returns. The text goes through the check every text does, is written
and read back as it is, and a shot that calls it loads as the shot that
calls the same gate written as text, under every policy, beside a coupling
line too, and is rebound as it is; a system at a drift age keeps the gates. A kernel that is
not a definition is refused with a problem at its path, beside the problems
of the texts."""

from __future__ import annotations

import json
import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, QuantumSystemDefinitionError, Qudit
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

from tests.test_calibration_definitions import (
    DEFINITIONS,
    MZ,
    OTHER,
    POLICIES,
    SHOT,
    VALUES,
    X,
    block,
    events,
    with_block,
)


@pulse.kernel
def x(amp: float, q: Qudit):
    drive(get_drive_line(q), square(40, amp))


@pulse.kernel
def cx(amp: float, c: Qudit, u: Qudit):
    dc, du = get_drive_line(c), get_drive_line(u)
    sync(dc, du)
    drive(dc, square(96, amp))
    drive(du, square(96, amp))
    sync(dc, du)


@pulse.kernel
def mz(amp: float, q: Qudit):
    d, r = get_drive_line(q), get_readout_line(q)
    measured = readout(r, square(64, amp))
    sync(d, r)
    return measured


@pulse.kernel
def x_longer(amp: float, q: Qudit):
    drive(get_drive_line(q), square(80, amp))


KERNELS = {"x": x, "cx": cx, "mz": mz}


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


def loaded(system, policy="asap"):
    return events(
        pulse.load(SHOT, entry="shot", qudits=system.qudits[:2], values=VALUES, schedule=policy)
    )


def test_a_kernel_is_kept_as_the_text_of_its_definition(plain):
    made = plain.replace(mlir_definitions={"x": x, "mz": mz})
    text = made.mlir_definitions["x"]
    assert isinstance(text, str)
    assert "func.func @x(%arg0: f64, %arg1: !pulse.qudit) attributes" in text
    assert "#pulse.schedule_state<timed>" in text
    assert 'pulse.param_names = ["amp"]' in text
    # The program clock alone, of the control system the kernel compiled for.
    assert "pulse.control_system = #pulse.control_system<clock_period_fs = 500000>" in text
    for bookkeeping in ("pulse.slot", "pulse.qudit_count", "pulse.quantum_system", "@main"):
        assert bookkeeping not in text
    assert "-> !pulse.measurement" in made.mlir_definitions["mz"]
    assert "return %result : !pulse.measurement" in made.mlir_definitions["mz"]
    # The same kernel gives the same text.
    assert plain.replace(mlir_definitions={"x": x}).mlir_definitions["x"] == text


def test_a_kernel_round_trips_through_the_file(plain, tmp_path):
    made = plain.replace(mlir_definitions=KERNELS)
    data = made.as_dict()
    assert data["format"] == "cudaq-pulse.system/2"
    assert data["calibrations"] == block(
        {n: t.split("\n") for n, t in made.mlir_definitions.items()}
    )
    assert all(lines[-1] == "}" for lines in data["calibrations"]["definitions"].values())
    path = tmp_path / "qpu.json"
    path.write_text(json.dumps(data, indent=1))
    device = pulse.QuantumSystem.load(path)
    assert device == made
    assert dict(device.mlir_definitions) == dict(made.mlir_definitions)
    assert pickle.loads(pickle.dumps(made)) == made
    # Text given back is the same definition: the system is equal.
    assert plain.replace(mlir_definitions=dict(made.mlir_definitions)) == made


@pytest.mark.parametrize("policy", POLICIES)
def test_a_shot_runs_a_kernels_gate_as_it_runs_the_gate_written_as_text(plain, policy):
    assert loaded(plain.replace(mlir_definitions=KERNELS), policy) == loaded(
        plain.replace(mlir_definitions=DEFINITIONS), policy
    )


def test_a_shot_of_a_kernels_gates_is_rebound_as_the_shot_of_texts_is(plain):
    def shot(system):
        return pulse.load(
            SHOT, entry="shot", qudits=system.qudits[:2], values=VALUES, schedule="asap"
        )

    by_kernel = shot(plain.replace(mlir_definitions=KERNELS))
    by_text = shot(plain.replace(mlir_definitions=DEFINITIONS))
    rebound = by_kernel.rebind(OTHER)
    assert list(rebound.schedule) == list(by_kernel.schedule)
    assert rebound.export_to_controller() == by_text.rebind(OTHER).export_to_controller()
    assert rebound.export_to_controller() != by_kernel.export_to_controller()


def test_a_called_gate_keeps_the_schedule_of_its_kernel(plain):
    made = plain.replace(mlir_definitions={"x": x_longer})
    shot = """module attributes {pulse.param_names = ["a"]} {
  func.func @shot(%a: f64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.call @x(%a, %d, %t)
        : (f64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}"""
    program = pulse.load(
        shot, entry="shot", qudits=[made.qudits[3]], values={"a": 0.3}, schedule="asap"
    )
    own = x_longer.lower(0.3, made.qudits[3])
    assert [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule] == [
        (e.kind, e.start_cycles, e.duration_cycles) for e in own.schedule
    ]
    assert program.arguments == (0.3,)


def test_kernels_and_texts_mix_and_are_added_replaced_and_removed(plain):
    system = plain.replace(mlir_definitions={"x": x, "mz": MZ})
    assert system.mlir_definitions["mz"] == MZ
    longer = system.replace(mlir_definitions={**system.mlir_definitions, "x": x_longer})
    assert longer != system and "constant 80 : i64" in longer.mlir_definitions["x"]
    as_text = longer.replace(mlir_definitions={**longer.mlir_definitions, "x": X})
    assert as_text == plain.replace(mlir_definitions={"x": X, "mz": MZ})
    fewer = as_text.replace(
        mlir_definitions={n: t for n, t in as_text.mlir_definitions.items() if n != "mz"}
    )
    assert list(fewer.mlir_definitions) == ["x"]


def test_returned_measurements_are_the_results_in_the_order_returned(plain):
    @pulse.kernel
    def both(amp: float, a: Qudit, b: Qudit):
        first = readout(get_readout_line(a), square(64, amp))
        second = readout(get_readout_line(b), square(32, amp))
        return second, first

    text = plain.replace(mlir_definitions={"mz2": both}).mlir_definitions["mz2"]
    assert "-> (!pulse.measurement, !pulse.measurement)" in text
    assert "return %result_4, %result : !pulse.measurement, !pulse.measurement" in text


def test_a_kernel_is_lowered_on_the_variant_and_its_control_system(plain):
    # On a 1 GHz program clock, a gate of 20 ns is 20 cycles.
    @pulse.kernel
    def x_ns(amp: float, q: Qudit):
        drive(get_drive_line(q), square(20 * pulse.ns, amp))

    slow = plain.replace(clock_ghz=1.0, mlir_definitions={"x": x_ns})
    text = slow.mlir_definitions["x"]
    assert "duration_cycles = 20" in text and "clock_period_fs = 1000000" in text
    assert (
        "duration_cycles = 40" in plain.replace(mlir_definitions={"x": x_ns}).mlir_definitions["x"]
    )
    # A control system with controllers: only its clock goes into the text.
    system = ControlSystem(controllers=[Controller(clock_ghz=plain.clock_ghz)])
    controlled = plain.replace(control_system=system, mlir_definitions={"x": x})
    assert "controller" not in controlled.mlir_definitions["x"]


def test_a_drifting_system_keeps_the_gates_its_kernels_made(plain):
    from cudaq_pulse.quantum_systems.drift import Drift, ParameterDrift

    drift = Drift({0: ParameterDrift()}, seed=1)
    system = plain.replace(mlir_definitions=KERNELS)
    made = drift(system, 3600 * pulse.s)
    assert made.mlir_definitions == system.mlir_definitions
    assert made.as_dict() == system.as_dict()
    assert drift(made, 7200 * pulse.s).mlir_definitions == system.mlir_definitions
    assert loaded(made) == loaded(system) == loaded(plain.replace(mlir_definitions=DEFINITIONS))
    # Lowered on a variant of a system at a drift age, as on the system it drifts from.
    variant = drift(plain, 3600 * pulse.s).replace(name=plain.name, mlir_definitions=KERNELS)
    assert variant.mlir_definitions == system.mlir_definitions
    with pytest.raises(pulse.InvalidValueError, match="at a drift age takes no mlir_definitions"):
        made.replace(mlir_definitions={"x": x_longer})


@pulse.kernel
def x16(q: Qudit):
    drive(get_drive_line(q), square(16, 0.5))


@pytest.mark.parametrize("policy", ("asap", "alap"))
def test_a_kernels_gate_loads_beside_a_coupling_line_as_its_text_does(policy):
    from tests.test_calibration_definitions_replace import X16
    from tests.test_load_coupling_lines import (
        GATE,
        as_written,
        compiled_on,
        in_place,
        machines,
        quantum_system,
        seen,
        with_calls,
    )

    control, undelayed = machines("coupling_line_delayed")
    without = quantum_system(control)
    by_kernel = without.replace(mlir_definitions={"x16": x16})
    by_text = without.replace(mlir_definitions={"x16": X16})
    text, qudits = as_written(compiled_on(in_place, undelayed, policy))
    indices = [q.index for q in qudits]

    def shot(module, system):
        program = pulse.load(
            module, entry="main", qudits=[system.qudits[i] for i in indices], control_system=control
        )
        return seen(program)

    holding = with_calls(text, timed=True)
    calling = holding.replace(GATE, "\n", 1)
    assert shot(text, by_kernel) == shot(text, without)
    assert shot(calling, by_kernel) == shot(calling, by_text) == shot(holding, without)


def test_a_kernel_that_drives_a_coupling_line_is_a_problem_at_its_path():
    from cudaq_pulse.ops import get_coupling_line

    from tests.test_load_coupling_lines import machines, quantum_system

    @pulse.kernel
    def pumped(a: Qudit, b: Qudit):
        drive(get_coupling_line(a, b), square(16, 0.1))

    system = quantum_system(machines("undelayed")[0])
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        system.replace(mlir_definitions={"p": pumped, "x16": x16})
    [problem] = raised.value.problems
    assert problem.path == "calibrations.definitions.p"
    assert "is the kernel pumped(), which does not compile" in problem.message


@pulse.kernel
def takes_int(amp: float, n: int, q: Qudit):
    drive(get_drive_line(q), square(n, amp))


@pulse.kernel
def unannotated(amp: float, q):
    drive(get_drive_line(q), square(40, amp))


@pulse.kernel
def no_qudit(amp: float):
    pass


@pulse.kernel
def needs_value(amp: float, q: Qudit):
    drive(get_drive_line(q), square(int(amp * 100) + 1, 0.1))


@pulse.kernel
def returns_number(amp: float, q: Qudit):
    drive(get_drive_line(q), square(40, amp))
    return 3


@pulse.kernel
def loops(amp: float, q: Qudit):
    d = get_drive_line(q)
    for _ in range(40):
        drive(d, square(16, amp))
        wait(d, 4)


@pulse.kernel
def loops_at_a_period(amp: float, q: Qudit):
    d = get_drive_line(q)
    for _ in range(40):
        pulse.round_period(32)
        drive(d, square(16, amp))


@pytest.mark.parametrize(
    ("kernel", "message"),
    [
        (takes_int, "is the kernel takes_int(), which takes 'n'; a definition takes qudits"),
        (unannotated, "is the kernel unannotated(), which takes 'q'"),
        (no_qudit, "is the kernel no_qudit(), which takes no qudit"),
        (needs_value, "is the kernel needs_value(), which needs 'amp' while it traces"),
        (returns_number, "returns something other than measurements"),
        (loops, "is not a definition"),
        (loops_at_a_period, "holds a 'scf.for'"),
    ],
    ids=["int", "unannotated", "no_qudit", "traced_value", "returns", "loop", "stated_period"],
)
def test_a_kernel_that_is_not_a_definition_is_a_problem_at_its_path(plain, kernel, message):
    with pytest.raises(QuantumSystemDefinitionError) as raised:
        plain.replace(mlir_definitions={"g": kernel, "x": x, "bad": "module {"})
    problems = {p.path: p for p in raised.value.problems}
    assert set(problems) == {"calibrations.definitions.g", "calibrations.definitions.bad"}
    assert message in problems["calibrations.definitions.g"].message
    assert str(raised.value).startswith("QuantumSystem.replace(): 2 problems")


def test_a_kernel_of_more_qudits_than_the_system_has_is_refused(plain):
    one = pulse.quantum_system("transmon_surface17").replace(layout=[0])
    with pytest.raises(
        QuantumSystemDefinitionError, match="takes 2 qudits, and the quantum system has 1"
    ):
        one.replace(mlir_definitions={"cx": cx})


def test_a_kernel_under_a_name_that_is_not_one_is_refused_as_text_is(plain):
    with pytest.raises(QuantumSystemDefinitionError) as by_kernel:
        plain.replace(mlir_definitions={"2x": x})
    with pytest.raises(QuantumSystemDefinitionError) as by_text:
        pulse.QuantumSystem.from_dict(with_block(plain, block({"2x": X})))
    assert [(p.path, p.message) for p in by_kernel.value.problems] == [
        (p.path, p.message) for p in by_text.value.problems
    ]


def test_the_api_pages_example(plain, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    qs = plain
    qs = qs.replace(mlir_definitions={**qs.mlir_definitions, "x": x, "mz": mz})
    qs = qs.replace(mlir_definitions={**qs.mlir_definitions, "x": x_longer})
    qs = qs.replace(mlir_definitions={n: t for n, t in qs.mlir_definitions.items() if n != "mz"})
    with open("my_device.json", "w") as file:
        json.dump(qs.as_dict(), file, indent=1)
    assert pulse.QuantumSystem.load("my_device.json") == qs
    assert list(qs.mlir_definitions) == ["x"]
