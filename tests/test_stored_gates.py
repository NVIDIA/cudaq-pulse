# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A gate of ``mlir_definitions`` bound to a Python name:
``x = qs.gate("x")``, then ``x(q, amplitude=...)`` in a kernel.

The call runs the definition as ``call("x", q, amplitude=...)`` does: the
same schedule, values and names. The gate is its name: the definition is
read when the kernel compiles, from the quantum system the compile binds, so
a recalibrated system runs its own, and a system without the name is refused
then, naming its definitions; ``qs.gate`` refuses a name ``qs`` does not
define at once. A gate is read from a global, a closure or an argument, is
equal to another of its name, pickles, and refuses to run outside a kernel.
"""

from __future__ import annotations

import pickle

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, InvalidTypeError, NotFoundError, Qudit
from cudaq_pulse._stored_gate import StoredGate
from cudaq_pulse.ops import call, drive, get_drive_line, get_readout_line, readout, square


@pulse.kernel
def square_x(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def square_mz(amplitude: float, q: Qudit):
    return readout(get_readout_line(q), square(64, amplitude))


@pulse.kernel
def square_x80(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(80, amplitude))


DEVICE = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": square_x, "mz": square_mz}
)
x = DEVICE.gate("x")
mz = DEVICE.gate("mz")


@pulse.kernel
def by_gate(q, x_amplitude: float, readout_amplitude: float):
    x(q, amplitude=x_amplitude)
    return mz(q, amplitude=readout_amplitude)


@pulse.kernel
def by_call(q, x_amplitude: float, readout_amplitude: float):
    call("x", q, amplitude=x_amplitude)
    return call("mz", q, amplitude=readout_amplitude)


def _rows(program):
    return [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule]


def _lowered(kernel, system, *args):
    return pulse.compile(kernel, schedule="asap").lower(system.qudits[0], *args)


def test_a_gate_runs_its_definition_as_call_does():
    gate = _lowered(by_gate, DEVICE, 0.25, 0.1)
    called = _lowered(by_call, DEVICE, 0.25, 0.1)
    assert _rows(gate) == _rows(called) == [("drive", 0, 0, 40), ("readout", 0, 40, 64)]
    assert gate.generic.parameters == called.generic.parameters
    assert gate.rebind({"x_amplitude": 0.3}).arguments == (0.3, 0.1)


def test_a_gate_returns_the_measurement_its_definition_returns():
    @pulse.kernel
    def corrected(q):
        if mz(q, amplitude=0.1):
            x(q, amplitude=0.25)

    program = _lowered(corrected, DEVICE)
    assert [e.kind for e in program.schedule] == ["readout", "drive"]


def test_numbers_a_gate_gives_are_named_as_calls_name_them():
    @pulse.kernel
    def fixed(q):
        x(q, amplitude=0.25)

    assert _lowered(fixed, DEVICE).generic.parameters == ("D1.x.amplitude",)


def test_a_gate_uses_physical_labels_and_lines_on_a_sparse_layout():
    system = pulse.quantum_system(
        name="sparse",
        qudits={i: DEVICE.physical_qudits[i] for i in (0, 2)},
        layout=[2, 0],
    ).replace(mlir_definitions={"x": square_x})

    @pulse.kernel
    def fixed(q):
        x(q, amplitude=0.25)

    program = _lowered(fixed, system)
    label = system.physical_qudits[2].label
    assert program.generic.parameters == (f"{label}.x.amplitude",)
    assert _rows(program) == [("drive", 2, 0, 40)]


def test_the_gate_is_its_name_read_from_the_system_the_compile_binds():
    longer = DEVICE.replace(mlir_definitions={**DEVICE.mlir_definitions, "x": square_x80})
    assert _rows(_lowered(by_gate, longer, 0.25, 0.1)) == [
        ("drive", 0, 0, 80),
        ("readout", 0, 80, 64),
    ]
    bare = pulse.quantum_system("transmon_surface17")
    with pytest.raises(CompilationError, match=r"has no definition 'x' \(its definitions: none\)"):
        _lowered(by_gate, bare, 0.25, 0.1)


def test_a_name_the_system_does_not_define_is_refused_naming_its_definitions():
    with pytest.raises(NotFoundError) as raised:
        DEVICE.gate("x_q2")
    assert str(raised.value) == (
        "quantum system 'transmon_surface17' has no definition 'x_q2' in its "
        "mlir_definitions (its definitions: mz, x)"
    )
    with pytest.raises(NotFoundError, match=r"\(its definitions: none\)"):
        pulse.quantum_system("transmon_surface17").gate("x")
    with pytest.raises(InvalidTypeError, match="takes a name, a str"):
        DEVICE.gate(3)  # type: ignore[arg-type]


def test_a_gate_is_read_from_a_closure_or_an_argument():
    def make():
        gate = DEVICE.gate("x")

        @pulse.kernel
        def held(q):
            gate(q, amplitude=0.3)

        return held

    @pulse.kernel
    def given(q, gate):
        gate(q, amplitude=0.3)

    assert _rows(_lowered(make(), DEVICE)) == [("drive", 0, 0, 40)]
    assert _rows(_lowered(given, DEVICE, x)) == [("drive", 0, 0, 40)]


def test_a_gate_is_its_name_equal_hashed_shown_and_pickled():
    assert x == DEVICE.gate("x") == StoredGate("x") != mz
    assert len({x, DEVICE.gate("x"), mz}) == 2
    assert repr(x) == "StoredGate('x')" and x.name == "x"
    assert pickle.loads(pickle.dumps(x)) == x
    assert x != "x"
    with pytest.raises(InvalidTypeError):
        StoredGate(1)  # type: ignore[arg-type]


def test_a_gate_called_outside_a_kernel_is_refused():
    with pytest.raises(CompilationError, match=r"the gate 'x' \(QuantumSystem.gate\) must be"):
        x(DEVICE.qudits[0], amplitude=0.25)


def test_a_compiled_program_that_calls_gates_pickles():
    program = _lowered(by_gate, DEVICE, 0.25, 0.1)
    back = pickle.loads(pickle.dumps(program))
    assert _rows(back) == _rows(program)
    assert back.rebind({"x_amplitude": 0.3}).arguments == (0.3, 0.1)
