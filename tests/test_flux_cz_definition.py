# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The flux CZ ``transmon.transmon_surface17_flux_cz()``, as
examples/transmon/transmon_surface17_flux_cz.py uses it: one calibration
definition that drives the coupling line of each of its two qudits, every
number of it a named value. Its text is read only when the function is
called.

It is kept by a system file, a shot calls it by name (the example's kernel,
and here a module that calls it, as another compiler writes one, so that
``rebind_definitions`` takes the wrong definitions below), and ``rebind`` of
a value or a length gives what a fresh load with that value gives. Its pulses
are net-zero, change sign once, start and end at 0 and move smoothly; both
drive lines are held for the whole gate. Simulated it is a CZ: a conditional
phase of 180 degrees, little leakage, no swap of |01> and |10>, and the
phase corrections, set to minus the phases each qubit gathers, leave no
phase. With ramps of one cycle the qubits swap. Each of eight wrong
definitions fails one of these checks. The map of the gate without decay is
a CZ to 1e-3, and not the identity.
"""

from __future__ import annotations

import math
import subprocess
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import backends
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz
from cudaq_pulse.runtime._map import _end_tones

from tests._sources import source_file

_EXAMPLE = source_file("examples/transmon/transmon_surface17_flux_cz.py")


def _definitions() -> dict:
    """The example's gate kernel, its system, its shot kernel and its names,
    without simulating anything."""
    import contextlib
    import io

    source = _EXAMPLE.read_text()
    found: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(source[: source.index("# [start values]")], str(_EXAMPLE), "exec"), found)
    return found


EX = _definitions()
PAIR = EX["PAIR"]
LEVELS = 3
I01, I10, I11 = 1, LEVELS, LEVELS + 1


class _FluxBackend:
    """A backend that drives coupling lines, to read their samples."""

    name = "flux"
    coupling_lines = True


@pytest.fixture(scope="module")
def system():
    made = pulse.quantum_system("transmon_surface17").replace(
        mlir_definitions={"cz": transmon_surface17_flux_cz()}
    )
    return pulse.QuantumSystem.from_dict(made.as_dict())


@pytest.fixture(scope="module")
def values(system):
    """The example's values: the auxiliary's 1-2 transition 1.125 MHz below
    the interaction frequency, the transition at 0.99 of the amplitude."""
    aux, data = system.physical_qudits[EX["AUX"]], system.physical_qudits[EX["DATA"]]
    coupling = system.coupling(system.qudits[EX["AUX"]], system.qudits[EX["DATA"]])
    interaction = coupling.get_calibration(pulse.gates.CZ).interaction_frequency_hz
    amplitude = float(data.tuning.amplitude_for(interaction))
    park = 0.0
    for _ in range(4):
        park = float(aux.tuning.amplitude_for(interaction - 1.125e6 - aux.tuning(park)[1]))
    return {
        f"{PAIR}.cz.amplitude": amplitude,
        f"{PAIR}.cz.transition": 0.99 * amplitude,
        f"{PAIR}.cz.park": park,
        f"{PAIR}.cz.phase_aux": 0.0,
        f"{PAIR}.cz.phase_data": 0.0,
        f"{PAIR}.cz.plateau": 51,
        f"{PAIR}.cz.step": 2,
        f"{PAIR}.cz.ramp": 32,
        f"{PAIR}.cz.buffer": 8,
    }


def test_the_text_is_read_only_when_the_function_is_called():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "pulse.QuantumSystem.from_dict(pulse.quantum_system('transmon_surface17').as_dict())\n"
        "name = 'cudaq_pulse.quantum_systems._transmon_surface17_flux_cz'\n"
        "assert name not in sys.modules, name\n"
        "from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz\n"
        "assert transmon_surface17_flux_cz() is transmon_surface17_flux_cz()\n"
        "assert name in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# The named values of the gate on one pair, in the order the definition takes them.
FLOATS = ["amplitude", "transition", "park", "phase_aux", "phase_data"]
LENGTHS = ["plateau", "step", "ramp", "buffer"]
NAMES = [f"{PAIR}.cz.{name}" for name in FLOATS + LENGTHS]
DRIVE = "!pulse.drive_line, !pulse.tone"
COUPLING = "!pulse.coupling_line"


def _shot_text() -> str:
    """A module of the two qudits that calls the CZ by name: its values are
    the module's, named after the pair."""
    floats = ", ".join(f"%{name}: f64" for name in FLOATS)
    lengths = ", ".join(f"%{name}: i64" for name in LENGTHS)
    passed = ", ".join(f"%{name}" for name in FLOATS + LENGTHS)
    types = ", ".join(["f64"] * len(FLOATS) + ["i64"] * len(LENGTHS))
    names = ", ".join(f'"{name}"' for name in NAMES)
    return f"""module attributes {{pulse.coupling_lines, pulse.param_names = [{names}]}} {{
  func.func @shot({floats}, {lengths}, %aux: !pulse.qudit, %data: !pulse.qudit) {{
    %da, %ta = pulse.get_drive_line %aux : (!pulse.qudit) -> ({DRIVE})
    %dd, %td = pulse.get_drive_line %data : (!pulse.qudit) -> ({DRIVE})
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> {COUPLING}
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> {COUPLING}
    %da1, %ta1, %dd1, %td1, %fa1, %fd1 = pulse.call @cz({passed}, %da, %ta, %dd, %td, %fa, %fd)
        : ({types}, {DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
        -> ({DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
    return
  }}
}}"""


def _load(system, values):
    pair = [system.qudits[EX["AUX"]], system.qudits[EX["DATA"]]]
    return pulse.load(_shot_text(), entry="shot", qudits=pair, schedule="asap", values=values)


def _rows(program):
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]


def test_a_system_file_keeps_the_cz_definition(system):
    block = system.as_dict()["calibrations"]
    assert block["format"] == "cudaq-pulse.calibrations/1"
    assert list(block["definitions"]) == ["cz"]
    assert system.mlir_definitions["cz"] == transmon_surface17_flux_cz()
    assert pulse.QuantumSystem.from_dict(system.as_dict()) == system


def test_a_shot_calls_the_cz_by_name_and_its_numbers_are_named_values(system, values):
    program = _load(system, values)
    floats = tuple(f"{PAIR}.cz.{name}" for name in FLOATS)
    assert program.generic.parameters == floats
    assert program.arguments == tuple(values[name] for name in floats)
    by_line = {}
    for event in program.schedule:
        by_line.setdefault(event.qudit, []).append(_rows_of(event))
    # The data qubit: buffer, ramp, plateau, two transition sections, the
    # second plateau one cycle shorter, ramp, buffer. The auxiliary: ramp,
    # +park and -park, ramp. Both drive lines held for the 185 cycles.
    assert sorted(by_line[EX["DATA"]]) == sorted(
        [("wait", 0, 8), ("drive", 8, 32), ("drive", 40, 51), ("drive", 91, 2)]
        + [("drive", 93, 2), ("drive", 95, 50), ("drive", 145, 32), ("wait", 177, 8)]
        + [("wait", 0, 185)]
    )
    assert sorted(by_line[EX["AUX"]]) == sorted(
        [("wait", 0, 8), ("drive", 8, 32), ("drive", 40, 53), ("drive", 93, 52)]
        + [("drive", 145, 32), ("wait", 177, 8), ("wait", 0, 185)]
    )
    assert float(program.duration) == 92.5


def test_the_example_kernel_gives_the_program_the_module_gives(system, values):
    """The example's shot kernel, with the lengths it gives the call, runs
    the gate as the module that calls it does: the same schedule, its float
    values under the kernel's argument names and its lengths under the
    call's."""
    floats = {name: values[f"{PAIR}.cz.{name}"] for name in FLOATS}
    pair = [system.qudits[EX["AUX"]], system.qudits[EX["DATA"]]]
    program = pulse.compile(EX["shot"], schedule="asap").lower(*pair, **floats)
    loaded = _load(system, values)
    assert _rows(program) == _rows(loaded)
    assert program.generic.parameters == tuple(FLOATS)
    longer = program.rebind({f"{PAIR}.cz.plateau": 53})
    assert _rows(longer) == _rows(_load(system, {**values, f"{PAIR}.cz.plateau": 53}))


@pytest.mark.parametrize("lengths", [{}, {"plateau": 53, "ramp": 16}, {"step": 3, "buffer": 1}])
def test_the_example_kernel_defines_the_shipped_cz(system, values, lengths):
    """The example's gate is a kernel kept as the definition: on its system,
    a shot runs the pulses the shipped text runs, at the lengths both are
    written at and at others, and the simulator ends in the same state."""
    ours = EX["system"]
    assert (
        "cz" in ours.mlir_definitions
        and ours.mlir_definitions["cz"] != system.mlir_definitions["cz"]
    )
    signature = ours.mlir_definitions["cz"].splitlines()[1]
    assert signature.count(": f64") == 5 and signature.count(": i64") == 4
    named = {**values, **{f"{PAIR}.cz.{name}": n for name, n in lengths.items()}}
    floats = {name: named[f"{PAIR}.cz.{name}"] for name in FLOATS}
    compiled = pulse.compile(EX["shot"], schedule="asap")

    def lowered(on):
        program = compiled.lower(on.qudits[EX["AUX"]], on.qudits[EX["DATA"]], **floats)
        return program.rebind({f"{PAIR}.cz.{name}": n for name, n in lengths.items()})

    theirs, mine = lowered(system), lowered(ours)
    assert _rows(mine) == _rows(theirs) == _rows(_load(system, named))
    states = [pulse.simulate(p, levels=LEVELS).density_matrix for p in (mine, theirs)]
    assert np.array_equal(states[0], states[1])


def _rows_of(event):
    return (event.kind, event.start_cycles, event.duration_cycles)


def test_rebind_of_a_value_keeps_the_schedule_and_equals_a_fresh_load(system, values):
    program = _load(system, values)
    name = f"{PAIR}.cz.transition"
    rebound = program.rebind({name: 0.9 * values[name]})
    fresh = _load(system, {**values, name: 0.9 * values[name]})
    assert _rows(rebound) == _rows(program) == _rows(fresh)
    assert rebound.arguments == fresh.arguments


@pytest.mark.parametrize("length", ["plateau", "step", "ramp", "buffer"])
def test_rebind_of_a_length_schedules_again_as_a_fresh_load(system, values, length):
    program = _load(system, values)
    name = f"{PAIR}.cz.{length}"
    rebound = program.rebind({name: values[name] + 2})
    fresh = _load(system, {**values, name: values[name] + 2})
    assert _rows(rebound) == _rows(fresh) != _rows(program)
    assert float(rebound.duration) == float(program.duration) + 2.0  # 2 x 2 cycles of 0.5 ns
    assert rebound.mlir() == fresh.mlir()


# ── What the gate must be ────────────────────────────────────────────────────


def _state(aux_level, data_level):
    psi = np.zeros(LEVELS * LEVELS, dtype=complex)
    psi[data_level + LEVELS * aux_level] = 1.0
    return psi


def _numbers(program):
    """The conditional phase, the leakage of |11>, the phase each qubit
    gathers alone (data, auxiliary; degrees in (-180, 180]) and the
    population |01> sends to |10>."""
    plus = (_state(0, 0) + _state(0, 1) + _state(1, 0) + _state(1, 1)) / 2
    rho = pulse.simulate(program, levels=LEVELS, initial_state=plus).density_matrix
    data, aux = np.angle(rho[I01, 0]), np.angle(rho[I10, 0])
    phase = math.degrees(np.angle(rho[I11, 0]) - data - aux) % 360.0
    rho = pulse.simulate(program, levels=LEVELS, initial_state=_state(1, 1)).density_matrix
    leakage = 1.0 - sum(rho[i, i].real for i in (0, I01, I10, I11))
    rho = pulse.simulate(program, levels=LEVELS, initial_state=_state(0, 1)).density_matrix
    return phase, leakage, math.degrees(data), math.degrees(aux), float(rho[I10, I10].real)


def _pulses(program):
    """The samples of each coupling line, by qudit, its pulses joined."""
    lines, pulses = backends._coupling_pulses(_FluxBackend(), program)
    joined: dict = {}
    for line, _, samples, *_ in sorted(pulses, key=lambda p: (p[0], p[1])):
        joined.setdefault(lines[line].qudits[0], []).append(np.asarray(samples))
    return {qudit: np.concatenate(parts) for qudit, parts in joined.items()}


def _shape_faults(program, values):
    """What is wrong with the pulses and the drive lines of *program*."""
    faults = []
    peaks = {EX["DATA"]: values[f"{PAIR}.cz.amplitude"], EX["AUX"]: values[f"{PAIR}.cz.park"]}
    for qudit, samples in _pulses(program).items():
        peak = abs(peaks[qudit])
        if abs(samples.sum()) > 1e-3 * peak:
            faults.append(f"qudit {qudit}: not net-zero ({samples.sum():.2e})")
        signs = np.sign(samples)
        if signs[0] != np.sign(peaks[qudit]) or np.count_nonzero(np.diff(signs)) != 1:
            faults.append(f"qudit {qudit}: not one half on each side of its idle point")
        # The frequency follows |flux|: a sign change at the middle moves
        # nothing, a jump of |flux| does.
        jumps = np.abs(np.diff(np.abs(np.concatenate([[0.0], samples, [0.0]]))))
        if jumps.max() > 0.15 * peak:
            faults.append(f"qudit {qudit}: a jump of {jumps.max():.3f} flux quanta")
    whole = round(float(program.duration) * 2.0)  # cycles of 0.5 ns
    held = sorted(
        (e.start_cycles, e.duration_cycles)
        for e in program.schedule
        if e.kind == "wait" and e.line in (0, 1)
    )
    if held != [(0, whole)] * 2:
        faults.append(f"drive lines held for {held}, not the whole gate")
    return faults


def _physics_faults(program, values):
    """What is wrong with *program* as a CZ, simulated; its corrections set
    to minus the phases each qubit gathers without them."""
    phase, leakage, data, aux, swap = _numbers(program)
    faults = []
    if abs(phase - 180.0) > 1.0:
        faults.append(f"conditional phase {phase:.1f}")
    if leakage > 1e-3:
        faults.append(f"leakage {leakage:.1e}")
    if swap > 1e-4:
        faults.append(f"|01> to |10> {swap:.1e}")
    corrected = program.rebind(
        {f"{PAIR}.cz.phase_data": -math.radians(data), f"{PAIR}.cz.phase_aux": -math.radians(aux)}
    )
    # What a later pulse sees of each qubit: the phase it gathered, plus the
    # phase its drive tone ends at (the view of a result's gate_error, runtime._map).
    tones = _end_tones(corrected, float(corrected.duration))
    left = [
        math.degrees(math.remainder(math.radians(gathered) + tones[qudit][1], 2 * math.pi))
        for qudit, gathered in ((EX["DATA"], data), (EX["AUX"], aux))
    ]
    if max(map(abs, left)) > 1.0:
        faults.append(f"phases left after the corrections: {left[0]:.1f}, {left[1]:.1f}")
    return faults


def test_the_pulses_are_net_zero_smooth_and_the_drive_lines_held(system, values):
    program = _load(system, values)
    assert _shape_faults(program, values) == []
    samples = _pulses(program)
    for qudit in (EX["DATA"], EX["AUX"]):
        assert abs(samples[qudit][0]) < 1e-3 and abs(samples[qudit][-1]) < 1e-3


def test_simulated_it_is_a_cz_and_its_corrections_leave_no_phase(system, values):
    assert _physics_faults(_load(system, values), values) == []


def test_with_ramps_of_one_cycle_the_qubits_swap(system, values):
    program = _load(system, values)
    sudden = program.rebind({f"{PAIR}.cz.ramp": 1, f"{PAIR}.cz.plateau": 82})
    assert float(sudden.duration) == float(program.duration)
    assert _numbers(sudden)[4] > 1e-3
    assert _shape_faults(sudden, values) != []


# Wrong definitions: each a change of the text, and each must fail a check.
_MUTANTS = {
    "transition sign swapped": [
        (
            "%mid_up = pulse.square %step, %transition,",
            "%mid_up = pulse.square %step, %minus_transition,",
        ),
        (
            "%mid_down = pulse.square %step, %minus_transition,",
            "%mid_down = pulse.square %step, %transition,",
        ),
    ],
    "second transition not negated": [
        (
            "%mid_down = pulse.square %step, %minus_transition,",
            "%mid_down = pulse.square %step, %transition,",
        ),
    ],
    "second plateau not negated": [
        (
            "%down = pulse.square %second, %minus_amplitude,",
            "%down = pulse.square %second, %amplitude,",
        ),
    ],
    "park not negated": [
        (
            "%park_down = pulse.square %held_second, %minus_park,",
            "%park_down = pulse.square %held_second, %park,",
        ),
    ],
    "corrections swapped between tones": [
        ("pulse.shift_phase %ta, %phase_aux", "pulse.shift_phase %ta, %phase_data"),
        ("pulse.shift_phase %td, %phase_data", "pulse.shift_phase %td, %phase_aux"),
    ],
    "correction negated": [
        (
            "%ta1 = pulse.shift_phase %ta, %phase_aux",
            "%minus_phase_aux = arith.negf %phase_aux : f64\n"
            "    %ta1 = pulse.shift_phase %ta, %minus_phase_aux",
        ),
    ],
    "drive lines held for half the gate": [
        ("%dd1 = pulse.wait %dd, %whole_time", "%dd1 = pulse.wait %dd, %half_time"),
        ("%da1 = pulse.wait %da, %whole_time", "%da1 = pulse.wait %da, %half_time"),
        (
            "%whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration",
            "%whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration\n"
            "    %half_time = pulse.duration_from_int %half : (i64) -> !pulse.duration",
        ),
    ],
    "ramps of squares": [
        ("pulse.tanh_ramp %ramp, %amplitude, %sigma", "pulse.square %ramp, %amplitude, %zero"),
        ("pulse.tanh_ramp %ramp, %park, %sigma", "pulse.square %ramp, %park, %zero"),
    ],
}


@pytest.mark.parametrize("mutant", sorted(_MUTANTS))
def test_a_wrong_definition_fails_a_check(system, values, mutant):
    text = transmon_surface17_flux_cz()
    for old, new in _MUTANTS[mutant]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    program = _load(system, values).rebind_definitions({"cz": text})
    assert _shape_faults(program, values) or _physics_faults(program, values)


def test_without_decay_the_map_is_a_cz_to_1e_3(system, values):
    lasting = {
        index: qudit.replace(t1_us=1e9, t2_star_us=2e9, t2_echo_us=None, tuning=qudit.tuning)
        for index, qudit in system.physical_qudits.items()
    }
    still = system.replace(qudits=lasting)
    program = _load(still, values)
    _, _, data, aux, _ = _numbers(program)
    corrected = program.rebind(
        {f"{PAIR}.cz.phase_data": -math.radians(data), f"{PAIR}.cz.phase_aux": -math.radians(aux)}
    )
    cz = pulse.simulate(corrected, levels=LEVELS)
    assert cz.gate_error(pulse.gates.CZ) < 1e-3
    assert cz.gate_error(np.eye(4)) > 0.3
    assert cz.gate_error(np.diag([1, 1, 1, 1j])) > 0.1  # a CPHASE of 90 degrees
