# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration definitions that hold coupling lines, and the programs that
call them.

A flux CZ is one definition: a pulse on the coupling line of its two
qudits, a pulse on its first qudit's own tuning line, a turn of each
qudit's drive tone and both drive lines held for the gate. Every number is a
value the call passes. The callee takes each coupling line the definition
gets after the lines of every qudit, in the order the definition gets them,
and a call that hands it the coupling line of other qudits is refused.

A program that calls it, loaded with ``schedule=`` or as written, is the
kernel compiled with the gate's operations in place: the same schedule, fine
delays, lines, check and starts, on control systems whose coupling lines
have delays and timesteps of their own.
"""

from __future__ import annotations

import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import CouplingLine, DriveLine
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    shift_phase,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

from tests.test_load_schedule import POLICIES

TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
DT = "!pulse.drive_line, !pulse.tone"
CL = "!pulse.coupling_line"

# The control systems: the delays (ns) of the coupling line of qudits 0 and
# 1, of qudit 0's own tuning line and of qudit 0's drive line, and the
# coupler's own timestep.
MACHINES = {
    "undelayed": {},
    "coupler_delayed": {"coupler_ns": 1.5},
    "all_delayed": {"coupler_ns": 2.0, "tuning_ns": 1.0, "drive_ns": 0.5},
    "own_timestep": {"coupler_ns": 4.0, "steps": 8},
}


def control_system(
    coupler_ns: float = 0.0, tuning_ns: float = 0.0, drive_ns: float = 0.0, steps: int | None = None
) -> ControlSystem:
    own = {"cycles_per_timestep": steps} if steps else {}
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[DriveLine(0, delay_ns=drive_ns), 1],
                readout_lines=[0, 1],
                feedback_latency_cycles=30,
            ).with_coupling_lines(
                [
                    CouplingLine((0, 1), delay_ns=coupler_ns, **own),
                    CouplingLine(0, delay_ns=tuning_ns),
                    CouplingLine(1),
                ]
            )
        ]
    )


def quantum_system(machine: ControlSystem, definitions: dict[str, str] | None = None):
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    system = pulse.quantum_system(
        name="flux_pair",
        qudits={
            i: PhysicalQudit(i, f, 40.0, 20.0, anharmonicity_hz=-2e8, tuning=tuning)
            for i, f in ((0, 4.6e9), (1, 4.4e9))
        },
        couplings=[Coupling((0, 1), 4.0e6, control=exchange)],
        control_system=machine,
    )
    return system.replace(mlir_definitions=definitions or DEFINITIONS)


X = f"""module {{
  func.func @x(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DT})
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{{duration_cycles = 16
        : i64, start_cycles = 0 : i64}}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    return
  }}
}}"""


def cz_text(length: str = "24") -> str:
    """The flux CZ, 24 cycles long; *length* is the text of its length."""
    constant = "" if length.startswith("%") else f"    %len_n = arith.constant {length} : i64\n"
    n = length if length.startswith("%") else "%len_n"
    taken = ", %n: i64" if length.startswith("%") else ""
    return f"""module attributes {{pulse.coupling_lines}} {{
  func.func @cz(%coupler: f64, %tuning: f64, %rz_a: f64, %rz_b: f64{taken}, %a: !pulse.qudit,
      %b: !pulse.qudit) {TIMED} {{
{constant}    %z = arith.constant 0.0 : f64
    %len = pulse.duration_from_int {n} : (i64) -> !pulse.duration
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> ({DT})
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> ({DT})
    %cab = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> {CL}
    %ca = pulse.get_coupling_line %a : (!pulse.qudit) -> {CL}
    %wc = pulse.square {n}, %coupler, %z : i64, f64, f64 -> !pulse.waveform
    %wq = pulse.square {n}, %tuning, %z : i64, f64, f64 -> !pulse.waveform
    %cab1 = pulse.drive_baseband %cab, %wc <{{duration_cycles = 24
        : i64, start_cycles = 0 : i64}}> : {CL}, !pulse.waveform -> {CL}
    %ca1 = pulse.drive_baseband %ca, %wq <{{duration_cycles = 24
        : i64, start_cycles = 0 : i64}}> : {CL}, !pulse.waveform -> {CL}
    %na = arith.negf %rz_a : f64
    %nb = arith.negf %rz_b : f64
    %ta1 = pulse.shift_phase %ta, %na <{{duration_cycles = 0
        : i64, start_cycles = 0 : i64}}> : !pulse.tone, f64 -> !pulse.tone
    %tb1 = pulse.shift_phase %tb, %nb <{{duration_cycles = 0
        : i64, start_cycles = 0 : i64}}> : !pulse.tone, f64 -> !pulse.tone
    %da1 = pulse.wait %da, %len <{{duration_cycles = 24
        : i64, start_cycles = 0 : i64}}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %db1 = pulse.wait %db, %len <{{duration_cycles = 24
        : i64, start_cycles = 0 : i64}}> : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    return
  }}
}}"""


DEFINITIONS = {"x": X, "cz": cz_text()}
VALUES = {"amp": 0.1, "coupler": 0.3, "tuning": -0.2, "rz_a": 0.1, "rz_b": 0.2}
NAMES = ["amp", "coupler", "tuning", "rz_a", "rz_b"]


def calling(
    *, swap: bool = False, length: bool = False, starts: bool = False, stated: int | None = None
) -> str:
    """x on qudit 0, cz on (0, 1), x on qudit 1, by name. *swap*: the
    coupling lines fetched for the qudits the other way round, so the
    tuning line handed to cz is qudit 1's. *length*: cz's length is the
    value ``n``. *starts*: each call states its start (as written), and
    the call of cz the length *stated* where given."""
    a, b = ("%q1", "%q0") if swap else ("%q0", "%q1")
    names = NAMES + (["n"] if length else [])
    quoted = ", ".join(f'"{n}"' for n in names)
    args = ", ".join(f"%{n}: {'i64' if n == 'n' else 'f64'}" for n in names)
    extra, extra_t = (", %n", ", i64") if length else ("", "")

    def at(start: int, cycles: int | None = None) -> str:
        if not starts:
            return ""
        if cycles is None:
            return f" <{{start_cycles = {start} : i64}}>"
        return f" <{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"

    return f"""module attributes {{pulse.coupling_lines, pulse.param_names = [{quoted}]}} {{
  func.func @main({args}, %q0: !pulse.qudit, %q1: !pulse.qudit){" " + TIMED if starts else ""} {{
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DT})
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DT})
    %cab = pulse.get_coupling_line {a}, {b} : (!pulse.qudit, !pulse.qudit) -> {CL}
    %ca = pulse.get_coupling_line {a} : (!pulse.qudit) -> {CL}
    %d2, %t2 = pulse.call @x(%amp, %d0, %t0){at(0)} : (f64, {DT}) -> ({DT})
    %d3, %t3, %d4, %t4, %cab1, %ca1 = pulse.call @cz(%coupler, %tuning, %rz_a, %rz_b{extra},
        %d2, %t2, %d1, %t1, %cab, %ca){at(16, stated)}
        : (f64, f64, f64, f64{extra_t}, {DT}, {DT}, {CL}, {CL}) -> ({DT}, {DT}, {CL}, {CL})
    %d5, %t5 = pulse.call @x(%amp, %d4, %t4){at(40)} : (f64, {DT}) -> ({DT})
    return
  }}
}}"""


@pulse.kernel
def in_place(a, b):
    da, db = get_drive_line(a), get_drive_line(b)
    cab, ca = get_coupling_line(a, b), get_coupling_line(a)
    drive(da, square(16, 0.1))
    sync(da, db, cab, ca)
    drive(cab, square(24, 0.3))
    drive(ca, square(24, -0.2))
    shift_phase(da.tone, -0.1)
    shift_phase(db.tone, -0.2)
    wait(da, 24)
    wait(db, 24)
    drive(db, square(16, 0.1))


def compiled(machine: ControlSystem, policy: str):
    system = quantum_system(machine)
    return pulse.compile(
        in_place, quantum_system=system, control_system=machine, schedule=policy
    ).lower(*system.qudits)


def loaded(machine: ControlSystem, policy: str | None, text: str | None = None, **values):
    system = quantum_system(machine)
    return pulse.load(
        text or calling(),
        entry="main",
        qudits=list(system.qudits),
        control_system=machine,
        schedule=policy,
        values={**VALUES, **values},
    )


def seen(program) -> list:
    """The schedule, the fine delays that are not 0, the lines, the check,
    and the start of each drive, pulse at baseband and wait in the module.
    (A tone change carries no time of its own: each reader applies it at
    its tone's next pulse.)"""
    return [
        list(program.schedule),
        {line: fine for line, fine in (program.fine_delays or {}).items() if fine},
        list(program.lines),
        list(pulse.controller.check(program)),
        sorted(
            re.findall(
                r"(pulse\.(?:drive_baseband|drive|wait)) [^\n]*start_cycles = (\d+)",
                program.mlir(),
            )
        ),
    ]


def test_a_definition_holds_coupling_lines_and_reads_back_from_its_file():
    system = quantum_system(control_system())
    again = pulse.QuantumSystem.from_dict(system.as_dict())
    assert again.mlir_definitions == system.mlir_definitions
    assert "pulse.get_coupling_line %a, %b" in again.mlir_definitions["cz"]


def test_the_callee_takes_its_coupling_lines_after_the_qudits_lines():
    program = loaded(control_system(), "asap")
    text = program.mlir()
    assert "pulse.call" not in text
    assert program.lines[2].role == "coupling" and program.lines[2].qudits == (0, 1)
    assert program.lines[3].role == "coupling" and program.lines[3].qudits == (0,)
    flux = [(e.line, e.start_cycles, e.duration_cycles) for e in program.schedule if e.line >= 2]
    assert flux == [(2, 16, 24), (3, 16, 24)]


@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("policy", ("asap", "rcp"))
def test_a_program_that_calls_a_flux_cz_is_the_kernel_with_it_in_place(policy, machine):
    """Placed by the schedule passes, the call of cz is the kernel with the
    gate's operations in place after a sync of its four lines: each pulse
    on a coupling line delayed by its own line, on its own grid."""
    control = control_system(**MACHINES[machine])
    assert seen(loaded(control, policy)) == seen(compiled(control, policy))


@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("policy", ("alap", "alap_rcp"))
def test_a_call_of_a_flux_cz_is_placed_late_as_one_block(policy, machine):
    """As late as possible, the call keeps its operations where the
    definition places them relative to each other: it ends where the x on
    its second qudit starts, as it does as early as possible here, where
    in place each line of the gate would move on its own."""
    control = control_system(**MACHINES[machine])
    late, early = loaded(control, policy), loaded(control, "asap")
    assert list(late.schedule) == list(early.schedule)


@pytest.mark.parametrize("machine", MACHINES)
def test_a_flux_cz_as_written_is_the_kernel_with_it_in_place(machine):
    """Each call states its start: the program is the kernel scheduled ASAP
    with the gate in place."""
    control = control_system(**MACHINES[machine])
    if MACHINES[machine].get("steps"):
        pytest.skip("starts as written are on the undelayed grid of every line")
    assert seen(loaded(control, None, calling(starts=True))) == seen(compiled(control, "asap"))


@pytest.mark.parametrize("schedule", (None, "asap"))
def test_a_call_handed_the_coupling_line_of_other_qudits_is_refused(schedule):
    with pytest.raises(pulse.CompilationError, match=r"main calls @cz and hands it"):
        loaded(control_system(), schedule, calling(swap=True, starts=schedule is None))


def test_rebinding_the_flux_values_is_a_fresh_load():
    control = control_system(coupler_ns=1.5)
    first = loaded(control, "asap")
    new = {"coupler": 0.25, "tuning": -0.15, "rz_a": 0.3}
    rebound = first.rebind(new)
    fresh = loaded(control, "asap", **new)
    assert rebound.mlir() == fresh.mlir()
    assert seen(rebound) == seen(fresh)


def test_rebinding_the_length_of_a_flux_cz_places_it_again():
    control = control_system(coupler_ns=1.5)
    definitions = {"x": X, "cz": cz_text("%n")}
    system = quantum_system(control, definitions)

    def load(n: int):
        return pulse.load(
            calling(length=True),
            entry="main",
            qudits=list(system.qudits),
            control_system=control,
            schedule="asap",
            values={**VALUES, "n": n},
        )

    rebound = load(24).rebind({"n": 40})
    fresh = load(40)
    assert seen(rebound) == seen(fresh)
    flux = [(e.line, e.start_cycles, e.duration_cycles) for e in fresh.schedule if e.line >= 2]
    assert [d for _, _, d in flux] == [40, 40]
    last = max(e.start_cycles for e in fresh.schedule if e.line == 1)
    assert last >= 16 + 40


def test_a_definition_drives_a_coupling_line_at_baseband_only():
    text = cz_text()
    toned = re.sub(
        r"%ca1 = pulse\.drive_baseband %ca, %wq <\{[^}]*\}>\s*: [^\n]*",
        "%cf = arith.constant 1.0e8 : f64\n"
        "    %ct = pulse.tone %cf, %z : f64, f64 -> !pulse.tone\n"
        "    %ca1, %ct1 = pulse.drive %ca, %wq, %ct\n"
        "        <{duration_cycles = 24 : i64, start_cycles = 0 : i64}>\n"
        "        : !pulse.coupling_line, !pulse.waveform, !pulse.tone\n"
        "        -> !pulse.coupling_line, !pulse.tone",
        text,
        count=1,
    )
    assert toned != text
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        quantum_system(control_system(), {"x": X, "cz": toned})
    assert "calibrations.definitions.cz" in str(raised.value)
    assert "drives a coupling line at a tone" in str(raised.value)


def as_written_with_length(n: int, stated: int | None = None):
    control = control_system(coupler_ns=1.5)
    system = quantum_system(control, {"x": X, "cz": cz_text("%n")})
    return pulse.load(
        calling(length=True, starts=True, stated=stated),
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        values={**VALUES, "n": n},
    )


def flux_of(program) -> list:
    return [(e.line, e.start_cycles, e.duration_cycles) for e in program.schedule if e.line >= 2]


def test_a_call_as_written_runs_its_function_timed_for_the_numbers_it_passes():
    """As written, the call of cz keeps the start it states and lasts what
    its numbers time it for: 16 cycles here, where cz is written at 24."""
    short = as_written_with_length(16)
    assert flux_of(short) == [(2, 19, 16), (3, 16, 16)]
    assert flux_of(as_written_with_length(24)) == [(2, 19, 24), (3, 16, 24)]


def test_a_call_as_written_that_states_another_length_than_it_lasts_is_refused():
    with pytest.raises(
        pulse.CompilationError,
        match=r"main calls cz, which lasts 16 cycles with the numbers the call passes, "
        r"and the call states duration_cycles = 24",
    ):
        as_written_with_length(16, stated=24)
    assert flux_of(as_written_with_length(16, stated=16)) == [(2, 19, 16), (3, 16, 16)]


def test_rebinding_a_length_as_written_loads_again_where_the_starts_still_hold():
    """A rebind of the length loads the program again: a shorter cz keeps
    every start the program states; a longer one runs into the x that
    starts on its second qudit's drive line at cycle 40, and is refused."""
    program = as_written_with_length(24)
    shorter = program.rebind({"n": 20})
    assert seen(shorter) == seen(as_written_with_length(20))
    with pytest.raises(
        pulse.CompilationError,
        match=r"main calls cz at cycle 16, which lasts 32 cycles with n = 32, until cycle 48, "
        r"and the call of x that follows it on one of its lines starts at cycle 40: "
        r"a call loaded as written keeps the start it states",
    ):
        program.rebind({"n": 32})


class FluxBackend:
    """A backend that drives coupling lines on outputs of their own."""

    name = "flux"
    coupling_lines = True


def flux_nodes(program) -> list:
    from cudaq_pulse import backends

    lines, nodes, _ = backends._program_tree(FluxBackend(), program)
    return [
        (lines[n[2]], n[4], n[5], n[8]["shape"], n[9]["re"])
        for n in nodes
        if n[0] == "drive" and n[3] == -1
    ]


def test_a_backend_reads_the_flux_pulses_of_a_called_cz_through_the_walk():
    """The walk gives each pulse of the called cz on a coupling line its
    line, start, length, waveform and amplitude, with the values the program
    was loaded or rebound with; the exports keep refusing the program."""
    program = loaded(control_system(coupler_ns=1.5), "asap")
    assert flux_nodes(program) == [
        (("coupling", (0, 1)), 19, 24, "square", 0.3),
        (("coupling", (0,)), 16, 24, "square", -0.2),
    ]
    rebound = program.rebind({"coupler": 0.25, "tuning": -0.15})
    assert [n[4] for n in flux_nodes(rebound)] == [0.25, -0.15]
    with pytest.raises(pulse.UnsupportedError, match="holds a coupling line"):
        program.export_to_controller()


@pytest.mark.parametrize("named", [False, True], ids=["constant", "named_value"])
def test_a_call_as_written_that_states_less_than_its_function_lasts_is_refused(named):
    """A call that passes numbers is not held to its function's length when
    the module is read (the numbers may time the function otherwise); the
    load holds it, its number a constant or a named value."""
    system = quantum_system(control_system(), {"x": X})
    names = '{pulse.param_names = ["amp"]}' if named else "{}"
    argument = "%amp: f64, " if named else ""
    constant = "" if named else "    %amp = arith.constant 0.1 : f64\n"
    text = f"""module attributes {names} {{
  func.func @main({argument}%q0: !pulse.qudit) {TIMED} {{
{constant}    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DT})
    %d1, %t1 = pulse.call @x(%amp, %d0, %t0)
        <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}> : (f64, {DT}) -> ({DT})
    return
  }}
}}"""
    with pytest.raises(
        pulse.CompilationError, match="main calls x for 8 cycles, and it is 16 cycles long"
    ):
        pulse.load(
            text,
            entry="main",
            qudits=[system.qudits[0]],
            values={"amp": 0.1} if named else None,
        )


# ── Resource limits: a call of a coupling definition run as its copy under
# the limits (the reader's minimal case, and the random cases that failed
# before the copy placed its pulses on coupling lines) ───────────────────

CZD = f"""module attributes {{pulse.coupling_lines}} {{
  func.func @czd(%amp: f64, %a: !pulse.qudit, %b: !pulse.qudit) {TIMED} {{
    %n = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> ({DT})
    %db, %tb = pulse.get_drive_line %b : (!pulse.qudit) -> ({DT})
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> {CL}
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %da1, %ta1 = pulse.drive %da, %w, %ta <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    %db1, %tb1 = pulse.drive %db, %w, %tb <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    %c1 = pulse.drive_baseband %c, %w <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {CL}, !pulse.waveform -> {CL}
    return
  }}
}}"""

CZD_MAIN = f"""module attributes {{pulse.coupling_lines, pulse.param_names = ["amp"]}} {{
  func.func @main(%amp: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DT})
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DT})
    %c = pulse.get_coupling_line %q0, %q1 : (!pulse.qudit, !pulse.qudit) -> {CL}
    %r:5 = pulse.call @czd(%amp, %d0, %t0, %d1, %t1, %c)
        : (f64, {DT}, {DT}, {CL}) -> ({DT}, {DT}, {CL})
    return
  }}
}}"""


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_a_coupling_definition_over_a_drive_limit_runs_its_copy_under_the_limit(policy):
    """One drive at a time: the call runs its definition scheduled again
    under the limit, its two drives one after the other, and its pulse on
    the coupling line where the definition places it, taking no lane."""
    import dataclasses

    control = dataclasses.replace(control_system(), max_concurrent_drives=1)
    system = quantum_system(control, {"czd": CZD})
    program = pulse.load(
        CZD_MAIN,
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule=policy,
        values={"amp": 0.1},
    )
    rows = sorted((e.line, e.start_cycles, e.duration_cycles) for e in program.schedule)
    assert rows == [(0, 0, 16), (1, 16, 16), (2, 0, 16)]
    assert program.lines[2].role == "coupling"


_CASES_FILE = Path(__file__).resolve().parent / "coupling_definition_limit_cases.json"
# Random cases (tests/_coupling_definition_cases.py) whose calls ran their
# copies under a drive limit with their pulses on coupling lines not placed:
# by seed, without and with the definitions' lines first used past cycle 0.
_LIMIT_SEEDS = [
    *[(seed, False) for seed in (5010, 5050, 5056, 5063, 5104, 5133, 5156, 5221, 5236, 5264)],
    *[(seed, False) for seed in (5292, 5302, 5306, 5344, 5346, 5423, 5445, 5465, 5497, 5521)],
    *[(seed, False) for seed in (5522, 5534, 5537, 5578, 5580, 5587, 5607, 5671, 5715)],
    *[(seed, True) for seed in (9050, 9100, 9104, 9107, 9120, 9130, 9148, 9175, 9205, 9207)],
    *[(seed, True) for seed in (9211, 9240, 9253, 9264, 9335, 9344, 9345, 9573, 9584, 9585)],
    (9586, True),
]


def _walked_flux(program) -> dict:
    from cudaq_pulse import backends

    lines, nodes, _ = backends._program_tree(FluxBackend(), program)
    found: dict = {}
    for node in nodes:
        if node[0] == "drive" and node[3] == -1 and lines[node[2]][0] == "coupling":
            assert node[8] is not None and node[8]["shape"] == "square"
            found.setdefault(tuple(lines[node[2]][1]), []).append((node[5], node[9]["re"]))
    return found


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
@pytest.mark.parametrize(("seed", "offsets"), _LIMIT_SEEDS)
def test_random_calls_of_coupling_definitions_load_under_a_drive_limit(seed, offsets, policy):
    from tests import _coupling_definition_cases as cases

    made = cases.case(seed, offsets)
    system = cases.system_of(made["control"], made["definitions"])
    program = pulse.load(
        made["program"],
        entry="main",
        qudits=list(system.qudits),
        control_system=made["control"],
        schedule=policy,
        values=made["values"],
    )
    assert not cases.overlaps(program)
    walked = _walked_flux(program)
    assert {tuple(sorted(k)): v for k, v in walked.items()} == {
        k: [(n, pytest.approx(a)) for n, a in v] for k, v in made["flux"].items()
    }


def _recorded_cases() -> list:
    import json

    return json.loads(_CASES_FILE.read_text())["cases"]


@pytest.mark.parametrize("index", range(12))
def test_recorded_calls_of_coupling_definitions_load_under_a_drive_limit(index):
    """Cases of an earlier draw of the random programs, kept as they were
    drawn: each loads under the limit with every pulse placed once."""
    from tests import _coupling_definition_cases as cases

    made = _recorded_cases()[index]
    control = cases.control_system_of(made["desc"])
    system = cases.system_of(control, made["definitions"])
    for policy in made["policies"]:
        program = pulse.load(
            made["program"],
            entry="main",
            qudits=list(system.qudits),
            control_system=control,
            schedule=policy,
            values=made["values"],
        )
        assert not cases.overlaps(program)
        assert "start_cycles = []" not in program.mlir()
        assert _walked_flux(program)


# A definition that reaches its qudits through coupling lines alone: the
# call binds them by the lines it hands, either way round.
FL2 = f"""module attributes {{pulse.coupling_lines}} {{
  func.func @fl2(%amp: f64, %a: !pulse.qudit, %b: !pulse.qudit) {TIMED} {{
    %n = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %cab = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> {CL}
    %ca = pulse.get_coupling_line %a : (!pulse.qudit) -> {CL}
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %cab1 = pulse.drive_baseband %cab, %w <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {CL}, !pulse.waveform -> {CL}
    %ca1 = pulse.drive_baseband %ca, %w <{{duration_cycles = 16 : i64, start_cycles = 0 : i64}}>
        : {CL}, !pulse.waveform -> {CL}
    return
  }}
}}"""


def fl2_program(tuning: str) -> str:
    return f"""module attributes {{pulse.coupling_lines, pulse.param_names = ["amp"]}} {{
  func.func @main(%amp: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %c01 = pulse.get_coupling_line %q0, %q1 : (!pulse.qudit, !pulse.qudit) -> {CL}
    %c = pulse.get_coupling_line %{tuning} : (!pulse.qudit) -> {CL}
    %r:2 = pulse.call @fl2(%amp, %c01, %c) : (f64, {CL}, {CL}) -> ({CL}, {CL})
    return
  }}
}}"""


@pytest.mark.parametrize("tuning", ["q0", "q1"])
def test_a_definition_of_coupling_lines_alone_binds_its_qudits_either_way(tuning):
    control = control_system()
    system = quantum_system(control, {"fl2": FL2})
    program = pulse.load(
        fl2_program(tuning),
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule="asap",
        values={"amp": 0.2},
    )
    tuned = {program.lines[e.line].qudits for e in program.schedule}
    assert tuned == {(0, 1), (int(tuning[1]),)}


def test_a_definition_of_coupling_lines_alone_handed_them_in_another_order_is_refused():
    """The tuning line in place of the coupler and the coupler in place of
    the tuning line: no binding of the definition's qudits fits, and the
    refusal names the line that does not, and no qudit the call does not
    fix."""
    control = control_system()
    system = quantum_system(control, {"fl2": FL2})
    text = fl2_program("q1").replace("@fl2(%amp, %c01, %c)", "@fl2(%amp, %c, %c01)")
    with pytest.raises(pulse.CompilationError) as raised:
        pulse.load(
            text,
            entry="main",
            qudits=list(system.qudits),
            control_system=control,
            schedule="asap",
            values={"amp": 0.2},
        )
    message = str(raised.value)
    assert (
        "main calls @fl2 and hands it, in place of the coupling line of its qudits 0, 1 "
        "(qudits ?, ? of main here, ? where no other line of the call says which), "
        "the coupling line of qudits 1 of main"
    ) in message


def test_a_length_rebind_as_written_is_the_same_for_text_and_bytecode():
    """Loaded as written from text or from bytecode, a program whose call
    states its start alone loads again with a new length, the same way."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    from tests.test_load_values import _calls_echo

    text = re.sub(
        r"(pulse\.call @echo\([^)]*\)) <\{duration_cycles = 40 : i64, (start_cycles = 0 : i64)\}>",
        r"\1 <{\2}>",
        _calls_echo(True),
    )
    assert "pulse.call @echo(%gap, %amp, %d, %t) <{start_cycles = 0 : i64}>" in text
    bytecode = native.MLIRPipeline().parse_to_module(text).serialize()[0]
    assert bytecode.startswith(b"ML\xefR") and b"pulse.call" not in bytecode
    system = quantum_system(control_system(), {"x": X})
    loaded = [
        pulse.load(form, entry="shot", qudits=[system.qudits[0]], values={"gap": 8.0, "amp": 0.1})
        for form in (text, bytecode)
    ]
    rebound = [program.rebind({"gap": 24.0}) for program in loaded]
    rows = [[(e.kind, e.start_cycles, e.duration_cycles) for e in p.schedule] for p in rebound]
    assert rows[0] == rows[1] == [("drive", 0, 16), ("wait", 16, 24), ("drive", 40, 16)]


# ── A coupling line on a timestep of its own ────────────────────────────────


def _timestep_system(step: int, drive_ns: float = 0.0, definitions=None):
    """Qudits 0 and 1, qudit 0's own tuning on a timestep of *step* cycles,
    qudit 1's drive line delayed *drive_ns*."""
    own = {"cycles_per_timestep": step} if step > 1 else {}
    control = ControlSystem(
        controllers=[
            Controller(
                drive_lines=[0, DriveLine(1, delay_ns=drive_ns)], readout_lines=[0, 1]
            ).with_coupling_lines([CouplingLine(0, **own), CouplingLine(1)])
        ]
    )
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    system = pulse.quantum_system(
        name="stepped",
        qudits={
            i: PhysicalQudit(i, 4.6e9 - 1e8 * i, 40.0, 20.0, anharmonicity_hz=-2e8, tuning=tuning)
            for i in (0, 1)
        },
        control_system=control,
    )
    return control, system.replace(mlir_definitions=definitions or {"x": _x_of(10)})


def _x_of(cycles: int) -> str:
    return X.replace("16", str(cycles))


_TWO_X = f"""module attributes {{pulse.coupling_lines, pulse.param_names = ["a", "b"]}} {{
  func.func @main(%a: f64, %b: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %d0, %t0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DT})
    %c = pulse.get_coupling_line %q0 : (!pulse.qudit) -> {CL}
    %n = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %w : {CL}, !pulse.waveform -> {CL}
    %d1, %t1 = pulse.call @x(%a, %d0, %t0) : (f64, {DT}) -> ({DT})
    %d2, %t2 = pulse.call @x(%b, %d1, %t1) : (f64, {DT}) -> ({DT})
    return
  }}
}}"""


@pulse.kernel
def _two_x_in_place(q0, q1):
    d = get_drive_line(q1)
    drive(get_coupling_line(q0), square(16, 0.1))
    drive(d, square(10, 0.1))
    drive(d, square(10, 0.2))


def _rows(program) -> list:
    lines = program.lines
    return sorted(
        (lines[e.line].role, lines[e.line].qudits, e.start_cycles, e.duration_cycles)
        for e in program.schedule
    )


@pytest.mark.parametrize(("step", "drive_ns"), [(8, 0.0), (8, 0.5), (4, 0.0)])
@pytest.mark.parametrize("policy", POLICIES)
def test_calls_off_a_coupling_lines_timestep_start_on_their_own_lines(policy, step, drive_ns):
    """Two calls of a 10-cycle x on qudit 1's drive line, beside a pulse on
    qudit 0's tuning line, which moves in timesteps of 8 (or 4): each call
    starts on the grids of its own lines, as the gates do in place, not on
    the coupling line's timestep."""
    control, system = _timestep_system(step, drive_ns)
    loaded = pulse.load(
        _TWO_X,
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule=policy,
        values={"a": 0.1, "b": 0.2},
    )
    compiled = pulse.compile(
        _two_x_in_place, quantum_system=system, control_system=control, schedule=policy
    ).lower(*system.qudits)
    assert _rows(loaded) == _rows(compiled)
    drives = [row[2] for row in _rows(loaded) if row[0] == "drive"]
    assert drives[1] - drives[0] == 10


_STEPPED_G = f"""module attributes {{pulse.coupling_lines}} {{
  func.func @g(%amp: f64, %a: !pulse.qudit, %b: !pulse.qudit) {TIMED} {{
    %n = arith.constant 4 : i64
    %m = arith.constant 16 : i64
    %z = arith.constant 0.0 : f64
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> ({DT})
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> {CL}
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %v = pulse.square %m, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %da1, %ta1 = pulse.drive %da, %w, %ta <{{duration_cycles = 4 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DT}
    %da2, %c2 = pulse.sync %da1, %c : !pulse.drive_line, {CL} -> !pulse.drive_line, {CL}
    %c3 = pulse.drive_baseband %c2, %v <{{duration_cycles = 16 : i64, start_cycles = 4 : i64}}>
        : {CL}, !pulse.waveform -> {CL}
    return
  }}
}}"""

_X_THEN_G = f"""module attributes {{pulse.coupling_lines, pulse.param_names = ["a", "b"]}} {{
  func.func @main(%a: f64, %b: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DT})
    %c = pulse.get_coupling_line %q0, %q1 : (!pulse.qudit, !pulse.qudit) -> {CL}
    %d1, %t1 = pulse.call @x(%a, %d0, %t0) : (f64, {DT}) -> ({DT})
    %d2, %t2, %c1 = pulse.call @g(%b, %d1, %t1, %c) : (f64, {DT}, {CL}) -> ({DT}, {CL})
    return
  }}
}}"""


@pulse.kernel
def _x_then_g_in_place(q0, q1):
    d0 = get_drive_line(q0)
    c = get_coupling_line(q0, q1)
    drive(d0, square(8, 0.1))
    sync(d0, c)
    drive(d0, square(4, 0.2))
    sync(d0, c)
    drive(c, square(16, 0.2))


def _stepped_coupler(limit=None, two=False):
    """The coupler of qudits 0 and 1 on a timestep of 8 cycles; with *two*,
    qudit 1's drive line on a second controller, the two controllers' starts
    known to 4 cycles."""
    kw = {"max_concurrent_drives": limit} if limit else {}
    lines = [CouplingLine((0, 1), cycles_per_timestep=8), CouplingLine(0), CouplingLine(1)]
    if not two:
        return ControlSystem(
            controllers=[
                Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(lines)
            ],
            **kw,
        )
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[0], readout_lines=[0], alignment_tolerance_cycles=4
            ).with_coupling_lines(lines),
            Controller(drive_lines=[1], readout_lines=[1], alignment_tolerance_cycles=4),
        ],
        **kw,
    )


@pytest.mark.parametrize("two", [False, True], ids=["one_controller", "two_controllers"])
@pytest.mark.parametrize("limit", [None, 1])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_definition_off_its_coupling_lines_timestep_runs_its_copy_for_the_grids(
    policy, limit, two
):
    """g drives qudit 0 for 4 cycles, then the coupler, which moves in
    timesteps of 8: called after an 8-cycle x, g runs its copy scheduled for
    the coupler's grid, where the gates written in place compile."""
    if limit and policy in ("asap", "alap"):
        pytest.skip("a limit is kept by rcp and alap_rcp")
    control = _stepped_coupler(limit, two)
    system = quantum_system(control, {"x": _x_of(8), "g": _STEPPED_G})
    loaded = pulse.load(
        _X_THEN_G,
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule=policy,
        values={"a": 0.1, "b": 0.2},
    )
    coupler = [row for row in _rows(loaded) if row[0] == "coupling"]
    assert coupler and all(start % 8 == 0 for _, _, start, _ in coupler)
    if policy in ("asap", "rcp") and not limit and not two:
        compiled = pulse.compile(
            _x_then_g_in_place, quantum_system=system, control_system=control, schedule=policy
        ).lower(*system.qudits)
        assert _rows(loaded) == _rows(compiled)


# ── The binding of qudits reached through coupling lines alone ──────────────

FL3 = f"""module attributes {{pulse.coupling_lines}} {{
  func.func @fl3(%amp: f64, %a: !pulse.qudit, %b: !pulse.qudit, %c: !pulse.qudit) {TIMED} {{
    %n = arith.constant 8 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform
    %cab = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> {CL}
    %cc = pulse.get_coupling_line %c : (!pulse.qudit) -> {CL}
    %1 = pulse.drive_baseband %cab, %w <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}>
        : {CL}, !pulse.waveform -> {CL}
    %2 = pulse.drive_baseband %cc, %w <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}>
        : {CL}, !pulse.waveform -> {CL}
    return
  }}
}}"""


def _chain(qudits: int, pairs: list, definitions: dict):
    lines = [CouplingLine(p) for p in pairs] + [CouplingLine(q) for q in range(qudits)]
    control = ControlSystem(
        controllers=[
            Controller(
                drive_lines=list(range(qudits)), readout_lines=list(range(qudits))
            ).with_coupling_lines(lines)
        ]
    )
    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    system = pulse.quantum_system(
        name=f"chain{qudits}",
        qudits={
            i: PhysicalQudit(i, 4.7e9 - 1e7 * i, 40.0, 20.0, anharmonicity_hz=-2e8, tuning=tuning)
            for i in range(qudits)
        },
        couplings=[Coupling(p, 4e6, control=exchange) for p in pairs],
        control_system=control,
    )
    return control, system.replace(mlir_definitions=definitions)


def _load_calling(control, system, name, handed, qudits):
    sets = []
    for each in handed:
        if each not in sets:
            sets.append(each)
    body = []
    for each in sets:
        names = ", ".join(f"%q{q}" for q in each)
        types = ", ".join("!pulse.qudit" for _ in each)
        tag = "_".join(map(str, each))
        body.append(f"    %C{tag} = pulse.get_coupling_line {names} : ({types}) -> {CL}")
    ins = ", ".join("%C" + "_".join(map(str, each)) for each in handed)
    outs = ", ".join(f"%o{j}" for j in range(len(handed)))
    types = ", ".join(CL for _ in handed)
    body.append(f"    {outs} = pulse.call @{name}(%amp, {ins}) : (f64, {types}) -> ({types})")
    args = ", ".join(f"%q{q}: !pulse.qudit" for q in range(qudits))
    text = (
        'module attributes {pulse.coupling_lines, pulse.param_names = ["amp"]} {\n'
        f"  func.func @main(%amp: f64, {args}) {{\n" + "\n".join(body) + "\n    return\n  }\n}"
    )
    return pulse.load(
        text,
        entry="main",
        qudits=list(system.qudits),
        control_system=control,
        schedule="asap",
        values={"amp": 0.1},
    )


@pytest.mark.parametrize(("pair", "single"), [((0, 1), 2), ((1, 2), 0)])
def test_a_definition_of_coupling_lines_alone_binds_three_qudits(pair, single):
    control, system = _chain(3, [(0, 1), (1, 2)], {"fl3": FL3})
    _load_calling(control, system, "fl3", [pair, (single,)], 3)


def test_the_refusal_of_a_binding_names_the_line_that_breaks_it():
    """fl3 handed the coupler of 0 and 1 and the tuning line of 0: 0 is a
    qudit of the coupler, so the line that breaks the binding is c's, and
    the refusal names it."""
    control, system = _chain(3, [(0, 1), (1, 2)], {"fl3": FL3})
    with pytest.raises(pulse.CompilationError) as raised:
        _load_calling(control, system, "fl3", [(0, 1), (0,)], 3)
    assert (
        "main calls @fl3 and hands it, in place of the coupling line of its qudits 2 "
        "(qudits ? of main here, ? where no other line of the call says which), "
        "the coupling line of qudits 0 of main"
    ) in str(raised.value)


def _pairs_then_one(k: int) -> str:
    """A definition of 2k + 1 qudits reached through coupling lines alone: k
    pairs, then the last qudit's own line."""
    qudits = ", ".join(f"%a{i}: !pulse.qudit" for i in range(2 * k)) + ", %z: !pulse.qudit"
    body = [
        "    %n = arith.constant 8 : i64",
        "    %zz = arith.constant 0.0 : f64",
        "    %w = pulse.square %n, %amp, %zz : i64, f64, f64 -> !pulse.waveform",
    ]
    fetches = [(f"%a{2 * i}", f"%a{2 * i + 1}") for i in range(k)] + [("%z",)]
    for j, each in enumerate(fetches):
        types = ", ".join("!pulse.qudit" for _ in each)
        body.append(f"    %c{j} = pulse.get_coupling_line {', '.join(each)} : ({types}) -> {CL}")
        body.append(
            f"    %b{j} = pulse.drive_baseband %c{j}, %w"
            " <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>"
            f" : {CL}, !pulse.waveform -> {CL}"
        )
    return (
        "module attributes {pulse.coupling_lines} {\n"
        f"  func.func @h(%amp: f64, {qudits}) {TIMED} {{\n"
        + "\n".join(body)
        + "\n    return\n  }\n}"
    )


@pytest.mark.parametrize("valid", [True, False])
def test_binding_many_qudits_through_coupling_lines_is_quick(valid):
    """17 qudits reached through coupling lines alone: a call that hands
    the last one the line of a qudit a pair has taken is refused at once,
    not after trying every way round of every pair."""
    import time

    k = 8
    pairs = [(2 * i, 2 * i + 1) for i in range(k)]
    control, system = _chain(2 * k + 1, pairs, {"h": _pairs_then_one(k)})
    handed = [*pairs, ((2 * k) if valid else 0,)]
    start = time.perf_counter()
    if valid:
        _load_calling(control, system, "h", handed, 2 * k + 1)
    else:
        with pytest.raises(
            pulse.CompilationError, match="in place of the coupling line of its qudits 16"
        ):
            _load_calling(control, system, "h", handed, 2 * k + 1)
    assert time.perf_counter() - start < 1.0


# ── Whether a module read as written holds a call ───────────────────────────


def test_a_comment_that_names_a_call_does_not_make_a_module_hold_one():
    """A shot with no call, as written: a new length is refused naming the
    value, whatever its comments say."""
    from tests.test_load_values import DRIVEN, WAITED, _at
    from tests.test_load_values import T as LINE

    shot = f"""// this shot holds no pulse.call
module attributes {{pulse.param_names = ["gap", "amp"]}} {{
  func.func @shot(%gap: f64, %amp: f64, %q: !pulse.qudit) {TIMED} {{
    %zero = arith.constant 0.0 : f64
    %n = arith.constant 16 : i64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({LINE})
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t{_at(0, 16)} : {DRIVEN} -> {LINE}
    %cycles = arith.fptosi %gap : f64 to i64
    %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
    %d2 = pulse.wait %d1, %length{_at(16, 8)} : {WAITED}
    %d3, %t3 = pulse.drive %d2, %w, %t1{_at(24, 16)} : {DRIVEN} -> {LINE}
    return
  }}
}}
"""
    system = quantum_system(control_system(), {"x": X})
    program = pulse.load(
        shot, entry="shot", qudits=[system.qudits[0]], values={"gap": 8.0, "amp": 0.1}
    )
    with pytest.raises(pulse.InvalidValueError, match="'gap' sets a length"):
        program.rebind({"gap": 24.0})
