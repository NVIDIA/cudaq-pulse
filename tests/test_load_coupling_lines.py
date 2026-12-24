# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``pulse.load`` of a function that holds a coupling line.

Each coupling line gets what compile gives a line it fetches: from the
control system the controller that drives it, its delay and its own
timestep, and for a line driven at its tone, the tone's frequency and its
following of the qudits' drive tones from the quantum system. The loaded
program is the kernel compiled on that control system: its schedule, fine
delays, lines, check, the starts of its pulses and tone changes, and its
simulation, with ``schedule=`` and as written, in place and with calls,
in kept loops and measured ifs, on lines with and without delays. What
compile refuses of a coupling line, ``load`` refuses in the same words.
"""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import CouplingLine, DriveLine
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
)
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

from tests.test_load_schedule import POLICIES, module_of, unscheduled


def _map_of(program, *args, **options):
    """The map of one run of *program* that the process readers of
    ``simulate``'s result read (``SimulationResult._process_map``)."""
    return pulse.simulate(program, *args, **options)._process_map()


def _two_photon(a, b):
    return a @ a @ b.conj().T


def _pump(amplitude):
    return 2.0e6 * amplitude


# The control systems: the delays (ns) of the coupling line of qudits 0 and
# 1 and of qudit 0's drive line, the coupling line's own timestep, and
# whether the coupling line is on a second controller.
MACHINES = {
    "undelayed": {},
    "coupling_line_delayed": {"coupling_ns": 1.5},
    "both_delayed": {"coupling_ns": 2.0, "drive_ns": 1.0},
    "own_timestep": {"coupling_ns": 4.0, "steps": 8},
    "two_controllers": {"coupling_ns": 1.0, "drive_ns": 0.5, "two": True},
}


def control_system(
    coupling_ns: float = 0.0, drive_ns: float = 0.0, steps: int | None = None, two: bool = False
) -> ControlSystem:
    own = {"cycles_per_timestep": steps} if steps else {}
    line = CouplingLine((0, 1), delay_ns=coupling_ns, **own)
    if two:
        first = Controller(
            drive_lines=[DriveLine(0, delay_ns=drive_ns)],
            readout_lines=[0],
            feedback_latency_cycles=30,
        )
        second = Controller(
            drive_lines=[1], readout_lines=[1], feedback_latency_cycles=30
        ).with_coupling_lines([line])
        return ControlSystem(controllers=[first, second], reference_clock_ghz=0.1)
    return ControlSystem(
        controllers=[
            Controller(
                drive_lines=[DriveLine(0, delay_ns=drive_ns), 1],
                readout_lines=[0, 1],
                feedback_latency_cycles=30,
            ).with_coupling_lines([line])
        ]
    )


def machines(name: str) -> tuple[ControlSystem, ControlSystem]:
    """The control system *name* and the same one without delays."""
    given = MACHINES[name]
    return control_system(**given), control_system(
        **{key: value for key, value in given.items() if key in ("steps", "two")}
    )


def quantum_system(machine: ControlSystem):
    """A storage and a buffer whose coupling a pump at its tone turns."""
    return pulse.quantum_system(
        name="pumped_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 8.0e9, 50.0, 30.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=_two_photon, control=_pump)],
        model=OscillatorModel(levels={0: 4, 1: 3}),
        control_system=machine,
    )


@pulse.kernel
def in_place(a, b):
    # A virtual Z the pump follows, a pump, a pulse at baseband and a pump
    # at a retuned tone.
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    drive(da, square(16, 0.5))
    sync(c, da)
    shift_phase(da.tone, 0.3)
    drive(c, square(16, 0.4), tone=c.tone)
    sync(c, da)
    drive(c, square(24, 0.2))
    shift_frequency(c.tone, 1.0e5)
    drive(c, square(16, 0.4), tone=c.tone)
    drive(da, square(16, 0.5))


@pulse.kernel
def measured_if(a, b):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    r = get_readout_line(a)
    drive(da, square(16, 0.5))
    drive(c, square(16, 0.4), tone=c.tone)
    sync(c, r, da)
    if readout(r, square(100, 0.05)):
        shift_frequency(c.tone, 1.0e5)
        drive(c, square(16, 0.1), tone=c.tone)
    drive(da, square(16, 0.5))


@pulse.kernel
def kept_loop(a, b):
    da = get_drive_line(a)
    c = get_coupling_line(a, b)
    t = c.tone
    for _ in range(3):
        drive(da, square(16, 0.5))
        sync(da, c)
        shift_phase(da.tone, 0.3)
        drive(c, square(40, 1.0), tone=t)
        sync(da, c)


KERNELS = {"in_place": in_place, "measured_if": measured_if, "kept_loop": kept_loop}


def compiled_on(kernel, machine: ControlSystem, policy: str):
    system = quantum_system(machine)
    return pulse.compile(
        kernel, quantum_system=system, control_system=machine, schedule=policy, unroll_threshold=0
    ).lower(*system.qudits)


def as_written(lowered) -> tuple[str, list]:
    """The module of *lowered* as a function of its qudits, scheduled as it
    is (``timed``), and the qudits in argument order."""
    text = lowered.mlir().replace("schedule_state<placed>", "schedule_state<timed>")
    text, indices = module_of(type("Lowered", (), {"mlir": lambda self: text})(), None)
    system = quantum_system(control_system())
    return text, [system.qudits[i] for i in indices]


def refused(call) -> tuple[str, str]:
    with pytest.raises(Exception) as raised:
        call()
    return type(raised.value).__name__, str(raised.value)


def seen(program) -> list:
    """What is compared: the schedule, the fine delays, the lines, the
    refusal of each export, the check, and the start of each timed
    operation in the module."""
    return [
        list(program.schedule),
        program.fine_delays,
        list(program.lines),
        refused(program.export_to_controller),
        refused(lambda: program.export_to_controller(version=2)),
        list(pulse.controller.check(program)),
        re.findall(r"(pulse\.\w+) [^\n]*start_cycles = (\d+)", program.mlir()),
    ]


def simulated(program) -> np.ndarray:
    psi = np.zeros(12, complex)
    psi[2] = 1.0
    return np.asarray(
        pulse.simulate(program, initial_state=np.outer(psi, psi.conj())).density_matrix
    )


def assert_same(loaded, compiled) -> None:
    assert "pulse.coupling_lines" in loaded.mlir()
    assert seen(loaded) == seen(compiled)
    assert np.abs(simulated(loaded) - simulated(compiled)).max() <= 1e-12


# The cases beside the pairs each catch a fault the pairs miss.
@pytest.mark.pairwise(
    keep=["measured_if-asap-undelayed", "kept_loop-asap-undelayed", "in_place-asap-both_delayed"]
)
@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kernel", KERNELS)
def test_a_function_scheduled_on_load_is_the_compiled_program(kernel, policy, machine):
    """Scheduled on load, a function that holds a coupling line is the kernel
    compiled on that control system: its coupling line on its controller,
    grid and delay, its pumps at the tone the quantum system gives the line,
    which follows each virtual Z of the storage's drive tone. Its loops and
    ifs are checked in test/Python/load_coupling_line_programs.py."""
    control, _ = machines(machine)
    compiled = compiled_on(KERNELS[kernel], control, policy)
    text, qudits = as_written(compiled)
    loaded = pulse.load(
        unscheduled(text), entry="main", qudits=qudits, control_system=control, schedule=policy
    )
    assert loaded.options.schedule == policy
    assert_same(loaded, compiled)


@pytest.mark.pairwise
@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("kernel", KERNELS)
def test_a_scheduled_function_is_given_its_coupling_lines_delays(kernel, policy, machine):
    """A function scheduled as written (``timed``), here the kernel compiled
    on the same control system without delays, loads on the delayed one as
    the kernel compiled there: a pulse on the coupling line starts the
    coupling line's delay later, a pulse on a drive line its drive line's,
    and the changes of each tone are placed again."""
    control, undelayed = machines(machine)
    text, qudits = as_written(compiled_on(KERNELS[kernel], undelayed, policy))
    loaded = pulse.load(text, entry="main", qudits=qudits, control_system=control)
    assert_same(loaded, compiled_on(KERNELS[kernel], control, policy))


GATE = """
  func.func private @x16(%d: !pulse.drive_line, %t: !pulse.tone)
      -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 16 : i64,
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d1, %t1 : !pulse.drive_line, !pulse.tone
  }
"""

_T = "!pulse.drive_line, !pulse.tone"


def with_calls(text: str, timed: bool) -> str:
    """*text* with each drive on a drive line (a 16-cycle pulse of 0.5) a
    call of a function that holds it, placed where the drive is when
    *timed*."""
    timing = r" (<\{[^}]*\}>)" if timed else ""
    placed = r" \3" if timed else ""
    text, found = re.subn(
        r"= pulse\.drive (%[\w#]+), %[\w#]+, (%[\w#]+)" + timing + " : "
        r"!pulse\.drive_line, !pulse\.waveform, !pulse\.tone -> !pulse\.drive_line, !pulse\.tone",
        r"= pulse.call @x16(\1, \2)" + placed + f" : ({_T}) -> ({_T})",
        text,
    )
    assert found >= 2
    return text.replace("  func.func @main(", GATE + "  func.func @main(", 1)


@pytest.mark.each_value
@pytest.mark.parametrize("machine", MACHINES)
@pytest.mark.parametrize("policy", POLICIES)
def test_calls_beside_a_coupling_line_are_written_out_and_delayed(policy, machine):
    """Placed calls of a gate on the storage's drive line, beside the pumps
    of its caller: written out, each pulse is delayed with its own line,
    and the program is the kernel compiled with the pulses in place."""
    control, undelayed = machines(machine)
    text, qudits = as_written(compiled_on(in_place, undelayed, policy))
    loaded = pulse.load(
        with_calls(text, timed=True), entry="main", qudits=qudits, control_system=control
    )
    assert_same(loaded, compiled_on(in_place, control, policy))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_handed_a_tone_the_pump_follows_is_refused_as_compile_refuses_it(policy):
    """A call kept to be placed by the schedule passes is handed the
    storage's drive tone, which the pump follows and the call's changes
    would not turn: refused in the words compile refuses such a call in."""
    control, _ = machines("coupling_line_delayed")
    text, qudits = as_written(compiled_on(in_place, control, policy))
    with pytest.raises(
        pulse.CompilationError,
        match=re.escape(
            "a pulse.call is handed the drive tone of a qudit the tone of a coupling line "
            "follows, which the call's changes would not turn: write the call's ops in the kernel"
        ),
    ):
        pulse.load(
            with_calls(unscheduled(text), timed=False),
            entry="main",
            qudits=qudits,
            control_system=control,
            schedule=policy,
        )


def test_the_tone_and_its_following_come_from_the_quantum_system():
    """The module's frequency of a coupling line's tone and its marks of
    the following are not read: the quantum system gives them, as it gives
    a drive line's tone its frequency. The text is checked in
    test/Python/load_coupling_line_programs.py."""
    control, _ = machines("undelayed")
    compiled = compiled_on(in_place, control, "asap")
    text, qudits = as_written(compiled)
    stated = text.replace("arith.constant 2.000000e+09 : f64", "arith.constant 3.0e+09 : f64")
    stated = stated.replace("array<i64: 0, 2, 1, -1>", "array<i64: 1, 1, 0, 1>")
    stated = stated.replace(" {pulse.followed}", "")
    assert stated.count("3.0e+09") == 1
    loaded = pulse.load(stated, entry="main", qudits=qudits, control_system=control)
    assert_same(loaded, compiled)


@pytest.mark.parametrize("schedule", (None, "asap"))
def test_a_coupling_line_the_control_system_lacks_is_refused_as_compile_refuses_it(schedule):
    control, _ = machines("undelayed")
    text, qudits = as_written(compiled_on(in_place, control, "asap"))
    lacking = ControlSystem(controllers=[Controller(drive_lines=[0, 1], readout_lines=[0, 1])])
    compiling = refused(lambda: compiled_on(in_place, lacking, "asap"))
    if schedule is not None:
        text = unscheduled(text)
    loading = refused(
        lambda: pulse.load(
            text, entry="main", qudits=qudits, control_system=lacking, schedule=schedule
        )
    )
    assert compiling[0] == loading[0] == "CompilationError"
    assert compiling[1].startswith(
        "get_coupling_line(): no coupling line of the control system acts on exactly qudits 0 and 1"
    )
    assert loading[1] == compiling[1]


@pytest.mark.parametrize("schedule", (None, "asap"))
def test_a_coupling_line_delay_off_its_timestep_is_refused_as_compile_refuses_it(schedule):
    control, undelayed = control_system(coupling_ns=3.0, steps=8), control_system(steps=8)
    compiling = refused(lambda: compiled_on(in_place, control, "asap"))
    text, qudits = as_written(compiled_on(in_place, undelayed, "asap"))
    if schedule is not None:
        text = unscheduled(text)
    loading = refused(
        lambda: pulse.load(
            text, entry="main", qudits=qudits, control_system=control, schedule=schedule
        )
    )
    assert compiling[0] == loading[0] == "InvalidValueError"
    assert "and the controller has no fine delay" in compiling[1]
    assert loading[1] == compiling[1]


@pulse.kernel
def absolute_phase(a, b):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    set_phase(da.tone, 0.3)
    drive(c, square(16, 0.4), tone=c.tone)


def test_a_change_the_pump_cannot_follow_is_refused_as_compile_refuses_it():
    control, _ = machines("undelayed")
    compiling = refused(lambda: compiled_on(absolute_phase, control, "asap"))
    text, qudits = as_written(compiled_on(in_place, control, "asap"))
    loading = refused(
        lambda: pulse.load(
            text.replace("pulse.shift_phase", "pulse.set_phase", 1),
            entry="main",
            qudits=qudits,
            control_system=control,
        )
    )
    assert compiling == loading
    assert compiling[1] == (
        "set_phase() on the drive tone of qudit 0, which the tone of the coupling line of "
        "qudits 0 and 1 follows; write it as shift_phase(tone, phase - current)"
    )


_AT_A_DRIVE_TONE = """
module attributes {pulse.coupling_lines} {
  func.func @main(%a: !pulse.qudit, %b: !pulse.qudit)
      attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.4 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c1, %t1 = pulse.drive %c, %w, %t <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
          !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
    return
  }
}
"""


def test_a_pulse_on_a_coupling_line_at_another_lines_tone_is_refused():
    """A coupling line plays at baseband or at its own tone, as compile
    lets a kernel play it: a pulse at a drive line's tone is refused."""
    control, _ = machines("undelayed")
    system = quantum_system(control)
    with pytest.raises(
        pulse.CompilationError,
        match=re.escape(
            "load: a pulse on the coupling line of qudits 0 and 1 is at the tone of a drive "
            "line; a coupling line plays at baseband"
        ),
    ):
        pulse.load(_AT_A_DRIVE_TONE, entry="main", qudits=system.qudits, control_system=control)


_IN_A_SCHEDULE_BLOCK = """
module attributes {pulse.coupling_lines} {
  func.func @main(%a: !pulse.qudit, %b: !pulse.qudit) {
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.4 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %w :
          !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %d1, %t1 = pulse.schedule_block asap (%d, %t) :
          (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone) {
    ^bb0(%x: !pulse.drive_line, %y: !pulse.tone):
      %x1, %y1 = pulse.drive %x, %w, %y :
            !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      pulse.yield %x1, %y1 : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
"""


def test_a_schedule_block_beside_a_coupling_line_is_refused_by_name():
    """The passes do not schedule a block of its own beside a coupling line
    yet, as compile refuses a kernel's own schedule beside one."""
    control, _ = machines("undelayed")
    system = quantum_system(control)
    with pytest.raises(
        pulse.UnsupportedError,
        match=re.escape(
            "a program that holds a coupling line cannot hold a schedule block "
            "(pulse.schedule_block) yet"
        ),
    ):
        pulse.load(
            _IN_A_SCHEDULE_BLOCK,
            entry="main",
            qudits=system.qudits,
            control_system=control,
            schedule="asap",
        )


@pytest.mark.parametrize(("kernel", "turned"), (("in_place", 0.3), ("measured_if", 0.0)))
def test_the_map_of_a_program_that_holds_a_coupling_line_is_its_simulation(kernel, turned):
    """The map a result's process readers read, of a program that holds a coupling line, loaded or
    compiled: the simulation of each state, seen from the tone of the drive
    line of each qudit as it ends (qudit 0's turned by its virtual Z); the
    pump's tone is no qudit's reference."""
    control, _ = machines("coupling_line_delayed")
    compiled = compiled_on(KERNELS[kernel], control, "asap")
    text, qudits = as_written(compiled)
    loaded = pulse.load(
        unscheduled(text), entry="main", qudits=qudits, control_system=control, schedule="asap"
    )
    levels = {0: 3, 1: 2}
    mapped = _map_of(loaded, levels=levels)
    assert (
        np.abs(mapped.superoperator - _map_of(compiled, levels=levels).superoperator).max() <= 1e-12
    )
    rng = np.random.default_rng(7)
    psi = rng.normal(size=6) + 1j * rng.normal(size=6)
    psi /= np.linalg.norm(psi)
    rho = np.asarray(pulse.simulate(loaded, initial_state=psi, levels=levels).density_matrix)
    # Qudit 0 is the faster index of the state.
    seen_from = np.diag(np.exp(1j * turned * (np.arange(6) % 3)))
    assert (
        np.abs(mapped(np.outer(psi, psi.conj())) - seen_from @ rho @ seen_from.conj().T).max()
        <= 1e-9
    )


def test_the_map_of_a_program_that_holds_a_coupling_line_evolves_its_states_together(
    monkeypatch,
):
    """The coupling line's backend (runtime/_coupled.py) evolves the 36
    states of the map as one batch, and the map is as one at a time."""
    from cudaq_pulse.runtime import simulate as simulate_module

    control, _ = machines("coupling_line_delayed")
    compiled = compiled_on(KERNELS["in_place"], control, "asap")
    levels = {0: 3, 1: 2}
    batched = simulate_module._batched
    backends: list[tuple[int, object]] = []

    def counted(batch, *args, **kwargs):
        backends.append((len(batch.states), kwargs["cpu_backend"]))
        return batched(batch, *args, **kwargs)

    def refused(*_, **__):
        raise simulate_module._UnbatchedError

    with monkeypatch.context() as m:
        m.setattr(simulate_module, "_batched", counted)
        together = _map_of(compiled, levels=levels)
    # The lowering every other program takes refuses it first, before its
    # backend evolves anything; the coupling line's backend then runs it.
    assert {size for size, _ in backends} == {36}
    assert backends[-1][1] is not simulate_module._CpuBackend
    with monkeypatch.context() as m:
        m.setattr(simulate_module, "_batched", refused)
        alone = _map_of(compiled, levels=levels)
    assert np.abs(together.superoperator - alone.superoperator).max() <= 1e-12


def test_a_tuning_pulse_at_baseband_loads_and_maps_as_compiled():
    """A pulse at baseband on the coupling line of one tunable qudit, the
    line delayed: loaded as written, its schedule, simulation and map are
    the compiled kernel's."""
    from tests.test_coupling_lines_control_system import _system, flux

    line = CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0, delay_ns=2.0)
    box = Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines([line])
    undelayed = Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)]
    )
    system = _system(box)
    compiled = pulse.compile(flux, quantum_system=system).lower(*system.qudits)
    other = _system(undelayed)
    written = pulse.compile(flux, quantum_system=other).lower(*other.qudits)
    text, indices = module_of(written, None)
    loaded = pulse.load(
        text,
        entry="main",
        qudits=[system.qudits[i] for i in indices],
        control_system=system.control_system,
    )
    assert [(e.line, e.start_cycles) for e in loaded.schedule] == [(0, 2), (1, 20)]
    assert list(loaded.schedule) == list(compiled.schedule)
    assert list(loaded.lines) == list(compiled.lines)
    rho = [np.asarray(pulse.simulate(p, levels=2).density_matrix) for p in (loaded, compiled)]
    assert np.abs(rho[0] - rho[1]).max() <= 1e-12
    maps = [_map_of(p, levels=2).superoperator for p in (loaded, compiled)]
    assert np.abs(maps[0] - maps[1]).max() <= 1e-12


_SELECTED = """
module attributes {pulse.coupling_lines} {
  func.func @main(%a: !pulse.qudit, %b: !pulse.qudit) {
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %r, %rt = pulse.get_readout_line %a : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq :
          !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %x = arith.constant 0.1 : f64
    %y = arith.constant 0.2 : f64
    %s = arith.select %bit, %x, %y : f64
    %k = arith.constant 40 : i64
    %v = pulse.square %k, %s, %zero : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %v :
          !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    return
  }
}
"""


def test_a_value_a_measurement_selects_beside_a_coupling_line_is_refused_as_compile_refuses_it():
    control, _ = machines("undelayed")
    system = quantum_system(control)
    with pytest.raises(
        pulse.UnsupportedError,
        match=re.escape(
            "a program that holds a coupling line cannot hold a value a measurement selects "
            "while the program runs yet"
        ),
    ):
        pulse.load(
            _SELECTED, entry="main", qudits=system.qudits, control_system=control, schedule="asap"
        )


_SELECTED_BY_A_VALUE = """
module attributes {pulse.coupling_lines, pulse.param_names = ["x"]} {
  func.func @main(%x: f64, %a: !pulse.qudit, %b: !pulse.qudit) {
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %half = arith.constant 0.5 : f64
    %bit = arith.cmpf ogt, %x, %half : f64
    %p = arith.constant 0.1 : f64
    %q = arith.constant 0.2 : f64
    %s = arith.select %bit, %p, %q : f64
    %zero = arith.constant 0.0 : f64
    %k = arith.constant 40 : i64
    %v = pulse.square %k, %s, %zero : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %v :
          !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    return
  }
}
"""


def test_a_value_a_value_argument_selects_beside_a_coupling_line_is_refused_by_name():
    """A select whose condition comes from a value argument, not from a
    measurement (compile puts such a value in, and leaves no select), is
    refused beside a coupling line in its own words."""
    control, _ = machines("undelayed")
    system = quantum_system(control)
    with pytest.raises(
        pulse.UnsupportedError,
        match=re.escape(
            "a program that holds a coupling line cannot hold a value selected while the "
            "program runs (an arith.select whose condition is not a constant) yet"
        ),
    ):
        pulse.load(
            _SELECTED_BY_A_VALUE,
            entry="main",
            qudits=system.qudits,
            control_system=control,
            schedule="asap",
            values={"x": 0.7},
        )


@pulse.kernel
def each(a, b, c):
    for q in (a, b, c):
        drive(get_drive_line(q), square(16, 0.1))


@pulse.kernel
def by_all(a, b, c):
    drive(get_drive_line(a, b, c), square(16, 0.1))


@pulse.kernel
def ge_and_ef(a):
    drive(get_drive_line(a, line="ge"), square(16, 0.1))
    drive(get_drive_line(a, line="ef"), square(16, 0.1))


@pulse.kernel
def two_beams(a, b, c):
    drive(get_drive_line(line="raman"), square(16, 0.1))
    drive(get_drive_line(line="blue"), square(16, 0.1))


@pulse.kernel
def beam_and_own(a, b, c):
    drive(get_drive_line(line="raman"), square(16, 0.1))
    drive(get_drive_line(a, line="ge"), square(16, 0.1))
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def beam_on_two(a, b, c):
    drive(get_drive_line(b, c), square(16, 0.1))
    drive(get_drive_line(a), square(16, 0.1))


_RAMAN = DriveLine([0, 1, 2], broadcast=True, name="raman", frequency_hz=5.1e9)

# Each kind of drive line: the kernel, the lines and the qudits of the system.
LINE_KINDS = {
    "dedicated": (each, (0, 1, 2), (0, 1, 2)),
    "broadcast_at_a_stated_frequency": (
        by_all,
        (DriveLine([0, 1, 2], broadcast=True, frequency_hz=5.1e9),),
        (0, 1, 2),
    ),
    "named_with_a_transition": (
        ge_and_ef,
        (DriveLine(0, name="ge"), DriveLine(0, name="ef", transition=(1, 2))),
        (0,),
    ),
    "two_named_broadcast_lines_on_one_set_of_qudits": (
        two_beams,
        (_RAMAN, DriveLine([0, 1, 2], broadcast=True, name="blue", frequency_hz=4.7e9)),
        (0, 1, 2),
    ),
    "named_broadcast_beside_own_lines": (
        beam_and_own,
        (_RAMAN, DriveLine(0, name="ge"), DriveLine(1), DriveLine(2)),
        (0, 1, 2),
    ),
    "broadcast_beside_an_own_line": (
        beam_on_two,
        (0, DriveLine([1, 2], broadcast=True, frequency_hz=4.9e9)),
        (0, 1, 2),
    ),
}


@pytest.mark.parametrize("kind", LINE_KINDS)
def test_the_drive_lines_a_map_reads_without_the_export_are_the_exports(kind):
    """On a program the export takes, the drive lines the process readers read
    from the program for one that holds a coupling line are the export's:
    each line's qudit, the qudits it reaches and its tone's frequency, the
    one the line states (a broadcast line's, a transition's) found by the
    line itself, not by its qudit."""
    from cudaq_pulse.runtime._map import _drive_lines

    kernel, lines, layout = LINE_KINDS[kind]
    control = ControlSystem(
        controllers=[Controller(drive_lines=list(lines), readout_lines=list(layout))]
    )
    system = pulse.quantum_system("transmon_surface17", layout=list(layout), control_system=control)
    lowered = pulse.compile(kernel, quantum_system=system).lower(*system.qudits)
    exported = {
        row["line"]: (
            row["qudit"],
            tuple(row.get("qudits") or (row["qudit"],)),
            float(row["native_frequency_hz"]),
        )
        for row in lowered.export_to_controller()["lines"]
        if row.get("role") == "drive"
    }
    assert _drive_lines(lowered) == exported


@pulse.kernel
def drive_tuned(a, b):
    drive(get_coupling_line(a), square(37, 0.0))
    drive(get_drive_line(a), square(40, 0.1))


@pulse.kernel
def drive_alone(a, b):
    drive(get_drive_line(a), square(40, 0.1))


@pulse.kernel
def beams_tuned(a, b):
    drive(get_coupling_line(a), square(37, 0.0))
    drive(get_drive_line(line="raman"), square(40, 0.1))
    drive(get_drive_line(line="blue"), square(40, 0.1))


@pulse.kernel
def beams_alone(a, b):
    drive(get_drive_line(line="raman"), square(40, 0.1))
    drive(get_drive_line(line="blue"), square(40, 0.1))


@pulse.kernel
def ef_tuned(a, b):
    drive(get_coupling_line(a), square(37, 0.0))
    drive(get_drive_line(a, line="ef"), square(40, 0.1))


@pulse.kernel
def ef_alone(a, b):
    drive(get_drive_line(a, line="ef"), square(40, 0.1))


# The drive lines of a tunable pair, and a kernel with a pulse of no
# amplitude on qudit 0's tuning line and the same kernel without it.
MAPPED = {
    "broadcast_at_5.0537_GHz": (
        [DriveLine([0, 1], broadcast=True, frequency_hz=5.0537e9)],
        drive_tuned,
        drive_alone,
    ),
    "broadcast_at_5.1_GHz": (
        [DriveLine([0, 1], broadcast=True, frequency_hz=5.1e9)],
        drive_tuned,
        drive_alone,
    ),
    "two_named_broadcast_lines": (
        [
            DriveLine([0, 1], broadcast=True, name="raman", frequency_hz=5.0537e9),
            DriveLine([0, 1], broadcast=True, name="blue", frequency_hz=5.0213e9),
        ],
        beams_tuned,
        beams_alone,
    ),
    "a_transition_line": (
        [DriveLine(0, name="ge"), DriveLine(0, name="ef", transition=(1, 2)), 1],
        ef_tuned,
        ef_alone,
    ),
}


@pytest.mark.parametrize("kind", MAPPED)
def test_a_map_beside_a_coupling_line_is_seen_from_each_lines_own_tone(kind):
    """A pulse of no amplitude on a tuning line changes nothing: the map of
    the drives is the same beside it, seen from the tone each drive line
    states (a broadcast line's, a transition's)."""
    from tests.test_coupling_lines_control_system import _system

    lines, tuned, alone = MAPPED[kind]
    box = Controller(drive_lines=lines, readout_lines=[0, 1]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)]
    )
    system = _system(box)
    maps = [
        _map_of(
            pulse.compile(kernel, quantum_system=system).lower(*system.qudits), levels=3
        ).superoperator
        for kernel in (tuned, alone)
    ]
    assert np.abs(maps[0] - maps[1]).max() <= 1e-9


_MEASURED = """module attributes {pulse.coupling_lines, pulse.param_names = ["pv"]} {
CALLEE  func.func @main(%a: !pulse.qudit, %b: !pulse.qudit, %pv: f64) {
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %r, %rt = pulse.get_readout_line %a : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %x = arith.constant 0.1 : f64
    %y = arith.constant 0.2 : f64
    %k = arith.constant 40 : i64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq :
          !pulse.readout_line, !pulse.waveform, !pulse.tone
          -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %bit = pulse.is_set %m : !pulse.measurement -> i1
BODY    %v = pulse.square %k, %s, %zero : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %v :
          !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    return
  }
}
"""

_PICK = """  func.func private @pick(%d: !pulse.drive_line, %t: !pulse.tone, %m: !pulse.measurement)
      -> (!pulse.drive_line, !pulse.tone) {
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %x = arith.constant 0.1 : f64
    %y = arith.constant 0.2 : f64
    %s = arith.select %bit, %x, %y : f64
    %k = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %k, %s, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d1, %t1 : !pulse.drive_line, !pulse.tone
  }
"""

# Where the measured bit reaches the select from: each the program's body
# after the bit, ending in %s, the amplitude of the coupling line's pulse.
_MEASURED_PATHS = {
    "directly": ("", "    %s = arith.select %bit, %x, %y : f64\n"),
    "an_if_result": (
        "",
        """    %t = arith.constant true
    %sel = scf.if %t -> (i1) {
      scf.yield %bit : i1
    } else {
      scf.yield %bit : i1
    }
    %s = arith.select %sel, %x, %y : f64
""",
    ),
    "a_loops_carried_value": (
        "",
        """    %lo = arith.constant 0 : index
    %hi = arith.constant 2 : index
    %one = arith.constant 1 : index
    %false = arith.constant false
    %acc:2 = scf.for %i = %lo to %hi step %one iter_args(%cur = %bit, %val = %y)
        -> (i1, f64) {
      %inner = arith.select %cur, %x, %val : f64
      scf.yield %false, %inner : i1, f64
    }
    %s = arith.addf %acc#1, %zero : f64
""",
    ),
    "a_call": (
        _PICK,
        """    %d, %dt = pulse.get_drive_line %a :
          (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %dt1 = pulse.call @pick(%d, %dt, %m) :
          (!pulse.drive_line, !pulse.tone, !pulse.measurement) -> (!pulse.drive_line, !pulse.tone)
    %s = arith.addf %x, %zero : f64
""",
    ),
}


# A select between a measured value and another, on a condition a value
# argument gives: no measurement selects there.
_ON_A_VALUE_ARGUMENT = """    %half = arith.constant 0.5 : f64
    %cond = arith.cmpf ogt, %pv, %half : f64
    %f = arith.uitofp %bit : i1 to f64
    %s = arith.select %cond, %f, %y : f64
"""

_MEASUREMENT_WORDS = (
    "a program that holds a coupling line cannot hold a value a measurement selects while "
    "the program runs yet"
)
_OWN_WORDS = (
    "a program that holds a coupling line cannot hold a value selected while the program "
    "runs (an arith.select whose condition is not a constant) yet"
)


@pytest.mark.parametrize(
    "path", [*_MEASURED_PATHS, "a_measured_value_on_a_value_arguments_condition"]
)
def test_a_select_beside_a_coupling_line_is_refused_in_the_words_of_its_condition(path):
    """A select whose condition a measurement gives, directly or through an
    if's result, a loop's carried value or the argument of a function a call
    runs, is refused in the words compile refuses it in. One whose condition
    a value argument gives is refused by name, though a value it selects
    between is measured: only the condition selects."""
    callee, body = _MEASURED_PATHS.get(path, ("", _ON_A_VALUE_ARGUMENT))
    words = _MEASUREMENT_WORDS if path in _MEASURED_PATHS else _OWN_WORDS
    control, _ = machines("undelayed")
    system = quantum_system(control)
    with pytest.raises(pulse.UnsupportedError, match=re.escape(words)):
        pulse.load(
            _MEASURED.replace("CALLEE", callee).replace("BODY", body),
            entry="main",
            qudits=system.qudits,
            control_system=control,
            schedule="asap",
            values={"pv": 0.7},
        )


# ── Named values beside a coupling line, on a controller with limits ────────

_DT = "!pulse.drive_line, !pulse.tone"
_TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"

# A gate that turns its qudit's drive tone by one value it is called with,
# then drives it at the other.
_TURN = f"""module {{
  func.func @turn(%phi: f64, %amp: f64, %q: !pulse.qudit) {_TIMED} {{
    %n = arith.constant 8 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_DT})
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %t1 = pulse.shift_phase %t, %phi <{{duration_cycles = 0 : i64, start_cycles = 0 : i64}}> :
          !pulse.tone, f64 -> !pulse.tone
    %d1, %t2 = pulse.drive %d, %w, %t1 <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> {_DT}
    return
  }}
}}"""


def _turned(named: bool) -> str:
    """A pulse on the coupling line of qudits 0 and 1 of amplitude ``amp``,
    then a call of ``turn`` by ``phi`` at ``amp`` on qudit 0: both named
    values of the function when *named*, else constants (0.25 and 0.3)."""
    names = '["phi", "amp"]' if named else "[]"
    args = "%phi: f64, %amp: f64, " if named else ""
    constants = (
        ""
        if named
        else "    %phi = arith.constant 0.25 : f64\n    %amp = arith.constant 0.3 : f64\n"
    )
    return f"""module attributes {{pulse.coupling_lines, pulse.param_names = {names}}} {{
  func.func @main({args}%a: !pulse.qudit, %b: !pulse.qudit) {_TIMED} {{
{constants}    %n = arith.constant 8 : i64
    %zero = arith.constant 0.0 : f64
    %c = pulse.get_coupling_line %a, %b : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
    %s = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %c1 = pulse.drive_baseband %c, %s <{{duration_cycles = 8 : i64, start_cycles = 0 : i64}}> :
          !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> ({_DT})
    %d1, %t1 = pulse.call @turn(%phi, %amp, %d, %t)
          <{{duration_cycles = 8 : i64, start_cycles = 8 : i64}}> : (f64, f64, {_DT}) -> ({_DT})
    return
  }}
}}"""


# A controller that states no limit a value can exceed, and two that do:
# one that cannot turn a tone by a value computed while the program runs,
# and one that bounds a drive's amplitude.
_LIMITS = {
    "no_limits": {},
    "supports": {"supports": ["play", "readout", "wait", "sync", "branch", "loop"]},
    "max_amplitude": {"max_amplitude": 1.0},
}


def _tuned_pair(max_volts: float | None = None, **limits):
    """Two flux-tuned transmons whose coupling line (of *max_volts*, at one
    volt per unit amplitude) tunes their exchange, on one controller with
    *limits*, and ``turn`` as a definition."""
    from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

    tuning = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
    exchange = ExchangeControl(
        unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
    )
    controller = Controller(
        drive_lines=[0, 1], readout_lines=[0, 1], feedback_latency_cycles=30, **limits
    ).with_coupling_lines([CouplingLine((0, 1), amplitude_per_volt=1.0, max_volts=max_volts)])
    return pulse.quantum_system(
        name="tuned_pair",
        qudits={
            i: PhysicalQudit(i, f, 40.0, 20.0, anharmonicity_hz=-2e8, tuning=tuning)
            for i, f in ((0, 4.6e9), (1, 4.4e9))
        },
        couplings=[Coupling((0, 1), 4.0e6, control=exchange)],
        control_system=ControlSystem(controllers=[controller]),
    ).replace(mlir_definitions={"turn": _TURN})


def _shown(program) -> list:
    """The schedule, the check and the simulation of *program*."""
    return [
        [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in program.schedule],
        list(pulse.controller.check(program)),
        np.asarray(pulse.simulate(program, levels=2).density_matrix).round(12).tolist(),
    ]


@pytest.mark.parametrize("limits", _LIMITS)
def test_a_call_that_turns_a_tone_by_a_named_value_beside_a_coupling_line_loads(limits):
    """A function that holds a coupling line and calls a gate that turns a
    tone by a named value loads with its values on a controller that states
    limits as on one that states none, and is the function with the values
    written in as constants (once the export refused such a program, on a
    controller with ``supports`` or ``max_amplitude``)."""
    system = _tuned_pair(**_LIMITS[limits])
    named = pulse.load(
        _turned(True), entry="main", qudits=system.qudits, values={"phi": 0.25, "amp": 0.3}
    )
    constant = pulse.load(_turned(False), entry="main", qudits=system.qudits)
    assert named.generic.parameters == ("phi", "amp")
    assert _shown(named) == _shown(constant)
    plain = pulse.load(
        _turned(True),
        entry="main",
        qudits=_tuned_pair().qudits,
        values={"phi": 0.25, "amp": 0.3},
    )
    assert _shown(named) == _shown(plain)
    # Another value is checked and taken as a loaded one is.
    assert _shown(named.rebind({"phi": 0.5})) == _shown(
        pulse.load(
            _turned(True), entry="main", qudits=system.qudits, values={"phi": 0.5, "amp": 0.3}
        )
    )


@pulse.kernel
def _turned_kernel(a, b, phi: float, amp: float):
    c = get_coupling_line(a, b)
    da = get_drive_line(a)
    drive(c, square(8, amp))
    sync(c, da)
    shift_phase(da.tone, phi)
    drive(da, square(8, amp))


@pytest.mark.parametrize("limits", _LIMITS)
def test_a_named_value_beside_a_coupling_line_loads_as_the_kernel_compiles(limits):
    """Loaded with its values, the function is the kernel compiled with the
    same float arguments on the same controller, and rebinds as it does."""
    system = _tuned_pair(**_LIMITS[limits])
    compiled = pulse.compile(_turned_kernel, quantum_system=system)
    call = compiled.lower(*system.qudits, 0.25, 0.3)
    loaded = pulse.load(
        _turned(True), entry="main", qudits=system.qudits, values={"phi": 0.25, "amp": 0.3}
    )
    assert _shown(loaded) == _shown(call)
    assert _shown(loaded.rebind({"amp": 0.2})) == _shown(call.rebind({"amp": 0.2}))


def test_a_named_value_past_a_limit_beside_a_coupling_line_is_refused_as_compile_refuses_it():
    """The limits still hold for each call's values: a pulse on the
    coupling line past its ``max_volts`` is refused on load and on a
    rebind, in the words compile refuses it in."""
    system = _tuned_pair(max_volts=0.35, max_amplitude=1.0)
    compiled = pulse.compile(_turned_kernel, quantum_system=system)
    words = refused(lambda: compiled.lower(*system.qudits, 0.25, 0.38))
    assert words[0] == "ControllerLimitError"
    assert "0.38 V" in words[1]
    assert (
        refused(
            lambda: pulse.load(
                _turned(True), entry="main", qudits=system.qudits, values={"phi": 0.25, "amp": 0.38}
            )
        )
        == words
    )
    loaded = pulse.load(
        _turned(True), entry="main", qudits=system.qudits, values={"phi": 0.25, "amp": 0.3}
    )
    assert _shown(loaded) == _shown(compiled.lower(*system.qudits, 0.25, 0.3))
    assert refused(lambda: loaded.rebind({"amp": 0.38})) == words
