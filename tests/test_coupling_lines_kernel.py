# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coupling lines in a kernel: ``get_coupling_line``, ``drive`` with no
tone, what they trace to, how they schedule, and what refuses them."""

from __future__ import annotations

import pickle
import re
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import CouplingLine
from cudaq_pulse.ops import (
    drag,
    drive,
    gaussian,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
    wf_neg,
    wf_scale,
    wf_sub,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
_EXCHANGE = ExchangeControl(
    unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
)


def _system(control_system=None, tuned=(0, 1, 2)):
    """Four qudits, *tuned* with a tuning: 0-1 has its own control, 1-2 is
    coupled through charge, made through its qudits, 2-3 is always on."""
    return pulse.quantum_system(
        name="tuned",
        qudits={
            i: PhysicalQudit(
                i,
                5.0e9 + 1.0e8 * i,
                50.0,
                30.0,
                anharmonicity_hz=-3.0e8,
                tuning=_TUNING if i in tuned else None,
            )
            for i in range(4)
        },
        couplings=[
            Coupling((0, 1), 4.0e6, control=_EXCHANGE),
            Coupling((1, 2), 4.0e6, charge_coupling_hz=3e6),
            Coupling((2, 3), 1.0e6),
        ],
        control_system=control_system,
    )


QS = _system()
A, D, E = QS.qudits[0], QS.qudits[1], QS.qudits[2]
POLICIES = ("asap", "alap", "rcp", "alap_rcp")


def _events(lowered):
    return [(e.kind, e.line, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule]


@pulse.kernel
def detune(a, d, amplitude: float):
    ca = get_coupling_line(a)
    pair = get_coupling_line(d, a)
    da = get_drive_line(a)
    drive(ca, square(60 * pulse.ns, amplitude))
    drive(da, gaussian(40, 0.2, 10.0))
    wait(pair, 20 * pulse.ns)
    sync(ca, pair, da)
    drive(pair, square(40, -0.1))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_coupling_line_schedules_as_a_line(policy):
    lowered = pulse.compile(detune, quantum_system=QS, schedule=policy).lower(A, D, 0.31)
    events = _events(lowered)
    # Lines in allocation order: 0 the line of a, 1 the pair's, 2 a's drive
    # line. An event on a coupling line names the lowest of its qudits.
    late = policy.startswith("alap")
    assert events == [
        ("drive", 0, 0, 0, 120),
        ("drive", 2, 0, 80 if late else 0, 40),
        ("wait", 1, 0, 80 if late else 0, 40),
        ("drive", 1, 0, 120, 40),
    ]
    assert lowered.duration == 80 * pulse.ns
    assert lowered.qudits == (0, 1)


def test_the_line_is_fetched_once_whatever_the_order_of_its_qudits():
    @pulse.kernel
    def helper(a, d):
        drive(get_coupling_line(d, a), square(20, 0.1))

    @pulse.kernel
    def twice(a, d):
        pair = get_coupling_line(a, d)
        drive(pair, square(20, 0.1))
        helper(a, d)
        again = get_coupling_line(d, a)
        drive(again, square(20, 0.1))
        drive(pair, square(20, 0.1))

    lowered = twice.lower(A, D)
    assert _events(lowered) == [("drive", 0, 0, 20 * k, 20) for k in range(4)]


def test_a_coupling_line_is_driven_beside_its_qudits_other_lines():
    @pulse.kernel
    def beside(a):
        c, d, r = get_coupling_line(a), get_drive_line(a), get_readout_line(a)
        drive(c, square(100, 0.2))
        drive(d, gaussian(40, 0.2, 10.0))
        readout(r, square(60, 0.05))

    assert _events(pulse.compile(beside, quantum_system=QS, schedule="asap").lower(A)) == [
        ("drive", 0, 0, 0, 100),
        ("drive", 1, 0, 0, 40),
        ("readout", 2, 0, 0, 60),
    ]


def test_a_measurement_conditioned_pulse_on_a_coupling_line():
    @pulse.kernel
    def conditioned(a):
        c, r = get_coupling_line(a), get_readout_line(a)
        if readout(r, square(40, 0.05)):
            drive(c, square(20, 0.2))
        drive(c, square(20, -0.2))

    lowered = conditioned.lower(A)
    starts = [e.start_cycles for e in lowered.schedule if e.line == 0]
    # The arm's pulse after the measurement, the next one after the arm.
    assert starts[0] >= 40 and starts[1] == starts[0] + 20


@pytest.mark.parametrize("policy", POLICIES)
def test_a_rolled_loop_carries_a_coupling_line(policy):
    @pulse.kernel
    def train(a, d):
        ca, pair, da = get_coupling_line(a), get_coupling_line(a, d), get_drive_line(d)
        for _ in range(12):
            drive(ca, square(8, 0.05))
            wait(ca, 4)
            drive(da, gaussian(16, 0.1, 4.0))
            sync(ca, pair, da)
            drive(pair, square(6, -0.1))

    rolled = pulse.compile(train, quantum_system=QS, schedule=policy, unroll_threshold=0)
    unrolled = pulse.compile(train, quantum_system=QS, schedule=policy, unroll_threshold=10**6)
    assert _events(rolled.lower(A, D)) == _events(unrolled.lower(A, D))
    assert len(_events(rolled.lower(A, D))) == 12 * 4


def test_a_line_first_fetched_in_a_loop_body_unrolls_the_loop():
    @pulse.kernel
    def lazy(a):
        for _ in range(4):
            drive(get_coupling_line(a), square(8, 0.05))

    lowered = pulse.compile(lazy, quantum_system=QS, unroll_threshold=0).lower(A)
    assert _events(lowered) == [("drive", 0, 0, 8 * k, 8) for k in range(4)]


def _raises(kernel, *args, error=pulse.CompilationError):
    with pytest.raises(error) as raised:
        kernel.lower(*args)
    return str(raised.value)


def test_get_coupling_line_names_what_is_wrong():
    @pulse.kernel
    def none(a):
        get_coupling_line()

    @pulse.kernel
    def twice(a):
        get_coupling_line(a, a)

    @pulse.kernel
    def number(a):
        get_coupling_line(a, 3)

    @pulse.kernel
    def a_line(a):
        get_coupling_line(get_drive_line(a))

    assert "takes the qudits the line reaches" in _raises(none, A) and "got none" in _raises(
        none, A
    )
    assert "got the same qudit twice" in _raises(twice, A)
    assert "argument 2 must be a qudit, got int 3" in _raises(number, A)
    assert "argument 1 must be a qudit, got a drive line" in _raises(a_line, A)


def test_a_tuning_line_has_no_tone_and_takes_no_other_tone():
    @pulse.kernel
    def toned(a):
        drive(get_coupling_line(a), square(20, 0.1), tone=get_drive_line(a).tone)

    @pulse.kernel
    def tone_read(a):
        shift_phase(get_coupling_line(a).tone, 0.1)

    @pulse.kernel
    def tones_read(a):
        return get_coupling_line(a).tones[(1, 2)]

    @pulse.kernel
    def shifted(a):
        shift_phase(get_coupling_line(a), 0.1)

    @pulse.kernel
    def read(a):
        readout(get_coupling_line(a), square(20, 0.1))

    @pulse.kernel
    def calibrated(a):
        c = get_coupling_line(a)
        drive(c, c.get_calibration(pulse.gates.CZ))

    @pulse.kernel
    def not_a_waveform(a):
        drive(get_coupling_line(a), 0.3)

    assert "or at the line's own tone: a coupling line takes no other tone" in _raises(toned, A)
    assert "a coupling line of one qudit (its tuning) has no tone" in _raises(tone_read, A)
    assert "a coupling line of one qudit (its tuning) has no tone" in _raises(tones_read, A)
    assert "shift_phase(): argument 1 must be a tone, got a coupling line" in _raises(shifted, A)
    assert "readout() takes a readout line, got a coupling line" in _raises(read, A)
    assert "the calibrated gates of a coupling line are not available yet" in _raises(calibrated, A)
    assert "argument 2 must be a waveform, got float 0.3" in _raises(not_a_waveform, A)


def test_a_coupling_line_takes_a_real_waveform():
    @pulse.kernel
    def complex_square(a):
        drive(get_coupling_line(a), square(20, 0.1 + 0.2j))

    @pulse.kernel
    def dragged(a):
        drive(get_coupling_line(a), drag(20, 0.1, 5.0, 0.5))

    @pulse.kernel
    def real(a):
        c = get_coupling_line(a)
        drive(c, square(20, -0.1))
        drive(c, gaussian(20, 0.1, 5.0))
        drive(c, drag(20, 0.1, 5.0, 0.0))

    @pulse.kernel
    def combined(a):
        mixed = wf_sub(gaussian(20, 0.1, 5.0), drag(20, 0.1, 5.0, 0.5))
        drive(get_coupling_line(a), wf_scale(mixed, 0.5))

    @pulse.kernel
    def in_a_loop(a):
        c = get_coupling_line(a)
        for _ in range(3):
            drive(c, square(20, 0.1))
            drive(c, wf_neg(square(20, 0.2j)))

    # Known while the kernel is traced: refused there, at the kernel's line.
    for kernel, made_from in (
        (complex_square, "square() with the amplitude's imaginary part 0.2"),
        (dragged, "drag() with beta 0.5"),
        (combined, "drag() with beta 0.5"),
        (in_a_loop, "square() with the amplitude's imaginary part 0.2"),
    ):
        message = _raises(kernel, A)
        assert "drive() on a coupling line plays a real waveform" in message
        assert f"this one is made from {made_from}" in message
    assert len(real.lower(A).schedule) == 3

    @pulse.kernel
    def retraced(a, count: int):
        c = get_coupling_line(a)
        for i in range(count):
            # A body that differs by iteration is undone and traced again.
            drive(c, square(20 + 4 * i, 0.1))
        drive(c, square(20, 0.1))
        drive(c, wf_neg(square(20, 0.2j)))

    assert "square() with the amplitude's imaginary part 0.2" in _raises(retraced, A, 3)

    @pulse.kernel
    def beta_given(a, beta: float):
        drive(get_coupling_line(a), drag(20, 0.1, 5.0, beta))

    # Not known until the program is verified: the same kind of error.
    message = _raises(beta_given, A, 0.0)
    assert "plays a real waveform" in message


def test_a_calibrated_pulse_is_not_driven_on_a_coupling_line_yet():
    shipped = pulse.quantum_system("transmon_surface17")
    d4, x2 = shipped.qudits[3], shipped.qudits[10]
    cz = shipped.coupling(x2, d4).get_calibration(pulse.gates.CZ)

    @pulse.kernel
    def gate(a):
        drive(get_coupling_line(a), get_drive_line(a).get_calibration(pulse.gates.X))

    @pulse.kernel
    def measured(a):
        drive(get_coupling_line(a), get_readout_line(a).get_calibration(pulse.gates.READOUT))

    @pulse.kernel
    def flux_cz(a):
        drive(get_coupling_line(a), cz)

    for kernel, args, named in (
        (gate, (d4,), "DragPulse("),
        (measured, (d4,), "ReadoutPulse("),
        (flux_cz, (d4,), "FluxCZ("),
    ):
        message = _raises(kernel, *args)
        assert f"drive(): {named}" in message
        assert "the calibrated gates of a coupling line are not available yet" in message
        # The same under a tracer that checks units.
        with pytest.raises(pulse.CompilationError, match="calibrated gates of a coupling line"):
            pulse.compile(kernel, quantum_system=shipped, unit_warnings=True).lower(*args)

    @pulse.kernel
    def on_its_own_line(a):
        d = get_drive_line(a)
        drive(get_coupling_line(a), square(20, 0.1))
        drive(d, d.get_calibration(pulse.gates.X))

    # The pulse plays where it is calibrated, beside the coupling line.
    assert len(on_its_own_line.lower(d4).schedule) == 2


def test_exports_refuse_a_program_that_holds_a_coupling_line():
    lowered = detune.lower(A, D, 0.31)
    for export in (
        lowered.export_to_controller,
        lambda: lowered.export_to_controller(version=2),
        lowered.export_to_emulator,
    ):
        with pytest.raises(pulse.UnsupportedError) as raised:
            export()
        message = str(raised.value)
        assert message.startswith("this program holds a coupling line, which is not exported")
        assert "cudaq-pulse.controller/1" in message and "cudaq-pulse.emulation/1" in message
        assert "through the typed walk of the scheduled program" in message

    @pulse.kernel
    def plain(a):
        drive(get_drive_line(a), gaussian(40, 0.2, 10.0))

    # Only the exports are refused: the program's segments are read, and it
    # is one segment (it holds no classical call).
    (segment,) = lowered.segments()
    assert (segment.index, segment.opened_by, segment.start_cycles) == (0, "start", 0)
    assert lowered.segments() == plain.lower(A).segments()

    # A program without one exports as ever.
    assert plain.lower(A).export_to_controller()["format"] == "cudaq-pulse.controller/1"
    assert plain.lower(A).export_to_emulator()["format"] == "cudaq-pulse.emulation/1"


def test_a_check_of_limits_checks_it_and_the_program_pickles():
    lowered = detune.lower(A, D, 0.31)
    # Checked for a controller it was not compiled for: that controller's
    # limits, its coupling lines with theirs.
    box = pulse.Controller(min_pulse_cycles=50).with_coupling_lines(
        [CouplingLine(0), CouplingLine((0, 1), min_pulse_cycles=8)]
    )
    found = pulse.controller.check(lowered, box)
    assert found == [
        "line 2 (drive of qudit 0): the drive at 80 lasts 40 cycles; the controller plays none "
        "shorter than 50 (Controller.min_pulse_cycles)"
    ], found
    assert pulse.controller.check(lowered, pulse.Controller(min_pulse_cycles=50)) == [
        "line 2 (drive of qudit 0): the drive at 80 lasts 40 cycles; the controller plays none "
        "shorter than 50 (Controller.min_pulse_cycles)",
        "line 0 (coupling of qudit 0) is not a coupling line of this controller; give it "
        "CouplingLine(0)",
        "line 1 (coupling of qudits 0 and 1) is not a coupling line of this controller; give "
        "it CouplingLine((0, 1))",
    ]
    back = pickle.loads(pickle.dumps(lowered))
    assert _events(back) == _events(lowered)
    with pytest.raises(pulse.UnsupportedError, match="which is not exported"):
        back.export_to_controller()


def test_a_process_compiles_and_reads_programs_with_and_without_one_in_any_order():
    # The ops of coupling lines are registered only in contexts made for a
    # program that holds one (or after one): a process that compiled a
    # program without one reads a pickled one, and compiles both kinds
    # after it, each as in a process that never met the other.
    lowered = detune.lower(A, D, 0.31)
    code = (
        "import pickle, sys\n"
        "import cudaq_pulse as pulse\n"
        "from tests.test_coupling_lines_kernel import A, D, _events, detune\n"
        "from cudaq_pulse.ops import drive, gaussian, get_drive_line\n"
        "@pulse.kernel\n"
        "def plain(a):\n"
        "    drive(get_drive_line(a), gaussian(40, 0.2, 10.0))\n"
        "before = plain.lower(A).mlir()\n"
        "back = pickle.loads(bytes.fromhex(sys.stdin.read()))\n"
        "again = detune.lower(A, D, 0.31)\n"
        "print(_events(back) == _events(again), back.mlir() == again.mlir(),\n"
        "      plain.lower(A).mlir() == before,\n"
        "      pulse.simulate(back, levels=2).density_matrix.shape)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps(lowered).hex(),
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert out.stdout.split() == ["True", "True", "True", "(4,", "4)"]


def test_emulating_a_pulse_on_a_coupling_line_is_refused_for_now():
    from cudaq_pulse.classical.emulation import emulate

    lowered = detune.lower(A, D, 0.31)
    with pytest.raises(pulse.UnsupportedError) as raised:
        emulate(lowered, seed=1)
    assert "its operator program (the qop, cudm and llvm forms) and an emulation do not hold" in (
        str(raised.value)
    )
    assert "pulse.simulate simulates it" in str(raised.value)
    # It is simulated (tests/runtime/test_coupling_lines_simulate.py), also
    # after a refusal and before one: the module is shared.
    assert pulse.simulate(lowered, levels=2).density_matrix.shape == (4, 4)
    with pytest.raises(pulse.UnsupportedError):
        emulate(lowered, seed=1)


@pulse.classical(max_latency_ns=200)
def coupling_test_decide(bits: pulse.Length[pulse.Bits, 1]) -> float:
    return 0.1 + 0.1 * bits[0]


def test_what_the_passes_do_not_do_beside_a_coupling_line_is_refused():
    @pulse.kernel
    def answered(a):
        c = get_coupling_line(a)
        m = readout(get_readout_line(a), square(100, 0.2))
        amplitude = coupling_test_decide.submit([m]).result()
        drive(get_drive_line(a), gaussian(40, amplitude, 10.0))
        drive(c, square(40, 0.1))

    @pulse.kernel
    def fetched_after(a):
        m = readout(get_readout_line(a), square(100, 0.2))
        amplitude = coupling_test_decide.submit([m]).result()
        drive(get_drive_line(a), gaussian(40, amplitude, 10.0))
        drive(get_coupling_line(a), square(40, 0.1))

    for kernel in (answered, fetched_after):
        with pytest.raises(pulse.UnsupportedError) as raised:
            kernel.lower(A)
        assert "a program that holds a coupling line cannot hold a classical call yet" in str(
            raised.value
        )

    @pulse.kernel(schedule="alap")
    def late(a):
        drive(get_coupling_line(a), square(40, 0.1))

    @pulse.kernel
    def calls_scheduled(a):
        drive(get_drive_line(a), gaussian(40, 0.2, 10.0))
        late(a)

    with pytest.raises(pulse.UnsupportedError) as raised:
        calls_scheduled.lower(A)
    assert "cannot hold a kernel with its own schedule (schedule=)" in str(raised.value)

    @pulse.kernel
    def chosen(a):
        c = get_coupling_line(a)
        if readout(get_readout_line(a), square(100, 0.05)):
            amplitude = 0.1
        else:
            amplitude = 0.2
        drive(c, square(40, amplitude))

    with pytest.raises(pulse.UnsupportedError) as raised:
        chosen.lower(A)
    assert "cannot hold a value a measurement selects" in str(raised.value)
    # The operator program has no term for a coupling line: its text forms
    # are refused as the simulation is.
    lowered = detune.lower(A, D, 0.31)
    for form in ("qop", "cudm"):
        with pytest.raises(pulse.UnsupportedError, match="pulse.simulate simulates it"):
            lowered.mlir(form)
    # A summary counts what a controller plays, and says so in its words.
    from cudaq_pulse.summary import summary

    with pytest.raises(pulse.UnsupportedError, match=r"summary\(\): this program holds a"):
        summary(lowered)
    # Flattened, the called kernel's pulses are scheduled with the caller's.
    flat = pulse.compile(calls_scheduled, quantum_system=QS, flatten_schedules=True).lower(A)
    assert len(flat.schedule) == 2


def test_a_coupling_line_that_is_fetched_and_never_used_changes_nothing():
    @pulse.kernel
    def fetched(a):
        get_coupling_line(a)
        drive(get_drive_line(a), gaussian(40, 0.2, 10.0))

    @pulse.kernel
    def plain(a):
        drive(get_drive_line(a), gaussian(40, 0.2, 10.0))

    # It is dropped as any line that is never used: the program exports and
    # simulates as the one without it.
    lowered, same = fetched.lower(A), plain.lower(A)
    assert "get_coupling_line" not in lowered.mlir()
    assert lowered.export_to_controller() == same.export_to_controller()
    assert lowered.export_to_emulator() == same.export_to_emulator()
    assert (
        pulse.simulate(lowered, levels=2).density_matrix
        == pulse.simulate(same, levels=2).density_matrix
    ).all()


@pulse.kernel
def tuned(a):
    drive(get_coupling_line(a), square(20, 0.1))


@pulse.kernel
def paired(a, d):
    drive(get_coupling_line(a, d), square(20, 0.1))


def test_a_line_the_quantum_system_declares_no_control_for_is_refused():
    q = QS.qudits
    # With no control system, the line exists when the quantum system
    # declares the component for exactly those qudits.
    assert len(tuned.lower(q[2]).schedule) == 1 and len(paired.lower(q[1], q[0]).schedule) == 1
    assert "qudit 3 has no tuning, so no coupling line reaches it" in _raises(tuned, q[3])
    message = _raises(paired, q[1], q[2])
    assert "the coupling of qudits 1 and 2 has no control of its own" in message
    assert "reach its qudits' tunings: CouplingLine(1) or CouplingLine(2)" in message
    assert "the coupling of qudits 2 and 3 has no control: it is always on" in _raises(
        paired, q[3], q[2]
    )
    assert "qudits 0 and 2 are not coupled" in _raises(paired, q[0], q[2])

    @pulse.kernel
    def three(a, b, c):
        get_coupling_line(a, b, c)

    assert "nothing says what a line of three or more does" in _raises(three, q[0], q[1], q[2])
    # The shipped system has the tunings its calibration gives it.
    shipped = pulse.quantum_system("transmon_surface17")
    assert len(tuned.lower(shipped.qudits[3]).schedule) == 1
    assert "has no control of its own" in _raises(paired, shipped.qudits[3], shipped.qudits[10])
    untuned = pulse.quantum_system("transmon_lattice:2")
    assert "qudit 0 has no tuning" in _raises(tuned, untuned.qudits[0])


def _measured(a):
    return readout(get_readout_line(a), square(100, 0.05))


@pulse.kernel
def _fetched_in_both_arms(a, d):
    if _measured(a):
        c = get_coupling_line(a, d)
        drive(c, square(16, 0.5))
    else:
        c = get_coupling_line(a, d)
    drive(c, square(16, 0.2))
    again = get_coupling_line(a, d)
    drive(again, square(16, 0.1))


@pulse.kernel
def _fetched_in_both_arms_not_after(a, d):
    if _measured(a):
        c = get_coupling_line(a, d)
        drive(c, square(16, 0.5))
    else:
        c = get_coupling_line(a, d)
    drive(c, square(16, 0.2))
    drive(c, square(16, 0.1))


@pulse.kernel
def _fetched_in_both_arms_only_again(a, d):
    if _measured(a):
        c = get_coupling_line(a, d)
        drive(c, square(16, 0.5))
    else:
        c = get_coupling_line(a, d)
    drive(get_coupling_line(a, d), square(16, 0.2))
    drive(get_coupling_line(a, d), square(16, 0.1))


@pulse.kernel
def _fetched_before_the_if(a, d):
    r = get_readout_line(a)
    c = get_coupling_line(a, d)
    if readout(r, square(100, 0.05)):
        drive(c, square(16, 0.5))
    drive(c, square(16, 0.2))
    drive(c, square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel",
    [_fetched_in_both_arms, _fetched_in_both_arms_not_after, _fetched_in_both_arms_only_again],
    ids=["fetched_after", "name_after", "only_fetched_after"],
)
def test_a_coupling_line_both_arms_fetch_schedules_as_one_fetched_before_the_if(kernel, policy):
    # Each arm fetches the line as its own and binds one name to it: after
    # the if, the name and a fetch again are the one line, as if it were
    # fetched before the if.
    compiled = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(A, D)
    before = pulse.compile(_fetched_before_the_if, quantum_system=QS, schedule=policy)
    assert _events(compiled) == _events(before.lower(A, D))


def test_a_coupling_line_both_arms_fetch_next_to_a_tone_they_take_compiles():
    # Each arm also takes a tone of another transition as its own, which the
    # log of acquisitions holds next to the line's fetch.
    @pulse.kernel
    def in_arms(a, d):
        e = get_drive_line(a)
        if _measured(a):
            c = get_coupling_line(a, d)
            shift_phase(e.tones[(1, 2)], 0.4)
        else:
            c = get_coupling_line(a, d)
            shift_phase(e.tones[(1, 2)], 0.4)
        drive(c, square(16, 0.2))

    @pulse.kernel
    def before(a, d):
        e = get_drive_line(a)
        r = get_readout_line(a)
        c = get_coupling_line(a, d)
        if readout(r, square(100, 0.05)):
            shift_phase(e.tones[(1, 2)], 0.4)
        else:
            shift_phase(e.tones[(1, 2)], 0.4)
        drive(c, square(16, 0.2))

    compiled = pulse.compile(in_arms, quantum_system=QS).lower(A, D)
    assert _events(compiled) == _events(pulse.compile(before, quantum_system=QS).lower(A, D))


def test_two_coupling_lines_swapped_in_one_arm_are_refused():
    @pulse.kernel
    def swapped(a, d, e):
        first, second = get_coupling_line(a, d), get_coupling_line(d, e)
        if readout(get_readout_line(a), square(40, 0.05)):
            first, second = second, first
        drive(first, square(20, 0.1))

    @pulse.kernel
    def kept(a, d, e):
        first, second = get_coupling_line(a, d), get_coupling_line(d, e)
        if readout(get_readout_line(a), square(40, 0.05)):
            drive(first, square(20, 0.1))
        drive(first, square(20, 0.1))
        wait(second, 4)

    qs = pulse.quantum_system(
        name="chain",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8)
            for i in range(3)
        },
        couplings=[
            Coupling((0, 1), 4.0e6, control=_EXCHANGE),
            Coupling((1, 2), 4.0e6, control=_EXCHANGE),
        ],
    )
    q = qs.qudits
    with pytest.raises(pulse.CompilationError) as raised:
        swapped.lower(q[0], q[1], q[2])
    assert "holds one line when the measurement is set and another when it is not" in str(
        raised.value
    )
    assert len(kept.lower(q[0], q[1], q[2]).schedule) == 4


def test_a_run_time_qudits_line_needs_a_control_system():
    @pulse.kernel
    def bound(a: pulse.Qudit):
        drive(get_coupling_line(a), square(20, 0.1))

    # The line of a qudit a call binds is checked when it is bound, by the
    # control system's check of the call: with none, it is refused.
    message = _raises(bound, A)
    assert "the line of a qudit that a call binds" in message
    assert "a kernel with no control system does not do" in message
    # Passed as a static argument, the line is checked when the kernel is traced.
    assert len(tuned.lower(A).schedule) == 1


def test_a_helper_kernel_drives_the_line_it_is_given():
    @pulse.kernel
    def helper(line, amplitude):
        drive(line, square(20, amplitude))
        wait(line, 8)

    @pulse.kernel
    def caller(a):
        c = get_coupling_line(a)
        helper(c, 0.1)
        helper(c, -0.1)

    @pulse.kernel
    def gives_a_gate(a):
        c = get_coupling_line(a)
        helper_gate(c, get_drive_line(a).get_calibration(pulse.gates.X))

    @pulse.kernel
    def helper_gate(line, gate):
        drive(line, gate)

    assert [e[0] for e in _events(caller.lower(A))] == ["drive", "wait", "drive", "wait"]
    shipped = pulse.quantum_system("transmon_surface17")
    assert "the calibrated gates of a coupling line are not available yet" in _raises(
        gives_a_gate, shipped.qudits[3]
    )

    # A line fetched in a helper comes back to the kernel, which plays on it
    # and is refused a calibrated pulse on it as anywhere.
    def line_of(q):
        return get_coupling_line(q)

    @pulse.kernel
    def fetched_below(a):
        c = line_of(a)
        drive(c, square(20, 0.1))
        lines = tuple(get_coupling_line(q) for q in (a,))
        drive(lines[0], square(20, -0.1))

    @pulse.kernel
    def gate_on_a_line_fetched_below(a):
        drive(line_of(a), get_drive_line(a).get_calibration(pulse.gates.X))

    assert [e[0] for e in _events(fetched_below.lower(A))] == ["drive", "drive"]
    assert "the calibrated gates of a coupling line are not available yet" in _raises(
        gate_on_a_line_fetched_below, shipped.qudits[3]
    )

    @pulse.kernel
    def no_waveform(a):
        drive(get_coupling_line(a))

    assert "drive() takes a line and a waveform" in _raises(no_waveform, A)


def test_systems_that_differ_in_tunings_share_no_specialization():
    def system(tuning):
        return pulse.quantum_system(
            name="one",
            qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=tuning)},
        )

    with_tuning, without = system(_TUNING), system(None)
    assert with_tuning.fingerprint != without.fingerprint
    assert len(tuned.lower(with_tuning.qudits[0]).schedule) == 1
    # The kernel compiled for the tuned system is not reused for the other.
    assert "qudit 0 has no tuning" in _raises(tuned, without.qudits[0])
    assert len(tuned.lower(with_tuning.qudits[0]).schedule) == 1


def test_a_line_the_control_system_does_not_have_is_refused():
    box = pulse.Controller().with_coupling_lines(
        [CouplingLine(0), CouplingLine((0, 1)), CouplingLine(2)]
    )
    qs = _system(pulse.ControlSystem(controllers=[box]))
    message = _raises(tuned, qs.qudits[1])
    assert "no coupling line of the control system acts on exactly qudit 1" in message
    assert "the coupling lines that reach it are CouplingLine((0, 1))" in message
    # A line the controller has compiles, checked against its limits.
    assert tuned.lower(qs.qudits[0]).lines[0].controller == 0


def test_a_coupling_line_compiles_on_the_controller_that_declares_it():
    several = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ]
    )
    # Several controllers with no coupling line among them: none acts on the qudit.
    message = _raises(pulse.compile(tuned, quantum_system=QS, control_system=several), A)
    assert "no coupling line of the control system acts on exactly qudit 0" in message
    # With one, and with a delay on it, the program is scheduled on that
    # controller, its delay included, and checked against its limits.
    wired = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]).with_coupling_lines(
                [CouplingLine(0, delay_ns=2.0)]
            ),
        ]
    )
    lowered = pulse.compile(tuned, quantum_system=QS, control_system=wired).lower(A)
    (line,) = lowered.lines
    assert (line.role, line.controller, line.output_qudits, line.delay_ns) == (
        "coupling",
        1,
        (0,),
        2.0,
    )
    assert pulse.controller.check(lowered) == []
    # A control system with no coupling line has none that acts on the qudit.
    plain = pulse.ControlSystem(controllers=[pulse.Controller()])
    message = _raises(pulse.compile(tuned, quantum_system=QS, control_system=plain), A)
    assert "no coupling line of the control system acts on exactly qudit 0" in message
    assert "with_coupling_lines([CouplingLine(0)])" in message
    assert "compile the kernel for the quantum system with no control system" in message
    # What it says to do compiles.
    alone = QS.replace(control_system=None)
    assert alone.control_system is None and tuned.lower(alone.qudits[0]).schedule
    delayed = pulse.Controller().with_coupling_lines([CouplingLine(0, delay_ns=2.0)])
    events = _events(pulse.compile(tuned, quantum_system=QS, control_system=delayed).lower(A))
    assert events == [("drive", 0, 0, 2 * int(QS.clock_ghz), 20)], events
    # A delay that is not whole timesteps of its controller, which has no fine delay.
    uneven = pulse.Controller().with_coupling_lines([CouplingLine(0, delay_ns=2.2)])
    with pytest.raises(
        pulse.InvalidValueError, match=r"CouplingLine\(0, delay_ns=2.2\) is delayed"
    ):
        pulse.compile(tuned, quantum_system=QS, control_system=uneven).lower(A)


@pytest.mark.parametrize("fine", [{}, {"max_fine_delay_ns": 0.1}])
def test_each_value_the_refusal_of_a_coupling_lines_delay_names_is_taken(fine):
    system = pulse.quantum_system("transmon_surface17", clock_ghz=1.8)

    def lowered(delay, **limits):
        box = pulse.Controller(**{**fine, **limits}).with_coupling_lines(
            [CouplingLine(0, delay_ns=delay)]
        )
        machine = pulse.ControlSystem(controllers=[box])
        return pulse.compile(tuned, quantum_system=system, control_system=machine).lower(
            system.qudits[0]
        )

    with pytest.raises(pulse.InvalidValueError) as caught:
        lowered(2.0)
    field, value, low, high = re.search(
        r"raise its (\w+) to (\S+), or calibrate the delay to (\S+) or (\S+) ns", str(caught.value)
    ).groups()
    assert lowered(float(low)) and lowered(float(high)) and lowered(2.0, **{field: float(value)})


def test_what_is_refused_of_a_program_with_a_coupling_line_reaches_python_as_before():
    """The decoder and the event walks of a program that holds a coupling
    line are compiled apart from those of a program without one. What they
    refuse is the same error, of the same type, with the same text and the
    kernel's line, and the module they walked is left whole."""
    import inspect

    from cudaq_pulse._native import _cudaq_pulse_native as native

    def rejected(a):
        c = get_coupling_line(a)
        drive(c, square(40, 0.1))
        drive(get_drive_line(a), gaussian(40, 0.1, 0.0))

    def rejected_plain(a):
        d = get_drive_line(a)
        drive(d, square(40, 0.1))
        drive(get_drive_line(a), gaussian(40, 0.1, 0.0))

    # A value the decoder rejects, in the record after a coupling line's.
    texts = []
    for function in (rejected, rejected_plain):
        with pytest.raises(pulse.CompilationError) as raised:
            pulse.kernel(function).lower(A)
        first = inspect.getsourcelines(function)[1]
        note = "\n".join(getattr(raised.value, "__notes__", []))
        assert f"line {first + 3}, in {function.__name__}" in note
        assert type(raised.value) is pulse.CompilationError
        texts.append(str(raised.value))
    assert texts[0] == texts[1]
    assert texts[0].startswith("gaussian sigma must be positive, got 0.0")

    # What the event walks do not support yet, thrown inside the walk of a
    # module that holds a coupling line.
    @pulse.kernel
    def measured(a):
        drive(get_coupling_line(a), square(40, 0.1))
        return readout(get_readout_line(a), square(400, 0.05))

    text = measured.lower(A).mlir()
    module = native.MLIRPipeline().parse_to_module(text.replace(", iq <{", ", trace <{"))
    before = module.print()
    message = "readout mode trace is not supported by the exports yet; only iq is"
    for _ in range(2):
        with pytest.raises(NotImplementedError) as refused:
            module.events()
        assert str(refused.value) == message
        # The tree of a program this short is its events.
        with pytest.raises(NotImplementedError) as refused:
            module.event_tree(100)
        assert str(refused.value) == message
    # The module is the caller's still: it prints as it did, and the same
    # module with the mode the walks know lists its events.
    assert module.print() == before
    del module
    again = native.MLIRPipeline().parse_to_module(text)
    assert [event[0] for event in again.events()] == ["drive", "readout"]
    assert again.print() == native.MLIRPipeline().parse_to_module(text).print()


def test_a_module_told_later_that_it_holds_a_coupling_line_is_asked_again():
    """A module keeps what it answered when first asked whether it holds a
    coupling line. set_attributes(), which can say so later, has it asked
    again. A line's fetch and a pulse on it verify only in a module that
    says so, so a compiled program told so later holds neither, and its
    walks answer what they answered; a module written by hand can hold a
    value of a coupling line without them, and is then refused its export."""
    from cudaq_pulse._native import _cudaq_pulse_native as native

    @pulse.kernel
    def plain(a):
        drive(get_drive_line(a), gaussian(40, 0.2, 10.0))
        return readout(get_readout_line(a), square(400, 0.05))

    text = plain.lower(A).mlir()
    module = native.MLIRPipeline().parse_to_module(text)

    def answers():
        return (
            module.events(),
            module.event_tree(0),
            module.site_tree(),
            module.segment_boundaries(),
        )

    asked = answers()
    module.set_attributes("{pulse.coupling_lines}")
    assert answers() == asked
    # The same module read with the attribute from the start.
    marked = native.MLIRPipeline().parse_to_module(module.print())
    assert (marked.events(), marked.event_tree(0), marked.site_tree()) == asked[:3]
    # An op of a coupling line in a module that does not say so does not parse.
    coupled = detune.lower(A, D, 0.31).mlir()
    with pytest.raises(RuntimeError, match="does not say it holds a coupling line"):
        native.MLIRPipeline().parse_to_module(coupled.replace(" pulse.coupling_lines,", "", 1))
    # A coupling line that a call gives verifies without the attribute. The
    # export asks the module for its segments; it does not say so, and keeps
    # the answer; told so, the module is asked again, and is refused them.
    given = native.MLIRPipeline().parse_to_module(
        "module {\n"
        "  func.func private @given() -> !pulse.coupling_line\n"
        "  func.func @main() {\n"
        "    %line = call @given() : () -> !pulse.coupling_line\n"
        "    return\n"
        "  }\n"
        "}\n"
    )
    assert given.segment_boundaries() == []
    given.set_attributes("{pulse.coupling_lines}")
    with pytest.raises(pulse.UnsupportedError, match="which is not exported"):
        given.segment_boundaries()


def test_a_stream_written_by_hand_with_a_bad_coupling_record_is_refused():
    """The frontend fetches a coupling line before it drives one, and writes
    whole records. A stream that does not is read by the decoder of programs
    with coupling lines, whose errors these are."""
    import numpy as np
    from cudaq_pulse._native import _cudaq_pulse_native as native

    frequencies = np.array([5.0e9], dtype=np.float64)

    def decode(*words):
        stream = np.array(words, dtype=np.int64)
        return native.PulseModuleBuilder().build_from_packed(stream, 2.0, 1, frequencies)

    # A pulse on a coupling line (opcode 45) that no record fetched.
    with pytest.raises(RuntimeError) as raised:
        decode(45 | (5 << 8), 0, 1, 2, -1, -1)
    assert str(raised.value) == "packed: SSA value not found for vid=0"
    with pytest.raises(ValueError) as raised:
        decode(45 | (4 << 8), 0, 1, 2, -1)
    assert str(raised.value) == "packed: opcode 45 expects 5 payload words, got 4"
    # The record that fetches one (opcode 44) with no qudit.
    with pytest.raises(ValueError) as raised:
        decode(44 | (2 << 8), 1, 0)
    assert str(raised.value) == "packed: malformed coupling line"


def test_a_broadcast_drive_line_beside_a_coupling_line_compiles():
    """A broadcast drive line is a control system's; a program that fetches
    it and a coupling line compiles for that control system."""
    from cudaq_pulse.controller import DriveLine

    box = pulse.Controller(
        clock_ghz=1.0,
        drive_lines=[DriveLine([0, 1, 2], broadcast=True)],
        readout_lines=[0, 1, 2],
    ).with_coupling_lines([CouplingLine(0)])
    system = pulse.quantum_system(
        name="chip",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.5e8, tuning=_TUNING if i == 0 else None
            )
            for i in range(3)
        },
        clock_ghz=1.0,
        control_system=pulse.ControlSystem(controllers=[box]),
    )

    @pulse.kernel
    def both(a, b, c):
        beam = get_drive_line(a, b, c)
        tune = get_coupling_line(a)
        drive(beam, square(40, 0.1))
        drive(tune, square(40, 0.1))

    lowered = pulse.compile(both, quantum_system=system).lower(*system.qudits)
    assert [line.role for line in lowered.lines] == ["drive", "coupling"]
    assert pulse.controller.check(lowered) == []


def test_the_tracing_module_loads_only_for_a_kernel_with_a_coupling_line():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "qs = pulse.quantum_system('transmon_surface17')\n"
        "@pulse.kernel\n"
        "def k(q):\n"
        "    d = get_drive_line(q)\n"
        "    drive(d, square(20, 0.1))\n"
        "    wait(d, 4)\n"
        "low = k.lower(qs.qudits[0])\n"
        "low.export_to_controller(); low.export_to_emulator()\n"
        "print('cudaq_pulse.kernel._coupling' in sys.modules)\n"
        "print('pulse.coupling_lines' in low.mlir())\n"
        # The tracer's tables of ops, operands and type words hold nothing
        # of a coupling line until then.
        "from cudaq_pulse.kernel import _emitter as tracer\n"
        "tables = (tracer._EMIT_TABLE, tracer._OP_NAMES, tracer._TYPE_WORDS,\n"
        "          tracer._OPERAND_TYPES)\n"
        "held = lambda: ['coupling' in str(table) for table in tables]\n"
        "@pulse.kernel\n"
        "def w(q):\n"
        "    wait(q, 4)\n"
        "def refused():\n"
        "    try:\n"
        "        w.lower(qs.qudits[0])\n"
        "    except pulse.CompilationError as error:\n"
        "        return str(error)\n"
        "print(*held())\n"
        "first = refused()\n"
        "@pulse.kernel\n"
        "def c(q):\n"
        "    line = get_coupling_line(q)\n"
        "    drive(line, square(20, 0.1))\n"
        "    wait(line, 4)\n"
        "c.lower(qs.qudits[0])\n"
        "print('cudaq_pulse.kernel._coupling' in sys.modules)\n"
        "print(*held())\n"
        # A wait on what is no line is refused in the same words after it.
        "print(first == refused(), 'get_drive_line(q)' in first, 'coupling' in first)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    before, after = ["False"] * 4, ["True", "False", "True", "True"]
    same = ["True", "True", "False"]
    assert out.stdout.split() == ["False", "False", *before, "True", *after, *same]


_LOADED = """
module attributes {pulse.coupling_lines} {
  func.func private @tune(%a: !pulse.qudit) attributes {pulse.schedule_state =
        #pulse.schedule_state<timed>} {
    %da, %ta = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    COUPLING
    %n = arith.constant 16 : i64
    %amp = arith.constant 0.5 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %da1, %ta1 = pulse.drive %da, %w, %ta <{duration_cycles = 16 : i64, start_cycles = 0 : i64}> :
          !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
"""


def test_load_takes_a_coupling_line_in_a_module_that_says_it_holds_one():
    """A function that fetches a coupling line loads from a module that
    says it holds one (tests/test_load_coupling_lines.py loads them on
    control systems); in a module without the mark, the line's op is
    refused with the verifier's reason."""
    fetch = "%c = pulse.get_coupling_line %a : (!pulse.qudit) -> !pulse.coupling_line"
    held = _LOADED.replace("COUPLING", fetch)
    assert len(pulse.load(held, entry="tune", qudits=[A]).schedule) == 1
    unmarked = held.replace(" attributes {pulse.coupling_lines}", "", 1)
    with pytest.raises(pulse.CompilationError, match="give the module the unit attribute "):
        pulse.load(unmarked, entry="tune", qudits=[A])
    # Another module that is not valid keeps its own reasons.
    with pytest.raises(pulse.CompilationError) as other:
        pulse.load(_LOADED.replace("COUPLING", "%x = pulse.no_such_op"), entry="tune", qudits=[A])
    assert not isinstance(other.value, pulse.UnsupportedError)
    # The same function without the line loads.
    plain = _LOADED.replace("COUPLING", "").replace(" attributes {pulse.coupling_lines}", "", 1)
    assert len(pulse.load(plain, entry="tune", qudits=[A]).schedule) == 1
