# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""T-state injection and a heralded repeat-until-success loop.

A fault-tolerant computer makes its T gates by consuming magic states,
|T> = T|+> = (|0> + e^{i pi/4}|1>) / sqrt(2), which it prepares physically,
injects into a code and then distills (S. Bravyi and A. Kitaev, PRA 71,
022316 (2005); D. Litinski, Quantum 3, 205 (2019)) or cultivates (C. Gidney,
N. Shutty and C. Jones, arXiv:2409.17595 (2024)). The better the physical
state, the cheaper the rest. On a transmon the T gate itself is a virtual Z,
``pulse.gates.T``: a phase shift of the drive tone, which takes no
time and adds no error. What limits a physical |T> is everything else: the
starting state, the pi/2 pulse, decoherence and the readout that checks it.

On qudit D5 of transmon_surface17 this example

1. prepares |T> with a Y90 pulse and ``pulse.gates.T``, and checks that one
   X90 about the axis at 3 pi / 4 makes the same state;
2. measures it by three-axis tomography, from |0> and from the thermal
   state the model starts in, with the ideal readout and with the readout
   model, which misreports as the chip's readout does;
3. repeats a herald until it succeeds: a readout, a ``@pulse.classical``
   decision on the controller and, on reject, a pi pulse and another
   attempt. The kernel calls itself in the reject arm, so a shot stops at
   its first success; ``attempts`` bounds the repeats, because a kernel has
   no ``while`` loop and no ``break`` on a measured value;
4. prints when the herald's answers are due and their slack.

Then, on a chain of three coupled transmons described in this file (the
couplings of transmon_surface17 are too weak next to the 2 GHz between its
neighbours for a drive-activated gate, and its flux-pulsed CZ is not
simulated), it

5. calibrates a CNOT from a cross-resonance pulse and checks its truth
   table, and
6. injects the heralded |T> into a three-qubit repetition code,
   |T_L> = (|000> + e^{i pi/4}|111>) / sqrt(2), with two of them, and reads
   the fidelity of the encoded qubit with |T_L> from two settings.

The tutorial "T-State Injection" runs the same kernels with a second
herald attempt and through the readout model.

Every number it prints is simulated, on a laptop CPU in about a second. The
chain is simulated with two levels per transmon, which leaves leakage out.
"""

import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.classical import Link
from cudaq_pulse.quantum_systems import (
    Coupling,
    DispersiveReadout,
    DragPulse,
    PhysicalQudit,
    ReadoutPulse,
)

qs = pulse.quantum_system("transmon_surface17")
D5 = qs.qudit("D5")
T_BLOCH = np.array([1 / math.sqrt(2), 1 / math.sqrt(2), 0.0])
# The Bloch axes tomography measures: a pulse after the state turns each onto Z.
X_AXIS, Y_AXIS, Z_AXIS = 0, 1, 2
# A setting for the encoded state: the axis |T> points along.
T_AXIS = 3
READOUTS = ("ideal", "model")


def ground(levels=3):
    psi = np.zeros(levels, dtype=complex)
    psi[0] = 1.0
    return psi


def fidelity(bloch):
    """<T|rho|T> of a qubit state given by its Bloch vector, shortened to
    the unit ball if sampling put it outside."""
    bloch = bloch / max(1.0, float(np.linalg.norm(bloch)))
    return 0.5 * (1.0 + float(bloch @ T_BLOCH))


# ── 1. The physical state ─────────────────────────────────────────────────


@pulse.kernel
def prepare_t(q):
    d = get_drive_line(q)
    drive(d, d.get_calibration(pulse.gates.Y90))  # |0> to |+>
    drive(d, d.get_calibration(pulse.gates.T))  # |+> to |T>: a phase change of the tone


@pulse.kernel
def prepare_t_one_pulse(q):
    # X90 about the axis at 3 pi / 4 lands on |T> and leaves the tone's phase as it was.
    d = get_drive_line(q)
    shift_phase(d.tone, -3 * math.pi / 4)
    drive(d, d.get_calibration(pulse.gates.X90))
    shift_phase(d.tone, 3 * math.pi / 4)


def tone_bloch(rho, tone_phase):
    """The Bloch vector the next pulse sees. A pulse acts relative to the
    phase of its tone, so turn the simulated state by the phase the tone has
    gained."""
    x, y, z = 2 * rho[0, 1].real, -2 * rho[0, 1].imag, (rho[0, 0] - rho[1, 1]).real
    c, s = math.cos(tone_phase), math.sin(tone_phase)
    return np.array([c * x - s * y, s * x + c * y, z])


t = D5.get_calibration(pulse.gates.T)
print(f"T on D5: {t}, {len(prepare_t.lower(D5).schedule)} pulse in the schedule")
virtual = tone_bloch(
    pulse.simulate(prepare_t, D5, initial_state=ground()).density_matrix, t.phase_rad
)
one_pulse = tone_bloch(
    pulse.simulate(prepare_t_one_pulse, D5, initial_state=ground()).density_matrix, 0.0
)
print(f"from |0>: F = {fidelity(virtual):.5f} (Y90 + T), {fidelity(one_pulse):.5f} (one X90)")
assert np.allclose(virtual, one_pulse, atol=1e-4)
assert fidelity(virtual) > 0.999


# ── 2. Tomography, with the ideal readout and the readout model ───────────


@pulse.kernel
def t_tomography(q, axis: int):
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, d.get_calibration(pulse.gates.Y90))
    drive(d, d.get_calibration(pulse.gates.T))
    if axis == X_AXIS:  # Ry(-pi/2) takes +X to +Z
        y90 = d.get_calibration(pulse.gates.Y90)
        drive(d, y90.replace(amplitude=-y90.amplitude))
    elif axis == Y_AXIS:  # Rx(+pi/2) takes +Y to +Z
        drive(d, d.get_calibration(pulse.gates.X90))
    sync(d, r)
    readout(r, r.get_calibration(pulse.gates.READOUT))


def last_readout(branch):
    """The level the last readout a shot took reported. A readout in an arm
    the shot didn't take has no outcome, which ``levels`` holds as -1."""
    return [level for level in branch.levels if level >= 0][-1]


def bloch_component(result):
    """<Z> of the last readout, 1 - 2 P(it reads nonzero): exact from the
    branches, or from the shots when there are records."""
    if result.records is not None and len(result.records):
        return 1.0 - 2.0 * float(np.mean(result.records[:, -1] > 0))
    return 1.0 - 2.0 * sum(b.probability for b in result.branches if last_readout(b) > 0)


compiled_tomography = pulse.compile(t_tomography, quantum_system=qs)
unheralded = {}
for start, initial in (("|0>", ground()), ("thermal", None)):
    for readout_mode in READOUTS:
        bloch = np.array(
            [
                bloch_component(
                    pulse.simulate(
                        compiled_tomography.lower(D5, axis),
                        initial_state=initial,
                        readout=readout_mode,
                    )
                )
                for axis in (X_AXIS, Y_AXIS, Z_AXIS)
            ]
        )
        unheralded[start, readout_mode] = fidelity(bloch)
        print(
            f"tomography from {start:7}, {readout_mode:5} readout: "
            f"1 - F = {1 - fidelity(bloch):.1e}"
        )
        assert fidelity(bloch) > (0.99 if start == "|0>" else 0.95)
sampled = np.array(
    [
        bloch_component(
            pulse.simulate(
                compiled_tomography.lower(D5, axis),
                readout="model",
                shots_count=4000,
                seed=11 + axis,
            )
        )
        for axis in (X_AXIS, Y_AXIS, Z_AXIS)
    ]
)
print(f"tomography from thermal, model readout, 4000 shots: F = {fidelity(sampled):.4f}")


# ── 3. Repeat until the herald succeeds ───────────────────────────────────

controller_link = Link(fixed_ns=4, feedback_ns=8, slots=2)
links = {"controller": controller_link}
control_system = pulse.ControlSystem(links=links)


# [start herald]
@pulse.classical(
    min_latency_ns=20,
    nominal_latency_ns=30,
    max_latency_ns=40,
    link="controller",
)
def herald(outcome: pulse.Bits) -> bool:
    """Accept the shot when the qubit read 0."""
    return outcome[0] == 0


# [end herald]


# [start repeat until success]
@pulse.kernel
def heralded_t(qudit, attempts: int, axis: int):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = drive_line.get_calibration(pulse.gates.X)
    measurement = readout_line.get_calibration(pulse.gates.READOUT)

    outcome = readout(readout_line, measurement)
    request = herald.submit([outcome])
    accepted = request.result()
    sync(drive_line, readout_line)
    if accepted:
        # Success: prepare |T> and measure one axis. No more attempts.
        t_tomography(qudit, axis)
    else:
        # Back to |0>, and try again while attempts remain.
        drive(drive_line, flip)
        sync(drive_line, readout_line)
        if attempts > 1:
            heralded_t(qudit, attempts - 1, axis)


# [end repeat until success]


def succeeded(branch):
    """A shot whose last herald answer was yes: the one it stopped at."""
    return branch.answers("herald")[-1]


compiled_herald = pulse.compile(heralded_t, quantum_system=qs, control_system=control_system)
heralded = {}
for readout_mode, most in (("ideal", 3), ("model", 2)):
    for attempts in range(1, most + 1):
        bloch, kept_share, tries = np.zeros(3), 1.0, 0.0
        for axis in (X_AXIS, Y_AXIS, Z_AXIS):
            result = pulse.simulate(compiled_herald.lower(D5, attempts, axis), readout=readout_mode)
            kept = result.postselect(succeeded)
            bloch[axis], kept_share = bloch_component(kept), kept.acceptance
            tries = sum(b.probability * len(b.answers("herald")) for b in result.branches)
        heralded[readout_mode, attempts] = (fidelity(bloch), kept_share)
        print(
            f"herald until success, at most {attempts}, {readout_mode:5} readout: "
            f"1 - F = {1 - fidelity(bloch):.1e}, succeeded {kept_share:.5f}, "
            f"{tries:.3f} attempts a shot"
        )
# The herald removes the thermal excitation of the start. With the ideal
# readout a qubit that starts in |2> reads nonzero on every attempt and never
# succeeds; with the readout model, what is left is the readout's own error.
assert heralded["ideal", 1][0] > unheralded["thermal", "ideal"] + 0.02
assert heralded["ideal", 1][0] > 0.9999
assert 0.9 < heralded["ideal", 1][1] < heralded["ideal", 2][1] <= heralded["ideal", 3][1] < 1.0
assert heralded["model", 2][0] > unheralded["thermal", "model"] + 0.02
assert abs(heralded["model", 2][0] - unheralded["|0>", "model"]) < 2e-3


# ── 4. When the answers are due ───────────────────────────────────────────

program = compiled_herald.lower(D5, 2, Z_AXIS)
length_ns = max(e.end for e in program.schedule) / qs.clock_ghz
print(f"\nat most 2 attempts: {length_ns:.0f} ns")
for call in program.classical_report():
    exposed = (
        "unused" if call.exposed_cycles is None else f"{call.exposed_cycles / qs.clock_ghz:.0f} ns"
    )
    slack = "unused" if call.slack_cycles is None else f"{call.slack_cycles / qs.clock_ghz:.0f} ns"
    print(
        f"  {call.function}: submitted at {call.submit_cycles / qs.clock_ghz:.0f} ns, "
        f"due {call.due_cycles / qs.clock_ghz:.0f} ns, "
        f"slack {slack}, "
        f"exposed {exposed}"
    )


# ── 5. A CNOT from a cross-resonance pulse ────────────────────────────────


# [start chain]
def transmon(index, frequency_hz, thermal_population=0.0):
    return PhysicalQudit(
        index=index,
        frequency_hz=frequency_hz,
        t1_us=100.0,
        t2_star_us=80.0,
        anharmonicity_hz=-2.2e8,
        thermal_population=thermal_population,
        readout=DispersiveReadout(error_1to0=0.01, error_0to1=0.005),
        calibrations={
            pulse.gates.X: DragPulse(duration_ns=40.0, sigma_ns=10.0),
            pulse.gates.READOUT: ReadoutPulse(duration_ns=300.0, amplitude=0.05),
        },
    )


# The middle qubit takes |T>. It starts as warm as D5; its neighbours, the
# rest of the code, start cold.
chain = pulse.quantum_system(
    name="t_chain",
    qudits={
        0: transmon(0, 5.15e9),
        1: transmon(1, 5.25e9, thermal_population=0.027),
        2: transmon(2, 5.35e9),
    },
    couplings=[
        Coupling((0, 1), strength_hz=4.0e6),
        Coupling((1, 2), strength_hz=4.0e6),
    ],
)
first, source, second = chain.qudits
# Two levels per transmon, in steps of 0.5 ns: 20 to a period of the
# 100 MHz between neighbours.
CHAIN = {"levels": 2, "dt_ns": 0.5}
# [end chain]


# [start cnot]
@pulse.kernel
def controlled_turn(control, target, amplitude: float):
    """An echoed cross-resonance pulse: the control's line is driven at the
    target's tone, and the target turns one way with the control in |0> and
    the other way with it in |1>. The pi pulse between the two halves, with
    the second half reversed, cancels what the drive does to the control
    itself."""
    control_drive = get_drive_line(control)
    target_drive = get_drive_line(target)
    flip = control_drive.get_calibration(pulse.gates.X)
    cross = gaussian_square(180 * pulse.ns, amplitude, 10 * pulse.ns, 100 * pulse.ns)
    back = gaussian_square(180 * pulse.ns, -amplitude, 10 * pulse.ns, 100 * pulse.ns)

    sync(control_drive, target_drive)
    drive(control_drive, cross, tone=target_drive.tone)
    drive(control_drive, flip)
    drive(control_drive, back, tone=target_drive.tone)
    drive(control_drive, flip)
    sync(control_drive, target_drive)


@pulse.kernel
def cnot(control, target, amplitude: float, axis_rad: float):
    """The controlled turn, a quarter turn each way, then a quarter turn of
    the target about the same axis: none in all, or a half turn."""
    controlled_turn(control, target, amplitude)
    target_drive = get_drive_line(target)
    # With its tone's phase moved by -axis_rad, a pulse turns about the axis
    # at axis_rad.
    shift_phase(target_drive.tone, -axis_rad)
    drive(target_drive, target_drive.get_calibration(pulse.gates.X90))
    shift_phase(target_drive.tone, axis_rad)


# [end cnot]


# [start calibrate]
@pulse.kernel
def turn_check(control, target, amplitude: float):
    controlled_turn(control, target, amplitude)


@pulse.kernel
def cnot_check(control, target, excite: int, amplitude: float, axis_rad: float):
    control_drive = get_drive_line(control)
    if excite:
        drive(control_drive, control_drive.get_calibration(pulse.gates.X))
    cnot(control, target, amplitude, axis_rad)


def target_excited(kernel, target, *args):
    pair = np.zeros(4)
    pair[0] = 1.0
    result = pulse.simulate(kernel, source, target, *args, initial_state=pair, **CHAIN)
    return float(result.level_populations(target)[1])


def calibrate_cnot(target):
    """The two numbers of the CNOT from ``source`` to *target*, each from
    simulated runs, as a calibration measures them."""
    # The amplitude of a quarter turn: the target ends half excited.
    amplitude = 0.15
    for _ in range(2):
        excited = target_excited(turn_check, target, amplitude)
        amplitude *= (math.pi / 2) / (2 * math.asin(math.sqrt(excited)))
    # The axis of the turn: the phase of the target's own quarter turn that
    # brings it back to |0> when the control is in |0>.
    along = target_excited(cnot_check, target, 0, amplitude, 0.0)
    across = target_excited(cnot_check, target, 0, amplitude, math.pi / 2)
    axis_rad = math.atan2(across - 0.5, along - 0.5) + math.pi
    return amplitude, axis_rad


# [end calibrate]

cnots = {}
print("\nCNOT from the middle qubit, by cross-resonance")
for name, target in (("first", first), ("second", second)):
    cnots[name] = calibrate_cnot(target)
    amplitude, axis_rad = cnots[name]
    flipped = [target_excited(cnot_check, target, excite, *cnots[name]) for excite in (0, 1)]
    print(
        f"  to the {name:6} qubit: amplitude {amplitude:.4f}, "
        f"axis {math.degrees(axis_rad) % 360:5.1f} deg; "
        f"target flipped {flipped[0]:.3f} (control 0), {flipped[1]:.3f} (control 1)"
    )
    assert flipped[0] < 0.01 and flipped[1] > 0.99


# ── 6. Injection into a three-qubit repetition code ───────────────────────


# [start encode]
@pulse.kernel
def encode_and_measure(
    source,
    first,
    second,
    first_amplitude: float,
    first_axis_rad: float,
    second_amplitude: float,
    second_axis_rad: float,
    axis: int,
):
    source_drive = get_drive_line(source)
    drives = [get_drive_line(first), source_drive, get_drive_line(second)]
    readouts = [get_readout_line(first), get_readout_line(source), get_readout_line(second)]

    # The state to inject.
    drive(source_drive, source_drive.get_calibration(pulse.gates.Y90))
    drive(source_drive, source_drive.get_calibration(pulse.gates.T))

    # Copy the source's 0 or 1 onto each neighbour: a|000> + b|111>.
    cnot(source, first, first_amplitude, first_axis_rad)
    cnot(source, second, second_amplitude, second_axis_rad)

    # Two settings. Z reads each qubit as it is. T takes the source's tone
    # back by the T gate's pi / 4 and reads X on all three, X_L: the axis
    # the injected state points along.
    sync(drives[0], drives[1], drives[2])
    if axis == T_AXIS:
        shift_phase(source_drive.tone, -math.pi / 4)
        for line in drives:
            y90 = line.get_calibration(pulse.gates.Y90)
            drive(line, y90.replace(amplitude=-y90.amplitude))
    sync(drives[0], drives[1], drives[2], readouts[0], readouts[1], readouts[2])
    for line in readouts:
        readout(line, line.get_calibration(pulse.gates.READOUT))


# [end encode]


# [start inject]
@pulse.kernel
def injected_t(
    source,
    first,
    second,
    attempts: int,
    first_amplitude: float,
    first_axis_rad: float,
    second_amplitude: float,
    second_axis_rad: float,
    axis: int,
):
    drive_line = get_drive_line(source)
    readout_line = get_readout_line(source)

    outcome = readout(readout_line, readout_line.get_calibration(pulse.gates.READOUT))
    request = herald.submit([outcome])
    accepted = request.result()
    sync(drive_line, readout_line)
    if accepted:
        encode_and_measure(
            source,
            first,
            second,
            first_amplitude,
            first_axis_rad,
            second_amplitude,
            second_axis_rad,
            axis,
        )
    else:
        drive(drive_line, drive_line.get_calibration(pulse.gates.X))
        sync(drive_line, readout_line)
        if attempts > 1:
            injected_t(
                source,
                first,
                second,
                attempts - 1,
                first_amplitude,
                first_axis_rad,
                second_amplitude,
                second_axis_rad,
                axis,
            )


# [end inject]


# [start logical]
def code_readouts(branch):
    """The last three readouts a shot took: first, source, second."""
    return [min(level, 1) for level in branch.levels if level >= 0][-3:]


def parity(result):
    """The mean of +1 or -1 by the parity of the three readouts: what a
    product of Paulis on the three qubits reads."""
    return sum((-1) ** sum(code_readouts(b)) * b.probability for b in result.branches)


def in_code_space(result):
    """The share of shots whose three readouts agree: 000 or 111."""
    return sum(b.probability for b in result.branches if len(set(code_readouts(b))) == 1)


def encoded_fidelity(z_setting, t_setting):
    """The fidelity with (|000> + e^{i pi/4}|111>) / sqrt(2) from the two
    settings: the populations of 000 and 111, which the Z setting reads,
    and twice the coherence between them, which the T setting's parity
    reads, halved."""
    return (in_code_space(z_setting) + parity(t_setting)) / 2


# [end logical]

first_amplitude, first_axis_rad = cnots["first"]
second_amplitude, second_axis_rad = cnots["second"]
compiled_injection = pulse.compile(injected_t, quantum_system=chain, control_system=control_system)
# Two settings give the fidelity: Z reads the populations of 000 and 111,
# and T the coherence between them. One herald here; the tutorial allows a
# second attempt, which simulates the encoding once more.
settings = {}
for axis in (Z_AXIS, T_AXIS):
    scheduled = compiled_injection.lower(
        source,
        first,
        second,
        1,
        first_amplitude,
        first_axis_rad,
        second_amplitude,
        second_axis_rad,
        axis,
    )
    settings[axis] = pulse.simulate(scheduled, **CHAIN).postselect(succeeded)
injected = encoded_fidelity(settings[Z_AXIS], settings[T_AXIS])
print(
    "\ninjection into the repetition code after one herald, ideal readout:\n"
    f"  succeeded {settings[Z_AXIS].acceptance:.4f}, "
    f"in the code space {in_code_space(settings[Z_AXIS]):.3f}, "
    f"fidelity with |T_L> {injected:.3f}"
)
assert injected > 0.96
