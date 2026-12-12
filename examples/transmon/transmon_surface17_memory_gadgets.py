#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A distance-3 surface-code memory experiment as three pulse gadgets.

The three gadgets of a memory experiment, written as pulse kernels on the
17-qubit surface-code quantum system (Krinner et al., Nature 605, 669 (2022)):

  - ``prepare_zero``: reset every qudit, then one syndrome extraction
  - ``syndrome_extraction``: reset the auxiliaries, then one extraction
  - ``measure_z_with_syndrome``: one syndrome extraction, then read out
    every data qudit

and the experiment they chain into: ``prepare_zero``, ``rounds - 2`` times
``syndrome_extraction``, ``measure_z_with_syndrome``.

Each gate kind is described once (``quarter_turn``, ``cz``, ``measure``,
``reset``) and takes the pulses of the qudits it acts on from a calibration
that the kernels receive as an argument: identical gate descriptions,
different pulse calibrations.

The extraction is the interleaved schedule of the rotated surface code: four
layers, each with one CZ per auxiliary, the X and the Z checks in the same
layers. An X auxiliary is the control of its CNOTs and a Z auxiliary the
target; the chip's two-qubit gate is a CZ, so the target of each CNOT gets a
quarter turn before and after it.

Each CZ is a flux pulse; its calibration sends no pulse yet, so its slot
idles both qudits. The program therefore shows the schedule of the
experiment, not its action.
"""

import math

import cudaq_pulse as pulse

qs = pulse.quantum_system("transmon_surface17")

# Where each qudit sits: data qudits on odd coordinates, auxiliaries on the
# even ones between them (x to the right, y down).
DATA_POSITION = {
    f"D{3 * row + column + 1}": (2 * column + 1, 2 * row + 1)
    for row in range(3)
    for column in range(3)
}
POSITION = {
    **DATA_POSITION,
    "X1": (4, 0), "X2": (2, 2), "X3": (4, 4), "X4": (2, 6),
    "Z1": (0, 2), "Z2": (2, 4), "Z3": (4, 2), "Z4": (6, 4),
}  # fmt: skip
INDEX = {label: qs.qudit(label).index for label in POSITION}
AT = {position: INDEX[label] for label, position in POSITION.items()}
DATA = [INDEX[f"D{i}"] for i in range(1, 10)]
X_AUXILIARIES = [INDEX[f"X{i}"] for i in range(1, 5)]
Z_AUXILIARIES = [INDEX[f"Z{i}"] for i in range(1, 5)]
AUXILIARIES = X_AUXILIARIES + Z_AUXILIARIES
QUDITS = DATA + AUXILIARIES

# The data qudit each auxiliary meets in each of the four layers, as the
# step from the auxiliary to it. The last two steps of an X auxiliary are
# side by side and those of a Z auxiliary one above the other, across the
# logical operator an error they spread could complete.
X_STEPS = ((-1, 1), (1, 1), (-1, -1), (1, -1))
Z_STEPS = ((-1, 1), (-1, -1), (1, 1), (1, -1))


def _layers():
    """Per layer: the (auxiliary, data) pairs of the X checks and of the Z checks."""
    layers = []
    for x_step, z_step in zip(X_STEPS, Z_STEPS, strict=True):
        pairs = []
        for auxiliaries, step in ((X_AUXILIARIES, x_step), (Z_AUXILIARIES, z_step)):
            found = []
            for auxiliary in auxiliaries:
                x, y = next(p for p, i in AT.items() if i == auxiliary)
                data = AT.get((x + step[0], y + step[1]))
                if data is not None:
                    found.append((auxiliary, data))
            pairs.append(found)
        layers.append(tuple(pairs))
    return layers


LAYERS = _layers()


def _basis_changes():
    """Per layer: the data qudits that turn into the X basis before it and
    out of it after it. A data qudit is the target of an X check's CNOT; two
    X checks in consecutive layers share one pair of turns."""
    target = [{data for _, data in x_pairs} for x_pairs, _ in LAYERS]
    changes = []
    for layer, now in enumerate(target):
        before = target[layer - 1] if layer else set()
        after = target[layer + 1] if layer + 1 < len(target) else set()
        changes.append((sorted(now - before), sorted(now - after)))
    return changes


BASIS_CHANGES = _basis_changes()


def calibration(system):
    """Each qudit's pulses and each coupling's CZ slot, by qudit index."""
    pulses = {}
    for index in QUDITS:
        handle = system.qudits[index]
        pulses[index] = {
            "half": handle.get_calibration(pulse.gates.X90),
            "flip": handle.get_calibration(pulse.gates.X),
            "readout": handle.get_calibration(pulse.gates.READOUT),
        }
    slots = {}
    for x_pairs, z_pairs in LAYERS:
        for auxiliary, data in x_pairs + z_pairs:
            pair = system.coupling(system.qudits[auxiliary], system.qudits[data])
            slots[(auxiliary, data)] = pair.get_calibration(pulse.gates.CZ).duration_ns * pulse.ns
    return {"pulses": pulses, "cz": slots}


# ------------------------------------------------------------ gate descriptions


@pulse.kernel
def quarter_turn(line, tone, half, sign):
    """A quarter turn about the y axis: forward (sign 1) takes |0> to |+>,
    back (-1) undoes it."""
    tone = shift_phase(tone, -sign * math.pi / 2)
    drive(line, half, tone=tone)
    tone = shift_phase(tone, sign * math.pi / 2)


@pulse.kernel
def cz(auxiliary_line, data_line, slot):
    """The CZ of a coupling: its slot on both qudits (its calibration sends no pulse yet)."""
    sync(auxiliary_line, data_line)
    wait(auxiliary_line, slot)
    wait(data_line, slot)


@pulse.kernel
def measure(drive_line, readout_line, pulse_):
    sync(drive_line, readout_line)
    outcome = readout(readout_line, pulse_)
    sync(drive_line, readout_line)
    return outcome


@pulse.kernel
def reset(drive_line, readout_line, pulse_, flip):
    """Read the qudit out and flip it back if it was excited."""
    outcome = measure(drive_line, readout_line, pulse_)
    if outcome:
        drive(drive_line, flip)


# ------------------------------------------------------------------ the gadgets


@pulse.kernel
def barrier(drives, readouts):
    sync(*[drives[i] for i in QUDITS], *[readouts[i] for i in QUDITS])


@pulse.kernel
def extract(drives, tones, readouts, cal):
    """One syndrome extraction; returns the eight auxiliary outcomes, X then Z."""
    pulses = cal["pulses"]
    for i in AUXILIARIES:
        quarter_turn(drives[i], tones[i], pulses[i]["half"], 1 if i in X_AUXILIARIES else -1)
    for (x_pairs, z_pairs), (turn_in, turn_out) in zip(LAYERS, BASIS_CHANGES, strict=True):
        for i in turn_in:
            quarter_turn(drives[i], tones[i], pulses[i]["half"], -1)
        barrier(drives, readouts)
        for auxiliary, data in x_pairs + z_pairs:
            cz(drives[auxiliary], drives[data], cal["cz"][(auxiliary, data)])
        barrier(drives, readouts)
        for i in turn_out:
            quarter_turn(drives[i], tones[i], pulses[i]["half"], 1)
    for i in AUXILIARIES:
        quarter_turn(drives[i], tones[i], pulses[i]["half"], -1 if i in X_AUXILIARIES else 1)
    barrier(drives, readouts)
    syndrome = [measure(drives[i], readouts[i], pulses[i]["readout"]) for i in AUXILIARIES]
    barrier(drives, readouts)
    return syndrome


@pulse.kernel
def reset_all(drives, readouts, cal, which):
    pulses = cal["pulses"]
    for i in which:
        reset(drives[i], readouts[i], pulses[i]["readout"], pulses[i]["flip"])
    barrier(drives, readouts)


@pulse.kernel
def prepare_zero(drives, tones, readouts, cal):
    reset_all(drives, readouts, cal, QUDITS)
    return extract(drives, tones, readouts, cal)


@pulse.kernel
def syndrome_extraction(drives, tones, readouts, cal):
    reset_all(drives, readouts, cal, AUXILIARIES)
    return extract(drives, tones, readouts, cal)


@pulse.kernel
def measure_z_with_syndrome(drives, tones, readouts, cal):
    syndrome = syndrome_extraction(drives, tones, readouts, cal)
    pulses = cal["pulses"]
    data = [measure(drives[i], readouts[i], pulses[i]["readout"]) for i in DATA]
    return syndrome, data


def extractions_between(rounds):
    """How many syndrome_extraction gadgets a memory experiment of *rounds*
    rounds has between its first round, which prepare_zero is, and its
    last, which measure_z_with_syndrome is. An experiment has both, so
    fewer than two rounds is not one."""
    if not isinstance(rounds, int) or rounds < 2:
        raise pulse.InvalidValueError(
            f"memory(): rounds is {rounds!r}; a memory experiment has two rounds or more "
            "(prepare_zero is the first, measure_z_with_syndrome the last)"
        )
    return rounds - 2


@pulse.kernel
def memory(qudits, cal, rounds: int):
    """prepare_zero, rounds - 2 syndrome extractions, measure_z_with_syndrome;
    rounds is 2 or more."""
    between = extractions_between(rounds)
    drives = {}
    tones = {}
    readouts = {}
    for i in QUDITS:
        drives[i] = get_drive_line(qudits[i])
        tones[i] = drives[i].tone
        readouts[i] = get_readout_line(qudits[i])
    prepare_zero(drives, tones, readouts, cal)
    for _ in range(between):
        syndrome_extraction(drives, tones, readouts, cal)
    measure_z_with_syndrome(drives, tones, readouts, cal)


if __name__ == "__main__":
    labels = {index: label for label, index in INDEX.items()}
    for number, (x_pairs, z_pairs) in enumerate(LAYERS, 1):
        print(
            f"layer {number}: "
            + ", ".join(f"{labels[a]}-{labels[d]}" for a, d in x_pairs + z_pairs)
        )
    compiled = pulse.compile(memory, quantum_system=qs)
    for rounds in (2, 3, 10):
        program = compiled.lower(qs.qudits[:17], calibration(qs), rounds)
        print(f"rounds = {rounds}: {program.metrics.op_count} ops, {program.duration:.0f} ns")
