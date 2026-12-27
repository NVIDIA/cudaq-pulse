# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture Python idle replacement schedules and tutorial crosstalk."""

import argparse
import json
import math
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.base import layout_frequencies
from cudaq_pulse.runtime._attributes import _resonator

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("idle_replacement.json")


@pulse.kernel
def between_drives(first, second, spectator):
    a, b, c = get_drive_line(first), get_drive_line(second), get_drive_line(spectator)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))
    drive(c, square(40, 0.1))
    sync(a, b, c)
    drive(c, square(160, 0.1))
    sync(a, b, c)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))


@pulse.kernel
def early(qudit, window):
    drive(get_drive_line(qudit), square(40, 0.2))


@pulse.kernel
def late(qudit, window):
    drive(get_drive_line(qudit), square(80, 0.3))


@pulse.kernel
def shared_gap(first, second, spectator, busy_neighbour: bool):
    a, b, c = get_drive_line(first), get_drive_line(second), get_drive_line(spectator)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))
    drive(c, square(40, 0.1))
    sync(a, b, c)
    if busy_neighbour:
        drive(b, square(80, 0.1))
    drive(c, square(160, 0.1))
    sync(a, b, c)
    drive(a, square(40, 0.1))
    drive(b, square(40, 0.1))


@pulse.kernel
def idle_at_syncs(data, other, leading: int, trailing: int):
    a, b = get_drive_line(data), get_drive_line(other)
    if not leading:
        drive(a, square(40, 0.1))
        drive(b, square(40, 0.1))
        sync(a, b)
    drive(b, square(80, 0.1))
    sync(a, b)
    drive(b, square(80, 0.1))
    sync(a, b)
    if not trailing:
        drive(a, square(40, 0.1))


@pulse.kernel
def wait_only(qudit, window):
    wait(get_drive_line(qudit), window)


def drive_times(program):
    return sorted(
        (event.qudit, event.start_cycles, event.duration_cycles)
        for event in program.schedule
        if event.kind == "drive"
    )


def rule_batches(system):
    first, second, spectator = (system.qudits[index] for index in range(3))
    compiled = pulse.compile(between_drives, quantum_system=system)
    batches = []
    for second_threshold in (160, 161):
        program = compiled.replace_idle(
            pulse.IdleReplacement(late, threshold=second_threshold, qudits=[second], align="end"),
            pulse.IdleReplacement(early, threshold=160, qudits=[first], align="start"),
        ).lower(first, second, spectator)
        batches.append(
            {
                "second_threshold": second_threshold,
                "windows": [
                    [window.qudit, window.start, window.end, window.filled]
                    for window in program.idle_windows
                ],
                "pulses": drive_times(program),
                "duration_cycles": round(float(program.duration) * system.clock_ghz),
            }
        )
    return batches


def shared_gap_cases(system):
    first, second, spectator = (system.qudits[index] for index in range(3))

    @pulse.kernel
    def hold(carrier, window):
        drive(get_drive_line(carrier), square(window, 0.05))
        drive(get_drive_line(second), square(window, 0.2))

    compiled = pulse.compile(shared_gap, quantum_system=system)
    cases = []
    anchor = pulse.IdleReplacement(hold, threshold=160, qudits=[first])
    neighbour = pulse.IdleReplacement(late, threshold=160, qudits=[second])
    for busy, competing in ((False, False), (True, False), (False, True)):
        rules = (anchor, neighbour) if competing else (anchor,)
        program = compiled.replace_idle(*rules).lower(first, second, spectator, busy)
        cases.append(
            {
                "busy_neighbour": busy,
                "competing_fill": competing,
                "windows": [
                    [window.qudit, window.start, window.end, window.filled]
                    for window in program.idle_windows
                ],
                "pulses": drive_times(program),
                "duration_cycles": round(float(program.duration) * system.clock_ghz),
            }
        )
    return cases


def sync_cases(system):
    first, second = system.qudits[0], system.qudits[1]
    compiled = pulse.compile(idle_at_syncs, quantum_system=system)
    fills = {"drive": early, "none": None, "wait": wait_only}
    cases = []
    for edge, fill, threshold, enabled in (
        ("interior", "drive", 80, False),
        ("interior", "drive", 81, False),
        ("interior", "none", 80, False),
        ("interior", "wait", 80, False),
        ("leading", "drive", 80, False),
        ("leading", "drive", 80, True),
        ("trailing", "drive", 80, False),
        ("trailing", "drive", 80, True),
    ):
        leading, trailing = edge == "leading", edge == "trailing"
        program = compiled.replace_idle(
            pulse.IdleReplacement(
                fills[fill],
                threshold=threshold,
                qudits=[first],
                leading=enabled and leading,
                trailing=enabled and trailing,
            )
        ).lower(first, second, int(leading), int(trailing))
        cases.append(
            {
                "edge": edge,
                "fill": fill,
                "threshold": threshold,
                "enabled": enabled,
                "windows": [
                    [window.start, window.end, window.result] for window in program.idle_windows
                ],
                "pulses": drive_times(program),
            }
        )
    return cases


def fixture():
    path = ROOT / "docs/tutorials/scripts/idle_replacement.py"
    source = path.read_text()
    scope = {"__file__": str(path), "__name__": "idle_replacement"}
    exec(compile(source.split('print(f"no fill:', 1)[0], str(path), "exec"), scope)
    fills = source.split("# %% Filling it with echoes\n", 1)[1]
    exec(compile(fills.split("for count in (1, 2, 4):", 1)[0], str(path), "exec"), scope)
    system = scope["system"]
    d5, z2 = scope["d5"], scope["z2"]
    carriers = (d5.index, z2.index)
    active = set(carriers)
    frequencies = layout_frequencies(system._description, carriers)
    counts = []
    for count in (0, 1, 2, 4):
        fill = scope["evenly_spaced"](count) if count else None
        rule = pulse.IdleReplacement(fill, threshold=160 * pulse.ns, qudits=[d5])
        compiled = scope["compiled"].replace_idle(rule)
        cases = []
        for flip in (0, 1):
            for quarter in (0, 1):
                program = compiled.lower(d5, z2, flip, quarter)
                result = pulse.simulate(program, dt_ns=0.02, levels=2)
                cases.append(
                    {
                        "flip": flip,
                        "quarter": quarter,
                        "excited": result.level_populations(d5)[1],
                        "windows": [
                            [window.qudit, window.start, window.end, window.filled]
                            for window in program.idle_windows
                        ],
                        "pulses": [
                            [event.kind, event.qudit, event.start_cycles, event.duration_cycles]
                            for event in program.schedule
                            if event.kind in ("drive", "readout")
                        ],
                    }
                )
        populations = [case["excited"] for case in cases]
        phase = [
            math.atan2(2 * sine - 1, 2 * cosine - 1)
            for cosine, sine in (populations[:2], populations[2:])
        ]
        counts.append(
            {
                "count": count,
                "cases": cases,
                "phase_degrees": math.degrees(math.remainder(phase[1] - phase[0], math.tau)),
            }
        )
    return {
        "carriers": carriers,
        "flip_cycles": scope["flip_cycles"],
        "frequency_hz": [frequencies.get(q, system.physical_qudits[q]._frame_hz) for q in carriers],
        "drive_scale": [system.drive_amplitude_scale(q) for q in carriers],
        "t1_ns": [system.physical_qudits[q].t1_us * 1000 for q in carriers],
        "t2_ns": [system.physical_qudits[q].t2_star_us * 1000 for q in carriers],
        "thermal": [system.physical_qudits[q].thermal_population for q in carriers],
        "couplings": [
            {"carriers": coupling.qudits, "strength_hz": coupling.strength_hz}
            for coupling in system.couplings
            if active.issuperset(coupling.qudits)
        ],
        "static_zz": [
            {"carriers": term.qudits, "rate_hz": term.rate_hz}
            for term in system.residual_zz
            if active.issuperset(term.qudits)
        ],
        "resonator": _resonator(system._description, z2.index),
        "chi_hz": system.readout_crosstalk[0].chi_hz,
        "counts": counts,
        "rule_batches": rule_batches(system),
        "shared_gap_cases": shared_gap_cases(system),
        "sync_cases": sync_cases(system),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = json.dumps(fixture(), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        if GOLDEN.read_text() != output:
            raise SystemExit(f"{GOLDEN.name} differs from the Python idle replacement tutorial")
    else:
        GOLDEN.write_text(output)
