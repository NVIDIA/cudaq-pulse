#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QEC scaling benchmark: compile time of one syndrome-extraction cycle.

Compiles one syndrome-extraction cycle of the rotated surface code at
several odd distances, with the default pass pipeline and schedule, and
prints each stage's time (trace, module build, passes, schedule) and its
growth relative to the smallest distance, next to the growth in qudits and
operations.

The cycle is the standard one (Fowler et al., Phys. Rev. A 86, 032324
(2012); the step order of Tomita and Svore, Phys. Rev. A 90, 062320
(2014)): d^2 data qudits and d^2 - 1 ancillas, one per stabilizer
(weight 4 in the bulk, weight 2 on the boundary). Every X-check ancilla
gets a Hadamard; four steps of CNOTs follow, all stabilizers in parallel,
X checks visiting their data qudits in the order NW, NE, SW, SE and Z
checks in the order NW, SW, NE, SE; the X-check ancillas get their second
Hadamard and every ancilla is read out. A CNOT is an echoed
cross-resonance sequence (two cross-resonance pulses on the control's
drive line at the target's tone around an X pulse, and two SX pulses on
the target); a Hadamard is an SX pulse between two phase shifts of the
tone. The amplitudes and durations are fixed, uncalibrated values: the
benchmark measures compilation, and simulates nothing.

``--code gross`` compiles a cycle of the [[144,12,12]] bivariate bicycle
("gross") code instead (Bravyi et al., Nature 627, 778 (2024)): 144 data
qudits, 72 X and 72 Z checks of weight 6. Its CNOTs run in twelve steps,
the six terms of the Z checks and then the six terms of the X checks, each
step one CNOT per check in parallel. That order measures every stabilizer;
it is not the depth-7 interleaved order of the paper.

Usage:
  python benchmarks/simulation/qec_scaling.py [--distances D ...] [--repeats N]
  python benchmarks/simulation/qec_scaling.py --code gross [--repeats N]
"""

from __future__ import annotations

import argparse
import statistics
from typing import Any

import cudaq_pulse as pulse


def _device(frequencies: dict[int, float]) -> pulse.QuantumSystem:
    """A quantum system with these drive frequencies, indexed by qudit."""
    from cudaq_pulse.quantum_systems import PhysicalQudit

    qudits = {
        q: PhysicalQudit(q, f, 50.0, 30.0, anharmonicity_hz=-300e6) for q, f in frequencies.items()
    }
    return pulse.quantum_system(name="bench", qudits=qudits)


_STAGES = ("trace_ms", "ffi_ms", "passes_ms", "schedule_ms", "total_ms")

# One step of a cycle: the (control, target) qudits of the CNOTs it plays
# together.
Step = list[tuple[int, int]]


def _extraction_cycle(
    qudit_count: int, x_ancillas: list[int], steps: list[Step], ancillas: list[int]
) -> pulse.Kernel[Any]:
    """One syndrome-extraction cycle: a Hadamard on each of *x_ancillas*,
    the CNOTs of each of *steps* in parallel, the second Hadamards, and a
    readout of every one of *ancillas*."""
    step_count = len(steps)

    @pulse.kernel
    def cycle(qudits):
        sx = drag(20 * pulse.ns, 0.025, 5 * pulse.ns, 0.25 * pulse.ns)
        x = drag(20 * pulse.ns, 0.047, 5 * pulse.ns, 0.25 * pulse.ns)
        cr = gaussian_square(100 * pulse.ns, 0.10, 5 * pulse.ns, 80 * pulse.ns)
        cr_back = gaussian_square(100 * pulse.ns, -0.10, 5 * pulse.ns, 80 * pulse.ns)
        measurement = square(400 * pulse.ns, 0.05)

        lines = []
        for q in range(qudit_count):
            lines.append(get_drive_line(qudits[q]))

        for half in range(2):
            # A Hadamard on every X-check ancilla, before and after the CNOTs.
            for a in x_ancillas:
                shift_phase(lines[a].tone, 1.5708)
                drive(lines[a], sx)
                shift_phase(lines[a].tone, 1.5708)
            if half == 0:
                for s in range(step_count):
                    sync(*lines)
                    for control, target in steps[s]:
                        # CNOT: echoed cross-resonance.
                        sync(lines[control], lines[target])
                        drive(lines[target], sx)
                        drive(lines[control], cr, tone=lines[target].tone)
                        drive(lines[control], x)
                        drive(lines[control], cr_back, tone=lines[target].tone)
                        drive(lines[target], sx)
                sync(*lines)

        for a in ancillas:
            readout_line = get_readout_line(qudits[a])
            sync(lines[a], readout_line)
            readout(readout_line, measurement)

    return cycle


def surface_code_checks(d: int) -> list[tuple[str, list[int | None]]]:
    """The stabilizers of the rotated surface code of odd distance *d*:
    each is ("X" or "Z", its data qudits at NW, NE, SW, SE, ``None`` where
    the boundary cuts one off). Data qudit (row, column) is row * d + column.

    A stabilizer sits at each corner (r, c) shared by data qudits (r - 1,
    c - 1), (r - 1, c), (r, c - 1) and (r, c): X where r + c is even. The
    top and bottom boundaries keep their X stabilizers and the left and
    right ones their Z stabilizers, d^2 - 1 in all."""
    checks: list[tuple[str, list[int | None]]] = []
    for r in range(d + 1):
        for c in range(d + 1):
            kind = "X" if (r + c) % 2 == 0 else "Z"
            inside_rows, inside_columns = 0 < r < d, 0 < c < d
            if not (
                (inside_rows and inside_columns)
                or (inside_columns and kind == "X")
                or (inside_rows and kind == "Z")
            ):
                continue
            corners = [(r - 1, c - 1), (r - 1, c), (r, c - 1), (r, c)]
            checks.append(
                (kind, [i * d + j if 0 <= i < d and 0 <= j < d else None for i, j in corners])
            )
    return checks


def surface_code_steps(d: int) -> tuple[list[int], list[Step], list[int]]:
    """(the X-check ancillas, the four steps of CNOTs, every ancilla) of
    one cycle. Ancilla k is qudit d^2 + k. An X check's ancilla controls
    its data qudits in the order NW, NE, SW, SE; a Z check's data qudits
    control its ancilla in the order NW, SW, NE, SE."""
    checks = surface_code_checks(d)
    steps: list[Step] = [[], [], [], []]
    x_ancillas = []
    for k, (kind, corners) in enumerate(checks):
        ancilla = d * d + k
        if kind == "X":
            x_ancillas.append(ancilla)
        order = (0, 1, 2, 3) if kind == "X" else (0, 2, 1, 3)
        for step, corner in enumerate(order):
            data = corners[corner]
            if data is not None:
                steps[step].append((ancilla, data) if kind == "X" else (data, ancilla))
    return x_ancillas, steps, [d * d + k for k in range(len(checks))]


def surface_code_cycle(d: int) -> tuple[pulse.Kernel[Any], int]:
    """One syndrome-extraction cycle of the rotated surface code of odd
    distance *d*, and its number of qudits, 2 d^2 - 1."""
    x_ancillas, steps, ancillas = surface_code_steps(d)
    qudit_count = 2 * d * d - 1
    return _extraction_cycle(qudit_count, x_ancillas, steps, ancillas), qudit_count


# The gross code: l = 12, m = 6, A = x^3 + y + y^2, B = y^3 + x + x^2, as
# (power of x, power of y) for x = S_l (x) I_m and y = I_l (x) S_m.
_GROSS_L, _GROSS_M = 12, 6
_GROSS_A = ((3, 0), (0, 1), (0, 2))
_GROSS_B = ((0, 3), (1, 0), (2, 0))


def _gross_code_terms() -> tuple[list[list[int]], list[list[int]]]:
    """Per X check and per Z check, its six data qudits term by term: the
    three terms of A then of B on an X check (a row of H_X = [A|B]), of B^T
    then of A^T on a Z check (a row of H_Z = [B^T|A^T]). Data qudit (block,
    a, b) is block * 72 + a * 6 + b."""
    lx, my = _GROSS_L, _GROSS_M

    def support(
        a: int, b: int, terms: tuple[tuple[int, int], ...], sign: int, block: int
    ) -> list[int]:
        return [
            block * lx * my + ((a + sign * p) % lx) * my + (b + sign * q) % my for p, q in terms
        ]

    x_checks = []
    z_checks = []
    for a in range(lx):
        for b in range(my):
            x_checks.append(support(a, b, _GROSS_A, 1, 0) + support(a, b, _GROSS_B, 1, 1))
            z_checks.append(support(a, b, _GROSS_B, -1, 0) + support(a, b, _GROSS_A, -1, 1))
    return x_checks, z_checks


def gross_code_checks() -> tuple[list[list[int]], list[list[int]]]:
    """The data qudits of each X check and each Z check of the [[144,12,12]]
    bivariate bicycle code: 144 data qudits, 72 X and 72 Z checks of
    weight 6."""
    x_checks, z_checks = _gross_code_terms()
    return [sorted(row) for row in x_checks], [sorted(row) for row in z_checks]


def gross_code_steps() -> tuple[list[int], list[Step], list[int]]:
    """(the X-check ancillas, the twelve steps of CNOTs, every ancilla) of
    one cycle of the gross code. X check k is qudit 144 + k and Z check k
    qudit 216 + k. Each step plays one term of one kind of check for all 72
    checks: a term is a permutation, so no qudit is in two CNOTs of a step.
    The six steps of the Z checks (data controls ancilla) come first, then
    the six of the X checks (ancilla controls data)."""
    x_checks, z_checks = _gross_code_terms()
    data_count = 2 * _GROSS_L * _GROSS_M
    steps: list[Step] = []
    for term in range(6):
        steps.append([(row[term], data_count + 72 + k) for k, row in enumerate(z_checks)])
    for term in range(6):
        steps.append([(data_count + k, row[term]) for k, row in enumerate(x_checks)])
    x_ancillas = [data_count + k for k in range(72)]
    return x_ancillas, steps, [data_count + k for k in range(144)]


def gross_code_cycle() -> tuple[pulse.Kernel[Any], int]:
    """One syndrome-extraction cycle of the [[144,12,12]] bivariate bicycle
    code, and its number of qudits: 144 data qudits and 144 check qudits.
    Any two qudits may couple."""
    x_ancillas, steps, ancillas = gross_code_steps()
    qudit_count = 4 * _GROSS_L * _GROSS_M
    return _extraction_cycle(qudit_count, x_ancillas, steps, ancillas), qudit_count


def _bench(
    kernel: pulse.Kernel[Any], qudit_count: int, repeats: int
) -> tuple[int, int, dict[str, float]]:
    quantum_system = _device({q: 5.0e9 + 0.05e9 * (q % 8) for q in range(qudit_count)})

    def compile_once() -> pulse.ScheduledKernel:
        # A fresh compiled kernel holds no specializations: this compiles.
        return pulse.compile(kernel, quantum_system=quantum_system).lower(
            quantum_system.qudits[:qudit_count]
        )

    op_count = compile_once().metrics.op_count
    samples: dict[str, list[float]] = {stage: [] for stage in _STAGES}
    for _ in range(repeats):
        metrics = compile_once().metrics
        for stage in _STAGES:
            samples[stage].append(getattr(metrics, stage))
    return qudit_count, op_count, {stage: statistics.median(xs) for stage, xs in samples.items()}


def bench(d: int, repeats: int) -> tuple[int, int, dict[str, float]]:
    return _bench(*surface_code_cycle(d), repeats)


def bench_gross(repeats: int) -> tuple[int, int, dict[str, float]]:
    return _bench(*gross_code_cycle(), repeats)


def _print_header() -> None:
    labels = ("Trace", "Build", "Passes", "Sched", "Total")
    print(
        f"  {'d':>3s}  {'Qubits':>7s}  {'Ops':>7s}"
        + "".join(f"  {s + ' (ms)':>11s}" for s in labels)
    )
    print(f"  {'---':>3s}  {'-' * 7:>7s}  {'-' * 7:>7s}" + f"  {'-' * 11}" * len(labels))


def _print_row(d: int, qudit_count: int, op_count: int, stages: dict[str, float]) -> None:
    print(
        f"  {d:3d}  {qudit_count:7d}  {op_count:7d}"
        + "".join(f"  {stages[s]:11.2f}" for s in _STAGES)
    )


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="QEC compile-time scaling benchmark")
    parser.add_argument("--code", choices=("surface", "gross"), default="surface")
    parser.add_argument("--distances", type=int, nargs="+")
    parser.add_argument("--repeats", type=_positive_int, default=3)
    args = parser.parse_args()

    if args.code == "gross":
        if args.distances is not None:
            parser.error("--distances is for the surface code; the gross code has distance 12")
        print("  [[144,12,12]] bivariate bicycle (gross) code")
        _print_header()
        _print_row(12, *bench_gross(args.repeats))
        return

    distances = args.distances or [3, 5, 7, 9, 11, 15, 21]
    if any(d < 3 or d % 2 == 0 for d in distances):
        parser.error("distances must be odd and at least 3")

    _print_header()
    rows = []
    for d in sorted(distances):
        qudit_count, op_count, stages = bench(d, args.repeats)
        rows.append((d, qudit_count, op_count, stages["total_ms"]))
        _print_row(d, qudit_count, op_count, stages)

    base_d, base_q, base_ops, base_t = rows[0]
    print(f"\n  Scaling relative to d={base_d} ({base_q} qubits, {base_ops} ops, {base_t:.2f} ms):")
    print(
        f"  {'d':>3s}  {'Qubits':>7s}  {'Q ratio':>8s}  {'Ops':>7s}  {'Op ratio':>9s}  {'Time ratio':>10s}"
    )
    print(
        f"  {'---':>3s}  {'-------':>7s}  {'--------':>8s}  {'-------':>7s}  {'---------':>9s}  {'----------':>10s}"
    )
    for d, nq, nops, t in rows:
        print(
            f"  {d:3d}  {nq:7d}  {nq / base_q:8.1f}x  {nops:7d}  {nops / base_ops:9.1f}x  {t / base_t:10.1f}x"
        )


if __name__ == "__main__":
    main()
