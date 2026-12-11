#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Simulation scaling benchmark: the wall time of ``pulse.simulate``.

Simulates one program on the CPU backend at growing sizes and prints the
median wall time of ``--repeats`` runs for each, against the four things
that decide what a simulation costs:

- the number of qudits, which are neighbours of a ``transmon_lattice``, so
  that their couplings count,
- the levels per qudit,
- the length of the program, as the number of drive rounds it plays,
- the shots, for a program that measures and branches on the answer.

The program is the same in every row: a pi pulse on every line, the rounds,
then a readout of the first qudit and the same pulse again on the first line
if the answer is 1, so that a sampled shot has a branch to take and most of
them take it. ``--qudits``, ``--levels``, ``--rounds`` and ``--shots``
choose the values of each sweep, and each sweep varies one of them and holds
the rest.

Every row is measured at one integration step, ``--dt-ns``, which is passed
to ``simulate`` rather than left to the library's default: the default step
shortens with the fastest frequency the program holds, and that frequency
moves with the size measured, so a default step would compare rows that
differ in the step as well as in the size.

What the rows show is the shape to read. At a fixed step the time grows
linearly with the program's rounds, and it grows with the state the
simulation carries, a density matrix of ``levels**(2 x qudits)`` entries.
Sampling adds a cost per shot on top of the integration, small beside it at
these sizes. No machine's timings are quoted here, and nothing is gated:
this measures, it does not fail a build.

Usage:
  python benchmarks/simulation/simulate_scaling.py [--repeats N] [--dt-ns NS] [--json]
  python benchmarks/simulation/simulate_scaling.py --qudits 1 2 --levels 2 3 --rounds 10 20 --shots 10 100
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from typing import Any

import cudaq_pulse as pulse

#: The quantum system the sweeps simulate on: neighbouring qudits, so that a
#: second and third qudit bring a coupling with them.
_SYSTEM = "transmon_lattice:3"

#: The pulse each round plays on every line: a pi pulse, so that the readout
#: answers 1 and the branch on it is taken.
_PULSE_NS = 20
_AMPLITUDE = math.pi / _PULSE_NS

#: The readout that ends the program, which the shots sample.
_READOUT_NS = 200
_READOUT_AMPLITUDE = 0.05


@pulse.kernel
def program(qudits, rounds: int):
    """A pi pulse on every line, *rounds* times, then a readout of the first
    qudit and the pulse again on the first line if the answer is 1."""
    lines = []
    for qudit in qudits:
        lines.append(get_drive_line(qudit))
    envelope = square(_PULSE_NS * pulse.ns, _AMPLITUDE)
    for _ in range(rounds):
        for line in lines:
            drive(line, envelope)
    readout_line = get_readout_line(qudits[0])
    sync(*lines, readout_line)
    answer = readout(readout_line, square(_READOUT_NS * pulse.ns, _READOUT_AMPLITUDE))
    sync(*lines, readout_line)
    if answer:
        drive(lines[0], envelope)


def measure(
    qudits: int,
    rounds: int,
    *,
    levels: int,
    shots: int | None,
    repeats: int,
    dt_ns: float,
) -> dict[str, Any]:
    """The median wall time in ms of *repeats* simulations, and the row that
    describes them."""
    options: dict[str, Any] = {"levels": levels, "dt_ns": dt_ns}
    if shots is not None:
        options["shots_count"] = shots
        # The branch is taken per shot, so what the shots cost is the branch.
        options["branches"] = "sampled"
    qudit_list = pulse.quantum_system(_SYSTEM).qudits[:qudits]
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = pulse.simulate(program, qudit_list, rounds, **options)
        samples.append((time.perf_counter() - start) * 1e3)
    assert result is not None
    return {
        "qudits": qudits,
        "rounds": rounds,
        "levels": levels,
        "shots": shots,
        "dt_ns": dt_ns,
        "t_end_ns": result.times_ns[-1],
        "time_ms": round(statistics.median(samples), 3),
    }


def sweep(
    sizes: list[int],
    *,
    key: str,
    qudits: int,
    levels: int,
    rounds: int,
    shots: int | None,
    repeats: int,
    dt_ns: float,
) -> list[dict[str, Any]]:
    """The time at each of *sizes*, which sets the one of qudits, levels,
    rounds or shots that *key* names; the other three stay as given."""
    rows = []
    for size in sizes:
        settings: dict[str, Any] = {
            "qudits": qudits,
            "levels": levels,
            "rounds": rounds,
            "shots": shots,
        }
        settings[key] = size
        rows.append(measure(repeats=repeats, dt_ns=dt_ns, **settings))
    return rows


def _print_sweep(title: str, column: str, key: str, rows: list[dict[str, Any]]) -> None:
    """One table: the size each row measures, then what it cost."""
    print(f"\n  {title}")
    print(f"  {column:>8s}  {'t_end (ns)':>10s}  {'dt (ns)':>7s}  {'Time (ms)':>9s}")
    print(f"  {'-' * 8:>8s}  {'-' * 10:>10s}  {'-' * 7:>7s}  {'-' * 9:>9s}")
    for row in rows:
        print(
            f"  {row[key]:8d}  {row['t_end_ns']:10.1f}  {row['dt_ns']:7.3g}  {row['time_ms']:9.2f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=3, help="runs per row, of which the median")
    parser.add_argument("--dt-ns", type=float, default=0.05, help="the integration step, in ns")
    parser.add_argument("--qudits", type=int, nargs="+", default=[1, 2, 3], help="qudit counts")
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4], help="levels per qudit")
    parser.add_argument(
        "--rounds", type=int, nargs="+", default=[10, 20, 40, 80], help="drive rounds"
    )
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 10, 100, 1000], help="shots")
    parser.add_argument("--json", action="store_true", help="one JSON object instead of the tables")
    args = parser.parse_args()

    system = pulse.quantum_system(_SYSTEM)
    if any(n < 1 or n > len(system.qudits) for n in args.qudits):
        parser.error(f"--qudits must be between 1 and {len(system.qudits)}")
    if any(n < 2 for n in args.levels):
        parser.error("--levels must be at least 2")
    if any(n < 1 for n in args.rounds):
        parser.error("--rounds must be at least 1")
    if any(n < 1 for n in args.shots):
        parser.error("--shots must be at least 1")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if not args.dt_ns > 0:
        parser.error("--dt-ns must be positive")

    # The first simulation of a process pays for the trace and the compile
    # that every later one reuses, so it is run and dropped before any row.
    measure(1, 1, levels=2, shots=None, repeats=1, dt_ns=args.dt_ns)

    levels = 3
    # The levels sweep runs on two qudits whenever the qudit sweep goes that
    # far: one qudit's state is too small for the levels to show beside it.
    level_qudits = min(2, max(args.qudits))
    common: dict[str, Any] = {"repeats": args.repeats, "dt_ns": args.dt_ns}
    sweeps = {
        "qudits": sweep(
            args.qudits, key="qudits", qudits=1, levels=levels, rounds=1, shots=None, **common
        ),
        "levels": sweep(
            args.levels,
            key="levels",
            qudits=level_qudits,
            levels=levels,
            rounds=1,
            shots=None,
            **common,
        ),
        "rounds": sweep(
            args.rounds, key="rounds", qudits=1, levels=levels, rounds=1, shots=None, **common
        ),
        "shots": sweep(
            args.shots, key="shots", qudits=1, levels=levels, rounds=1, shots=1, **common
        ),
    }

    if args.json:
        print(
            json.dumps(
                {
                    "repeats": args.repeats,
                    "dt_ns": args.dt_ns,
                    "system": _SYSTEM,
                    "sweeps": sweeps,
                }
            )
        )
        return 0

    print(f"  CPU simulation, median of {args.repeats} runs at dt = {args.dt_ns:g} ns")
    _print_sweep(
        "Time against the number of qudits, at 3 levels and one round",
        "Qudits",
        "qudits",
        sweeps["qudits"],
    )
    _print_sweep(
        f"Time against the levels per qudit, on {level_qudits} qudit"
        f"{'' if level_qudits == 1 else 's'} and one round",
        "Levels",
        "levels",
        sweeps["levels"],
    )
    _print_sweep(
        "Time against the program's length, one qudit at 3 levels",
        "Rounds",
        "rounds",
        sweeps["rounds"],
    )
    _print_sweep(
        "Time against the shots, one qudit at 3 levels and one round",
        "Shots",
        "shots",
        sweeps["shots"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
