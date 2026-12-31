#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweep benchmark: one swept ``pulse.simulate`` against a loop of single ones.

Simulates a Rabi kernel over ``--members`` amplitudes, or a Ramsey kernel
over as many waits, twice: as a Python loop of one ``pulse.simulate`` per
value, and as one call with the array of values, whose members run stacked
on the CPU backend. Each is timed ``--repeats`` times, with the propagator
cache cleared before each run, and the best time kept. The rows print both
times and the loop's time over the sweep's, and check that the two give the
same density matrices to the integrator's tolerance. For ``2q-expect`` the
benchmark also checks the returned expectation values.

``--registers`` picks the registers, from qudits of ``transmon_surface17``
driven together: ``1q`` (the Rabi kernel of the getting-started page, 3
levels, dimension 3, the default step), ``2q-2l`` (2 qubits of 2 levels,
dimension 4), ``2q`` (dimension 9), ``3q-2l`` (dimension 8) and ``3q``
(3 qutrits, dimension 27) sweep an amplitude, and ``2q-wait`` (dimension 9)
the wait of a Ramsey sequence, up to 1 us. The registers past dimension 4
are simulated with ``dt_ns=0.05``: without it, their steps adapt to each
member's state and the members run one by one. Compare ``2q`` with
``2q-expect`` to time the same drives with and without a final expectation
of the first qudit's photon number.

Only the ratio is meant to be read: no machine's timings are quoted, and
nothing is gated. This measures, it does not fail a build (unless the two
disagree).

Usage:
  python benchmarks/simulation/sweep_batching.py [--members 41 401] [--repeats 3]
      [--registers 1q 2q-2l 2q 2q-expect 3q-2l 3q 2q-wait] [--json]
"""

from __future__ import annotations

import argparse
import json
import time

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.ops import expectation
from cudaq_pulse.runtime import _propagate


@pulse.kernel
def rabi(qudit, amplitude: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = gaussian(duration=32 * pulse.ns, amplitude=amplitude, sigma=8 * pulse.ns)
    drive(drive_line, flip)
    sync(drive_line, readout_line)
    return readout(readout_line, square(300 * pulse.ns, 0.05))


@pulse.kernel
def rabi_pair(first, second, amplitude: float):
    drive(get_drive_line(first), gaussian(24 * pulse.ns, amplitude, 6 * pulse.ns))
    drive(get_drive_line(second), gaussian(24 * pulse.ns, 0.5 * amplitude, 6 * pulse.ns))


def _number(op):
    return op.conj().T @ op


@pulse.kernel
def rabi_pair_expect(first, second, amplitude: float):
    rabi_pair(first, second, amplitude)
    return expectation(first, _number)


@pulse.kernel
def rabi_three(first, second, third, amplitude: float):
    drive(get_drive_line(first), gaussian(24 * pulse.ns, amplitude, 6 * pulse.ns))
    drive(get_drive_line(second), gaussian(24 * pulse.ns, 0.5 * amplitude, 6 * pulse.ns))
    drive(get_drive_line(third), gaussian(24 * pulse.ns, 0.25 * amplitude, 6 * pulse.ns))


@pulse.kernel
def ramsey_pair(first, second, wait_ns: float):
    lines = get_drive_line(first), get_drive_line(second)
    half = gaussian(32 * pulse.ns, 0.08, 8 * pulse.ns)
    for line in lines:
        drive(line, half)
        wait(line, wait_ns * pulse.ns)
        drive(line, half)


def _amplitudes(members: int) -> np.ndarray:
    return np.linspace(0.0, 0.4, members)


def _waits(members: int) -> np.ndarray:
    """Whole numbers of ns."""
    return np.linspace(0.0, 1000.0, members).round()


# Each register: its kernel, its number of qudits, simulate's options, and
# the values that a sweep of a number of members takes.
_REGISTERS = {
    "1q": (rabi, 1, {}, _amplitudes),
    "2q-2l": (rabi_pair, 2, {"levels": 2}, _amplitudes),
    "2q": (rabi_pair, 2, {"dt_ns": 0.05}, _amplitudes),
    "2q-expect": (rabi_pair_expect, 2, {"dt_ns": 0.05}, _amplitudes),
    "3q-2l": (rabi_three, 3, {"levels": 2, "dt_ns": 0.05}, _amplitudes),
    "3q": (rabi_three, 3, {"dt_ns": 0.05}, _amplitudes),
    "2q-wait": (ramsey_pair, 2, {"dt_ns": 0.05}, _waits),
}


def _best(run, repeats: int) -> tuple[float, object]:
    best, result = float("inf"), None
    for _ in range(repeats):
        _propagate.clear_cache()
        start = time.perf_counter()
        result = run()
        best = min(best, time.perf_counter() - start)
    return best, result


def _row(kernel, held: tuple, options: dict, values: np.ndarray, repeats: int) -> dict:
    """The loop's and the sweep's best times over *values*."""
    loop_s, looped = _best(
        lambda: [pulse.simulate(kernel, *held, x, **options) for x in values], repeats
    )
    sweep_s, swept = _best(lambda: pulse.simulate(kernel, *held, values, **options), repeats)
    each = np.array([r.density_matrix for r in looped])
    difference = float(np.abs(swept.density_matrix - each).max())
    assert difference < 1e-9, f"the sweep differs from the loop by {difference:.1e}"
    if kernel is rabi_pair_expect:
        np.testing.assert_allclose(
            swept.returned,
            [r.returned for r in looped],
            atol=1e-12,
            rtol=0,
            equal_nan=False,
            strict=True,
        )
    return {
        "dimension": int(np.prod(swept.dims)),
        "members": len(values),
        "loop_s": loop_s,
        "sweep_s": sweep_s,
        "loop_over_sweep": loop_s / sweep_s,
        "max_difference": difference,
    }


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="A swept pulse.simulate against a loop of single ones",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--members",
        type=_positive_int,
        nargs="+",
        default=[41, 401],
        help="Numbers of values to sweep, one row each.",
    )
    parser.add_argument(
        "--repeats",
        type=_positive_int,
        default=3,
        help="Timed runs of each; the best is kept.",
    )
    parser.add_argument(
        "--registers",
        nargs="+",
        choices=list(_REGISTERS),
        default=["1q"],
        help="Registers to sweep on, one row per register and number of members.",
    )
    parser.add_argument(
        "--json", action="store_true", default=False, help="Print the rows as JSON."
    )
    args = parser.parse_args()

    qudits = pulse.quantum_system("transmon_surface17").qudits
    rows = []
    for register in args.registers:
        kernel, count, options, values = _REGISTERS[register]
        held = tuple(qudits[i] for i in range(count))
        # Compiled and warmed before any timing.
        pulse.simulate(kernel, *held, float(values(3)[1]), **options)
        for members in args.members:
            row = _row(kernel, held, options, values(members), args.repeats)
            rows.append({"register": register, **row})
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(
        f"{'register':>9} {'dim':>4} {'members':>8} {'loop (s)':>10} {'sweep (s)':>10}"
        f" {'loop / sweep':>13} {'max |diff|':>11}"
    )
    for row in rows:
        print(
            f"{row['register']:>9} {row['dimension']:4d} {row['members']:8d}"
            f" {row['loop_s']:10.3f} {row['sweep_s']:10.3f}"
            f" {row['loop_over_sweep']:12.2f}x {row['max_difference']:11.1e}"
        )


if __name__ == "__main__":
    main()
