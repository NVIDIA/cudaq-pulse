# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Error detection: kernels with mistakes, and what the compiler says.

The kernel frontend rebinds every line and tone it advances, and the
schedule places each operation after the one before it on its line, so a
line consumed twice or a drive that starts before its predecessor ends
cannot be written as a ``@pulse.kernel``. What a kernel can get wrong, the
compiler refuses with a message that names the mistake and its fix:

  - A waveform that lasts no cycle, or a negative number of them
  - A wait of negative length
  - An amplitude that is not a finite number
  - A loop that states a period shorter than its round
  - A program longer than its controller can run
"""

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, gaussian, get_drive_line, square, wait


@pulse.kernel
def zero_length(q):
    drive(get_drive_line(q), gaussian(0 * pulse.ns, 0.1, 5 * pulse.ns))


@pulse.kernel
def negative_width(q):
    drive(get_drive_line(q), square(-8, 0.1))


@pulse.kernel
def negative_wait(q):
    line = get_drive_line(q)
    wait(line, -4)
    drive(line, square(8, 0.1))


@pulse.kernel
def not_finite(q):
    drive(get_drive_line(q), square(16, float("nan")))


@pulse.kernel(unroll_threshold=0)
def short_period(q):
    line = get_drive_line(q)
    for _ in range(3):
        pulse.round_period(16)
        drive(line, square(40, 0.1))


@pulse.kernel
def too_long(q):
    drive(get_drive_line(q), square(4000, 0.1))


def check(kernel, **options) -> str:
    """What compiling *kernel* on qudit 0 says: the error, or that it compiled."""
    try:
        pulse.compile(kernel, quantum_system=qs, **options).lower(qs.qudits[0])
    except pulse.CompilationError as error:
        return str(error)
    return "compiled"


def main():
    for kernel in (zero_length, negative_width, negative_wait, not_finite, short_period):
        print(f"=== {kernel.__name__} ===")
        print(check(kernel))
        print()

    # A controller that runs programs of at most 1000 ns (2000 cycles).
    short = pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=2.0, max_program_duration=1000)]
    )
    print("=== too_long, on a controller of 1000 ns programs ===")
    print(check(too_long, control_system=short))


if __name__ == "__main__":
    qs = pulse.quantum_system("transmon_surface17")
    main()
