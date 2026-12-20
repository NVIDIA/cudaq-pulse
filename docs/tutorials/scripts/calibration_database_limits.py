# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gates on a Controller's Limits and Grids: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_limits.html

Generated from docs/tutorials/calibration_database_limits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The device's gates
import cudaq_pulse as pulse
from cudaq_pulse import Qudit
from cudaq_pulse.ops import drive, get_drive_line, square, wait


@pulse.kernel
def x(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def both(amplitude: float, a: Qudit, b: Qudit):
    drive(get_drive_line(a), square(40, amplitude))
    drive(get_drive_line(b), square(40, amplitude))


STATE = "#pulse.schedule_state<timed>"
DRIVE = "!pulse.drive_line, !pulse.tone"
LATE_GATE = f"""module {{
  func.func @late(%amp: f64, %q: !pulse.qudit)
      attributes {{pulse.schedule_state = {STATE}}} {{
    %n = arith.constant 16 : i64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
    %e, %f = pulse.drive %d, %w, %t
        <{{duration_cycles = 16 : i64, start_cycles = 1 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
    return
  }}
}}"""

device = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": x, "both": both, "late": LATE_GATE}
)
print(device.clock_ghz)

# Prints:
#   2.0


# %% Fewer drives at once
SHOT = f"""module attributes {{pulse.param_names = ["amp"]}} {{
  func.func @shot(%amp: f64, %q0: !pulse.qudit, %q1: !pulse.qudit) {{
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DRIVE})
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DRIVE})
    %a:4 = pulse.call @both(%amp, %d0, %t0, %d1, %t1)
        : (f64, {DRIVE}, {DRIVE}) -> ({DRIVE}, {DRIVE})
    %b:2 = pulse.call @x(%amp, %a#2, %a#3)
        : (f64, {DRIVE}) -> ({DRIVE})
    return
  }}
}}"""


def load(text, control_system=None, schedule="asap"):
    return pulse.load(
        text,
        entry="shot",
        qudits=device.qudits[:2],
        control_system=control_system,
        schedule=schedule,
        values={"amp": 0.25},
    )


def show(program):
    for event in sorted(
        program.schedule, key=lambda e: (e.start_cycles, e.qudit)
    ):
        print(event.kind, event.qudit, event.start_cycles,
              event.duration_cycles)


show(load(SHOT))

# Prints:
#   drive 0 0 40
#   drive 1 0 40
#   drive 1 40 40


one_drive = pulse.ControlSystem(
    max_concurrent_drives=1, max_concurrent_readouts=1
)
show(load(SHOT, one_drive, schedule="rcp"))

# Prints:
#   drive 0 0 40
#   drive 1 40 40
#   drive 1 80 40


# %% A coarser grid
LATE = SHOT.replace(
    "%a:4 = pulse.call @both(%amp, %d0, %t0, %d1, %t1)\n"
    f"        : (f64, {DRIVE}, {DRIVE}) -> ({DRIVE}, {DRIVE})",
    "%a:2 = pulse.call @late(%amp, %d0, %t0)\n"
    f"        : (f64, {DRIVE}) -> ({DRIVE})",
).replace("@x(%amp, %a#2, %a#3)", "@x(%amp, %a#0, %a#1)")


def one_controller(clock_ghz):
    return pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=clock_ghz)]
    )


show(load(LATE, one_controller(2.0)))

# Prints:
#   drive 0 1 16
#   drive 0 17 40


show(load(LATE, one_controller(1.0)))

# Prints:
#   drive 0 2 16
#   drive 0 18 40


@pulse.kernel
def late(amplitude: float, q: Qudit):
    line = get_drive_line(q)
    wait(line, 1)
    drive(line, square(16, amplitude))


waited = device.replace(
    mlir_definitions={**device.mlir_definitions, "late": late}
)
kept = pulse.load(
    LATE,
    entry="shot",
    qudits=waited.qudits[:2],
    control_system=one_controller(1.0),
    schedule="asap",
    values={"amp": 0.25},
)


def drives(program):
    return [
        (e.qudit, e.start_cycles, e.duration_cycles)
        for e in program.schedule
        if e.kind == "drive"
    ]


print(drives(kept))
print(drives(kept) == drives(load(LATE, one_controller(1.0))))

# Prints:
#   [(0, 2, 16), (0, 18, 40)]
#   True
