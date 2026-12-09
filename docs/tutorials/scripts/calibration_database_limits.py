# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gates on a Controller's Limits and Grids: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_limits.html

Generated from docs/tutorials/calibration_database_limits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The device's gates
import cudaq_pulse as pulse

STATE = "#pulse.schedule_state<timed>"
TIMED = f"attributes {{pulse.schedule_state = {STATE}}}"
DRIVE = "!pulse.drive_line, !pulse.tone"
DRIVE_TYPES = "!pulse.drive_line, !pulse.waveform, !pulse.tone"


def at(start, cycles):
    return (
        f"<{{duration_cycles = {cycles} : i64, "
        f"start_cycles = {start} : i64}}>"
    )


def drives(name, qudits, start, cycles):
    """A gate of `qudits` qudits that drives each of them at once."""
    args = ", ".join(f"%q{k}: !pulse.qudit" for k in range(qudits))
    body = "".join(
        f"    %d{k}, %t{k} = pulse.get_drive_line %q{k}"
        f" : (!pulse.qudit) -> ({DRIVE})\n"
        f"    %e{k}, %f{k} = pulse.drive %d{k}, %w, %t{k}"
        f" {at(start, cycles)}\n"
        f"        : {DRIVE_TYPES} -> {DRIVE}\n"
        for k in range(qudits)
    )
    return (
        "module {\n"
        f"  func.func @{name}(%amp: f64, {args}) {TIMED} {{\n"
        f"    %n = arith.constant {cycles} : i64\n"
        "    %zero = arith.constant 0.0 : f64\n"
        "    %w = pulse.square %n, %amp, %zero\n"
        "        : i64, f64, f64 -> !pulse.waveform\n"
        f"{body}    return\n  }}\n}}"
    )


data = pulse.quantum_system("transmon_surface17").as_dict()
data["format"] = "cudaq-pulse.system/2"
data["calibrations"] = {
    "format": "cudaq-pulse.calibrations/1",
    "definitions": {
        "x": drives("x", 1, 0, 40),
        "both": drives("both", 2, 0, 40),
        "late": drives("late", 1, 1, 16),
    },
}
device = pulse.QuantumSystem.from_dict(data)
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
#   drive 0 0 16
#   drive 0 16 40
