# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Gate for Each Qudit: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_qudits.html

Generated from docs/tutorials/calibration_database_qudits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Two X gates
import cudaq_pulse as pulse
from cudaq_pulse import CompilationError, Qudit
from cudaq_pulse.ops import drive, get_drive_line, square


@pulse.kernel
def x(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def x_q1(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(56, amplitude))


device = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": x, "x_q1": x_q1}
)
print(list(device.mlir_definitions))

# Prints:
#   ['x', 'x_q1']


# %% One gate, a number for each qudit
DRIVE = "!pulse.drive_line, !pulse.tone"
NAMES = '["q0.x_amplitude", "q1.x_amplitude"]'
SHOT = f"""module attributes {{pulse.param_names = {NAMES}}} {{
  func.func @shot(%a0: f64, %a1: f64, %q0: !pulse.qudit,
                  %q1: !pulse.qudit) {{
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> ({DRIVE})
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> ({DRIVE})
    %e0, %f0 = pulse.call @x(%a0, %d0, %t0)
        : (f64, {DRIVE}) -> ({DRIVE})
    %e1, %f1 = pulse.call @x(%a1, %d1, %t1)
        : (f64, {DRIVE}) -> ({DRIVE})
    return
  }}
}}"""


def load(text):
    return pulse.load(
        text,
        entry="shot",
        qudits=device.qudits[:2],
        schedule="asap",
        values={"q0.x_amplitude": 0.25, "q1.x_amplitude": 0.2},
    )


def show(program):
    for event in sorted(
        program.schedule, key=lambda e: (e.start_cycles, e.qudit)
    ):
        print(event.kind, event.qudit, event.start_cycles,
              event.duration_cycles)


program = load(SHOT)
show(program)
print(program.generic.parameters)
print(program.arguments)

# Prints:
#   drive 0 0 40
#   drive 1 0 40
#   ('q0.x_amplitude', 'q1.x_amplitude')
#   (0.25, 0.2)


print(program.rebind({"q1.x_amplitude": 0.15}).arguments)

# Prints:
#   (0.25, 0.15)


# %% A gate of its own name
OWN = SHOT.replace("pulse.call @x(%a1", "pulse.call @x_q1(%a1")
show(load(OWN))

# Prints:
#   drive 0 0 40
#   drive 1 0 56


try:
    load(SHOT.replace("pulse.call @x(%a1", "pulse.call @x_q2(%a1"))
except CompilationError as error:
    print("its definitions: x, x_q1" in str(error))

# Prints:
#   True
