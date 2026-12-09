# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One Gate for Each Qudit: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_qudits.html

Generated from docs/tutorials/calibration_database_qudits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Two X gates
import cudaq_pulse as pulse
from cudaq_pulse import CompilationError

STATE = "#pulse.schedule_state<timed>"
TIMED = f"attributes {{pulse.schedule_state = {STATE}}}"
DRIVE = "!pulse.drive_line, !pulse.tone"


def drive_definition(name, cycles):
    return f"""module {{
  func.func @{name}(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant {cycles} : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
    %w = pulse.square %n, %amp, %zero
        : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t
        <{{duration_cycles = {cycles} : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
    return
  }}
}}"""


def device_with(definitions):
    data = pulse.quantum_system("transmon_surface17").as_dict()
    data["format"] = "cudaq-pulse.system/2"
    data["calibrations"] = {
        "format": "cudaq-pulse.calibrations/1",
        "definitions": definitions,
    }
    return pulse.QuantumSystem.from_dict(data)


device = device_with(
    {"x": drive_definition("x", 40), "x_q1": drive_definition("x_q1", 56)}
)
print(list(device.mlir_definitions))

# Prints:
#   ['x', 'x_q1']


# %% One gate, a number for each qudit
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
