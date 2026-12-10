# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Keeping a Device's Gates in Its System File: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database.html

Generated from docs/tutorials/calibration_database.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Write two gates
import json

import cudaq_pulse as pulse
from cudaq_pulse import Qudit
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


@pulse.kernel
def x(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def mz(amplitude: float, q: Qudit):
    return readout(get_readout_line(q), square(64, amplitude))


# %% Keep them with the device
system = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": x, "mz": mz}
)
print(list(system.mlir_definitions))
print(system.mlir_definitions["x"])

# Prints:
#   ['mz', 'x']
#   module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.param_names = ["amplitude"]} {
#     func.func @x(%arg0: f64, %arg1: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
#       %cst = arith.constant 0.000000e+00 : f64
#       %c40_i64 = arith.constant 40 : i64
#       %line, %tone = pulse.get_drive_line %arg1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %0 = pulse.square %c40_i64, %arg0, %cst : i64, f64, f64 -> !pulse.waveform
#       %updated_line, %updated_tone = pulse.drive %line, %0, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
#       return
#     }
#   }


with open("my_device.json", "w") as file:
    json.dump(system.as_dict(), file, indent=1)

device = pulse.QuantumSystem.load("my_device.json")
print(device.as_dict()["format"])
print(device == system)

# Prints:
#   cudaq-pulse.system/2
#   True


# %% Load a shot that calls the gates
DRIVE = "!pulse.drive_line, !pulse.tone"
READ = "!pulse.readout_line, !pulse.tone"
NAMES = '["q0.x_amplitude", "q0.readout_amplitude"]'
SHOT = f"""module attributes {{pulse.param_names = {NAMES}}} {{
  func.func @shot(%amp: f64, %ro: f64, %q: !pulse.qudit) {{
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({READ})
    %d1, %t1 = pulse.call @x(%amp, %d, %t)
        : (f64, {DRIVE}) -> ({DRIVE})
    %d2, %t2, %r1, %rt1, %m = pulse.call @mz(%ro, %d1, %t1, %r, %rt)
        : (f64, {DRIVE}, {READ}) -> ({DRIVE}, {READ}, !pulse.measurement)
    return
  }}
}}"""

VALUES = {"q0.x_amplitude": 0.25, "q0.readout_amplitude": 0.1}
program = pulse.load(
    SHOT,
    entry="shot",
    qudits=[device.qudits[0]],
    schedule="asap",
    values=VALUES,
)
for event in program.schedule:
    print(event.kind, event.start_cycles, event.duration_cycles)

# Prints:
#   drive 0 40
#   readout 40 64


# %% Give a gate a new number
print(program.generic.parameters)
print(program.arguments)

retuned = program.rebind({"q0.x_amplitude": 0.3})
print(retuned.arguments)
print([event.start_cycles for event in retuned.schedule])

# Prints:
#   ('q0.x_amplitude', 'q0.readout_amplitude')
#   (0.25, 0.1)
#   (0.3, 0.1)
#   [0, 40]


# %% Give a gate a new shape
@pulse.kernel
def x_longer(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(80, amplitude))


longer = device.replace(
    mlir_definitions={**device.mlir_definitions, "x": x_longer}
)
print(longer == device, longer.fingerprint == device.fingerprint)

program = pulse.load(
    SHOT,
    entry="shot",
    qudits=[longer.qudits[0]],
    schedule="asap",
    values=VALUES,
)
for event in program.schedule:
    print(event.kind, event.start_cycles, event.duration_cycles)

# Prints:
#   False True
#   drive 0 80
#   readout 80 64


# %% The same gates as text
STATE = "#pulse.schedule_state<timed>"
TIMED = f"attributes {{pulse.schedule_state = {STATE}}}"

X = f"""module {{
  func.func @x(%amp: f64, %q: !pulse.qudit) {TIMED} {{
    %n = arith.constant 40 : i64
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({DRIVE})
    %w = pulse.square %n, %amp, %zero
        : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t
        <{{duration_cycles = 40 : i64, start_cycles = 0 : i64}}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> {DRIVE}
    return
  }}
}}"""

MZ = f"""module {{
  func.func @mz(%amp: f64, %q: !pulse.qudit) -> !pulse.measurement
      {TIMED} {{
    %n = arith.constant 64 : i64
    %zero = arith.constant 0.0 : f64
    %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> ({READ})
    %w = pulse.square %n, %amp, %zero
        : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq
        <{{duration_cycles = 64 : i64, start_cycles = 0 : i64}}>
        : !pulse.readout_line, !pulse.waveform, !pulse.tone
        -> {READ}, !pulse.measurement
    return %m : !pulse.measurement
  }}
}}"""

as_text = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": X, "mz": MZ}
)
program = pulse.load(
    SHOT,
    entry="shot",
    qudits=[as_text.qudits[0]],
    schedule="asap",
    values=VALUES,
)
for event in program.schedule:
    print(event.kind, event.start_cycles, event.duration_cycles)

# Prints:
#   drive 0 40
#   readout 40 64
