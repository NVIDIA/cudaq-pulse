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
def square_x(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def square_mz(amplitude: float, q: Qudit):
    return readout(get_readout_line(q), square(64, amplitude))


# %% Keep them with the device
system = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": square_x, "mz": square_mz}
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


# %% Run a shot that calls the gates
x = device.gate("x")
mz = device.gate("mz")


@pulse.kernel
def shot(q, x_amplitude: float, readout_amplitude: float):
    x(q, amplitude=x_amplitude)
    return mz(q, amplitude=readout_amplitude)


compiled = pulse.compile(shot, schedule="asap")
program = compiled.lower(device.qudits[0], 0.25, 0.1)
for event in program.schedule:
    print(event.kind, event.start_cycles, event.duration_cycles)

# Prints:
#   drive 0 40
#   readout 40 64


# %% Give a gate a new number
print(program.generic.parameters)
print(program.arguments)

retuned = program.rebind({"x_amplitude": 0.3})
print(retuned.arguments)
print([event.start_cycles for event in retuned.schedule])

# Prints:
#   ('x_amplitude', 'readout_amplitude')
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

program = compiled.lower(longer.qudits[0], 0.25, 0.1)
for event in program.schedule:
    print(event.kind, event.start_cycles, event.duration_cycles)

# Prints:
#   False True
#   drive 0 80
#   readout 80 64
