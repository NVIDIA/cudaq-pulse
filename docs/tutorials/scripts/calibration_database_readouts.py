# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reading Out and Branching on Gate Calls: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/calibration_database_readouts.html

Generated from docs/tutorials/calibration_database_readouts.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The device's gates
import cudaq_pulse as pulse
from cudaq_pulse import Qudit
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square


@pulse.kernel
def square_x(amplitude: float, q: Qudit):
    drive(get_drive_line(q), square(40, amplitude))


@pulse.kernel
def square_mz(amplitude: float, q: Qudit):
    return readout(get_readout_line(q), square(64, amplitude))


device = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"x": square_x, "mz": square_mz}
)
print(device.mlir_definitions["mz"].splitlines()[-3].strip())

# Prints:
#   return %result : !pulse.measurement


# %% A shot that reacts to its readout
x = device.gate("x")
mz = device.gate("mz")


@pulse.kernel
def shot(q, x_amplitude: float, readout_amplitude: float):
    x(q, amplitude=x_amplitude)
    if mz(q, amplitude=readout_amplitude):
        x(q, amplitude=x_amplitude)


# %% When the correction starts
def control_system(latency):
    return pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                clock_ghz=device.clock_ghz,
                feedback_latency_cycles=latency,
                max_fine_delay_ns=2.0,
                drive_lines=list(range(17)),
                readout_lines=list(range(17)),
            )
        ]
    )


def run(latency):
    compiled = pulse.compile(
        shot, control_system=control_system(latency), schedule="asap"
    )
    return compiled.lower(device.qudits[0], 0.25, 0.1)


def pulses(program):
    events = program.export_to_controller()["events"]
    kept = [e for e in events if e["kind"] in ("drive", "readout")]
    return sorted(kept, key=lambda e: e["start_cycles"])


for event in pulses(run(37)):
    arms = [condition["arm"] for condition in event["conditions"]]
    print(event["kind"], event["start_cycles"], event["duration_cycles"],
          arms)

# Prints:
#   drive 0 40 []
#   readout 40 64 []
#   drive 141 40 [True]


for latency in (0, 37, 100):
    corrections = [e for e in pulses(run(latency)) if e["conditions"]]
    print(latency, corrections[0]["start_cycles"])
# 0 104
# 37 141
# 100 204

# Prints:
#   0 104
#   37 141
#   100 204
