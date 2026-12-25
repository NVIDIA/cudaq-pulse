# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coupling Lines on Your Controller (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/coupling_lines.html?target=cat-qubits

Generated from docs/tutorials/coupling_lines.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The line a kernel takes
import cudaq_pulse as pulse

chip = pulse.quantum_system("cat_chain:2")
storage, buffer = chip.qudit("C0"), chip.qudit("B0")
qudits = (storage, buffer)


@pulse.kernel
def hold(s, b, pump: float):
    pump_line = get_coupling_line(s, b)
    buffer_line = get_drive_line(b)
    sync(pump_line, buffer_line)
    drive(pump_line, gaussian_square(200 * pulse.ns, pump, 8 * pulse.ns, 160 * pulse.ns), tone=pump_line.tone)
    drive(buffer_line, square(200 * pulse.ns, 0.1))


def lowered(system, pump):
    return hold.lower(system.qudit("C0"), system.qudit("B0"), pump)


program = lowered(chip, 0.05)
for line in program.lines:
    print(line.index, line.role, line.qudits)
print(type(program.lines[0].component).__name__)

# Prints:
#   0 coupling (0, 1)
#   1 drive (1,)
#   Table


# %% The output that drives it
from cudaq_pulse.controller import CouplingLine

box = pulse.Controller(
    drive_lines=sorted({q.index for q in qudits}),
    coupling_lines=(
        CouplingLine(
            [q.index for q in qudits],
            amplitude_per_volt=0.2,
            max_volts=0.4,
            max_volts_per_ns=0.05,
        ),
    ),
)
wired = chip.replace(control_system=pulse.ControlSystem([box]), clock_ghz=chip.clock_ghz)
program = lowered(wired, 0.05)
line = program.lines[0]
print(line.role, line.controller, line.amplitude_per_volt, line.max_volts)

# Prints:
#   coupling 0 0.2 0.4


# %% Past its limits
from cudaq_pulse.controller import ControllerLimitError

try:
    lowered(wired, 0.1)
except ControllerLimitError as error:
    print(error)

# Prints, wrapped here, with ... for text left out:
#   the program does not fit the control system:
#     line 0 (coupling of qudits 0 and 1): the drive at 0 reaches 0.5 V;
#       the line plays at most 0.4 V (CouplingLine((0, 1)).max_volts;
#       0.1 at 0.2 per volt)


# %% What a backend reads
try:
    program.export_to_controller()
except pulse.UnsupportedError as error:
    print(str(error).split(":")[0])

# Prints:
#   this program holds a coupling line, which is not exported


from cudaq_pulse import backends


class FluxBackend:
    name = "flux"
    coupling_lines = True


lines, pulses = backends._coupling_pulses(FluxBackend(), program)
print([(line, start, len(samples)) for line, start, samples, *_ in pulses])
line, start, samples, trips, arms, call, tone = pulses[0]
print(samples.dtype, samples[100], tone)
rest = backends._without_coupling_lines(program).export_to_controller(version=2)
print([(event["kind"], event["start_cycles"]) for event in rest["events"]])

# Prints:
#   [(0, 0, 200)]
#   complex128 (0.05+0j) (1000000000.0, 0.0, [])
#   [('play', 0)]
