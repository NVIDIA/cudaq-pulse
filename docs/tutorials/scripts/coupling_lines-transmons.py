# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coupling Lines on Your Controller (Transmons): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/coupling_lines.html?target=transmons

Generated from docs/tutorials/coupling_lines.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The line a kernel takes
import cudaq_pulse as pulse

chip = pulse.quantum_system("transmon_surface17")
qubit = chip.qudit("Z2")
qudits = (qubit,)


@pulse.kernel
def detuned_ramsey(q, flux: float):
    flux_line = get_coupling_line(q)
    drive_line = get_drive_line(q)
    drive(drive_line, drive_line.get_calibration(pulse.gates.X90))
    sync(flux_line, drive_line)
    drive(flux_line, gaussian_square(80 * pulse.ns, flux, 8 * pulse.ns, 40 * pulse.ns))
    sync(flux_line, drive_line)
    drive(drive_line, drive_line.get_calibration(pulse.gates.X90))


def lowered(system, flux):
    return detuned_ramsey.lower(system.qudit("Z2"), flux)


program = lowered(chip, 0.05)
for line in program.lines:
    print(line.index, line.role, line.qudits)
print(type(program.lines[0].component).__name__)

# Prints:
#   0 coupling (14,)
#   1 drive (14,)
#   FluxTuning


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
#     line 0 (coupling of qudit 14): the drive at 80 reaches 0.5 V; the
#       line plays at most 0.4 V (CouplingLine(14).max_volts; 0.1 at 0.2
#       per volt)
#     line 0 (coupling of qudit 14): the drive at 80 changes by
#       0.0512673 V per ns into idle at its end; the line plays at most
#       0.05 V per ns (CouplingLine(14).max_volts_per_ns)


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
rest = backends._without_coupling_lines(program).export_to_controller(version=2)
print([(event["kind"], event["start_cycles"]) for event in rest["events"]])

# Prints:
#   [(0, 80, 160)]
#   [('play', 0), ('play', 240)]
