# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Your First Pulse Program (Neutral Atoms): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/first_pulse_program.html?target=neutral-atoms

Generated from docs/tutorials/first_pulse_program.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

import importlib.util


# Blocks under ``if VIZ:`` need matplotlib (``pip install "cudaq-pulse[viz]"``).
VIZ = importlib.util.find_spec("matplotlib") is not None


# %% Pick a quantum system
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
from cudaq_pulse.quantum_systems.neutral_atom import (
    FluorescenceReadout,
    NeutralAtomModel,
)

system = pulse.quantum_system(
    name="one-atom",
    qudits={
        0: PhysicalQudit(
            0,
            None,
            t1_us=150.0,
            t2_star_us=4.0,
            drive=Drive(
                amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
            ),
            readout=FluorescenceReadout(
                error_1to0=0.02, error_0to1=0.01
            ),
            site=0,
        )
    },
    sites=[(0.0, 0.0)],
    model=NeutralAtomModel(c6_hz_um6=862.69e9),
    clock_ghz=1.0,
)
atom = system.qudits[0]

print(atom)
print(system.model)
print(f"clock: {system.clock_ghz} GHz")

# Prints:
#   <Qudit 0 -> qudit 0 of one-atom>
#   NeutralAtomModel(c6_hz_um6=862690000000.0)
#   clock: 1.0 GHz


# %% Write a pulse kernel
@pulse.kernel
def rabi(atom, amplitude: float):
    drive_line = get_drive_line(atom)
    readout_line = get_readout_line(atom)

    drive(drive_line, square(250 * pulse.ns, amplitude))
    # Image the atom after the laser pulse ends.
    sync(drive_line, readout_line)
    return readout(readout_line, square(10 * pulse.us, 0.1))


# %% Simulate it
result = pulse.simulate(rabi, atom, 1.0)
levels = result.level_populations(atom)

for level, population in enumerate(levels):
    print(f"level {level}: {population:.3f}")

# Prints:
#   level 0: 0.079
#   level 1: 0.921


# %% Sweep the amplitude
import numpy as np

amplitudes = np.linspace(0, 2, 21)
populations = []
for amplitude in amplitudes:
    result = pulse.simulate(rabi, atom, amplitude)
    populations.append(result.level_population(1))

print("compilations:", rabi.cache_info().compiled)
for amplitude, population in zip(amplitudes[::5], populations[::5]):
    print(
        f"amplitude {amplitude:.1f}: "
        f"Rydberg population {population:.3f}"
    )

# Prints:
#   compilations: 1
#   amplitude 0.0: Rydberg population 0.000
#   amplitude 0.5: Rydberg population 0.458
#   amplitude 1.0: Rydberg population 0.921
#   amplitude 1.5: Rydberg population 0.471
#   amplitude 2.0: Rydberg population 0.015


# %% Take shots
result = pulse.simulate(
    rabi,
    atom,
    1.0,
    shots_count=1000,
    seed=7,
    readout="model",
)
outcomes = np.asarray(result.records)

print("shape:", outcomes.shape)
print("fraction that read 1:", outcomes.mean())

# Prints:
#   shape: (1000, 1)
#   fraction that read 1: 0.892


# %% See what was compiled
scheduled = rabi.lower(atom, 1.0)

print(f"{'kind':8} {'start':>6} {'length':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {start:>6} {length:>6}")

# Prints:
#   kind      start length
#   drive         0    250
#   readout     250  10000


# %% Draw it
if VIZ:
    figure = scheduled.timeline()
    figure.savefig("atom_rabi_schedule.svg")


# %% The same program as MLIR
print(scheduled.mlir())

# Prints, wrapped here, with ... for text left out:
#   module @rabi attributes {...} {
#     func.func @main()
#         attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
#       %cst = arith.constant 1.000000e+00 : f64
#       %cst_0 = arith.constant 1.000000e-01 : f64
#       %c10000_i64 = arith.constant 10000 : i64
#       %cst_1 = arith.constant 0.000000e+00 : f64
#       %c250_i64 = arith.constant 250 : i64
#       %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
#       %line, %tone = pulse.get_drive_line %0
#           {frequency_hz = 0.000000e+00 : f64}
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %line_2, %tone_3 = pulse.get_readout_line %0
#           {frequency_hz = 0.000000e+00 : f64}
#           : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
#       %1 = pulse.square %c250_i64, %cst, %cst_1
#           : i64, f64, f64 -> !pulse.waveform
#       %updated_line, %updated_tone = pulse.drive %line, %1, %tone
#           <{duration_cycles = 250 : i64, start_cycles = 0 : i64}>
#           : !pulse.drive_line, !pulse.waveform, !pulse.tone
#           -> !pulse.drive_line, !pulse.tone
#       %2:2 = pulse.sync %updated_line, %line_2
#           : !pulse.drive_line, !pulse.readout_line
#           -> !pulse.drive_line, !pulse.readout_line
#       %3 = pulse.square %c10000_i64, %cst_0, %cst_1
#           : i64, f64, f64 -> !pulse.waveform
#       %updated_line_4, %updated_tone_5, %result =
#           pulse.readout %2#1, %3, %tone_3, iq
#           <{duration_cycles = 10000 : i64, start_cycles = 250 : i64}>
#           : !pulse.readout_line, !pulse.waveform, !pulse.tone
#           -> !pulse.readout_line, !pulse.tone, !pulse.measurement
#       return
#     }
#   }
