# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Your First Pulse Program (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/first_pulse_program.html?target=cat-qubits

Generated from docs/tutorials/first_pulse_program.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

import importlib.util


# Blocks under ``if VIZ:`` need matplotlib (``pip install "cudaq-pulse[viz]"``).
VIZ = importlib.util.find_spec("matplotlib") is not None


# %% Pick a quantum system
import math

import numpy as np

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.cat import CatModel

system = pulse.quantum_system("cat_chain:1")
storage = system.qudit("C0")
model = system.model
assert isinstance(model, CatModel)
LEVELS = model.levels_of(storage.index)
print(model)
print(model.energies_hz(system.physical_qudits[0], 4))

# Prints:
#   CatModel(cats={0: 1}, photons=4.0, levels={0: 20, 1: 4}, dense_up_to=512)
#   [0.0, 4000000000.0, 7999990000.0, 11999970000.0]


# %% Write a pulse kernel
@pulse.kernel
def displace(mode, amplitude: float):
    drive_line = get_drive_line(mode)
    readout_line = get_readout_line(mode)
    push = square(40 * pulse.ns, amplitude)

    drive(drive_line, push)
    # Start the readout after the drive pulse ends.
    sync(drive_line, readout_line)
    return readout(readout_line, square(200 * pulse.ns, 0.05))


scale = system.drive_amplitude_scale(storage.index)
amplitude = 2 * 2.0 / (scale * 40)
print(f"scale {scale:.4f} rad/ns, amplitude {amplitude:.4f}")

# Prints:
#   scale 0.1257 rad/ns, amplitude 0.7958


# %% Simulate it
result = pulse.simulate(displace, storage, amplitude)
levels = result.level_populations(storage)

print("levels simulated:", result.dims)
for photons, population in enumerate(levels[:8]):
    print(f"{photons} photons: {population:.3f}")
mean = sum(n * population for n, population in enumerate(levels))
print(f"mean photon number: {mean:.3f}")

# Prints:
#   levels simulated: (20,)
#   0 photons: 0.018
#   1 photons: 0.074
#   2 photons: 0.147
#   3 photons: 0.196
#   4 photons: 0.195
#   5 photons: 0.156
#   6 photons: 0.104
#   7 photons: 0.059
#   mean photon number: 3.991


@pulse.kernel
def displace_only(mode, amplitude: float):
    drive(get_drive_line(mode), square(40 * pulse.ns, amplitude))


state = pulse.simulate(displace_only, storage, amplitude).density_matrix
lowering = np.diag(np.sqrt(np.arange(1, len(state))), 1)
beta = np.trace(state @ lowering)
purity = np.real(np.trace(state @ state))
print(f"<a> = {abs(beta.real):.3f} {beta.imag:+.3f}i")
print(f"purity: {purity:.6f}")

# Prints:
#   <a> = 0.005 -2.000i
#   purity: 0.999645


# %% Sweep the amplitude
amplitudes = np.linspace(0, 1.5, 16) * amplitude
photons = []
for each in amplitudes:
    levels = pulse.simulate(displace, storage, each).level_populations(
        storage
    )
    photons.append(np.dot(np.arange(len(levels)), levels))

print("compilations:", displace.cache_info().compiled)
for each, mean in zip(amplitudes[::5], photons[::5]):
    print(f"amplitude {each:.3f}: mean photon number {mean:.3f}")

# Prints:
#   compilations: 1
#   amplitude 0.000: mean photon number 0.000
#   amplitude 0.398: mean photon number 0.998
#   amplitude 0.796: mean photon number 3.991
#   amplitude 1.194: mean photon number 8.978


# %% Take shots
result = pulse.simulate(
    displace,
    storage,
    amplitude,
    shots_count=1000,
    seed=7,
)
outcomes = np.asarray(result.records)

print("shape:", outcomes.shape)
print("first ten shots:", outcomes[:10, 0].tolist())
print("mean photon number of the shots:", outcomes.mean())

# Prints:
#   shape: (1000, 1)
#   first ten shots: [4, 5, 2, 3, 3, 2, 3, 8, 8, 5]
#   mean photon number of the shots: 3.944


# %% See what was compiled
scheduled = displace.lower(storage, amplitude)

print(f"clock: {system.clock_ghz} GHz")
print(f"{'kind':8} {'start':>6} {'length':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {start:>6} {length:>6}")

# Prints:
#   clock: 1.0 GHz
#   kind      start length
#   drive         0     40
#   readout      40    200


# %% Draw it
if VIZ:
    figure = scheduled.timeline()
    figure.savefig("displace_schedule.svg")


# %% The same program as MLIR
print(scheduled.mlir())

# Prints, wrapped here, with ... for text left out:
#   module @displace attributes {...} {
#     func.func @main()
#         attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
#       %cst = arith.constant 0.79577471545947675 : f64
#       %cst_0 = arith.constant 5.000000e-02 : f64
#       %c200_i64 = arith.constant 200 : i64
#       %cst_1 = arith.constant 0.000000e+00 : f64
#       %c40_i64 = arith.constant 40 : i64
#       %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
#       %line, %tone = pulse.get_drive_line %0
#           {frequency_hz = 4.000000e+09 : f64}
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %line_2, %tone_3 = pulse.get_readout_line %0
#           {frequency_hz = 4.000000e+09 : f64}
#           : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
#       %1 = pulse.square %c40_i64, %cst, %cst_1
#           : i64, f64, f64 -> !pulse.waveform
#       %updated_line, %updated_tone = pulse.drive %line, %1, %tone
#           <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
#           : !pulse.drive_line, !pulse.waveform, !pulse.tone
#           -> !pulse.drive_line, !pulse.tone
#       %2:2 = pulse.sync %updated_line, %line_2
#           : !pulse.drive_line, !pulse.readout_line
#           -> !pulse.drive_line, !pulse.readout_line
#       %3 = pulse.square %c200_i64, %cst_0, %cst_1
#           : i64, f64, f64 -> !pulse.waveform
#       %updated_line_4, %updated_tone_5, %result =
#           pulse.readout %2#1, %3, %tone_3, iq
#           <{duration_cycles = 200 : i64, start_cycles = 40 : i64}>
#           : !pulse.readout_line, !pulse.waveform, !pulse.tone
#           -> !pulse.readout_line, !pulse.tone, !pulse.measurement
#       return
#     }
#   }
