# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Import a Chip from Its Circuit Model: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/import_scqubits.html

Generated from docs/targets/transmons/tutorials/import_scqubits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% One circuit, one qudit
import math

import numpy as np

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import DispersiveReadout, PhysicalQudit, TransmonModel


class Transmon:
    """The levels of H = 4 EC n^2 - EJ cos(phi), in GHz."""

    def __init__(self, ej, ec, ncut=30):
        n = np.arange(-ncut, ncut + 1)
        size = 2 * ncut + 1
        h = np.diag(4 * ec * n**2.0) - 0.5 * ej * (
            np.eye(size, k=1) + np.eye(size, k=-1)
        )
        self._energies, self._states = np.linalg.eigh(h)
        self._n = np.diag(n.astype(float))

    def eigenvals(self, evals_count):
        return self._energies[:evals_count]

    def matrixelement_table(self, operator, evals_count):
        states = self._states[:, :evals_count]
        return states.T @ self._n @ states


qudit = PhysicalQudit.from_spectrum(
    0, Transmon(ej=20.0, ec=0.25), levels=4, t1_us=80.0, t2_star_us=60.0
)
assert qudit.anharmonicity_hz is not None
print(f"{qudit.frequency_hz / 1e9:.4f} GHz")  # 6.0635 GHz
print(f"{qudit.anharmonicity_hz / 1e6:.1f} MHz")  # -277.4 MHz
print(qudit.metadata["from_spectrum"]["drive_operator"])  # matrixelement_table('n_operator')


@pulse.kernel
def pi_pulse(q, amp: float):
    drive(get_drive_line(q), square(200, amp))


one = pulse.quantum_system(name="one", qudits={0: qudit}, model=TransmonModel(levels={0: 4}))
result = pulse.simulate(pi_pulse.lower(one.qudits[0], math.pi / 100.0))
assert result.density_matrix.shape == (4, 4)
print(f"{result.level_population(1):.4f}")  # 0.9990


# %% A whole chip in one call
class Resonator:
    def __init__(self, ghz, levels=4):
        self._energies = ghz * np.arange(levels)
        a = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
        self._x = a + a.T

    def eigenvals(self, evals_count):
        return self._energies[:evals_count]

    def matrixelement_table(self, operator, evals_count):
        return self._x[:evals_count, :evals_count]


class Term:
    def __init__(self, g, first, second):
        self.g_strength, self.operator_list = g, [first, second]


class Chip:
    def __init__(self, subsystems, terms):
        self.subsystem_list, self.interaction_list = subsystems, terms


q0, q1 = Transmon(ej=20.0, ec=0.25), Transmon(ej=17.0, ec=0.24)
r0 = Resonator(7.5)
chip = Chip(
    [q0, q1, r0],
    [
        Term(0.004, (0, "n_operator"), (1, "n_operator")),
        Term(0.05, (0, "n_operator"), (2, "n_operator")),
    ],
)
system = pulse.QuantumSystem.from_spectrum(
    chip, name="chip", levels=4, t1_us=80.0, t2_star_us=60.0
)
print(sorted(system.physical_qudits))  # [0, 1]
q = system.physical_qudits[0]
print(f"{q.frequency_hz / 1e9:.4f} GHz")  # 6.0606 GHz
assert isinstance(q.readout, DispersiveReadout)
assert q.readout.frequency_hz is not None and q.readout.dispersive_shift_hz is not None
print(f"{q.readout.frequency_hz / 1e9:.2f} GHz")  # 7.50 GHz, its readout
print(f"{q.readout.dispersive_shift_hz / 1e6:.3f} MHz")  # -0.518 MHz, its dispersive shift
coupling = system.couplings[0]
assert coupling.strength_hz is not None
print(coupling.qudits, f"{coupling.strength_hz / 1e6:.1f} MHz")  # (0, 1) 4.0 MHz


# %% Qudits a program leaves out
result = pulse.simulate(
    pi_pulse.lower(system.qudits[0], math.pi / 100.0), levels={0: 3}
)
print(f"{result.level_population(1):.4f}")  # 0.9987


try:
    pulse.simulate(pi_pulse.lower(system.qudits[0], math.pi / 100.0))
except pulse.UnsupportedError as error:
    print("Levels " + str(error).split(" from levels ", 1)[1].split(";", 1)[0])

# Prints:
#   Levels (3, 0) to (2, 1) is 0.426 of the 22.67 MHz between them, more than the 0.05 second order holds to


# %% Readout resonators and their qudits
crossed = Chip(
    [q0, q1, r0, Resonator(7.2)],
    [
        Term(0.004, (0, "n_operator"), (1, "n_operator")),
        Term(0.05, (0, "n_operator"), (2, "n_operator")),
        Term(0.05, (1, "n_operator"), (3, "n_operator")),
        Term(0.01, (1, "n_operator"), (2, "n_operator")),
    ],
)
paired = pulse.QuantumSystem.from_spectrum(
    crossed, name="crossed", levels=3, t1_us=80.0, t2_star_us=60.0
)
print(len(paired.couplings))  # 3
for index, q in paired.physical_qudits.items():
    read = "-"
    if q.readout is not None and q.readout.frequency_hz is not None:
        read = f"{q.readout.frequency_hz / 1e9:.1f} GHz"
    print(index, q.metadata["subsystem"], read)
# 0 0 7.5 GHz
# 1 1 7.2 GHz
# 2 2 -


by_hand = pulse.QuantumSystem.from_spectrum(
    crossed, name="crossed", levels=3, readouts={2: 1}, t1_us=80.0, t2_star_us=60.0
)
for index, q in by_hand.physical_qudits.items():
    read = "-"
    if q.readout is not None and q.readout.frequency_hz is not None:
        read = f"{q.readout.frequency_hz / 1e9:.1f} GHz"
    print(index, q.metadata["subsystem"], read)
# 0 0 -
# 1 1 7.5 GHz
# 2 2 -
# 3 3 -


# %% A flux-tunable transmon
class TunableTransmon(Transmon):
    def __init__(self, ej_max, ec, d, flux):
        self.EJmax, self.EC, self.d, self.flux, self.ng = ej_max, ec, d, flux, 0.0
        ej = ej_max * math.sqrt(
            math.cos(math.pi * flux) ** 2 + (d * math.sin(math.pi * flux)) ** 2
        )
        super().__init__(ej=ej, ec=ec)


tunable = PhysicalQudit.from_spectrum(
    0, TunableTransmon(30.0, 0.25, 0.3, 0.1), levels=4, t1_us=80.0, t2_star_us=60.0
)
print(tunable.tuning)
assert tunable.tuning is not None
f01, alpha = tunable.tuning(0.05)
print(f"{(f01 - tunable.frequency_hz) / 1e6:.1f} MHz")  # -218.2 MHz
moved = TunableTransmon(30.0, 0.25, 0.3, 0.15).eigenvals(2)
print(f"{((moved[1] - moved[0]) * 1e9 - tunable.frequency_hz) / 1e6:.1f} MHz")  # -218.2 MHz

# Prints:
#   FluxTuning(ec_hz=250000000.0, ej_max_hz=30000000000.0, asymmetry=0.3, idle_flux=0.1, source='TunableTransmon: EJmax, EC, d, flux')
#   -218.2 MHz
#   -218.2 MHz


@pulse.kernel
def flux_step(q, amplitude: float):
    drive(get_coupling_line(q), square(400, amplitude))


@pulse.kernel
def rest(q):
    wait(get_drive_line(q), 400)


flux = pulse.quantum_system(name="tunable", qudits={0: tunable})
plus = np.array([1, 1, 0]) / math.sqrt(2)
stepped = pulse.simulate(
    flux_step.lower(flux.qudits[0], 0.05), initial_state=plus
).density_matrix
still = pulse.simulate(rest.lower(flux.qudits[0]), initial_state=plus).density_matrix
turned = np.angle(stepped[1, 0] / still[1, 0])
expected = np.angle(np.exp(-2j * math.pi * (f01 - tunable.frequency_hz) * 200e-9))
print(f"{turned:.4f} {expected:.4f}")  # -2.2534 -2.2534


# %% Calibrate the model against the chip
from cudaq_pulse.ops import shift_frequency, shift_phase, wait


@pulse.kernel
def ramsey_probe(q, wait_ns: float, tone_offset_hz: float, phase: float):
    line = get_drive_line(q)
    shift_frequency(line.tone, tone_offset_hz)
    drive(line, square(40, math.pi / 40.0))
    wait(line, wait_ns * pulse.ns)
    shift_phase(line.tone, phase)
    drive(line, square(40, math.pi / 40.0))


reference = pulse.QuantumSystem.from_spectrum(Transmon(20.0, 0.25), name="reference", levels=2)
hidden = pulse.QuantumSystem.from_spectrum(Transmon(20.02, 0.25), name="synthetic-chip", levels=2)
f_reference = reference.physical_qudits[0].frequency_hz
f_hidden = hidden.physical_qudits[0].frequency_hz
waits_ns = np.linspace(0, 1_000, 21)
# In simulation, this offset makes the drives use the reference tone on the hidden model.
p0, p90, p180, p270 = [
    pulse.simulate(ramsey_probe, hidden.qudits[0], waits_ns, f_reference - f_hidden, phase)
    .level_population(1)
    for phase in (0.0, math.pi / 2, math.pi, -math.pi / 2)
]
fringe = (p0 - p180) + 1j * (p90 - p270)
slope_rad_per_ns, _ = np.polyfit(waits_ns, np.unwrap(np.angle(fringe)), 1)
measured_hz = f_reference + slope_rad_per_ns * 1e9 / (2 * math.pi)


low_ej, high_ej = 19.5, 20.5  # GHz, bracket the solution for this device
for _ in range(24):
    ej = (low_ej + high_ej) / 2
    ground, excited = Transmon(ej, 0.25).eigenvals(evals_count=2)
    if (excited - ground) * 1e9 < measured_hz:
        low_ej = ej
    else:
        high_ej = ej
fitted_ej = (low_ej + high_ej) / 2
fitted = pulse.QuantumSystem.from_spectrum(Transmon(fitted_ej, 0.25), name="fitted", levels=2)
fitted_hz = fitted.physical_qudits[0].frequency_hz
assert abs(fitted_hz - measured_hz) < 10.0
print(f"Measured 0–1 frequency: {measured_hz / 1e9:.6f} GHz")
print(f"Reimported model: EJ = {fitted_ej:.5f} GHz")

# Prints:
#   Measured 0–1 frequency: 6.066637 GHz
#   Reimported model: EJ = 20.02000 GHz


# %% Save the device, calibration and experiment
import json
from pathlib import Path

from cudaq_pulse.controller import DriveLine, ReadoutLine

space = Chip(
    [Transmon(20.0, 0.25), Resonator(7.5), Transmon(17.0, 0.24)],
    [
        Term(0.05, (0, "n_operator"), (1, "n_operator")),
        Term(0.004, (0, "n_operator"), (2, "n_operator")),
    ],
)
rack = pulse.ControlSystem(controllers=[pulse.Controller(
    drive_lines=[DriveLine(0), DriveLine(2)], readout_lines=[ReadoutLine(0)]
)])
wired = pulse.QuantumSystem.from_spectrum(
    space, name="wired-chip", layout=[2, 0], control_system=rack, levels=3,
    t1_us=80.0, t2_star_us=60.0,
)
assert list(wired.physical_qudits) == [0, 2]
assert wired.qudits[0].index == 2


@pulse.kernel
def calibrated_x(amplitude: float, q: pulse.Qudit):
    drive(get_drive_line(q), square(200, amplitude))


calibrated = {}
for physical_id, qudit in wired.physical_qudits.items():
    assert qudit.energies_hz is not None
    energies_hz = [float(round(energy)) for energy in qudit.energies_hz]
    calibrated[physical_id] = qudit.replace(
        energies_hz=energies_hz,
        frequency_hz=energies_hz[1],
        anharmonicity_hz=energies_hz[2] - 2 * energies_hz[1],
    )

output = Path("circuit-import-output")
output.mkdir(exist_ok=True)
system_file = output / "chip.system.json"
stored = wired.replace(qudits=calibrated, mlir_definitions={"x": calibrated_x})
system_file.write_text(json.dumps(stored.as_dict(), indent=2), encoding="utf-8")
reopened = pulse.QuantumSystem.load(system_file)
x_gate = reopened.gate("x")


@pulse.kernel
def excite_and_observe(q, neighbor):
    x_gate(q, amplitude=math.pi / 100.0)
    wait(get_drive_line(neighbor), 200)


q, neighbor = reopened.qudits[0], reopened.qudits[1]
scheduled = pulse.compile(excite_and_observe).lower(q, neighbor)
controller = scheduled.export_to_controller(version=2)
(output / "controller.json").write_text(json.dumps(controller, indent=2), encoding="utf-8")
(output / "experiment.mlir").write_text(scheduled.mlir(), encoding="utf-8")
result = pulse.simulate(scheduled)
populations = list(result.level_populations(q))
record_file = output / "simulated-populations.json"
record_file.write_text(json.dumps({"physical_id": q.index, "populations": populations}), encoding="utf-8")
recorded = json.loads(record_file.read_text(encoding="utf-8"))
print(f"Recorded physical ID {recorded['physical_id']}: {len(recorded['populations'])} levels")

# Prints:
#   Recorded physical ID 2: 3 levels
