..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Import a Chip from Its Circuit Model
====================================

.. meta::
   :description: Import scqubits energy levels, drive operators, and interactions into a CUDA-Q Pulse device, then verify a pulse with CPU simulation.

A chip is often designed in a circuit model first: scqubits, for one, gives
each transmon's levels and matrix elements, and a ``HilbertSpace`` joins
them into a chip. cudaq-pulse takes such a model as it is. It asks the
objects for their levels and matrix elements and builds the quantum system
from the answers. It imports nothing of the package that made them.

What you'll learn:

- how one circuit becomes a qudit with its own levels and drive operator;
- how a whole chip becomes qudits, couplings and readout resonators in one
  call;
- what a simulation does with the qudits a program leaves out;
- how readout resonators are paired with qudits, and how to pair them by
  hand;
- how a flux-tunable transmon gets a coupling line.

If you already have a scqubits model, start with
:example:`transmon/import_scqubits_device.py`. It imports a transmon and a
readout resonator, compiles a pulse, and checks its four-level CPU simulation.
Use a CUDA-Q Pulse installation that includes ``from_spectrum`` and install
the version used by the example:

.. code-block:: shell

   python -m pip install "scqubits==5.0"
   python import_scqubits_device.py

The walkthrough below uses a small circuit class to show the import protocol
without installing scqubits. The real scqubits snippets use the same calls.
Download the runnable walkthrough as
:download:`import_scqubits.py <../../../tutorials/scripts/import_scqubits.py>`.

One circuit, one qudit
----------------------

``PhysicalQudit.from_spectrum`` takes any object with two methods:
``eigenvals(evals_count)``, its lowest levels, and
``matrixelement_table(operator, evals_count)``, the matrix of one of its
operators between those levels. Here is a transmon that answers both, from
the Cooper-pair box in the charge basis, in GHz:

.. code-block:: python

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

Import it at four levels:

.. code-block:: python

   qudit = PhysicalQudit.from_spectrum(
       0, Transmon(ej=20.0, ec=0.25), levels=4, t1_us=80.0, t2_star_us=60.0
   )
   assert qudit.anharmonicity_hz is not None
   print(f"{qudit.frequency_hz / 1e9:.4f} GHz")  # 6.0635 GHz
   print(f"{qudit.anharmonicity_hz / 1e6:.1f} MHz")  # -277.4 MHz
   print(qudit.metadata["from_spectrum"]["drive_operator"])  # matrixelement_table('n_operator')

The qudit keeps all four levels (``qudit.energies_hz``), not only a
frequency and an anharmonicity, and its drive operator is the charge
operator's matrix in its own eigenbasis. Its ``metadata`` records where each
value came from. A π pulse simulates on those levels:

.. code-block:: python

   @pulse.kernel
   def pi_pulse(q, amp: float):
       drive(get_drive_line(q), square(200, amp))


   one = pulse.quantum_system(name="one", qudits={0: qudit}, model=TransmonModel(levels={0: 4}))
   result = pulse.simulate(pi_pulse.lower(one.qudits[0], math.pi / 100.0))
   assert result.density_matrix.shape == (4, 4)
   print(f"{result.level_population(1):.4f}")  # 0.9990

The drive of a qudit of its own levels couples each level to the next by the
ratio of its matrix element to the 0-1 one, with level *k* turning at *k*
times the 0-1 frequency. The simulated excited-state population is 99.90%.
When you build a quantum system from a single imported ``PhysicalQudit``,
set its model's level count explicitly to use all four energies. The whole-chip
import uses its ``levels=`` argument for both the import and the simulation model.

The same import from scqubits:

.. code-block:: python
   :class: fragment

   import scqubits as scq

   transmon = scq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30, truncated_dim=4)
   qudit = PhysicalQudit.from_spectrum(0, transmon, levels=4, t1_us=80.0, t2_star_us=60.0)
   print(f"{qudit.frequency_hz / 1e9:.4f} GHz, {qudit.anharmonicity_hz / 1e6:.1f} MHz")
   print(qudit.metadata["from_spectrum"]["class"], qudit.metadata["from_spectrum"]["version"])

.. code-block:: text
   :class: output

   6.0635 GHz, -277.4 MHz
   scqubits.core.transmon.Transmon 5.0

Pass ``energy_unit`` when the source spectrum's unit is known. Otherwise
the importer uses scqubits' ``get_units()`` when the package is loaded,
or GHz. T1 and T2* come from the explicit microsecond values or from the
object's ``t1_effective()`` and ``t2_effective()`` methods. Give the times
explicitly when those methods return values in a different unit.

A whole chip in one call
------------------------

``QuantumSystem.from_spectrum`` takes a whole chip: an object with a
``subsystem_list`` and an ``interaction_list`` of terms ``g Xa Xb`` (each
with an ``operator_list`` of two (subsystem, operator) pairs and a
``g_strength``). Two transmons, coupled by charge, and a readout resonator on
the first:

.. code-block:: python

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

The resonator, a linear mode (evenly spaced levels) coupled to qudit 0
alone, becomes qudit 0's ``DispersiveReadout``. Its center frequency is the
average of the dressed resonator frequencies for qudit levels 0 and 1. The
dispersive shift is half their difference. Qudit 0's levels
are those the resonator dresses, in its ground level: 2.9 MHz below the
bare 6.0635 GHz. The charge coupling between the transmons is a ``Coupling``
that states its operator, the two charge matrices in the qudits' eigenbases.
The retained qudits keep their original subsystem IDs, including when a
folded resonator leaves a gap. Authored controller wiring and logical
layouts reference these original physical IDs.

The same chip from scqubits:

.. code-block:: python
   :class: fragment

   q0 = scq.Transmon(EJ=20.0, EC=0.25, ng=0.0, ncut=30, truncated_dim=4)
   q1 = scq.Transmon(EJ=17.0, EC=0.24, ng=0.0, ncut=30, truncated_dim=4)
   r0 = scq.Oscillator(E_osc=7.5, truncated_dim=4)
   space = scq.HilbertSpace([q0, q1, r0])
   space.add_interaction(g_strength=0.004, op1=q0.n_operator, op2=q1.n_operator)
   space.add_interaction(
       g_strength=0.05,
       op1=q0.n_operator,
       op2=(r0.creation_operator() + r0.annihilation_operator(), r0),
   )
   system = pulse.QuantumSystem.from_spectrum(space, name="chip", levels=4, t1_us=80.0, t2_star_us=60.0)
   q = system.physical_qudits[0]
   print(sorted(system.physical_qudits), f"{q.frequency_hz / 1e9:.4f} GHz, chi {q.readout.dispersive_shift_hz / 1e6:.3f} MHz")

.. code-block:: text
   :class: output

   [0, 1] 6.0606 GHz, chi -0.518 MHz

For a scqubits ``ParameterSweep``, pass ``parameter_indices=(...)`` to select
one grid point and ``snapshot=`` to construct a separate circuit or Hilbert
space from the selected parameter values. The importer checks the rebuilt
bare energies against the sweep point. An analysis whose ``add_interaction()``
returns a Hilbert space (such as :doc:`import_quantum_metal`) imports that space.

Qudits a program leaves out
---------------------------

A program on qudit 0 alone still feels qudit 1: a coupling that states its
operator takes a qudit the program has no line on in at second order, with
that qudit in its ground level. Each simulated level moves, and two
simulated qudits that share a left-out one are coupled through it:

.. code-block:: python

   result = pulse.simulate(
       pi_pulse.lower(system.qudits[0], math.pi / 100.0), levels={0: 3}
   )
   print(f"{result.level_population(1):.4f}")  # 0.9987

Second order holds while each element of the coupling is small against the
detuning it crosses. The simulation refuses past a twentieth: at four
levels, qudit 0's level 3 with qudit 1 in level 0 is 22.67 MHz from level 2
with qudit 1 in level 1, too close for an element of 9.7 MHz:

.. code-block:: python

   try:
       pulse.simulate(pi_pulse.lower(system.qudits[0], math.pi / 100.0))
   except pulse.UnsupportedError as error:
       print("Levels " + str(error).split(" from levels ", 1)[1].split(";", 1)[0])

.. code-block:: text
   :class: output

   Levels (3, 0) to (2, 1) is 0.426 of the 22.67 MHz between them, more than the 0.05 second order holds to

The message names the coupling and says what to do: give qudit 1 a line, so
it is simulated, or simulate fewer levels, as above. Against the same
qudits simulated in full, second order at a ratio of 0.034 or less keeps
the level shifts within 0.16% and the ZZ it mediates within 1.2%.

Readout resonators and their qudits
-----------------------------------

On a real layout a resonator may couple to more than its own qudit. The importer
ranks candidate pairs by the magnitude of their calculated dispersive shifts,
and each qudit is read by at most one mode. Pairs whose dressed states mix too
strongly to assign unique bare labels remain explicit. For a folded readout
resonator, its dispersive shift and the qudit's dressed energies include every
term between the pair, and the drive and retained operators are projected into
that dressed subspace. A mode
coupled to more than its qudit stays a qudit of its own and keeps its explicit
couplings. Each retained pair supports one product of two Hermitian operators
with a finite real coefficient. Here resonator 2
also couples to transmon 1, more weakly than to transmon 0, and transmon 1
has a resonator of its own:

.. code-block:: python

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

Transmon 0 is read through resonator 2, which stays qudit 2 with both its
couplings; resonator 3 couples to transmon 1 alone and is folded into it.
Where two modes want one qudit, a mode coupled to it alone wins, then the
stronger pair, and the other reads nothing. ``readouts=`` pairs by hand,
``{resonator: qudit}`` by subsystem. If you import two levels per subsystem,
role inference asks the source for a third energy without retaining that
level. Use an explicit pair if the source only supplies two energies.

.. code-block:: python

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

Resonator 3 then finds transmon 1 taken and stays a qudit of its own.
``resonators={3: "mode"}`` keeps a mode from reading anything.

A flux-tunable transmon
-----------------------

A circuit that states an asymmetric SQUID, ``EJmax``, ``EC``, ``d`` and
``flux`` at offset charge 0 (scqubits' ``TunableTransmon`` does), gives its
qudit a ``FluxTuning``, so its coupling line moves it:

.. code-block:: python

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

.. code-block:: text
   :class: output

   FluxTuning(ec_hz=250000000.0, ej_max_hz=30000000000.0, asymmetry=0.3, idle_flux=0.1, source='TunableTransmon: EJmax, EC, d, flux')
   -218.2 MHz
   -218.2 MHz

A 0.05 flux-quantum step moves the qudit as the circuit itself, rebuilt at
the new flux, says. In a simulation, a pulse on the coupling line moves the
qudit's levels by the tuning's change of its 0-1 frequency and
anharmonicity: levels 0 to 2 follow the circuit exactly, higher levels as a
ladder's. A 200 ns step turns a superposition by the phase that change
gives:

.. code-block:: python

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

The tuning is the qudit's own (``EC`` and ``EJmax`` in Hz, the asymmetry,
the idle flux folded into 0 to 1/2), so the coupling line works the same
way on hardware.

Calibrate the model against the chip
------------------------------------

Fit the Josephson energy of a single transmon from a synthetic Ramsey run.
The reference model starts at 20.00 GHz. A second model supplies simulated
measurements with a hidden Josephson energy of 20.02 GHz. Use two levels in
both models for this fit. On hardware the four measured populations below
would come from shots at the four phases of the second pulse.

.. code-block:: python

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

The quadratures give a signed detuning. Choose the Ramsey wait spacing so
the phase advances by less than π between samples over the expected detuning
range. With the charging energy held fixed, fit ``EJ`` by varying it until
the circuit's 0–1 transition matches the measured frequency, then reimport
the fitted circuit.

.. code-block:: python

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

.. code-block:: text
   :class: output

   Measured 0–1 frequency: 6.066637 GHz
   Reimported model: EJ = 20.02000 GHz

Save the device, calibration and experiment
-------------------------------------------

This device has a qubit at physical ID 0, its dedicated readout resonator at
source index 1, and a second qubit at physical ID 2. The resonator folds into
the first qubit's readout model. The controller wiring still uses IDs 0 and 2.
The layout ``[2, 0]`` gives the kernel logical qudit 0 on physical qudit 2.

.. code-block:: python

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

Add a stored pulse definition, then save and reload the device. The device file
preserves the spectrum, coupling operator matrices, layout, wiring and gate MLIR.
This synthetic example records the energies to the nearest Hz so the exported
tone frequencies are reproducible across eigensolvers. Here the amplitude is a
numeric argument. On an instrument, use the amplitude measured for the addressed
qudit.

.. code-block:: python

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

.. code-block:: text
   :class: output

   Recorded physical ID 2: 3 levels

``controller.json`` is the serialized program a controller backend consumes.
``experiment.mlir`` is the scheduled source. ``simulated-populations.json`` is
a small results file for this tutorial. The spectrum and operator matrices
inform the native Python CPU simulation. A target or controller export contains
the information needed for compilation or scheduling. A simulator must declare
that it supports these imported spectra and operators before running them.

To reopen a Pulse Lab result, use its recorded-run bundle. In the public Lab,
choose **Run → Recorded outputs → Recorded run → Download recorded run**,
then **Share → Open bundle** to inspect it. For a run stored by the native Lab,
``python -m pulselab get-run RUN_ID`` reopens the run data from its workspace.
Run the commands below from the ``pulse-lab`` checkout or with ``pulselab`` on
the Python path. Use the Lab's ``--state DIR`` option to select a local hub.
Export a local run with ``--run`` or a downloaded browser recording with
``--recording``. You can also pass a standalone recording downloaded from the
I/Q viewer. Add ``--include-iq`` for a local run with stored I/Q samples.

.. code-block:: shell

   python -m pip install xarray h5netcdf h5py
   python -m pulselab export-dataset results.nc --run RUN_ID --include-iq
   python -m pulselab export-dataset shared-results.nc --recording recorded-run.json

See `Pulse Lab's recording and sharing guide
<https://github.com/NVIDIA/cudaq-pulse/tree/main/pulse-lab#move-a-simulation-to-the-browser>`__
for eligible bundles and what each one contains.

Where to go next
----------------

- :doc:`import_quantum_metal` imports a chip drawn in Quantum Metal through
  its lumped model.
- :doc:`choose_control_hardware` compiles one chip's programs for several
  control systems and compares what each costs.
- :doc:`../../../tutorials/calibration_database` shows how to store and call
  more gates as Pulse MLIR.
- :doc:`kernel_to_controller` explains how to hand a scheduled program to a
  controller backend.
- :doc:`../../../user_guide/device_models` lists every rule of the import.
