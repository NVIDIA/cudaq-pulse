..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Import a Chip from Its Layout
=============================

.. meta::
   :description: Extract capacitances from a layout in Quantum Metal, build a lumped circuit model, and import its qudits and couplings into CUDA-Q Pulse.

A chip drawn in Quantum Metal reaches a Hamiltonian in two steps: Metal's
electrostatics gives the capacitance of every metal island, and its lumped
model turns those capacitances, the junctions and the inductors into a
scqubits ``HilbertSpace``. cudaq-pulse takes the lumped model as it is and
asks it for that space. It imports nothing of Metal or scqubits.

What you'll learn:

- how a layout becomes qudits and couplings in one call;
- how to keep a bus resonator a mode of its own;
- what an analysis object has to offer, so any layout tool can do the same.

Compile a pulse on a Metal model
--------------------------------

Use Python 3.12–3.14 with a CUDA-Q Pulse installation that includes
``from_spectrum``. Download :example:`transmon/import_metal_device.py` and
:download:`import_metal_capacitance.csv <../../../../examples/transmon/import_metal_capacitance.csv>`
into the same directory. The example's default input is a small, synthetic
Maxwell capacitance matrix with labeled nodes, including ground. Its values are
in fF. The script supplies the junction and bus inductances in nH.

.. code-block:: shell

   python -m pip install "quantum-metal==0.10.2" "scqubits==5.0"
   python import_metal_device.py

This Quantum Metal distribution is imported as ``qiskit_metal``. The example
builds a real ``Cell`` and ``CompositeSystem`` from the matrix, imports it into
CUDA-Q Pulse, then compiles and simulates a pulse with the two transmons and bus
present. The imported physical IDs are ``[0, 1, 2]``. The model imports three
levels per mode and the quick run simulates two of them. The waits on Q1 and the bus put both modes in the simulation
subspace, so their couplings are handled there directly.

.. literalinclude:: ../../../../examples/transmon/import_metal_device.py
   :language: python
   :pyobject: build_device
   :class: fragment

Metal's LOM builder supplies bare eigenvalues and coupling coefficients in MHz,
even if scqubits reports its default unit label as GHz. Set ``energy_unit="MHz"``
for this import. The coefficient uses the same unit unless ``coupling_unit`` is
set. Supply measured T1 and T2* in microseconds when available. The bus keeps its
couplings and its own mode through ``resonators={2: "mode"}``. For a designated
readout, ``readouts={resonator: qudit}`` takes the original subsystem IDs.

The Metal release used here builds capacitive interactions. If Metal reports an
unsupported inductive interaction, supply a circuit model with supported
interaction terms. Check that row and column labels, including ground, match
the model's nodes before fitting or importing the capacitance model. Pass
``--capacitance chip.csv`` to use a different matrix with this example's node
labels, or adapt ``build_device`` to the labels and inductances of your chip.

Extract capacitance from a layout
---------------------------------

To run the same example from a geometry, install the FEM extra and rerun with
``--extract``. This example uses Gmsh and scikit-fem. It runs without opening
Quantum Metal's graphical editor.

.. code-block:: shell

   python -m pip install "quantum-metal[skfem]==0.10.2" "scqubits==5.0"
   python import_metal_device.py --extract

Two transmon pockets sit 1.6 mm apart with a bus bar beneath them. The
solver returns the reduced matrix in farads. Convert it to fF and add
the ground row and column before handing it to the lumped model. The example
closes a Gmsh session it created, including if meshing raises an exception.

.. literalinclude:: ../../../../examples/transmon/import_metal_device.py
   :language: python
   :pyobject: extract_capacitance
   :class: fragment

The separate :download:`import_quantum_metal.py <../../../tutorials/scripts/import_quantum_metal.py>`
walkthrough below shows the object protocol using a small circuit, so it can run
without Metal or scqubits. :doc:`import_scqubits` covers how to use, calibrate and
save the imported device.

What a layout tool has to offer
-------------------------------

Any object whose ``add_interaction()`` returns a space with a
``subsystem_list`` and an ``interaction_list`` imports the same way; the
space need not come from scqubits. Here, a model of one transmon and its
readout resonator, its levels given as tables in GHz:

.. code-block:: python

   import numpy as np

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import DispersiveReadout


   class Table:
       """Levels and the matrix of one operator, as a circuit model gives them."""

       def __init__(self, energies, operator):
           self._energies, self._operator = np.asarray(energies), np.asarray(operator)

       def eigenvals(self, evals_count):
           return self._energies[:evals_count]

       def matrixelement_table(self, operator, evals_count):
           return self._operator[:evals_count, :evals_count]


   class Term:
       def __init__(self, g, first, second):
           self.g_strength, self.operator_list = g, [first, second]


   class Space:
       def __init__(self, subsystems, terms):
           self.subsystem_list, self.interaction_list = subsystems, terms


   class LumpedModel:
       def add_interaction(self):
           transmon = Table(
               [0.0, 4.8738, 9.5186],
               [[0.0, 1.1544, 0.0], [1.1544, 0.0, 1.5946], [0.0, 1.5946, 0.0]],
           )
           a = np.diag(np.sqrt([1.0, 2.0]), 1)
           resonator = Table([0.0, 7.0, 14.0], a + a.T)
           return Space(
               [transmon, resonator], [Term(0.06, (0, "n_operator"), (1, "n_operator"))]
           )


   system = pulse.QuantumSystem.from_spectrum(
       LumpedModel(), name="one", t1_us=80.0, t2_star_us=60.0
   )
   q = system.physical_qudits[0]
   print(sorted(system.physical_qudits))  # [0]
   print(f"{q.frequency_hz / 1e9:.4f} GHz")  # 4.8712 GHz
   assert isinstance(q.readout, DispersiveReadout)
   assert q.readout.dispersive_shift_hz is not None
   print(f"{q.readout.dispersive_shift_hz / 1e6:.3f} MHz")  # -0.299 MHz

The resonator couples to the transmon alone, so it is the transmon's
readout, and the transmon's levels are those it dresses.

Hand off a circuit file
-----------------------

To transfer a model between environments, use a ``cudaq-pulse.circuit/1``
document. A bare handoff holds the reduced capacitance matrix in farads,
branch inductances in henries, terminal labels, and branch roles. The ground
terminal is named separately from the reduced capacitance matrix. Here a small
synthetic device has one transmon and one dedicated readout resonator.

.. code-block:: python

   from cudaq_pulse.quantum_systems.circuit import load_circuit, save_circuit

   handoff = {
       "format": "cudaq-pulse.circuit/1",
       "name": "layout-handoff",
       "kind": "bare",
       "provenance": {"source": "synthetic capacitance example"},
       "bare": {
           "reference_ground": "ground",
           "terminals": ["q0", "r0"],
           "capacitance_f": [[80e-15, -2e-15], [-2e-15, 160e-15]],
           "inductance_h": [[10e-9, 0.0], [0.0, 3e-9]],
           "branches": [
               {"id": "Q0", "kind": "josephson", "terminals": ["q0", "ground"], "role": "qudit",
                "t1_us": 80.0, "t2_star_us": 60.0},
               {"id": "R0", "kind": "linear", "terminals": ["r0", "ground"], "role": "readout", "reads": "Q0"},
           ],
       },
   }
   save_circuit(handoff, "layout.circuit.json")
   imported = load_circuit("layout.circuit.json")
   assert imported.physical_qudits[0].readout is not None
   print(f"Physical IDs: {list(imported.physical_qudits)}")

.. code-block:: text
   :class: output

   Physical IDs: [0]

Use a ``kind="dressed"`` handoff when the source already gives dressed mode
energies, conditional readout frequencies, and any Kerr terms in Hz. Each mode
declares its role and a readout names the qudit it reads. To distribute the
resulting Pulse device with stored calibrations and wiring, save its
``as_dict()`` output as shown in :doc:`import_scqubits`.

**Palace.** Use ``palace_matrix(path, labels, quantity="capacitance")``
from ``cudaq_pulse.quantum_systems.circuit`` to read the grounded Maxwell
matrix in ``terminal-C.csv``. Map every numeric solver ID to a terminal
name. Use the returned names for both matrix axes and for
``bare.terminals``. For ``terminal-M.csv``, use
``quantity="inductance"`` and map the solver IDs to branch names. Order
``bare.branches`` by the returned names before attaching the matrix.
Both exports already use SI units.

**pyEPR.** Pass one ``QuantumAnalysis.results[variation]`` entry to
``pyepr_circuit`` with a ``name``, the ``variation`` key, and
``modes`` keyed by position in the result's frequency array. Give each
selected mode an ID and role. A dedicated readout also names its qudit
with ``reads``. The default uses ``f_ND`` and ``chi_ND``.
Set ``numeric=False`` for ``f_1`` and ``chi_O1``. The adapter converts
MHz to Hz, translates the Kerr signs, and records the method and mode
positions. Save the returned document with ``save_circuit``.

Where to go next
----------------

- :doc:`choose_control_hardware` costs a chip of hundreds of pockets,
  imported this way, against several control systems.
- :doc:`../../../user_guide/device_models` lists every rule of the import.
