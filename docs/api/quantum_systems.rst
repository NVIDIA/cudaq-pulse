..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Quantum system API
==================

.. meta::
   :description: API reference for quantum systems: pulse.quantum_system, the shipped systems such as transmon_surface17, registering your own, and drift models.

.. autofunction:: cudaq_pulse.quantum_system

.. autoclass:: cudaq_pulse.QuantumSystem
   :members:

.. autoclass:: cudaq_pulse.Qudit
   :members:

.. autoclass:: cudaq_pulse.Register
   :members:

.. _shipped-quantum-systems:

Shipped quantum systems
-----------------------

``pulse.systems`` has a function for each shipped quantum system. Each builds
the system its name gives ``pulse.quantum_system``, and the two are equal:
``pulse.systems.cat_chain(3) == pulse.quantum_system("cat_chain:3")``.
``dir(pulse.systems)`` lists them; what a system is built from is on
:doc:`quantum_system_components`.

.. autofunction:: cudaq_pulse.systems.transmon_surface17

.. autofunction:: cudaq_pulse.systems.transmon_lattice

.. autofunction:: cudaq_pulse.systems.cat_chain

.. autofunction:: cudaq_pulse.systems.atom_array

Registering quantum systems
---------------------------

.. autofunction:: cudaq_pulse.systems.register_quantum_system

.. autofunction:: cudaq_pulse.systems.available_quantum_systems

Clocks
------

A quantum system's ``clock_ghz`` is its program clock. A controller with a slower
clock, or several cycles per timestep, starts operations only every few
program cycles, its lines' :ref:`timestep <timestep>`; ``round_duration``
rounds a length to whole timesteps in a kernel.

.. autofunction:: cudaq_pulse.round_duration

.. autoclass:: cudaq_pulse.RoundDirection
   :members:
   :undoc-members:

Times with units
----------------

A bare int duration is a number of cycles of the program clock.
``20 * pulse.ns`` is a time: the compiler converts it to cycles exactly,
for the quantum system the kernel compiles for, and rejects a time that is not a
whole number of cycles. A plain float in a duration is an error, since it
could mean either.

.. autoclass:: cudaq_pulse.Time

The units, each a ``Time``:

.. autodata:: cudaq_pulse.ns
   :no-value:

   One nanosecond.

.. autodata:: cudaq_pulse.us
   :no-value:

   One microsecond.

.. autodata:: cudaq_pulse.ms
   :no-value:

   One millisecond.

.. autodata:: cudaq_pulse.s
   :no-value:

   One second.

Errors are on :doc:`errors`; what a quantum system is built from is on
:doc:`quantum_system_components`.

Control systems
---------------

A quantum system's ``control_system`` is the controllers that play it, their wiring
and the links beside them. ``pulse.controller("vendor.model", drive_lines=...,
readout_lines=...)`` loads a ``Controller`` from an installed description (or
a TOML file, by path) with the installation's wiring; each file is parsed
once. The wiring includes ``peer_latency_cycles``: the latency of an
outcome the controller reads to each receiving controller, counted in the
sending controller's own cycles and keyed by the receiver's index in the
control system (one number for every receiver; a receiver not listed: 0).
``QuantumSystem.as_dict()`` writes the whole QPU as one system file, format
``cudaq-pulse.system/1`` (``cudaq-pulse.system/2`` when it holds the gates'
definitions, :doc:`../user_guide/calibrations`), which ``QuantumSystem.load`` reads back, raising a
``QuantumSystemDefinitionError`` that lists every problem with its line.
``python -m cudaq_pulse.doctor --system NAME|FILE`` checks a registered
quantum system or a system file.

A controller's ``processors`` run the classical functions called on their
links. Compiling checks each function there (the operations it uses, its
size, its state and its compute time at the processor's ``cycles_per_op``, an
``OpCycles`` such as ``OpCycles(div=20)``, against its ``max_latency_ns``) and
each processor's totals; a processor with ``OpClass.LOOP`` ``unsupported``
runs loops unrolled, and their size is counted so.
``scheduled.controller_usage`` is the report: ``print`` it for a table, or
read ``.within_limits`` and ``.controllers[i].processors[j]``. In a
description or a system file, a processor is a ``[[processors]]`` table,
with ``[processors.dispatch_keys]`` beneath it.

.. autoclass:: cudaq_pulse.Controller
   :members: as_dict, supports_capability

.. autoclass:: cudaq_pulse.ControlSystem
   :members: as_dict

.. autoclass:: cudaq_pulse.Processor
   :members:

.. autoclass:: cudaq_pulse.Capability
   :members:
   :undoc-members:

.. autoclass:: cudaq_pulse.Link
   :no-index:

Parameter drift
---------------

.. automodule:: cudaq_pulse.quantum_systems.drift
   :members: Drift, OrnsteinUhlenbeck, Telegraph, RandomWalk, ConstantRate, LogWalk, ParameterDrift

Cat qubits
----------

.. automodule:: cudaq_pulse.quantum_systems.cat
   :members: CatModel, pump_fill, two_photon_exchange

Neutral atoms
-------------

.. automodule:: cudaq_pulse.quantum_systems.neutral_atom
   :members: NeutralAtomModel, FluorescenceReadout

Calibrations and the transmon circuit model
-------------------------------------------

.. autoclass:: cudaq_pulse.quantum_systems.Calibration
   :members:

.. automodule:: cudaq_pulse.quantum_systems.transmon_model
   :members: TransmonCircuit, ChargeCoupledPair, anchored_charge_coupling_hz
