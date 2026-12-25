..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Control Electronics API
=======================

.. meta::
   :description: API reference for pulse.electronics: compose control hardware from parts and derive the ControlSystem a quantum system compiles against.

``pulse.electronics`` composes control hardware from parts and derives the
``pulse.ControlSystem`` a quantum system compiles against. It is loaded on
first use: ``import cudaq_pulse`` does not import it.
:doc:`../user_guide/hardware_composition` explains the model, and
:example:`35_compose_control_hardware.py` builds a system end to end.

The system
----------

.. autoclass:: cudaq_pulse.electronics.System
   :members: control_system, explain, graph, with_measured, name_of, parts, lines, wires,
             measured

.. autoclass:: cudaq_pulse.electronics.Component

.. autofunction:: cudaq_pulse.electronics.replace

Instrument parts
----------------

.. autoclass:: cudaq_pulse.electronics.Part

.. autoclass:: cudaq_pulse.electronics.Sequencer

.. autoclass:: cudaq_pulse.electronics.Reference

.. autoclass:: cudaq_pulse.electronics.DAC

.. autoclass:: cudaq_pulse.electronics.ADC

.. autoclass:: cudaq_pulse.electronics.Tones

.. autoclass:: cudaq_pulse.electronics.Memory

.. autoclass:: cudaq_pulse.electronics.Discriminator

.. autoclass:: cudaq_pulse.electronics.Output

.. autoclass:: cudaq_pulse.electronics.Input

.. autoclass:: cudaq_pulse.electronics.FineDelay

.. autoclass:: cudaq_pulse.electronics.DigitalLink

.. autoclass:: cudaq_pulse.electronics.Wire

.. autoclass:: cudaq_pulse.electronics.Port
   :members: probe

Lines and their stages
----------------------

.. autoclass:: cudaq_pulse.electronics.QuantumElement
   :members: drive, readout

..
   Line has no index entry: the type hints of other modules name
   cudaq_pulse.compiler.Line by its short name.

.. autoclass:: cudaq_pulse.electronics.Line
   :no-index:
   :members: kind, element, hardware, delay_ns, gain_db

.. autoclass:: cudaq_pulse.electronics.Stage

.. autoclass:: cudaq_pulse.electronics.Cable
   :members: loss_db

.. autoclass:: cudaq_pulse.electronics.Attenuator
   :members: db

.. autoclass:: cudaq_pulse.electronics.Amplifier
