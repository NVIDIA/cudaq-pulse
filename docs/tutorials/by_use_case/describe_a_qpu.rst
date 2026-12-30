..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Describe a QPU
==============

.. meta::
   :description: Describe your own QPU to CUDA-Q Pulse: qudits, couplings, coherence times and calibrated pulses from measured numbers, in Python or a system file.

For people with a device of their own. Read first:
:doc:`../../targets/transmons/tutorials/own_quantum_system`.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Describe Your Own Quantum System
      :link: ../../targets/transmons/tutorials/own_quantum_system
      :link-type: doc
      :link-alt: Describe Your Own Quantum System
      :columns: 12 12 8 8

      Describe qudits, a coupling and calibrated pulses from measured numbers, and save them to a file

      .. card-footer::

         Transmons

   .. grid-item-card:: Import a Chip from Its Circuit Model
      :link: ../../targets/transmons/tutorials/import_scqubits
      :link-type: doc
      :link-alt: Import a Chip from Its Circuit Model
      :columns: 12 12 8 8

      Turn a circuit model's levels, matrix elements and couplings into qudits, readouts and couplings, and simulate it

      .. card-footer::

         Transmons

   .. grid-item-card:: Import a Chip from Its Layout
      :link: ../../targets/transmons/tutorials/import_quantum_metal
      :link-type: doc
      :link-alt: Import a Chip from Its Layout
      :columns: 12 12 8 8

      Turn a layout's lumped circuit analysis into a chip to program, with each readout resonator on the pad it reads

      .. card-footer::

         Transmons

A card whose last line names one target leads to a tutorial of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
A device's gates kept as Pulse MLIR in its system file have a section of
their own: :doc:`calibration_database`.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../../targets/transmons/tutorials/own_quantum_system
   ../../targets/transmons/tutorials/import_scqubits
   ../../targets/transmons/tutorials/import_quantum_metal
