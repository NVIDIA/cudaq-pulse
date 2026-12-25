..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Targets
========

.. meta::
   :description: The device types CUDA-Q Pulse compiles for and simulates: superconducting transmons, cat qubits and neutral atoms, each with its systems and tutorials.

A *target* is a kind of device CUDA-Q Pulse is built to describe, compile
for and simulate: its qudits, how they are driven, read and coupled, and
the model the simulator evolves. The compiler, the scheduler, the control
systems and the backends are the same for every target; what differs is
the device, written once on its own pages here.

Each target has the same parts:

- **the target page**: the device, its physics, its gates as pulses on its
  lines, a round of error correction on it, how it is simulated and how it
  maps onto the library, with what runs today;
- **a page for each shipped system**: a quantum system that comes with
  CUDA-Q Pulse, with its numbers and tables read from the system itself;
- **its tutorials**: the tutorials whose code runs on this target. Each is
  also listed under its use case in :doc:`../tutorials/index`, so a
  tutorial is found by what it does as well as by the device it runs on. A
  use-case tutorial that runs on several targets is one page with a tab for
  each, and the target's own page links it open on the target's tab;
- **its examples**: the example scripts of the target's folder of
  ``examples/``, which :doc:`../examples` also lists by use case.

What the pages of every target share (lines, kernels, scheduling, control
systems, exports, simulation options) is written once, in
:doc:`../user_guide/index` and :doc:`../simulation/index`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Transmons
      :link: transmons/index
      :link-type: doc
      :link-alt: Transmons

      Superconducting transmon qudits, driven by microwave pulses and read out through resonators. The shipped system transmon_surface17 is the one most tutorials run on.

   .. grid-item-card:: Cat Qubits
      :link: cat_qubits/index
      :link-type: doc
      :link-alt: Cat Qubits

      A qubit stored in two coherent states of a resonator, held by an engineered loss of photon pairs. A program on its storage, buffer, pump and ancilla compiles for a control system and simulates today, and the shipped system cat_chain holds a cat; the stabilized cat's other gates are planned.

   .. grid-item-card:: Neutral Atoms
      :link: neutral_atoms/index
      :link-type: doc
      :link-alt: Neutral Atoms

      Atoms held one by one in laser beams, a qubit in two ground levels and a Rydberg level through which two atoms interact. An atom's carriers, its decay, the blockade, the drive lines' limits and the shipped system atom_array run today; the rest is coming next.

.. toctree::
   :hidden:

   transmons/index
   cat_qubits/index
   neutral_atoms/index
