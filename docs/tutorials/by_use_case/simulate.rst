..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulate a device
=================

.. meta::
   :description: Simulation tutorials: simulate pulse programs on a CPU or an NVIDIA GPU, sweep a Rabi chevron, and size a simulation before it runs.

For people who run programs without control electronics; see also
:doc:`../../simulation/index`. Read first: :doc:`../first_pulse_program`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: ../first_pulse_program
      :link-type: doc
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate it, sweep its amplitude, take shots and read the schedule

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Simulating on a GPU
      :link: ../../targets/transmons/tutorials/gpu_simulation
      :link-type: doc
      :link-alt: Simulating on a GPU

      Run a coupled pair on the CPU and then on a GPU (research preview)

      .. card-footer::

         Transmons

   .. grid-item-card:: A Rabi Chevron: Sweeping Two Values
      :link: ../rabi_chevron
      :link-type: doc
      :link-alt: A Rabi Chevron: Sweeping Two Values

      Sweep a drive's amplitude against its detuning in one call, read the grid and one member of it

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: A Storage Mode and Its Ancilla
      :link: ../../targets/cat_qubits/tutorials/storage_mode
      :link-type: doc
      :link-alt: A Storage Mode and Its Ancilla

      Drive and count a storage mode, lose its photons, measure an ancilla's dispersive shift and read a cat's parity (the cat-qubit target, in development)

      .. card-footer::

         Cat Qubits

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: ../simulation_size
      :link-type: doc
      :link-alt: Sizing a Simulation Before It Runs

      Work out a simulation's dimension, memory, steps and branches before it runs, and time a few small ones

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

A card whose last line names one target leads to a tutorial of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../../targets/transmons/tutorials/gpu_simulation
   ../rabi_chevron
   ../../targets/cat_qubits/tutorials/storage_mode
