..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Estimate resources
==================

.. meta::
   :description: Estimate a pulse program's resources before it runs: length, line use, controller limits, a feedback round's stages, error budget and simulation size.

For people who size a program before it runs: what it takes of their
control electronics, of their qubits' coherence, or of a simulator. Read
first: :doc:`../schedule_resources`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: What a Program Takes: Reading a Schedule's Resources
      :link: ../schedule_resources
      :link-type: doc
      :link-alt: What a Program Takes: Reading a Schedule's Resources

      Read a program's length, its pulses, each line's busy and idle time and the drives at once, before it runs

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Checking a Program Against Controller Limits
      :link: ../../targets/transmons/tutorials/controller_headroom
      :link-type: doc
      :link-alt: Checking a Program Against Controller Limits

      State a controller's limits, read how much of each a round uses, and what a kept loop and the structured export save

      .. card-footer::

         Transmons

   .. grid-item-card:: Budgeting a Round's Errors from Coherence and Readout
      :link: ../error_budget
      :link-type: doc
      :link-alt: Budgeting a Round's Errors from Coherence and Readout

      Add each qubit's idle decay and dephasing, readout error and a bound for pulse time into a budget a round, and check it against a simulation

      .. card-footer::

         Transmons · Cat Qubits

   .. grid-item-card:: Breaking a Feedback Round into Its Stages
      :link: ../../targets/transmons/tutorials/round_budget
      :link-type: doc
      :link-alt: Breaking a Feedback Round into Its Stages

      Split a round with a decoder call into its stages, and see what feedback latency and a timeout add

      .. card-footer::

         Transmons

   .. grid-item-card:: Sizing a Simulation Before It Runs
      :link: ../simulation_size
      :link-type: doc
      :link-alt: Sizing a Simulation Before It Runs

      Work out a simulation's dimension, memory, steps and branches before it runs, and time a few small ones

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Performance and Cost
      :link: ../../performance
      :link-type: doc
      :link-alt: Performance and Cost

      What a compile costs and what it grows with, what a second call costs, and what checking and exporting a program cost, with the commands that measure them

A card whose last line names one target leads to a tutorial of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../schedule_resources
   ../../targets/transmons/tutorials/controller_headroom
   ../error_budget
   ../../targets/transmons/tutorials/round_budget
   ../simulation_size
