..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Calibrate a device
==================

.. meta::
   :description: Qubit calibration tutorials: Rabi, T1, Ramsey and echo coherence, dynamical decoupling of readout crosstalk, adaptive calibration and a flux CZ gate.

For people who tune up and characterize qubits. Read first:
:doc:`../../targets/transmons/tutorials/coherence`.

Today "a device" is the simulated model: these tutorials calibrate the
model of the built-in system, and on hardware the same kernels run through
a backend. The step that puts a measured value back into the system
description is "Follow a recalibration" in :doc:`../../targets/transmons/tutorials/own_quantum_system`.
"Idle Replacement" is in this group but is not a calibration step: it
protects a qubit while a neighbour is read out.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: ../../targets/transmons/tutorials/coherence
      :link-type: doc
      :link-alt: Coherence: T1, Ramsey and Echo

      Measure T1, Ramsey fringes and an echo on a simulated qubit

      .. card-footer::

         Transmons

   .. grid-item-card:: Idle Replacement: Decoupling a Readout's Crosstalk
      :link: ../../targets/transmons/tutorials/idle_replacement
      :link-type: doc
      :link-alt: Idle Replacement: Decoupling a Readout's Crosstalk

      Protect a qubit during a neighbour's readout with echo pulses

      .. card-footer::

         Transmons

   .. grid-item-card:: Adaptive Calibration in One Program
      :link: ../../targets/transmons/tutorials/adaptive_calibration
      :link-type: doc
      :link-alt: Adaptive Calibration in One Program

      Track a drifting T1 with an estimator that picks each wait during the run

      .. card-footer::

         Transmons

   .. grid-item-card:: A Flux CZ in the Calibration Database
      :link: ../../targets/transmons/tutorials/flux_cz
      :link-type: doc
      :link-alt: A Flux CZ in the Calibration Database

      Write a transmon pair's flux CZ as one definition, call it by name, and read its error as a CZ from the simulator

      .. card-footer::

         Transmons

A card whose last line names one target leads to a tutorial of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../../targets/transmons/tutorials/coherence
   ../../targets/transmons/tutorials/idle_replacement
   ../../targets/transmons/tutorials/adaptive_calibration
   ../../targets/transmons/tutorials/flux_cz
