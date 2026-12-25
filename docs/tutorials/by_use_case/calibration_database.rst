..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Calibration Database
========================

.. meta::
   :description: Calibration database tutorials: keep a device's gates in its system file as pulse kernels, call them by name, and run them on any controller.

For people who keep a device's gates as Pulse MLIR in its system file, and
write programs that call them by name. Read first:
:doc:`../calibration_database`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Keeping a Device's Gates in Its System File
      :link: ../calibration_database
      :link-type: doc
      :link-alt: Keeping a Device's Gates in Its System File

      Write two gates as kernels, keep them in the system file, load a shot that calls them, then give a gate a new number and a new shape

   .. grid-item-card:: One Gate for Each Qudit
      :link: ../calibration_database_qudits
      :link-type: doc
      :link-alt: One Gate for Each Qudit

      Give qudits their own numbers through one definition, and a qudit its own gate under a name of its own

   .. grid-item-card:: Reading Out and Branching on Gate Calls
      :link: ../calibration_database_readouts
      :link-type: doc
      :link-alt: Reading Out and Branching on Gate Calls

      Read a qudit out with a gate call, branch on its measurement, and see the correction wait for the feedback latency

   .. grid-item-card:: Gates on a Controller's Limits and Grids
      :link: ../calibration_database_limits
      :link-type: doc
      :link-alt: Gates on a Controller's Limits and Grids

      Load one shot on three control systems, and read where the copies made for one drive at a time and a coarser grid put each pulse

The tutorials are in reading order. The block itself is documented in :doc:`../../user_guide/calibrations`,
how calls of a definition are placed and copied in
:doc:`../../architecture/calibration_database`, and its Python and C++
names in :doc:`../../api/calibration_database`. All the groups are on
:doc:`../index`.

.. toctree::
   :hidden:

   ../calibration_database
   ../calibration_database_qudits
   ../calibration_database_readouts
   ../calibration_database_limits
