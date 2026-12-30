..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Bring up control electronics
============================

.. meta::
   :description: Control electronics tutorials: describe your FPGA and AWG controllers, check programs against their limits, and write the backend that feeds your sequencers.

For people who own the FPGA or AWG stack and write the backend that feeds
it. Read first: :doc:`../control_electronics`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: From a Kernel to Your Control Electronics
      :link: ../control_electronics
      :link-type: doc
      :link-alt: From a Kernel to Your Control Electronics

      Describe a control system, compile for it and lower a program to per-channel sequencer instructions

   .. grid-item-card:: Compose Your Control Hardware from Parts
      :link: ../compose_control_hardware
      :link-type: doc
      :link-alt: Compose Your Control Hardware from Parts

      Declare sequencers, converters, tone banks and cables once, derive the control system, and see a measured link latency in the schedule

      .. card-footer::

         Transmons · Cat Qubits

   .. grid-item-card:: Coupling Lines on Your Controller
      :link: ../coupling_lines
      :link-type: doc
      :link-alt: Coupling Lines on Your Controller

      Fetch a transmon's coupling line or a cat's pump, give its output a peak and a slew in volts, and read what a backend gets

      .. card-footer::

         Transmons · Cat Qubits

   .. grid-item-card:: One QPU, Several Control Systems
      :link: ../../targets/transmons/tutorials/control_systems
      :link-type: doc
      :link-alt: One QPU, Several Control Systems

      Put five control systems under one chip and see what latency and limits cost

      .. card-footer::

         Transmons

   .. grid-item-card:: From Kernel to Controller
      :link: ../../targets/transmons/tutorials/kernel_to_controller
      :link-type: doc
      :link-alt: From Kernel to Controller

      Read the exported program, then write, register and validate a small backend

      .. card-footer::

         Transmons

   .. grid-item-card:: Choose Control Hardware for a Chip
      :link: ../../targets/transmons/tutorials/choose_control_hardware
      :link-type: doc
      :link-alt: Choose Control Hardware for a Chip

      Lay an imported chip's lines out on control systems of different sizes and read what a syndrome round takes on each

      .. card-footer::

         Transmons

   .. grid-item-card:: Lowering to Your Controller's Instruction Set
      :link: ../isa_lowering
      :link-type: doc
      :link-alt: Lowering to Your Controller's Instruction Set

      Lower a program to a toy controller's instruction set, one kind of event at a time (experimental)

   .. grid-item-card:: Getting More out of Your Controller's Instruction Set
      :link: ../isa_limits
      :link-type: doc
      :link-alt: Getting More out of Your Controller's Instruction Set

      See what the compiler does about six controller limits, so a small instruction set is enough (experimental)

   .. grid-item-card:: Checking a Program Against Controller Limits
      :link: ../../targets/transmons/tutorials/controller_headroom
      :link-type: doc
      :link-alt: Checking a Program Against Controller Limits

      State a controller's limits, read how much of each a round uses, and what a kept loop and the structured export save

      .. card-footer::

         Transmons

   .. grid-item-card:: An Atom Array's Control Electronics
      :link: neutral-atoms-control-electronics
      :link-type: ref
      :link-alt: An Atom Array's Control Electronics

      The global laser, a deflector's spots, moving tweezers and the camera as lines of one controller, the limits the compiler holds them to and what a backend reads

      .. card-footer::

         Neutral atoms

A card whose last line names one target leads to a page of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../control_electronics
   ../compose_control_hardware
   ../coupling_lines
   ../../targets/transmons/tutorials/control_systems
   ../../targets/transmons/tutorials/kernel_to_controller
   ../../targets/transmons/tutorials/choose_control_hardware
   ../isa_lowering
   ../isa_limits
