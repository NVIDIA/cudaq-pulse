..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

:orphan:

Controller Backends
===================

.. meta::
   :description: Controller backends in CUDA-Q Pulse: where to describe a controller, read the program a backend receives, and write and validate a backend of your own.

This page was divided in three:

- :doc:`control_systems` describes a controller to the compiler: its
  fields, clocks, lines, waveform memory and limits.
- :doc:`backend_program` describes the program a backend receives: every
  key, event and run-time expression.
- :doc:`writing_backends` shows a minimal backend, and how to use and
  validate one.

.. lang-only:: rust

   The :example:`text backend <rust/controller_backend/text_backend.rs>`
   replays flat exports as text. The
   :example:`sequencer backend <rust/controller_backend/sequencer_backend.rs>`
   constructs waveform memory and per-channel instructions, then reads back
   the timing from the emitted program.

.. raw:: html

   <span id="exporting-a-program"></span>
   <span id="run-time-expressions"></span>
   <span id="the-structured-format"></span>
   <span id="clocks"></span>
   <span id="writing-a-controller-backend"></span>
   <span id="id1"></span>
   <span id="timestep"></span>
   <span id="line-delays"></span>
   <span id="shared-lines"></span>
   <span id="broadcast-lines"></span>
   <span id="waveform-memory"></span>
   <span id="controller-limits"></span>
   <span id="update-buses"></span>
   <span id="a-minimal-backend"></span>
   <span id="using-a-backend"></span>
   <span id="validating-a-backend"></span>
   <span id="errors"></span>
   <span id="cost"></span>

.. list-table:: Where each section went
   :header-rows: 1
   :widths: 40 60

   * - Section
     - Now in
   * - Exporting a program
     - :ref:`Exporting a program <backend-program-exporting>` in
       :doc:`backend_program`
   * - Run-time expressions
     - :ref:`Run-time expressions <backend-program-run-time-expressions>`
       in :doc:`backend_program`
   * - The structured format
     - :ref:`The structured format <backend-program-structured-format>` in
       :doc:`backend_program`
   * - Clocks
     - :ref:`Clocks <control-systems-clocks>` in :doc:`control_systems`
   * - Line delays
     - :ref:`Line delays <line-delays>` in :doc:`control_systems`
   * - Shared lines
     - :ref:`Shared lines <control-systems-shared-lines>` in
       :doc:`control_systems`
   * - Broadcast lines
     - :ref:`Broadcast lines <control-systems-broadcast-lines>` in
       :doc:`control_systems`
   * - Waveform memory
     - :ref:`Waveform memory <control-systems-waveform-memory>` in
       :doc:`control_systems`
   * - Controller limits
     - :ref:`Controller limits <control-systems-controller-limits>` in
       :doc:`control_systems`
   * - Update buses
     - :ref:`Update buses <control-systems-update-buses>` in
       :doc:`control_systems`
   * - A minimal backend
     - :ref:`A minimal backend <writing-backends-minimal-backend>` in
       :doc:`writing_backends`
   * - Using a backend
     - :ref:`Using a backend <writing-backends-using>` in
       :doc:`writing_backends`
   * - Validating a backend
     - :ref:`Validating a backend <writing-backends-validating>` in
       :doc:`writing_backends`
   * - Errors
     - :ref:`Errors <writing-backends-errors>` in :doc:`writing_backends`
   * - Cost
     - :ref:`Cost <writing-backends-cost>` in :doc:`writing_backends`
