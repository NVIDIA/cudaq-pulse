..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Run feedback and error correction
=================================

.. meta::
   :description: Quantum feedback and error correction tutorials: active reset, branches on readouts, real-time decoding with a deadline, kept loops and T-state injection.

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Read first: :doc:`../measure_and_react`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React: Active Qubit Reset
      :link: ../measure_and_react
      :link-type: doc
      :link-alt: Measure and React: Active Qubit Reset

      Branch on a readout during a shot: read a qudit out and flip it back only if it read 1

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Many Rounds: Kept Loops, Periods and Early Exits
      :link: ../many_rounds
      :link-type: doc
      :link-alt: Many Rounds: Kept Loops, Periods and Early Exits

      Run a round a thousand times as one loop, hold it to a period and leave it on a readout

      .. card-footer::

         Transmons · Cat Qubits · Neutral Atoms

   .. grid-item-card:: Calling Classical Code During Quantum Runtime
      :link: ../../targets/transmons/tutorials/classical_calls
      :link-type: doc
      :link-alt: Calling Classical Code During Quantum Runtime

      Call a decoder during a shot, with a deadline and a fallback

      .. card-footer::

         Transmons

   .. grid-item-card:: Real-Time Decoding with a Deadline
      :link: ../../targets/transmons/tutorials/realtime_decoding
      :link-type: doc
      :link-alt: Real-Time Decoding with a Deadline

      Decode a repetition code's syndrome with a deadline, and fall back to a table when the decoder is late

      .. card-footer::

         Transmons

   .. grid-item-card:: T-State Injection with Repeat-Until-Success
      :link: ../../targets/transmons/tutorials/t_state_injection
      :link-type: doc
      :link-alt: T-State Injection with Repeat-Until-Success

      Prepare a T state, measure it by tomography and improve it with a herald

      .. card-footer::

         Transmons

   .. grid-item-card:: Breaking a Feedback Round into Its Stages
      :link: ../../targets/transmons/tutorials/round_budget
      :link-type: doc
      :link-alt: Breaking a Feedback Round into Its Stages

      Split a round with a decoder call into its stages, and see what feedback latency and a timeout add

      .. card-footer::

         Transmons

A card whose last line names one target leads to a tutorial of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../measure_and_react
   ../many_rounds
   ../../targets/transmons/tutorials/classical_calls
   ../../targets/transmons/tutorials/realtime_decoding
   ../../targets/transmons/tutorials/t_state_injection
