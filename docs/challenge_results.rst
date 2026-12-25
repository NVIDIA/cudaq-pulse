..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Challenge Results
=================

.. meta::
   :description: Verified results of the CUDA-Q Pulse challenges: self-scoring pulse-level exercises such as active reset, listed in the order they were posted.

This page lists every verified result of the
`challenges <https://github.com/NVIDIA/cudaq-pulse/tree/main/challenges>`_ (see
:ref:`examples-challenges`). Starter challenges have no ranking: a result is listed for the rungs
it passes, in the order the entries were posted.

How a result is verified
------------------------

An entry is a file posted in a comment on the challenge's issue. We run that file, unchanged,
with the challenge's scorer on the commit of ``main`` named in the table, and list the rungs the
scorer prints. Where the entrant gave a ``SEED``, we repeat that run and compare its numbers with
the posted ones. Where the scorer draws new hidden qubits on every run and no seed was given, the
numbers in the table are those of our own run, and they differ from the posted ones by chance
alone.

To add your result, post your ``SCORE`` line and your file on the challenge's issue. Once we
have run it, it is added here and to the table at the top of the issue.

Find the pi pulse
-----------------

Halve the length of qubit Z4's calibrated X pulse, to 20 ns. Silver: ``P1 >= 0.999`` and
``P2 <= 0.0002``. The scorer prints the same numbers on every run.
Issue: `#185 <https://github.com/NVIDIA/cudaq-pulse/issues/185>`_.

.. list-table::
   :header-rows: 1
   :widths: 22 12 10 36 20

   * - Entrant
     - Posted
     - Rungs
     - Result
     - Verified on
   * - `kleitonbernardino-lab <https://github.com/NVIDIA/cudaq-pulse/issues/185#issuecomment-7334942264>`_
     - 2026-12-02
     - Bronze, silver
     - ``P1=0.999606 P2=0.000037``, peak amplitude 0.3630: ``drag()`` with sigma 3.5 ns and
       beta 0.47 ns
     - ``main`` at ``b615e4cd3``
   * - `WeAreResilience <https://github.com/NVIDIA/cudaq-pulse/issues/185#issuecomment-7452149227>`_
     - 2026-12-06
     - Bronze, silver
     - ``P1=0.999624 P2=0.000023``, peak amplitude 0.3734: ``drag()`` with a -10.25 MHz
       detuning
     - ``main`` at ``b615e4cd3``

Mystery qubit
-------------

Measure the T1 of 20 hidden qubits from shots alone. Silver: every estimate within 5 % of the
true T1, with at most 10,000 shots per qubit on average. Fewer shots is better.
Issue: `#186 <https://github.com/NVIDIA/cudaq-pulse/issues/186>`_.

.. list-table::
   :header-rows: 1
   :widths: 22 12 10 36 20

   * - Entrant
     - Posted
     - Rungs
     - Result
     - Verified on
   * - `kleitonbernardino-lab <https://github.com/NVIDIA/cudaq-pulse/issues/186#issuecomment-7334942511>`_
     - 2026-12-02
     - Bronze, silver
     - 170,000 shots (8,500 per qubit); worst estimate 3.1 % off in our run
     - ``main`` at ``b615e4cd3``
   * - `WeAreResilience <https://github.com/NVIDIA/cudaq-pulse/issues/186#issuecomment-7452149469>`_
     - 2026-12-06
     - Bronze, silver
     - 196,000 shots (9,800 per qubit); worst estimate 2.5 % off, the posted ``SEED`` repeated
     - ``main`` at ``b615e4cd3``

Benchmark it yourself
---------------------

Find the error of a calibrated X90 pulse by randomized benchmarking, on five hidden qubits.
Silver: every estimate within 10 % of the exact error, from at most 8 sequences per call.
Issue: `#187 <https://github.com/NVIDIA/cudaq-pulse/issues/187>`_.

.. list-table::
   :header-rows: 1
   :widths: 22 12 10 36 20

   * - Entrant
     - Posted
     - Rungs
     - Result
     - Verified on
   * - `kleitonbernardino-lab <https://github.com/NVIDIA/cudaq-pulse/issues/187#issuecomment-7334942762>`_
     - 2026-12-02
     - Bronze, silver
     - Worst deviation 5.50 % in our run, 6 sequences
     - ``main`` at ``b615e4cd3``
   * - `WeAreResilience <https://github.com/NVIDIA/cudaq-pulse/issues/187#issuecomment-7452149741>`_
     - 2026-12-06
     - Bronze, silver
     - Worst deviation 3.56 %, 8 sequences, the posted ``SEED`` repeated
     - ``main`` at ``f7005cfbe``
