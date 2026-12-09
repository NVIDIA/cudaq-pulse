..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Architecture
============

How the compiler works inside, for people who extend it or want to know
what happens between a kernel and a scheduled program. Read
:doc:`pipeline` first: it follows one kernel from Python to the scheduled
program and on to control electronics or a simulator.

.. toctree::
   :maxdepth: 2

   pipeline
   dialects
   mlir_passes
   calibration_database
