..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _writing-custom-passes:

Write Your Own Passes
=====================

.. meta::
   :description: Extend the CUDA-Q Pulse compiler with Python or Rust schedule checks and load C++ MLIR passes to inspect or rewrite the Pulse-dialect module.

Compiling a kernel runs the built-in pipeline (the passes of ``passes=`` and
a schedule) on an in-memory Pulse-dialect MLIR module. You can extend it in
two ways, each shown by a runnable example in ``examples/custom_passes/``.

Checks in Python
----------------

Inspect the scheduled events to compute the total number of drive cycles.
Python exposes :class:`~cudaq_pulse.compiler.ScheduledEvent` records through
``ScheduledKernel.schedule``. Rust exposes activity through ``Scheduled::events``.

.. code-block:: python

   import cudaq_pulse as pulse

   def total_drive_time(scheduled: pulse.ScheduledKernel) -> int:
       return sum(e.end - e.start for e in scheduled.schedule if e.kind == "drive")

.. rust-code:: user_guide/custom_passes.rs
   :region: total_drive_time
   :example-source: custom_passes/python_pass.rs

The runnable :example:`Python check <custom_passes/python_pass.py>` and
:example:`Rust check <rust/custom_passes/python_pass.rs>` report the same
concurrent-drive violations for the ASAP schedule. Both checks pass under
resource-constrained scheduling (RCP) with the two-drive limit configured.

Transforms in C++
-----------------

Passes that rewrite the IR are MLIR passes. ``cudaq-pulse-opt`` loads them
from a plugin library with ``--load-pass-plugin``:

.. code-block:: bash

   cudaq-pulse-opt --load-pass-plugin=PulseExamplePlugin.so \
       --pass-pipeline='builtin.module(pulse-example-drive-count)' kernel.mlir

``examples/custom_passes/cpp/DriveCount.cpp`` is a complete plugin: a pass
class plus the ``mlirGetPassPluginInfo`` entry point that registers it. Its
``CMakeLists.txt`` builds it against the same MLIR toolchain as CUDA-Q Pulse,
either as part of the CUDA-Q Pulse build or on its own. Built on its own, it
loads into the ``cudaq-pulse-opt`` a wheel installs, as
``tools/ci/opt-plugin-test.sh`` checks; the wheels carry no MLIR headers, so
build plugins against the toolchain ``tools/fetch-mlir-toolchain.py``
fetches. Get a kernel's MLIR from ``ScheduledKernel.mlir()`` to run plugin passes on
it.
