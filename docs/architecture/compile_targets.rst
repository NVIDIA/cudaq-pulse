..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Compile targets
===============

.. meta::
   :description: See how a CUDA-Q Pulse compile target stores clocks, carriers, line grids, tones and calibrations so Rust can compile for a Python quantum system.

The Rust frontend reads the compilation data of a Python quantum system
from the internal ``cudaq-pulse.target/1`` format. To write a target, use a
registered system name or a system file.

.. code-block:: bash

    python -m cudaq_pulse._target transmon_lattice:4 > target.json

A target carries the program clock in GHz and its exact ratio
``[numerator, denominator]``, the carrier count and ids, and the two dense
frequency tables indexed by carrier id. The carrier count is the length of
the contiguous prefix from carrier 0. The table can extend past that
prefix when the system has nonconsecutive carrier ids. The layout lists
the ordered physical carrier ids, and site coordinates and zones describe
the geometry used by move lines.

The tone table groups a default transition and all available frequencies
in Hz by carrier and readout role. Each transition is ``[lower, upper]``.
Each drive or readout line has a grid in program cycles and a sample rate
``[n, d]`` for ``n`` samples every ``d`` program cycles. The default rate
is ``[1, 1]``. A coupling line specifies its own grid in program cycles or
``0`` to use its controller's grid. Its sample rate uses the same ratio
as the drive and readout lines. An implicit coupling line has a null
controller index.

The control-system object describes controller order, lane counts,
latencies, links, placements, and controller limits. Calibration
definitions map their names to Pulse MLIR text. The optional gate catalog
records resolved DRAG, readout and virtual-Z calibrations by carrier, gate
and transition. A phased DRAG also carries the cosine and sine used to
rotate its envelope. The coupling and move line
tables hold their controller assignments. A move line whose rules are
implemented in Python indicates that those rules require the Python
frontend. Target version 1 refuses drive, readout and coupling line delays.

Controller export uses the optional readout depletion table, in nanoseconds
by carrier id. A declared link records any integral timing or bandwidth
values in ``export_integer_costs`` so that controller output retains the
numeric types of the Python reference.

Target bytes are UTF-8 JSON with sorted object keys, ASCII string escapes,
no optional whitespace, and no trailing newline. Floats use Python's
shortest round-trip JSON representation. Integral floats have a decimal
point in fixed notation. Scientific notation uses a signed exponent with
two or more digits. Nonfinite values are invalid. The shared writer
identifier is ``cudaq-pulse target/1``, and ``system_format`` identifies
the corresponding Python system-file format.

Targets exported from ``NeutralAtomModel`` carry
``"simulation_model": "neutral_atom"``. Rust uses this field to check
GPU support before opening a runtime.

Frequencies from LAPACK have ``null`` at their positions in the canonical
tables. Their values appear under ``derived_numeric``, keyed by carrier
for the frequency arrays and by carrier, readout role and transition for
tones. Cross-frontend parity compares those frequencies at relative
tolerance ``1e-12`` and compares the rest of the document byte for byte.
