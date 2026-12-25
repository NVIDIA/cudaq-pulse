..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

..
   The one table of what the neutral-atom target can do today, and the
   list of what comes next. The target page and the status page include
   them, so they are kept current in this one place.

.. list-table:: The neutral-atom target: built today
   :header-rows: 1
   :widths: 40 14 46

   * - Part
     - Today
     - Where it is
   * - An atom of several levels, each transition on a carrier of its own
     - Built
     - ``PhysicalQudit(i, None, ...)`` with no ``anharmonicity_hz``, under
       ``TransmonModel``; ``line.tones[(i, j)]`` drives transition (i, j)
       alone. :example:`neutral_atom/transition_carriers.py`.
   * - Decay and dephasing stated per transition, with groups of levels
       that share their noise
     - Built
     - ``t1_us`` and ``t2_star_us`` as mappings;
       :example:`neutral_atom/decay_per_transition.py`.
   * - A pair term that moves only the state with both atoms in their
       Rydberg level: the blockade
     - Built
     - ``ResidualZZ((a, b), rate_hz=V, levels=(2, 2))``;
       :example:`neutral_atom/rydberg_blockade.py`.
   * - Atoms of two levels, ground and Rydberg, at the sites of the system,
       with a van der Waals interaction between Rydberg levels
     - Built
     - ``NeutralAtomModel(c6_hz_um6=...)``, the pair terms read from the
       sites; on the CPU. :example:`neutral_atom/van_der_waals_blockade.py`.
   * - Sites, the site each atom starts at, and zones as named sets of sites
     - Built
     - ``pulse.quantum_system(..., sites=..., zones=...)`` and
       ``PhysicalQudit(..., site=k)``; zones are plain data.
   * - Imaging the atoms
     - Built
     - ``FluorescenceReadout(error_1to0=..., error_0to1=...)``, a readout
       reported through its two assignment errors.
   * - A shipped system: an array of atoms in a row or on a grid
     - Built
     - ``pulse.quantum_system("atom_array:N")`` (``"atom_array:N:grid"``),
       or ``pulse.systems.atom_array(n)``, with illustrative
       values; :doc:`/targets/neutral_atoms/atom_array`.
   * - How fast a drive line's output may change
     - Built
     - ``DriveLine(i, max_slew_per_ns=...)`` or the controller's
       ``max_slew_per_ns``; :example:`neutral_atom/drive_line_slew.py`.
   * - The controller's lines: the global laser, a deflector's spot on
       each atom, moving tweezers and the camera
     - Built
     - A broadcast ``DriveLine``, named ``DriveLine(k, name=...)`` lines, a
       ``MoveLine`` subclass carrying atoms between the system's sites
       (compiled and scheduled; no export, and not simulated) and one
       ``ReadoutLine``;
       :example:`neutral_atom/control_electronics.py`.

Coming next, with no date given:

- ``NeutralAtomModel`` with three levels per atom, a qubit and its Rydberg
  level (today an atom of three levels is simulated under ``TransmonModel``);
- simulating the moves of a program: today ``pulse.simulate`` refuses a
  program with ``move()``;
- drive and readout lines that reach a zone, a deflector line that
  several atoms share beside the global laser, and an export of moves;
- a detuning that changes during a drive, and one that differs from atom
  to atom;
- for many atoms, dropping the states a blockade makes unreachable;
- an atom lost from its trap while it is imaged;
