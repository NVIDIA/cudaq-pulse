..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Import a Device from Its Circuit Model
======================================

.. meta::
   :description: Use external circuit spectra and operator matrices to build a CUDA-Q Pulse device and preserve the coupling and readout models used in simulation.

A qudit, or a whole chip, can come from the user's own model of it: a
circuit object that gives its levels and matrix elements, and a space that
joins such objects with interaction terms. scqubits objects and Quantum
Metal's lumped model are such models, and so is any object with the same
methods. cudaq-pulse calls those methods and imports nothing of the package
that made the objects. This page lists the rules; the tutorials
:doc:`../targets/transmons/tutorials/import_scqubits` and
:doc:`../targets/transmons/tutorials/import_quantum_metal` show them run.

One qudit: ``PhysicalQudit.from_spectrum``
------------------------------------------

.. code-block:: python
   :class: fragment

   PhysicalQudit.from_spectrum(index, circuit, *, levels, drive=None,
                               t1_us=None, t2_star_us=None, energy_unit=None,
                               **fields)

.. list-table:: What the qudit takes from the circuit
   :header-rows: 1
   :widths: 25 75

   * - Field
     - From
   * - ``energies_hz``
     - ``circuit.eigenvals(evals_count=levels)``, less the ground level,
       converted to Hz. Give ``energy_unit="GHz"``, ``"MHz"``, ``"kHz"``
       or ``"Hz"``, or let the importer read the unit from the circuit's
       loaded package, using scqubits' ``get_units()`` for example. The
       fallback is GHz.
   * - ``frequency_hz``, ``anharmonicity_hz``
     - The 0–1 spacing and the difference between successive 1–2 and 0–1 spacings.
   * - ``drive.operator``
     - ``circuit.matrixelement_table(drive, evals_count=levels)`` for a
       *drive* given by name, or the matrix given. Without *drive*: the
       first of ``n_operator``, ``phi_operator``, ``sx_operator``, then the
       node charges ``n1_operator``, ``n2_operator`` and so on, whose 0-1
       element is not zero (a millionth of the largest element counts as
       zero), else ``a + a†`` of ``annihilation_operator``.
   * - ``t1_us``, ``t2_star_us``
     - As given; else ``circuit.t1_effective()`` and
       ``circuit.t2_effective()`` where the circuit has them (infinite
       means no decay, 0); else 0.
   * - ``tuning``
     - A ``FluxTuning`` for a circuit that states ``EJmax``, ``EC``, ``d``
       and ``flux`` at offset charge 0, as an asymmetric-SQUID transmon:
       ``ec_hz`` and ``ej_max_hz`` in Hz, the asymmetry ``|d|``, the idle
       flux folded into 0 to 1/2.
   * - ``metadata["from_spectrum"]``
     - Where each value came from: the circuit's class and package version,
       the energy unit, the call that gave each value.

*fields* are the qudit's other fields (``readout=``, ``calibrations=`` and
so on).

A qudit of its own levels and drive operator
--------------------------------------------

``PhysicalQudit(..., energies_hz=[...])`` gives a qudit its levels;
``Drive(operator=matrix)`` and ``MicrowaveDrive(operator=matrix)`` give the
matrix of the operator its drive couples to, in the qudit's eigenbasis, as
an array-like or an object with ``.full()`` or ``.to_numpy()``. ``from_spectrum`` fills both.
Such a qudit simulates:

- with level *k* turning at *k* times its 0-1 frequency, as a ladder's
  does, and offset from that ladder by :math:`E_k - k E_1`;
- driven, in the rotating-wave approximation, through its elements between
  neighbouring levels, each relative to the 0-1 element: the drive term is
  ``amp / 2 (A + A†)``, ``A`` holding :math:`|D_{k,k+1}| / |D_{01}|`;
- on the CPU backend. The GPU backend refuses it for now.

A pulse on its coupling line (it needs a ``tuning``) moves its levels by the
tuning's change of the 0-1 frequency and the anharmonicity: levels 0 to 2
follow the tuning exactly, higher levels as a ladder's.

A whole chip: ``QuantumSystem.from_spectrum``
---------------------------------------------

.. code-block:: python
   :class: fragment

   QuantumSystem.from_spectrum(device, /, *, name, levels=None, drive=None,
                               t1_us=None, t2_star_us=None, resonators="auto",
                               readouts=None, energy_unit=None, coupling_unit=None,
                               parameter_indices=None, snapshot=None,
                               **options)

*device* is any of:

- an object with ``subsystem_list`` and ``interaction_list`` (a scqubits
  ``HilbertSpace``);
- a scqubits ``ParameterSweep`` with ``parameter_indices`` and ``snapshot``
  supplied, or a wrapper holding a standalone model as ``hilbertspace``;
- an analysis whose ``add_interaction()`` returns one (Quantum Metal's
  lumped ``CompositeSystem``; pass ``energy_unit="MHz"`` for its bare
  energies and coupling coefficients);
- a single circuit.

Each subsystem becomes a qudit by ``PhysicalQudit.from_spectrum`` at
*levels* levels (an int, or a dict by subsystem index; else the subsystem's
``truncated_dim``, else 3). *drive*, *t1_us* and *t2_star_us* are
``from_spectrum``'s, for all or as dicts by subsystem. *options* are
``quantum_system``'s (``control_system=``, ``clock_ghz=`` and so on).

For a sweep, ``parameter_indices`` selects one index in each parameter axis,
in sweep order. The ``snapshot`` callable receives a dictionary of the selected
parameter names and values. Build a fresh circuit or Hilbert space with those
values and the original subsystem ordering. The importer compares the new
bare energies to the stored sweep point and records the selection in provenance.
When a source provides a shared eigensystem, the importer can pass its vectors
to ``matrixelement_table(..., evecs=...)`` so all operators use the same basis.

Each interaction ``g Xa Xb`` (its ``operator_list`` of two
(subsystem, operator) pairs, and ``g_strength``) has a finite real coefficient
and two Hermitian operators in the subsystems' eigenbases. Each retained pair
supports one ``Coupling(..., operator=(Xa, Xb))``. Express terms with
``add_hc=True`` as a product of two Hermitian operators before importing.

``energy_unit`` sets the unit for every subsystem's bare spectrum.
``coupling_unit`` sets the unit for every ``g_strength`` and defaults to
``energy_unit`` or to the first subsystem's inferred unit. Each accepts
the same four unit names. Give ``t1_us`` and ``t2_star_us`` directly when
the source model's noise methods report times using a different unit.

Readout resonators
------------------

A subsystem whose levels are evenly spaced is a linear mode. Pairing ranks
the magnitude of the dispersive shift computed for each coupled pair with
well-separated dressed states. At most one mode reads each qudit. When two
modes choose the same qudit, a dedicated readout wins, then the larger shift.
The readout center is the average of the resonator's dressed frequencies at
qudit levels 0 and 1. The dispersive shift is half their difference. Pairs
without a unique majority overlap with their bare states stay explicit.

.. list-table:: What becomes of a linear mode
   :header-rows: 1
   :widths: 35 65

   * - The mode
     - Becomes
   * - Reads a qudit and couples to it alone
     - That qudit's ``DispersiveReadout``. The qudit's levels include dressing
       from every term between the pair with the resonator in its ground level.
   * - Reads a qudit and couples to others too
     - A qudit of its own, with its explicit couplings. The qudit it reads gets
       the ``DispersiveReadout`` and the simulator includes the mode explicitly.
   * - Reads nothing
     - A qudit of its own, with every coupling.

``readouts={resonator: qudit}``, by subsystem index, pairs by hand, before
the rule pairs the rest. ``resonators="mode"`` (or ``{3: "mode"}``) keeps
modes from reading anything; ``"readout"`` requires that a mode reads a
qudit. A hand pairing with a qudit the mode does not couple to, or a mode
that must read but whose qudit is taken, is refused, and the message says
which.

With a two-level truncation, the importer probes a third energy to identify
harmonicity. Use ``readouts={resonator: qudit}`` to identify roles in a source
that only supplies two energies. Retained subsystems keep their original
physical IDs. Use those IDs in a logical layout or when composing a control
system, even if a folded resonator leaves a gap.

Qudits a program leaves out
---------------------------

A simulation leaves out the qudits a program has no line on. A coupling that
states its operator takes such a qudit in at second order, in its ground
level, instead of dropping it:

- each simulated level *i* moves by
  :math:`\sum_m \sum_n |M_m[n,i]|^2 / (E_i - E_n - e_m)`, *M_m* the block
  of the coupling that takes the left-out qudit from 0 to *m*;
- two simulated qudits that share a left-out one are coupled through it
  (the Schrieffer-Wolff pair term of the two couplings).

Second order holds while each element is small against the detuning it
crosses. The simulation refuses where an element is more than a twentieth of
that detuning (a ratio of 0.05, fixed). The message names the
coupling, the left-out qudit, the two levels and the ratio, and says to give
the qudit a line, or to simulate fewer levels where a top level is the one
too close.

Against the same qudits simulated in full (two tunable transmons and a
transmon coupler, three levels each), second order at a ratio of 0.034 or
less kept the level shifts within 0.16% and the ZZ it mediates within 1.2%. At
0.068 the ZZ was 8% off; at 0.33 and more,
orders of magnitude. Where the ZZ through a left-out qudit matters, give
that qudit a line. A plain exchange coupling (no operator stated) folds in
a left-out qudit as before.

The CPU backend simulates this; the GPU backend refuses it for now.

Related pages
-------------

- :doc:`quantum_systems` describes qudits and couplings stated by hand.
- :doc:`../simulation/index` lists what simulation models and what it
  leaves out.
- :doc:`../targets/transmons/tutorials/choose_control_hardware` compiles an
  imported chip for several control systems.
