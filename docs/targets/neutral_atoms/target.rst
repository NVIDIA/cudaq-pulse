..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Neutral-Atom Target
=======================

.. meta::
   :description: The neutral-atom target: per-transition carriers, decay and dephasing, the Rydberg blockade of two atoms, and drive-line slew limits, each with an example.

A *neutral-atom* processor holds atoms one by one in focused laser beams.
Each atom keeps a qubit in two of its ground levels, and two atoms interact
through a Rydberg level far above them. This page shows the parts of the
target that run today, each by an example of ``examples/neutral_atom/`` and
what it prints: an atom whose transitions each have a carrier of their own,
its decay and dephasing stated transition by transition, the blockade of
two atoms, and the limit on how fast a drive line's output may change. The
target is in development: the table below says what runs today, and the
list after it what comes next.

.. include:: status.inc

The numbers of the examples are illustrative, not those of a device.

What it is
----------

.. themed-figure:: figures/atom_levels.svg
   :alt: A level diagram of one atom. Levels 0 and 1, low and close together, are the qubit; level 2, far above, is its Rydberg level. A solid two-headed arrow joins levels 0 and 1, labelled line.tone, the 0-1 carrier, and another joins levels 1 and 2, labelled line.tones[(1, 2)], the 1-2 carrier. Two dashed arrows go down from level 2 to level 0 and to level 1, labelled (2, 0) and (2, 1), the decays stated by t1_us entry. A note says there is no ladder: each transition has a carrier of its own.
   :width: 100%

   One atom: its levels, the tone of each driven transition, and the
   decays its quantum system states.

An atom is one qudit of the quantum system, of three levels here:

- levels 0 and 1, two ground levels of the atom, are the **qubit**. A
  transition between them is driven by a pair of laser beams or a
  microwave source;
- level 2 is a **Rydberg level**, reached from level 1 by a laser of its
  own. Two atoms in their Rydberg levels interact strongly; one atom there
  and the other not, they do not;
- the Rydberg level **decays** back into both ground levels, and each
  coherence between two levels dephases at its own rate.

The levels are not a ladder: no single frequency and anharmonicity say
where they sit, and each transition is driven by a source of its own. So
the quantum system states no frequency for the atom, and each of its
transitions has a carrier of its own, from which every tone of the program
is an offset.

One atom: a carrier per transition
----------------------------------

A qudit that gives neither a frequency nor an anharmonicity, simulated with
three or more levels, has a carrier per transition. Its drive line's
``line.tone`` drives the 0-1 transition, ``line.tones[(1, 2)]`` the 1-2
transition, each at 0 Hz from its carrier, so every transition sits at
0 Hz:

.. literalinclude:: ../../../examples/neutral_atom/transition_carriers.py
   :language: python
   :start-after: # [start atom]
   :end-before: # [end atom]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: carriers

.. code-block:: text
   :class: output

   None
   0.0 0.0

.. rust-output::

   own carrier per transition
   0.0 0.0

Each tone drives its transition alone, with the same strength on every
transition at the same amplitude. A pi pulse on each in turn carries the
atom from level 0 to the Rydberg level; the Rydberg tone alone leaves an
atom in level 0 where it is; half of it from level 1 splits the atom evenly
between levels 1 and 2:

.. literalinclude:: ../../../examples/neutral_atom/transition_carriers.py
   :language: python
   :start-after: # [start drive]
   :end-before: # [end drive]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: transition_pulses
   :example-source: src/atom_examples/transitions.rs

.. code-block:: text
   :class: output

   pi on 0-1, then pi on 1-2  P(0, 1, 2) = 0.0000 0.0000 1.0000
   pi on 1-2 alone, from 0    P(0, 1, 2) = 1.0000 0.0000 0.0000
   pi/2 on 1-2, from 1        P(0, 1, 2) = 0.0000 0.5000 0.5000

.. rust-output::

   pi on 0–1, then pi on 1–2   P(0, 1, 2) = 0.0000 0.0000 1.0000
   pi on 1–2 alone, from 0     P(0, 1, 2) = 1.0000 0.0000 0.0000
   pi/2 on 1–2, from 1         P(0, 1, 2) = 0.0000 0.5000 0.5000

A tone's frequency and phase change as on any line, with
``set_frequency``, ``shift_frequency`` and ``shift_phase``: each changes the
tone state of that transition alone.

Decay and dephasing, per transition
-----------------------------------

The atom states its decay as a mapping, ``t1_us={(from, to): us}``: here
the Rydberg level decays into each ground level, each entry at its own
rate, and nothing else decays. The simulator applies exactly what is
stated:

.. literalinclude:: ../../../examples/neutral_atom/decay_per_transition.py
   :language: python
   :start-after: # [start decay]
   :end-before: # [end decay]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: decay
   :example-source: src/atom_examples/decay.rs

.. code-block:: text
   :class: output

   after 1 us from level 2: P(0, 1, 2) = 0.1967 0.1967 0.6065
   closed form: P(2) = 0.6065, P(0) = P(1) = 0.1967

.. rust-output::

   after 1 μs from level 2: P(0, 1, 2) = 0.1967 0.1967 0.6065
   closed form: P(2) = 0.6065, P(0) = P(1) = 0.1967

``t2_star_us={(lower, upper): us}`` gives each coherence its T2*: the pure
dephasing of that pair plus half the decay out of its two levels. A pair
that is not stated dephases at the sum of the pure rates of the stated
pairs that join its levels. Stating every pair of a group of levels says
how their noise is shared, and each pair of the group then dephases at its
own T2*:

.. literalinclude:: ../../../examples/neutral_atom/decay_per_transition.py
   :language: python
   :start-after: # [start dephasing]
   :end-before: # [end dephasing]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: dephasing
   :example-source: src/atom_examples/decay.rs

.. code-block:: text
   :class: output

   (0, 1) and (1, 2) stated: |rho01| 0.7788, |rho12| 0.6065, |rho02| 0.4724
   every pair stated: |rho01| 0.7788, |rho12| 0.6065, |rho02| 0.2865

.. rust-output::

   adjacent pairs: |rho01| ratio 0.7788
   adjacent pairs: |rho12| ratio 0.6065
   adjacent pairs: |rho02| ratio 0.4724
   every pair: |rho01| ratio 0.7788
   every pair: |rho12| ratio 0.6065
   every pair: |rho02| ratio 0.2865

The rules a stated group must keep, and how a pair that joins two levels
more than once is refused, are in "Stating decay per transition" of
:doc:`../../user_guide/quantum_systems`.

Two atoms: the blockade
-----------------------

.. themed-figure:: figures/atom_blockade.svg
   :alt: Pair states of two atoms both driven on their 1-2 tones, from bottom to top: |1, 1>, then the state with one atom in level 2, joined to it by a solid arrow labelled sqrt(2) times each atom's drive. Above it a dashed line marks where |2, 2> would sit without the term, and a dashed arrow to it is labelled off resonance: not reached. The level |2, 2> is drawn higher, moved up by the blockade, ResidualZZ((a, b), rate_hz=V, levels=(2, 2)).
   :width: 100%

   Two atoms driven at once: the blockade moves the state with both in
   their Rydberg level out of reach.

Two atoms interact only when both are in their Rydberg level. A
``ResidualZZ`` entry that names the levels it couples says exactly that:
``ResidualZZ((a, b), rate_hz=V, levels=(2, 2))`` raises the pair state
with both atoms in level 2 by h V and moves no other state:

.. literalinclude:: ../../../examples/neutral_atom/rydberg_blockade.py
   :language: python
   :start-after: # [start pair]
   :end-before: # [end pair]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: rydberg_term
   :example-source: src/atom_examples/rydberg.rs

.. code-block:: text
   :class: output

   ResidualZZ(qudits=(0, 1), rate_hz=50000000.0, levels=(2, 2))

.. rust-output::

   ResidualZZ { qudits: [0, 1], rate_hz: 50000000.0, levels: Some([2, 2]) }

Both atoms start in level 1 and are driven at once on their 1-2 tones.
Without the term each turns on its own, and the pair ends mostly with both
atoms in level 2. With it that state is out of reach: the pair turns
between both atoms in level 1 and one atom in level 2, faster by a factor
sqrt(2), and half a turn leaves exactly one atom in its Rydberg level. The
example checks each against the exact evolution of the three pair states:

.. literalinclude:: ../../../examples/neutral_atom/rydberg_blockade.py
   :language: python
   :start-after: # [start blockade]
   :end-before: # [end blockade]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: rydberg_blockade
   :example-source: src/atom_examples/rydberg.rs

.. code-block:: text
   :class: output

   no term  after 175 ns: P(1,1) 0.0389, P(one in 2) 0.3166, P(2,2) 0.6446
   blockade after 175 ns: P(1,1) 0.0002, P(one in 2) 0.9989, P(2,2) 0.0009

.. rust-output::

   independent, 175 ns: P(1,1) 0.0389, P(one in 2) 0.3166, P(2,2) 0.6446
   blockaded, 175 ns: P(1,1) 0.0002, P(one in 2) 0.9989, P(2,2) 0.0009

An entry without ``levels`` would be the term of a ladder, which moves
every pair state with both qudits excited; a pair may have one entry
without ``levels`` and one for each pair of levels, and their terms add.

Atoms at sites: a model of their own
------------------------------------

``NeutralAtomModel(c6_hz_um6=...)`` simulates atoms of two levels each, a
ground level 0 and a Rydberg level 1, at the sites of their quantum system:
``sites=[(x, y), ...]`` in micrometres, and ``PhysicalQudit(..., site=k)``
for the site each atom is at. Two atoms both in their Rydberg level, ``r``
micrometres apart, are raised by ``h C6 / r^6``. One drive line that
reaches every atom, ``DriveLine(range(n), broadcast=True)``, is the global
laser, and the offset of its tone is the laser's detuning. With every atom's
ground-Rydberg transition taken out and seen from the laser's tone, the
Hamiltonian the simulator evolves is, in rad/ns,

.. math::

   H = \sum_k \frac{\Omega}{2} \left(\cos\phi\, X_k - \sin\phi\, Y_k\right)
       - \Delta \sum_k n_k + \sum_{a<b} V_{ab}\, n_a n_b,
   \qquad V_{ab} = 2\pi\, \frac{C_6}{r_{ab}^6},

with :math:`\Omega` the drive's amplitude times each atom's
``amplitude_scale_rad_per_ns``, :math:`\phi` the tone's phase,
:math:`\Delta` its offset and :math:`n_k` the projector on atom ``k``'s
Rydberg level. ``shift_phase(line.tone, phi)`` turns the pulses after it
about the axis at ``-phi``, as on every target (see
:doc:`../../user_guide/conventions`). The state ``simulate`` returns
(``density_matrix``) is seen from the atoms' own tones, each turning with
its atom's ground-Rydberg transition, not from the laser's tone: with an
offset :math:`\Delta`, it is the state :math:`H` gives with each Rydberg
amplitude turned by :math:`e^{-i\Delta t}` at time :math:`t`; with no
offset the two are the same. Two atoms at sites, driven by one global laser:

.. literalinclude:: ../../../examples/neutral_atom/van_der_waals_blockade.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: radius

.. code-block:: text
   :class: output

   blockade radius at 1 MHz: 9.76 um

Closer than the blockade radius, where the interaction is far above the
laser's Rabi rate, the laser cannot excite both atoms: a pulse of the
collective pi time leaves the pair with one excitation shared by the two.
Far apart, each atom turns on its own. The example checks each against the
same Hamiltonian propagated in numpy from the positions alone:

.. literalinclude:: ../../../examples/neutral_atom/van_der_waals_blockade.py
   :language: python
   :start-after: # [start blockade]
   :end-before: # [end blockade]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: van_der_waals

.. code-block:: text
   :class: output

    5.0 um (V =   55.2122 MHz): one excited 1.000, both 0.0002
   20.0 um (V =    0.0135 MHz): one excited 0.315, both 0.6463

The blockaded pair turns sqrt(2) times faster than one atom, as the pair
of the section above does:

.. literalinclude:: ../../../examples/neutral_atom/van_der_waals_blockade.py
   :language: python
   :start-after: # [start rate]
   :end-before: # [end rate]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: rate

.. code-block:: text
   :class: output

   collective rate / one atom's rate: 1.4141 (sqrt(2) = 1.4142)

The model adds one ``ResidualZZ((a, b), rate_hz=C6 / r^6, levels=(1, 1))``
term for each pair of atoms a program simulates, while it simulates: the
system, its compiled programs and their exports hold no pair terms, so a
program on atoms compiles and exports the same with or without the model.
It simulates on the CPU, two levels per atom, and refuses by name more
levels, the GPU, two or more atoms without sites, and a
``residual_zz`` entry of the system with ``levels=(1, 1)`` on a pair it
covers itself. ``pulse.simulate`` refuses a program that moves atoms
(``move()``), with ``UnsupportedError``: the simulator keeps each atom at
the site it starts at. A system file holds the model as
``{"kind": "neutral_atom", "c6_hz_um6": ...}``, and a qudit's
``FluorescenceReadout`` as ``{"kind": "fluorescence", "error_1to0": ...,
"error_0to1": ...}``. The pair terms add: the state with every atom in its
Rydberg level turns at their sum. When ``dt_ns`` is left out, the default
step is shortened to a twentieth of the period of the sum of all pair
terms or less, a whole fraction of a clock cycle; a ``dt_ns`` given is used as given, with a warning that names that
sum and the strongest pair when it is longer.

How fast a drive line's output may change
-----------------------------------------

The light that drives an atom passes a modulator, whose output takes time
to rise and fall. A drive line states the most its drive's envelope may
change in one ns (``max_slew_per_ns``), or its controller states it for
every drive line that states none, and the compiler refuses a drive that
steps faster, naming the line, the step and the limit:

.. literalinclude:: ../../../examples/neutral_atom/drive_line_slew.py
   :language: python
   :start-after: # [start line]
   :end-before: # [end line]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: slew_line

.. code-block:: text
   :class: output

   0.01

.. literalinclude:: ../../../examples/neutral_atom/drive_line_slew.py
   :language: python
   :start-after: # [start slew]
   :end-before: # [end slew]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: slew
   :example-source: src/atom_examples/drive_line_slew.rs

.. code-block:: text
   :class: output

   line 0 (drive of qudit 0): the drive at 0 changes by 0.1 per ns from idle at its start; the line drives at most 0.01 per ns (DriveLine.max_slew_per_ns)
   the Gaussian, amplitude 0.199: compiled, 320 ns

.. lang-only:: rust

   :example:`The Rust example <rust/neutral_atom/drive_line_slew.rs>` samples
   each scheduled envelope at 1 GHz and checks the largest change per
   nanosecond, including the transitions to and from idle. It finds 0.100
   per ns for the square and 0.003 per ns for the Gaussian.

How each step is read, on a line several qudits share and across branches
and loops, is in "How fast a line's output may change" of
:doc:`../../user_guide/control_systems`.

.. _neutral-atoms-control-electronics:

The control electronics
-----------------------

An atom array is driven by light, and the light is shaped by radio
frequency. A controller for one is a set of radio-frequency channels,
each a tone of a frequency, phase and amplitude that a sequencer changes
on its clock. Those channels feed acousto-optic parts, triggers and a
camera:

- **The global Rydberg laser.** A laser that lights every atom at once
  passes an acousto-optic modulator (AOM). The modulator's radio-frequency
  tone sets the light's amplitude, phase and frequency offset, so a pulse
  on that tone is a pulse of the laser on every atom. The modulator takes
  some time to rise and fall. In the library this is one drive line that
  reaches every atom, ``DriveLine(atoms, broadcast=True)``. The offset of
  its tone is the laser's detuning, and ``max_slew_per_ns`` is a rate:
  full scale over the modulator's rise time.
- **A steered beam.** An acousto-optic deflector (AOD) points a beam by
  the frequency of its radio-frequency tone. One tone gives one spot, on
  one atom, and several tones give several spots. In the library each spot
  is a drive line of the atom it reaches, named apart from the global
  laser's line, as ``DriveLine(k, name="steered2")``.
- **Tweezers that carry atoms.** The same kind of deflector holds atoms in
  moving tweezers. Sweeping its tones carries the atoms between sites, at
  a speed the atoms survive. In the library this is a move line,
  ``Controller(move_lines=[...])``: a subclass of ``MoveLine`` whose
  ``shortest_ns`` states that speed, and a kernel's
  ``move(line, *atoms, to=sites)``.
- **The static traps.** A spatial light modulator (SLM) writes a hologram
  that holds the array of traps. It is set before a shot and is not
  changed by a pulse, so in the library it is not a line. It is the system's
  ``sites``, and ``PhysicalQudit(..., site=k)`` says which trap each atom
  starts in.
- **The camera.** One exposure images every atom, and the counts in each
  atom's region against a threshold give its level. In the library this is
  one readout line that reaches every atom. Each atom's readout is a
  ``FluorescenceReadout`` with the errors of that threshold, and the time
  from the exposure to a decision is the controller's
  ``feedback_latency_cycles``.

Four atoms in a row and two parking sites below it, on one controller with
those lines:

.. literalinclude:: ../../../examples/neutral_atom/control_electronics.py
   :language: python
   :start-after: # [start lines]
   :end-before: # [end lines]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: electronics_lines

.. code-block:: text
   :class: output

   (DriveLine([0, 1, 2, 3], broadcast=True, name='rydberg', max_slew_per_ns=0.01), DriveLine(0, name='steered0'), DriveLine(1, name='steered1'), DriveLine(2, name='steered2'), DriveLine(3, name='steered3'))

.. rust-output::

   rydberg: broadcast to [0,1,2,3], slew limit 0.01 per ns
   steered0: qudit 0
   steered1: qudit 1
   steered2: qudit 2
   steered3: qudit 3

.. lang-only:: rust

   The drive-line listing reads the controller data from the Python-exported
   target. The kernels resolve the broadcast and named steered lines
   from that target. For the parked schedule, Rust computes the move
   duration from the same distances and speed as the Python tweezers'
   ``shortest_ns`` rule.

A program parks two atoms, drives the other two with the steered beam,
then lights all four with the global laser and images them:

.. literalinclude:: ../../../examples/neutral_atom/control_electronics.py
   :language: python
   :start-after: # [start program]
   :end-before: # [end program]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: electronics_program
   :example-source: src/atom_examples/control_electronics.rs

.. code-block:: text
   :class: output

   kind     qudit   start  length
   drive        2   40000     800
   drive        3   40000     800
   drive        0   40800     800
   readout      0   41600   10000
   readout      1   41600   10000
   readout      2   41600   10000
   readout      3   41600   10000
   total: 51.6 us
   b and c: 18.5 MHz in the row, 10.4 kHz parked
   a and b, parked: 18.5 MHz

Parking is what lets the laser drive the row's atoms apart: in the row,
the second atom blockades the third, and parked below it, far less than
the Rabi rate; the two parked atoms stay blockaded with each other. The
move is not an event of any atom's line. It is the time before the
first drive, which the move line's speed sets for the distance to the
parking sites. The global
laser's drive is one event of its one line, listed under the first atom it
reaches.

The pair rates above come from the model's interaction law at the sites,
``model.interaction_hz``: the simulator does not carry atoms yet.
``pulse.simulate`` refuses this program with ``UnsupportedError``, naming
``move()``: it would keep each atom at the site it starts at.

The compiler holds each line to what its part can do. A square
pulse is faster than the modulator rises, so the compiler refuses it and
names the line:

.. literalinclude:: ../../../examples/neutral_atom/control_electronics.py
   :language: python
   :start-after: # [start limits]
   :end-before: # [end limits]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: electronics_limits
   :example-source: src/atom_examples/control_electronics.rs

.. code-block:: text
   :class: output

   the program does not fit the control system:
     drive line 'rydberg' of qudit 0 (line 0): the drive at 0 changes by 1 per ns from idle at its start; the line drives at most 0.01 per ns (DriveLine.max_slew_per_ns)
     drive line 'rydberg' of qudit 0 (line 0): the drive at 0 changes by 1 per ns into idle at its end; the line drives at most 0.01 per ns (DriveLine.max_slew_per_ns)

A backend of these electronics reads the scheduled program: each line,
the atoms it reaches and the drives and readouts on it. Here from a program
without a move, which spots one atom, then lights all four and images
them:

.. literalinclude:: ../../../examples/neutral_atom/control_electronics.py
   :language: python
   :start-after: # [start export]
   :end-before: # [end export]

.. rust-code:: targets/neutral_atoms/target.rs
   :region: electronics_export
   :example-source: src/atom_examples/control_electronics.rs

.. code-block:: text
   :class: output

   line 0: drive   reaches [2]
   line 1: drive   reaches [0, 1, 2, 3], broadcast
   line 2: readout reaches [0, 1, 2, 3], the tone of atom 0
   line 3: readout reaches [0, 1, 2, 3], the tone of atom 1
   line 4: readout reaches [0, 1, 2, 3], the tone of atom 2
   line 5: readout reaches [0, 1, 2, 3], the tone of atom 3
   kind     line  start length
   drive       0      0    800
   drive       1    800    800
   readout     2   1600  10000
   readout     3   1600  10000
   readout     4   1600  10000
   readout     5   1600  10000

The global laser's pulse is one event on one line, the modulator's one
radio-frequency channel, whatever the number of atoms. The camera is one
line with a tone per atom: a backend reads each atom's region from its
tone and takes one exposure for the four readouts that start together. The
spot is a line of the one atom it reaches; the export numbers lines and
does not carry their names, so a backend tells a spot from another line of
the same atom by the line it is on. Lowering such a program to the
instructions of a sequencer is :doc:`../../tutorials/control_electronics`.

What the library does not state yet:

- a deflector line that several atoms share and that also shares atoms
  with the global laser: today the control system refuses two lines that
  each reach several of the same atoms unless both are broadcast lines,
  so each spot is a line of its own and no limit says how many spots one
  deflector makes at once;
- one name for the spots of every atom: each line has a name of its own;
- an export of a move: ``/1`` and ``/2`` have no event for one, so a backend
  of an atom array reads its moves from the scheduled program itself;
- a line's name in the export: a backend sees line numbers, the atoms
  each line reaches and whether it is broadcast.

How it maps onto the library
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - The device
     - In the library, today
   * - An atom
     - A ``PhysicalQudit`` that gives no frequency and no
       ``anharmonicity_hz``, simulated under ``TransmonModel`` with the
       levels it is given
   * - Its qubit and Rydberg transitions
     - The tones of its drive line: ``line.tone`` for 0-1,
       ``line.tones[(1, 2)]`` for 1-2, each an offset from its own carrier
   * - The Rydberg level's lifetime, each coherence's dephasing
     - ``t1_us`` and ``t2_star_us`` as mappings, per transition and per
       pair of levels
   * - The interaction of two atoms in their Rydberg levels
     - ``ResidualZZ((a, b), rate_hz=V, levels=(2, 2))``
   * - A laser's modulator
     - A ``DriveLine`` with ``max_slew_per_ns``
   * - The global Rydberg laser
     - One ``DriveLine(atoms, broadcast=True)``, its tone's offset the
       detuning
   * - A deflector's spot on one atom
     - A named ``DriveLine(k, name=...)`` of that atom
   * - Moving tweezers
     - A ``MoveLine`` subclass in ``Controller(move_lines=[...])``, and
       ``move(line, *atoms, to=sites)`` in a kernel
   * - The traps a spatial light modulator holds
     - The system's ``sites``, and each atom's ``site``
   * - The camera
     - One readout line that reaches every atom, a ``FluorescenceReadout``
       per atom, the controller's ``feedback_latency_cycles``
   * - How it is simulated
     - The density matrix of the atoms' levels, as for every target today
