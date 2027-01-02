..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _quantum-systems:

Describe a Quantum System
=========================

.. meta::
   :description: Describe a quantum system: qudit frequencies, anharmonicity, couplings, residual ZZ, T1 and T2, calibrated gate pulses, the pulse clock and the layout.

A *quantum system* is the calibrated physics of a machine (qudit
frequencies and anharmonicities, couplings, residual ZZ, T1/T2, the pulses
its gates are calibrated for, and the pulse clock) together with a
*layout*, which maps the qudit numbering a program uses to its carriers.
It is read-only.

.. lang-only:: rust

   The :download:`complete Rust example <../rust/user_guide/quantum_systems.rs>`
   selects a custom layout for a built-in system and reads
   :download:`an inline chip file <../rust/targets/quantum_system_chip.json>`.
   Store the file in the snippet package's ``targets/`` directory.
   ``layout()`` maps a logical index to its physical carrier, and ``register``
   selects several logical indices in that order.

.. code-block:: python

   import cudaq_pulse as pulse

   qs = pulse.quantum_system("transmon_surface17")                  # shipped quantum system
   chip = pulse.quantum_system("transmon_surface17", layout=[4, 5, 6])
   chip = pulse.QuantumSystem.load("chip.json")              # the same, from a system file

   q = chip.qudits[0]          # a handle naming carrier 4
   pair = chip.qudits[0:2]     # a Register: carriers 4 and 5
   some = chip.qudits[[0, 2]]  # carriers 4 and 6

   chip.qudit_freq[0]                 # 0-1 frequency of qudit 0, in Hz
   chip.transition_freq[0, 1, 2]      # 1-2 frequency of qudit 0
   chip.qudit_freq[0] = 5.01e9        # ValueError: assignment destination is read-only

.. rust-code:: user_guide/quantum_systems.rs
   :region: layout

``pulse.quantum_system`` takes a registered name, or builds a quantum system
from ``name=`` and its ``qudits=``, ``couplings=``, ``residual_zz=``,
``model=`` and ``attribution=``; either way optionally ``layout=``,
``calibration=`` and ``measurement_run=``, ``control_system=`` and ``clock_ghz=``.
A string is always a name: ``pulse.QuantumSystem.load(path)`` reads a system file
(as ``QuantumSystem.as_dict()`` writes one, and ``json.dumps`` saves), and
``pulse.QuantumSystem.from_dict(data)`` its data, with the same keys.
``layout[i]`` is the carrier that qudit ``i`` names; by default every
carrier, in order. The ``model`` (``TransmonModel`` by default) decides the
operator of the couplings, for transmons the exchange
g (a^dagger b + a b^dagger):

.. code-block:: python

   from cudaq_pulse.quantum_systems import Coupling, FluxCZ, PhysicalQudit

   cz = FluxCZ(duration_ns=98.0)
   qpu = pulse.quantum_system(
       name="pair",
       qudits={
           i: PhysicalQudit(i, f, 50.0, 30.0, anharmonicity_hz=-2.0e8)
           for i, f in enumerate([4.8e9, 6.9e9])
       },
       couplings=[Coupling((0, 1), strength_hz=5.7e6, calibrations={pulse.gates.CZ: cz})],
   )

.. rust-code:: user_guide/quantum_systems.rs
   :region: pair

A ``PhysicalQudit`` takes its index, 0-1 frequency (Hz), T1 and T2* (us) in
that order, and the rest by keyword. ``anharmonicity_hz`` is left out where
a qudit has none to give; a transmon of more than two levels needs it, and
compiling or simulating one without it is an error naming the qudit, unless
the qudit gives no frequency either (below: a carrier per transition).

A system that does not state its qudits' frequencies gives them in one of
two other ways, and ``qs.frequency_frame`` says which (``"absolute"`` for a
system with frequencies):

- **Offsets from a shared reference** (``"shared_reference"``):
  ``PhysicalQudit(1, Offset(1.5e8), 50.0, 30.0)`` is 150 MHz above the qudit
  at ``Offset(0.0)``. ``Offset`` (``cudaq_pulse.quantum_systems``) is a
  ``float`` that says what it is measured from; an offset may be 0 or
  negative. Every difference of two frequencies is known, so couplings, a
  drive at another qudit's tone and everything else compute as on the same
  system with frequencies, and every frequency of its programs is an offset
  from that reference: a line's tone starts at its qudit's offset, and the
  exports give offsets.
- **Each qudit's own carrier** (``"own_carrier"``):
  ``PhysicalQudit(0, None, 50.0, 30.0)`` leaves the frequency out, for a
  control stack that owns the carriers and takes offsets only. A line's
  tone is at 0 Hz, ``set_frequency(tone, 1e6)`` puts it 1 MHz above its
  qudit, and the exports give 0 Hz as each line's ``native_frequency_hz``.
  Such a system declares no ``couplings`` (a coupling acts by the
  difference of its qudits' frequencies; an interaction is given as a
  number, ``residual_zz``), and a drive at another qudit's tone is an
  error naming the two qudits. A qudit there of three or more levels that
  gives no ``anharmonicity_hz`` either has no ladder: each transition has a
  carrier of its own, as on a control stack with one source per transition
  (a ``TransmonModel`` takes it so; an ``OscillatorModel`` keeps the
  harmonic ladder). ``line.tones[(i, j)]`` starts at 0 Hz from transition
  (i, j)'s carrier and drives that transition alone, with matrix element 1
  at the qudit's drive scale, so a pi pulse calibrated on (0, 1) is a pi
  pulse on (1, 2) too; every level sits at 0 Hz rotating with its
  carriers, and ``qs.transition_freq`` gives 0 for each transition. What
  would count its levels as a ladder's excitations is refused when it is
  simulated with more than two levels (T1, T2 and a thermal population
  given as numbers, a ``residual_zz`` entry, a ``readout_crosstalk`` entry
  that shifts it): such a qudit states its decay per transition (below), and
  a program that plays a tone other than ``line.tone`` on it does not
  export, since an exported tone has its frequency alone and not the
  transition whose carrier it is an offset from.

A system's qudits give their frequencies all one way; 0 Hz is not a
frequency. A system file holds an offset as ``{"offset_hz": 1.5e8}`` and a
missing frequency as ``null``. Either kind of program schedules, exports
and simulates as that of the same system with frequencies does, less the
reference. ``frequency_hz`` reads what the qudit was given (an ``Offset``,
or ``None``, where the type says ``float``); ``qs.qudit_freq`` and
``qs.frequencies`` are plain numbers, the offset or 0. An ``Offset`` equals
and is ordered against another ``Offset`` only: ``offset == 1.5e8`` is
false and ``offset < 1.5e8`` is an ``InvalidTypeError`` (a ``TypeError``),
as for a ``str`` and a number; ``float(offset)`` is the number.

What needs a frequency such a system does not state is refused, each with
an error that says so:

- a readout's ``frequency_hz`` that is not an offset from the same
  reference: on a ``"shared_reference"`` system it is given as
  ``DispersiveReadout(frequency_hz=Offset(2.0e9))``, and a plain number is
  refused; an ``"own_carrier"`` system takes none. Without one, a readout
  line plays at its qudit's own tone: on an ``"own_carrier"`` system that
  is 0 Hz from the qudit's carrier. An ``Offset`` readout frequency on a
  system whose qudits give their frequencies in Hz is refused too, when
  the system's first program compiles;
- ``simulate(program, quantum_system=other)`` when ``other.frequency_frame``
  is not that of the system the program was compiled for;
- a ``Calibration`` of a system with couplings, which computes each
  coupling's exchange at its qudits' absolute frequencies;
- parameter drift.

On an ``"own_carrier"`` system a line several qudits share counts each
qudit's tones apart (``max_frequencies_per_line``): a tone there is a qudit
and an offset from its carrier, so three qudits' own tones, each 0 Hz, are
three frequencies.

``qs.transition_freq[q, i, j]`` is the upper level's energy less the
lower's, as ``line.tones`` and ``qs.model.transitions_hz(qudit, levels)``
give it: where frequencies are offsets it keeps its sign (a 1-2 tone is
its anharmonicity below the 0-1 tone).

A coupling's ``strength_hz`` is g / 2 pi; ``None`` says it is not measured
yet, and such a system compiles, schedules and exports while
``pulse.simulate`` refuses it, naming the coupling. ``residual_zz`` lists
any ZZ between two qudits beyond what the couplings produce, as
``ResidualZZ((0, 1), rate_hz=-2.0e4)``, rate zeta / 2 pi with
zeta = E11 - E10 - E01 + E00. The values are checked when the system is
built, and one ``QuantumSystemDefinitionError`` lists every problem at its path
(``couplings[1].qudits[0]``).

An entry without ``levels`` is the term zeta n_a n_b, which moves every
pair state with both qudits excited, by zeta times the product of their
levels. ``levels=(i, j)`` names one level of each qudit instead, in the
order of ``qudits``: ``ResidualZZ((0, 1), rate_hz=V, levels=(2, 2))`` is
``2 pi V |2><2| (x) |2><2|``, which raises the pair state ``|2, 2>`` by
h V and moves no other state. That is the interaction of two atoms that
meet only in their Rydberg level 2, or the shift a tunable coupler gives
the ``|2, 2>`` state of two transmons near a two-excitation resonance. A pair may
have one entry without ``levels`` and one for each pair of levels; their
terms add. ``pulse.simulate`` refuses an entry that names a level the
simulation does not keep, naming the entry and the ``levels=`` that keeps
it, and a system file writes the entry's ``"levels"`` only where it names
them. Example ``31_pair_level_shift.py`` shows both kinds of entry on one
pair.

A readout of one qudit can shift another through the photons in its
resonator. ``qs.replace(readout_crosstalk=[...])`` declares it, as
``ReadoutCrosstalk(resonator_of=14, qudit=4, chi_hz=-20e3)``: while qudit
14's resonator holds n photons, level j of qudit 4 moves by j times
``chi_hz`` times n. A tuple, ``chi_hz=(-20e3, -26e3)``, gives the shift by
the level of the qudit read out, a higher level taking the last value.
``pulse.simulate`` follows the photons as the readout drives them, from
the qudit's ``DispersiveReadout`` (its ``dispersive_shift_hz``,
``linewidth_hz`` and ``photons_at_unit_amplitude``, else 4 photons at the
``READOUT`` calibration's amplitude) and the envelope driven: they ring up
while the readout drives the resonator at its tone and ring down after it, and depend on the level
of the qudit read out wherever the tone is not midway between the
frequencies its levels pull the resonator to. A resonator without a
stated ``frequency_hz`` sits at the tone its readout line starts the
program at, so a ``shift_frequency`` of that tone detunes the readout. A
qudit read out without such a ``DispersiveReadout`` is refused when the
program reads it out; its entries lower nothing when the program does not.
Values of a ``chi_hz`` tuple for levels a simulation does not keep are not
used. A system file holds the entries under ``readout_crosstalk``.

.. lang-only:: rust

   Load the inline system with ``QuantumSystem::load`` and compile with its
   ``target()``. The compiled program carries the readout model into
   ``simulate``. Keep the system file to recover these simulation settings.
   A standalone compile target carries the controller data, and
   ``Scheduled::with_readout_crosstalk`` accepts explicit resonator parameters.

``qs.replace(...)`` makes a variant of a quantum system, as
``dataclasses.replace`` does: the same build keywords, each defaulting to
the system's own value (``qudits`` to its ``physical_qudits``). Passing a
``QuantumSystem`` to ``pulse.quantum_system`` is a ``TypeError``.

.. code-block:: python

   q0 = qs.physical_qudits[0]
   q0 = q0.replace(frequency_hz=q0.frequency_hz + 1e6)
   detuned = qs.replace(qudits={**qs.physical_qudits, 0: q0})
   first_two = qs.replace(layout=[0, 1])

.. rust-code:: user_guide/quantum_systems.rs
   :region: change_description

.. lang-only:: rust

   Edit the data from ``as_dict`` and validate it with ``from_dict`` to
   derive the compiler target for the new frequencies or layout.

Arguments or a system file with problems raise ``QuantumSystemDefinitionError``, a
``ValueError``, which lists every problem rather than the first. Each is a
``pulse.Problem`` with its path (the argument, or its place in the file),
the offending value and a fix; for a file, the line and column too:

.. code-block:: text

   QuantumSystemDefinitionError: 2 problems in quantum system file lab.json:
     lab.json:3:20: layout[2]: carrier 99 is not in quantum system 'transmon_surface17' (it has 0..16)
     lab.json:4:22: measurement_run: 'x' is given without a calibration; add "calibration", a shipped name or a file path, or remove "measurement_run"

``python -m cudaq_pulse.doctor --system lab.json`` runs the same checks
without a script. Like ``--quantum-system``, ``--system`` also accepts a
registered name with its argument, for example
``python -m cudaq_pulse.doctor --system transmon_lattice:4``.
The doctor prints one problem per line and exits 1 if it finds any.
With ``--json``, the report's ``file`` field holds the name or path you gave.

Stating decay per transition
----------------------------

T1 and T2* given as numbers decay a qudit by the law of a ladder: level n
decays to n - 1 at n / T1, and the coherence of levels j and k dephases at
(j - k)^2 times the rate that T2* leaves after T1. A qudit whose levels are
not a ladder, or whose transitions were measured one by one, states its
decay per transition instead, with both fields as mappings:

.. code-block:: python

   PhysicalQudit(
       0,
       None,
       t1_us={(1, 0): 50.0, (2, 1): 100.0},
       t2_star_us={(0, 1): 30.0, (1, 2): 20.0},
   )

.. rust-code:: user_guide/quantum_systems.rs
   :region: transition_decay

- ``t1_us`` gives each transition ``(from, to)`` its time in microseconds:
  population moves from ``from`` to ``to`` at 1 / T, the collapse operator
  ``sqrt(1 / T) |to><from|``. An upward rate, such as thermal excitation, is
  an entry like any other, ``(0, 1)``; such a qudit leaves
  ``thermal_population`` 0 and starts in level 0. A transition that does not
  decay is left out; ``{}`` states none.
- ``t2_star_us`` gives each level pair ``(lower, upper)`` the T2* of its
  coherence, as a Ramsey on that transition measures it: its pure part is
  1 / T2* less half the decay rates out of its two levels, and a T2* longer
  than those decays allow is an error. Each stated pair is noise in the
  energy of its upper level, and of the levels joined to it through the
  other stated pairs, independent of the other pairs: a pair that is not
  stated dephases at the sum of the pure rates of the stated pairs that set
  its two levels apart. With ``(0, 1)`` and ``(1, 2)`` stated, ``(0, 2)``
  dephases at both rates together; with ``(0, 1)`` alone, level 2 keeps its
  phase with level 0.
- A group of levels whose noise is shared states every pair among them, as
  a ladder's flux noise does: ``t2_star_us={(0, 1): 0.1, (1, 2): 0.1,
  (0, 2): 0.025}`` with no decay dephases ``(0, 2)`` four times as fast as
  ``(0, 1)``. Each pair of the group dephases at its own T2*; the simulator
  decomposes the group into diagonal collapse operators. Such rates must be
  those of noise in the levels' energies: twice the pure rate of each pair
  is the squared distance between two points, so on three levels the square
  root of one pure rate is at most the sum of the other two, and a group
  that no noise gives is an error naming the pair or the levels. A level
  joined to a group through other pairs moves with the group's level it is
  joined to; a level joined to none keeps its phase with the lowest level
  of the pair or group.
- Pairs that join two levels more than once without stating every pair
  among them (``(0, 1)``, ``(1, 2)``, ``(2, 3)`` and ``(0, 3)``) are an
  error: each chain of single pairs sets the levels apart, and only a group
  that states every pair says how its noise is shared.
- ``t2_echo_us`` may be such a mapping too, used by
  ``simulate(dephasing="t2_echo")``.

The simulator applies exactly what is stated and nothing of a ladder, on
any qudit: on two levels, ``t1_us={(1, 0): 50.0}`` and
``t2_star_us={(0, 1): 30.0}`` are ``t1_us=50.0`` and ``t2_star_us=30.0``. A
qudit gives both fields as mappings or both as numbers. The two forms differ
in one thing: a T2* (or T2 echo) given as a number that is longer than
2 T1 is accepted and simulated as 2 T1, with no pure dephasing, where the
same value per transition is an error. A measured T2* can exceed 2 T1
within its error: the shipped ``transmon_surface17`` has two such qudits. A decay from a level
that is not simulated changes nothing (no population is ever there); a decay
from a simulated level to one that is not is an error naming the levels to
simulate, where that level holds the population that leaves. Decay is
simulation data: no export carries it. A system file holds a mapping as
``{"(1, 0)": 50.0}``.

What reads a qudit's T1 as one number reads the stated transitions: the
readout model's decay window and IQ points take the decay ``(1, 0)``, the
idle exposure report takes what leaves level 1 and the dephasing of the
0-1 coherence. The readout readers take
``(1, 0)`` alone because a 1 that decays to 2 is not read as 0, while the
exposure report counts every decay out of level 1, since each one loses the
qubit's state. A drift law moves one number and is refused on a T1 stated
per transition.

Sites and zones
---------------

Some quantum systems hold their qudits at places that can change, such as
atoms in optical traps or ions in a segmented trap. Such a system gives its
*sites*, the places a qudit can be, and each qudit gives the site it starts
at. *Zones* are named sets of sites:

.. code-block:: python

   SITES = [(4.0 * i, 0.0) for i in range(16)] + [(4.0 * i, 20.0) for i in range(16)]
   qs = pulse.quantum_system(
       name="zoned_16",
       qudits={i: PhysicalQudit(i, None, 0.0, 0.0, site=i) for i in range(16)},
       sites=SITES,                                   # site k is at SITES[k], in um
       zones={"storage": range(0, 16), "entangling": range(16, 32)},
   )
   qs.sites[17]              # (4.0, 20.0)
   qs.zones["entangling"]    # frozenset({16, ..., 31})
   qs.physical_qudits[3].site  # 3

.. rust-code:: user_guide/quantum_systems.rs
   :region: sites

- A site is a position ``(x, y)`` or ``(x, y, z)`` in micrometres, numbered
  from 0 in the order given. All sites have the same number of
  coordinates, and no two sites share a position.
- ``PhysicalQudit(..., site=i)`` starts a qudit at site ``i``, and a site
  holds one qudit. A qudit may give no site, and a system without sites
  refuses a qudit that gives one.
- A zone is a name and a set of sites, and nothing else. Zones may overlap,
  leave sites out or be empty. Zones are sets of sites, so they need
  ``sites``.
- Sites and zones build a system, so a registered name takes neither. They
  enter the system's fingerprint: two systems that differ only in where a
  qudit starts are two systems.

A system file holds them as data: ``"sites": [[0.0, 0.0], ...]``,
``"zones": {"storage": [0, 1, ...]}`` and a qudit's ``"site": 3``. Each
problem is reported at its path (``sites[3]``, ``zones.entangling``,
``qudits[2].site``). They are configuration of the quantum system: the
controller export does not carry them, and a program compiled for a system
with sites exports as it does for the same system without.

Qudit handles
-------------

A ``Qudit`` names a carrier of one quantum system; it is identity, not location. A
kernel called with handles runs on their quantum system. Passing handles of two
quantum systems to one call, or handles of another quantum system to a kernel compiled for
one, raises ``QuantumSystemMismatchError``, and passing the same qudit twice raises
``TypeError``. When the two quantum systems share a name, the error says what
differs between them, such as their layouts or their control systems: take
the qudits from the quantum system the kernel is compiled for.

Quantum systems compare by content: two quantum systems built from the same values are
equal and share compiled kernels, but each is its own quantum system, so their
handles do not mix in one call. A layout is part of the content, and an
empty one is a ``QuantumSystemDefinitionError``: leave ``layout`` out for every
carrier.

To change a frequency, edit the quantum system, or pass the frequency to the kernel
as a ``float`` argument and set it on the tone with ``set_frequency``; the
argument stays symbolic, so a frequency sweep compiles once.

Gate calibrations
-----------------

The pulses a quantum system is tuned for are its gate calibrations, named by
``pulse.gates`` (``X``, ``X90``, ``Y``, ``Y90``, ``Z``, ``S``, ``T``,
``READOUT``, ``CZ``). In a
kernel a line gives its qudit's, ready to play; outside one, a qudit handle
and a coupling give the same values:

.. code-block:: python

   qs = pulse.quantum_system("transmon_surface17")

   @pulse.kernel
   def x_then_measure(q):
       d = get_drive_line(q)
       r = get_readout_line(q)
       x = d.get_calibration(pulse.gates.X)        # a DragPulse
       drive(d, x)
       drive(d, x.replace(amplitude=x.amplitude / 4))
       sync(d, r)
       readout(r, r.get_calibration(pulse.gates.READOUT))

   qs.qudits[4].get_calibration(pulse.gates.X).amplitude         # 0.1313: a pi rotation
   a, d = qs.qudit("X1"), qs.qudit("D2")
   qs.coupling(a, d).get_calibration(pulse.gates.CZ).duration_ns   # 98.0

.. rust-code:: user_guide/quantum_systems.rs
   :region: gates

.. lang-only:: rust

   The builder reads the drive and readout calibrations from the target.
   The validated inline system also exposes the pair's ``cz`` calibration
   through its coupling. Use ``transition_tone`` to drive a specified
   transition at its carrier.

What a quantum system does not publish is derived: an ``X`` without an amplitude
gets the one that makes its area a pi rotation at the qudit's drive scale,
``X90`` is ``X`` at half the amplitude, and ``Y`` and ``Y90`` are ``X`` and
``X90`` at +90 degrees. ``Z``, ``S`` and ``T`` are virtual Z rotations by
pi, pi / 2 and pi / 4, each a ``VirtualZ`` that ``drive`` plays as a phase
shift of the line's tone, with no pulse (see :ref:`virtual-z`). A ``CZ`` or
``READOUT`` the quantum system does not publish
is a ``NotFoundError`` naming the coupling or qudit, and so is another
transition's calibration (``transition=(1, 2)``) it does not give. A ``FluxCZ`` sends no pulse yet:
a kernel leaves the qudits idle for its ``duration_ns``. A kernel that
fetches the qudit's coupling line (``get_coupling_line``) drives the flux
pulse itself.

The ``transmon_surface17`` calibration (below) gives each qubit an ``X`` of
its 1-2 transition, which plays at that transition's tone, for example to
return a qubit from ``|2>`` to ``|1>`` before a herald or a reset:

.. code-block:: python

   @pulse.kernel
   def repair_leakage(q):
       d = get_drive_line(q)
       drive(d, d.get_calibration(pulse.gates.X, transition=(1, 2)), tone=d.tones[(1, 2)])

.. rust-code:: user_guide/quantum_systems.rs
   :region: transition_gate

``get_calibration`` is the one way to read a calibration of a
``PhysicalQudit`` or ``Coupling``: it gives what is published and derives
the rest, so an ``X`` published without an amplitude reads with the pi
amplitude its drive gives. ``replace(calibrations=...)`` changes only the
gates it names and keeps every other calibration exactly as stored; a gate
mapped to ``None`` is dropped, and dropping one that is not published
changes nothing. The constructors' ``calibrations=`` is the whole set. A
calibration step changes one and keeps the rest:

.. code-block:: python

   q = qs.physical_qudits[4]
   x = q.get_calibration(pulse.gates.X)                       # a DragPulse
   tuned = q.replace(calibrations={pulse.gates.X: x.replace(amplitude=0.13)})
   qs = qs.replace(qudits={**qs.physical_qudits, 4: tuned})

.. rust-code:: user_guide/quantum_systems.rs
   :region: retune

Tuning and coupling controls
----------------------------

A two-qudit gate made by a baseband control, such as a flux pulse that
tunes a transmon into resonance with its neighbour, needs to know what the
control does.

.. lang-only:: python

   A qudit says it with its ``tuning`` and a coupling with its
   ``control``: each any callable of the amplitude of a pulse on its coupling
   line, an offset from the idle point.

.. code-block:: python

   import cudaq_pulse as pulse
   import numpy as np
   from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
   from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning, Table

   def flux(amplitude):                      # the 0-1 frequency in Hz
       return 5.0e9 - 2.0e8 * np.asarray(amplitude)

   transmon = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.5)
   qs = pulse.quantum_system(
       name="three",
       qudits={
           0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8, tuning=flux),
           1: PhysicalQudit(1, 4.8e9, 50.0, 30.0, anharmonicity_hz=-2.0e8, tuning=transmon),
           2: PhysicalQudit(2, 5.2e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
       },
       couplings=[
           Coupling((0, 1), 5.7e6, charge_coupling_hz=3.1e6),
           Coupling((1, 2), 4.0e6, control=Table((0.0, 0.2), (4.0e6, 2.4e7))),
       ],
   )
   assert qs.physical_qudits[1].tuning == transmon
   control = qs.coupling(qs.qudits[1], qs.qudits[2]).control
   assert control is not None
   control(0.1)                              # 1.4e7 Hz, linear between

.. rust-code:: user_guide/quantum_systems.rs
   :region: tuning_tables

.. lang-only:: rust

   Use ``FluxTuning`` to find the transition frequency and anharmonicity
   from circuit parameters, or to solve for a flux offset. Supply frequency
   and anharmonicity samples to the CPU simulator as a ``SampledFluxTuning``.
   Give samples in increasing amplitude order that cover zero and every
   played amplitude. For an exchange control, ``Table`` interpolates the
   exchange in Hz between measured amplitudes.

A tuning gives the qudit's 0-1 frequency in Hz, or the frequency and the
anharmonicity as a pair (a ``FluxTuning`` gives both); a control gives the
pair's exchange in Hz. A callable that takes an array of amplitudes is
called with all of a pulse's samples at once; one that takes a single
number is called at each sample. Only differences from the idle point are
used, so a control at amplitude 0 gives the coupling's ``strength_hz``:
the system checks it when it is built, within 1 Hz, and a control that
does not is a ``QuantumSystemDefinitionError`` at ``couplings[i].control``.
``charge_coupling_hz`` is the charge coupling g_c of a pair coupled
through charge, whose exchange is made by tuning its qudits, so both
qudits need a tuning; a coupling has a control or a charge coupling, not
both. The ready-made callables are ``FluxTuning`` (a flux-tuned transmon,
whose amplitude is in flux quanta), ``ExchangeControl`` (an exchange
tabulated against the amplitude, in its ``unit``) and ``Table`` (any value
tabulated against the amplitude); each is checked when it is given, and
``FluxTuning.frequency_at``, ``anharmonicity_at``, ``amplitude_for`` and
``ExchangeControl.at`` read it point by point.

.. lang-only:: python

   By position, a qudit's tuning is its fifth argument and a coupling's
   control and charge coupling follow its operator; the arguments taken by
   position before keep their places:

.. code-block:: python

   PhysicalQudit(0, 5.0e9, 50.0, 30.0, flux)                             # tuning=flux
   Coupling((1, 2), 4.0e6, {}, None, Table((0.0, 0.2), (4.0e6, 2.4e7)))  # control=Table(...)

.. rust-code:: user_guide/quantum_systems.rs
   :region: exchange_control

.. lang-only:: rust

   For an on-resonance pair, the exchange Hamiltonian swaps the two
   single-excitation basis states. Evaluate the table for each interval of
   the pulse, convert Hz to radians per nanosecond, and give those coefficients
   to the CPU solver. The example includes the idle exchange and models
   three constant-amplitude intervals. System-attached callable tuning and
   exchange-control models are currently available through Python.

A qudit or a coupling without them is built, compared, printed, pickled
and written to a file as before, as is every program on its system.
``q.replace(tuning=f)`` gives one (``None`` takes it away), and
``qs.replace(qudits={**qs.physical_qudits, 0: ...})`` changes a system's
qudit. Two systems are equal when their qudits' tunings and couplings'
controls are the same objects (a ready-made one, of equal values). A
system whose qudits give their frequencies as an ``Offset``, or not at all,
has tunings and controls as any system does and keeps its
``frequency_frame``: what a tuning or a control does is a difference from
its idle point. (A system whose qudits give no frequency has no couplings.)
Such a system has no charge couplings: one is made through its qudits'
frequencies in Hz, which the system does not state. A system with
``frames="bare"`` drives each qudit at its bare frequency, tunings or not.

A system file holds ``FluxTuning``, ``ExchangeControl`` and ``Table`` and
the charge couplings; a function has nothing a file can hold, so
``qs.as_dict()`` refuses it at its path (``qudits[0].tuning``), and a
pickle refuses a function that it cannot name (a lambda, a function made in
another function): give a ``FluxTuning`` or a ``Table``, or write the
system without the function and give it again after reading.

A calibration gives its qudits their tunings. A quantum system built with a
calibration (``pulse.quantum_system(..., calibration=...)``,
``pulse.systems.transmon_surface17(calibration=...)``) gives each qudit whose circuit the
calibration holds the ``FluxTuning`` of that circuit, and each coupling of
two such qudits that it calibrates the calibration's g_c as
``charge_coupling_hz``, each naming in ``source`` the calibration entries
it is read from: a kernel that drives their coupling lines uses the
calibration's circuits. They are made when first read, and a system built
again with the same calibration takes what it built before. On
``transmon_surface17`` with its shipped calibration, building the system,
its fingerprint, its pickles and its system file are as without them. A
qudit of the same values at its index has the same tuning, whatever its
label (a label is a name) and metadata, and ``replace()`` keeps it in a
copy whose ``index``, ``frequency_hz`` and ``anharmonicity_hz`` are as
they were, such as ``q.replace(t1_us=60.0)``; a change to any of them
resets it. A qudit built with another value of any other field has none,
unless a calibration gives it one. A system at a drift age
(``drift(qs, age)``) is the exception: its true qudits and couplings keep
the tunings, controls and g_c of the calibrated ones, the circuit being
the device's at any age.

What a calibration gives stays with the qudit and the coupling, without
the calibration: a variant (``qs.replace(layout=...)``, ``clock_ghz=``,
``control_system=``), a system built from the qudits, and a qudit given
another label keep the calibration's circuit, and a pickle and a system
file hold the tuning and the g_c themselves, so they read back equal,
with the same fingerprint, in a process that does not have the
calibration. A system file lists them under ``"calibrated"``: per qudit
``{"qudit": 3, "kind": "flux", "ec_hz": ..., "ej_max_hz": ...,
"asymmetry": ..., "idle_flux": ..., "source": ...}`` (only ``"qudit"``
where the calibration holds no circuit for it), per pair ``{"qudits": [10,
3], "charge_coupling_hz": ...}``, each with ``"calibration_fingerprint"``,
the ``Calibration.fingerprint`` of a calibration that is not shipped. A
file that names the system's calibration lists only what the qudits held
before it was applied (a system built with a calibration from the qudits
another calibration gave), since the calibration it names gives its own
again. An entry is read as written: a qudit's circuit fields come with
their ``"kind"``, and a file without it is refused at the entry. The
circuits and g_c a system's qudits and couplings read are part of its
fingerprint, so systems whose qudits read other circuits are unequal,
however equal their other values are.

.. code-block:: python

   import math

   qs = pulse.quantum_system("transmon_surface17")
   d4 = qs.physical_qudits[qs.qudit("D4").index].tuning
   assert isinstance(d4, FluxTuning)         # its calibrated circuit
   frequency, anharmonicity = d4(0.0)        # 3.878e9 Hz at the idle point
   assert math.isclose(d4.frequency_at(-0.3), d4.frequency_at(0.3))   # even about the sweet spot
   at = d4.amplitude_for(5.276e9)            # -0.3015 flux quanta to the CZ's frequency

.. rust-code:: user_guide/quantum_systems.rs
   :region: flux_operating_point

.. lang-only:: rust

   The shipped measurement calibration gives the detuning relative to the
   idle frequency and finds the absolute flux for a requested detuning.
   Subtract the idle flux to get the pulse amplitude. The sampled tuning
   supplies the frequency and anharmonicity at idle.

The outputs that play on these controls are a controller's coupling lines;
see :ref:`coupling-lines` in the controller backends guide.

The process quantum system
--------------------------

.. lang-only:: rust

   Set ``CUDAQ_PULSE_QUANTUM_SYSTEM`` to an embedded preset or a system file
   before launching the program with ``cargo run``. Call
   ``QuantumSystem::from_env()`` to resolve it, then call ``target()`` to compile
   a kernel for that system. Use an absolute path if you run from a different
   directory than the system file. The function returns an error if the
   variable is empty or unset.

A script can leave the choice of quantum system to the command line with a *process
quantum system*:

.. code-block:: bash

   CUDAQ_PULSE_QUANTUM_SYSTEM=transmon_surface17 python script.py
   python -m cudaq_pulse --quantum-system transmon_lattice:4 script.py --script-args
   python -m cudaq_pulse --quantum-system transmon_lattice:4 --quiet -m package.module --module-args
   python -m cudaq_pulse --quantum-system my_qpu.json script.py

The last line gives a system file by its path, as ``CUDAQ_PULSE_QUANTUM_SYSTEM`` also
takes one: a value that ends in ``.json`` or names a file, and is no registered name,
is read with ``QuantumSystem.load``, its layout, calibration and control system
included. The launcher sets the variable to the file's absolute path, so a process the
script starts gets the same system.

The launcher sets ``CUDAQ_PULSE_QUANTUM_SYSTEM`` for the script and passes the
script's own arguments through unparsed. As ``python`` does, it also runs a zip file or
a directory that holds a ``__main__.py``. With ``-m MODULE`` it runs a module instead,
as ``python -m`` does, and everything after the module name, dashes included, goes to
the module; the launcher's own options (``--quantum-system``, ``--quiet``, which drops
the banner it prints to stderr) come before ``-m``. ``pulse.quantum_system()`` with no
argument returns the process quantum system, whose handles the script then
passes to its kernels, or that its kernels read from a global; a kernel call
that neither passes nor reads qudit handles raises ``NoQuantumSystemError``.

Registered names are ``transmon_surface17``, ``transmon_lattice:N``
(``transmon_lattice:N:ring`` and ``transmon_lattice:N:grid`` for the other
topologies), ``cat_chain:N``, a line of cat qubits
(:doc:`../targets/cat_qubits/cat_chain`), and ``atom_array:N``
(``atom_array:N:grid``), an array of neutral atoms
(:doc:`../targets/neutral_atoms/atom_array`);
``pulse.systems.available_quantum_systems()`` lists them. Each is also a
function in ``pulse.systems`` that builds the same system, with the
argument after the colon as its argument:

.. lang-only:: rust

   Rust ships four embedded presets with compile targets and physical qudit
   descriptions. Resolve these names with ``QuantumSystem::from_spec`` or
   use ``QuantumSystem::from_dict`` to supply a layout. Add a process-wide
   name with ``register_quantum_system``. The factory gets the argument
   after the colon, and the name can be used as ``CUDAQ_PULSE_QUANTUM_SYSTEM``.

.. code-block:: python

   import cudaq_pulse as pulse

   print(dir(pulse.systems))
   assert pulse.systems.cat_chain(3) == pulse.quantum_system("cat_chain:3")
   assert pulse.systems.transmon_lattice(4, topology="ring") == pulse.quantum_system(
       "transmon_lattice:4:ring"
   )
   assert pulse.systems.atom_array(16, grid=True) == pulse.quantum_system("atom_array:16:grid")
   print(pulse.systems.transmon_lattice(4).name)

.. rust-code:: user_guide/quantum_systems.rs
   :region: embedded

.. code-block:: text
   :class: output

   ['UnknownQuantumSystemError', 'atom_array', 'available_quantum_systems', 'cat_chain', 'register_quantum_system', 'transmon_lattice', 'transmon_surface17']
   transmon_lattice:4

.. rust-output::

   transmon_surface17 17
   transmon_lattice:4 4
   cat_chain:2 5
   atom_array:4:grid 4

A system's ``name`` is the name it is registered under, whichever way it was
built. ``pulse.systems.register_quantum_system`` adds more names;
``pulse.quantum_system`` raises ``pulse.systems.UnknownQuantumSystemError``
for a name that is not registered. ``cudaq_pulse.quantum_systems`` holds
only the parts systems are built from.

``transmon_surface17`` is the distance-three surface-code quantum system of
Krinner et al., Nature 605, 669 (2022), built from the values the paper
publishes. Its qudits 0-16 are D1-D9, X1-X4 and Z1-Z4 (``PhysicalQudit.label``), and
its 24 couplings are the auxiliary-data pairs of the stabilizers, each with
its CZ's duration, buffers and interaction frequency (its ``CZ``
calibration, below).
``cudaq_pulse.quantum_systems.transmon.CZ_LAYERS`` gives the CZ time steps of a
cycle, each a tuple of (auxiliary, data) qudit pairs.
``python -m cudaq_pulse.doctor`` lists them and reports the process quantum system.
:doc:`../targets/transmons/transmon_surface17` shows the chip's layout,
frequencies, coherence and calibrated gates in tables and figures, and
:doc:`../targets/transmons/target` describes the transmon target it belongs
to. :doc:`../targets/cat_qubits/target` describes the second physics
target, cat qubits in storage modes with their buffers and ancillas, which
is in development and has no registered name yet. :doc:`../targets/index`
lists every target with its pages, tutorials and examples.

The paper's J / 2 pi ~ 7 MHz is the ``|11> <-> |20>`` coupling of the CZ at
each pair's interaction point (N. Lacroix, PhD thesis, ETH Zurich (2025),
Diss. ETH No. 31121, https://doi.org/10.3929/ethz-b-000740393, on the same
device); X2-D4's is measured, 7.4 MHz at 4.4 GHz (Hellings et al.,
arXiv:2503.04610). The simulated exchange comes from the
quantum system's calibration (below): one system-wide charge coupling g_c, and the
exchange J_qq = g_c <0|n_a|1> <0|n_d|1> at the idle points is 5.67-6.08 MHz.
The idle ZZ of the charge-coupled pairs is -4.5 to -7.3 kHz
(``cudaq_pulse.quantum_systems.transmon.transmon_surface17_idle_zz_hz``), below the
paper's "below about 8 kHz"; simulated with three levels, the couplings
reproduce it within a few percent. Each qubit also records its Hahn-echo T2
and thermal excited-state population from Tab. I (``QuantumSystem.t2_echo_times``,
``QuantumSystem.thermal_populations``): a simulation starts each qubit in its
thermal mixture and relaxes it there, and dephases at the Hahn-echo T2 with
``simulate(..., dephasing="t2_echo")``.

Calibrations
------------

A calibration holds the values that are fitted rather than published, apart
from the quantum system: for the ``transmon_surface17`` quantum system, the shipped
``transmon_surface17`` calibration holds each qubit's circuit (E_C, E_J,max and the SQUID asymmetry d, fitted to Tab. I and the
other sweet spot of Fig. 1c), each pair's charge coupling, the flux-line
model of Hellings et al., the in-model CZ knobs of all 24 pairs, each
qubit's single-qubit pulses and readout assignment errors, crosstalk,
defect bands and feedline groups. Every value records its
``kind`` (``published``, ``digitized`` or ``fitted``), ``source``,
``uncertainty`` and ``measurement_run``, one of the file's measurement runs.

.. code-block:: python

   qs = pulse.quantum_system("transmon_surface17", calibration="transmon_surface17", measurement_run="2022-main")
   cal = qs.calibration
   cal.entry("qudits", "D4", "ec")        # value with its provenance
   cal.exchange_hz("X2-D4")               # J_qq at the idle points
   cal.exchange_hz("X2-D4", data_hz=4.4e9)  # ... with D4 tuned to 4.4 GHz
   cal.idle_zz_hz("X2-D4")
   cal.flux_for_detuning("D4", 500e6)     # flux quanta for a +500 MHz detuning
   cal.detuning_for_flux("X2", 0.25)

.. rust-code:: user_guide/quantum_systems.rs
   :region: measurement_calibration

.. rust-output::

   D4 charging energy: 165.184 MHz
   X2-D4 exchange: 5.683 MHz at idle, 6.054 MHz with D4 at 4.4 GHz
   X2-D4 idle ZZ: -5.888 kHz
   D4 flux for +500 MHz: 0.363949
   X2 detuning at 0.25 flux quanta: -665.203 MHz

.. lang-only:: rust

   The Rust system reader accepts a shipped calibration name, a local
   calibration file, or embedded measurement data. Use
   ``QuantumSystem::measurement_calibration`` to read applied measurement
   data, including provenance, exchange, and flux detunings. A named
   calibration of an embedded preset round-trips by name and measurement run.

``calibration=`` is a shipped name, the path of a calibration file or a
``cudaq_pulse.quantum_systems.Calibration``; the ``transmon_surface17`` quantum system uses the
``transmon_surface17`` calibration by default. Its couplings, pulses and readout errors replace the system's, so quantum systems with different
calibrations compile separately. Detunings are in Hz; for qubits whose
circuit, including d, is calibrated (``Calibration.flux_qudits``, all 17
here) ``flux_for_detuning`` and ``detuning_for_flux`` convert to and from
flux quanta. Every value in the shipped file is published, digitized from a
published figure, or fitted, and cites its source; fitted values also name
the fitting method.

The coupling is one system-wide charge coupling, g_c = 3.12 MHz
(``coupling.charge_coupling_g_c.calibration_A``), fitted so that X2-D4's
``|11> <-> |20>`` coupling is Hellings et al.'s measured 7.4 MHz at 4.4 GHz.
At each pair's own interaction point it gives J_2 = 7.3-9.6 MHz, the idle
exchange is 5.67-6.08 MHz and the idle ZZ -4.5 to -7.3 kHz. The CZ knobs
are fitted with the same coupling, so the simulated quantum system and its gates
agree.

The CZ knobs (``cz.knobs.per_pair``) are those of the sudden-net-zero pulse
the quantum system uses (Negirneac et al., PRL 126, 220502 (2021)): the plateau
duration t_p, the 2.5 ns transition section t_mid, its amplitude B and the
amplitude offset, fitted in a closed two-transmon model (five levels each,
no rotating-wave approximation, ideal flux line, no spectators) for a
conditional phase of 180 degrees and the least leakage. Their mean
duration, 2 t_p + t_mid, is 65.0 +- 4.8 ns against the published 68(7) ns.
Each record names the coupling it was fitted with in ``coupling_used``,
the system-wide g_c. Each record keeps its predicted phase and leakage and its ``flags``:
nine pairs leak at least 1e-4, a floor set by the 0.417 ns time grid, and
Z2-D7 defaults to an unphysical B = 1.934 (its data qubit moves only 261
MHz), with the in-range alternatives in ``alternatives``.

The papers publish the single-qubit pulse shape (40 ns DRAG pulses, a
Gaussian of sigma = 10 ns truncated at +-2 sigma) but no DRAG coefficients
and no 1-2 pulse; the calibration fits them (``single_qubit_gates``) in a
closed Duffing model of each qubit with its published anharmonicity. Each
qubit's ``X`` (and the ``X90``, ``Y`` and ``Y90`` derived from it) takes
``beta_ns`` 0.51-0.58, which minimizes the leakage and phase error of ``X``
and ``X90`` together: in simulation with each qubit's T1 and T2*, ``X``
then errs by 9.6e-4 and ``X90`` by 8.6e-4 on average, against the
published single-qubit randomized-benchmarking error of 9e-4 (2.7e-3 for
``X`` with beta 0). The ``X`` of the 1-2 transition is 20 ns long
(sigma = 5 ns), with a fitted amplitude and beta; the duration minimizes the
device-mean error of the pulse, decoherence included, and it returns ``|2>``
to ``|1>`` with probability 0.997-0.999. ``beta_ns`` is fitted for these
durations: a pulse replaced with another duration needs its own.

Tab. I gives each qubit's two-state readout error, the mean of P(1|0) and
P(0|1) after a preselection readout, but not the two errors apart.
``readout.assignment`` keeps the published value and the assignment errors
of each qubit's ``DispersiveReadout``, its ``confusion`` ``[[1 - e, e], [e,
1 - e]]``: one error ``e`` for both states, fitted so
that ``simulate(..., readout="model")`` of the paper's characterization
(``|0>``, and ``|1>`` from ``X``, then the qubit's ``READOUT``) reproduces
it. The simulation relaxes the qubit during the readout pulse and takes the
outcome at its end, so the fitted error is the rest; for D2, D9 and X4 the
relaxation alone already exceeds the published error (0.51, 0.64 and 0.86 %
against 0.5, 0.5 and 0.8 %), and their assignment is ideal (no
``confusion``). ``"model_with_decay"`` reports the same levels, and differs
only in the IQ points. ``pulse.systems.transmon_surface17(calibration=None)``, the published
values alone, keeps beta 0, no 1-2 pulse and ideal assignment.
