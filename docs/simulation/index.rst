..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulation
==========

.. meta::
   :description: Simulate pulse programs on a CPU or an NVIDIA GPU with CUDA-Q Pulse: the open-system model, the simulation lowering, and emulation in virtual time.

A compiled program can be run without control electronics in two ways.
*Simulation* evolves the quantum system's model under the program's pulses,
on a CPU or on an NVIDIA GPU. *Emulation* runs the program's timing and its
classical calls in virtual time, without physics. This section holds what
the documentation says about both; the pages about kernels, control systems
and compiling do not depend on it.

GPUs matter in two places in CUDA-Q Pulse: a decoder that a program calls in
its control loop during a shot (:doc:`../targets/transmons/tutorials/realtime_decoding`), and
density-matrix simulation on an NVIDIA GPU, which is a research preview.

Read first: :doc:`../tutorials/first_pulse_program`, the CPU simulation
tutorial.

.. toctree::
   :maxdepth: 1

   ../user_guide/gpu_execution
   ../targets/index

What you can do with a compiled program
---------------------------------------

Simulate it (``pulse.simulate``, with the NumPy reference on any machine or
on an NVIDIA GPU), or emulate it in virtual time against its classical
services (``classical.emulation.emulate``). Both take the program that a
controller backend takes; see :doc:`../tutorials/control_electronics` for
that path.

Gate error, leakage and Pauli errors
------------------------------------

``pulse.simulate`` follows a program from one initial state. Its result
also reads what one run of the program does to any state of its qudits:
``gate_error(gate)``, ``leakage()`` and ``pauli_error(gate)``. Reach for
them when the question is about the operation rather than one state: a
gate's error against its ideal, the population it leaks, the Pauli errors
that follow it. The kernel here is the calibrated X of
``transmon_surface17``:

.. lang-only:: rust

   Call ``simulate_for_gate_metrics`` with a scheduled program and its
   simulation options. The first metric reads the final drive tones and
   derives the map on levels 0 and 1. The result reuses that map for
   subsequent queries.

.. code-block:: python

   import numpy as np

   import cudaq_pulse as pulse


   @pulse.kernel
   def x_gate(qubit):
       drive_line = get_drive_line(qubit)
       drive(drive_line, drive_line.get_calibration(pulse.gates.X))


   system = pulse.quantum_system("transmon_surface17")
   qubit = system.qudits[0]
   result = pulse.simulate(x_gate, qubit)
   print(f"error {result.gate_error(pulse.gates.X):.2e}, leakage {result.leakage():.2e}")
   pauli = result.pauli_error(pulse.gates.X)
   for label, p in pauli.items():
       print(f"{label}: {p:.2e}")

.. rust-code:: tutorials/coherence.rs
   :region: gate_error

.. code-block:: text
   :class: output

   error 7.57e-04, leakage 1.45e-04
   X: 3.45e-04
   Y: 3.05e-04
   Z: 2.68e-04

.. rust-output::

   error 7.57e-4, leakage 1.45e-4
   X: 3.45e-4
   Y: 3.05e-4
   Z: 2.68e-4

They read the computational subspace, levels 0 and 1 of each qudit;
``gate_error`` and ``pauli_error`` take the ideal, a gate of
``pulse.gates`` or a unitary on that subspace. ``leakage()`` is the mean
population that leaves the subspace in one run, from its maximally mixed
state. ``pauli_error(gate)`` gives the probabilities of the Pauli errors
that follow the ideal gate; with the identity's share, which is the process
fidelity F_pro, they sum to 1 - L, L the leakage. ``gate_error(gate)`` is
one minus the average gate fidelity F, with the leakage counted:
``F = (d F_pro + 1 - L) / (d + 1)``, d = 2 for one qudit and 4 for two:

.. code-block:: python

   d = 2
   leakage = result.leakage()
   process = 1 - leakage - sum(pauli.values())
   print(f"F_pro {process:.6f}, 1 - F {1 - (d * process + 1 - leakage) / (d + 1):.2e}")

.. rust-code:: tutorials/coherence.rs
   :region: gate_process

.. code-block:: text
   :class: output

   F_pro 0.998937, 1 - F 7.57e-04

.. rust-output::

   F_pro 0.998937, 1 - F 7.57e-4

Over a sweep each reader gives an array, one entry per member: here the
error of a Gaussian pulse against an X, for amplitudes around the π pulse
of the kernel of :doc:`../getting_started`:

.. code-block:: python

   @pulse.kernel
   def flip(qubit, amplitude: float):
       drive_line = get_drive_line(qubit)
       drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))


   amplitudes = np.linspace(0.15, 0.18, 7)
   errors = pulse.simulate(flip, qubit, amplitudes).gate_error(pulse.gates.X)
   best = np.argmin(errors)
   print(f"lowest error {errors[best]:.2e} at amplitude {amplitudes[best]:.3f}")
   assert errors.shape == amplitudes.shape

.. rust-code:: tutorials/coherence.rs
   :region: gate_sweep

.. code-block:: text
   :class: output

   lowest error 3.20e-03 at amplitude 0.165

.. rust-output::

   lowest error 3.20e-3 at amplitude 0.165

What the Python readers cost, and what they refuse:

- ``simulate`` itself does no extra work for them. The first of the three
  read on a result simulates the program again from L**2 states, L the
  levels of its qudits multiplied together: 9 states for one transmon at
  three levels, 81 for two. The result keeps what they give, so the other
  readers, and the same one again, read it at no cost. The states run with
  the options of the simulation that made the result (``levels``,
  ``quantum_system``, ``backend``, ``dt_ns``, ``integrator``,
  ``dephasing``, ``handlers``, ``readout``, ``latency_branching``). On the
  CPU backend they run together, stacked, in one simulation: the program is
  lowered once and each step acts on all of them. A program that measures,
  calls functions or takes expectations, a model simulated by trajectories,
  and the GPU backend run one simulation per state. Without ``dt_ns``, each
  state takes the fixed default step, where ``simulate`` of a register of
  more than 4 levels in all adapts it to the state's error: the readers may
  differ from what states simulated one at a time give by about 1e-10.
- A measurement inside the program is kept unread: they read the run
  averaged over its outcomes. A measurement whose outcome nothing reads
  acts as a channel (the sum of its projections) in one stretch, and one
  whose outcome a branch or feedback reads is followed on each outcome
  until nothing reads it again and the arms join; so a loop of measured
  reset rounds avoids doubling with each round. Where the arms cannot be
  shown to join, each path of outcomes is followed as before.
- Each qudit's output is seen from the tone of the drive line that reaches
  it, as that tone is at the end of the program: the phase the next pulse
  on the tone sees, where ``density_matrix`` is in each qudit's own
  reference. A program that changes the tone on a branch of a measurement
  so that it ends differently on different paths of outcomes, or sets it
  from a value known only at run time, is refused with ``UnsupportedError``
  before any of the states is simulated, as is a result simulated with
  ``t_end`` (the readers read a whole run), a post-selected result, and a
  deep-copied or unpickled one, which hold no program to simulate. A result
  that read them before it was copied or pickled keeps what they gave. A result
  keeps only what it needs to simulate the call again (the program the
  call shares with every other call, and the call's values), so results
  kept in numbers keep no module each.

:doc:`../tutorials/coherence` reads the error of a gate
on a qubit whose frequency moved; :doc:`../api/simulation` is the reference
of the readers.

What is modeled
---------------

The simulators evolve the quantum system's model, not a device. The options
of ``pulse.simulate`` that choose what the model includes
(:doc:`../api/simulation` has them all):

- ``dephasing``: dephase at each qudit's Ramsey T2* (``"t2_star"``, the
  default) or its Hahn-echo T2 (``"t2_echo"``), which every simulated qudit
  must have.
- ``readout``: ``"ideal"`` (the default) reports the measured level.
  ``"model"`` reports through each qudit's assignment error, the
  ``confusion`` matrix of its ``DispersiveReadout``, and
  ``"model_with_decay"`` reports the same levels (the measured level is
  taken at the end of the readout, relaxation during it included) and
  changes only the IQ points a classical call takes. A
  mapping from qudits to matrices, ``readout={q: [[0.98, 0.02], [0.1,
  0.9]]}``, gives those qudits' matrices for this simulation alone (see
  `Readout errors`_).
- ``levels``: levels per qudit. By default each qudit has the levels its
  quantum system's simulation model declares for it (3 for a
  ``TransmonModel``); an int sets every qudit's, and a dict by quantum
  system qudit index sets those it names.
- ``shots_count``: sample this many per-shot measurement records, a positive
  int; ``None`` (the default) samples none. ``seed`` is the seed for sampling
  the records.
- ``backend``: ``"cpu"`` (the default) for the NumPy reference integrator
  (RK4), ``"gpu"`` for the cuDensityMat runtime.

The two parts below hold for CPU and GPU simulation alike.

Physical Model
~~~~~~~~~~~~~~

The simulated space holds only the qudits the program uses: those it gets a
drive or readout line on, one mode each in increasing order of quantum system index.
A pair at qudits 13 and 3 of the 17-qudit ``transmon_surface17`` quantum system is a 3 x 3 problem
with three levels, not a 3^14 one. Couplings and residual ZZ between those
qudits keep their quantum system values; the other qudits are left out, with their
couplings, as classical spectators in their ground state. To simulate an
idle qudit, get a line on it. ``result.qudits`` lists the quantum system qudit of
each mode: ``result.qudits[i]`` has ``result.dims[i]`` levels and is digit
``i`` of the state index, least significant first. An ``initial_state``
uses the same layout, and measurements report quantum system qudits.

The native simulation lowering is a transmon model in one rotating frame per
qudit, with the levels the quantum system's simulation model declares for it (three
for a ``TransmonModel`` or an ``OscillatorModel``) unless ``levels`` sets them. An
``OscillatorModel`` qudit that gives no ``anharmonicity_hz`` is a linear mode. Drive envelopes are converted to X/Y Hamiltonian
coefficients in radians per nanosecond; tone frequency and phase determine the
rotating-frame detuning and quadrature. Drive terms are in the rotating-wave
approximation: the counter-rotating terms, which turn at about twice the
qudit frequency, are dropped. Against an exact lab-frame evolution of a
three-level transmon, that costs about 2e-5 in population for a 40 ns pi
pulse and about 3e-4 for a 10 ns one; the integrator's own error is far
smaller. A quantum system may supply
``amplitude_scale_rad_per_ns`` explicitly, or pulse infers a scale from the
amplitude of the qudit's ``X`` calibration when it publishes one.

The quantum system's relaxation and dephasing data produce Lindblad collapse operators.
A qudit whose ``thermal_population`` p is nonzero starts in its thermal
mixture (the excited level holds p, and higher levels follow the same
Boltzmann ratio p / (1 - p) per level) unless ``initial_state`` is given,
and relaxes towards it: down at (1 - p) / T1 and up at p / T1, so
populations relax at the measured 1 / T1. Qudits dephase at their Ramsey
T2*, or at their Hahn-echo T2 with ``simulate(..., dephasing="t2_echo")``.
A coupling's operator comes from the system's ``model``: for an
``OscillatorModel``, and a ``TransmonModel`` (its subclass), it is the
exchange g (a^dagger b + a b^dagger), with ``strength_hz`` = g / 2 pi, in the rotating-wave approximation (the
counter-rotating terms a b and a^dagger b^dagger are dropped). In the
qudits' own frames it turns at their detuning, so detuned qudits exchange
little and coupled transmons with three or more levels acquire the
dispersive ZZ shift. A coupling whose ``strength_hz`` is ``None``, not
measured yet, is refused by name when the program's qudits include both of
its qudits. A ``residual_zz`` entry of rate zeta (E11 - E10 - E01 + E00 = zeta) adds zeta n_a n_b,
and one with ``levels=(i, j)`` adds ``zeta |i><i| (x) |j><j|`` instead. With
three or more levels, a qudit's drive acts through
its ladder operator (X = a + a^dagger, Y = i(a^dagger - a)) and
``anharmonicity_hz`` adds (alpha / 2) n (n - 1), so leakage out of the qubit
subspace is modeled; with two levels the anharmonicity is calibration
metadata only.

An Oscillator of Many Levels
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A qudit of many levels with no anharmonicity is a harmonic oscillator cut
off at its highest level: an ``OscillatorModel`` qudit that gives no
``anharmonicity_hz``, or a qudit with ``anharmonicity_hz=0.0``. The
library's physics tests compare such a qudit with closed forms: a resonant
drive takes the vacuum to a coherent state, ``t1_us`` is the loss of one
photon at a time and keeps a coherent state pure, an exchange coupling to a
transmon moves the oscillator's frequency with the transmon's level (the
dispersive shift), a ``residual_zz`` entry with a two-level qudit lets that
qudit read the oscillator's photon-number parity, and a resonant coupling
to a qubit gives the vacuum Rabi oscillation at 2 g sqrt(n + 1) from n
photons. A readout of the oscillator itself measures its photon number,
one outcome per level.

**Choosing the levels.** The number of levels is a cut-off you choose:
the model's ``levels`` (``OscillatorModel(levels={0: 30})``), or
``levels`` of ``simulate``, which overrides it. Nothing warns when the
highest level holds population, and a state that reaches it is no longer
an oscillator's state: the cut-off ladder has no level above it. Take enough levels to
hold the photon numbers your program reaches with room above them (a
coherent state of mean photon number m spreads over about m plus a few
times sqrt(m) levels), then check: simulate again with more levels and
compare what you read, and read the population of the highest level from
``result.level_populations(qudit)``. :ref:`oscillator-model` in the API
reference does both for a driven mode that loses photons, against its
closed form, and lists what the simulator reads of each qudit.

**What more levels cost.** The simulator evolves the density matrix of the
qudits the program uses. Its number of entries is the square of the
product of their levels: it grows with the square of an oscillator's
levels, and a qudit beside it multiplies it by the square of that qudit's
levels. The cut-off check in :ref:`oscillator-model` prints the entries
for each cut-off it simulates.

These oscillators are the first part of a second physics target, cat
qubits, which is in development: :doc:`../targets/cat_qubits/target`
describes it and says which of its parts run today, and
:doc:`../targets/cat_qubits/tutorials/storage_mode` simulates them step by step.

.. _measurement-simulation:

Measurement and Feedback
~~~~~~~~~~~~~~~~~~~~~~~~

``pulse.simulate()`` evolves a program that measures, and branches on the
results, in intervals between measurements. A readout measures its qudit in
the computational basis when it completes: every level ``k`` is a separate
outcome, and each continues along its own path, on which a branch on that
measurement takes the arm the outcome selects. The unnormalized states of
all paths sum to the ensemble

.. math::

   \rho' = \sum_m U_m P_m \rho P_m^\dagger U_m^\dagger

with no sampling error. Requesting ``shots_count`` also samples per-shot records
of the outcomes from the same branch probabilities.

.. lang-only:: rust

   The CPU example supplies a superposition of levels 0 and 1 as its initial
   state so the reset has both readout branches. ``CpuProgramOptions`` sets
   the register and its relaxation parameters.

.. code-block:: python

   import math
   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit

   qs = pulse.quantum_system(
       name="one-qubit-demo",
       qudits={
           0: PhysicalQudit(
               index=0,
               frequency_hz=5.0e9,
               anharmonicity_hz=-200.0e6,
               t1_us=50.0,
               t2_star_us=30.0,
               drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
           )
       },
   )

   @pulse.kernel
   def active_reset(qubit):
       drive_line = get_drive_line(qubit)
       readout_line = get_readout_line(qubit)
       readout_time = 500 * pulse.ns
       pi_time = 20 * pulse.ns
       result = readout(readout_line, square(readout_time, 0.05))
       sync(drive_line, readout_line)
       if result:
           drive(drive_line, square(pi_time, math.pi / 20.0))

   scheduled = active_reset.lower(qs.qudits[0])
   result = pulse.simulate(scheduled, shots_count=1000, backend="cpu")
   result.density_matrix   # ensemble state at the end
   result.level_population(1)   # P(1) of the one qudit; level_population(1, qudit=q) for one of several
   result.level_populations()   # [P(0), P(1), P(2)] for a three-level qudit
   result.branches         # [Branch(levels=(0,), probability=0.5, calls=()), ...]
   result.records          # one row of outcomes per shot

.. rust-code:: user_guide/simulation.rs
   :region: active_reset

``density_matrix`` is given in the reference that rotates at each simulated
qudit's own frequency, before the couplings among the simulated qudits
dress it. The tone of a coupled
qudit's drive line is at its dressed frequency, which its couplings move
(by about g²/detuning for one neighbour). So a phase read from
``density_matrix`` drifts against the tone at their difference, while
populations are the same in both. The same holds for a qudit that the
simulated system moves away from the frequency the program was compiled
for, as a ``Drift`` does: an idle on a qudit 100 kHz away shows no phase in
``density_matrix``, while its tone has turned 0.628 rad against it in 1 µs.
To measure a phase as the tone sees it, turn it onto a population with a
pulse and read that, or read the result's ``gate_error``, ``leakage``
and ``pauli_error``, which see one run from the program's tones
(:doc:`../tutorials/coherence` shows both).

``result.postselect(keep)`` is the result over the branches the test
``keep`` accepts, a function of a ``Branch``: its state is their state,
normalized, ``acceptance`` is the probability of the kept branches, and
``records`` holds the shots that took them. A herald or a check is
post-selected on its outcome or on a classical call's answer:

.. code-block:: python

   kept = result.postselect(lambda b: b.levels[0] == 0)   # the shots that read 0
   kept.acceptance            # their probability, 0 to 1
   kept.density_matrix        # their state, of trace 1
   kept.level_populations()

.. rust-code:: user_guide/simulation.rs
   :region: postselect

``backend="cpu"`` integrates the same lowered operator with a NumPy RK4
reference; ``backend="gpu"`` evolves each interval with cuDensityMat, starting
from the projected state. By default each qudit has the levels its quantum system's
model declares (three for a transmon); ``levels=2`` simulates qubits, an int
sets every qudit's levels and a dict by quantum system qudit index sets those it
names. With three or more levels a transmon includes its anharmonicity.

Given an ``accuracy`` (``simulate(kernel, q, accuracy=1e-8)``), the CPU
backend may integrate a shaped stretch with a longer step than the default
one: a whole multiple of it and a whole fraction of a clock cycle, on a
register of at most 4 levels in all. Each stretch takes the longest such
step whose error on the state it is given, estimated from two runs of the
stretch at longer steps, is within its share of ``accuracy``, its length
over the time simulated, so the whole result stays within ``accuracy`` of a
converged step. No step resolves the fastest frequency the simulation holds,
or the rate at which a stretch's coefficients turn (a tone moved off its
qudit), with fewer than 20 steps per period. The runs are kept by the
stretch, not the state, so a recurring stretch reuses them. A stretch they
would not pay for (on one two-level qudit, one of under about 150 ns) keeps
the default step, and a state the default step already misses by more than
``accuracy`` is not given a finer step. ``accuracy`` is refused together
with ``dt_ns``. The members of a sweep, the process readers
(``gate_error``), the GPU backend and a model that simulates trajectories
keep the default step, and so does a ``simulate`` a classical handler calls
unless it is given an ``accuracy`` itself.

.. lang-only:: rust

   Set ``SimOptions::accuracy`` to ``Some(1e-8)`` to let the dense CPU
   propagator choose longer clock-aligned steps for shaped stretches within
   that error budget. Set either ``accuracy`` or ``dt_ns`` for a simulation.

   Set ``SimOptions::quantum_system`` to simulate a schedule with another
   system's model and calibrations. An eliminated-buffer cat model evolves
   the storage and any other retained modes on the CPU, including shaped
   pumps. Match the initial state to the retained modes. The result's
   ``qudits`` and ``dims`` describe that reduced register.

Expectation values
~~~~~~~~~~~~~~~~~~

``expectation(q, operator)`` in a kernel takes the expectation value of an
operator on a qudit at that point of the program. The operator is a function
of the qudit's lowering operator ``a``, which the simulation calls with ``a``
at the levels it simulates, so one program is simulated at any number of
levels. Of several qudits, name them in a tuple and give a function of one
lowering operator each, on their joint space in the order named. The
statement takes no time: no pulse moves for it, and the value is taken at the
latest of the times the qudit's lines have reached, so a pulse written after
it on a line that is behind may play before that time. ``sync`` the lines
first when one moment is meant. A coupling line is not one of the qudit's
lines here: a pulse on it changes the qudit but does not move the statement,
so ``sync`` the coupling line with the qudit's drive line before the statement,
and again after it when pulses follow. The kernel returns what the statement gives,
and ``result.returned`` holds its value: a float, or a complex number where
the operator is not Hermitian at the simulated levels.

.. code-block:: python

   import numpy as np
   from cudaq_pulse.ops import expectation

   def number(a):
       """The photon number: level k counts k."""
       return a.conj().T @ a

   @pulse.kernel
   def excite_then_measure(qubit):
       drive_line = get_drive_line(qubit)
       readout_line = get_readout_line(qubit)
       drive(drive_line, square(10 * pulse.ns, math.pi / 20.0))
       before = expectation(qubit, number)
       sync(drive_line, readout_line)
       level = readout(readout_line, square(500 * pulse.ns, 0.05))
       after = expectation(qubit, number)
       return level, before, after

   result = pulse.simulate(excite_then_measure.lower(qs.qudits[0]), shots_count=1000)
   level, before, after = result.returned   # the levels per shot, then two means
   result.errors      # (None, 0.0, 0.0): the density matrix states no error
   result.counts      # (None, 1000, 1000): the shots each mean is over
   result.branches[0].values   # (before, after) on the branch that read 0
   assert result.branches[0].values[1] < 1e-9   # which holds no photon after
   qubit = result.code_state(qs.qudits[0])
   qubit.density_matrix        # 2 x 2 in levels 0 and 1, of trace 1
   qubit.leakage               # the population of level 2

.. rust-code:: user_guide/simulation.rs
   :region: expectations

.. lang-only:: rust

   Supply each row-major operator matrix in ``SimOptions.expectations`` by
   its recorded number. Read aggregate expectation values, per-branch
   values, and shot records from the result. The example projects the
   qutrit density onto levels 0 and 1 and normalizes the resulting matrix.

The mean of a statement after a measurement is over the branches,
weighted by their probability; ``result.counts`` gives the weight each mean
is over (the shots that reached it, or their probability without
``shots_count``), and each branch's ``values`` holds its own value of each
statement, returned or not, ordered by the statement's number (its place
among the kernel's statements). ``result.postselect(...)`` gives the means over the branches it
keeps. ``result.errors`` states each mean's error: 0.0 from the density
matrix; from trajectories, a bound at the confidence of four standard errors
(1 - 6.3e-5) that holds for any distribution of the trajectories' values: a
betting confidence interval for a bounded mean (Waudby-Smith and Ramdas
2023). For n trajectories it is about the larger of 4.5 standard errors and
14 / n of the value's range: the second sets the error of a mean that a few
trajectories set, as a level only rare jumps reach, since a value no
trajectory drew may be large. A trajectory's value is not
a measurement outcome: only the mean over the trajectories estimates the
ensemble's value.

.. lang-only:: rust

   For a modeled Cat system above its ``dense_up_to`` threshold, set
   ``shots_count`` to the number of CPU trajectories and ``seed`` for replay.
   Supply an initial ket or density matrix. Read the total with
   ``trajectory_count()`` and the mode populations with
   ``level_populations(qudit)``. The register density is available through
   ``density.try_density()`` for up to 2,048 levels. The result
   of ``expectation_statistics(number)`` gives the estimate, the real
   part's error, and the number of trajectories that reached the
   expectation. For a non-Hermitian operator, use
   ``expectation_error(number)`` to get both parts' errors. The error
   includes the probability of negligible first-jump channels scaled
   by the operator's range. If a first-jump channel contributes appreciably
   but the requested count cannot resolve it, simulation reports the channel
   and the minimum count.

``result.code_state(qudit)`` is the qubit a qudit encodes, in levels 0 and 1:
its density matrix normalised to those two levels, and the probability
outside them, with every other qudit traced out.

Hardware runs nothing for the statement: the exports and controllers take
the program as if it were not there. In MLIR it is ``simulation.expectation``,
in a dialect of its own that a program loads only when it holds one. A
statement in a loop takes one value per round. A loop that holds a statement
is written out, even with ``unroll_threshold=0``, so compile time grows with
its rounds. A statement in an arm of an ``if`` or in a loop that is left when
the program runs (``loop_exit="run_out"``), a kernel called with a schedule
of its own, the GPU backend, ``branches="sampled"`` and classical calls are
refused by name for now. Under a readout model a branch is a path of reported
levels and true ones, and its values are those of its true state. Two square drives that the
passes join into one are joined across a statement too, which then reads the
joined drive where the first one ended. A statement the kernel does not return
is simulated as well: its values are in each branch's ``values``. Where a
qudit's lines are fetched never moves a statement. An expectation of a qudit
whose lines only statements take (no drive, readout, wait, sync or phase
change) is refused when the kernel compiles; a qudit the program only waits
on is left to decay.

Readout errors
~~~~~~~~~~~~~~

A readout's assignment error is the ``confusion`` of its
``DispersiveReadout``: one row per true level, one column per reported
level, ``confusion[k][r]`` the chance that level ``k`` is reported ``r``.
Each row is a distribution; the matrix may be rectangular, as a
discriminator of two outcomes is for a transmon of three levels:

.. code-block:: python

   from cudaq_pulse.quantum_systems import DispersiveReadout

   two_outcomes = DispersiveReadout(
       confusion=[
           [0.98, 0.02],  # |0>
           [0.10, 0.90],  # |1>
           [0.25, 0.75],  # |2>, read by a discriminator of two outcomes
       ]
   )

.. rust-code:: user_guide/simulation.rs
   :region: readout_assignment

A level past the last row, or a qudit without a matrix, is reported as
itself. Under ``readout="model"`` the state is projected on the true level,
and everything the program does next follows the reported one, as on a
device: a measured ``if`` takes the arm of the reported level, a classical
call receives it, and ``records`` and ``returned`` hold it.
``result.true_records`` holds, row for row with ``records``, the level each
qudit was in; with ``readout="ideal"`` it is ``records``. A seed gives the
same rows of both every run.

``readout={q: matrix}`` gives a qudit's matrix for one simulation, in place
of its quantum system's, so a sweep of the error needs no new quantum
system. Here the active reset above, whose arm follows a wrong report too:

.. code-block:: python

   for error in (0.0, 0.01, 0.05):
       matrix = [[1 - error, error], [error, 1 - error]]
       swept = pulse.simulate(
           scheduled, readout={qs.qudits[0]: matrix}, shots_count=1000, seed=7
       )
       wrong = (swept.records != swept.true_records).mean()   # about error

.. rust-code:: user_guide/simulation.rs
   :region: sweep_assignment

A simulation with shots also gives each shot's IQ points and, one
measurement at a time, the received signal they integrate. Neither is
drawn until it is read, and reading them changes no other value of the
result. The qubit needs a resonator to read out through:

.. code-block:: python

   from cudaq_pulse.quantum_systems import DispersiveReadout

   resonator = DispersiveReadout(
       dispersive_shift_hz=-2.0e6, linewidth_hz=6.3e6, photons_at_unit_amplitude=1600.0
   )
   read_qs = qs.replace(qudits={0: qs.physical_qudits[0].replace(readout=resonator)})
   result = pulse.simulate(
       active_reset.lower(read_qs.qudits[0]),
       shots_count=2000,
       seed=11,
       readout="model",
       iq=True,
   )
   result.iq.shape            # (2000, 1): complex128, NaN where a shot did not measure
   trace = result.iq_trace(0)  # (2000, 1000): complex64, a sample per cycle of the 500 ns window

.. rust-code:: user_guide/simulation.rs
   :region: square_iq

.. rust-output::

   IQ points: (2000, 1)
   Trace samples per shot: 1000

.. lang-only:: rust

   ``SimOptions::iq`` retains the simulated readout windows and uses the
   dispersive models in ``SimOptions::iq_callbacks``. ``result.iq()`` draws
   the points in shot and measurement order. ``result.iq_trace(m)`` streams
   traces for measurement ``m`` one shot at a time. Skipped measurements
   give ``None``. Trace rows carry their integration weights and the cycle
   duration, so a path with a different window uses its own weights.

``iq=True`` asks the simulation to keep what the points are drawn from;
without it a result keeps nothing for them, pickles as before, and
``result.iq`` raises an error that says to pass it. Without a ``seed``,
the simulation draws one and keeps it, so a copy or a pickle of the
result reads the same points. ``iq=True`` is refused before anything is
simulated where no points are kept: a model that simulates by
trajectories (a register past its dense size), a cat model whose buffer
is eliminated, a program that takes expectations, and a program that
holds a coupling line. ``result.iq`` is drawn
from the qudit's ``DispersiveReadout`` and the
envelope its readout drove, as a classical call's IQ points are
(:doc:`../user_guide/classical_calls`): at the level the shot's window
started at, so a relaxation in the window counts once. A shot that gave a
call its points has those. ``result.iq_trace(m)`` is the
demodulated signal of measurement ``m``'s window with its noise, drawn
given each shot's point so that it integrates to it:
``iq[:, m] == (trace * conj(w)).sum(axis=1) * dt / sqrt(window_ns)``, with
``w`` the window's weights (1 for a ``readout``) and ``dt`` one cycle. A
trace of a 300 ns window at 2 GHz takes 240 MB for 50,000 shots, so it is
read per measurement. ``postselect`` keeps the kept shots' points and
traces, and a pickled result reads the same ones.

With relaxation during the window, a qutrit read out at ``|0>`` can have
started at ``|2>`` and rung through ``|1>``. The receiver follows the field
through each inferred transition. With ideal assignment, postselect on the
measured level to examine the shots that relaxed to the ground level.

.. code-block:: python
   :class: fragment

   relaxing = read_qs.physical_qudits[0].replace(t1_us=0.15, thermal_population=0.0)
   relaxing_qs = read_qs.replace(qudits={0: relaxing})
   result = pulse.simulate(
       active_reset.lower(relaxing_qs.qudits[0]),
       initial_state=[0.0, 0.0, 1.0],
       levels=3,
       shots_count=2000,
       seed=11,
       readout="model_with_decay",
       iq=True,
   )
   relaxed = result.postselect(lambda branch: branch.levels[0] == 0)
   trace = relaxed.iq_trace(0)[0]
   assert relaxed.acceptance > 0.9
   assert len(trace) == 1000

.. rust-code:: user_guide/simulation.rs
   :region: relaxing_qutrit_iq

The decay times can describe individual directed transitions. A qudit with
only a ``|2>`` to ``|0>`` decay rings through one transition. In Rust, specify
the same transition in the collapse operator and the IQ receiver model.

.. code-block:: python
   :class: fragment

   direct = read_qs.physical_qudits[0].replace(t1_us={(2, 0): 0.1}, t2_star_us={})
   direct_qs = read_qs.replace(qudits={0: direct})
   result = pulse.simulate(
       active_reset.lower(direct_qs.qudits[0]),
       initial_state=[0.0, 0.0, 1.0],
       levels=3,
       shots_count=2000,
       seed=11,
       readout="model_with_decay",
       iq=True,
   )
   directly_relaxed = result.postselect(lambda branch: branch.levels[0] == 0)
   assert directly_relaxed.acceptance > 0.98
   assert len(directly_relaxed.iq_trace(0)[0]) == 1000

.. rust-code:: user_guide/simulation.rs
   :region: transition_iq

Receiver loss attenuates the signal before it reaches the first amplifier.
The stages are listed in signal order, with each stage's power gain and
input-referred noise temperature. The integrated point and trace are in the
chain's output units. The resonator frequency sets the conversion from
noise temperature to photons.

.. code-block:: python
   :class: fragment

   from cudaq_pulse.quantum_systems import Amplifier

   amplified_readout = resonator.replace(
       frequency_hz=6.7e9,
       loss_db=1.0,
       amplifiers=[
           Amplifier(gain_db=20.0, noise_temperature_k=0.3),
           Amplifier(gain_db=40.0, noise_temperature_k=3.0),
       ],
   )
   qubit = read_qs.physical_qudits[0].replace(readout=amplified_readout)
   amp_qs = read_qs.replace(qudits={0: qubit})
   amplified = pulse.simulate(
       active_reset.lower(amp_qs.qudits[0]), shots_count=2000, seed=11, iq=True
   )
   point = amplified.iq[0, 0]
   trace = amplified.iq_trace(0)[0]
   integrated_i = trace.real.sum(dtype="float64") / math.sqrt(len(trace) * amp_qs.clock_ghz)
   assert math.isclose(integrated_i, point.real, abs_tol=0.001)

.. rust-code:: user_guide/simulation.rs
   :region: amplified_iq

What is not modeled
-------------------

- **The calibrated CZ sends no pulse.** On the built-in ``transmon_surface17``
  system a CZ holds its duration in a schedule and no pulse performs it: a
  kernel waits for that time on both qudits. So a schedule has the right
  length, and a simulation of it has no entangling gate from a CZ. A
  kernel can drive a flux pulse itself on a coupling line
  (``get_coupling_line``), which the CPU backend simulates. The
  couplings between qudits are simulated, always on, at the strengths the
  system states.
- A readout is simulated as a measurement at the end of its pulse. It
  reports the measured level unless ``readout="model"`` sends the outcome
  through the qudit's confusion matrix.
- The qudits a program gets no line on are left out, with their couplings,
  as classical spectators in their ground state.
- The counter-rotating terms of drives and couplings are dropped.
- With two levels a qudit's anharmonicity is calibration metadata only.
- Emulation runs timing and classical calls without physics.

The simulation lowering fails explicitly for systems with no simulation
model, and names the statement of a program that takes an expectation, which
``pulse.simulate()`` simulates on a path of its own. Built-in waveforms, ``custom`` and
``custom_samples`` waveforms and their arithmetic (``wf_add``, ``wf_sub``,
``wf_mul``, ``wf_scale``, ``wf_neg``) simulate on both backends, also with
float kernel arguments in them, affine or not. "Unsupported Execution
Features" in
:doc:`../user_guide/gpu_execution` has the whole list, and "Calibrated
gates" in :doc:`../targets/transmons/transmon_surface17` says what the built-in
system's simulation includes.

How large and how long
----------------------

No simulation timing or size limit is published yet. What the documentation
states about size:

- The simulated space holds only the qudits the program uses, with three
  levels each for a transmon by default: a pair of the 17-qudit
  ``transmon_surface17`` system is a 3 x 3 problem, not a 3^14 one.
- By default a simulation follows every outcome of every measurement.
  ``branches="sampled"`` follows only the outcomes the shots draw, at most
  ``shots_count`` branches, so a program that measures many times inside one
  shot does not cost time exponential in its measurements.
- On a GPU, the callback runtime holds 1024 time-dependent coefficients per
  evolution, and the GPU test suite covers an eight-qubit ladder register;
  see "Unsupported Execution Features" in
  :doc:`../user_guide/gpu_execution`.

To measure simulation time on your machine,
``benchmarks/classical/classical_calls.py`` times the simulation of an
active reset with and without a decoder call, among its other parts:

.. code-block:: bash

   python benchmarks/classical/classical_calls.py

The number below is a statistic of a simulated experiment, not a timing.

Adaptive T1 Estimation
~~~~~~~~~~~~~~~~~~~~~~

``benchmarks/classical/adaptive_t1_estimates.py`` runs the adaptive T1
tracker of ``examples/21_calibration_protocol.py`` (after Berritta et al.,
arXiv:2506.09576) 400 times in simulation, on a model qubit with a T1 of
160 us, assignment errors of 0.11 and 0.14 and the paper's prior, for 50
adaptive shots each, and writes every run's estimate.
``benchmarks/classical/adaptive_t1_estimates.json`` is its output for seed 1:

.. code-block:: bash

   python benchmarks/classical/adaptive_t1_estimates.py --trajectories 400 --seed 1 \
       --output benchmarks/classical/adaptive_t1_estimates.json
   python benchmarks/classical/adaptive_t1_estimates.py \
       --check benchmarks/classical/adaptive_t1_estimates.json

The median estimate is 155 us (bootstrap 95% interval 151 to 160 us), and
68% of runs fall between 123 and 195 us. The paper reports 159 us with a
68% interval of 131 to 202 us on its processor. The file holds no timings,
so the same seed and number of runs write the same estimates; ``--check``
regenerates them and compares (one run takes about a minute on the host
that :doc:`../performance` describes).

.. _simulation-first:

Simulate a kernel
-----------------

The kernel here is the kernel of :doc:`../getting_started`: one drive
pulse on a qubit of the built-in quantum system, then a readout.

.. lang-only:: rust

   The :download:`complete Rust example <../rust/user_guide/simulation.rs>`
   uses the :download:`transmon target <../rust/targets/transmon_surface17.json>`.
   Put the target in ``../targets/`` relative to the Rust source.

.. code-block:: python

   import cudaq_pulse as pulse


   @pulse.kernel
   def rabi(qudit, amplitude: float):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       flip = gaussian(
           duration=32 * pulse.ns,
           amplitude=amplitude,
           sigma=8 * pulse.ns,
       )

       drive(drive_line, flip)
       # Start the readout after the drive pulse ends.
       sync(drive_line, readout_line)
       return readout(readout_line, square(300 * pulse.ns, 0.05))


   system = pulse.quantum_system("transmon_surface17")
   qubit = system.qudits[0]

.. rust-code:: user_guide/simulation.rs
   :region: rabi

A call of the kernel compiles it and simulates one shot on the CPU, no GPU
needed:

.. code-block:: python

   outcome = rabi(qubit, 0.16)
   print(outcome)   # the readout's outcome, 0 or 1

.. rust-code:: user_guide/simulation.rs
   :region: one_shot

A call returns what the kernel returns, here the outcome of its readout.

.. lang-only:: rust

   Call ``simulate`` with one shot after lowering the program. Read the
   result from the first shot's first measurement column. The Rust shot
   sampler has its own seeded sequence.

For populations, many shots or other options, ``pulse.simulate`` takes the
kernel and the same arguments and returns the result:

.. code-block:: python

   result = pulse.simulate(rabi, qubit, 0.16)
   print(f"P(1) = {result.level_population(1):.3f}")

   shots = pulse.simulate(rabi, qubit, 0.16, shots_count=1000, seed=7)
   print(int((shots.records == 1).sum()), "of 1000 shots read 1")

.. rust-code:: user_guide/simulation.rs
   :region: ensemble_and_shots

.. code-block:: text
   :class: output

   P(1) = 0.963
   956 of 1000 shots read 1

.. rust-output::

   P(1) = 0.963
   966 of 1000 shots read 1

:doc:`../tutorials/first_pulse_program` goes on from here: a sweep of the
amplitude, shots, and the schedule drawn.

.. _simulation-sweeps:

Sweeps
------

An experiment repeats a program over a range of values. Give
``pulse.simulate`` an array where the kernel takes a ``float``, and it
simulates the program once per value: a sweep. The program compiles once,
each member binds its own value, and the result reads every member at
once:

.. code-block:: python

   import numpy as np

   amplitudes = np.linspace(0, 0.4, 41)
   sweep = pulse.simulate(rabi, qubit, amplitudes)
   print(sweep)
   print(sweep.level_population(1)[::8].round(3))
   print(sweep[16])

.. rust-code:: user_guide/simulation.rs
   :region: amplitude_sweep

.. code-block:: text
   :class: output

   <SweepResult of 41 members, shape (41,), qudits (0,), dims (3,)>
   [0.021 0.475 0.963 0.552 0.029 0.375]
   <SimulationResult qudits (0,), dims (3,), 1 measurement, 3 branches, no records, 0.0 to 332.0 ns>

.. rust-output::

   41 members, shape [41]
   0.021 0.475 0.963 0.552 0.029 0.375
   carriers [0], levels [3], 1 measurement, 3 branches, 0 to 332 ns

What sweeps, and what stays fixed:

- An argument sweeps when the kernel's parameter is annotated ``float``
  and the argument is an array of one or more dimensions, or a list or a
  tuple of numbers: a Python list given for a ``float`` parameter is a
  sweep. A NumPy scalar or an array of no dimensions is one value. A
  bool, ``None`` and a masked array are refused, as a bool is for a
  ``float`` argument.
- Every other argument is the same for every member: qudits, ints, other
  scalars, and anything given to a parameter not annotated ``float`` or
  ``list[float]``. The kernel is specialized on such a value, as without a
  sweep, so an array given to an unannotated parameter is one value (a
  waveform's samples, say), not a sweep: annotate the parameter ``float``
  to sweep it. An array, list or tuple given for an ``int`` parameter is
  refused with ``InvalidTypeError`` naming the parameter, before anything
  is traced: sweep a ``float`` parameter in nanoseconds instead, or call
  ``simulate`` once per value.
- To sweep a wait or a duration, take it as a ``float`` in nanoseconds
  and multiply in the kernel: ``wait(line, wait_ns * pulse.ns)`` with
  ``np.array([0.0, 2000.0, 5000.0])`` for ``wait_ns``. A list or an array
  of times sweeps such a parameter too, each member taking its time in
  nanoseconds: ``[1 * pulse.us, 2 * pulse.us]`` is the sweep of 1000.0
  and 2000.0. A single time given for a ``float`` parameter is refused,
  as without a sweep.
- A ``list[float]`` parameter takes a list, a tuple or a 1-D array as one
  value. To sweep it, give an array of two or more dimensions: its last
  axis is each member's list, and its leading axes are the sweep's. A list
  of lists is refused, with the error naming the parameter: give
  ``np.array`` of it.
- A module with run-time float parameters (``lowered.generic``) sweeps the
  same way: ``pulse.simulate(lowered.generic, amplitudes)``.
- Type checkers see the same from the argument types: ``pulse.simulate``
  is overloaded on the kernel's parameters, so a call whose arguments
  have their parameters' types is a ``SimulationResult``, and one that
  gives an array, or a list or tuple of numbers, for a parameter of
  another type is a ``SweepResult``. A type does not say how many
  dimensions an array has, so two calls type as a ``SweepResult`` and
  return a ``SimulationResult``: an array of no dimensions for a
  ``float``, and a tuple or a 1-D array for a ``list[float]``. Give a
  ``float`` (``float(x)``) or a list there, and the two agree.

Several swept arguments broadcast together as NumPy broadcasts the
arguments of a ufunc: arrays of one shape pair up member for member, and
``np.meshgrid`` (or ``a[:, None]`` against ``b``) makes a grid. The sweep's
shape is the shape they broadcast to, and every reader keeps it. A Rabi
chevron sweeps the amplitude against the detuning of the drive's tone:

.. code-block:: python

   @pulse.kernel
   def chevron(qudit, amplitude: float, detuning_hz: float):
       drive_line = get_drive_line(qudit)
       shift_frequency(drive_line.tone, detuning_hz)
       drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))


   grid_amplitudes, grid_detunings = np.meshgrid(
       np.linspace(0, 0.32, 5), np.linspace(-20e6, 20e6, 3), indexing="ij"
   )
   grid = pulse.simulate(chevron, qubit, grid_amplitudes, grid_detunings)
   print(grid.shape)
   print(grid.level_population(1).round(2))

.. rust-code:: user_guide/simulation.rs
   :region: chevron

.. code-block:: text
   :class: output

   (5, 3)
   [[0.02 0.02 0.02]
    [0.21 0.48 0.22]
    [0.34 0.97 0.43]
    [0.09 0.56 0.23]
    [0.08 0.03 0.02]]

.. rust-output::

   [5, 3]
   0.02 0.02 0.02
   0.21 0.48 0.22
   0.34 0.97 0.43
   0.09 0.56 0.23
   0.08 0.03 0.02

A row is an amplitude and a column a detuning: on resonance (the middle
column) the amplitude of 0.16 is a π pulse, while 20 MHz away the same
pulse moves less than half of the population.

An array of lists sweeps a ``list[float]`` parameter, a row per member:

.. lang-only:: rust

   Declare one scalar parameter for each pulse. Supply both amplitudes in
   each row passed to ``simulate_sweep``.

.. code-block:: python

   @pulse.kernel
   def pulse_pair(qudit, amplitudes: list[float]):
       drive_line = get_drive_line(qudit)
       for amplitude in amplitudes:
           drive(drive_line, gaussian(32 * pulse.ns, amplitude, 8 * pulse.ns))


   pairs = np.array([[0.08, 0.08], [0.16, 0.0], [0.16, 0.16]])
   print(pulse.simulate(pulse_pair, qubit, pairs).level_population(1).round(3))

.. rust-code:: user_guide/simulation.rs
   :region: pairs

.. code-block:: text
   :class: output

   [0.975 0.972 0.029]

.. rust-output::

   0.975 0.972 0.029

Two half pulses make one π pulse, and two π pulses a full turn.

Shapes that do not broadcast raise ``InvalidValueError`` naming each swept
parameter and its shape; an empty sweep, and values that are not real
numbers, raise too.

Reading a sweep. ``pulse.simulate`` returns a ``SweepResult``, whose
``shape`` is the sweep's:

- ``level_population(level, qudit)``, ``gate_error(gate)`` and
  ``leakage()`` give an array of the sweep's shape;
  ``level_populations(qudit)`` and ``density_matrix`` add their own axes
  after it; ``pauli_error(gate)`` gives a dict of such arrays by label.
- ``sweep[i]`` (``sweep[i, j]`` on a grid) is member ``i``'s
  ``SimulationResult``, the one ``pulse.simulate`` gives for its values
  alone; a slice is a sweep of the members it takes, and iterating goes
  along the first axis.
- Every other reader of ``SimulationResult`` read on a sweep gives the
  members' values over its shape: ``records`` with shots is an array of
  the sweep's shape then each member's records, and ``postselect(keep)``
  is the sweep of the members' post-selected results. Each member draws
  its shots from the ``seed`` as its simulation alone does.
- Type checkers see these readers as arrays, and a misspelled one as an
  error. A type does not say how many dimensions a sweep has, so
  ``sweep[i]`` is typed as it reads a sweep of one dimension, a
  ``SimulationResult`` (on a grid it is a row, a ``SweepResult``); a
  slice, a list or an array is a ``SweepResult``, and a tuple
  (``sweep[i, j]``) or a member of ``for member in sweep`` is either.
  ``returned``, ``errors`` and ``counts`` follow the kernel's ``return``:
  an array, or a dict of arrays for a kernel that returns a dict.

What runs together. On the CPU backend the members' states are stacked and
evolve as one: each step of the integrator acts on every member at once,
each with its own coefficients, stretches where no pulse is driven take one
propagator for all of them, and members whose coefficients are equal share
their work. The members go together up to the program's first measurement
and then each goes on alone from its own state there, so it branches and
draws its shots as its own simulation does. Each member's result is its
simulation alone, to rounding.

When the program takes expectations only at its end, the simulator can
evaluate each operator on the stack of final states. The scheduled time
matters. For example, a drive on a second qudit can outlast the drive on
the first. An expectation on the first qudit can then come before the end
even when it is the last statement in the kernel. The members run separately
if any expectation comes early, if the program also measures or if the
call specifies ``t_end``.

A sweep of a wait (a T1, Ramsey or echo experiment) goes together as well,
though each member's program then has a length of its own. Up to the first
wait the members are in one state, which evolves once. Each wait takes one
propagator per length, and the pulses after it step together again, at
whatever time each member plays them. A register of at most 4 levels keeps
the propagators of its pulses from call to call, and there a sweep of waits
alone uses those. Members whose pulses differ in length do not share a
step, so a sweep of a pulse's length gains less.

On a Linux x86-64 CI runner, a sweep of the kernel above took about a
third of the time of a loop of ``pulse.simulate`` calls over 41
amplitudes, and about a sixth of it over 401; 20 members of a Rabi pulse
on two or three transmons with ``dt_ns=0.05`` took between a third and
a half of the loop's time at dimensions 4 to 9, and 0.6 of it on three
qutrits, dimension 27 (``benchmarks/simulation/sweep_batching.py
--registers``). On another Linux x86-64 machine, a Ramsey sweep of 20 to
40 waits on two transmons with ``dt_ns=0.05`` took between a fifth and a
third of the loop's time (``--registers 2q-wait``). The ratio depends on
the machine: on a macOS CI runner the registers past 4 levels took about
as long as the loop.

The members are simulated one by one, with the same
results, where a simulation already runs its own way: the GPU backend
(cuDensityMat evolves a batch of states under one operator, and the members'
coefficients differ), a program that calls classical functions, a readout
model, a program that holds a coupling line, a model
simulated by trajectories, members whose programs hold different qudits,
and a register of more than 4 levels simulated without ``dt_ns``, whose
steps adapt to each member's own state (with ``dt_ns`` such members run
together, as above).

How simulation lowers a program
-------------------------------

``pulse.simulate(kernel, *args)`` compiles a
call and evolves it with the NumPy reference, and
``pulse.simulate(kernel, *args, backend="gpu")`` on the GPU, through the native
Pulse -> QOp -> CuDensityMat -> LLVM lowering (``scheduled.mlir("llvm")``).
A program compiled already is simulated the same way without compiling
it again: ``pulse.simulate(program, *values)`` binds the values of its
run-time float parameters as ``program.bind(values)`` does.

GPU simulation via NVIDIA cuDensityMat is a preview capability; see
:doc:`../user_guide/gpu_execution`. The next section shows each level of
the lowering, and :doc:`../architecture/simulation_dialects` lists the
operations of its two dialects.

The simulation lowering, level by level
---------------------------------------

For GPU simulation, three dialect conversion passes lower the IR:

1. **Pulse -> QOp**: Converts pulse operations to quantum operator
   algebra (Hamiltonians, Lindbladians)
2. **QOp -> CuDensityMat**: Maps operators to cuDensityMat API calls
3. **CuDensityMat -> LLVM**: Final lowering to LLVM IR with runtime
   library calls

``mlir(level)`` on a scheduled kernel gives the program's text at the Pulse
level or at any of the three levels below it. This block lowers a kernel
that drives one qubit and prints each level (a program that measures is
lowered along a measurement-outcome path instead, as the next paragraph
says, and ``mlir`` of a level below Pulse raises for it):

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def two_pulses(qubit, amplitude: float, duration, sigma):
       drive_line = get_drive_line(qubit)
       drive(drive_line, gaussian(duration, amplitude, sigma))
       wait(drive_line, duration)
       drive(drive_line, gaussian(duration, amplitude, sigma))

   qs = pulse.quantum_system("transmon_surface17")
   scheduled = two_pulses.lower(qs.qudits[0], 0.16, 32 * pulse.ns, 8 * pulse.ns)
   print(scheduled.mlir("pulse"))  # the scheduled Pulse dialect
   print(scheduled.mlir("qop"))    # quantum operators: the Hamiltonian and dissipators
   print(scheduled.mlir("cudm"))   # cuDensityMat operators and evolution
   print(scheduled.mlir("llvm"))   # the LLVM dialect, ready to compile

.. rust-code:: user_guide/simulation.rs
   :region: lowering

The simulation lowering supports transmon models with any number of levels in
a rotating frame. A program that measures is lowered one interval at a time
along a measurement-outcome path, and the intervals are joined by projecting
the state. Systems without a simulation model (a quantum system whose ``model`` is
``None`` or has no simulator) and unspecialized waveforms are rejected
instead of silently approximated. See "What is modeled" on this page for the
complete model and "Unsupported Execution Features" in
:doc:`../user_guide/gpu_execution` for the limitations.

:example:`transmon/transmon_surface17_full_pipeline.py`
prints each stage of the lowering: the Pulse MLIR, the QOp form and the LLVM
IR.

.. _simulation-install:

Install for GPU simulation
--------------------------

``pip install cudaq-pulse`` installs the compiler and CPU simulation (Linux
and macOS), as :doc:`../getting_started` shows. For GPU simulation on
Linux, also install one CUDA extra, never both:

.. code-block:: bash

   # CUDA 12 libraries: NVIDIA driver 525.60.13 or newer
   pip install "cudaq-pulse[cu12]"

   # CUDA 13 libraries instead: NVIDIA driver 580 or newer
   # pip install "cudaq-pulse[cu13]"

``[gpu]`` is an alias for ``[cu12]``. Each CUDA extra installs cuDensityMat
and the CUDA runtime libraries it needs from PyPI; the two extras write the
same files, so install only one of them per environment.

.. list-table:: Supported platforms
   :header-rows: 1

   * - Platform
     - Python
     - Capabilities
   * - Linux x86_64 and aarch64, glibc 2.28 or newer
     - 3.12+
     - Compiler and CPU simulation; GPU simulation with ``[cu12]`` or
       ``[cu13]``
   * - macOS 11 or newer, arm64
     - 3.12+
     - Compiler and CPU simulation

GPU simulation additionally requires an NVIDIA GPU with compute capability 7.0
or newer and a Linux driver of at least 525.60.13 for ``[cu12]`` or 580 for
``[cu13]``. The driver is the only system requirement: no CUDA toolkit or
cuQuantum SDK installation is needed. See :doc:`../user_guide/gpu_execution`.

Every installation can trace, compile, transform, inspect and simulate
kernels, the last with the NumPy reference, and has the
``cudaq-pulse-opt`` MLIR driver on ``PATH``. Only GPU simulation needs the GPU, and it
never degrades silently; see :ref:`gpu-errors`. If something does not
work, run ``python -m cudaq_pulse.doctor`` first. Without a CUDA extra it
ends with ``Result: OK, compilation and CPU simulation work; GPU simulation
is not set up.`` and names the extra and driver that enable GPU simulation.

Two of the doctor's options are about GPU simulation; the others are in
:doc:`../getting_started`:

.. list-table:: Doctor options for GPU simulation
   :header-rows: 1

   * - Option
     - What it does
     - See
   * - ``--allow-no-gpu``
     - Succeed when compilation and CPU simulation work, even if GPU
       simulation is set up but unavailable because the build has no GPU
       runtime or no usable device or driver exists.
     - :doc:`../user_guide/gpu_execution`
   * - ``--expect-no-device``
     - Succeed only if every GPU library loads and the sole problem is
       that no usable GPU device exists.
     - :doc:`../user_guide/gpu_execution`

Run the GPU tests
-----------------

``pytest tests`` on a GPU installation also runs the GPU suite (see "Running
the Tests" in :doc:`../getting_started`). The GPU tests exercise
single-qubit drive evolution, T1 decay, two-qubit XX
coupling, integrator parity, and the public compile/JIT path. Selecting them
on an installation that cannot run them stops pytest immediately and reports
which of the three GPU errors applies, rather than skipping them. They are
research regression tests, not a production numerical-accuracy
qualification.

Where to go next
----------------

- :doc:`../tutorials/first_pulse_program` simulates one qubit on a CPU, and
  the tutorials after it use simulation to check what their programs do.
- :doc:`../targets/transmons/tutorials/gpu_simulation` runs the same call on a GPU, and
  :doc:`../user_guide/gpu_execution` states what GPU simulation supports.
- "Simulation" and "Emulation" in :doc:`../user_guide/classical_calls`
  cover programs that call classical functions.
- :doc:`../api/simulation` is the reference of ``pulse.simulate`` and its
  result.
- :doc:`../status` says what of simulation and emulation runs today.
