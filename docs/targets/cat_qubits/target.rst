..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Cat-Qubit Target
====================

.. meta::
   :description: The cat-qubit target: how two-photon exchange stabilizes a cat, its gates and errors, the lines a kernel drives, and what runs today in CUDA-Q Pulse.

A *cat qubit* stores one qubit in two coherent states of a microwave
resonator, held in place by an engineered loss of photon pairs. It is the
second physics target CUDA-Q Pulse is built to simulate, beside
:doc:`../transmons/target`. This page describes the device, how
it is stabilized, its gates and its errors, the lines a kernel drives, and
how each part maps onto the library. The target is in development. A
program on it compiles, is scheduled and is checked against a control
system today, as a program on any target is; the table below says what
else runs today, and every section says which of its parts are planned.

.. include:: target.inc

.. include:: status.inc

The physics on this page is the standard model of a dissipatively
stabilized cat qubit, written in the library's terms. Its examples use
illustrative values; :doc:`cat_chain` ships a system of values of the
order the public literature reports, and a device's values are to be taken
from its publication.

What it is
----------

.. themed-figure:: figures/cat_device.svg
   :alt: The device as four boxes and the lines into them. The storage, a linear mode of many levels, holds the cat. It is joined to the buffer, a lossy linear mode, through the nonlinear element, drawn as a coupling between them that converts two storage photons into one buffer photon. A transmon ancilla is joined to the storage by a dispersive shift, a residual ZZ. Lines into the device: the storage's drive line, the buffer's drive line, the ancilla's drive and readout lines, and the pump, a coupling line into the nonlinear element.
   :width: 100%

   The device and its lines.

One cat qubit is two qudits of the quantum system and the coupling between
them, read by a third qudit:

- the **storage**, a linear resonator with a long photon lifetime. It holds
  the cat. It is a qudit that gives no ``anharmonicity_hz``, simulated with
  many levels (a few tens);
- the **buffer**, a second linear resonator, strongly coupled to its
  environment, so that it loses photons fast. It is driven, and it carries
  the stabilization;
- the **nonlinear element** between them, a Josephson circuit pumped at
  twice the storage frequency less the buffer frequency, which turns two
  storage photons into one buffer photon and back. In the library it is a
  coupling between the storage and the buffer whose process is given as an
  operator: ``Coupling((s, b), g2_hz, operator=lambda a, b: a @ a
  @ b.conj().T)``, a callable of the two modes' lowering operators that
  the simulator calls at whatever levels it holds;
- the **ancilla**, a transmon whose frequency moves by chi for each photon
  in the storage (a dispersive shift, ``ResidualZZ``). It reads the cat.

On these pages chi is the whole shift per photon,
``chi = E11 - E10 - E01 + E00``: the ancilla's frequency moves by chi for
each photon in the storage, and the storage's by chi while the ancilla is
excited. It is the number a ``ResidualZZ`` entry takes, as ``chi / 2 pi``
in hertz (its ``rate_hz``). Part of the literature calls half of it chi.

A cat qubit is therefore not one qudit. A kernel names both qudits that
hold it, the storage and its buffer, as in ``rz(s, b, theta)``; a gate on
two cats names four.

The two code states
-------------------

.. themed-figure:: figures/cat_phase_space.svg
   :alt: Two panels. Left: the phase space of the storage, its two quadratures as axes. The two coherent states of amplitude plus and minus alpha, with alpha squared equal to 4, are discs on the horizontal axis at plus and minus 2, labelled the code states 0 and 1. A bit flip carries one disc across the origin to the other; a lost photon changes the parity, a phase flip. Right: the photon-number distributions of the even cat and the odd cat of 4 photons, as bars from 0 to 12 photons: the even cat has weight only at even photon numbers, the odd cat only at odd ones, both centered near 4.
   :width: 100%

   Left: the two coherent states. Right: the photon numbers of the even
   and the odd cat (computed in numpy).

The storage's two code states are the coherent states of amplitude
``+alpha`` and ``-alpha``, with ``alpha^2`` photons on average:
``|0> = |+alpha>`` and ``|1> = |-alpha>``. Their sum and difference are the
even and odd *cats*, ``|+>`` and ``|->``: the even cat holds only even
photon numbers, the odd cat only odd ones. So the qubit's ``X`` is the
photon-number parity of the storage, and its ``Z`` tells the two coherent
states apart. (Half of the literature uses the other labels; the physics
does not depend on it, the words bit flip and phase flip do.)

The storage's truncation must hold the coherent states with room to
spare: a coherent state of ``alpha^2`` photons has a spread of ``alpha``
photons, and a displacement or a gate briefly holds more. A storage of a
few photons needs a few tens of levels.

How the cat is held: two-photon stabilization
---------------------------------------------

.. themed-figure:: figures/cat_stabilization.svg
   :alt: A level diagram of the storage and the buffer. Left column: the states with the buffer empty, storage photon numbers 0 to 6 from the bottom. Right column: the states with one buffer photon, each level with the state of two more storage photons and an empty buffer, which the nonlinear element joins to it at the rate g2. Losing a pair, drawn at the top from 6 storage photons: g2 turns two of them into a buffer photon, and the buffer loses it at the rate kappa_b, leaving 4 storage photons: the storage loses pairs at kappa_2 equal to 4 g2 squared over kappa_b. Gaining a pair, drawn at the bottom from the empty storage: the buffer's drive eps_d puts a photon into the buffer, and g2 turns it into a storage pair, leaving 2. The two balance at alpha squared photons.
   :width: 100%

   The stabilization as a level diagram: pairs of storage photons leave
   through the buffer, and the buffer's drive puts them back.

The nonlinear element and the buffer's drive give, in the rotating
references of both modes,

.. code-block:: text

   H = g2 (a^2 - alpha^2) b^dagger + h.c.,     alpha^2 = - eps_d / g2,     buffer loss kappa_b D[b]

with ``a`` the storage's lowering operator, ``b`` the buffer's, ``g2`` the
nonlinear element's rate (set by the pump), ``eps_d`` the buffer's drive
and ``D[L] rho = L rho L^dagger - {L^dagger L, rho} / 2``. Any state with
``(a^2 - alpha^2) |psi> = 0`` leaves the buffer empty and does not change:
the two coherent states and all their superpositions. That two-dimensional
space is the cat qubit, and the buffer's loss pulls every other state back
into it.

When the buffer is fast, ``g2 alpha`` much less than ``kappa_b``, it
follows the storage and can be left out: the storage alone then has the
two-photon loss ``kappa_2 D[a^2 - alpha^2]``, with
``kappa_2 = 4 g2^2 / kappa_b``. The library simulates the storage and the
buffer both, as qudits, and its tests check that limit in numpy beside it.

The same two coherent states are also held by a Kerr nonlinearity and a
two-photon drive (a *Kerr cat*), by an energy gap rather than by loss. The
storage's ``anharmonicity_hz`` is that Kerr term. The two-photon drive, a
squeezing drive on the storage itself, is planned with the pump: once it is
built, a Kerr cat is a choice of values of the same target, not another
target.

Errors: bit flips suppressed, phase flips not
---------------------------------------------

.. themed-figure:: figures/cat_error_rates.svg
   :alt: The two flip rates of a cat qubit against its mean photon number, alpha squared from 1 to 5, on a logarithmic axis in units of kappa_2, for a storage with single-photon loss kappa_1 equal to 0.01 kappa_2. The phase-flip rate rises in proportion to the photon number, close to kappa_1 alpha squared, from 0.010 to 0.050. The bit-flip rate falls from 1.9 times 10 to the minus 4 to 2.7 times 10 to the minus 9, by a factor of 9 to 24 per added photon.
   :width: 100%

   The two flip rates of the storage alone with two-photon loss and
   single-photon loss, from its Lindblad operator's slowest rates: computed
   in numpy from the model with the buffer eliminated, not by the library.
   It is to be drawn again from ``pulse.simulate`` once the library
   simulates the stabilization.

What makes cat qubits interesting is the *bias* of their errors. A rate on
this page is a flip rate: how often the qubit flips. A measured value, the
parity ``<X>`` or ``<Z>``, decays at twice the flip rate, since each flip
moves it from its value to minus its value.

- **Phase flips grow linearly with the photon number.** A lost photon
  changes the parity: it turns the even cat into the odd cat. Under
  single-photon loss at ``kappa_1`` (the storage's ``t1_us``) the phase
  flips at ``kappa_1 alpha^2``, and the parity decays at
  ``2 kappa_1 alpha^2``.
- **Bit flips are suppressed exponentially in the photon number.** The two
  coherent states overlap as ``e^(-2 alpha^2)``, and noise must carry the
  state across the origin against the stabilization. The rate falls by a
  large factor for each added photon, as the figure shows; how fast
  exactly depends on the noise, so the target's tests will compare the
  rate with a computed reference, not with a formula.
- **Dephasing** of the storage keeps the parity, so it causes no phase flip
  by itself; it adds to the bit flips, which the stabilization suppresses.
- **Leaving the code space.** After a gate the state has weight outside the
  two coherent states, which the stabilization brings back, with a phase
  flip at some rate. A pulse-level simulation holds that weight exactly.

A repetition code of cat qubits therefore corrects only phase flips, which
is why cats are a route to error correction with fewer qudits.

The gates, and how each is driven
---------------------------------

.. themed-figure:: figures/cat_gates.svg
   :alt: The gates of one cat qubit as pulses on five lines, from top to bottom: the storage's drive line, the buffer's drive line, the pump's coupling line, the ancilla's drive line and the ancilla's readout line. Four slots from left to right, with the buffer's drive and the pump on throughout. Hold: nothing else. Z of theta: a square pulse on the storage's drive line rotates the qubit by theta. X: a phase change of the storage tone by pi, of no length, marked on the storage line. Measure X: a quarter turn on the ancilla, a wait of pi over chi while the storage's photon number shifts the ancilla, a quarter turn and a readout of the ancilla.
   :width: 100%

   The gates of one cat qubit as pulses on its lines.

.. list-table:: The gate set
   :header-rows: 1
   :widths: 18 50 32

   * - Gate
     - How it is driven
     - Today
   * - Hold
     - The pump and the buffer's drive on: the stabilization. Each gate
       holds the cat for its own length; idle replacement
       (``compiled.replace_idle``) fills the stretches between gates.
     - Built: the hold of :doc:`cat_chain` takes the storage to
       ``|alpha|^2 = eps_d / g2`` (:example:`cat/stabilized_cat.py`); the
       fill is planned.
   * - ``Z(theta)``
     - A resonant drive on the stabilized storage for a time ``T``: in the
       code space it is a rotation by ``theta = 4 eps alpha T`` for a drive
       of strength ``eps``. Its error falls as ``1 / T`` against the
       stabilization, and single-photon loss adds a phase flip with
       probability ``kappa_1 alpha^2 T``.
     - The drive and the stabilization are built; the gate's own tests
       are planned.
   * - ``X``
     - A phase change of the storage tone by pi: every later pulse sees
       ``|alpha>`` as ``|-alpha>``. The stabilization, at twice the
       frequency, turns by 2 pi and is unchanged. It takes no time.
     - The phase change is built (below). The pump's tone follows it, so a
       held cat stays held.
   * - Prepare ``|+>``
     - Switch the stabilization on with the storage empty: the two-photon
       process keeps the parity and makes the even cat.
     - Built (:doc:`cat_chain`, "Hold a cat").
   * - Prepare ``|0>``
     - Displace the empty storage by ``alpha`` faster than the
       stabilization acts.
     - The displacement is built (:example:`cat/storage_mode_displacement.py`).
   * - Measure ``X``
     - The parity through the ancilla: a quarter turn, a wait of
       ``pi / chi``, a quarter turn and a readout of the ancilla.
     - Built (below and :example:`cat/photon_number_parity.py`).
   * - Measure ``Z``
     - Stop the stabilization, displace by ``alpha`` so that ``|-alpha>``
       becomes the empty storage, and ask the ancilla whether the storage
       is empty.
     - Planned.
   * - ``CNOT``
     - Bias-preserving: the target's cat turns by pi in phase space over a
       time ``T`` only when the control is ``|1>``, so a phase flip stays
       a phase flip. Two parts, both needed: a second pump that exchanges
       control photons with the target's buffer, its phase ramped once
       around in ``T``, and a term ``(a_c + a_c^dagger) a_t^dagger a_t``.
     - Planned.

``H``, ``S`` and ``T`` would turn a phase flip into a bit flip on a
stabilized cat; a code of cat qubits makes them at the level of the code.

The ancilla has the errors of a transmon (:doc:`../transmons/target`), and
two of its own: while it is excited the storage's frequency moves by chi,
which turns the cat, and the kernel undoes the turn with a phase change of the storage tone; and a decay of the
ancilla during the wait leaves the cat partly turned, a bit flip. Both are
simulated, since the ancilla is a qudit of the system.

The lines a kernel takes
------------------------

A kernel reaches the device through the lines of
:doc:`../../user_guide/quantum_systems`:

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - Line
     - What a pulse on it does
     - Today
   * - ``get_drive_line(s)``, the storage's drive line
     - Displaces the storage; its tone's phase is the cat's ``X``
     - Built
   * - ``get_drive_line(b)``, the buffer's drive line
     - Sets the cat's size and phase, with the pump on
     - Built (as a drive of a linear mode)
   * - ``get_coupling_line(s, b)``, the pump
     - Sets ``g2`` through the coupling's control; its tone's phase turns
       the cat in phase space
     - Built (below)
   * - ``get_drive_line(q)`` and ``get_readout_line(q)`` of the ancilla
     - The parity measurement
     - Built

.. admonition:: Planned logical gates
   :class: note

   The pulse sequences for the planned logical gates:

   .. code-block:: python
      :class: fragment

      @pulse.kernel
      def rz(s, b, theta: float):
          ds, db, p = get_drive_line(s), get_drive_line(b), get_coupling_line(s, b)
          sync(ds, db, p)
          drive(p, square(T, pump_amplitude), tone=p.tone)   # hold the cat ...
          drive(db, square(T, buffer_amplitude))    # ... for the gate's length
          drive(ds, square(T, theta * z_amplitude_per_rad))

      @pulse.kernel
      def x(s, b):
          shift_phase(get_drive_line(s).tone, math.pi)

   .. rust-code:: targets/cat_qubits/target.rs
      :region: planned_gates

Built today
-----------

This code runs today, and simulates. It builds a storage mode and a transmon
ancilla with ``OscillatorModel``, gives the storage an even cat, an odd cat
and a coherent state in turn, and reads the parity through the ancilla:

.. lang-only:: rust

   The Rust examples share the parity helper with the standalone example.
   For the controller schedules they load the targets exported from Python.
   Automatic amplitude and voltage limit checks for these examples still
   require Python.

.. code-block:: python

   import math

   import cudaq_pulse as pulse
   import numpy as np
   from cudaq_pulse.quantum_systems import (
       MicrowaveDrive,
       OscillatorModel,
       PhysicalQudit,
       ResidualZZ,
   )

   system = pulse.quantum_system(
       name="storage-and-ancilla",
       qudits={
           0: PhysicalQudit(
               0, 4.0e9, 0.0, 0.0, label="storage",
               drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
           ),
           1: PhysicalQudit(
               1, 5.0e9, 0.0, 0.0, anharmonicity_hz=-200.0e6, label="ancilla",
               drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
           ),
       },
       residual_zz=[ResidualZZ((0, 1), 1.0e6)],
       model=OscillatorModel(levels={0: 20, 1: 2}),
   )
   storage, ancilla = system.qudit("storage"), system.qudit("ancilla")
   print(system.model)

.. rust-code:: targets/cat_qubits/target.rs
   :region: system

.. code-block:: text
   :class: output

   OscillatorModel(levels={0: 20, 1: 2})

.. rust-output::

   Oscillator, levels {0: 20, 1: 2}

The parity measurement: a quarter turn of the ancilla, a wait, a quarter
turn and a readout, about ``pi / chi`` in all, |c-parity-ns| for a shift
``chi / 2 pi`` of |c-chi| per photon:

.. code-block:: python

   @pulse.kernel
   def parity(mode, aux):
       s = get_drive_line(mode)
       d = get_drive_line(aux)
       r = get_readout_line(aux)
       quarter = square(20 * pulse.ns, (math.pi / 2) / 20)
       drive(d, quarter)
       wait(d, 480 * pulse.ns)
       drive(d, quarter)
       sync(d, r, s)
       return readout(r, square(200 * pulse.ns, 0.05))


   def coherent(beta, levels):
       amplitudes = np.zeros(levels, dtype=complex)
       amplitudes[0] = 1.0
       for n in range(1, levels):
           amplitudes[n] = amplitudes[n - 1] * beta / math.sqrt(n)
       return amplitudes / np.linalg.norm(amplitudes)


   plus, minus = coherent(1.5, 20), coherent(-1.5, 20)
   for name, state in [("even cat", plus + minus), ("odd cat", plus - minus), ("coherent", plus)]:
       state = state / np.linalg.norm(state)
       result = pulse.simulate(
           parity, storage, ancilla,
           initial_state=np.kron([1.0, 0.0], state), dt_ns=0.25,
       )
       reads_one = sum(b.probability for b in result.branches if b.levels[0] == 1)
       print(f"{name}: the ancilla reads 1 with probability {reads_one:.3f}")

.. rust-code:: targets/cat_qubits/target.rs
   :region: parity

.. code-block:: text
   :class: output

   even cat: the ancilla reads 1 with probability 0.998
   odd cat: the ancilla reads 1 with probability 0.002
   coherent: the ancilla reads 1 with probability 0.505

The even cat reads 1 and the odd cat 0, up to the time the shift acts
during the pulses; a coherent state, half even and half odd, reads 1 about
half the time. The schedule of the measurement:

.. themed-figure:: figures/cat_parity_schedule.svg
   :alt: The schedule of the parity measurement, 720 ns long, on the ancilla's two lines. The ancilla's drive line has two quarter turns of 20 ns, 480 ns apart; its readout line has the readout from 520 to 720 ns. The storage's line carries no pulse and is not drawn: the storage only shifts the ancilla.
   :width: 100%

   The parity measurement as the compiler schedules it.

``X`` is a phase change of the storage tone. Here a pulse displaces the
empty storage, and the same pulse again either doubles the displacement
or, after the tone has turned by pi, brings the storage back to empty:

.. code-block:: python

   @pulse.kernel
   def there_and_back(mode, turn: float):
       s = get_drive_line(mode)
       push = square(20 * pulse.ns, 0.15)
       drive(s, push)
       shift_phase(s.tone, turn)
       drive(s, push)


   number = np.diag(np.arange(40.0))
   turns = np.array([0.0, math.pi])  # an array sweeps turn: one call
   pushed = pulse.simulate(there_and_back, storage, turns, levels={0: 40})
   for turn, rho in zip(turns, pushed.density_matrix):
       photons = abs(np.real(np.trace(rho @ number)))
       print(f"turned by {turn:.3f}: {photons:.4f} photons")

.. rust-code:: targets/cat_qubits/target.rs
   :region: phase

.. code-block:: text
   :class: output

   turned by 0.000: 9.0000 photons
   turned by 3.142: 0.0000 photons

:doc:`tutorials/storage_mode` goes through the storage mode step by
step, and the examples under ``examples/cat/`` run each part.

A program for a controller
--------------------------

A program on the cat-qubit target goes to a controller as a program on any
target does: it is compiled for a control system, scheduled on the lines
of the controllers that declare them, and checked against their limits;
none of it needs a simulation. Here one cat qubit, the storage and its buffer
joined by the nonlinear element as an operator, and the ancilla that reads
it, are driven by one controller:

.. code-block:: python

   from cudaq_pulse.controller import ControllerLimitError
   from cudaq_pulse.quantum_systems import Coupling


   def two_photon(a, b):
       return a @ a @ b.conj().T


   def mode(index, frequency_hz, label, **more):
       return PhysicalQudit(
           index, frequency_hz, 0.0, 0.0, label=label,
           drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0), **more,
       )


   box = pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[2], max_amplitude=0.5)
   cat = pulse.quantum_system(
       name="one-cat",
       qudits={
           0: mode(0, 4.0e9, "storage"),
           1: mode(1, 6.0e9, "buffer"),
           2: mode(2, 5.0e9, "ancilla", anharmonicity_hz=-200.0e6),
       },
       couplings=[Coupling((0, 1), 2.0e6, operator=two_photon)],
       residual_zz=[ResidualZZ((0, 2), 1.0e6)],
       model=OscillatorModel(levels={0: 20, 1: 4, 2: 2}),
       control_system=pulse.ControlSystem(controllers=[box]),
   )
   c_storage, c_buffer, c_ancilla = (cat.qudit(n) for n in ("storage", "buffer", "ancilla"))
   print(cat.couplings[0])

.. rust-code:: targets/cat_qubits/target.rs
   :region: controller

.. code-block:: text
   :class: output

   Coupling(qudits=(0, 1), strength_hz=2000000.0, calibrations={}, operator=two_photon)

.. rust-output::

   3 carriers at 2 GHz

The kernel drives the buffer for the whole program, gives the cat an
``X`` as a phase change of the storage tone and measures ``X`` with the
parity kernel above, which it calls:

.. code-block:: python

   @pulse.kernel
   def flip_and_check(mode, buffer, aux):
       drive(get_drive_line(buffer), square(720 * pulse.ns, 0.1))
       shift_phase(get_drive_line(mode).tone, math.pi)
       return parity(mode, aux)


   program = pulse.compile(flip_and_check, quantum_system=cat).lower(
       c_storage, c_buffer, c_ancilla
   )
   for line in program.lines:
       print(line.index, line.role, line.qudits, "on controller", line.controller)
   for event in program.schedule:
       print(event.kind, "on line", event.line, event.start_cycles, event.duration_cycles)

.. rust-code:: targets/cat_qubits/target.rs
   :region: flip_and_check

.. code-block:: text
   :class: output

   0 drive (1,) on controller 0
   1 drive (0,) on controller 0
   2 drive (2,) on controller 0
   3 readout (2,) on controller 0
   drive on line 0 0 1440
   drive on line 2 0 40
   wait on line 2 40 960
   drive on line 2 1000 40
   readout on line 3 1040 400

.. rust-output::

   0 drive 1
   1 drive 0
   2 drive 2
   3 readout 2
   drive on line 0 0 1440
   drive on line 2 0 40
   wait on line 2 40 960
   drive on line 2 1000 40
   readout on line 3 1040 400

The lines are numbered in the order the kernel first takes them, and
times are in cycles of the controller's clock. The phase change takes no
time and holds no line: it turns every later pulse on the storage's line,
and no event of the schedule stands for it. A program past a limit of the
controller does not lower; the error names the line and the limit:

.. code-block:: python

   @pulse.kernel
   def too_strong(buffer):
       drive(get_drive_line(buffer), square(200 * pulse.ns, 0.8))


   try:
       pulse.compile(too_strong, quantum_system=cat).lower(c_buffer)
   except ControllerLimitError as error:
       print(error)

.. rust-code:: targets/cat_qubits/target.rs
   :region: amplitude_limit

.. code-block:: text
   :class: output

   the program does not fit the control system:
     line 0 (drive of qudit 1): the drive at 0 peaks at amplitude 0.8; the controller plays at most 0.5 (Controller.max_amplitude)

.. rust-output::

   controllers[0]: line 0 (drive of qudit 1): the drive at 0 peaks at amplitude 0.8; the controller plays at most 0.5 (Controller.max_amplitude)

A backend reads the scheduled program through
``program.export_to_controller()``, as :doc:`../../user_guide/backend_program`
describes.

The pump on its line
~~~~~~~~~~~~~~~~~~~~

The pump reaches the nonlinear element through a coupling line: the
coupling states its operator and, as ``control``, how its rate follows the
amplitude a pulse on the line gives. The line plays at its own tone,
``p.tone``, at the frequency the operator turns at, twice the storage's
less the buffer's. A phase change of a qudit's drive tone is followed on
the pump's tone, scaled by the photons the operator moves: the ``X`` above,
a phase change of the storage tone by pi, turns the pump by two pi, and the
stabilization is unchanged.

.. code-block:: python

   from cudaq_pulse.controller import CouplingLine


   def g2_hz(amplitude):
       return 2.0e6 * amplitude


   pump_box = pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[2]).with_coupling_lines(
       [CouplingLine((0, 1), amplitude_per_volt=1.0, max_volts=0.5)]
   )
   pumped = cat.replace(
       couplings=[Coupling((0, 1), 0.0, operator=two_photon, control=g2_hz)],
       control_system=pulse.ControlSystem(controllers=[pump_box]),
   )
   p_storage, p_buffer = pumped.qudit("storage"), pumped.qudit("buffer")


   @pulse.kernel
   def hold_flip_hold(mode, buffer, pump: float):
       ds, db = get_drive_line(mode), get_drive_line(buffer)
       p = get_coupling_line(mode, buffer)
       for _ in range(2):
           sync(ds, db, p)
           drive(p, square(200 * pulse.ns, pump), tone=p.tone)
           drive(db, square(200 * pulse.ns, 0.1))
           shift_phase(ds.tone, math.pi)


   held = pulse.compile(hold_flip_hold, quantum_system=pumped)
   program = held.lower(p_storage, p_buffer, 0.4)
   for line in program.lines:
       print(line.index, line.role, line.qudits, "on controller", line.controller)
   for event in program.schedule:
       print(event.kind, "on line", event.line, event.start_cycles, event.duration_cycles)

.. rust-code:: targets/cat_qubits/target.rs
   :region: pump

.. code-block:: text
   :class: output

   0 drive (0,) on controller 0
   1 drive (1,) on controller 0
   2 coupling (0, 1) on controller 0
   drive on line 2 0 400
   drive on line 1 0 400
   drive on line 2 400 400
   drive on line 1 400 400

.. rust-output::

   drive on line 2 0 400
   drive on line 1 0 400
   drive on line 2 400 400
   drive on line 1 400 400

The pump's line is on the controller that declares it, and its pulses are
scheduled beside the buffer's. A pulse on it past the line's own limit, in
volts, does not lower:

.. code-block:: python

   try:
       held.lower(p_storage, p_buffer, 0.8)
   except ControllerLimitError as error:
       print(error)

.. rust-code:: targets/cat_qubits/target.rs
   :region: pump_voltage_limit

.. code-block:: text
   :class: output

   the program does not fit the control system:
     line 2 (coupling of qudits 0 and 1): the drive at 0 reaches 0.8 V; the line plays at most 0.5 V (CouplingLine((0, 1)).max_volts; 0.8 at 1 per volt)
     line 2 (coupling of qudits 0 and 1): the drive at 400 reaches 0.8 V; the line plays at most 0.5 V (CouplingLine((0, 1)).max_volts; 0.8 at 1 per volt)

A program that holds a coupling line is not exported: a backend reads it
through the typed walk of the scheduled program, which has no public entry
point yet.

``pulse.simulate`` takes a pump in the rotating-wave form, as
:doc:`../../user_guide/operations` describes: at the tone, the operator
keeps its part that turns with the pump. A pump alone, with the buffer
empty and two photons in the storage, turns the storage's pair into one
buffer photon and back, at the rate the control gives times the square
root of two:

.. code-block:: python

   @pulse.kernel
   def pump_only(mode, buffer, pump: float):
       p = get_coupling_line(mode, buffer)
       drive(p, square(200 * pulse.ns, pump), tone=p.tone)


   pair = np.zeros(6 * 3, dtype=complex)
   pair[2] = 1.0                                  # storage 2, buffer 0
   rho = pulse.simulate(
       pump_only, p_storage, p_buffer, 0.4,
       levels={0: 6, 1: 3}, initial_state=pair, dt_ns=0.025,
   ).density_matrix
   in_buffer = np.real(np.trace(rho @ np.kron(np.diag([0.0, 1.0, 2.0]), np.eye(6))))
   expected = math.sin(2 * math.pi * g2_hz(0.4) * math.sqrt(2) * 200e-9) ** 2
   print(f"buffer photons: {in_buffer:.4f}, closed form {expected:.4f}")

.. rust-code:: targets/cat_qubits/target.rs
   :region: pump_only

.. code-block:: text
   :class: output

   buffer photons: 0.9779, closed form 0.9779

A repetition code of cat qubits
-------------------------------

.. themed-figure:: figures/cat_repetition_round.svg
   :alt: Two parts. Above: a line of three cats, C0, C1 and C2, each a storage and its buffer, with an ancilla between each pair, A01 and A12; each ancilla reads the joint parity of its two cats. Below: one round on five lanes. Each cat is held for the whole round, dashed, planned. Each ancilla gets a quarter turn, waits pi over chi while both its cats shift it, gets a quarter turn and is read out; an outlined pulse after the readout flips the ancilla back only if it read 1.
   :width: 100%

   One round of a three-cat repetition code (planned).

Since bit flips are suppressed, a line of cats with a parity check between
neighbours corrects the phase flips that remain: the repetition code. Each
check reads the joint parity of two neighbouring cats through the ancilla
between them, which both cats shift. A round holds every cat, checks the
pairs, and resets each ancilla that read 1.

.. admonition:: Planned: a stabilized cat memory round
   :class: note

   The full round, as it will read:

   .. code-block:: python
      :class: fragment

      def photons(a):
          return a.conj().T @ a

      @pulse.kernel(unroll_threshold=0)
      def memory(c0, b0, c1, b1, c2, b2, a01, a12, rounds: int):
          prepare_plus(c0, b0); prepare_plus(c1, b1); prepare_plus(c2, b2)
          for _ in range(rounds):
              s01 = measure_xx(c0, b0, c1, b1, a01)
              s12 = measure_xx(c1, b1, c2, b2, a12)
              n = expectation(c1, photons)    # every round
              if s01:
                  X(a01)
              if s12:
                  X(a12)
          return {"photons": n}

   .. rust-code:: targets/cat_qubits/memory_round.rs
      :region: memory_checks

   .. rust-output::

      3 recorded rounds with two conditional ancilla resets each

   .. lang-only:: rust

      The Rust example runs the syndrome pulse sequence with bare kernels.
      Stabilized logical preparation, the holds and photon observations inside
      rolled rounds are still planned. The expanded CPU check below supplies
      the initial states and records the middle storage's photon number once.

.. lang-only:: rust

   With the published shifts, a noiseless CPU check uses the lowest two
   levels of each storage and ancilla and ideal readout. The three digits
   are the initial storage photon numbers. The two output bits report the
   parity of each neighboring pair.

.. rust-code:: targets/cat_qubits/memory_round.rs
   :region: memory_cpu
   :standalone:

.. code-block:: text
   :class: output

   000 -> 00 (p=1.000000), C1 photons 0.0
   100 -> 10 (p=0.999704), C1 photons 0.0
   010 -> 11 (p=0.999409), C1 photons 1.0
   001 -> 01 (p=0.999704), C1 photons 0.0

How it is simulated
-------------------

.. themed-figure:: figures/cat_simulation_path.svg
   :alt: A flow from left to right, then down. A program on the cat-qubit target has a register whose size d is the product of the levels of its qudits. If d is at most the model's dense_up_to, the program is simulated as a density matrix, exactly, with every error 0, the stepper transmons use. Otherwise it is simulated by trajectories: a shot is one state vector, and a value is a mean with its statistical error. Everything after the program is dashed, planned. A transmon program is always simulated with the density matrix.
   :width: 100%

   How a program on the cat target is simulated.

A cat qubit with its buffer and ancilla is a large register: a storage of
|c-storage-levels| levels, a buffer of |c-buffer-levels| and an ancilla of
|c-ancilla-levels| is a space of |c-states| states, and a density matrix of
it has |c-entries| entries. A line of three cats with two
ancillas is out of reach for a density matrix. So ``CatModel`` chooses,
per register, between the dense density matrix that the transmon target
uses, where it fits (``dense_up_to``), and *trajectories* beyond: each shot
is one stochastic state vector, and every value a simulation returns is a
mean over shots with its statistical error. A readout draws each shot's
level from that shot's own state, and a measured ``if`` takes the arm its
shot drew; ``records``, ``returned`` and ``postselect`` read as they do on a
density matrix's result, whose ``branches`` here are those the shots took.
A readout model (``readout="model"``), a classical call and a program that
both reads out and takes an ``expectation`` are refused by name. A transmon
program keeps the density matrix. ``CatModel(..., buffer="eliminated")`` leaves each buffer
out and gives its storage the two-photon loss the buffer makes, which
takes the buffer's factor of |c-buffer-levels| out of every register; it
simulates the rest as a density matrix only, up to ``dense_up_to``
levels, and refuses larger registers.

How it maps onto the library
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 44 26

   * - The device
     - In the library
     - Today
   * - The storage, the buffer
     - A ``PhysicalQudit`` each, with no ``anharmonicity_hz``, under
       ``CatModel``, which names each storage's buffer
     - Built
   * - Their photon lifetimes, dephasing
     - ``t1_us``, ``t2_star_us``: single-photon loss and dephasing of a
       mode
     - Built
   * - The nonlinear element
     - ``Coupling((s, b), g2_hz, operator=...)``, a callable of the two
       lowering operators
     - Built
   * - The pump
     - The coupling's ``control``, its line ``get_coupling_line(s, b)``,
       and the line's tone ``p.tone``
     - Built
   * - Its controllers
     - A ``ControlSystem`` of the quantum system; compiling checks the
       program against each controller's limits
     - Built
   * - The ancilla and its dispersive shift
     - A transmon ``PhysicalQudit`` and a ``ResidualZZ``
     - Built
   * - A value read from the simulated state
     - ``expectation(q, operator)`` in the kernel; the code states'
       density matrix from ``result.code_state(qudit)``
     - Built, outside loops and ifs
   * - The shipped system
     - ``pulse.quantum_system("cat_chain:3")``, made by a function when its
       name is looked up; :doc:`cat_chain` shows its numbers
     - Built
