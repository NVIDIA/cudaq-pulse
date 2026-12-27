..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The cat_chain Quantum System
============================

.. meta::
   :description: cat_chain, a line of cat qubits with buffers, pumps and transmon ancillas: the two-photon exchange, a held cat, parity checks and a control system.

``cat_chain:N`` is the cat-qubit quantum system that comes with CUDA-Q
Pulse: a line of N cat qubits, each a storage mode and its buffer joined
by the two-photon exchange, with a transmon ancilla between neighbours
that reads their joint parity. This page shows its qudits, the exchange
and the pump, a cat held by them, the same cat simulated with its buffer
left out, the parity checks, and a control system for it.

Its values are illustrative, of the order the public literature reports
for cat qubits stabilized by a two-photon exchange. They are not those of
a device: the system says so in its ``attribution``. Every number on this
page is printed by the code above it, and ``tests/test_cat_chain_page.py``
fails when the page and the system differ.

What it is
----------

``pulse.quantum_system`` builds it from its name, with the number of cats
after the colon. ``pulse.systems.cat_chain(3)`` builds the same
system. Cat ``k`` is the storage ``C{k}`` and its buffer ``B{k}``; the
ancillas come after the cats:

.. lang-only:: rust

   The Rust examples load the cat model from a system definition and read
   the exported compile target and the published pump parameters.

.. code-block:: python

   import math
   import textwrap

   import cudaq_pulse as pulse

   system = pulse.quantum_system("cat_chain:3")
   print(system.name, f"{system.clock_ghz:g} GHz clock")
   for index, qudit in system.physical_qudits.items():
       print(f"{index}: {qudit.label} at {qudit.frequency_hz / 1e9:g} GHz")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: address

.. code-block:: text
   :class: output

   cat_chain:3 1 GHz clock
   0: C0 at 4 GHz
   1: B0 at 7 GHz
   2: C1 at 4.2 GHz
   3: B1 at 7.2 GHz
   4: C2 at 4.4 GHz
   5: B2 at 7.4 GHz
   6: A01 at 6 GHz
   7: A12 at 6.1 GHz

The system is simulated by ``CatModel``. It names each storage's buffer,
the cat size its code states are built at, ``|alpha|^2`` photons, and the
levels each qudit is simulated with:

.. code-block:: python

   from cudaq_pulse.quantum_systems.cat import CatModel

   model = system.model
   assert isinstance(model, CatModel)
   print(model)

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: model

.. code-block:: text
   :class: output

   CatModel(cats={0: 1, 2: 3, 4: 5}, photons=4.0, levels={0: 20, 1: 4, 2: 20, 3: 4, 4: 20, 5: 4, 6: 2, 7: 2}, dense_up_to=512)

The exchange and the pump
-------------------------

Each storage and its buffer share a coupling. Under ``CatModel`` it is
the two-photon exchange ``g2 (a^2 b^dagger + a^dagger^2 b)``, which turns
two storage photons into one buffer photon and back. Its ``control`` is
the pump: the exchange is off at amplitude 0 and turns on as a pulse on
the pair's coupling line drives it. The buffer loses its photons fast, at
``kappa_b``, so the storage loses photon pairs at ``kappa_2 = 4 g2^2 /
kappa_b``, while its own single photons go at ``kappa_1``:

.. code-block:: python

   coupling = system.couplings[0]
   storage, buffer = system.physical_qudits[0], system.physical_qudits[1]
   assert coupling.control is not None and coupling.operator is not None
   assert storage.anharmonicity_hz is not None
   g2_hz = coupling.control(1.0)
   kappa_b_hz = 1e6 / (2 * math.pi * buffer.t1_us)
   kappa_1_hz = 1e6 / (2 * math.pi * storage.t1_us)
   kappa_2_hz = 4 * g2_hz**2 / kappa_b_hz
   print(coupling.qudits, coupling.operator.__name__)
   print(f"g2 at pump amplitude 1: {g2_hz / 1e6:g} MHz")
   print(f"kappa_b: {kappa_b_hz / 1e6:.2f} MHz, kappa_2: {kappa_2_hz / 1e3:.0f} kHz")
   print(f"kappa_1: {kappa_1_hz / 1e3:.2f} kHz, kappa_1 / kappa_2: {kappa_1_hz / kappa_2_hz:.4f}")
   print(f"storage Kerr: {storage.anharmonicity_hz / 1e3:g} kHz")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: exchange

.. code-block:: text
   :class: output

   (0, 1) two_photon_exchange
   g2 at pump amplitude 1: 1 MHz
   kappa_b: 9.95 MHz, kappa_2: 402 kHz
   kappa_1: 1.59 kHz, kappa_1 / kappa_2: 0.0040
   storage Kerr: -10 kHz

The pump drives its line at the line's own tone, at the frequency the
exchange turns at, twice the storage's less the buffer's, so no two cats
share a pump tone:

.. code-block:: python

   for k in range(3):
       s, b = system.physical_qudits[2 * k], system.physical_qudits[2 * k + 1]
       pump_hz = 2 * s.frequency_hz - b.frequency_hz
       print(f"cat {k}: pump tone at {pump_hz / 1e9:g} GHz")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: pump_tones

.. code-block:: text
   :class: output

   cat 0: pump tone at 1 GHz
   cat 1: pump tone at 1.2 GHz
   cat 2: pump tone at 1.4 GHz

Hold a cat
----------

With the pump on, a drive of the buffer at ``eps_d`` holds the storage at
``|alpha|^2 = eps_d / g2`` photons. A drive of amplitude ``A`` on a
buffer's line is ``(A s / 2)(b + b^dagger)``, ``s`` the line's drive scale,
so the hold of a cat sets ``A = 2 photons g2 / s``; its sign puts alpha on
the real axis, where the code states are. The hold is a kernel of the
storage and the buffer, with its values passed in:

.. code-block:: python

   one = pulse.quantum_system("cat_chain:1")
   c0, b0 = one.qudit("C0"), one.qudit("B0")
   b0_drive = one.physical_qudits[1].drive
   assert isinstance(one.model, CatModel) and b0_drive is not None
   photons, scale = one.model.photons, b0_drive.amplitude_scale_rad_per_ns
   assert isinstance(photons, (int, float)) and scale is not None  # one cat, one size
   drive_hz = scale / 2 / (2 * math.pi) * 1e9  # eps / 2 pi at amplitude 1
   buffer_amplitude = -photons * g2_hz / drive_hz


   @pulse.kernel
   def hold(storage, buffer, pump: float, buffer_drive: float, duration):
       storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)
       pump_line = get_coupling_line(storage, buffer)
       sync(storage_line, buffer_line, pump_line)
       drive(pump_line, square(duration, pump), tone=pump_line.tone)
       drive(buffer_line, square(duration, buffer_drive))


   held = pulse.simulate(hold, c0, b0, 1.0, buffer_amplitude, 1 * pulse.us)
   cat = held.code_state(c0)
   print(f"buffer amplitude {buffer_amplitude:g}")
   print(f"leakage out of |+alpha>, |-alpha>: {cat.leakage:.4f}")
   print(f"<+alpha| rho |-alpha>: {cat.density_matrix[0, 1].real:.3f}")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: hold

.. code-block:: text
   :class: output

   buffer amplitude -0.4
   leakage out of |+alpha>, |-alpha>: 0.0014
   <+alpha| rho |-alpha>: 0.470

From vacuum, the hold makes the even cat, an equal superposition of
``|+alpha>`` and ``|-alpha>``: its coherence would be 0.5. Single-photon
loss flips the cat's parity at ``kappa_1 |alpha|^2`` and takes the
coherence down, to 0.470 after 1 us; the cat stays in its two code
states, as the small leakage shows.

The pump's tone follows the tones of the storage and the buffer. A phase
change of the storage tone by pi, the cat's ``X``, turns the pump by two
pi and leaves the hold as it was. A frequency change of the buffer's tone
moves the pump's tone with it: the buffer is then driven off its own
frequency, which changes the hold.

The buffer left out
-------------------

The buffer loses its photons faster than the pump moves them, so it
follows the storage: ``CatModel(..., buffer="eliminated")`` leaves it out
and gives the storage the jump operator ``sqrt(kappa_2) (a^2 - alpha^2)``
that the buffer makes, read from the same program. It is refused where the
pump is too strong for that (below), and where it cannot follow the storage
(a cat held at a moved storage tone, a dephasing buffer off its resonance).
The register is then the storage alone:

.. code-block:: python

   reduced = one.replace(
       model=CatModel(cats={0: 1}, photons=4.0, levels={0: 20, 1: 4}, buffer="eliminated")
   )
   e0, f0 = reduced.qudit("C0"), reduced.qudit("B0")
   eliminated = pulse.simulate(hold, e0, f0, 1.0, buffer_amplitude, 1 * pulse.us)
   print(f"kappa_b / g2: {kappa_b_hz / g2_hz:.2f}, 4 g2^2 / kappa_b^2: {kappa_2_hz / kappa_b_hz:.3f}")
   for name, result, qudit in (("modeled", held, c0), ("eliminated", eliminated, e0)):
       state = result.code_state(qudit)
       print(
           f"{name}: levels {result.dims}, leakage {state.leakage:.4f}, "
           f"coherence {state.density_matrix[0, 1].real:.3f}"
       )

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: eliminated

.. code-block:: text
   :class: output

   kappa_b / g2: 9.95, 4 g2^2 / kappa_b^2: 0.040
   modeled: levels (20, 4), leakage 0.0014, coherence 0.470
   eliminated: levels (20,), leakage 0.0011, coherence 0.469

.. lang-only:: rust

   The Rust example reads the resonant pump and buffer drive from the
   schedule. For each interval it builds the storage's effective collapse
   operator with ``eliminated_cat_jump`` and evolves the storage alone.

The two agree to the order of what the elimination leaves out, the
buffer's own share of the photons. A slower buffer, which loses its
photons no faster than the pump moves them, cannot be left out:

.. code-block:: python

   slow = reduced.physical_qudits[1].replace(t1_us=0.16)
   strong = reduced.replace(qudits={**reduced.physical_qudits, 1: slow})
   try:
       pulse.simulate(
           hold, strong.qudit("C0"), strong.qudit("B0"), 1.0, buffer_amplitude, 100 * pulse.ns
       )
   except pulse.UnsupportedError as error:
       print(textwrap.fill(str(error).split(";")[0], width=64))

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: slow_buffer

.. code-block:: text
   :class: output

   CatModel(buffer="eliminated") does not simulate a pump that
   reaches g2 / 2 pi = 1 MHz on a buffer of kappa_b / 2 pi = 0.9947
   MHz: 4 g2^2 / kappa_b^2 = 4.043, past 0.25, where leaving the
   buffer out is not a good approximation

.. rust-output::

   the buffer loses photons too slowly for this pump to eliminate it

The register without the buffers is simulated as a density matrix only,
up to the model's ``dense_up_to`` levels; with the buffers modeled, a larger register is simulated by
trajectories. For the whole of ``cat_chain:3``:

.. code-block:: python

   counts = {q: model.levels_of(q) for q in system.physical_qudits}
   buffers = set(model.cats.values())
   with_buffers = math.prod(counts.values())
   without = math.prod(n for q, n in counts.items() if q not in buffers)
   print(f"cat_chain:3 with its buffers: {with_buffers:,} levels")
   print(f"cat_chain:3 without them: {without:,} levels, dense_up_to {model.dense_up_to}")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: register_size

.. code-block:: text
   :class: output

   cat_chain:3 with its buffers: 2,048,000 levels
   cat_chain:3 without them: 32,000 levels, dense_up_to 512

.. rust-output::

   cat_chain:3 with its buffers: 2048000 levels
   cat_chain:3 without them: 32000 levels, dense_up_to 512

A program on a few of its qudits simulates only those. Two cats of
``cat_chain:2`` held at once, with their buffers left out, are a register of
their two storages:

.. code-block:: python

   two = pulse.quantum_system("cat_chain:2")
   two = two.replace(
       model=CatModel(
           cats={0: 1, 2: 3}, photons=4.0, levels={0: 20, 1: 4, 2: 20, 3: 4, 4: 2},
           buffer="eliminated",
       )
   )


   @pulse.kernel
   def hold_both(s0, b0, s1, b1, buffer_drive: float, duration):
       p0, p1 = get_coupling_line(s0, b0), get_coupling_line(s1, b1)
       d0, d1 = get_drive_line(b0), get_drive_line(b1)
       sync(get_drive_line(s0), d0, p0, get_drive_line(s1), d1, p1)
       drive(p0, square(duration, 1.0), tone=p0.tone)
       drive(d0, square(duration, buffer_drive))
       drive(p1, square(duration, 1.0), tone=p1.tone)
       drive(d1, square(duration, buffer_drive))


   cats = [two.qudit(label) for label in ("C0", "B0", "C1", "B1")]
   both = pulse.simulate(hold_both, *cats, buffer_amplitude, 1 * pulse.us)
   print(f"levels {both.dims}")
   for label, storage in (("C0", cats[0]), ("C1", cats[2])):
       state = both.code_state(storage)
       coherence = state.density_matrix[0, 1].real
       print(f"{label}: leakage {state.leakage:.4f}, coherence {coherence:.3f}")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: hold_both

.. code-block:: text
   :class: output

   levels (20, 20)
   C0: leakage 0.0011, coherence 0.469
   C1: leakage 0.0011, coherence 0.469

.. lang-only:: rust

   The two storages start in vacuum, and the program leaves the shared
   ancilla unused. The state therefore factorizes, so Rust evolves each
   storage locally and reads both results.

With the buffers modeled, the same program is a register of each storage
and its buffer, above ``dense_up_to``, and is simulated by trajectories,
each mean with its statistical error.

Hold a cat while it waits
-------------------------

A cat left alone loses its shape: the storage's Kerr spreads it and its
photons leak away, out of ``|+alpha>`` and ``|-alpha>``. Idle replacement
keeps it held instead. ``pump_fill(system)`` is the fill that drives, in
each idle window of a storage, its pump and the buffer drive that holds it
at the model's ``photons``, both read from the system. Here cat 1 is held
for 2 us more while cat 0 waits:

.. code-block:: python

   from cudaq_pulse.quantum_systems.cat import pump_fill


   @pulse.kernel
   def in_turn(s0, b0, s1, b1):
       d0, d1 = get_drive_line(s0), get_drive_line(s1)
       hold(s0, b0, 1.0, buffer_amplitude, 1 * pulse.us)
       hold(s1, b1, 1.0, buffer_amplitude, 1 * pulse.us)
       sync(d0, d1)
       hold(s1, b1, 1.0, buffer_amplitude, 2 * pulse.us)
       sync(d0, d1)


   compiled = pulse.compile(in_turn, schedule="asap")
   rule = pulse.IdleReplacement(
       pump_fill(two), threshold=100 * pulse.ns, qudits=[cats[0]], leading=True, trailing=True
   )
   filled = compiled.replace_idle(rule).lower(*cats)
   for window in filled.idle_windows or ():
       print(window.start, window.end, window.result)
   for name, program in (("left alone", compiled.lower(*cats)), ("pump_fill", filled)):
       state = pulse.simulate(program).code_state(cats[0])
       coherence = state.density_matrix[0, 1].real
       print(f"C0 {name}: leakage {state.leakage:.4f}, coherence {coherence:.3f}")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: pump_fill

.. code-block:: text
   :class: output

   1000 3000 filled by pump_on()
   C0 left alone: leakage 0.5326, coherence 0.410
   C0 pump_fill: leakage 0.0010, coherence 0.400

.. rust-output::

   1000 3000 filled by explicit pump and buffer drive
   C0 left alone: leakage 0.5326, coherence 0.410
   C0 pump_fill: leakage 0.0010, coherence 0.400

.. lang-only:: rust

   Rust reads the scheduled idle window, checks that the buffer drive is
   free over the same interval, and places the pump and buffer drive in
   the kernel. Automatic idle replacement with a fill spanning multiple
   lines still requires Python.

Held, the cat stays in its code states. The hold does not stop the
parity flips of single-photon loss, at ``kappa_1 |alpha|^2``: a cat kept
at its full size loses a little more coherence to them than one that
shrinks.

Parity checks
-------------

Each ancilla is shifted by both of its neighbours' storages, chi per
photon each (``ResidualZZ``). A quarter turn of the ancilla, a wait of
``pi / chi`` and a quarter turn back leave it in level 1 exactly when the
two storages hold an odd number of photons in all: their joint parity,
the repetition code's ``X_k X_(k+1)``, which single-photon loss flips:

.. code-block:: python

   for entry in system.residual_zz:
       a, b = (system.physical_qudits[q].label for q in entry.qudits)
       print(f"{a} shifts {b}: {entry.rate_hz / 1e6:g} MHz per photon")
   chi_hz = system.residual_zz[0].rate_hz
   print(f"parity wait pi / chi: {1e9 / (2 * chi_hz):g} ns")
   a01_readout = system.physical_qudits[6].readout
   assert a01_readout is not None and a01_readout.frequency_hz is not None
   print(a01_readout.frequency_hz / 1e9, "GHz readout of A01")

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: parity_checks

.. code-block:: text
   :class: output

   C0 shifts A01: 1 MHz per photon
   C1 shifts A01: 1 MHz per photon
   C1 shifts A12: 1 MHz per photon
   C2 shifts A12: 1 MHz per photon
   parity wait pi / chi: 500 ns
   8.0 GHz readout of A01

A control system for it
-----------------------

The system has no control system of its own. Each qudit gets a drive line,
each ancilla a readout line and each cat a coupling line for its pump
until a program gives one. A controller per cat that states its pump
line's limit in volts checks a program against it:

.. code-block:: python

   from cudaq_pulse.controller import ControllerLimitError, CouplingLine

   cat_box = pulse.Controller(drive_lines=[0, 1], readout_lines=[]).with_coupling_lines(
       [CouplingLine((0, 1), amplitude_per_volt=1.0, max_volts=0.5)]
   )
   wired = one.replace(control_system=pulse.ControlSystem(controllers=[cat_box]))
   w0, w1 = wired.qudit("C0"), wired.qudit("B0")
   held_program = pulse.compile(hold, quantum_system=wired)
   program = held_program.lower(w0, w1, 0.5, buffer_amplitude, 400 * pulse.ns)
   for line in program.lines:
       print(line.index, line.role, line.qudits)
   try:
       held_program.lower(w0, w1, 1.0, buffer_amplitude, 400 * pulse.ns)
   except ControllerLimitError as error:
       print(error)

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: wired_limits

.. code-block:: text
   :class: output

   0 drive (0,)
   1 drive (1,)
   2 coupling (0, 1)
   the program does not fit the control system:
     line 2 (coupling of qudits 0 and 1): the drive at 0 reaches 1 V; the line plays at most 0.5 V (CouplingLine((0, 1)).max_volts; 1 at 1 per volt)

The pump at amplitude 1, the 1 MHz of g2 the hold above takes, is past
this line's 0.5 V; a pump of 0.5 V gives half the g2 and needs half the
buffer drive for the same cat, at a quarter of ``kappa_2``.

What the target can do today
----------------------------

.. include:: status.inc

:doc:`target` describes the device, its gates and its errors.

Where the numbers come from
---------------------------

The system carries its source:

.. code-block:: python

   print(textwrap.fill(system.attribution, width=64))

.. rust-code:: targets/cat_qubits/cat_chain.rs
   :region: attribution

.. code-block:: text
   :class: output

   Illustrative values of the order the public literature reports
   for cat qubits stabilized by a two-photon exchange: g2 of 1 MHz
   at pump amplitude 1, a buffer kappa_b of 10 MHz, a storage T1 of
   100 us and Kerr of -10 kHz, cats of 4 photons, and transmon
   ancillas shifted by 1 MHz per photon of each neighbour. Not a
   device.
.. rust-output::
   :class: abridged

   Illustrative values of the order the public literature reports
   for cat qubits stabilized by a two-photon exchange: g2 of 1 MHz
   at pump amplitude 1, a buffer kappa_b of 10 MHz, a storage T1 of
   100 us and Kerr of -10 kHz, cats of 4 photons, and transmon
   ancillas shifted by 1 MHz per photon of each neighbour. Not a
   device.
