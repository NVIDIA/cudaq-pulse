..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _pulse-kernels:

Write a Pulse Kernel
====================

.. meta::
   :description: Write a pulse kernel with the @pulse.kernel decorator: drive lines, readouts, waveforms, loops, branches and arguments in plain Python, traced to MLIR.

.. lang-only:: python

   The ``@pulse.kernel`` decorator is the entry point for writing
   pulse-level quantum programs. It captures the decorated function's
   Python bytecode and traces it into an intermediate representation
   that can be compiled to MLIR.

.. lang-only:: rust

   Write a ``#[kernel]`` function with bare pulse operations. Declare the
   experiment arguments in its signature, then call the function with the
   target followed by those arguments. Compile the returned kernel and lower
   it to a concrete schedule. Use ``?`` to propagate recording failures.
   The :download:`complete Rust example <../rust/user_guide/kernels.rs>`
   uses the :download:`transmon target <../rust/targets/transmon_surface17.json>`.
   Put the target in ``../targets/`` relative to the Rust source.

Import Convention
-----------------

Import the frontend before you write the kernel:

.. code-block:: python

   import cudaq_pulse as pulse

.. rust-code:: user_guide/kernels.rs
   :region: imports

Inside ``@pulse.kernel`` functions, DSL operations (``drive``,
``gaussian``, ``get_drive_line``, etc.) are used as bare names, which
editors complete and check with no configuration (see :doc:`editors`).
Infrastructure stays behind the ``pulse.`` prefix:

.. code-block:: python

   @pulse.kernel
   def rabi_oscillation(qubit, duration, sigma):
       drive_line = get_drive_line(qubit)
       drive(drive_line, gaussian(duration, 0.5, sigma))

   qs = pulse.quantum_system("transmon_surface17")
   duration = 32 * pulse.ns
   sigma = 8 * pulse.ns
   rabi_oscillation(qs.qudits[0], duration, sigma)

.. rust-code:: user_guide/kernels.rs
   :region: rabi

Defining a Kernel
-----------------

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def my_kernel(qubit, x_duration, x_sigma):
       drive_line = get_drive_line(qubit)
       waveform = gaussian(x_duration, 0.3, x_sigma)
       drive(drive_line, waveform)

   x_duration = 20 * pulse.ns
   x_sigma = 5 * pulse.ns
   my_kernel(qs.qudits[0], x_duration, x_sigma)

.. rust-code:: user_guide/kernels.rs
   :region: define

The kernels on this page take their pulse values as arguments, and the calls
pass these; see :ref:`durations`.

Qudit arguments are **qudit handles** of a quantum system: ``qs.qudits[i]``
for one qudit, and ``qs.qudits[0:4]`` or ``qs.qudits[[0, 2]]``
for a register, which a kernel indexes and iterates like a list. The kernel
runs on the quantum system of its handles; see :doc:`quantum_systems`. How arguments bind,
which of them the kernel is specialized on, and what a call returns are
described in :doc:`compilation`.

.. code-block:: python

   @pulse.kernel
   def two(q0, q1, amplitude: float):
       ...

   reg = qs.qudits[0:2]
   two(reg[0], reg[1], 0.3)

.. rust-code:: user_guide/kernels.rs
   :region: two

A ``*qudits`` parameter takes any number of qudits, one argument each. In
the kernel it is a register of the call's qudits, so it indexes, slices,
iterates, has a ``len()`` and passes on to another kernel as ``*qudits``;
parameters after it are keyword-only:

.. lang-only:: rust

   Record each kernel's slot count with ``runtime_qudit``. ``lower_placed``
   takes the physical carrier IDs in slot order and requires the recorded
   number of carriers.

.. code-block:: python

   @pulse.kernel
   def x_all(amplitude: float, *qudits: pulse.Qudit, duration, sigma):
       for q in qudits:
           drive(get_drive_line(q), gaussian(duration, amplitude, sigma))

   @pulse.kernel
   def x_then_measure_first(*qudits: pulse.Qudit, duration, sigma, readout_duration):
       x_all(0.5, *qudits, duration=duration, sigma=sigma)
       first = get_readout_line(qudits[0])
       sync(first, *[get_drive_line(q) for q in qudits])
       readout(first, square(readout_duration, 0.05))

   readout_duration = 500 * pulse.ns
   x_all(0.3, qs.qudits[0], qs.qudits[2], duration=x_duration, sigma=x_sigma)
   x_then_measure_first(
       *qs.qudits[0:4], duration=x_duration, sigma=x_sigma, readout_duration=readout_duration
   )

.. rust-code:: user_guide/kernels.rs
   :region: placement_width

Annotated ``Qudit``, the qudits are runtime, as for a ``Register``
parameter: one compilation serves every call with the same number of
qudits. Unannotated, the kernel is specialized on which qudits it gets. A
call may pass none, as with an empty register; ``*qudits`` takes only qudit
handles, so unpack a register into it (``*reg``). See :doc:`compilation`.

How a kernel gets its quantum system
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Qudits always come from a quantum system, and a kernel runs on the quantum
system of the qudit handles it uses. It gets them in one of three ways:

* **Passed**: the kernel takes qudits as parameters, and a call passes the
  quantum system's handles (``qs.qudits[i]``, or a register ``qs.qudits[0:4]``).
* **Read**: the kernel reads handles, or the quantum system itself, from a
  global or a closure (``qs.qudits[0]`` with ``qs`` a global). Called without
  handles, it runs on that quantum system, as if the handles had been passed.
* **Compiled for**: ``pulse.compile(k, quantum_system=qs)`` gives the kernel
  ``qs``, and the handles it is passed or reads are of ``qs``.

.. code-block:: python

   system = pulse.systems.transmon_surface17()

   @pulse.kernel
   def rabi():
       qudit = system.qudits[0]
       drive(get_drive_line(qudit), square(40 * pulse.ns, 0.3))

   rabi()                                    # one shot on system
   assert rabi.lower().quantum_system is system

.. rust-code:: user_guide/kernels.rs
   :region: target

.. lang-only:: rust

   Use ``QuantumSystem::qudit_handle`` for a physical carrier that keeps
   its owning system. ``Register::from_qudits`` takes the handles the
   kernel uses and infers their shared target. In a bare kernel,
   ``bound_qudit`` checks a captured or passed handle against the
   compile target before recording its carrier.

A global is read when the kernel is called, as Python reads it: bound to another
quantum system (or a helper that reads another's handles), the next call runs
there, compiled once for it, and bound back, the call finds the program compiled
before ("Caching and Python semantics" in :doc:`compilation`). A kernel called
from another brings the handles it reads along. What counts is the value the
kernel gets: a handle, a register, ``qs.qudits``, ``qs.qudit``, a list, tuple or
dict of handles or quantum systems, or the quantum system; a value read off a
quantum system that is none of these (``qs.name``, ``qs.qudit_freq``) gives no
quantum system. A read with constant keys gets the item at them: ``rows[0][1]``
counts that one handle, not the rest of ``rows``.

``QuantumSystemMismatchError`` names both quantum systems when handles
disagree: a call passes handles of two quantum systems; a call without
handles goes to a kernel that reads handles of two (the error says which
global or closure holds each; two drift ages of one quantum system are two);
or a kernel names a qudit by a read handle of a quantum system other than
the one it compiles for, that of the handles passed or of
``quantum_system=``. A read handle the kernel names no qudit by
(``len(other.qudits)``) is not checked. A call that passes no handles, to a
kernel that reads none and was not compiled for a quantum system, raises
``NoQuantumSystemError``.

Besides its own qudits, a kernel may name a qudit it was not given by a
handle it reads, and may read a dict keyed by handles with one of its own
qudits. Each is that qudit of the quantum system the kernel compiles for:

.. code-block:: python

   BUFFER = {qs.qudits[0]: qs.qudits[1], qs.qudits[2]: qs.qudits[3]}

   @pulse.kernel
   def pump(s, duration):
       drive(get_drive_line(BUFFER[s]), square(duration, 0.2))

.. rust-code:: user_guide/kernels.rs
   :region: lookup

Such a handle goes wherever the kernel's own qudits go: ``get_drive_line``,
``get_readout_line``, ``get_coupling_line`` (as in
``get_coupling_line(s, BUFFER[s])``) and ``expectation``. This holds for a
kernel specialized on which qudits it gets. A kernel whose qudits are
runtime (annotated ``Qudit`` or ``Register``) names qudits by its parameters
only, and a dict without a key for the qudit is a ``CompilationError``.

The kernel language (``get_drive_line``, ``drive``, ``gaussian``, ...) lives
in ``cudaq_pulse.ops``; inside a kernel its names are used bare, as above.

.. _durations:

Durations: cycles or times
--------------------------

A kernel counts time in cycles of the quantum system's clock (``qs.clock_ghz``).
A duration (a waveform's length or flat top, a ``wait`` and its bounds, a
``pulse.round_duration`` length) is either an ``int`` number of cycles or a time
with units: ``20 * pulse.ns``, ``4 * pulse.us``, also ``pulse.ms`` and
``pulse.s``. A time converts to cycles exactly when the kernel compiles,
for the quantum system it compiles for, so a kernel whose durations are times
runs unchanged on quantum systems with different clocks. Shape parameters
(``sigma``, DRAG ``beta``) take cycles, fractional too, or times.

Keep durations out of the kernel body: pass them as arguments, or read
them from a calibration the kernel closes over.

.. lang-only:: rust

   ``NS.checked_scale`` creates a time value. The same durations are lowered
   against the supplied 2 GHz target and
   :download:`the 1 GHz target <../rust/targets/transmon_surface17_clock_1.json>`.

.. code-block:: python

   @pulse.kernel
   def x_then_wait(qubit, gap, x_duration, x_sigma, x_amp):
       d = get_drive_line(qubit)
       x = gaussian(x_duration, x_amp, x_sigma)
       drive(d, x)
       wait(d, gap)
       drive(d, x)

   fast = pulse.quantum_system("transmon_surface17", clock_ghz=2.0)
   slow = pulse.quantum_system("transmon_surface17", clock_ghz=1.0)
   x_amp = 0.2
   gap = 100 * pulse.ns
   x_then_wait.lower(fast.qudits[0], gap, x_duration, x_sigma, x_amp)  # 40, 200, 40 cycles
   x_then_wait.lower(slow.qudits[0], gap, x_duration, x_sigma, x_amp)  # 20, 100, 20 cycles

.. rust-code:: user_guide/kernels.rs
   :region: clock

- A plain float in a duration is an error, since it could be cycles or
  nanoseconds; the error shows both spellings::

     gaussian(): duration is a float (20.0). Durations are an int number of cycles, or a time with units:
         gaussian(20, ...)               # 20 cycles
         gaussian(20 * pulse.ns, ...)    # 20 nanoseconds

- A time that is not a whole number of cycles is an error that names its
  cycles; ``pulse.round_duration(line, 10.3 * pulse.ns)`` rounds it to whole
  :ref:`timesteps <timestep>` of the line instead. The rounding of a float
  does not count: a program's ``duration``, or ``7 / clock_ghz * pulse.ns``,
  is whole cycles at every clock.
- A time times a number, a time plus a time, a time over a number and minus
  a time are times. A time plus a number of cycles, and a time times a
  time, are errors. ``0.1 * pulse.us`` is exactly 100 ns: a time holds its
  value as a fraction, from the digits it is written with.
  A NumPy number is a number here, so ``np.float64(4) * pulse.ns`` is 4 ns;
  a NumPy array times a unit is a ``TypeError`` that says to multiply its
  elements, ``[x * pulse.ns for x in array]``.
- Times compare with times: ``pulse_length <= 40 * pulse.ns``. Comparing a
  time with a bare number, ``==`` or an ordering, is a ``TypeError``, since
  the number could be cycles or nanoseconds; ``float(t)`` is the time in
  nanoseconds, to compare as a number. A time never hashes like a number,
  so ``20 * pulse.ns`` and ``20.0`` are different keys of a ``dict`` or
  ``set``.
- A ``float`` parameter is a plain number, a number of cycles where it sets
  a length. Write ``wait(d, tau * pulse.ns)`` for a ``tau`` in nanoseconds:
  the length stays a runtime parameter, converted with one multiply. A time
  passed to a ``float`` parameter is a ``TypeError``. The answer of a
  classical call converts the same way: ``wait(d, f.result() * pulse.ns,
  bounds=(0, 4 * pulse.us))``.
- ``result(timeout=...)`` takes a time or a number of nanoseconds, as the
  declaration options such as ``max_latency_ns=350`` do, of whole cycles of
  the program clock.

.. _unit-warnings:

A bare ``int`` in a duration is a number of cycles, and a bare number in
``shift_frequency`` or ``set_frequency`` is in Hz, so ``square(20, a)``
lasts 10 ns at 2 GHz and ``shift_frequency(tone, 5)`` shifts by 5 Hz.
Neither is an error. To catch them, compile with
``pulse.compile(k, unit_warnings=True)``: each duration, wait bound, ``sigma``,
DRAG ``beta`` or flat-top ``width`` given as a bare nonzero number, and
each frequency below a millionth of the quantum system's lowest carrier
(a shift) or a thousandth of it (``set_frequency``), is a
``pulse.UnitWarning`` at its kernel line::

   kernels.py:7: UnitWarning: square(): duration 20 has no units, so it is 20 clock
   cycles (10 ns at the 2 GHz clock); write it with units, as 20 * pulse.ns

The check also covers lengths computed from ``float`` parameters.
For example, ``wait(d, gap_ns)`` counts clock cycles and gets a warning.
Write ``wait(d, gap_ns * pulse.ns)`` if the argument is in nanoseconds.

A time with units, ``0``, a count from ``pulse.round_duration`` and a
calibrated pulse are never warned. The warnings are issued while the kernel
traces, on its first compilation for each set of arguments; they do not
change the program, and without ``unit_warnings`` nothing is checked.
``warnings.filterwarnings("error", category=pulse.UnitWarning)`` makes them
errors.

Control Flow
------------

Kernels support a subset of Python control flow that can be captured
at trace time:

**For loops** with compile-time integer bounds:

.. code-block:: python

   @pulse.kernel
   def echo_sequence(qubit, gap, x_duration, x_sigma):
       drive_line = get_drive_line(qubit)
       for i in range(5):
           drive(drive_line, gaussian(x_duration, 0.3, x_sigma))
           wait(drive_line, gap)

.. rust-code:: user_guide/kernels.rs
   :region: echo_loop

A loop whose induction variable is never read, like the one above, is
captured once as a structured ``scf.for`` in the kernel IR, so the IR size
does not depend on the trip count, unless it is small: when the trip count
times the number of calls in the body is at most the unroll threshold, the
loop is unrolled while tracing (see below). A loop of no rounds, such as
``range(0)``, is no loop at any threshold: its body is not traced, nothing
of it is in the program, and every name the body binds holds after it what
it held before it (an ``else:`` block of the loop runs, as in Python).
Loops that read the induction variable,
or that carry Python state from one iteration to the next, are unrolled
exactly at trace time. A name the body binds before reading it, such as an
inner loop's variable, carries nothing, even if the kernel used the name
before the loop. Compiling keeps the same loops as an ``scf.for`` that
carries the lines and tones its body advances; the scheduler times every
iteration. A loop bound given by a ``float`` argument specializes the kernel
on its value; ``while`` loops are rejected.

.. themed-figure:: figures/rolled_loop.svg
   :alt: Two timelines of echo_sequence on one drive line. As exported, the loop is one body, a 20 ns pulse and a 20 ns wait, with 5 trips and a period of 40 ns. The schedule it stands for repeats that body 5 times, from 0 to 200 ns, with a dotted line where each trip starts.
   :width: 100%

   ``echo_sequence`` with a gap as long as its pulse. Kept rolled, the loop
   is exported as one body with its trips and its period; the lower row is
   the schedule it stands for, which is also the unrolled kernel's, with a
   dotted line where each trip starts.

**Leaving a loop when the program runs.** ``if flag: break`` directly in a
``for _ in range(budget)`` loop, on a measurement result or a boolean answer
of a classical call, with or without ``not``, leaves the loop when the
program runs: the rest of that round and the rounds after it do not run, and
every name holds after the loop what it held at the ``break``. The budget is
the most rounds the loop runs.

.. code-block:: python

   @pulse.kernel(loop_exit="run_out")
   def reset_until_zero(qubit, tries: int):
       d = get_drive_line(qubit)
       r = get_readout_line(qubit)
       flip = d.get_calibration(pulse.gates.X)
       ro = r.get_calibration(pulse.gates.READOUT)
       for _ in range(tries):
           m = readout(r, ro)
           sync(d, r)
           if not m:
               break
           drive(d, flip)
           sync(d, r)

.. rust-code:: user_guide/kernels.rs
   :region: loop_exit

Two measurement results already stored in local variables can control
one exit. For example, ``if m0 and m1: break`` stops on the first round
where both results are set. You can also use ``or``, negate either result
with ``not``, or nest the second test directly inside the first. Take both
readouts before the tests so neither depends on the other.

The ``break`` may be anywhere directly in the round. The loop stays one
loop, at any budget: a compilation with ``loop_exit=`` keeps every loop of
the kernel one loop, as ``unroll_threshold=0`` does (any other
``unroll_threshold=`` with it is refused). A short loop elsewhere in the
kernel, which would otherwise be written out round by round, is then a loop
too. The program does the same either way: it lasts as long and simulates
the same. Its listings differ in form: the schedule and the controller
export list a kept loop once with its count, where rounds written out one
after the other are listed each, with pulses that follow each other on a
line fused. A control system has to be able to leave a counted
loop early for the program to end sooner; none can yet, so the compilation
says what to do instead, and is refused without it: ``loop_exit=`` on the
kernel, as above, or on ``pulse.compile(kernel, loop_exit="run_out")``, which
is taken before the kernel's. The choice is the compilation's: a kernel
called from another kernel is compiled with its caller, so the caller's
choice (or ``pulse.compile``'s) counts and the called kernel's own does not.
``pulse.compile(kernel, loop_exit=...)`` leaves ``kernel`` as it is and
compiles a twin of it that has the choice: the compiled kernel's ``kernel``
is that twin, not the object given. A kernel keeps one twin for each choice
it was compiled with (the kernel's attributes and its own cache of
specializations; the function and the traced programs are the kernel's),
and ``kernel.cache_clear()`` clears them with it. With
``loop_exit="run_out"`` the loop runs its whole budget: once it is left, the
rounds that remain do nothing and take the time they would have taken. The
program then always lasts as long (the qubits idle for the rest of the
budget), what follows the loop starts at one time, and a readout of a round
that did not run has no outcome: its level is -1 in the simulation's
records, as for a readout in an arm of an ``if`` the program did not take.
-1 is the value ``records`` holds wherever a shot took no measurement, and no
level is ever -1.

**Records of shots that stop early.** ``records`` keeps one column per
readout the program can take, so a shot that left the loop early holds -1 in
the columns of the rounds it did not run:

.. lang-only:: rust

   ``leave_if`` records the loop exit. Read the CPU simulation's shot rows
   from ``records``. Each row has six entries, including a ``-1`` for each
   skipped readout.

.. code-block:: python
   :class: fragment

   @pulse.kernel(loop_exit="run_out")
   def until_zero(qubit, tries: int):
       d, r = get_drive_line(qubit), get_readout_line(qubit)
       half = d.get_calibration(pulse.gates.X90)
       ro = r.get_calibration(pulse.gates.READOUT)
       for _ in range(tries):
           drive(d, half)
           sync(d, r)
           m = readout(r, ro)
           sync(d, r)
           if not m:
               break

   program = pulse.compile(until_zero, control_system=control_system).lower(qubit, 6)
   result = pulse.simulate(program, levels=2, shots_count=2000, seed=7)
   records = result.records
   print(records[:3])

.. rust-code:: user_guide/kernels.rs
   :region: loop_records

.. code-block:: text
   :class: output

   [[ 0 -1 -1 -1 -1 -1]
    [ 1  1  1  0 -1 -1]
    [ 1  0 -1 -1 -1 -1]]

.. rust-output::

   [0, -1, -1, -1, -1, -1]
   [0, -1, -1, -1, -1, -1]
   [1, 1, 1, 0, -1, -1]

The -1 entries are padding, not levels, and plain NumPy reads around them:
``records != -1`` is where a level is held, ``np.ma.masked_equal(records,
-1)`` is the records as a masked array, whose mean is over the shots that
took the measurement, and ``row[row != -1]`` is one shot's levels alone:

.. code-block:: python
   :class: fragment

   print((records != -1).sum(axis=0))
   print(records.mean(axis=0).round(3))
   print(np.ma.masked_equal(records, -1).mean(axis=0).round(3))
   for row in records[:3]:
       print(row[row != -1], end=" ")

.. rust-code:: user_guide/kernels.rs
   :region: mask_records

.. code-block:: text
   :class: output

   [2000  987  476  227  100   55]
   [ 0.494 -0.268 -0.648 -0.836 -0.922 -0.96 ]
   [0.494 0.482 0.477 0.441 0.55 0.455]
   [0] [1 1 1 0] [1 0]

.. rust-output::

   2000 0.473 0.473
   947 -0.293 0.493
   467 -0.655 0.478
   223 -0.836 0.475
   106 -0.924 0.434
   46 -0.964 0.587
   [0]
   [0]
   [1, 1, 1, 0]

The second line is the mean with the padding counted as a level, which is
not a population. An entry is -1 for either reason, a round that did not
run or an arm of an ``if`` that was not taken, and the records alone do not
say which.

Not supported, each with an error that names it: an arm that does more than
``break``; a ``return`` that skips code after the loop (one that nothing
follows is the same as ``break``); ``for ... else``; a second readout taken
only inside the first test; a second ``break``; a
loop that reads its variable or changes a Python value from round to round;
reading the loop variable after the loop (how many rounds ran is known only
when the program runs), or a name first assigned after the ``break``.

**A Python helper in the body.** A function the body calls that plays
nothing runs as plain Python while the kernel is traced. A rolled body is
traced once, so a call that may change Python state, or return another
value the next time, unrolls the loop: the helper then runs once per
iteration, as in Python. The loop stays rolled when the helper's code, which
is read and not run, is known to change nothing:

.. code-block:: python

   import math

   LEVELS = {"low": 0.1, "high": 0.3}

   def amplitude(name, scale=1.0):
       return LEVELS[name] * scale * math.cos(0.0)

   @pulse.kernel
   def train(qubit, x_duration):
       drive_line = get_drive_line(qubit)
       for _ in range(1000):  # stays one loop
           drive(drive_line, square(x_duration, amplitude("low")))

.. rust-code:: user_guide/kernels.rs
   :region: host_math

.. lang-only:: rust

   Evaluate a fixed host calculation before a recorded loop. An ordinary
   Rust loop calls a stateful helper on each iteration and records the pulses
   from that invocation.

Such a helper holds, through its arguments, defaults, closure and global
names, only numbers, strings, bytes, ``None``, ranges, and tuples,
frozensets, lists, dicts and sets of them. It calls only builtins that
compute (``len``, ``range``, ``sum``, ``sorted``, ``max``, ``int`` and the
like; not ``str`` or ``bytes``), the functions of ``math`` and ``cmath``,
and other such helpers. And it either holds no list, dict or set that
existed before the call, or has no item assignment, no ``del`` of an item,
no augmented assignment and reads no attribute other than a function or
constant of ``math`` or ``cmath``, which rules out every method call: so it
can only change objects it made itself. Where a helper would write
``str(n)``, an f-string (``f"{n}"``) keeps the loop rolled.

Every other helper unrolls the loop: one that touches NumPy in any way
(calls a NumPy function, or holds, is given or makes a NumPy scalar or
array); one that reads an object of any other class, calls its methods or
uses another module; and one with an assignment to a global or a closure
name, an import, a ``while`` loop, a ``try`` that guards a statement (one
whose body is only ``pass`` guards nothing), ``with``, a ``match`` with a
sequence, mapping or class pattern, a nested function, a lambda or a
generator expression.
This is on the safe side: a helper that reads ``LEVELS`` and also adds up
with ``+=``, or calls ``LEVELS.get(name)``, unrolls the loop though it
changes nothing. To keep a long loop rolled around such a helper, call it
before the loop and use its value in the body.

Three things the reading does not follow. Text made from the address of an
object the helper creates, such as ``repr(iter(xs))``, can differ from one
call to the next, and a rolled loop repeats the first. Code that the
interpreter itself calls while any Python runs, such as a replaced
``warnings.showwarning`` or a trace function, is not read. And a helper
whose instructions were put together by hand, not compiled from source, is
read as if a compiler had made them.

**The unroll threshold** is ``pulse.compile(k, unroll_threshold=n)``, else
``@pulse.kernel(unroll_threshold=n)``, else 8. It is a non-negative ``int``;
0 never unrolls, so every such loop of one round or more stays rolled. Both forms are the same program: without passes their
schedules are identical, and with the default passes ``fuse_pulses`` may merge
back-to-back pulses of the unrolled form, with the same evolution. A kernel
or compiled kernel keeps the threshold it was given; compile it again for
another.

The default comes from timing both forms, on one transmon, of loops of 1 to
512 iterations whose bodies hold 2, 3 or 6 calls: compiling (trace, lowering
to MLIR, passes and schedule, a fresh ``pulse.compile`` each time) and
simulating on the CPU backend. A rolled loop costs about 0.3-0.6 ms to
compile at any size; unrolled, compiling costs about 7 us per call and
simulating grows with the number of separate pulses (a rolled loop lowers to
one pulse train). The unrolled form is up to 10 % faster below an estimated
size of 6, even at 8-12, and slower beyond: 1.2-1.4x at 24, 2-3x at 96 and
more than 20x at 1500, where simulation dominates. The default, 8, is the
crossover; ``benchmarks/compiler/unroll_threshold.py`` repeats the measurement.

**Unrolled size.** An unrolled loop holds its body once per iteration. A
trace holds at most 100,000,000 operations
(``compile(..., max_traced_operations=n)`` sets another limit): past it,
tracing stops with a ``CompilationError`` at the line of the loop that
unrolled it, naming the loop, about how many operations it unrolls to and
how to keep it rolled. A ``range()`` loop of many rounds whose body is
plain (no ``break`` or ``return``, no Python-level ``if``, no attribute or
method, no call into a function of the kernel's own) and whose first
rounds each trace as many operations is refused as soon as those are
traced, where its rounds would pass the limit. A controller given
``Controller(max_instructions=n)`` holds at most ``n`` instructions: the
events of its export, each drive, readout, wait, sync, submission and
answer, and each change of a tone's phase or frequency the export lists
apart from a drive (most are folded into the next drive), every execution
of each. A
controller that runs loops holds a rolled loop's body once. The scheduled
program is counted, as ``max_pulses`` counts its drives and readouts, and
a program with more is a ``ControllerLimitError``
(``12 instructions, a rolled loop's body counted once; the controller holds
at most 10``).

**Program length.** A program runs at most its controller's
``Controller(max_program_duration=...)``, a time or a number of ns,
and at most 2**60 clock cycles without one. The schedule decides: the
program lasts to the end of its last operation on the controller's lines,
so operations that play at the same time on different lines count once,
and a scheduled program longer than the limit is a ``CompilationError``
that gives its length. A wait whose length a float sets counts at the
length each call gives it, as does a waveform's; a call whose values make
the scheduled program longer is an ``InvalidValueError`` (a ``ValueError``)
where the call is scheduled, in the words a compile with those lengths
gives. A wait whose length is known
only when the program runs (an answer of a classical call) is scheduled at
its lowest length and counts at its highest, once for each time it runs,
for the lines it holds back: those a ``sync`` or a value ties to it. A line
that nothing ties to the wait ends when it is scheduled to. The error then
gives the length as scheduled and what those waits add. Such a wait with
no highest length (``bounds=(lowest, None)``, or no ``bounds``) has nothing
to hold to the limit: where it holds back a line of a controller that sets
``max_program_duration`` it is a ``CompilationError`` at the wait, which
says to bound it. So is a call of a blocking classical function
(``latency_mode="blocking"``), whose answer has no latest time, where an
operation of such a controller comes after its answer.

Building the module from the traced kernel also sums the program op after
op, every iteration of its loops (the longer arm of an ``if``). The
operations of one line follow each other, so a program on ``n`` lines that
fits sums to at most ``n`` times the limit. A program, or a call with its
float wait lengths, whose schedule is longer than the limit is refused by
its schedule, with the length it lasts (an ``InvalidValueError`` at the
call).
Past 2**60 cycles the sum is a ``CompilationError`` at the op or loop that
passes them, which names the controller's longest program where there is
one. A line's ``delay_ns``
counts too: a delay longer than 2**60 cycles, or one that takes the
scheduled program past them, is a ``CompilationError``.

**For loops over Python values** known when the kernel is traced: lists,
tuples, dictionaries, ``enumerate()``, ``zip()``, ``reversed()``, a qubit
vector, or any other finite iterable. These loops are always unrolled, one
traced iteration per element, with ``break``, ``continue`` and ``else``
behaving as in Python. An iterator may be endless, and a body that plays
nothing never fills the controller, so tracing such a loop stops with a
``CompilationError`` after 1,000,000 iterations, or sooner at the trace's
limit. Lines
held in lists stay threaded through the loop:

.. code-block:: python

   @pulse.kernel
   def sweep(qubits, x_duration):
       lines = [get_drive_line(q) for q in qubits]
       for amplitude in [0.1, 0.2, 0.3]:
           for line in lines:
               drive(line, square(x_duration, amplitude))

.. rust-code:: user_guide/kernels.rs
   :region: lines

**If/else** with compile-time conditions:

.. code-block:: python

   @pulse.kernel
   def conditional_pulse(qubit, use_drag, x_duration, x_sigma, x_beta):
       drive_line = get_drive_line(qubit)
       if use_drag:
           waveform = drag(x_duration, 0.3, x_sigma, x_beta)
       else:
           waveform = gaussian(x_duration, 0.3, x_sigma)
       drive(drive_line, waveform)

.. rust-code:: user_guide/kernels.rs
   :region: host_branch

**Measurement feedback**: an ``if`` on a measurement result (``if result:`` or
``if not result:``) is kept as a conditional region:

.. code-block:: python

   @pulse.kernel
   def active_reset(qubit, x_duration, x_sigma, x_beta, readout_duration):
       drive_line = get_drive_line(qubit)
       readout_line = get_readout_line(qubit)
       result = readout(readout_line, square(readout_duration, 0.05))
       sync(drive_line, readout_line)
       if result:
           x = drag(x_duration, 0.5, x_sigma, x_beta)
           drive(drive_line, x)

.. rust-code:: user_guide/kernels.rs
   :region: runtime_branch

An ``if`` on the answer of a classical call is kept the same way
(``if correction:``, ``if flip[0]:``, or the in-time flag of
``result(timeout=...)``), and ``and``, ``or`` and ``not`` combine answers
and measurement results in one condition; see :doc:`classical_calls`.

Both branches are traced, and lines and tones they rebind become the
results of the region. Both branches must continue after the ``if``. A
number the branches set differently holds, after the ``if``, the value of
the branch that ran:

.. code-block:: python

   @pulse.kernel
   def flip_on_one(qubit):
       drive_line = get_drive_line(qubit)
       readout_line = get_readout_line(qubit)
       result = readout(readout_line, square(1000, 0.05))
       sync(drive_line, readout_line)
       if result:
           amp = 0.5
       else:
           amp = 0.0
       drive(drive_line, square(40, amp))

.. rust-code:: user_guide/kernels.rs
   :region: select_amplitude

The number is one value the measurement selects. On a quantum system that takes it
at run time (an amplitude, a phase or a frequency), every op given it, or a
waveform made from it, reads that value. Otherwise, and always for a
duration or a waveform's shape, each such op runs in each branch with that
branch's value, as if it were written in both.
A classical call given the value takes its answer in each branch too,
with the ops after it up to the last that uses the answer; an op written
between them that does not use the call runs once, before the branch.
No quantum system takes a selected
value at run time yet. Either way the op waits for the measurement, and
the program schedules and simulates the same. An ``if`` is never refused for what its
branches leave on a name; using the name later may be. A name assigned in
only one branch, with no value before the ``if``, has none after it. So has
a name the branches leave values the ``if`` cannot choose between: other
Python values, qudits, and lines of different kinds that differ between the
branches (a tuple or a list one branch builds anew differs from the one the
other leaves, whatever it holds). Reading such a name after the ``if``
raises a ``CompilationError`` that names it and the line of the ``if``;
rebinding it does not, and neither does leaving it unread. Values the
branches return are read as the function returns. A name, or a place of a
list, that the branches leave on different lines of one kind holds one line
when the measurement is set and another when it is not. A use of its line
after the ``if`` (a drive or readout on it, reading its ``.tone``, a
``sync`` with another line), later in the round, in a later round of a
loop, or after the loop, raises a ``CompilationError`` that names it.
Rebinding it, reading it into a name, a list or a tuple that nothing uses
so, or a ``sync`` of it alone (which does nothing) does not. A loop around
such an ``if`` whose body binds the name before any round reads it compiles
as one loop. One whose next round would use the line before rebinding the
name, that binds the name in one branch only, or whose branches leave a
place of a list on different lines, is written out round by round when it
has at most 1,024 rounds, and refused otherwise. Compiling keeps the
branch as an ``scf.if`` on ``pulse.is_set`` (whether the readout
observed a nonzero level), whose arms yield the lines and tones they
advance; both arms start once the measurement completes, and the code after
the ``if`` waits for the longer arm. An arm cannot change a number in a list,
or a NumPy array, made before the ``if``: the code after it would read the
change for every outcome. Make the arm an array of its own
(``scaled = amps * 2``).

A condition on measurement results can be kept in a name and tested later,
once or in several ``if`` statements:

.. code-block:: python
   :class: fragment

   flip = s0 and not s1
   if flip:
       drive(drive_line, x)

.. rust-code:: user_guide/kernels.rs
   :region: both_conditions

``and``, ``or``, ``not``, a conditional expression, ``any()`` and
``all()`` of results keep their truth, whether each observed a nonzero
level, as an ``if`` tests it; ``&``, ``|``, ``^``, ``==`` and ``!=``
combine such conditions, and in ``and``, ``or`` and conditional expressions
conditions on answers of classical calls mix with them. ``if flip:`` compiles to the ifs ``if s0 and not s1:`` gives: one
``pulse.is_set`` test per readout, in the order the condition reads them,
each where the condition still depends on that readout. A kept condition is
only tested: it is not a number (``0.1 * flip`` and an amplitude or a
duration from it are a ``CompilationError``), and ``&``, ``==`` and the
other operators do not take a measurement result itself, whose level they
would compare.

.. code-block:: python
   :class: fragment

   any_set = any([s0, s1])
   both_set = all([s0, s1])
   exactly_one = any_set ^ both_set
   if exactly_one:
       drive(drive_line, x)

.. rust-code:: user_guide/kernels.rs
   :region: composed_conditions

.. lang-only:: rust

   Use ``Cond::any`` and ``Cond::all`` to combine a collection of conditions,
   or use ``&``, ``|``, ``^`` and ``!`` on a ``Cond`` expression.
   A measurement converted to ``Cond`` tests whether the observed level
   is nonzero. Use the condition directly in an ``if`` to branch once
   on its truth.

Inside an arm of an ``if`` on a result the result is known, and a test of
it there is no ``if`` of the program: the kernel goes the way Python goes.
An ``if`` / ``elif`` chain on results therefore tests each result once on
the way to an arm:

.. code-block:: python
   :class: fragment

   if s0 and s1:
       drive(drive_line, x)
   elif s0 and not s1:
       drive(drive_line, y)
   elif s0:
       drive(drive_line, z)  # no outcome reaches this arm

.. rust-code:: user_guide/kernels.rs
   :region: exhaustive_conditions

.. lang-only:: rust

   The second test of ``s1`` is inside its false arm. The kernel already
   knows that ``s1`` is false there and records only the reachable drive.

The program tests ``s0`` and, where it is set, ``s1``. No outcome reaches
the third arm, so it is not traced: its ops are not in the program, it
does not lengthen the schedule, and Python code in it does not run. The
same holds in a helper called in the arm, for a number the results chose
and for a condition kept in a name: the first arm of ``if flip:`` above
knows ``s0`` and ``s1``. Three tests stay ifs as they are written: one
whose value is used as a value (``flip = s0 and not s1``,
``amp = 0.5 if s0 else 0.0``); one in a ``for`` loop that compiles to a
loop, of a result from before the loop, since the body of such a loop is
compiled once for all its rounds; and one outside the arms of the ``if``
that tested the result (two ``if s0:`` in a row are two tests). After a
test that was settled, a ``for`` loop whose body rebinds a name of a result
while it reads another holder of that result (another name, a list, a
value the result chose) compiles to its rounds written out, not to a loop.

A number the results chose can be tested as well. Arithmetic on such
numbers gives a number with one value per combination of outcomes, and an
``if`` on it, or on a comparison of it, is evaluated for each combination
while the kernel traces:

.. code-block:: python
   :class: fragment

   lo = 1 if s0 else 0
   hi = 2 if s1 else 0
   if lo + hi == 2:
       drive(drive_line, x)

.. rust-code:: user_guide/kernels.rs
   :region: measurement_math

.. lang-only:: rust

   Use ``Chosen::map`` to apply a host function to each outcome.
   Use ``Chosen::contains`` to test the values against a slice.
   Use a ``Chosen<bool>`` directly in an ``if`` to trace the measurement
   tests needed to reach each arm.

   Inside ``#[pulse::kernel]``, use a ``match`` statement with literal
   patterns, ``|`` alternatives, and a final ``_`` arm.

This compiles to the ifs ``if not s0 and s1:`` gives. A result is not
tested where the test comes out the same whichever way it went, given the
results tested before it: ``if lo + hi >= 2:`` is ``if s1:``. No arithmetic runs with the
program; the controller tests results, as for any ``if`` on them, and the
controller program holds the same kind of condition as for
``if s0 and s1:``.

An ``if`` / ``elif`` chain or a ``match`` on such a number tests each
result once on the way to an arm, and each arm is reached by the outcomes
that give its value. A chain of eight arms on a register of three results
is eight conditional arms of three tests each, no larger than eight
separate ``if n == k:``. Inside an arm, a further test of the number, or of the
results that chose it, tests only the results the arm has not settled.

What can be written is what Python computes on each value:

- ``+``, ``-``, ``*``, ``/``, ``//``, ``%``, ``**``, unary minus, ``abs``,
  ``min``, ``max``, ``int``, ``float``, ``round``, ``divmod``, ``str``,
  ``isinstance``, pure functions such as ``math.sqrt``, the methods of the
  values (``n.bit_length()``), the six comparisons and ``is``, on ints and
  floats;
- ``&``, ``|``, ``^``, ``~``, ``<<`` and ``>>``, on ints and bools:
  ``if (lo + hi) & 2:``, ``if (lo + hi) >> 1 == 1:``. A float for any
  outcome, a negative shift count and ``~`` of a bool (which Python is
  removing; write ``not``) are a ``CompilationError``;
- ``in`` and ``not in`` against a tuple, list, set, frozenset, dict or
  range of numbers known when the kernel traces:
  ``if lo + hi in (1, 2):``. A tuple or a list may also hold such numbers
  (``if 1 in (lo, hi):``);
- ``and``, ``or`` and conditional expressions of such numbers
  (``n = (lo + hi) or 4``), and the test kept in a name, negated, or
  combined with ``and``, ``or`` and ``not``.

What is refused, each with a ``CompilationError``:

- arithmetic on a result itself (``s0 + s1``), and a test that depends on
  results and on the answer of a classical call, which is written as
  nested ifs;
- ``range()`` of such a number and indexing with it;
- such a number as a member of a set or a key of a dict, and a lookup of
  it in one (``1 in {lo, hi}``, ``table[n]``): a set and a dict find a
  member by its hash, and the number has none while the kernel traces.
  Use a tuple or a list, or an ``if`` / ``elif`` chain;
- an f-string or ``%s`` of it, which would show none of its values
  (``str(n)`` and ``format(n)`` are the text of each value), and ``type(n)``, which may be
  ``int`` for one outcome and ``float`` for another (``isinstance`` is
  tested for each value);
- an operation Python raises for, for any combination of outcomes: a
  division by zero, an overflow, a value outside a function's domain. The
  number is computed for every combination, also for one that no ``if``
  uses it for, so ``if hi and 1 / hi < 0.6:`` is refused where ``hi`` can
  be zero. The error names the kernel line and the combination, by the
  readouts' numbers;
- an integer of more than 4,194,304 bits from ``**``, ``pow()`` or ``<<``.

The bounds are on the number, not on the ``if``. A number is kept for at
most 64 combinations of the outcomes it depends on. A register of six
results has 64; so has any number computed from all combinations of six
results, even one that takes fewer values (the count of six bits that are
set takes seven). A number that few combinations tell apart depends on
more results: one set by the first of a list of results that is set
depends on up to 63. Past the limit the ``CompilationError`` has the code
``limit_exceeded``; so has one operation on three or more such numbers
that would be evaluated for more than 4,096 combinations of their values.
A test of more results is written on the results, or left to a classical
call (:doc:`classical_calls`).

A number is used where its ``if`` is. Two numbers combine when the loop or
branch that chose one is around the other's, and the result belongs to the
inner one; numbers chosen in two loops that are not one inside the other,
or a number used after the loop that chose it, are a ``CompilationError``,
also where a tuple, a list or a conditional expression holds them.

Python Inside Kernels
---------------------

Besides the control flow above, a kernel body may use:

- list, dictionary and set comprehensions, nested and filtered ones too, and
  set displays such as ``{8, 16}``. A comprehension is unrolled while
  tracing like the ``for`` loop it stands for, so
  ``[get_drive_line(q) for q in qubits]`` builds a list of lines and
  ``[readout(r, wf) for _ in range(12)]`` a list of results.
- generator expressions, such as ``sum(a for a in amps)``,
  ``next(a for a in amps if a > 0.1)`` or
  ``sync(*(lines[i] for i in active))``. A generator expression runs to
  the end where it is written, as a list comprehension would, so pulses
  it emits are emitted there, in order, even if what consumes it stops
  early, as ``any()`` does.
- starred assignment, such as ``first, *rest = lines``, and slice
  assignment, such as ``xs[1:3] = ys``.
- ``assert`` and ``raise`` for checks while tracing: a failing
  ``assert n > 0, "msg"`` raises ``CompilationError("assertion failed in
  kernel: msg")``.
- ``sync()`` over lines, lists or tuples of lines, nested too:
  ``sync(lines)`` and ``sync([d0, d1], d2)`` synchronize every line they
  hold.
- calls with ``*args`` and ``**kwargs``, unpacked while tracing, so
  ``sync(*lines)`` synchronizes a list of lines built in a loop and
  ``helper(d, **opts)`` passes a dictionary of options.
- lines and tones kept in any container: a list of lines, a dictionary or
  nested lists. A qudit has one drive and one readout line, so an operation
  always uses the line, and its tone, as they are now, whichever copy of
  them the kernel passes. ``append``, ``insert``, ``extend``, ``pop``,
  ``remove`` and ``del xs[i]`` work on lists of lines.

.. lang-only:: rust

   Use ``assert!(n > 0, "invalid count: {n}")`` inside a ``#[kernel]``
   function to check a host value during recording. A failed assertion
   returns a compilation diagnostic with the formatted message and source
   location of the check.

   Use ``sync(&mut pulse::lines![[&mut d0, &mut d1], (&mut d2,)])?``
   to synchronize a nested group of line references in order.

   Fetch a line inside an arm when only that arm uses it. Fetch a shared
   line before the branch so both arms can update its timing and tone state.

A ``float`` argument stays a runtime parameter, compiled once for every
value, through ``+``, ``-``, ``*``, ``/`` and negation, including as the length
of a ``wait`` or of a waveform (see :ref:`wait-lengths` and
:ref:`waveform-lengths`). Any other use that needs its value while tracing,
such as ``abs``, ``min``, ``math.sin``, ``//``, ``%``, ``**``, a comparison, a
``range`` bound, a set member, a dict key or the length of a ``custom``
waveform, makes it static, so each new value compiles the kernel again. The
first such use warns once per kernel and argument with a
``cudaq_pulse.PulseWarning`` (also a ``RuntimeWarning``)
that names the argument, the operation and the kernel line, and suggests
computing the value on the host, annotating the argument as ``int``, or
giving it a fixed value;
``warnings.filterwarnings("error", category=cudaq_pulse.PulseWarning)``
makes it an error.

.. _wait-lengths:

Wait lengths
~~~~~~~~~~~~

.. lang-only:: rust

   ``variable_wait`` takes an expression in program cycles. Multiply the
   time in nanoseconds by the target's clock in GHz before recording it.

A ``wait`` whose length is computed from ``float`` arguments keeps them
runtime parameters, so a sweep over a delay compiles once:

.. code-block:: python

   import numpy as np

   @pulse.kernel
   def echo(qubit, tau: float, x_duration, x_sigma, x_beta, readout_duration):
       d = get_drive_line(qubit)
       r = get_readout_line(qubit)
       x90 = drag(x_duration, 0.25, x_sigma, x_beta)
       x180 = drag(x_duration, 0.5, x_sigma, x_beta)
       drive(d, x90)
       wait(d, tau / 2 * pulse.ns)
       drive(d, x180)
       wait(d, tau / 2 * pulse.ns)
       drive(d, x90)
       sync(d, r)
       readout(r, square(readout_duration, 0.05))

   q = qs.qudits[0]
   x_beta = 0.25 * pulse.ns
   compiled_echo = pulse.compile(echo)
   for tau in np.linspace(0, 10_000, 1000):  # nanoseconds
       # one compilation for the whole sweep
       compiled_echo.lower(q, tau, x_duration, x_sigma, x_beta, readout_duration)

.. rust-code:: user_guide/kernels.rs
   :region: parametric_wait

.. themed-figure:: figures/runtime_wait.svg
   :alt: Three timelines of the echo kernel on a drive and a readout line, one per call of the compiled kernel: an x90 pulse, a wait, an x180 pulse, a wait, an x90 pulse, then the start of the 500 ns readout, which runs past the right edge at 325 ns. tau = 0 ns: no wait, readout from 60 ns; tau = 100.1 ns: two waits of 50 ns, readout from 160 ns; tau = 200.2 ns: two waits of 100 ns, readout from 260 ns. The x180 pulse's Q quadrature is drawn dashed.
   :width: 100%

   Three calls of ``compiled_echo`` from the sweep. Each wait is half of
   ``tau``, rounded to a clock cycle (half a nanosecond here); the readout
   runs past the right edge. Dashed blue is a pulse's Q quadrature.

- Each call computes the length from its values, in clock cycles (here
  nanoseconds times ``qs.clock_ghz``), and rounds it to the nearest cycle,
  ties up (``floor(x + 0.5)``): 99.5 cycles is 100, 99.49 is 99.
- The call's schedule is exactly that of the kernel compiled with that
  length: ``sync``, ALAP and ASAP placement, loops, branches and called
  kernels see the rounded length, and other lines are not held back by the
  wait. ``lower()`` only binds the values; the schedule, ``mlir()`` and the
  simulation of a call come from the module scheduled again with its
  lengths, which takes tens of microseconds, not a compile: such a call is
  ``rescheduled``. Its other values (amplitudes, phases, frequencies) never
  change what the program holds -- its ops, its lines and its times depend
  on the kernel's code and its lengths only (a value that could fold an op
  away is put in once the program is scheduled): two drives whose amplitudes come out equal stay
  two, and a phase change by 0 stays a change. The module scheduled for a
  call's lengths is kept once a second call comes with them, for the latest
  64 lengths (fewer for a large program): a later call with them that changes only other values takes
  it and is not scheduled again; what
  needs its values (an export, ``mlir()``, a simulation) puts them into the
  kept module. A waveform's length is kept the same way.
- ``wait(line, length, bounds=(lowest, highest))`` bounds the length, in
  cycles or as times; ``highest`` may be ``None``, and without ``bounds`` the length
  only has to be non-negative. A call whose length is not finite, is
  negative or falls outside the bounds raises ``ValueError`` naming the
  kernel, the expression and the value, before anything runs.

.. lang-only:: rust

   Use ``variable_wait(&mut line, length, lowest, Some(highest))``
   for a bounded runtime wait. For a waveform length in cycles, pass
   ``(length + 0.5).cast(NumericType::I64)`` to the waveform constructor.

- Without values (``pulse.compile(k, quantum_system=qs).schedule`` of a kernel that
  only has float parameters, or ``scheduled.generic``) the module is scheduled
  with every such wait at its lowest length, 0 unless ``bounds`` says
  otherwise.
- A length that needs more than arithmetic (``int(tau)``, ``tau // 2``,
  ``round(tau)``) still makes the parameter static, with the warning.
  A literal or static length is not rounded: it must be an ``int`` or a
  time that is a whole number of cycles (see :ref:`durations`), and
  ``bounds`` checks it while tracing.

.. _waveform-lengths:

Waveform lengths
~~~~~~~~~~~~~~~~

A waveform whose length is computed from ``float`` arguments keeps them
runtime parameters too: ``square``, ``gaussian``, ``drag``, ``cosine``,
``tanh_ramp`` and ``gaussian_square`` (its length and its flat top). A sweep
over a pulse's length compiles once, and each new length only schedules the
program again, as a wait's does:

.. code-block:: python

   @pulse.kernel
   def flux_step(q, length: float, amplitude: float):
       d = get_drive_line(q)
       c = get_coupling_line(q)
       drive(d, drag(40, 0.3, 10, 0.0))
       sync(d, c)
       drive(c, square(length * pulse.ns, amplitude))
       sync(d, c)
       drive(d, drag(40, 0.3, 10, 0.0))

   call = pulse.compile(flux_step).lower(q, 60.0, 0.1)
   longer = call.rebind({"length": 68.0})
   print([(e.start_cycles, e.duration_cycles) for e in longer.schedule])

.. rust-code:: user_guide/kernels.rs
   :region: parametric_pulse

.. code-block:: text
   :class: output

   [(0, 40), (40, 136), (176, 40)]

.. lang-only:: rust

   The example gives lengths that convert to whole cycles. Multiply the
   nanoseconds by the clock in GHz, then cast the width to ``I64``. Lower
   the same compiled kernel with the new length to get its updated schedule.

- The call's program is the program of the kernel with that length written
  in: the same schedule, export and simulation, under every schedule policy,
  with loops kept as loops, pulses in the arms of an ``if`` on a
  measurement and line delays. Under the limits of a control system each
  call's program is checked against them with the call's values, as a
  wait's is: ``lower``, ``rebind`` and ``generic.bind`` refuse the same
  calls, with an error that names the limit.
- Each call checks the length as a compile with it would: a whole number of
  clock cycles (``60.25 * pulse.ns`` is 120.5 cycles at 2 GHz and is
  refused), at least 1 cycle and at most 2**53; for ``gaussian_square``, a
  flat top shorter than the length by an even number of cycles, so that its
  two edges are equal. A call's length is computed in floats, so a length
  within 1e-9 of a cycle of a whole number of cycles (and, past a million
  cycles, within the float's own rounding) is that number, where a compile
  with the length written in allows only the float's rounding. A call that
  breaks one raises ``InvalidValueError`` naming the kernel, the waveform
  and the value, before anything runs.
- A length that needs more than arithmetic (``length // 2``,
  ``int(length)``) still makes the parameter static, with the warning; so
  does the length of ``custom``, whose samples are made while tracing.
- Under ``replace_idle``, whose idle windows are read from a schedule, and
  on a controller that spaces the updates of its buses (``space_updates``),
  whose compile spaces the schedule it makes, a float that sets a
  waveform's length is static as before: each new value compiles the kernel
  again, with the warning.

A float argument of a call is a number: a NaN given to ``k(...)``,
``lower(...)`` or ``bind(...)`` raises ``InvalidValueError`` (a
``ValueError``) naming the argument when it is bound, and an infinity
does where the program is used (run, simulated, exported or printed).
NaN in classical data is allowed (see :doc:`classical_calls`).

Operations check their arguments when they are traced. Passing a tone
where a line belongs, a number where a waveform belongs, or a readout line
to ``drive`` raises a ``CompilationError`` that names the operation and
the argument, such as ``drive(): argument 1 must be a drive line, got a
tone``, before any MLIR is built.

An error raised while a kernel is traced carries a note with the kernel
source lines that led to it, as a traceback shows them: the line in the
kernel and, for an error inside a helper, the helper's line. A misspelled
operation or attribute gets a suggestion, as in ``unknown pulse op:
drvie; did you mean drive()?``. The kernel language is in
``cudaq_pulse.ops``, so ``pulse.drive(...)`` fails with a message that says
to write ``drive(...)`` or ``pulse.ops.drive(...)``.

Unsupported Patterns
--------------------

The following Python constructs are **not** supported inside kernels
and will raise ``CompilationError``:

- ``while`` loops
- Lambdas and function definitions inside the kernel body; define the
  function at module level, where it is inlined
- Generator functions (``yield``)
- ``try`` / ``except`` and ``with`` blocks
- ``match`` with sequence, mapping or class patterns (literal and ``|``
  patterns work)
- Assignments to globals, to ``nonlocal`` variables
  and to attributes (``obj.x = ...``), class
  definitions, ``async`` code and star imports
- ``globals()``, ``locals()``, ``vars()`` and ``dir()`` without an argument,
  and ``eval`` and ``exec`` without a namespace; read each name itself, or
  pass the names the source reads, as in ``eval(source, {"x": x})``
- Ordering comparisons (``<``, ``>``, ``<=``, ``>=``) of measurement
  results or boolean answers, which are known only when the program runs;
  combine them with ``and``, ``or`` and ``not``

The error names the construct and, where there is one, what to write
instead.

Kernels may read globals and variables captured from an enclosing scope; a
change to one is seen on the next call. Calls to ``cudaq_pulse`` ops are
emitted as IR. Other kernels, and helper functions that take IR values, call
``cudaq_pulse`` ops or call a kernel, are inlined, inside loops too. So are
methods of helper objects and ``functools.partial`` objects of such
functions, and helpers wrapped by a decorator: the wrapper is inlined, and it
calls the original. Helpers bind their arguments as Python does, including
default, keyword-only, ``*args`` and ``**kwargs`` parameters. Any other
Python call, such as ``math.sin`` or ``len``, is evaluated at trace time on
concrete values; if one of them calls a ``cudaq_pulse`` op, say through
``map``, the error names the op and the call.

.. lang-only:: rust

   A recorded kernel keeps the host values it used when it was built.
   Pass changing host inputs as a ``Static<T>`` key to ``StaticKernelCache`` to
   record and compile a specialization for each distinct key. Include every
   host value that affects the recording, and use float bits if signed zero
   distinguishes two values. Runtime parameters still bind when you lower the
   compiled kernel. ``cache_info()`` reports activity and ``cache_clear()``
   releases the cached compilations while retaining the running totals.
   Key an individual table lookup on the entry the kernel uses. If the
   recording depends on a table's iteration order, include that order in its
   key. Use ``Kernel::rebuild`` to record fresh captures for the same target,
   and use a separate cache for each target when a captured qudit can come
   from different systems.
