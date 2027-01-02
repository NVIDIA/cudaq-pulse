..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _classical-calls-at-qpu-runtime:

Call Classical Code During a Shot
=================================

.. meta::
   :description: Call classical code during a shot: decoders, estimators and calibration services on a GPU, host or FPGA, with request and answer timed in the schedule.

``classical`` is a classical real-time dialect for co-processing at QPU
runtime. A pulse program calls GPU, host or FPGA services while the QPU runs:
a decoder turns syndromes into corrections, an estimator turns outcomes into
the next pulse parameters, a calibration service updates a frequency. The
answer is used later in the same shot, to set an amplitude, a phase, a
frequency, the length of a wait or the branch taken.

A call is two timed events. The request is *submitted* on a link, and the
answer is *taken* where the program needs it. The scheduler budgets the
function's worst-case latency between them, so pulses that depend on the
answer start after it is due and pulses that do not are not delayed. It
reports, for every call, how much slack the answer has.

``examples/19_classical_calls.py`` uses everything on this page end to end,
and ``examples/20_adaptive_calibration.py`` calibrates against a drifting
quantum system with the estimators described under "Calibrating while the QPU runs";
see :doc:`../examples`.

Declaring a function
--------------------

``@pulse.classical`` declares a function from its body: the type hints of its
parameters and result say what it takes and returns, and the options give
its latency and the link its requests travel on. The body is the reference
implementation: simulation and emulation run it in place of the service.

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.classical(
       min_latency_ns=3000,
       nominal_latency_ns=3500,
       max_latency_ns=4500,
       link="gpu",
   )
   def decode(syndrome: pulse.Bits) -> bool:
       return bool(syndrome[0])

.. rust-code:: user_guide/classical_calls.rs
   :region: declare

.. lang-only:: rust

   The Rust example declares the wire types and link index directly. A
   declaration gives the scheduler the service's latency and result shape.

A parameter is one of:

- ``pulse.Bits``: measurement results read as bits, as in ``decode.submit([m])``;
- ``list[int]``: measurement results read as levels (``0``, ``1``, ``2``, ...
  for a qudit), or a list of integers;
- ``list[complex]``: the IQ points of readouts, or ``complex`` for one, with I
  as the real part and Q as the imaginary part;
- ``float``, ``int`` or ``list[float]``.

A result is ``float``, ``int``, ``bool``, ``pulse.Bits``, ``list[float]``,
``list[int]``, a tuple of them, or ``None``. A ``bool`` or ``pulse.Bits``
result gives values a branch can test. NaN values in classical data pass
through as they are and are not rejected: a ``float`` argument or answer may
be NaN, as an estimator's state is before it has a cost (see "Calibrating
while the QPU runs").

**List lengths.** A list parameter takes its length from the call. A
function called with lists of two lengths has two *versions*, each with its
own schema, named by its lengths: ``flip.submit([m0, m1, m2])`` and
``flip.submit([m0])`` call ``flip__3`` and ``flip__1``. A call record or
report row gives both names: ``call.function`` is ``"flip"`` and
``call.compiled_name`` is ``"flip__3"``, and the call manifest lists every
version with its dispatch key and layout. The length of a list result is read from
the body, for each version:

.. code-block:: python
   :class: fragment

   @pulse.classical(max_latency_ns=100)
   def flip(outcomes: pulse.Bits) -> pulse.Bits:
       return [b ^ 1 for b in outcomes]  # flip__3 answers with 3 bits

.. rust-code:: user_guide/classical_calls.rs
   :region: variable_signature

Lengths are read from the function's bytecode, not its source: from
slices, concatenation, comprehensions, ``for`` loops, ``while`` loops the
lengths end, branches the lengths decide, a table of equal-length lists, and
counts that cancel (the set bits of a ``pulse.Bits`` and the items a
comprehension keeps, padded back to an input's length), and through the
plain Python functions the body calls (a function that calls itself is not
followed). Where the values
decide it (a comprehension with a condition, a ``while`` loop the values
end, two returns of different lengths), compiling says so and names the
line; return a fixed maximum and a count instead (``positions = [0] *
len(syndrome)``, fill the first ``count`` items, ``return count,
positions``). ``flip.specialize(outcomes=3)`` is the version of one length,
for ``wire.schema``, ``wire.native`` or ``processor.usage``.

**Fixed lengths.** Where one size is wanted, the signature states it with
``pulse.Length`` (``typing.Annotated``, so checkers read the type inside
it); the function then has one version, named as declared:

.. code-block:: python
   :class: fragment

   @pulse.classical(max_latency_ns=4500, link="gpu")
   def frozen(
       syndromes: pulse.Length[pulse.Bits, 24],
       counts: pulse.Length[list[int], 4],
   ) -> pulse.Length[pulse.Bits, 4]:
       return [syndromes[i] ^ syndromes[i + 1] for i in range(4)]

.. rust-code:: user_guide/classical_calls.rs
   :region: fixed_signature

``pulse.Length[pulse.Bits, 24]`` takes 24 bits, and a call with another
length is a compile error that names the size: ``frozen.submit():
'syndromes' takes 24 bits (pulse.Length[pulse.Bits, 24]), got 23``. In a
fixed-size signature ``pulse.Bits`` takes measurement outcomes and
``list[int]`` plain numbers. A length is a positive whole number; a list
result without one takes its length from the body, per version. Functions
whose lengths come from their calls need none of this.

.. lang-only:: rust

   Declare a ``ClassicalFunction`` for each compiled signature. A
   mismatched argument length reports the function, argument position,
   declared wire type, and supplied count. A callback list with the wrong
   length identifies the compiled function and result field.

   ``HostFunction::fixed`` fills in the wire signature from the callback's
   Rust types. This callback takes 24 packed bits and four signed 32-bit
   integers in a tuple and returns four packed bits. ``Length<T, N>`` is
   an array with ``N`` elements. A runtime integer can determine the
   contents of this array, while the return type fixes its length. Use
   ``frozen.declaration()`` in a kernel and ``frozen.wire_handler()`` when
   registering it for simulation or emulation.

**Dispatch keys.** Each request carries the key its service is registered
under: the 32-bit FNV-1a hash of the compiled name
(``classical.dispatch_key("flip__3")``), the hash CUDA-Q Realtime registers
handlers by. ``call.dispatch_key`` gives it next to ``call.compiled_name``,
and the call manifest's ``"dispatch_key"``. A controller whose firmware
fixes the keys of the functions it runs lists them by name in its
description's ``dispatch_keys``; every function on its links must be
listed, with a fixed size, and the manifest marks each such entry with
``"dispatch_key_fixed_by"``. Two names of one program that hash to one key
on one link are a compile error that asks to rename one; the keys of
CUDA-Q QEC's decoding-server messages are reserved for its decoder calls
(below).

The hints are read when a program that calls the function is first
compiled, and a mistake in them is raised there, naming the function. The
body is a ``def``: a lambda has no hints.

**External functions.** ``pulse.classical.external`` declares a function
that is served elsewhere. Its stub is a declaration: the hints give its
schema, and the body, which never runs, is a placeholder for its result
that gives the result's shape:

.. code-block:: python
   :class: fragment

   @pulse.classical.external(max_latency_ns=50, link="feedback")
   def table(index: pulse.Length[pulse.Bits, 3]) -> float:
       return float()

   @pulse.classical.external(max_latency_ns=4500, link="gpu")
   def decode(syndrome: pulse.Bits) -> tuple[float, pulse.Bits]:
       return (float(), syndrome[:2])

   @pulse.classical.external(max_latency_ns=4500, link="gpu")
   def echo(outcomes: pulse.Bits) -> pulse.Bits:
       return outcomes

.. rust-code:: user_guide/classical_calls.rs
   :region: external

A placeholder is a value of the result's type: ``float()``, ``int()``,
``pulse.Bits()`` (an empty list, for a result whose length the signature
states), an input or a slice of one. A ``None`` result needs no return.
mypy and pyright check these bodies like any other. A list parameter of no
stated length works as for ``pulse.classical``: ``decode`` called with 6 and
with 8 bits is two versions, ``decode__6`` and ``decode__8``, each served
under its own id and listed in the manifest with its layout. A service that
takes one size is declared with it, as ``table`` is. Calling an external
function in Python is an error that says to give it a handler.

The latency has a minimum, a nominal value and a maximum. The scheduler
budgets the maximum.
In simulation, the answer of a call taken with a timeout is in time
with the probability that a triangular distribution over ``[min, max]``,
with its mode at the nominal value, gives the timeout;
without shots and without ``latency_branching=True``, it is in time when the nominal value is.
Emulation does not read these values:
an answer's latency there is the transport's and the service's, as below. ``latency_mode``
chooses what happens when an answer could be late: ``"bounded"`` (the
default) trusts the maximum, ``"timeout"`` gives up after ``timeout_ns``, and
``"blocking"`` stops the lines that wait for the answer until it arrives
(see the barriers below). ``submit="lazy"``
sends a request as late as the budget allows rather than as soon as its
arguments are ready, and ``deadline_ns`` bounds how long after its submission
an answer may be due. ``reaction_deadline_ns`` bounds how long after the
readouts a request carries its answer may be due: the whole reaction, from the end of
the measurement through queueing, the link and ``max_latency_ns`` to the
answer being usable. Compiling fails if any execution of a call exceeds it,
with the iteration, the slack and what to change.

.. code-block:: python

   @pulse.classical(max_latency_ns=800, reaction_deadline_ns=1500, link="feedback")
   def correct(syndrome: pulse.Length[pulse.Bits, 8]) -> pulse.Length[pulse.Bits, 8]:
       ...

.. rust-code:: user_guide/classical_calls.rs
   :region: deadline

A call that carries no readout reacts from its submission. Waits between the
readouts and the submission whose length is known only when the program runs
count at their highest length.

Outside a kernel, calling the function runs its body, and ``fn.submit(...)``
returns an answer whose ``result()`` is ready at once. Between-shot code can
use the same functions as kernels.

Links
-----

A link is a path to a classical service with a cost: a fixed time per
request, a bandwidth, a feedback time from an answer arriving to a pulse
using it, a number of requests it holds at once and the largest request it
takes. They belong to the control system, by name:

.. code-block:: python
   :class: fragment

   from cudaq_pulse.classical import Link

   control_system = pulse.ControlSystem(
       links={
           "gpu": Link(fixed_ns=100, bytes_per_ns=10, feedback_ns=50),
           "controller": Link(fixed_ns=4, feedback_ns=8, slots=4),
       }
   )
   scheduled = pulse.compile(kernel, quantum_system=qs, control_system=control_system).lower(q)

.. rust-code:: user_guide/classical_calls.rs
   :region: links

A function's ``link=`` names a link of the control system, or gives a link
id: the link's position, so the first is link 0, the default. A link id the
system does not list gets ``Link()``; compiling a function that names a link
the control system does not have is an error. A control system without
controllers, as here, states only its links and lanes: nothing checks what a
controller can play.

Calling from a kernel
---------------------

In a kernel, ``fn.submit(...)`` sends the request and returns a future, and
``future.result()`` takes the answer:

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def feed_forward(q):
       d = get_drive_line(q)
       r = get_readout_line(q)
       readout_time = 500 * pulse.ns
       decode_deadline = 4 * pulse.us
       pi_time = 20 * pulse.ns
       pi_amplitude = 0.16  # square(pi_time, pi_amplitude) is a pi pulse
       m = readout(r, square(readout_time, 0.05))
       in_time, correction = decode.submit([m]).result(timeout=decode_deadline)
       sync(d, r)
       if in_time:
           if correction:
               drive(d, square(pi_time, pi_amplitude))
       else:
           if m:
               drive(d, square(pi_time, pi_amplitude))

.. rust-code:: user_guide/classical_calls.rs
   :region: feed_forward

With ``timeout`` the result starts with a flag that is true when the
answer came in time; the other values are zero when it did not, and the
program takes its fallback. ``timeout`` is a time such as ``4 * pulse.us``,
or a number of nanoseconds, of whole program cycles,
which converts once when the kernel compiles. A future is taken in the loop iteration that
submitted it. It may be passed to a kernel the program calls, or returned
from one, and taken there; an answer taken inside a kernel called with its
own ``schedule=`` is used only inside it, so return the future instead when
the caller needs the answer. Answers may be carried from one iteration to
the next, as an estimator's state is.

A wait may take its length from an answer, between bounds. An answer is a
plain number, a number of cycles; multiply it by a unit for an answer in
nanoseconds:

.. code-block:: python
   :class: fragment

   shortest_wait = 100 * pulse.ns
   longest_wait = 20 * pulse.us
   alpha, beta, tau = update_t1.submit([m], alpha, beta, tau).result()
   wait(d, tau * pulse.ns, bounds=(shortest_wait, longest_wait))

.. rust-code:: user_guide/classical_calls.rs
   :region: variable_wait

Such a variable wait is a barrier for the lines that depend on it, and it
opens a new *segment* for them. The static schedule places it at its lower
bound, and what follows it on those lines shifts by the wait's actual length,
which is clamped to the bounds. ``ScheduledKernel.segments()`` lists the segments, and
``ScheduledKernel.timing`` each such wait once, with its kernel line and the
lines that move with it (see :doc:`timing`). A
variable wait may not be inside a ``schedule_block`` or a branch; a blocking
wait is a barrier in the same way.

A barrier holds back the lines of its *timeline*: lines share one when one
waits for the other, through a ``sync`` naming both, a measurement or an
answer used on both, a branch on one around the other, a tone or a value
carried between them, or a kernel with its own ``schedule=`` that plays on
both. They sync before the barrier; lines on other timelines keep their time,
so qubits that wait on answers of their own run side by side. Timelines also
merge where their schedules could not move independently: when a link has
fewer slots than the timelines that use it, under ``rcp`` and ``alap_rcp``
when there are more lines than lanes, and for a blocking wait whose answer
nothing uses, which holds back every line. Timelines that share a link each
get a share of its slots and budget each request as sent after the others',
so a request on a shared link is due a few cycles later than alone.

A length may also add ``float`` kernel parameters to an answer, as in
``wait(d, (answer + tau) * pulse.ns, bounds=(4 * pulse.ns, 500 * pulse.ns))``. The kernel still compiles once:
``tau`` is taken when the kernel is called, and each call checks that the
length with its answers taken as 0 (here ``tau``) is finite and at most the
upper bound, raising ``ValueError`` otherwise; it may be below the lower
bound, since the answer adds to it. The wait stays a barrier, and its whole
length is clamped to the bounds at run time.

Scheduling and the report
-------------------------

Every schedule (``asap``, ``alap``, ``rcp``, ``alap_rcp``) places calls the
same way:

- A request is submitted once its arguments are ready (eager, the default)
  or as late as the budget allows (lazy). It holds its link for
  ``fixed_ns + bytes / bytes_per_ns``, and for at least one clock cycle
  (0.5 ns on a 2 GHz clock, for a link that declares neither), and a link
  holds ``slots``
  requests at once: one more waits until a slot is free, so a program never
  fails for having too many requests in flight. A request holds its slot
  from its submission until its answer is due, whenever the kernel takes
  the answer. Where a controller starts operations only every few program
  cycles (a clock slower than the program's, or ``cycles_per_timestep``),
  a request starts on a timestep of every controller: the least common
  multiple of their timesteps, so each controller's export starts it at the
  same instant.
- Its answer is due after the budget: the maximum latency (or the timeout),
  plus the link's feedback time.
- An operation whose amplitude, phase, frequency, duration or branch
  condition comes from the answer starts no earlier than that.
- A kernel called with its own ``schedule=`` keeps its calls where its own
  schedule puts them, eager submissions included, and moves with them: it
  is placed where its requests fit the slots its caller's requests leave.
- A blocking wait, like a variable wait, starts once every line of its
  timeline is done.

``ScheduledKernel.classical_report()`` gives one ``ClassicalCall`` per execution of a
call, in clock cycles: when it is submitted (``submit_cycles``), when its answer
is due (``due_cycles``) and taken, the first operation that uses it, its slack
(``slack_cycles``, how much later the answer could arrive without delaying a
pulse) and, with ``deadline_ns``, how far inside its deadline it is.
``exposed_cycles`` is how long the first use waits for the answer beyond when it
could start anyway: after its line is free and after the readout resonator
has depleted (``PhysicalQudit.depletion_ns``, from its ``DispersiveReadout``'s
``depletion_ns`` or ``linewidth_hz``). The rest of the budget, ``hidden_cycles``, overlaps
work that had to happen anyway, so a latency within the depletion time costs
nothing. The
timeline (``ScheduledKernel.timeline()``) draws each link as a row of its own,
labelled with its name. For a per-controller link, each instance in use gets
its own row, such as ``link decoder@0`` for controller 0.

.. themed-figure:: figures/call_submit_take.svg
   :alt: Timeline of feed_forward on a drive line, a readout line and the gpu link. The readout ends at 500 ns and decode is submitted then; the request holds the link for 102.5 ns, the answer has a timeout of 4000 ns and 50 ns of feedback, and it is due at 4652.5 ns, 4152.5 ns after its submission, where the correction pulse starts, dashed because it plays only on some outcomes. A second panel shows 4502.5 to 4722.5 ns closer: the end of the timeout, the feedback and the pulse.
   :width: 100%

   ``feed_forward`` of `Calling from a kernel`_, compiled with the ``gpu``
   link of `Links`_. The request is submitted when the readout ends and
   holds the link; the answer is due after the timeout and the link's
   feedback time, and the correction, dashed because it plays only on some
   outcomes, starts then. The time at the right of the link's row is from
   the submission to the answer. The lower panel shows the shaded end of
   the upper one.

After scheduling, ``pulse-classical-check`` verifies that every request and
answer fits its link's slots, that deadlines and reaction times hold, that no
answer is taken before it is due, that no link holds more requests than
``slots``, and that the submissions on a link go out one after
another, in program order.

Simulation
----------

``pulse.simulate`` runs a program with calls per measurement path. When a
call is due, its handler runs on the path's outcomes and numbers, the answer
is bound, and the path is scheduled again, so variable waits take their
actual lengths on each path. Branches share the state rather than copying
it.

.. code-block:: python
   :class: fragment

   result = pulse.simulate(scheduled, initial_state=plus, latency_branching=True)
   for branch in result.branches:
       print(branch.levels, branch.probability, branch.answers("decode"))

.. rust-code:: user_guide/classical_calls.rs
   :region: simulate_timeout

.. rust-output::

   [0] 0.416667 Some(false)
   [0] 0.083333 None
   [1] 0.416667 Some(true)
   [1] 0.083333 None

- ``handlers={"decode": fn}`` replaces a function's body in every version
  of it, or provides one for a function declared with
  ``pulse.classical.external``; a handler named by a version, such as
  ``"flip__3"``, serves that version only. Each answer's list lengths are
  checked every time a body or handler runs, in simulation and emulation
  (compiled controller code is not checked):
  ``decode_surface returned 3 bits; its result is pulse.Length[pulse.Bits,
  2]``.
  So are the values of an ``int`` or ``list[int]`` result: a whole float such
  as ``2.0`` is taken as the integer, and any other float is an error.
- ``latency_branching=True`` branches a timeout on whether the answer came
  in time, with the probability of the latency model; with ``shots_count`` that
  outcome is sampled.
- ``readout="model"`` reports outcomes through each qudit's confusion
  matrix; ``"model_with_decay"`` reports the same, and differs in the IQ
  points below.
  Calls and branches see the reported outcome; the state is projected on the
  true one, which ``result.true_records`` holds for each shot.
- A function that takes IQ points (``complex`` or ``list[complex]``) gets
  them synthesized per shot from a
  dispersive readout model, from the frequency of each readout's tone and
  the amplitude of its pulse. The true level is taken at the end of the
  readout, after any relaxation in it; a point is drawn at the level the
  readout starts at, inferred from the populations of all simulated levels
  at its end (a qutrit that ends at ``|0>`` may have started at ``|2>``),
  with the default ``readout="ideal"`` as with the others. With
  ``"model_with_decay"`` a qubit that relaxed during the readout holds the
  field of each level it passed through until it changed, ringing towards
  the next level's. A point holds each level at
  most once in the readout: exact without thermal population, and with one
  it misses a qubit that was excited and relaxed again during the readout,
  which matters only for a readout long against T1 (off by 0.095 of the
  separation of ``|0>`` and ``|1>`` for a 2 us readout at T1 = 0.3 us and
  thermal population 0.15, by 0.005 at T1 = 3 us). It needs
  ``shots_count``.
  The model reads each qubit's ``DispersiveReadout`` and its ``READOUT``
  calibration (a ``ReadoutPulse``): it puts the resonator at the readout's
  ``frequency_hz`` (without one every tone is on resonance) and drives it
  with the pulse's envelope, an envelope of 1 holding the readout's
  ``photons_at_unit_amplitude`` midway between the pulled frequencies.
  Left out, those are ``4 / A**2`` of the calibration's ``amplitude`` A
  (1.0 when it publishes none), so the calibrated readout holds 4 photons
  and one at a tenth of its amplitude a hundredth of them. The resonator rings up while the
  pulse drives it and down after, and the receiver integrates what it hears
  over the window: a readout's starts with its pulse and lasts the
  calibration's ``integration_ns`` (else the pulse's length); an
  ``acquire``'s starts at its offset from its probe and is weighted by its
  weights, whose size scales the point and its noise alike. The receiver
  hears the resonator the readout's ``delay_ns`` late and turns every point
  by its ``phase_rad``; a ``shift_phase`` of the readout's tone before the
  readout turns the signal and the receiver's reference alike, and so no
  point. A tone frequency or amplitude it
  needs and cannot compute where the readout plays (from constants, float
  arguments and earlier answers; an amplitude only of a built-in waveform)
  is ``UnsupportedError``.
- Each of ``result.branches`` lists its path's ``calls``: the function's
  name and its version's (``function``, ``compiled_name``), inputs, answer,
  and whether it came in time; ``branch.answers("decode")`` gives the
  answers of one function, in call order, and
  ``result.postselect(lambda b: b.answers("decode")[-1])`` the result over
  the branches whose last answer is true, with the fraction it kept in
  ``acceptance``.

.. lang-only:: rust

   For an IQ-valued argument, set ``SimOptions::iq_callbacks`` to the
   resonator and receiver models for the source carriers, choose
   ``BranchCoverage::Sampled``, and supply a positive shot count. The handler
   receives the interleaved I and Q components as ``Value::F32``.

   Set ``SimOptions::retain_callback_iq`` to keep the pairs supplied to the
   handler. ``result.callback_iq()`` returns one row per reported and true
   shot record. Each row identifies its branch and each pair identifies its
   source measurement, call, and input offset. Repeated readings and late
   calls retain their arguments. Postselection keeps the rows for the
   selected branches, including when different replies share the same
   reported and true levels.

A whole program with unanswered calls does not lower to LLVM:
``ScheduledKernel.mlir("llvm")`` points to ``pulse.simulate``, which lowers the
program one interval between answers at a time, with the answers bound, on the
CPU or the GPU.

``quantum_system=`` simulates another quantum system than the one the program
was compiled for, keeping the program as compiled: its qudits' frequencies,
T1, T2, drive strength and readout parameters apply. A program compiled from
an estimate is simulated this way on a quantum system that drifts (see
below).

Native handlers
---------------

``cudaq_pulse.classical.wire`` encodes requests and answers in the CUDA-Q
real-time format: a 24-byte header, then the arguments packed by type.
``wire.native(library, symbol, fn)`` makes a handler from a C function with
the CUDA-Q host-call signature, ``void handler(const void *request, void
*answer, size_t slot_bytes)``, so the same compiled handler serves
simulation, emulation and a real dispatcher.

Encode a request with the function's declared signature, then decode it
with the same signature.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.classical import wire

   @pulse.classical(max_latency_ns=0)
   def scale(value: float) -> float:
       return 2 * value

   packet = wire.encode_request(scale, [0.5], request_id=7)
   request_id, timestamp, arguments = wire.decode_request(scale, packet)
   assert (request_id, timestamp, arguments) == (7, 0, [0.5])

.. rust-code:: user_guide/classical_calls.rs
   :region: wire_request

The native handler uses a resolved signature. This fixture's ``parity``
symbol takes four packed bits and returns one bit.

.. code-block:: python
   :class: fragment

   import cudaq_pulse as pulse
   from cudaq_pulse.classical import wire

   @pulse.classical(max_latency_ns=0)
   def parity(bits: pulse.Bits) -> pulse.Bits:
       return [sum(bits) % 2]

   handler = wire.native(library, "parity", parity.specialize(bits=4))
   assert handler([1, 1, 0, 1]) == [1]

.. rust-code:: user_guide/classical_calls.rs
   :region: native_handler
   :example-source: src/native_wire_handler.rs

Load only a trusted library. The handler reads the request, writes the
response within ``slot_bytes`` and keeps neither pointer after it returns.
Wire fields are packed, so use byte reads or copies for unaligned fields.

.. lang-only:: rust

   The documentation example type-checks the native call. The CPU
   ``wire_native`` test builds the C fixture and runs this same Rust
   function against it.

.. _cudaq-qec-decoders:

CUDA-Q QEC decoders
-------------------

Decoders are defined in CUDA-Q QEC (``cudaq_qec``), and a pulse program
calls them as a CUDA-Q kernel does: ``pulse.classical`` takes CUDA-Q QEC's
real-time decoding functions themselves, with a link and a latency budget.
A configured decoder answers in simulation and emulation, and on hardware
the requests are the messages of CUDA-Q QEC's decoding server.

.. code-block:: python
   :class: fragment

   import cudaq_qec

   cudaq_qec.configure_decoders_from_file("decoders.yaml")   # decoder 0

   enqueue_syndromes = pulse.classical(cudaq_qec.qec.enqueue_syndromes, link="gpu")
   get_corrections = pulse.classical(cudaq_qec.qec.get_corrections, link="gpu",
                                     max_latency_ns=75_000)

   @pulse.kernel
   def qec_round(data, ancillas, deadline_ns: int):
       s0 = readout(get_readout_line(ancillas[0]), square(400 * pulse.ns, 0.05))
       s1 = readout(get_readout_line(ancillas[1]), square(400 * pulse.ns, 0.05))
       enqueue_syndromes.submit(0, [s0, s1], 0)       # decoder 0, round 0
       in_time, fix = get_corrections.submit(0, 3, False).result(timeout=deadline_ns * pulse.ns)
       ...

.. rust-code:: user_guide/classical_calls.rs
   :region: qec_messages

The calls take CUDA-Q QEC's arguments:
``enqueue_syndromes(decoder_id, syndromes, tag)`` sends one round's
measurements and answers nothing; ``get_corrections(decoder_id,
return_size, reset)`` answers ``return_size`` correction bits, and with
``reset`` clears them once read; ``reset_decoder(decoder_id)`` starts the
decoder over. cudaq-qec 0.9.0 added two more:
``enqueue_syndromes_mapped(decoder_id, syndromes, tag,
syndrome_mapping_id)`` sends a round under a row of the decoder's
``syndrome_mapping``, where a FINAL row ends the shot, and
``get_logical_measurements(decoder_id, first, return_size, reset)`` answers
``return_size`` of the logical measurements of a task-graph decoder with a
logical output, from ``first`` on. A read with ``reset``, of either kind,
consumes the shot for both. The decoder id and ``return_size`` must be known
when the kernel is compiled (a number, or a kernel argument given to
``lower``): each message's dispatch key is shared by all decoders, which the
server tells apart by the id, and every pair is one version of the call
(``get_corrections__0_3``: decoder 0, three bits). The calls without an
answer need no ``max_latency_ns`` (it is 0 unless given); the other
options work as a classical function's do. ``cudaq_qec`` is imported only
when such a call has to be answered, and CUDA-Q Pulse takes these functions
from cudaq-qec 0.6.0 to 0.9.1 (the last two from 0.9.0).

Simulation and emulation answer with the decoders the process configured
(``cudaq_qec.configure_decoders``, ``configure_decoders_from_file`` or
``configure_decoders_from_str``), through CUDA-Q QEC's simulation library,
as a CUDA-Q kernel on a simulator does: each enqueued round is decoded and
the corrections accumulate until a reset. One difference: where nothing was
enqueued since the decoder was reset (by ``reset_decoder`` or a get with
``reset``), the get answers NOT_READY, as the decoding server does, rather
than the library's zeros; a wait with a timeout takes it as late. A read of
a logical measurement the library has not released yet raises
``ExecutionError`` with the library's message, where the server answers
NOT_READY. Each path in simulation, and each shot in emulation, starts from
a reset decoder and replays its own earlier calls of it; ``serve_udp`` and a
call outside a kernel use the library's one state.
Emulation leaves the replay out of the service's measured time.
A handler given for a
call (``handlers={"get_corrections": fn}``) answers instead, taking the
message's fields: ``(decoder_id, tag, syndrome_mapping_id, count,
syndromes)``, ``(decoder_id, return_size, reset)``, ``(decoder_id, first,
return_size, reset)`` or ``(decoder_id,)``.

CUDA-Q QEC installs on Linux (x86_64 and aarch64) with Python 3.11 to 3.13;
``nv-qldpc-decoder`` also needs an NVIDIA GPU. Install the cudaq-qec wheel
of the GPU extra's CUDA major, ``cudaq-qec-cu12`` next to
``cudaq-pulse[cu12]`` and ``cudaq-qec-cu13`` next to ``cudaq-pulse[cu13]``:
pip then takes the latest cudaq-qec whose
CUDA-Q brings the cuDensityMat the GPU extra pins; next to plain
``cudaq-pulse`` it takes the latest.
The ``cudaq-qec`` package alone is a meta-package that does not follow the
extra. With pip it pulls the wheel of the CUDA major it detects on the
machine, so next to ``[cu12]`` on a CUDA 13 driver it adds the CUDA 13
cuDensityMat, and GPU simulation refuses to run with both; with uv it
installs alone, without ``cudaq_qec``.

Emulation
---------

Use ``ScheduledKernel.export_to_emulator()`` in Python or
``Scheduled::export_emulator()`` in Rust to export the static schedule,
each event's segment, the segment table, the calls, the links and the
call manifest. The manifest records each function's dispatch key, link,
payload sizes, latency and slots. Python returns JSON-ready data and
Rust returns canonical JSON bytes.

``cudaq_pulse.classical.emulation.emulate`` runs the program shot by shot in
virtual time without physics. Outcomes come from a source you give; each
call goes out as real wire bytes, in process or over UDP to a server from
``serve_udp``; and its answer arrives after a modelled transport delay in
each direction plus the service's measured time. It is in time if it arrives
by the time the compiled program allows: the link's feedback time before it
is due (``classical_report()``'s ``due_cycles``). A late answer takes the
timeout arm, as does a decoder's ``NOT_READY`` (status 4, corrections not
decoded yet); a call without a timeout that gets ``NOT_READY`` is an error.
A late answer to a blocking call holds back the lines that wait for it:
what follows on them starts as much later as the answer came.
``late_fraction`` is the fraction of the answers the program waits on that
came late; calls it only sends, such as enqueues of syndromes, do not count.
``transport`` is one ``Transport`` for every link, or one per link by name
or id; a name the control system has no link for is an ``InvalidValueError``.

.. code-block:: python
   :class: fragment

   from cudaq_pulse.classical import emulation

   run = emulation.emulate(
       scheduled,
       shots_count=200,
       transport={"gpu": emulation.Transport(fixed_ns=1500, jitter_ns=300)},
       seed=1,
   )
   print(run.late_fraction, run.calls_per_second)

.. rust-code:: user_guide/classical_calls.rs
   :region: emulate_decoder

.. lang-only:: rust

   ``classical::emulation::serve_udp`` takes the exported manifest's functions
   and named ``UdpHandler`` callbacks. Pass the returned server's
   ``local_addr()`` to ``UdpChannel::connect``. The server's ``stop()`` joins
   its worker after any active handler returns.

   ``NumpyEmulationRandom::from_seed`` uses the same measurement and
   exponential transport draws as Python. ``ServiceTime::None`` keeps the
   virtual-time comparison independent of the time the host handler spends
   executing.

Calibrating while the QPU runs
------------------------------

``cudaq_pulse.classical.calibration`` holds estimators whose state goes in and
comes back out, so the same function is the body of a classical function a
kernel calls between measurements and runs between shots:

- ``t1_update`` and ``t1_wait``: a gamma posterior over the decay rate,
  updated from one "excite, wait, measure" shot, and the next wait.
- ``frequency_update`` and ``ramsey_setting``: a Gaussian posterior over the
  detuning, updated from one Ramsey shot, and the next wait and phase. The
  estimators' Ramsey shot reports 1 with probability
  ``(1 - cos(2 pi d t + phase)) / 2``; two pi/2 pulses with the second's
  tone shifted by ``pi - phase`` give it.
- ``three_point_decay`` and ``three_point_phase``: a decay time and a phase
  error from three points, whatever the amplitude and offset.
- ``golden_section_step`` and ``nelder_mead_step``: ask-and-tell searches;
  each step takes the cost at the point the last one asked for and returns
  the next point and whether the search has converged. Their states pack
  into a ``list[float]`` for calls.

Every time an estimator takes (a wait, a spacing, a coherence time) is a
``pulse.Time`` or a number of ns: ``cal.ramsey_detuning(mean_hz, theta,
2 * pulse.us)`` is ``cal.ramsey_detuning(mean_hz, theta, 2000.0)``. Where a
spacing or wait may be in any unit (``three_point_decay``, ``decay_time``,
``adaptive_t1_update``), a time is in ns and so is the result. A classical
function's arguments are numbers, so in its body they are taken as they are.

.. code-block:: python
   :class: fragment

   from cudaq_pulse.classical import calibration as cal

   @pulse.classical(max_latency_ns=200, link="controller")
   def t1_estimator(
       survived: pulse.Bits, alpha: float, beta: float, wait_ns: float
   ) -> tuple[float, float, float]:
       alpha, beta = cal.t1_update(alpha, beta, bool(survived[0]), wait_ns)
       return alpha, beta, min(max(cal.t1_wait(alpha, beta), 100), 10000)

.. rust-code:: user_guide/classical_calls.rs
   :region: t1_estimator

.. rust-output::

   2.0 6000.0 3000.0

**The converged pattern.** A kernel's trip counts are fixed when it
compiles. To stop early, the estimator carries a converged flag in its state,
keeps answering with its final point once converged, and the kernel gates its
probe pulses on the flag; values cannot leave the arms of an ``if``, so the
call stays outside it:

.. code-block:: python
   :class: fragment

   for _ in range(iterations):
       if done < 0.5:
           shift_frequency(d.tone, x)
           drive(d, probe)
           shift_frequency(d.tone, -x)
       m = readout(r, ro)
       state, x, done = golden_step.submit([m], state).result()

.. rust-code:: user_guide/classical_calls.rs
   :region: converged_search

.. lang-only:: rust

   The Rust example records each of the four rounds separately. Its CPU
   handler passes the seven search values through a fixed-size wire field.
   It uses ``-1`` for an unmeasured cost on the wire, since the probe's
   measured costs are zero or one.
   The convergence flag gates the probe while the handler keeps returning
   the final point.

**Choosing among settings.** An integer answer selects among arms with
``if i == 0: ... elif i == 1: ...``, or a balanced split, ``if i < 2:`` with
nested tests, which needs fewer comparisons for many arms. Every arm is
scheduled to end together, after the longest.

**Randomness.** The controller can answer ``random_index(n)`` by drawing
uniformly from ``0 .. n - 1``. The manifest records the range size in
``"random"``. Simulation without shots follows every value with probability
1/n. With shots, each shot draws one value. A later call can use that answer
to compute a randomized-benchmarking sequence's recovery gate.

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.classical import random_index

   coin = random_index(2)

   @pulse.kernel
   def maybe_flip(q):
       if coin.submit().result() == 1:
           drive(get_drive_line(q), square(20, 0.1))

   q = pulse.quantum_system("transmon_surface17").qudits[0]
   ensemble = pulse.simulate(maybe_flip, q, levels=2)
   assert len(ensemble.branches) == 2
   assert all(abs(branch.probability - 0.5) < 1e-12 for branch in ensemble.branches)

.. rust-code:: user_guide/classical_calls.rs
   :region: random_index

**Between shots.** A loop compiles once and runs with the current parameters
each iteration. Amplitudes, phases and frequencies can be float parameters of
the kernel. A quantity that shapes the timeline, such as a wait, is read at
run time: ``ParameterStore.reader(name)`` (``cudaq_pulse.classical.loop``) is
a classical function that answers with the store's current value, on
hardware a read of a controller register, and a variable wait takes its
length from it. ``EstimateLog`` records each estimate with what was true,
when it is known.

.. code-block:: python
   :class: fragment

   store = ParameterStore(wait_ns=2000.0)
   read_wait = store.reader("wait_ns", link="controller", bounds=(0.0, 20000.0))

   @pulse.kernel
   def shot(q, amplitude: float):
       ...
       longest_wait = 20 * pulse.us
       wait(d, read_wait.submit().result() * pulse.ns, bounds=(0, longest_wait))

   compiled = pulse.compile(shot, quantum_system=qs, control_system=control_system)
   for i in range(10_000):
       scheduled = compiled.lower(q, amplitude)  # no compiling after the first
       ...
       store.set("wait_ns", next_wait, iteration=i)

.. rust-code:: user_guide/classical_calls.rs
   :region: parameter_store

.. rust-output::

   wait: 2000 ns
   wait: 3000 ns

**A drifting quantum system.** A ``Drift``
(``cudaq_pulse.quantum_systems.drift``) is a function from time to quantum
system: laws on named parameters and a seed, a value of its own apart from
any system. ``drift(qs, age)`` is *qs* at that age, which holds two sets of
values: ``physical_qudits`` and ``couplings``, the calibrated ones, which are
all that compiling reads, and ``true_qudits`` and ``true_couplings``, the
same types, which ``pulse.simulate`` plays. So the system at an age has the
fingerprint, the compiled programs and the exports of *qs*, and a program
compiled for it plays its calibration against the truth.

There is no clock. ``(seed, parameter, age)`` fixes a true value: each
parameter has one history, read at any age in any order, in any process,
and ``simulate`` moves no time. A loop that follows a drifting chip keeps
the age as a name of its own:

.. code-block:: python
   :class: fragment

   from cudaq_pulse.quantum_systems.drift import Drift, OrnsteinUhlenbeck, RandomWalk

   hour = 3600 * pulse.s
   drift = Drift(
       {
           0: {"frequency_hz": OrnsteinUhlenbeck(200e3, 10 * pulse.s)},
           3: {"readout": {"dispersive_shift_hz": RandomWalk(20e3, per=hour)}},
           (14, 4): {"strength_hz": OrnsteinUhlenbeck(5e4, hour)},
       },
       seed=5,
   )
   age = 0 * pulse.s
   for batch in range(100):
       qpu = drift(qs, age)                                  # the chip at this batch
       result = pulse.simulate(scheduled, shots_count=400, quantum_system=qpu)
       offset_hz = qpu.true_qudits[0].frequency_hz - qs.physical_qudits[0].frequency_hz
       age += 20 * pulse.ms                                  # the batch's shots and resets

.. rust-code:: user_guide/classical_calls.rs
   :region: nested_drift

.. lang-only:: rust

   ``DriftParameter`` identifies an independent history. ``Drift::at``
   returns the true qudit and coupling values for the batch. The Rust example
   passes the drifted frequency of qudit 0 to the same compiled Ramsey program
   each time. Its snapshot also exposes the readout and coupling values.

Laws are keyed as ``replace`` names the values: a qudit by its index, then
its fields (``"frequency_hz"``, ``"t1_us"``, ``"t2_star_us"``,
``"t2_echo_us"``, ``"thermal_population"``, ...), its drive's and readout's
fields in a dict of their own (``"drive": {"amplitude_scale_rad_per_ns":
law}``, which starts from the scale the system derives when it states
none), and a coupling's ``"strength_hz"`` by the pair of qudits it names.
A law's size is in the parameter's own unit, except where the law is a
ratio:

- ``OrnsteinUhlenbeck(sigma, correlation_time)``: an offset that wanders and
  returns, variance ``sigma**2 * (1 - exp(-2 t / correlation_time))`` at age t;
- ``Telegraph(low_fraction, dwell_time)``: the calibrated value and
  ``low_fraction`` of it in turn, a mean ``dwell_time`` in each, as T1 does
  beside a two-level defect;
- ``RandomWalk(sigma, per)``: variance ``sigma**2 * t / per``;
- ``ConstantRate(sigma, per)``: a rate drawn once, ``sigma`` per ``per``;
- ``LogWalk(sigma, per)``: the calibrated value times ``exp`` of a random
  walk, mean ``exp(sigma**2 * t / per / 2)`` times it;
- a plain function ``law(calibrated, seconds, w)`` of one's own, where
  ``w(seconds)`` is the parameter's own standard Brownian path (the same at
  every read): ``lambda v, s, w: v / (1 + (s / 3600) ** 1.5)`` is a power
  law, ``lambda v, s, w: v + 50.0 * s`` a frequency rising 50 Hz a second.

``ParameterDrift()`` gives one qudit typical transmon laws:
``Drift({i: ParameterDrift() for i in qs.physical_qudits})`` moves every
frequency by about 20 kHz with an hour's correlation time, halves T1 and
back with a ten-minute dwell time, and moves the drive amplitude by about
0.2% over an hour: slow drift, of the size reported for transmons in P. V.
Klimov et al., Phys. Rev. Lett. 121, 090502 (2018), J. J. Burnett et al.,
npj Quantum Information 5, 54 (2019) and S. Schlör et al., Phys. Rev. Lett.
123, 190502 (2019). Examples that want visible drift in seconds pass faster
laws. Without a seed a ``Drift`` draws one and keeps it (``drift.seed``). A
``Drift`` and a system at an age pickle, so a worker gets the same chip; a
law of one's own pickles when it is a function defined at the top level of a
module.

Loops of many iterations draw shots without simulating them from
``cal.survival_probability``, ``cal.ramsey_probability`` and
``cal.rabi_probability`` at the true values, with their own generator:
``rng.random() < cal.ramsey_probability(wait_ns, phase, offset_hz)``.

A calibration chain on the controller
-------------------------------------

``examples/21_calibration_protocol.py`` runs the millisecond calibration
chain of

   M. A. Marciniak, R. T. Birke, J. B. Severin, F. Berritta, D. Kjær,
   F. Nilsson, S. N. Themadath, S. Kallatt, J. L. Webb, K. Bentsen, T. Madsen,
   Z. Sun, S. Krøjer, C. W. Warren, J. Hastrup and M. Kjaergaard,
   "Millisecond-Scale Calibration and Benchmarking of Superconducting Qubits",
   arXiv:2602.11912 (2026),

as one program whose estimators are classical functions on the controller's
link, so nothing goes to a host or a GPU between steps: readout assignment
errors, the drive frequency from Ramsey shots at three phases (sparse phase
estimation), the pi and pi/2 amplitudes from pulse trains at three amplitude
scales, T1 from the analytical decay estimator at delays spaced by the last
estimate, and T1 again by the adaptive tracker of

   F. Berritta, J. Benestad, J. A. Krzywda, O. Krause, M. A. Marciniak,
   S. Krøjer, C. W. Warren, E. Hogedal, A. Nylander, I. Ahmad, A. Osman,
   J. Biznárová, M. Rommel, A. F. Roudsari, J. Bylander, G. Tancredi, J. Danon,
   J. Hastrup, F. Kuemmeth and M. Kjaergaard, "Real-time adaptive tracking of
   fluctuating relaxation rates in superconducting qubits", arXiv:2506.09576
   (2025),

whose prior is centred on the previous estimate and whose likelihood uses
the measured assignment errors. Each step is a kernel that returns its
estimator's answer, and the next step plays its pulses with it: the drive
tone is shifted by the measured detuning, the trains use the corrected
amplitudes, the delays come from the T1 estimate.

The estimators in ``cudaq_pulse.classical.calibration`` that the chain uses
(``adaptive_t1_update``, ``binary_search_update``, ``decay_time``,
``sparse_phase`` and their helpers) run on a controller's processor: a
fixed number of scalars of state, closed-form arithmetic, branches and
loops of a trip count fixed when the program compiles, and no allocation
or exceptions. An estimate that cannot be formed is a result
(``decay_time`` returns whether it formed one), not an error. A
``shots_count`` that is not an int of 1 or more is refused where Python
calls the function, which costs the controller nothing.

Compile the chain with ALAP scheduling (the default). A pulse just before a
variable wait then ends where the wait starts, so the qubit decays for the
answer's length; under ASAP the excitation plays as early as it can, and
the qubit also decays through the call's latency.

A program that measures hundreds of times in one shot is simulated one
path per shot: ``pulse.simulate(scheduled, shots_count=n, branches="sampled")``. Idle
waits and square pulses are propagated exactly, so a shot's cost does not
grow with its waits. Under ``branches="sampled"``, a loop that waits each
round for a variable wait or a blocking call (scheduled ``"asap"`` or
``"alap"``, with its lines on one timeline) costs the same host time per
round at any length: each answer is bound and scheduled only in the part of
the program between two such waits. Any other program with calls is
scheduled again whole after each answer, so its host time per interval
grows with the rounds before it.

What it costs the controller
----------------------------

.. lang-only:: python

   ``scheduled.controller_usage`` reads the body of each classical function a
   processor runs once and reports how many operations it holds, its state in
   bytes, its compute time against its ``max_latency_ns`` and its calls per
   shot, with each link's calls, slots and bytes per shot. An expression of
   constants costs nothing, as it folds when the program compiles, and
   dividing by a constant counts as a multiply. The costs and limits come
   from the ``Processor`` of a controller that runs the functions on its
   ``links``:

.. :spellcheck-disable:

.. code-block:: python
   :class: fragment

   processor = pulse.Processor(
       links=["controller"],
       cycles_per_op=controller.OpCycles(div=8, sqrt=8, exp=12, log=12, trig=12),
       clock_ghz=0.25,       # 4 ns per cycle
       fixed_cost_only=True,
       max_ops_per_function=256,
       max_state_bytes_per_function=512,
   )
   system = pulse.ControlSystem(
       controllers=[pulse.Controller(processors=[processor])],
       links={"controller": Link(fixed_ns=4)},
   )
   scheduled = pulse.compile(chain, quantum_system=qs, control_system=system).lower(q)
   print(scheduled.controller_usage)

.. rust-code:: user_guide/classical_processor_usage.rs
   :example-source: 21_calibration_protocol.rs
   :region: measured_t1_usage

.. rust-output::

   50 calls, 65 request bytes and 48 answer bytes per call
   Most expensive of 50 observed paths: 86 operations, 182 cycles, 728 ns at 0.25 GHz
   Peak concurrent processor calls: 2
   controller link: 57 calls, 2 of 4 slots, 6244 bytes per shot

.. lang-only:: rust

   ``AdaptiveT1Step::measure`` counts operations on one input to the Rust
   callback. Here the calibration example replays its 50 adaptive T1 inputs.
   ``Scheduled::controller_usage`` applies the target processor's clock and
   operation costs and reads the calls and wire sizes from the placed program.
   The compute figure describes the most expensive observed path.
   ``Scheduled::controller_usage_with_costs`` accepts a ``FunctionCost`` summary
   from the language implementing each classical function. It reports stored
   operations, state bytes, and the longest-path compute time on the configured
   processor. The report's ``limits_exceeded`` method lists exceeded numeric
   limits from those summaries, as well as the link and processor traffic.
   ``violations`` includes those numeric diagnostics alongside unsupported
   operations and fixed-cost diagnostics from the supplied summaries.
   In Rust, ``#[classical_cost(estimate_cost)]`` generates an ``estimate_cost()``
   summary for a callback with scalar arithmetic, branches, and literal-range
   loops. Pass that summary to ``controller_usage_with_costs``.
   Use ``CompiledKernel::lower_with_controller_costs`` to enforce those limits
   as the kernel is lowered. With runtime qudits, use
   ``lower_placed_with_controller_costs``. A limit error exposes the report
   through ``CompileError::controller_usage``.
   ``controllers`` groups processors by controller. A function assigned to a
   processor can use code and state storage even when its calls per shot are zero.

.. :spellcheck-enable:

.. lang-only:: python

   The report is a table: for the chain's adaptive T1 update, 96 operations,
   of which its longest path runs 91 (one ``exp``, two ``log``, nine divisions)
   in 0.7 us at these costs, called 50 times per shot. ``processor.usage(fn)`` is one function's cost on a
   processor on its own: its cycles always, its time only when the processor
   has a ``clock_ghz``, and no calls per shot, which come from a compiled
   program. A function that computes past its budget, holds too many
   operations or bytes, or (with ``fixed_cost_only=True``) uses a ``while``
   loop, a list or an exception fails to compile with ``ControllerLimitError``
   naming it, the limit and the line. Without processors, compiling does not
   read function bodies.

Running on hardware
-------------------

What a controller that runs these programs needs, beyond its pulse
sequencer, is in "What your electronics must provide" in
:doc:`control_systems`.

Not available yet: a channel through the CUDA-Q Realtime host library
(``emulation.RealtimeChannel``), exporting calls as CUDA-Q
``cc.device_call`` operations (``emulation.device_call_text``), and lowering
links to a controller dialect. The wire format, the manifest and the
handler signature are those of CUDA-Q Realtime, so these slot in without
changing programs.

Questions
---------

**Can a parameter be a** ``Sequence`` **rather than a** ``list``\ **?** Yes:
``Sequence[int]``, ``Sequence[float]`` and ``Sequence[complex]``, from
``collections.abc`` or ``typing``, mean what the ``list`` forms do. A type
checker then also accepts a tuple where ``list[int]`` takes only a list;
this guide writes ``list``.

**Why does a type checker show** ``pulse.Bits`` **as** ``list[int]``\ **?**
Checkers see ``pulse.Bits`` as ``list[int]``, so a body may return any list
of bits and an external's placeholder ``pulse.Bits()`` checks; at run time
it is a list type of its own, which tells the compiler the items are bits.
A list is invariant, so a variable typed as a list of another item type
(``list[bool]``, say) is flagged where ``pulse.Bits`` is expected, while a
list written in the call, ``decode.submit([m0, m1])``, is not.
