..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _calling-and-compiling-kernels:

Compile and Inspect a Program
=============================

.. meta::
   :description: Compile and inspect a pulse program: when a kernel call compiles and when it reuses the compilation, the passes it runs, and how to read the output.

.. lang-only:: python

   A ``@pulse.kernel`` is called like a Python function. The first call with
   new arguments compiles the kernel; later calls reuse the compilation and
   only run it.

.. lang-only:: rust

   Define a ``#[kernel]`` function and call it with a ``Target``. Compile the
   returned kernel, then call ``lower`` with concrete arguments to get a schedule.
   Call ``schedule()`` to inspect the timed events and index into large loops
   without expanding them into a list. The
   :download:`complete Rust example <../rust/user_guide/compilation.rs>` uses
   the :download:`transmon target <../rust/targets/transmon_surface17.json>`.

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def rabi(qubit, amplitude: float, duration, sigma):
       drive_line = get_drive_line(qubit)
       drive(drive_line, gaussian(duration, amplitude, sigma))

   qs = pulse.quantum_system("transmon_surface17")
   q = qs.qudits[0]
   duration = 20 * pulse.ns
   sigma = 5 * pulse.ns

   rabi(q, 0.3, duration, sigma)                    # compiles, then runs; returns None
   rabi(q, 0.4, duration, sigma)                    # same compilation, new amplitude
   scheduled = rabi.lower(q, 0.3, duration, sigma)   # compiles (or reuses), does not run
   print(scheduled.mlir())

.. rust-code:: user_guide/compilation.rs
   :region: lower

Arguments
---------

.. lang-only:: rust

   Mark an argument ``#[runtime]`` to bind it when lowering. Use ``f64``
   or ``i64`` for a numeric expression, ``[f64; N]`` for an array of numeric
   expressions, ``Qudit`` for one carrier, and ``[Qudit; N]`` for a register
   of ``N`` carriers. The recording function takes the target and the static
   arguments. Use ``signature`` and
   ``runtime_signature`` to emit the names of each in declaration order.

   Pass numeric arguments in order to ``lower``, flattening each array in
   element order. The runtime signature gives the array's group name, and
   the compiled numeric slots take names such as ``amplitudes[0]``.
   For a kernel with runtime carriers, use ``lower_placed`` with the numeric
   arguments and a slice of physical carrier IDs. List them in declaration order and give
   each register its consecutive ``N`` IDs. The target supplies the clock
   and frequencies for those carriers.

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def drive_register(amplitudes: list[float], head: pulse.Qudit,
                      width: int, neighbors: pulse.Register):
       for carrier, amplitude in zip((head, neighbors[0], neighbors[1]), amplitudes):
           drive(get_drive_line(carrier), square(width, amplitude))

   assert drive_register.static_parameters == ("width",)
   assert drive_register.runtime_parameters == ("amplitudes", "head", "neighbors")
   amplitudes = [0.125, 0.25, 0.5]
   first = drive_register.lower(amplitudes, qs.qudits[0], 40, qs.qudits[1:3])
   second = drive_register.lower(amplitudes, qs.qudits[3], 40, qs.qudits[4:6])

.. rust-code:: user_guide/compilation.rs
   :region: runtime_arguments

In Python, arguments bind as for a function: positional and keyword
arguments, defaults, keyword-only parameters, and ``TypeError`` for a call
that does not match the signature. A ``*qudits`` parameter takes the
call's remaining positional arguments, which must be qudit handles, and
binds them as one register; a kernel cannot take ``**kwargs``. A kernel,
``kernel.lower`` and ``pulse.compile(kernel)`` keep the decorated
function's signature for type checkers, so editors check each call against
it.

Annotations decide what a compilation depends on:

- A parameter annotated ``float`` is a *runtime* value. It stays a function
  argument of the compiled MLIR module, wherever it flows (an amplitude, a
  phase, a tone frequency, the length of a ``wait``), so calling with a new
  value never recompiles. A call whose values set a wait length schedules
  the module again with them, without tracing it; see
  :ref:`wait-lengths`.
- A parameter annotated ``Qudit`` or ``Register`` is a runtime value too:
  the compiled module takes the qudits as arguments, so calling on other
  qudits of the quantum system never recompiles.
- ``*qudits: Qudit`` is a runtime register of the call's qudits: the kernel
  compiles once for each number of qudits passed. An unannotated
  ``*qudits`` is a static register, like an unannotated register parameter.
  Any other annotation of a ``*`` parameter is a ``TypeError`` when the
  kernel is defined; pass other values as named parameters (a
  ``list[float]`` for a runtime list of numbers).
- Every other parameter (``int``, anything unannotated, including an
  unannotated qudit or a duration passed as a time) is *static*: the kernel
  is specialized on its value. A list or tuple of qudit handles is
  rejected: pass a Register (``qs.qudits[0:4]``) or use ``*qudits``. Annotate a
  qudit parameter to compile once for every placement. A time passed to a
  ``float`` parameter, or in a runtime ``list[float]``, is a ``TypeError``;
  see :ref:`durations`.
- A ``float`` the program needs while it compiles -- one that goes through
  ``int()``, decides an ``if``, bounds a loop or sets the length of a
  ``custom`` waveform -- is specialized on as well. One that sets the length
  of a wait or of another waveform stays a runtime parameter
  (:ref:`waveform-lengths`). ``kernel.static_parameters`` and
  ``kernel.runtime_parameters`` show the split.

Return values
-------------

A call returns what the kernel returns: ``None`` without a ``return``, a
measurement's outcome (0, 1, ...) for a measurement made at the top level of
the kernel, a number or bool such measurements chose (``ones = (1 if first
else 0) + (1 if second else 0)``, ``not first``, ``first ^ second``), values
known at compile time, or tuples, NamedTuples, lists and dicts of these.
Returning a value computed from a ``float`` parameter, a measurement made
inside a loop or branch, or another object that holds measurements (a
dataclass, a set) is an error.

Which arm of an ``if`` on a measurement runs is known only when the program
runs, so arms that each end the kernel with a ``return`` give one value: the
number the measurement chose. ``if first: return 0`` followed by
``return 1`` returns what ``n = 1``, ``if first: n = 0``, ``return n``
returns, and compiles to the same program. Arms that return values an
``if`` cannot choose between (a tuple, a string, a measurement made in the
arm, or a different measurement of the kernel's in each arm: return both,
``return first, second``, and choose after the call), or a value in one arm
and nothing in the other, are refused with the reason.

A call is one shot. A simulation with ``shots_count`` runs many, and its
result holds what the kernel returned for all of them, ``result.returned``,
shaped as the kernel's ``return`` with a NumPy array of one entry per shot
in place of each number:

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def two_readouts(qubit):
       d, r = get_drive_line(qubit), get_readout_line(qubit)
       half = d.get_calibration(pulse.gates.X90)
       ro = r.get_calibration(pulse.gates.READOUT)
       drive(d, half)
       sync(d, r)
       first = readout(r, ro)
       sync(d, r)
       drive(d, half)
       sync(d, r)
       second = readout(r, ro)
       ones = (1 if first else 0) + (1 if second else 0)
       return {"levels": [first, second], "ones": ones}

   print(two_readouts(qubit))
   program = pulse.compile(two_readouts, control_system=control_system).lower(qubit)
   result = pulse.simulate(program, levels=2, shots_count=2000, seed=7)
   returned = result.returned
   print(returned["levels"].shape, returned["levels"][:4].tolist())
   print(returned["ones"][:8], np.bincount(returned["ones"]))

.. rust-code:: user_guide/compilation.rs
   :region: shot_records

.. code-block:: text
   :class: output

   {'levels': [0, 1], 'ones': 1}
   (2000, 2) [[0, 0], [0, 0], [0, 0], [0, 1]]
   [0 0 0 1 2 0 2 1] [ 524 1002  474]

.. rust-output::

   2000 shots, 2 readouts per shot
   first four shots: [[0, 1], [0, 0], [1, 1], [1, 0]]
   ones in the first eight shots: [1, 0, 2, 1, 1, 0, 1, 1]
   counts for zero, one, and two ones: [535, 998, 467]

.. lang-only:: rust

   The return type describes the value of one shot. ``run_shot`` returns that
   value directly. ``simulate_returned`` collects one value per sampled shot
   alongside the simulation records.

.. lang-only:: rust

   Rust forms the result from each row of ``SimulationResult::records``.
   The Rust and Python samplers use different random streams, so their
   counts agree statistically for the same input program.

The call's dict is one shot's (another call may print other levels). A tuple
or dict the kernel returns stays a tuple or dict, so ``first, second =
result.returned`` reads as ``first, second = kernel(qubit)`` does; a list of
numbers is one array with a row per shot; a number known at compile time is
the array that repeats it; and a value that is not a number (a ``str``,
``None`` beside other values) is held as it is. ``returned`` is ``None`` for
a kernel that returns nothing and without ``shots_count``, and it is worked
out from ``records`` when read: a simulation computes and keeps nothing for
it. A simulation whose window (``t_end``) ends before a measurement the
kernel returns, or one that chooses a returned number, took no level of it:
reading ``returned`` then raises ``ExecutionError`` naming the measurement.

Quantum systems
---------------

A kernel runs on the quantum system of the qudit handles it is called with, or of
the handles it reads from its globals and closures; see :doc:`kernels` and
:doc:`quantum_systems`. One kernel serves every quantum system it is called with, each with
its own specializations. A call without handles, to a kernel that reads none, raises
``NoQuantumSystemError``, unless the kernel is compiled for one quantum system
(``quantum_system=`` below); the process quantum system is never used for it. Qudit frequencies and the pulse clock
come from the quantum system.

Caching and Python semantics
----------------------------

Each kernel keeps up to 32 specializations, least recently used first out;
set ``CUDAQ_PULSE_CACHE_SIZE`` or ``@pulse.kernel(cache_size=N)`` to change
that. ``kernel.cache_info()`` reports the specializations held, compiled
and evicted.

Globals and closure variables behave as in Python: the values a kernel read
while it compiled (module globals, closure cells, attribute chains such as
``cfg.amplitude``, the contents of lists and dicts it read) are checked on
every call, and a change compiles the kernel again.
An attribute is checked however the kernel reads it: through another name
(``c = cfg; c.amplitude``), in a helper the kernel passes ``cfg`` to, or in a
method of ``cfg``.
A method that runs as plain Python, one that calls no pulse op, may read any
attribute of its object, so all of them are checked.
A kernel that calls a
host function whose result can change between calls (``random.random()``)
compiles on every call.
A static argument changed in place, such as a NumPy array (``amps[:] = new``)
or an attribute the kernel reads off a dataclass or other object
(``p.amplitude = 0.5``), also compiles the kernel again on the next call. An
object the kernel passes on, or calls a method of, is compared at all its
attributes. An array passed as a static argument is copied when the kernel
compiles and compared with that copy on every call, at a cost that grows with
its size; a runtime ``list[float]`` parameter is neither copied nor compared.

``pulse.compile``
-----------------

``pulse.compile(kernel)`` compiles ahead of the call and takes no kernel
arguments. It returns a ``CompiledKernel``: calling it runs the kernel and
returns what the kernel returns, and it has the same ``lower`` as the
kernel. Its specializations are kept for as long as the object lives and are
never evicted.

.. code-block:: python

   sweep = pulse.compile(rabi)
   for amplitude in (0.1, 0.2, 0.3):
       sweep(q, amplitude, duration, sigma)   # one compilation for the whole sweep

   pinned = pulse.compile(rabi, quantum_system=qs, schedule="asap")

.. rust-code:: user_guide/compilation.rs
   :region: cache

.. lang-only:: rust

   The Rust cache keys each concrete schedule by the numeric arguments and
   physical carrier IDs. The earlier call with amplitude ``0.3`` is a hit,
   and each distinct amplitude is a miss the first time it is used.
   ``CompileOptions`` selects the schedule policy for the kernel's target.

Options, all keyword-only:

``schedule`` *(str, optional)*
   Scheduling policy of the compiled kernel itself: ``"asap"``, ``"alap"``,
   ``"rcp"`` or ``"alap_rcp"``; by default the kernel's own ``schedule=``,
   else ``"alap"``. Every policy preserves data and physical-line
   dependencies, including the order of pulses that play on the same tone,
   and starts an operation that depends on a readout once the controller's
   ``feedback_latency_cycles`` have passed after the readout ends; the RCP
   variants also enforce the ``ControlSystem``'s lanes. Kernels
   it calls keep their own ``schedule=`` (see `Per-kernel schedules`_).

``flatten_schedules`` *(bool, default False)*
   Ignore the ``schedule=`` of every called kernel and schedule the whole
   program with ``schedule``, for comparison.

``passes`` *(sequence of Pass or str, optional)*
   Optimization passes, run in the order given: members of
   :class:`cudaq_pulse.Pass` or their names. ``DEFAULT_PASSES`` by default
   (``VERIFY``, ``FOLD_CONSTANTS``, ``REMOVE_UNUSED``, ``FOLD_PHASES``,
   ``FUSE_PULSES``); ``()`` runs none. The members are ``VERIFY`` (check the
   IR), ``FOLD_CONSTANTS`` (compute constant arithmetic at compile time),
   ``REMOVE_UNUSED`` (remove operations whose results nothing uses),
   ``MERGE_WAITS`` (join constant waits in a row on one line),
   ``SIMPLIFY_CONTROL_FLOW`` (remove syncs that order nothing, inline blocks
   that take no time, remove loops that run once or never), ``FOLD_PHASES``
   (fold tone changes into drives), ``FUSE_PULSES`` (merge square pulses in
   a row) and ``HOIST_LOOP_INVARIANTS`` (move loop-invariant operations out
   of loops). An unknown name is a ``ValueError`` that names the closest. See
   :doc:`../architecture/mlir_passes`.

``control_system`` *(ControlSystem or Controller, optional)*
   The control system to compile for: every program is checked against its
   controllers' wiring, capabilities and limits, and its links and the
   lanes of the RCP schedules set the schedule. One ``Controller`` stands
   for a system of that controller alone; what it cannot take (a line it
   does not play, a link it does not have) is an error that says to
   describe the whole ``ControlSystem``. By default the quantum system's control
   system, if it has one.

``quantum_system`` *(QuantumSystem, optional)*
   Pin the compiled kernel to one quantum system. A call with handles of another
   quantum system, even an equal one, raises ``QuantumSystemMismatchError``; a call without
   handles runs on it.
   A pinned kernel whose parameters are all ``float`` is built when it is
   compiled, so ``.mlir()``, ``.schedule`` and ``.metrics`` work on the
   compiled kernel itself.

Calling the kernel directly always uses the defaults: ``k(...)`` takes only
the kernel's own arguments.

:doc:`scheduling` shows each schedule policy on one kernel and says when to
choose which.

.. themed-figure:: figures/schedule_policies.svg
   :alt: Four timelines of one kernel on the drive lines of D1, D2 and D3: an X pulse on D1, one on D2 and two on D3, then a sync of the three lines. asap: D1 at 0 ns, D2 at 0 ns, D3 at 0 and 40 ns, done at 80 ns; alap: D1 at 40 ns, D2 at 40 ns, D3 at 0 and 40 ns, done at 80 ns; rcp: D1 at 0 ns, D2 at 0 ns, D3 at 40 and 80 ns, done at 120 ns; alap_rcp: D1 at 40 ns, D2 at 80 ns, D3 at 40 and 80 ns, done at 120 ns. asap and alap drive 3 lines at once; rcp and alap_rcp never more than 2. Each pulse's Q quadrature is drawn dashed where it is large enough.
   :width: 100%

   The four policies on one kernel: an X pulse on D1, one on D2 and two on
   D3, then a ``sync`` of the three lines. ``asap`` starts each pulse as
   early as its line allows and ``alap`` as late, drawn for a control
   system that states no lanes. ``rcp`` and ``alap_rcp`` are drawn for two
   drive lanes (``max_concurrent_drives=2``); ``asap`` and ``alap`` would
   be past them, so for those lanes they are placed as ``rcp`` and
   ``alap_rcp`` place them. ``rcp`` and ``alap_rcp`` place operations in
   program order and never move a later one ahead of an earlier one, so
   here D1 and D2 take both lanes first and D3's pulses wait, though an
   order starting with D3 would end at 80 ns.
   ``alap_rcp`` hands out lanes from the end in reverse program order, each
   pulse taking the lane that frees soonest after it of those free then:
   D3's two pulses keep one lane, D2 ends at the sync on the other, and D1
   takes that lane before D2. Dashed blue is a pulse's Q quadrature.

.. _idle-replacement:

Idle replacement
----------------

A schedule leaves qudits idle: a data qudit while an ancilla is read out, a
line that waits at a ``sync`` for a longer pulse on another line.
``compiled.replace_idle(rule)`` finds each such stretch that is at least a
threshold long, an idle window, and writes a kernel of yours into it, the
fill: a dynamical-decoupling sequence, an echo, whatever the qudit should do
instead of nothing. The fill is an ordinary kernel that takes the idle qudit
and the window's length in clock cycles:

.. code-block:: python

   import cudaq_pulse as pulse

   qs = pulse.quantum_system("transmon_surface17")
   data, ancilla = qs.qudit("D1"), qs.qudit("X1")

   @pulse.kernel
   def syndrome(data, ancilla):
       data_drive = get_drive_line(data)
       ancilla_drive = get_drive_line(ancilla)
       ancilla_readout = get_readout_line(ancilla)
       half = data_drive.get_calibration(pulse.gates.X90)
       drive(data_drive, half)
       drive(ancilla_drive, ancilla_drive.get_calibration(pulse.gates.X))
       sync(data_drive, ancilla_drive, ancilla_readout)
       readout(ancilla_readout, ancilla_readout.get_calibration(pulse.gates.READOUT))
       sync(data_drive, ancilla_drive, ancilla_readout)   # the data qudit idles until here
       drive(data_drive, half)

   @pulse.kernel
   def echo(qudit, window):
       line = get_drive_line(qudit)
       drive(line, line.get_calibration(pulse.gates.X))

   compiled = pulse.compile(syndrome)
   filled = compiled.replace_idle(pulse.IdleReplacement(echo, threshold=100 * pulse.ns))
   program = filled.lower(data, ancilla)
   print(program.idle_windows)

.. rust-code:: user_guide/compilation.rs
   :region: idle_echo

.. code-block:: text
   :class: output

   qudit  start  end  cycles  rounds  before                           result
       0     80  480     400       1  sync() at line 16 of syndrome()  filled by echo()

.. rust-output::

   qudit 0: idle from cycle 80 to 480; echo at cycle 240

The data qudit's line now holds a wait from cycle 80 to 240, the echo from
240 to 320 and a wait to 480; every operation of ``syndrome`` starts where
it did, and the program is as long as it was (280 ns).

.. themed-figure:: figures/idle_window_fill.svg
   :alt: Two timelines of the syndrome kernel on D1's drive line and X1's drive and readout lines. As compiled, D1 has an X90 pulse, then an idle window from 40 to 240 ns while the ancilla is read out, then a second X90 pulse. After replace_idle, the window holds a wait, the echo pulse from 120 to 160 ns and a wait, and every other pulse starts where it did. The X and echo pulses have a small Q quadrature, drawn dashed.
   :width: 100%

   The schedule of ``syndrome`` as compiled and with the idle window
   filled. The axis is in nanoseconds, and one nanosecond is two cycles
   of the system's 2 GHz clock: the shaded stretch, 40 to 240 ns, is the
   window of the report above, cycles 80 to 480. Dashed blue is a pulse's
   Q quadrature, where it is large enough to draw.

**Windows.** A qudit idles while its drive line has no operation, its
line's tone does not play from another line (a cross-resonance pulse at its
tone makes it busy), its own readout does not run, and no coupling line
that reaches it plays (a wait on a coupling line is not the qudit being
busy), in any iteration of the loops around them. A window is such a stretch of at
least ``threshold``, an ``int`` of clock cycles or a time
(``100 * pulse.ns``); a stretch of exactly the threshold is one. A window
ends at the next operation on the line or at the qudit's tone, where a
``sync`` of the line meets, and where the kernel changes the tone's state.
A ``wait`` the kernel writes is an operation and is kept: only the gaps the
schedule made are windows. The idle before a qudit's first operation and
after its last is left alone unless the rule says ``leading=True`` or
``trailing=True``, and ``qudits=[...]`` keeps the rule to some qudits. A
window in the body of a loop where the qudit has a drive or wait of its own
on its drive line is written once for every round, with the qudit's
operation before and after it in other rounds: it is neither leading nor
trailing, even when the first round's comes before the qudit's first
operation (as ``"alap"`` makes it when the qudit's operation ends the
round). In a loop the qudit sits out, its windows are leading or trailing
as the stretch around the loop is.

**The fill.** ``fill(qudit, window)`` is traced at each window as a kernel
called there, so it reads the qudit's calibrations and may compute its
spacing from ``window``. A window that the fill plays no pulse in (it
writes nothing, or only waits) is left alone, and its ``result`` says so.
A fill shorter than its window is completed with
waits: centred by default, or at the window's start or end with
``align="start"`` or ``align="end"``. A fill longer than its window is a
``CompilationError`` that gives both lengths; shorten the fill or raise the
threshold. (A fill that reads out takes the length the schedule gives it,
which no threshold foresees: where that is longer than the window, the
window is left alone and says so, under every policy.) A fill drives and
waits on drive lines, each at that line's tone, and may shift those tones'
phases by constants that add up to zero on each. Where the kernel holds the
qudit's readout line (it fetched it before the window), the fill may also
read the qudit out, ``sync`` its lines, wait on the readout line and branch
on what it read, and it may send requests to classical functions (below). A
fill that reads nothing out may also drive a coupling line that reaches
its qudit, at the line's tone (below). A change of frequency, any other
coupling line, a pulse on a coupling line at baseband, a coupling line in
a fill that reads out, a readout line the kernel does not hold or the
answer of a classical call in a fill is a ``CompilationError``.

**A fill that reads out.** An active reset is a fill:

.. code-block:: python

   @pulse.kernel
   def reset(qudit, window):
       line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       sync(line, readout_line)
       outcome = readout(readout_line, readout_line.get_calibration(pulse.gates.READOUT))
       sync(line, readout_line)
       if outcome:
           drive(line, line.get_calibration(pulse.gates.X))

.. rust-code:: user_guide/compilation.rs
   :region: idle_active_reset

.. rust-output::

   idle reset starts at cycle 40
   2 readouts after filling the window

.. lang-only:: rust

   The Rust example places one readout and its conditional reset on the
   selected carrier in a fixed, flat window. The original program holds
   both lines and keeps its authored readout at the same time. Rust
   reports a window left idle if the reset is too long, the readout
   line is unavailable, or placement would exceed a controller limit.

Such a fill's length is where its last operation ends on any line it plays
on, which only the schedule knows, so the program is compiled once more to
read it, with the fill at its window's start. What it does on its readout
line lies between two syncs of its lines (``sync(line, readout_line)``
before its first readout and after its last), so it starts and ends on its
lines together under every policy and in every round of a loop; a fill
that is not written so is a ``CompilationError``. Compiling then checks
that every pulse and readout of the fill lies in the window it fills, that
in a loop the fill plays the same way in every round, and that none of them
plays while the qudit's tone plays from another line. A readout of a fill
is a readout of the program: results list it with the kernel's, in the
order the readouts end (``result.measurements``, the columns of
``result.records``), so a readout of the kernel after a filled window is
one column later; what the kernel returns (``result.returned``) is
unchanged, and both export formats hold the fill's readout where it plays.
The readouts of a window are those that lie between its ``start`` and
``end``.

A window is left alone, and its ``result`` says why, where such a fill
cannot be written: the program with the fill does not fit the control
system's limits, or does not compile for a reason the fill brings (a
request of the fill that misses its function's deadline; an error the
program has without the fill is raised as it is); the qudit's readout line
is not free when the window begins, or a sync of it that the program
writes after the window would meet before the window ends; the window
shares its stretch of idle with another; the kernel has read the qudit out
and has yet to act on the outcome (the fill would read it out again, or
change it, in between; in a loop this is asked of the whole loop); the
program holds a coupling line, where that cannot be read yet; the fill
uses a line the kernel fetches and never uses (a sync of that line with
the qudit's drive line in the kernel, before the window, is enough); or,
with the fill written in, an operation of the kernel would move. Where the
program with the fills of several windows does not compile, the windows
are tried one after another, each with those kept before it, and those
whose fills compile are kept. A window that ends where a branch on a
measurement of the qudit itself begins is filled by a fill that reads out,
the fill written before the branch, where that changes nothing else; a fill
that reads nothing out leaves it alone, as it always did. With
``stagger=``, such a fill is given its qudit's colour as any fill is. A
fill that reads out writes its loops out (``unroll_threshold``); a rolled
loop of such a fill, a pulse in the ``else`` arm of its branch and a phase
shift in a branch are ``CompilationError``\ s.

A fill may send requests to classical functions
(``enqueue.submit([outcome])``) and may not take their answers. Compiling
checks that each request is sent in the window of the fill that sends it,
on its function's link, and that no call of the kernel is sent, due or
answered at another time than without the fills; a window whose fill would
move one is left alone, and so is one in a loop whose fill sends a request
(not supported yet).

**Fills over several qudits.** A fill that reads out may also play on the
lines other qudits have in the kernel: drive them, read them out and wait
on them, which is how a syndrome-extraction round fills the idle of a patch
that waits for a neighbour or for a decoder's answer. It is the fill of one
qudit's window, the anchor's, and names the others as a kernel does:

.. code-block:: python
   :class: fragment

   PATCH = qs.qudits[0:17]

   @pulse.kernel
   def rounds(qudit, window):
       drives, readouts = lines_of(PATCH)   # the patch's lines, which the kernel holds
       barrier(drives, readouts)            # a sync of all of them
       for _ in range(window // ROUND):
           enqueue.submit(extraction(drives, readouts))

   filled = compiled.replace_idle(
       pulse.IdleReplacement(rounds, threshold=ROUND, qudits=[qs.qudits[0]], align="start")
   )

.. rust-code:: user_guide/compilation.rs
   :region: idle_patch_rounds

.. rust-output::

   Surface-17 idle from cycle 1824 to 6472
   extraction requests at cycles [3648, 5472]

.. lang-only:: rust

   The fixture uses the Surface-17 extraction layers with reserved CZ slots.
   The neighbouring carrier leaves room for two rounds. Each round submits
   its eight syndrome bits on the decoder link.

It plays on another qudit's line only after a ``sync`` of its own drive line
with that line, and ends with a sync of its own drive line with every such
line, so it is one stretch on all of them. The row of its window is the
anchor's; each of the other lines must be free over that window too, or the
window is left alone and its ``result`` names the qudits.

**Other qudits' lines.** A fill may drive the drive lines of other qudits,
which it names as a kernel does (see :doc:`kernels`), when each of those lines
is idle over the whole window:

.. code-block:: python

   BUFFER = {qs.qudits[0]: qs.qudits[1]}

   @pulse.kernel
   def hold(q, window):
       drive(get_drive_line(q), square(window, 0.05))
       drive(get_drive_line(BUFFER[q]), square(window, 0.2))

   held = compiled.replace_idle(
       pulse.IdleReplacement(hold, threshold=40, qudits=[qs.qudits[0]])
   )

.. rust-code:: user_guide/compilation.rs
   :region: idle_other_carrier

.. lang-only:: rust

   This Rust example uses two ordinary drive lines already present in the
   flat schedule. The fill runs when both carriers are idle over the anchor's
   entire window.

Every line the fill plays on starts the window where the qudit's own line
does, and ends it there too (the lines meet in a ``sync`` at both ends). The
window is left alone, and its ``result`` says why, when one of those lines
is not idle over the whole window:

- an operation on it, its qudit's readout, a coupling line that reaches its
  qudit, or its tone played from another line, in any round
  (``qudit 1 is busy from 120 to 160``);
- a change of its tone's phase or frequency, or a ``sync`` of it, in the
  window;
- its idle time there is in or next to an arm of a branch, comes after a
  wait whose length is known only when the program runs, or differs between
  rounds.

It is also left alone when the fills of two windows drive one line in one
of its idle stretches (both are), when it is that line's own window (a window
whose line another window's fill drives is not filled again), and when the
filled program would move an operation of the kernel.

**The coupling line of the qudit.** A fill may also drive a coupling line
that reaches its own qudit, at the line's tone, on the same terms: the line,
and with it each other qudit it reaches, must idle over the whole window. A
cat qubit's storage keeps its pump on this way while it waits, with a drive
of its buffer.

**Staggered fills.** Two coupled qudits that idle together keep the ZZ
between them when their flips line up: each flip toggles both states' signs
at once, and their product never changes. ``stagger=True`` colours the
qudits so that coupled ones differ, and traces each window's fill with its
qudit's colour, ``fill(qudit, window, colour)``. Fills whose sign patterns
are orthogonal, as Walsh functions are, keep none of the ZZ between two
coupled qudits whose windows coincide (the same start and length), however
many colours there are:

.. literalinclude:: examples/staggered_idle.py
   :language: python
   :start-after: # [docs:walsh]
   :end-before: # [/docs:walsh]

.. rust-code:: user_guide/staggered_idle.rs
   :region: walsh

.. code-block:: text
   :class: output

   qudit 0, colour 0 of 2: flip centres [840, 2440]
   qudit 13, colour 1 of 2: flip centres [440, 1240, 2040, 2840]
   signed overlap: 0 cycles

The example gives a pair of Surface-17 transmons coincident idle windows
and uses their 80-cycle calibrated X pulses. Its signed overlap is the
cycle integral of the product of the two toggling signs.

.. lang-only:: python

   Run the :download:`Walsh example <examples/staggered_idle.py>` from the repository root.

   .. code-block:: bash

      python docs/user_guide/examples/staggered_idle.py

.. lang-only:: rust

   Run the :download:`Walsh example <../rust/user_guide/staggered_idle.rs>` from the repository root.
   Rust applies the rule to fixed, flat drive-line schedules and reads
   built-in exchange and residual ZZ terms from the inline quantum system.
   Custom coupling operators and registered systems supplied only as compile
   targets use the Python workflow.

   .. code-block:: bash

      cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
          --example user_guide--staggered_idle

On a square grid of qudits that is two colours, two and four flips. The
fill needs a pattern for each colour there is, and this one has three: a
program whose qudits take four fails to compile with an error that names
the colour the fill was given. Over windows that
only overlap, the fills' sign patterns are no longer orthogonal, and the
two qudits keep some of their ZZ over the overlap.

The colours come from the quantum system's couplings and ``residual_zz``
entries, weighted by each pair's ZZ rate, E11 - E10 - E01 + E00 of the two
qudits' own Hamiltonian: three levels each under the model's exchange, and
under a coupling's own ``operator=`` eleven and twelve, the rate at twelve
kept when the two agree to 1% (an operator that is zero at twelve levels
counts only if it is zero at twenty-four too, and adds nothing; otherwise
its rate is not known). An operator may read values that change: its rates
are read again when the matrix it gives at twelve levels changes, and a
compiled program whose colours that changes is compiled again at its next
``lower``.
A pair whose rate is under a millihertz is not coloured apart; a pair whose
rate is not known (a coupling with ``strength_hz=None``, or two-excitation
states so mixed that no eigenstate holds most of ``|11>``) weighs as the
largest known one; and when no rate is known every pair weighs alike.
Among qudits with as many colours around them, the one whose couplings
weigh most is coloured first, then the first by index. Only direct
couplings and ``residual_zz`` entries count: a coupler or bus that the
system lists as a qudit of its own, and the program does not use, joins
nothing, so the ZZ it mediates between two qudits belongs in
``residual_zz``. Only the qudits whose lines the program uses (those with
idle windows) and the rule may fill are coloured. Groups,
``stagger=[(a, b), (c, d)]``, give each group one colour, so its qudits flip
alike and keep the ZZ among them; two groups differ when any coupling joins
them. Each window's ``result`` names its colour, ``"filled by walsh(),
colour 1 of 2"``. A fill may use the colour any way it likes: one flip
train offset by a lead per colour keeps 1/3 of the ZZ at three colours,
and none at two. A staggered fill is centred in its window (``align``
other than ``"center"`` is an ``InvalidValueError``).

**Several rules.** ``compiled.replace_idle(rule_a, rule_b, ...)`` takes
rules that each name their own qudits, such as a dynamical-decoupling fill
on the qudits of a state that waits and another fill on its neighbours:

.. code-block:: python
   :class: fragment

   filled = compiled.replace_idle(
       pulse.IdleReplacement(dd, threshold=256, qudits=held),
       pulse.IdleReplacement(cpmg4, threshold=512, qudits=neighbours),
   )

.. rust-code:: user_guide/compilation.rs
   :region: idle_rules

.. lang-only:: rust

   Apply the rules to the same concrete schedule with
   ``Scheduled::replace_idle_rules``. Each fill uses its selected carrier's
   drive line.

The windows are found once, on the program without fills; each qudit's
windows take its own rule's threshold, fill, alignment and ``leading`` or
``trailing``; and the program with all the fills is checked once, as for
one rule. Every rule names its qudits (``qudits=[...]``) and no qudit is
named twice, or ``replace_idle`` raises ``InvalidValueError``; a rule
without a fill, which only lists windows, is given alone, and so, in this
version, is a staggered one (``UnsupportedError``).

**Loops.** A window in a loop is written once, in the loop's body, and the
loop stays rolled: a thousand rounds compile as nine do. A ``sync`` of the
qudit's line in a loop ends a window in every round alike, so the stretch
between two syncs, or between a sync and the qudit's operation, is a window
of every round; a sync in a branch, one whose shift per round is not the
same in every round (as for a loop inside a loop of more rounds), or one in
a loop during which the qudit is read out or its tone plays from outside
the loop, does not, and the window is left alone with the reason. A window that runs
from a qudit's last operation of one round to its first of the next is
written at the end of the body and filled in every round, the last
included, if the qudit idles as long after the loop. Rounds that differ
only by more idle at one end take the fill of the shortest round.

**The report.** ``program.idle_windows`` lists every window with its
qudit, ``start`` and ``end`` in clock cycles, the ``rounds`` it stands for,
the operation it ends at, whether it was ``filled`` and the ``result``:
``"filled by echo()"``, or why it was left alone (before the qudit's first
operation, next to an arm of a branch, after a wait whose length is known
only when the program runs, rounds that differ, a loop that reads the qudit
out in more rounds than are listed, no statement of the kernel to write it
at). ``pulse.IdleReplacement(None, threshold=...)`` replaces
nothing: the program is the one compiled without the rule, with the report.

**What it guarantees.** The program is compiled twice: once without the
rule, whose schedule gives the windows, and once with the fills written in.
The two schedules are then compared: every drive, readout, wait and
``sync`` of the kernel has the start, length and loop periods it had, the
program is as long, and no pulse of a fill plays while its qudit is read
out or its tone plays from another line; if not, compiling fails and names
the operation. What the report says is what the program plays: compiling
checks that every fill plays a pulse and runs as many times as the rounds
of the windows it fills. A phase shift of the kernel in front of a window is folded,
as the passes fold it, into the pulse after it, which may be the fill's:
the fill plays at the shifted phase of the tone. Each gap is
written to the cycle, so one fill gives one program under every schedule
policy. Under ``"rcp"`` and ``"alap_rcp"`` a fill's pulses take drive lanes
like any pulse, and those policies give each lane one time it is free from:
a window whose fill would move an operation of the kernel there is left
unfilled, and its ``result`` says so. Under ``"asap"`` and ``"alap"``, fills
that take the control system past one of its limits (``max_concurrent_drives``)
make compiling fail with ``ControllerLimitError``, which names idle
replacement and the way out (``qudits=``, a fill with fewer pulses). A
program that ``"asap"`` or ``"alap"`` places past such a limit without its
fills is placed as ``"rcp"`` or ``"alap_rcp"`` places it, and its windows are
read from and filled under that policy.
``compiled.replace_idle(rule)`` returns a new compiled kernel and leaves
``compiled`` as it is; a kernel whose idle windows are not replaced runs
none of this. A program with filled windows pickles as the program it is,
with the options it was compiled with; ``compiled.replace_idle(rule)``
pickles as the compiled kernel and the rule.

Limits of this version:

- Under ``"rcp"`` and ``"alap_rcp"``, at most 64 windows are tried, each
  with the ones kept before it; the others are left alone as not tried.
- In rolled loops, a window can be left alone where its rounds differ (more
  or less idle, or something else on the qudit, in some rounds), or where
  the qudit idles less after the loop's last round than in the others.
- A fill's phase shifts must add up to zero; shifts that add up to a whole
  turn (2π) are refused too.
- A window ends at every ``sync`` of the qudit's line, whether or not the
  sync moves the line.

Not supported yet, each refused with a message: kernels whose qudits or
lists each call binds (parameters annotated ``Qudit``, ``Register`` or
``list``), a ``wait`` whose length a ``float`` parameter sets, and control
systems with line delays. Not seen yet: a pulse at the tone of another
transition of the qudit (``line.tones[(1, 2)]``) played from another line
does not make the qudit busy.

Per-kernel schedules
--------------------

A kernel declared with ``@pulse.kernel(schedule="asap")`` or
``schedule="alap"`` and called from another kernel is scheduled on its own
with that policy, then placed whole by its caller's policy, so its internal
timing is the same wherever it is called -- also inside a rolled loop. A
called kernel without ``schedule=`` is scheduled together with its caller.
``rcp`` and ``alap_rcp`` apply to a whole program: they are accepted only by
``pulse.compile``, and not yet for programs that call kernels with their own
``schedule=`` (compile with ``flatten_schedules=True`` instead); that
``CompilationError`` has the code ``ErrorCode.SCHEDULE_BLOCK``, so a tool that
compiles programs it did not write can retry with ``flatten_schedules=True``
on the code, without reading the message. A kernel's
policy is part of what it is, so a compiled kernel's specializations depend
on its own policy, ``flatten_schedules`` and the policies of the kernels it
calls. The shape holds when the program is scheduled again, with float
values bound or, in simulation, with the answers of classical calls bound.

Duration budgets
----------------

``@pulse.kernel(max_duration_cycles=n)`` makes compiling fail if any
execution of the kernel can take more than ``n`` clock cycles. On a kernel
called with its own ``schedule=``, it bounds each call, which has one length
wherever it is called: the body of a loop that must fit its cycle is checked
once, whatever the trip count. On the kernel compiled, it bounds the whole
program. A wait whose length is known only when the program runs counts at
its highest length, so a wait without ``bounds=``, or a blocking classical
call, cannot be inside a budget.

.. code-block:: python

   @pulse.kernel(schedule="asap", max_duration_cycles=2000)
   def round_(data, ancilla):
       ...

   @pulse.kernel
   def repeated(data, ancilla):
       for _ in range(10_000):
           round_(data, ancilla)

.. rust-code:: user_guide/compilation.rs
   :region: duration_budget

Compiling ``repeated`` fails with the length of ``round_`` when it exceeds
2000 cycles. A kernel with a budget but without ``schedule=`` is scheduled
with its caller, so its calls have no length of their own: compiling a
caller is an error that names the fix, as is ``flatten_schedules=True``
(code ``ErrorCode.SCHEDULE_BLOCK``).

Inspecting a compilation
------------------------

``kernel.lower(*args)`` and ``compiled.lower(*args)`` return a ``ScheduledKernel``,
the module of one call:

``.mlir(level="pulse")``
   MLIR text at an IR level (``cudaq_pulse.compiler.IRLevel``, or its
   name): ``"pulse"`` for the scheduled pulse dialect (with the call's float
   values substituted), and ``"qop"``, ``"cudm"`` and ``"llvm"`` after
   lowering it that far along Pulse -> QOp -> CuDensityMat -> LLVM.

``.schedule``
   The drives, readouts and waits with their start and duration in clock
   cycles (``ScheduledEvent``). ``event.start`` and ``event.end`` are the
   scheduled times as ``int``; they raise ``ValueError`` on an event that is
   not scheduled yet, whose ``start_cycles`` and ``duration_cycles`` are ``None``.
   Up to 10,000 events it is a list; past that, a sequence that builds each
   event when it is read, with an exact ``len()``, so a rolled loop of many
   iterations is listed without holding every event.

``.duration``
   How long the program runs, as a time: the latest end of its operations,
   over both arms of every branch (``float(duration)`` is in ns). Only a
   ``ScheduledKernel`` has one: a kernel or ``CompiledKernel`` has no duration until
   it is lowered for a call, since the call's arguments decide it.

The quantum system's handles find a qudit by its label, ``qs.qudit("D1")``, and the
quantum system gives the coupling of two of them, ``qs.coupling(a, b)``.

``.timeline(figsize=(14, 4), title=None)``
   A matplotlib figure of the schedule, one row per line.

``.metrics``
   A ``CompileMetrics`` with per-stage timing in milliseconds (``trace_ms``,
   ``ffi_ms``, ``passes_ms``, ``schedule_ms``, ``total_ms``), ``op_count``
   and the quantum system name.

.. lang-only:: rust

   Use ``metrics()`` for operation and parameter counts and
   ``compile_timings()`` for the stage timings in milliseconds. A lowered
   call keeps the measurements from its compilation. Read the originating
   system's name with ``quantum_system_name()`` or print ``compile_report()``
   to read the counts, name, and timings together.

   For a multi-controller schedule, use ``detail_for_controller(index)``
   to inspect one controller's events in its own clock cycles.
   ``controller_lines()`` lists the selected controller's lines by their
   original schedule index.

``.arguments`` and ``.generic``
   The call's float values, and the module without them, in which the float
   parameters are function arguments: ``generic.bind(values)`` makes a call
   with new values. A module that holds no values is its own ``generic``.

.. code-block:: python

   import numpy as np

   program = rabi.lower(q, 0.3, duration, sigma).generic
   amplitudes = np.array([0.1, 0.2, 0.3])  # an array sweeps the value
   results = pulse.simulate(program, amplitudes, t_end=20 * pulse.ns)

.. rust-code:: user_guide/compilation.rs
   :region: sweep

``.rebind(values)``
   The program with new numbers for some of its float values, by name
   (``generic.parameters``), and the others as they are, sharing its module.
   For values that set no length nothing is compiled or scheduled again:
   every start stays where it is, and the amplitudes, phases and
   frequencies computed from a value follow it. The program itself does not change. A program ``pulse.load`` read
   names the values its function takes (:ref:`loaded-values`); a compiled
   kernel names its float parameters, and each item of a ``list[float]``
   parameter by its index (``"amps[0]"``). A name the program does not have
   is refused, and so is a program with qudit parameters.

   A new number for a value that sets a length (a wait's, a waveform's, or
   a loaded program's loop trips) schedules the program again,
   from the module it holds: what follows the length moves, and the result
   is the program a fresh ``lower`` or ``load`` with that number gives, under
   every policy and control system. A loop that states no period follows
   the new length. A compiled kernel's float that sets a waveform's length
   is a value of the program as a wait's is (:ref:`waveform-lengths`): a
   new number schedules the program again and does not compile it again.

.. code-block:: python

   call = rabi.lower(q, 0.3, duration, sigma)
   stronger = call.rebind({"amplitude": 0.35})
   assert [e.start_cycles for e in stronger.schedule] == [e.start_cycles for e in call.schedule]

.. rust-code:: user_guide/compilation.rs
   :region: rebind

.. lang-only:: rust

   Use ``rebind`` to update a named amplitude or an element of a fixed-size
   runtime float array by name (``"amps[0]"``). Use ``generic().bind`` to supply
   every value in parameter order. Changing an amplitude preserves the event
   windows of the original program.

``.rescheduled``
   Whether a call's float values set a length (a wait's or a waveform's)
   and stay values, so its times come from scheduling the module again with
   them (see :ref:`wait-lengths` and :ref:`waveform-lengths`), read-only:
   ``True`` also for a call that takes the module kept from an earlier call
   with its lengths; ``False`` where the kernel is compiled for the length
   instead (``length // 2``, ``custom``, ``replace_idle``,
   ``space_updates``), for a call of a loaded program, for a call whose
   values move no op, which keeps the module's times, and for a module
   scheduled without values. Reading it does no work.

``.rescheduled_for_line_delays``
   Whether the module was compiled again with only other line delays,
   scheduling its kernel's earlier trace again instead of tracing it (see
   :ref:`line-delays`), read-only; a call reads its module's. It does not
   depend on ``.rescheduled``: a call of such a module whose float values
   set a wait length is both. A loop that compiles each round can tell which
   path each round took, and reading it does no work.

``.exposure``
   What the schedule does to each qudit over time, for estimating what its
   idle time costs. One row per qudit and per outermost loop the qudit has
   a pulse in, with the loop's rounds, and one for the rest of the
   program's length; an example follows. A qudit is driven while a pulse
   plays on its drive line or at its tone from another line; a ``wait`` is
   idle time, and a drive during a readout counts in both. A pulse on a
   coupling line is neither drive time nor idle time of the qudits the
   line reaches: it is their ``coupling_cycles``, the time a qudit's
   frequency or its pair's exchange is being moved, and the table has a
   ``coupling`` column where a row has some. Lines run on
   their own, so a loop the qudit has no pulse in takes none of its time.
   ``decay`` and ``dephasing`` are what the idle time of one round costs at
   the qudit's T1 and T2 star (see ``QuditExposure``); what a pulse costs
   is not in them. Loops stay rolled, so reading it costs the same for 1000
   rounds as for two. ``exact`` is ``no`` where the schedule does not fix
   the figures: a stretch that waits for an answer as long as it takes or
   has a wait of run-time length, a loop whose rounds overlap, whose
   operations repeat with different periods or that runs while the qudit is
   busy outside it, and a branch whose arms keep the qudit busy for
   different lengths, where the less busy arm is counted. A call whose
   float values set a wait length is read with that length, as its
   ``.duration`` is; the module without the values (``.generic``) has its
   waits at their lowest lengths, and none of its rows is exact. It works on a
   program ``pulse.load`` read as on a compiled one, and is built when
   read: a program that never reads it loads none of it.

The exposure of a syndrome round, 1000 times:

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def syndrome(data, ancilla, rounds: int):
       d = get_drive_line(data)
       a = get_drive_line(ancilla)
       r = get_readout_line(ancilla)
       for _ in range(rounds):
           drive(d, square(16, 0.1))
           drive(a, square(16, 0.1))
           sync(d, a, r)
           readout(r, square(200, 0.05))
           sync(d, a, r)

   program = pulse.compile(syndrome).lower(data, ancilla, 1000)
   print(program.exposure)

.. rust-code:: user_guide/compilation.rs
   :region: exposure

.. code-block:: text
   :class: output

   qudit  loop  rounds  cycles  drive  readout  idle  idle %  exact     decay  dephasing
       0     0    1000     216     16        0   200    92.6    yes  3.43e-03   5.69e-04
       9     0    1000     216     16      200     0     0.0    yes  0.00e+00   0.00e+00

A round is 216 clock cycles, of which the data qudit is driven for 16 and
idle for 200 while the ancilla is read out.

Loading a scheduled function
----------------------------

A program does not have to start as a kernel: another compiler may hand you
one. ``pulse.load`` takes a module of the Pulse dialect that another compiler
wrote, as assembly or bytecode: read from the file it wrote, or the text of a
compiled program (``program.mlir()``). It returns what ``kernel.lower(...)``
returns: a ``ScheduledKernel``, with its ``schedule``, ``timeline()`` and
``export_to_controller()``, that the backends take. This is the one place a
program comes as Pulse MLIR; every other program of these pages is a kernel.

.. lang-only:: rust

   Save :download:`round.mlir <../rust/user_guide/compilation/round.mlir>`
   under ``compilation/`` next to the Rust source. ``load`` places the two
   qudit arguments on physical carriers 2 and 0. ``export_v2`` writes the
   :doc:`controller program <backend_program>` as JSON bytes.

.. code-block:: python

   from pathlib import Path

   import cudaq_pulse as pulse

   system = pulse.quantum_system("transmon_surface17")
   text = Path("round.mlir").read_text()
   program = pulse.load(text, entry="round", qudits=[system.qudits[2], system.qudits[0]])
   program.export_to_controller()

.. rust-code:: user_guide/compilation.rs
   :region: load

The function named by ``entry`` takes its values (:ref:`loaded-values`) and
one ``!pulse.qudit`` per qudit it plays on, gets its lines from the qudits
and is scheduled: every timed operation has its ``start_cycles`` and
``duration_cycles``, in cycles of the quantum system's clock. ``qudits``
gives the qudit of each ``!pulse.qudit`` argument, in order, and the lines
get that system's frequencies. To load a kernel's own module, annotate its
qudit parameters ``pulse.Qudit`` and give ``program.generic.mlir()``: without
the annotation, the function allocates its qudits instead of taking them,
and ``load`` refuses it.

``load`` keeps the schedule as written and does not schedule again. It does
check it: on its qudits and control system the function is verified as every
scheduled program is, and checked against what the controllers can play. A
module that states its clock must state the quantum system's. Attributes
another compiler put on the function or its operations are dropped. Two that
``compile`` uses for its own programs are a module's to state only where
they mean what they say: ``classical.variable``, the mark of a wait whose
length is the answer of a classical call, is kept on a ``pulse.wait`` whose
length is computed from an answer, which then reserves its lowest length
(its ``duration_cycles`` is its ``pulse.min_cycles``), and dropped anywhere
else, where a drive, a readout or a wait of constant length is verified for
the length it has; and answers bound to a call (``classical.answers``, which
a simulation writes on its own copy of a program) are dropped, so that a
loaded program takes every answer while it runs. A phase
or frequency change keeps the start the module gives it; which changes no
later drive or readout takes, and so are frame updates in the export
(:doc:`backend_program`), ``load`` finds from the function's operations
as ``compile`` does, and a module does not say. The
function plays on the qudits it takes and allocates none. Each line, tone
and link is one from where it starts (a line and its tone at
``pulse.get_drive_line`` or ``pulse.get_readout_line`` of a qudit the
function takes, a tone of its own at ``pulse.tone``, a link at
``classical.get_link``) to its last use: Pulse and classical operations,
``scf.if`` and ``scf.for`` pass it on, and nothing else makes one (a line
picked by ``arith.select`` is refused). A branch whose arms give the
lines or tones of two qudits, two tones made apart or two links as one
result is refused, and so is a loop that yields another than it takes in:
what follows would play on a line that depends on the path. A qudit picked
by an operation such as ``arith.select``, or passed through a branch or a
loop, is refused too. The program is held to each controller's
``max_program_duration`` as a compiled one is: the schedule, as written or
as ``schedule=`` makes it, to the end of its last operation on that
controller's lines, with the lines' delays, the feedback latency it waits
after a readout, every round of a loop and the operations of every call;
a longer one is refused with the error ``compile`` gives for it
(``kernel 'shot' lasts 1004 cycles, more than controllers[0]'s
max_program_duration of 500 ns (1000 cycles); ...``). It is held to each
controller's ``max_instructions`` as a compiled one is: the events the
controller's export lists, a rolled loop's body once on a controller that
runs loops, each call's events written out; a program with more is refused
(``ControllerLimitError``) with the words ``compile`` gives.

On a control system with line delays (a line's ``delay_ns``, see
:ref:`line-delays`) the schedule as written is in scheduled time, before
the delays (``pulse.schedule_state = #pulse.schedule_state<timed>``), and
``load`` places it as ``compile`` places a kernel after scheduling it: every
drive, readout and wait on a delayed line starts that line's delay later,
the changes of the tones are then placed again where ``compile`` places
them after the delays (whatever starts the module gave them), and the rest of a delay that is not a whole step of the
line's grid is the line's fine delay (``program.fine_delays``,
``fine_delay_ns`` in the export). Calls are written out first, so each
operation of a call moves with its line. The program is then placed, and
verified so: a branch that starts before a delayed readout ends is
refused, and so is a fine delay the controller does not add, as ``compile``
refuses it. A function whose delays are applied already
(``pulse.schedule_state = #pulse.schedule_state<placed>``, as in a compiled
program's module on delayed lines), as the entry or as a function a call
runs, is refused: which delays such a schedule holds is not known, and
``load`` applies the control system's own. With ``schedule=`` (below) the
entry is scheduled on its delayed lines as a kernel is, and placed by the
schedule passes.

A function may hold coupling lines (``pulse.get_coupling_line``, see
:ref:`coupling-lines`) in a module that says so with the unit attribute
``pulse.coupling_lines``. Each line gets what ``compile`` gives a line a
kernel fetches: from the control system, the controller that drives it,
its delay (``CouplingLine.delay_ns``) and its own timestep; for a line
driven at its tone, the tone's frequency and its following of the drive
tones of the line's qudits (``pulse.coupling_tone``), from the quantum
system, as a drive line's tone gets its qudit's frequency. The line's tone
is the ``pulse.tone`` a pulse on the line is driven at, and it is driven on
that line alone: a pulse on a coupling line at another line's tone, or at
a second tone of its line, is refused. What the module states of those,
and its marks of the tone changes the line's tone follows, are not read.
The loaded program is then the kernel compiled on that control system,
with and without ``schedule=``: as written, a pulse on a coupling line
starts its own line's delay later, and each placed call is written out
first. One limit is the one above for any function as written: on a
readout line with a delay, a branch on that readout keeps the start the
schedule gives it where it still verifies, where ``compile`` places it
later; with ``schedule=`` it is placed as ``compile`` places it. What
``compile`` refuses of a coupling line ``load`` refuses in the same words:
a line the control system does not have, a delay off the line's timestep,
an absolute ``set_phase`` or ``set_frequency`` of a drive tone the line's
tone follows, a call handed such a tone, and, beside a coupling line, a
classical call and a value a measurement selects while the program runs,
whether the measurement reaches the select directly, through the result of
an ``scf.if``, a loop's carried value or the argument of a function a
``pulse.call`` runs. A schedule block, and a select whose condition no
measurement gives (a value argument compared, say) and is not a constant,
beside a coupling line are refused by name. Its exports
are refused as a compiled program's are; a backend reads its pulses on
coupling lines through the walk of the scheduled program. A call may hand
its function coupling lines, as it hands drive and readout lines: a
calibration definition that gets coupling lines (a flux CZ) is called with
the coupling lines of its qudits, and the call is placed, with and without
``schedule=``, by the function's use of each of its lines
(:doc:`../architecture/calibration_database`).

Assembly is the form to pass between different builds: it holds an
operation's properties by name. Bytecode holds them by position, in the
shape the writer's copy of the dialects gives them, so it is read only with
the dialect source that wrote it. Bytecode states that source in its
producer string, as ``cudaq-pulse-dialects=<source>``: the LLVM version and a
digest of the definition files of the Pulse and Classical dialects
(``22.1.8-cf2faa24b237fcb9``). The bytecode of a pickled program and of
``cudaq-pulse-opt --emit-bytecode`` states it. ``load`` refuses bytecode that
states another source than its own, naming both, before it reads anything
else of the module. Two sources are the same when their digests are equal
and their LLVM versions have the same major and minor: bytecode written with
LLVM 22.1.4 and the same dialect files is read by a build with LLVM 22.1.8,
and bytecode written with 22.2.0 or 23.1.8 is refused. Bytecode that states
no source is read as it is given.

A compiler built from a checkout of this repository states the source of
that checkout. ``cmake/write_dialect_source.cmake`` computes it and writes it
as a C++ string literal:

.. code-block:: bash

   cmake -DROOT=<checkout> -DLLVM_VERSION=<LLVM version> \
         -DOUTPUT=dialect_source.inc -P <checkout>/cmake/write_dialect_source.cmake

.. code-block:: cpp

   mlir::BytecodeWriterConfig config("mycompiler 1.0 cudaq-pulse-dialects="
   #include "dialect_source.inc"
   );
   mlir::writeBytecodeToFile(module, os, config);

``LLVM_VERSION`` is the version of the LLVM the compiler is built with, in
full, as LLVM's CMake package gives it (``LLVM_PACKAGE_VERSION``,
``22.1.8``). ``load`` compares the digest, which is what follows the last
hyphen of the source, and the version's first two numbers; what follows the
second dot (a patch number, a suffix such as ``22.1.8git``) is not compared.
A stated source that has no hyphen, or whose version does not start with two
numbers and a dot between them, is refused. The producer string is the
compiler's own name, then ``cudaq-pulse-dialects=`` and the source, set apart
by spaces. The first ``cudaq-pulse-dialects=`` in the string counts, and the
source ends at the next space or at the string's end.

Two attributes that are neither an operation's own nor named ``pulse.`` are
kept, on a ``pulse.drive`` and as a finite ``f64``: ``frame_phase_offset``, a
constant phase shift that ``compile`` folds into the drive after it (the tone
keeps it from that drive on), and ``phase_offset``, the phase of that drive
alone, which ``compile`` does not write. With the first, the scheduled module
of a compiled kernel loads to the program it was compiled to. On another
operation, or of another type, they are dropped like any attribute of another
compiler.

A module given to ``load`` is another compiler's and is treated as untrusted
input. Nested modules are refused; the entry and the functions it calls are
those of the module's own symbol table; what its calls would write in place
is counted first and refused above 2\ :sup:`20` operations; calls nest at most
256 deep; regions nest at most 256 deep counting the module's and the
function's own, which leaves 254 branches or loops nested in a function,
and the same once its calls are written in place;
starts, durations and periods are counts of 0 to 2\ :sup:`50` cycles, and so
is an operation's start in the last trip of its loops, which are ``scf.for``
loops that count signed, with bounds and a step that are index constants of at
most 2\ :sup:`50`; and the
module ``load`` writes is verified before anything reads it. MLIR's text
parser recurses once per level of nesting, in regions, attributes and types
alike, so a module is parsed on a stack deep enough for any nesting a module
of its length can hold: text, and bytecode too, which holds some attributes as
their text. The module read is then measured without recursion, before it is
verified or walked: one whose regions nest deeper than 256, or whose
attributes, types or locations nest deeper than 1,024 levels, is refused with
``CompilationError``, and the process does not crash. That holds for nesting
built of aliases too (``#a1 = [#a0]``), each of which is parsed on its own. An
affine map or integer set (``affine_map``, ``affine_set``), or a memref, whose
layout is an affine map, in what the loaded program keeps is refused as well:
a pulse program uses none, and MLIR prints an affine map with recursion as deep
as its expression. An error in a load names the operation it is on without
printing it. Only the
stack a parse reaches is used, but nothing else bounds what parsing costs, so
do not load a module from a source you would not run code from. The same holds
for unpickling a compiled program, whose parse is not bounded this way.

A loaded function measures with ``pulse.readout``. A raw IQ acquisition
(``pulse.iq_acquire``) has no start and no event in a controller program
(:doc:`../architecture/dialects`), so a function that holds one, or calls a
function that does, is refused.

A loaded function may hold loops, branches on measurements and calls of
classical functions (:doc:`classical_calls`). The classical functions are the
module's ``classical.callable`` declarations: their types, latency, link and
dispatch key are enough to export the program. The links are the control
system's: the module names each link its calls travel on (``name`` in its
``classical.links``), and ``links=`` gives the control system's name for a
link the module names otherwise, or only numbers
(``links={"host": "nvqlink"}``, ``links={0: "nvqlink"}``). A link the control
system does not have is refused. An answer taken before the latency and the
link allow is refused, and so is a submission given less time than the link
takes. The dispatch keys are the control system's too, as for ``compile``: a
key a controller fixes for a function replaces the module's, and a reserved
key or two functions on one link and key are refused. A function named as
``compile`` names a version of one of CUDA-Q QEC's decoder messages
(``enqueue_syndromes__3_2``: decoder 3, two measurements;
``get_corrections__3_1``; ``reset_decoder__3``) is that message, as a kernel
that calls ``pulse.classical(cudaq_qec.qec.get_corrections, ...)`` compiles
it: it keeps the decoding server's key, and the configured decoder answers it
in simulation. Such a name is never an ordinary function. The module is held
to what ``compile`` writes for the message: its key and types, a message of
a CUDA-Q QEC release, each submission sending the decoder id and the length
its name states as constants (and the mapping 0 for ``enqueue_syndromes``),
and, in a module that calls a decoder message, every answer taken
from its submission's own future (a future yielded from a branch or a loop
is refused there). A CUDA-Q QEC
function given in ``classical=`` gives the latency of the module's versions
of its message.

A round that only sends syndromes and takes the corrections once at the end
looks like this in a module (operations shortened to what matters):

.. code-block:: text

   classical.callable @enqueue_syndromes__3_2 {args = ["i64", "i64", "i64", "i64", "bits:2"], dispatch_key = 2128133762 : i64, ...}
   classical.callable @get_corrections__3_1 {args = ["i64", "i64", "u8"], dispatch_key = 2284673953 : i64, latency_max_ns = 1.0e+03 : f64, ...}
   func.func @main(%a: !pulse.qudit, %c: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
     ...
     scf.for %i = %c0 to %c4 step %c1 ... {
       %ra1, %ta1, %s0 = pulse.readout ... <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> ...
       %rc1, %tc1, %s1 = pulse.readout ... <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 0 : i64}> ...
       %l1, %f = classical.submit %l, @enqueue_syndromes__3_2(%c3, %c7, %c0, %c2, %s0, %s1) <{duration_cycles = 100 : i64, period_cycles = array<i64: 100>, start_cycles = 100 : i64}> ...
       ...
     }
     %l2, %g = classical.submit %l1, @get_corrections__3_1(%c3, %c1, %c1) <{duration_cycles = 100 : i64, start_cycles = 500 : i64}> ...
     %fix = classical.wait %g, @get_corrections__3_1 <{duration_cycles = 0 : i64, start_cycles = 2800 : i64}> ...
     scf.if %fix ... { pulse.drive ... <{duration_cycles = 16 : i64, start_cycles = 2800 : i64}> ... }
     return
   }

.. lang-only:: rust

   Save :download:`decoder.mlir <../rust/user_guide/compilation/decoder.mlir>`
   under ``compilation/`` next to the Rust source and
   :download:`the target with the host link <../rust/targets/transmon_surface17_decoder.json>`
   under ``../targets/``. ``link_ids`` maps the source module's link ID
   ``0`` to ID ``0`` on the target.

.. code-block:: python

   from cudaq_pulse.classical import Link

   machine = pulse.ControlSystem(links={"host": Link(fixed_ns=50, feedback_ns=100)})
   program = pulse.load(
       text, entry="main", qudits=[system.qudits[0], system.qudits[2]], control_system=machine
   )
   [
       (c["function"], c["submit_cycles"], c["taken_cycles"])
       for c in program.export_to_controller()["calls"]
   ]

.. rust-code:: user_guide/compilation.rs
   :region: loaded_calls

.. code-block:: text
   :class: output

   [('enqueue_syndromes__3_2', 100, None), ('enqueue_syndromes__3_2', 200, None),
    ('enqueue_syndromes__3_2', 300, None), ('enqueue_syndromes__3_2', 400, None),
    ('get_corrections__3_1', 500, 2800)]

.. rust-output::

   enqueue_syndromes__3_2 Some(100) None
   enqueue_syndromes__3_2 Some(200) None
   enqueue_syndromes__3_2 Some(300) None
   enqueue_syndromes__3_2 Some(400) None
   get_corrections__3_1 Some(500) Some(2800)

The four rounds send their syndromes and wait for nothing, and the loop stays
rolled. The corrections are asked for once, at 500, and used at 2800, when the
decoder's latency and the link allow.

``classical=`` gives functions declared with
``pulse.classical`` for the module's, by name. Each must take and give what
the module states, with its latency mode and submit policy, and its latency
and implementation replace the module's:

.. code-block:: python

   @pulse.classical(max_latency_ns=400, link="host")
   def decide(bits: pulse.Bits) -> pulse.Length[pulse.Bits, 1]:
       return pulse.Bits([bits[0]])

   qudits = [system.qudits[0], system.qudits[2]]
   program = pulse.load(text, entry="main", qudits=qudits, classical=[decide])

.. rust-code:: user_guide/compilation.rs
   :region: loaded_callback

.. lang-only:: rust

   Pass each callable declaration to ``load_with_classical`` using its
   compiled name. Register an external implementation in
   ``SimOptions::handlers``. A declaration made by ``classical::random_index``
   carries its range through loading and rebinding. The MLIR fixture has a
   separate submit in each of its two rounds. The readout assignments make
   both calls receive one and return it.

A function that is not scheduled is refused. ``schedule=`` names the policy
to schedule it with, one of ``compile``'s (``"asap"``, ``"alap"``, ``"rcp"``,
``"alap_rcp"``; the two with resource limits take them from the control
system), as in ``pulse.load(text, entry="shot", qudits=qudits,
schedule="asap")``, and ``load`` then schedules the entry where a compiled
program is scheduled: on its qudits, with the control system's clocks on it.
On lines with a delay the passes then start each line's operations its
delay later, as for a compiled kernel, and the loaded program is the kernel
compiled on that control system: the same schedule, export, fine delays and
simulation. Only the entry is scheduled: a function it calls is kept as it
is, and a call of a function that is not scheduled is refused.

A call in such a function states no start and is placed by the function it
runs, on each line: a line that function first uses at its cycle 40 is free
for the caller until then. The function it runs is scheduled already and
records its length, takes lines, tones, ``f64`` and ``i64``, returns the
lines and tones it takes and the measurements its readouts make, and holds
drives, readouts, waits of a fixed length, syncs and changes of a tone's
phase or frequency. The classical functions the entry calls are scheduled as
a compiled kernel's are, with the latencies, links and controllers of the
control system. ``schedule=`` is refused for a function that is scheduled
already.

On a control system whose controllers start operations on grids coarser
than one program cycle (a slower clock, or several cycles per timestep), one
definition serves every controller:

- A call starts on the grids of the lines it has operations on: on a line of
  a 1.0 GHz controller and one of a 2.4 GHz controller, on a 12 GHz program
  clock, at a multiple of 60 program cycles (12 and 5).
- A definition whose own schedule fits those grids (each of its drives,
  readouts and waits starts on a multiple of its line's grid) and, with
  ``"rcp"`` or ``"alap_rcp"``, the limits runs as it is. Otherwise the call
  runs a copy of it scheduled again for those grids: its operations alone,
  from cycle 0, each as early as its lines and syncs (and, with ``"rcp"`` or
  ``"alap_rcp"``, its lanes) allow, named after the definition and the grid
  of each line argument (``@cx.grid12.5``; the limits' part, below, follows
  under limits) and stating ``pulse.line_grids``. The copy keeps the order
  each line gives its operations and starts each line no earlier than its
  first operation is written, rounded up to the line's grid. A gap between
  two operations of a line with no wait in it may close, as it does written
  out in place. A wait of a constant length lasts the whole timesteps of
  its line that cover it, in place as in a copy (a wait of 1 cycle on a
  grid of 2 lasts 2). It is made once per set of grids and shared by every
  call that needs it, and the definition itself is not changed.
- A sync of lines on different grids is placed on their common grid, as one
  written in place is, so a call hands those lines on there.
- In a branch on readouts a call waits, line by line, until their outcomes
  reach each line's controller (the feedback and peer latencies), whether a
  readout written in place or a call that returns its record made them.

A call is one unit: the operations of its definition keep their places
relative to each other. Where the lines of a gate are on different grids,
the operations written in place may move apart inside it under ``"alap"``,
``"rcp"`` or ``"alap_rcp"``, and the two schedules differ there; each line
plays the same operations in the same order. Under ``"rcp"`` or
``"alap_rcp"`` on controllers whose starts are not known exactly (no shared
reference clock, or a clock skew), each drive or readout of a call takes a
lane another controller's pulse held last only as long after it as the two
starts may be apart, as a pulse written in place does. A definition with
more pulses at once than the lanes allow runs a copy scheduled under the
limits on the controllers of the call's lines, named after how far apart
the starts of each two of them may be (``@mz2.limit2.1.spread0.2.0``) and
stating ``pulse.line_spreads``. Calls in a program with a longest duration are
refused.

On lines with a delay (a line's ``delay_ns``) the schedule passes, run on
such a module, keep each call at the start they schedule it at and have it
run a copy of its definition, placed, whose drives, readouts and waits on
each line start that line's delay later, and whose tone changes each fall
in the same gap of their tone as the same changes written in place: after
the same drives and readouts of the tone, before the same next one. A
change takes effect at the drive or readout that plays with it, so within
that gap its time is free. Where a call starts later than its tone and its
lines are free, a change it makes before its first drive or readout of the
tone may be made at another time in that gap than in place, as may a change
written beside the call; so do the same changes when a call starts on the
common grid of its lines' controllers, or after a lane gap under ``"rcp"``
or ``"alap_rcp"`` on controllers whose starts are not known exactly. A
frequency change made at another time in its gap changes the phase its
tone gathers before that next drive or readout. The copy is named after the
definition, with any grid and limits part, and the delay in program cycles
of the line of each line and tone argument (``@x.delay3.3`` for a drive
line and its tone 3 cycles late, ``@cx.grid12.5.delay3.3.0.0``), states
``pulse.line_delays``, and is shared by every call with those delays.
``pulse.load(..., schedule=)`` on a control system with line delays
schedules the entry so, and writes each call out from the function it runs,
the copy included.

A readout is a gate like any other: the function a call runs may return
the measurement its readout makes, and whatever reads it (a branch, a
classical function's argument, a value a loop carries) waits for it as for
the readout written in place, its end and then the feedback latency. A
readout of a qudit takes both lines of the qudit and syncs them before it
reads out. The sync is the function's own, and it is what orders the
readout after the qudit's gates: the call waits for the drive line, which
the gates before it hand on. A function that takes the drive line and does
nothing with it orders nothing, and its readout starts beside the qudit's
gates. A second sync after the readout keeps the qudit's next gate until
the readout ends.

.. code-block:: text

   func.func private @read(%d: !pulse.drive_line, %dt: !pulse.tone,
                           %r: !pulse.readout_line, %rt: !pulse.tone)
       -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone,
           !pulse.measurement)
       attributes {pulse.length_cycles = 100 : i64,
                   pulse.schedule_state = #pulse.schedule_state<timed>} {
     ...
     %s:2 = pulse.sync %d, %r : ...
     %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq
         <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : ...
     return %s#0, %dt, %r1, %rt1, %m : ...
   }

   // in the entry: the readout follows the gate on the qudit, and the gate
   // the branch applies starts once the measurement is known
   %a:2 = pulse.call @x(%d0, %dt0) : ...
   %b:5 = pulse.call @read(%a#0, %a#1, %r0, %rt0) : ...
   %bit = pulse.is_set %b#4 : !pulse.measurement -> i1
   scf.if %bit -> (...) { %c:2 = pulse.call @x(%d1, %dt1) : ... }

A loop whose rounds hold such calls stays rolled, and may carry the
measurement to the next round or out of the loop.

A call keeps its function's schedule: the function's operations keep their
places relative to each other wherever the call is placed. Under
``"alap"`` a readout written in place may float later than its sync, to
end with the program, while a readout call cannot: when the qudit's drive
line is needed early, the call starts there and its readout with it (a
readout call at 74, where the same readout written in place is at 90 and
its sync at 74). Both schedules keep every gate and branch after the
measurement at the same cycles.

Under the policies with resource limits (``"rcp"`` and ``"alap_rcp"``) a
call takes all its lanes at one start, its sync included: it starts where
every pulse of its function finds a lane free. A readout call therefore
starts where its readout finds a readout lane, and its sync with it, while
in the same readout written in place the sync is placed as soon as both
lines are free and only the readout waits for the lane. So the call can
start later than in place under ``"rcp"``, and under ``"alap_rcp"`` either
way. Its readout line is held as in place: the next readout on the line
starts no earlier than the feedback latency after the call's readout ends.
Under ``"alap_rcp"`` the program ends with its last readout call's hold, so
the operations placed against the end (on any qudit) may end up to the
feedback latency later than with the same readouts written in place. Two
qudits read out with
one readout lane, then a 40-cycle gate on the second qudit (``rcp``):

.. list-table::
   :header-rows: 1

   * - the readouts
     - first readout
     - second readout
     - gate on the second qudit
   * - as calls
     - call at 0
     - call at 64 (its sync at 64)
     - 64
   * - written in place
     - readout at 0
     - sync at 0, readout at 64
     - 0

The second readout starts at 64 either way; with the call, the second
qudit's drive line is held from 64, so the gate after it waits. In three
rounds of a distance-3 surface code's size (17 qudits, eight readouts a
round, 4 drive and 2 readout lanes) the same rule starts a drive on one
ancilla at cycle 292, against 208 with the readouts written in place.
Under ``"alap_rcp"``, which places from the end, the difference can fall
the other way (0 against 8 in the same rounds). Whether the call returns
its measurement changes nothing here: it is placed the same.

Under ``"rcp"`` and ``"alap_rcp"`` the function a call runs may have more
drives or readouts at once than the control system runs at once. The call
then runs a copy of it scheduled again under the limits: its operations
alone, from cycle 0, each as early as its lines and the free drive and
readout units allow, each readout holding its line for the feedback latency
as in place, then its phase and frequency changes placed. Each line
keeps its operations in the function's order and only their starts move,
so the copy may last longer than the function, and the call lasts the
copy's length. The copy is a private function of the module, directly after
the function, named after it and the limits: ``@layer.limit4.2`` is
``@layer`` scheduled for four drives and two readouts at once, and a switch
penalty is a third number (``@layer.limit4.2.8``). A function that reads
out is scheduled with the feedback latency as well, and a latency that is
not 0 ends the name (``@measure.limit4.2.lat50``). The copy states
``pulse.scheduled_from = @layer`` and ``pulse.lane_limits = array<i64: 4, 2,
0, 0>`` (drives, readouts, switch penalty, latency). Every call of the function shares one copy, with the same name and
text in every process, and a copy the module already holds for the same
limits is run as it is. The function itself is not changed, and it is not a
program of its own once no call runs it. A function that keeps the limits,
and every function under ``"asap"`` and ``"alap"``, runs as it is written.
On lines whose controller starts operations less often than every cycle
of the program clock the copy is scheduled for their grids as well, and
named after both (``@layer.grid2.limit4.2``; see the grids above).

A backend sees the copy where it sees the call. The module the schedule
passes leave keeps its calls, each naming the function it runs, the copy
included; ``pulse-expand-calls`` writes each call out from that function and
removes the copies and the functions they were made of. ``load`` writes the
calls out the same way, so a loaded program, its export and its simulation
hold the copy's operations, each later by its call's start.

A call of another function of the module is a placed ``pulse.call``: it
states its start and its length (``start_cycles`` and ``duration_cycles``,
with one ``period_cycles`` entry per loop around it), and is written in
place, the callee's operations each that much later. The callee takes and
returns the lines and tones it plays on, is scheduled, records its length
(``pulse.length_cycles``) and holds no loop; a call that lasts longer than
its callee holds the callee's lines until its end. A ``func.call`` is
refused.

.. _loaded-values:

Values of a loaded function
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A function may take its numbers as arguments, so that one function loads
with any system's numbers. A value argument is an ``f64`` or an ``i64``, and
the module names each in ``pulse.param_names``, one name per value argument
in argument order; the qudits are the ``!pulse.qudit`` arguments, wherever
they stand. ``values=`` gives each value by its name, and the function
passes it on to the calls that take it:

.. code-block:: text

   module attributes {pulse.param_names = ["q0.pi_amplitude", "q0.drag_beta"]} {
     func.func private @x(%amp: f64, %beta: f64, %d: !pulse.drive_line, %t: !pulse.tone) -> (...)
         attributes {pulse.length_cycles = 40 : i64, ...} { ... pulse.drag %n, %amp, %sigma, %beta ... }
     func.func @shot(%pi0: f64, %beta0: f64, %q0: !pulse.qudit) {
       %d, %t = pulse.get_drive_line %q0 : ...
       %d1, %t1 = pulse.call @x(%pi0, %beta0, %d, %t) : (f64, f64, ...) -> (...)
       ...
     }
   }

.. lang-only:: rust

   Save :download:`drag.mlir <../rust/user_guide/compilation/drag.mlir>`
   under ``compilation/`` next to the Rust source. ``loaded_arguments``
   lists the names and types retained in signature order.

.. code-block:: python

   program = pulse.load(
       text,
       entry="shot",
       qudits=[system.qudits[0]],
       schedule="asap",
       values={"q0.pi_amplitude": 0.25, "q0.drag_beta": 0.5},
   )
   print(program.generic.parameters, program.arguments)

   recalibrated = program.rebind({"q0.pi_amplitude": 0.31})
   assert [e.start_cycles for e in recalibrated.schedule] == [
       e.start_cycles for e in program.schedule
   ]

.. rust-code:: user_guide/compilation.rs
   :region: loaded_values

.. code-block:: text
   :class: output

   ('q0.pi_amplitude', 'q0.drag_beta') (0.25, 0.5)

.. rust-output::

   ["q0.pi_amplitude", "q0.drag_beta"] [0.25, 0.5]

A value not given, a name the function does not take, a float for an
``i64``, and a number that is not real and finite are refused, naming the
value and the function; so is a module that does not name each value
argument once. A value that sets a length, an ``i64`` or an ``f64`` that
reaches the length of a wait or of a waveform or the bounds of a loop
(through arithmetic, a loop that carries it, a branch that gives it, or a
call), is put in when the function loads, before its schedule is read: the
program's schedule holds every length, and a placed loop may count a
value. A value that sets a length known only when the program runs (through
a branch taken at run time or a number a loop changes) is refused, naming
the value and the function. The other values stay float parameters of the
program, as a compiled kernel's do: ``program.generic.parameters`` names
them and ``program.arguments`` holds their numbers.

``program.rebind(values)`` gives the program with new numbers for some of
them, the others kept. For values that set no length nothing is loaded,
compiled or scheduled again: the program shares its module, every start
stays where it is, and what is computed from a value (an amplitude, a
phase, a frequency) follows it in the schedule, the export and a
simulation.

A new number for a value that sets a length is taken too, by name, when the
function was loaded with ``schedule=``. The first such rebind reads the
module as ``load`` does and keeps one parse of it, with that value an
argument of the function; every later one, of the program or of a program
a rebind gave (``program = program.rebind(...)``), loads a copy of that
parse with the new number and does not read the module again. Every later
step of ``load`` runs as for a fresh load. What follows the
length moves, the calls are placed again, the limits of the control system
are checked again, and the result is the program ``load`` gives with that
number: the same text, schedule and export. A loop that states no period
follows the new length. A function a call runs is timed at the numbers it
is written with; for another number it is timed again, as a gate
definition is (:doc:`../architecture/calibration_database`). Without
``schedule=`` the writer placed every operation, so a new number for a
value that sets a length is refused, naming it: load the function again
with it. Its number as loaded is taken, so
``program.generic.rebind(values)`` with every value gives the program again.

.. lang-only:: rust

   Save :download:`parametric_width.mlir <../rust/user_guide/compilation/parametric_width.mlir>`
   under ``compilation/`` next to the Rust source. The input ``gap_cycles``
   is an integer count of clock cycles.

.. code-block:: python

   program = pulse.load(
       text,
       entry="shot",
       qudits=[system.qudits[0]],
       schedule="asap",
       values={"width": 16, "amplitude": 0.1, "gap_ns": 8.0},
   )
   longer = program.rebind({"width": 40})
   print([(e.start_cycles, e.duration_cycles) for e in longer.schedule])

.. rust-code:: user_guide/compilation.rs
   :region: loaded_width

.. code-block:: text
   :class: output

   [(0, 40), (40, 8), (48, 40)]

.. _loaded-definitions:

Definitions of a loaded function
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A module may call the gates of the quantum system's calibration database
by name (:doc:`calibrations`): a ``pulse.call`` of a function the module
does not hold runs the system's definition of that name. A recalibration
gives a gate a new definition, and ``rebind_definitions`` gives the loaded
program with it, by the name the module calls, as a new program, with its
values as they are and its policy: what a fresh ``pulse.load`` on a system
with the new definition gives. The new definition is a gate kernel's text,
as the system that keeps it gives it. Download the :download:`calling module
<../rust/user_guide/compilation/gate_calls.mlir>` and the
:download:`40-cycle <../rust/targets/calibration_x.mlir>` and
:download:`64-cycle <../rust/targets/calibration_x64.mlir>` definitions.

.. lang-only:: rust

   Save the module under ``compilation/`` next to the Rust source and the
   two definitions under ``../targets/``.

.. code-block:: python

   from pathlib import Path

   import cudaq_pulse as pulse

   text = Path("gate_calls.mlir").read_text()
   x40 = Path("calibration_x.mlir").read_text()
   x64 = Path("calibration_x64.mlir").read_text()
   system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"x": x40})
   program = pulse.load(text, entry="shot", qudits=[system.qudits[0]], schedule="asap")
   swapped = program.rebind_definitions({"x": x64})
   for loaded in (program, swapped):
       print([(e.start_cycles, e.duration_cycles) for e in loaded.schedule])

.. rust-code:: user_guide/compilation.rs
   :region: loaded_definitions

.. code-block:: text
   :class: output

   [(0, 40), (40, 40)]
   [(0, 64), (64, 64)]

The module is not read again. The first swap of a program reads it once,
as ``load`` reads it, and the program and the programs its swaps and
rebinds give keep that read: a swap makes the functions of the changed
definitions alone. A new definition with the timing of the one it replaces
(the same operations on the same lines, at the same starts and lengths,
whatever they drive and at whatever phase or frequency) leaves every call
where it is, and nothing is scheduled again once a swap of the program has
kept its schedule; one that changes a length schedules the program again,
as ``rebind`` does for a value that sets a length.

The program it is called on keeps its definitions. A swap is taken by a
program loaded with ``schedule=``, for a name its calls run as a
definition: a function the module holds itself is not swapped, as ``load``
runs a module function of a definition's name only where it is the
function the definition makes. The result is exactly a fresh ``load``:
a loop that states its period (:ref:`scheduling-stated-period`) keeps it,
a shorter round padded to it and a longer one refused, naming the loop.
Every other loop's rounds, and what follows them on every line, take the
time the new definitions need, as a fresh ``load`` places them, and a swap
back to the old definitions gives the program again. A name the
module does not call, and a definition that is not one or that takes other
values than its calls pass, are refused too. A swap replaces every call of
the name; a compiled kernel does not take it, as its calls are written out
when it compiles: compile the kernel for the system with the new
definitions instead.

Threads
-------

Calls and cache hits take no lock, and the first call for new static
arguments compiles once even when many threads make it at the same time.
The native stages (module construction, passes, scheduling, lowering and JIT
compilation) release the GIL. Simulations of one specialization from several
threads are safe: each sets the module attributes it lowers with and reads
the lowering in one step.

Long Sessions and Memory
------------------------

Compiled kernels share an MLIR context, which keeps every attribute it has
created (constants, qubit frequencies, timing) until it is freed. A context
is retired, and freed once its last kernel is gone, after it has built a
number of modules or a number of packed program words, whichever comes
first. The limits are read from the environment each time a kernel is
compiled:

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Variable
     - Default
     - Meaning
   * - ``CUDAQ_PULSE_CONTEXT_MAX_MODULES``
     - 256
     - Modules built in one context before it is retired.
   * - ``CUDAQ_PULSE_CONTEXT_MAX_WORDS``
     - 1048576
     - Packed program words (8 bytes each) built in one context before it
       is retired.

Each must be a whole number from 1 to 2\ :sup:`40`; any other value makes
compiling raise ``ValueError`` naming the variable. Lower values bound the
memory a long session keeps (a loop that compiles a large program for many
quantum systems, for example) at the cost of creating contexts more often, a
fraction of a millisecond each. ``python -m cudaq_pulse.doctor`` prints the limits in effect,
the process quantum system and the kernel cache size.
