..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Calibration Database
========================

.. meta::
   :description: Inside the calibration database: how a gate definition in the system file becomes a function call, is scheduled and copied, and relates to pulse.load.

A device's gates are kept once, as definitions in its system file, and a
program calls them by name. This page follows a definition from the file
to the operations a controller runs: where it is kept, how a call of it
becomes a call of a function, how the schedule passes place the call and
when they run a copy of that function, what the functions are named, and
how ``pulse.load`` and ``pulse.compile`` relate. The block itself and a
shot that calls it are in :doc:`../user_guide/calibrations`;
:doc:`../tutorials/calibration_database` builds one step by step.

Where the definitions are kept
------------------------------

The ``"calibrations"`` block of a system file holds each definition under
its name, as the text of a module of one ``func.func``. ``QuantumSystem.load``
and ``QuantumSystem.from_dict`` read the block and check each definition
with the native step that makes callees from them (below), with a drive
line and a readout line for each of its qudits, and against the program
clock its schedule counts in. A definition that fails is refused by its
path in the file, ``calibrations.definitions.<name>``.
``QuantumSystem.replace(mlir_definitions=...)`` gives a quantum system its
definitions from Python and checks them the same way. A definition given as
a ``@pulse.kernel`` is first compiled on that quantum system: its module,
whose runtime qudits and float values are the function's arguments, goes
through one native step, ``definition_of_kernel``, which names the function
after the gate, makes the measurements the kernel returns its results, and
keeps of the module's attributes only its program clock and the names of
its values. The system keeps that text, as it keeps a text given.

The quantum system keeps the texts, by name, in ``mlir_definitions``. They
are part of what the system is: two systems with different definitions are
not equal, ``as_dict()`` writes them back (as format
``cudaq-pulse.system/2``), ``replace`` keeps them and checks them again when
it changes the program clock, and a pickled system carries them. They are
not part of its ``fingerprint``; a compiled kernel that calls one is keyed
by the system's definitions too, so it is compiled again for a system with
other definitions.

A definition is found by its name alone. It is a function of the qudits it
plays on, so one ``x`` serves every qudit, and the numbers that differ
from qudit to qudit are its ``f64`` and ``i64`` values, which the program
passes. A qudit whose gate differs in shape, not only in its numbers, has
a definition of its own name (``x_q3``), which its program calls.

From a call to the function it runs
-----------------------------------

A definition takes qudits; a ``pulse.call`` passes lines and tones. One
native step makes the function a call runs from a definition,
``pulse::makeCallee`` (:doc:`../api/calibration_database`), so that
``pulse.load`` and every C++ host get the same function:

- It takes the definition's ``f64`` and ``i64`` values in their order,
  then for each qudit, in order, its drive line and tone and its readout
  line and tone, each where the definition gets that line and the qudit's
  controller has it, then each coupling line the definition gets
  (``pulse.get_coupling_line``), in the order it gets them. It states, in
  ``pulse.coupling_qudits``, the places among its qudits of the qudits each
  coupling line reaches. A qudit the definition reaches through coupling
  lines alone has no line argument of its own. A coupling line is driven
  at baseband (``pulse.drive_baseband``) in a definition; one driven at a
  tone is refused, yet.
- A definition that reads out a qudit whose controller has a drive line
  for it takes that drive line too, and syncs it with the readout line
  before the first readout, so the readout follows the qudit's gates.
- It returns the last version of each line and tone it takes, a coupling
  line's included, then the measurements of its readouts.
- It keeps the definition's schedule and records its length,
  ``pulse.length_cycles``.
- Its name is the definition's and a digest of the function itself:
  ``@x.1d093cdc``, the first 8 hex digits of the SHA-256 of the function
  as printed, without its name. The same definition gives the same name in
  every process and on every platform, whatever else the module holds, and
  its calls share one function. The digest follows MLIR's printer, so a new
  MLIR (an LLVM update) or a change to the dialect's printed form can
  rename the functions; the lit tests of the step state the digests, so
  that such a change shows there.

``cudaq-pulse-opt --pulse-make-callees`` runs the step on each private
function of qudits in a module, with both lines for each qudit
(:doc:`mlir_passes`).

``pulse.load`` takes the module as text, and before it reads the module
it makes the function of each call of a name that the module does not
hold, or only declares, and that the quantum system defines. It renames
the call to that function, which it adds to the module once. A module
that holds a function of a definition's name runs it only where it is the
function the definition makes; another is refused, naming it. A call of a
name that is neither a function of the module nor a definition is
refused. A call of a definition that gets coupling lines hands it the
coupling lines of the qudits whose other lines it passes (a CZ called on
qudits 3 and 4 is handed the line of 3 and 4); one that hands it the line
of other qudits is refused, naming both.

Placing calls
-------------

A call that states no start is placed by the schedule pass on the module,
by the function it runs, line by line: a line that
function first uses at its cycle 40 is free for the caller until then, and
the function's operations keep their places relative to each other
wherever the call is placed. The call stays one operation, ``pulse.call``,
and lasts the function's length. A measurement the call returns is usable
where its readout's would be with the operations written in place: after
the readout ends and the feedback latency. A loop whose rounds hold such
calls stays a loop.

Under the policies with resource limits (``"rcp"`` and ``"alap_rcp"``) a
call takes a lane for every pulse of its function at one start, its syncs
included. :doc:`../user_guide/compilation` shows where that places a
readout call against the same readout written in place.

Copies of a function
--------------------

A function whose own schedule cannot run where a call places it runs as a
copy: a private function beside it, each line keeping its operations in
the function's order with only their starts moved. The function itself is
not changed, every call that needs the same copy runs that one copy, and a
copy the module already holds is run as it is. A copy names the function
it was made of in ``pulse.scheduled_from``, the first one where it was made
of another copy. Four things make one today:

- **Resource limits.** Under ``"rcp"`` and ``"alap_rcp"`` a function with
  more drives or readouts at once than the control system runs at once is
  scheduled again under the limits, from cycle 0. The copy states
  ``pulse.lane_limits``: drives, readouts, the switch penalty and the
  feedback latency a readout holds its line for.
- **Grids.** On lines whose controllers start operations less often than
  every program cycle, a call starts on the least common multiple of its
  lines' grids, and a function whose operations do not all start on their
  lines' grids is scheduled again for them, from cycle 0. The copy states
  ``pulse.line_grids``.

  A copy starts each line no earlier than its first operation is written,
  rounded up to the line's grid. Each line keeps the order of its
  operations. A gap between two operations of a line with no wait in it
  may close, as it does where the operations are written out in place. A
  wait of a constant length on a line with a coarser grid lasts the whole
  timesteps that cover it, in place as in a copy: a wait of 1 cycle on a
  grid of 2 lasts 2.

- **Starts not known exactly.** Under ``"rcp"`` and ``"alap_rcp"`` on
  controllers whose starts are not known exactly (no shared reference
  clock, or a clock skew), each pulse of a call takes a lane another
  controller held last only as long after it as their starts may be
  apart, as a pulse written in place does. A copy under the limits is then
  scheduled on the controllers of the call's lines, and states
  ``pulse.line_spreads``: how far apart, in program cycles, the starts of
  the controllers of each two of its line arguments may be, each line with
  itself and with each later one.
- **Line delays.** On lines with a delay, the schedule passes keep each
  call at the start they schedule it at, and the call runs a copy of the
  function it runs whose drives, readouts and waits on each line start that
  line's delay later, and whose tone changes each fall in the same gap of
  their tone as the same changes written in place. The copy is made of the
  function the call runs, a copy for grids or limits included, is marked
  ``placed`` (``pulse.schedule_state``), and states ``pulse.line_delays``:
  the delay of the line of each line and tone argument, in program cycles.
  ``pulse.load(..., schedule=)`` schedules the entry on such a control
  system and writes each call out from its delay copy.

The name of a function a call runs is the name of what it was made of,
then these parts, in this order:

.. list-table::
   :header-rows: 1

   * - part
     - where it is
     - example
   * - ``.<digest>``
     - the function ``makeCallee`` made of a definition
     - ``@x.1d093cdc``
   * - ``.grid<g>.<g>...``
     - a copy for grids: the grid of each line argument, in program
       cycles
     - ``@cx.grid4.3``
   * - ``.limit<d>.<r>``
     - a copy under limits: drives and readouts at once
     - ``@layer.limit4.2``
   * - ``.<p>``
     - after the limits, a switch penalty that is not 0
     - ``@layer.limit4.2.8``
   * - ``.lat<n>``
     - after the limits, a feedback latency that is not 0, for a function
       that reads out
     - ``@measure.limit4.2.lat50``
   * - ``.spread<s>.<s>...``
     - after the limits, a copy under limits on controllers whose starts
       are not known exactly: each spread, in the order
       ``pulse.line_spreads`` lists them
     - ``@mz2.limit2.1.spread0.2.0``
   * - ``.delay<d>.<d>...``
     - last, a copy for lines with a delay: the delay of the line of each
       line and tone argument
     - ``@x.delay3.3``, ``@cx.grid12.5.delay3.3.0.0``
   * - ``.own<r>.<r>...``
     - after the delays, where some tone argument was not fetched with
       the line argument just before it: for each line and tone argument,
       the place among them of the line argument a tone was fetched with
       (``n`` for a line, and for a tone fetched with none of them)
     - \-

So ``@mz.<digest>.grid4.3.limit2.2.lat37`` is the function made of the
definition ``mz``, scheduled again for a drive line on a grid of 4 and a
readout line on a grid of 3, under two drives and two readouts at once,
with a feedback latency of 37 cycles. On a drive line 3 cycles late and an
undelayed readout line, its calls would run
``@mz.<digest>.grid4.3.limit2.2.lat37.delay3.3.0.0``. The name says how the
copy was made and fixes what it holds, so it is the same in every process.
In C++,
``pulse::CallOp::getCalledFunction()`` gives the function a call runs, a
copy included, and ``getDefinition()`` the function that one was made of.

What a backend sees
-------------------

The module the schedule passes leave keeps its calls, each naming the
function it runs. ``pulse-expand-calls`` writes each call out at its start
from that function, and removes the functions the calls ran, the copies
and the functions they were made of, once nothing else uses them.
``pulse.load`` writes the calls out the same way once it has
placed them, so a loaded program, its export and its simulation hold each
function's operations, each later by its call's start; a backend reads
them as it reads any program (:doc:`../user_guide/backend_program`).

``pulse.load`` and ``pulse.compile``
------------------------------------

The definitions are read by ``pulse.load``, by ``pulse.compile`` for a
kernel that calls one, ``cz = device.gate("cz")`` then ``cz(a, b, ...)``
or ``call("cz", a, b, ...)`` (:doc:`../user_guide/calibrations`),
and by a C++ host that calls ``makeCallee`` itself. A kernel's own gates
come from the quantum system's calibrations in Python, by gate of
``pulse.gates`` (:doc:`../api/quantum_system_components`), and a compiled
program writes the kernels it calls in place.

A kernel's ``cz(a, b, amplitude=0.21)`` traces to one
``pulse.call`` of the definition's name: its values in the definition's
order, then the lines and tones of its qudits that the callee step takes
for the lines the control system has, fetched as ``get_drive_line`` and
the other line operations fetch them. The passes that run before the
schedule run on the module before the callees are in it; the schedule then
makes each definition's callee with ``makeCallee``, gives a call that
passes another length a copy of it timed for that length, places the
calls and writes them out as ``pulse.load`` does, and verifies the
result. In a kernel whose readouts are numbered (one in a loop, or after a
branch on a measurement), a call states the numbers of the readouts it
makes among the kernel's (``pulse.readout_numbers``), and writing it out
gives them to its callee's readouts.

``pulse.load`` takes a module and the entry function in it, and in order:

#. makes the function of each call of a definition, as above;
#. reads the module and its classical functions, and puts in the values
   ``values=`` gives: a value that sets a length becomes a constant of
   the program, every other one stays a float parameter;
#. gives each call that passes a function numbers that set a length in it
   a copy of the function with those numbers in where a number gives an
   operation another length than written, or, with ``schedule=``, where
   the passes schedule the function again (under resource limits, or on a
   coarser grid), which read its lengths from them; re-timed, each
   operation starts as much later (or earlier) as the latest
   end of what it takes moved, a sync joins its lines at the latest of
   their ends, and the copy records its new length. A definition is timed
   at the number it is written with, and one copy is made per function and
   numbers, named after the function and a digest of the numbers. Without
   ``schedule=``, a call keeps the start it states and lasts its copy's
   length: a call may state its start alone, and one that states its
   length too states the copy's, or is refused naming both;
#. with ``schedule=``, schedules the entry where a compiled program is
   scheduled, with the control system's clocks, placing its calls and
   making their copies, and writes the calls out; as for ``compile``, on a
   control system with controllers ``"asap"`` and ``"alap"`` schedule a
   function they would place past a limit on drives or readouts at once
   with ``"rcp"`` or ``"alap_rcp"`` instead, so its calls run their copies
   under the limits; without it, the entry
   is scheduled already, each of its calls states its start, and each is
   written in place, then each line's delay is applied and the tone
   changes are placed again where ``compile`` places them; a function
   that is ``placed`` already is refused;
#. holds the program, its calls written out, to each controller's
   ``max_program_duration`` as a compiled one is held, and refuses a longer
   one with ``compile``'s error;
#. verifies the schedule, checks its classical calls against their
   latencies and links, and checks the program against what the
   controllers can run, each call's events counted against
   ``max_instructions`` as written out: on a control system with
   controllers, a schedule as written that drives or reads out more at
   once than its limits allow is refused.

The entry may hold coupling lines beside its calls and hand them to the
calls (:doc:`../user_guide/compilation`, "Loading a scheduled function").
A coupling line is a line of the call like any other: ``schedule=`` places
the call by the function's first use of each of its lines, a delay copy
starts its pulses on a coupling line that line's delay later, a call on a
coupling line with a timestep of its own starts on that line's grid, and a
pulse on a coupling line takes no lane under resource limits. A call that
states its start is written out and each of its operations moves with its
own line's delay, as for any call. A call that ``schedule=`` places and
that is handed the drive tone of a qudit a coupling line's tone follows is
refused in ``compile``'s words: the call's changes of that tone would not
turn the coupling line's tone. The program's exports still refuse it; a
backend reads its pulses on coupling lines through the walk of the
scheduled program, each with its waveform and amplitude.

The program it returns is what ``kernel.lower(...)`` returns for a
compiled kernel. ``rebind`` gives it new numbers for its float values,
sharing its module: nothing is placed again, so every start stays. A new
number for a value that sets a length runs the steps from the third on
again: with ``schedule=`` the program is placed again; as written, each call
keeps the start it states, and a length that runs a call into what follows
it, or that a call's stated length does not match, is refused. The first rebind reads the module as
``load`` does and keeps one parse of it; every later one, of the program or
of a program a rebind gave, loads a copy of that parse. The result is the
program a fresh ``load`` with that number gives.
