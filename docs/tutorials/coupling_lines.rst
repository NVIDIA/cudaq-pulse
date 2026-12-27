..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Coupling Lines on Your Controller
=================================

.. meta::
   :description: Drive coupling lines from a kernel: flux bias of a transmon or coupler, or the pump of a cat qubit, with a controller output and its limits in volts.

Some controls of a chip are not microwave drives: a flux bias that tunes a
transmon or a coupler, a pump that sets the two-photon exchange of a
stabilized cat. In a kernel each is a coupling line, fetched with
``get_coupling_line`` of the qudits it acts on. This tutorial fetches one,
gives a controller the output that drives it with its limits in volts, sees
a program refused past them, and reads what a backend gets.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      The code runs on the shipped quantum system ``transmon_surface17``:
      the coupling line of the ancilla Z2, its flux tuning, which the shipped
      calibration fits. :doc:`../targets/transmons/target` describes the target.

      All the code of this tab is also one Python script,
      :download:`coupling_lines-transmons.py <scripts/coupling_lines-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The code runs on the shipped two-cat system ``cat_chain:2``: the pump
      of the storage ``C0`` and its buffer ``B0``. The target is in
      development: :doc:`../targets/cat_qubits/target` says what of it runs
      today.

      All the code of this tab is also one Python script,
      :download:`coupling_lines-cat-qubits.py <scripts/coupling_lines-cat-qubits.py>`.

What you'll learn:

- what ``get_coupling_line`` gives on each chip, and how the program lists it;
- how a ``CouplingLine`` of a controller states the output's volts per unit
  of the control, its peak and how fast it may change;
- what a program past those limits gives;
- what a backend reads of a program that holds a coupling line.

Nothing on this page simulates. :doc:`../targets/transmons/tutorials/flux_cz`
simulates a flux CZ, and :doc:`../targets/cat_qubits/target` a pumped cat.

The line a kernel takes
-----------------------

``get_coupling_line(q)`` is the line of one qudit's own tuning, and
``get_coupling_line(a, b)`` the control of the coupling of two. A pulse on
it is real and is driven at baseband, in the unit of the control it reaches
(flux quanta for a transmon's tuning); a line whose coupling turns in the
qudits' references also has a tone, ``line.tone``, and a pulse at that tone
is a parametric pump. The amplitude comes in as a kernel argument:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         import cudaq_pulse as pulse

         chip = pulse.quantum_system("transmon_surface17")
         qubit = chip.qudit("Z2")
         qudits = (qubit,)


         @pulse.kernel
         def detuned_ramsey(q, flux: float):
             flux_line = get_coupling_line(q)
             drive_line = get_drive_line(q)
             drive(drive_line, drive_line.get_calibration(pulse.gates.X90))
             sync(flux_line, drive_line)
             drive(flux_line, gaussian_square(80 * pulse.ns, flux, 8 * pulse.ns, 40 * pulse.ns))
             sync(flux_line, drive_line)
             drive(drive_line, drive_line.get_calibration(pulse.gates.X90))


         def lowered(system, flux):
             return detuned_ramsey.lower(system.qudit("Z2"), flux)


         program = lowered(chip, 0.05)
         for line in program.lines:
             print(line.index, line.role, line.qudits)
         print(type(program.lines[0].component).__name__)

      .. rust-code:: tutorials/coupling_lines.rs
         :region: transmon_line

      .. code-block:: text
         :class: output

         0 coupling (14,)
         1 drive (14,)
         FluxTuning

      .. rust-output::

         0 coupling [14]
         1 drive [14]

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         import cudaq_pulse as pulse

         chip = pulse.quantum_system("cat_chain:2")
         storage, buffer = chip.qudit("C0"), chip.qudit("B0")
         qudits = (storage, buffer)


         @pulse.kernel
         def hold(s, b, pump: float):
             pump_line = get_coupling_line(s, b)
             buffer_line = get_drive_line(b)
             sync(pump_line, buffer_line)
             drive(pump_line, gaussian_square(200 * pulse.ns, pump, 8 * pulse.ns, 160 * pulse.ns), tone=pump_line.tone)
             drive(buffer_line, square(200 * pulse.ns, 0.1))


         def lowered(system, pump):
             return hold.lower(system.qudit("C0"), system.qudit("B0"), pump)


         program = lowered(chip, 0.05)
         for line in program.lines:
             print(line.index, line.role, line.qudits)
         print(type(program.lines[0].component).__name__)

      .. rust-code:: tutorials/coupling_lines.rs
         :region: cat_line

      .. code-block:: text
         :class: output

         0 coupling (0, 1)
         1 drive (1,)
         Table

      .. rust-output::

         0 coupling [0, 1]
         1 drive [1]

The program lists its lines in the order the schedule numbers them.

.. lang-only:: python

   The coupling line also names the component of the quantum system it reaches.

The output that drives it
-------------------------

On the controller, a coupling line is an output of its own, a
``CouplingLine`` named by the qudits it acts on. It states what the
installation adds: ``amplitude_per_volt``, the amplitude at the device per
volt at the output; ``max_volts``, the highest voltage the output gives; and
``max_volts_per_ns``, the most it changes in one nanosecond. The
controller's drive limits (``max_amplitude``, ``max_slew_per_ns``) never
bind it:

.. code-block:: python

   from cudaq_pulse.controller import CouplingLine

   box = pulse.Controller(
       drive_lines=sorted({q.index for q in qudits}),
       coupling_lines=(
           CouplingLine(
               [q.index for q in qudits],
               amplitude_per_volt=0.2,
               max_volts=0.4,
               max_volts_per_ns=0.05,
           ),
       ),
   )
   wired = chip.replace(control_system=pulse.ControlSystem([box]), clock_ghz=chip.clock_ghz)
   program = lowered(wired, 0.05)
   line = program.lines[0]
   print(line.role, line.controller, line.amplitude_per_volt, line.max_volts)

.. rust-code:: tutorials/coupling_lines.rs
   :region: output

.. code-block:: text
   :class: output

   coupling 0 0.2 0.4

.. lang-only:: rust

   The Rust example reads the controller wiring from Python-exported targets
   and passes the resolved output placement to the kernel. The compiler
   checks each coupling output's peak voltage and slew when the pulse
   values are bound, including the transitions to and from idle.

At 0.2 per volt, an amplitude of 0.05 is 0.25 V at the output, inside its
0.4 V; the pulse's Gaussian edges keep it inside 0.05 V per ns.

Past its limits
---------------

Twice the amplitude is 0.5 V, past the output's peak, and its edges are
twice as steep.

The compiler refuses the program and names the line, the pulse's start
cycle, and each limit it exceeds.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         from cudaq_pulse.controller import ControllerLimitError

         try:
             lowered(wired, 0.1)
         except ControllerLimitError as error:
             print(error)

      .. rust-code:: tutorials/coupling_lines.rs
         :region: transmon_limits

      .. code-block:: text
         :class: output abridged

         the program does not fit the control system:
           line 0 (coupling of qudit 14): the drive at 80 reaches 0.5 V; the
             line plays at most 0.4 V (CouplingLine(14).max_volts; 0.1 at 0.2
             per volt)
           line 0 (coupling of qudit 14): the drive at 80 changes by
             0.0512673 V per ns into idle at its end; the line plays at most
             0.05 V per ns (CouplingLine(14).max_volts_per_ns)

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         from cudaq_pulse.controller import ControllerLimitError

         try:
             lowered(wired, 0.1)
         except ControllerLimitError as error:
             print(error)

      .. rust-code:: tutorials/coupling_lines.rs
         :region: cat_limits

      .. code-block:: text
         :class: output abridged

         the program does not fit the control system:
           line 0 (coupling of qudits 0 and 1): the drive at 0 reaches 0.5 V;
             the line plays at most 0.4 V (CouplingLine((0, 1)).max_volts;
             0.1 at 0.2 per volt)

The check counts the change from idle into a pulse's first sample and out
of its last, so a square pulse on a line with a tight ``max_volts_per_ns``
is refused where the same amplitude with soft edges passes.

What a backend reads
--------------------

The controller export's formats have no event for a pulse on a coupling
line, so ``export_to_controller()`` refuses such a program:

.. code-block:: python

   try:
       program.export_to_controller()
   except pulse.UnsupportedError as error:
       print(str(error).split(":")[0])

.. rust-code:: tutorials/coupling_lines.rs
   :region: export_refusal

.. code-block:: text
   :class: output

   this program holds a coupling line, which is not exported

A backend that drives coupling lines from outputs of its own says so with
``coupling_lines = True`` and reads the program in two parts, through two
functions of ``cudaq_pulse.backends`` that
:ref:`writing-backends-coupling-lines` describes: the pulses on coupling
lines, sampled, and the program without them, which exports as any other:

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         from cudaq_pulse import backends


         class FluxBackend:
             name = "flux"
             coupling_lines = True


         lines, pulses = backends._coupling_pulses(FluxBackend(), program)
         print([(line, start, len(samples)) for line, start, samples, *_ in pulses])
         rest = backends._without_coupling_lines(program).export_to_controller(version=2)
         print([(event["kind"], event["start_cycles"]) for event in rest["events"]])

      .. rust-code:: tutorials/coupling_lines.rs
         :region: transmon_backend

      .. code-block:: text
         :class: output

         [(0, 80, 160)]
         [('play', 0), ('play', 240)]

      .. rust-output::

         [(0, 80, 160)]
         [(Drive, 0), (Drive, 240)]

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         from cudaq_pulse import backends


         class FluxBackend:
             name = "flux"
             coupling_lines = True


         lines, pulses = backends._coupling_pulses(FluxBackend(), program)
         print([(line, start, len(samples)) for line, start, samples, *_ in pulses])
         line, start, samples, trips, arms, call, tone = pulses[0]
         print(samples.dtype, samples[100], tone)
         rest = backends._without_coupling_lines(program).export_to_controller(version=2)
         print([(event["kind"], event["start_cycles"]) for event in rest["events"]])

      .. rust-code:: tutorials/coupling_lines.rs
         :region: cat_backend

      .. code-block:: text
         :class: output

         [(0, 0, 200)]
         complex128 (0.05+0j) (1000000000.0, 0.0, [])
         [('play', 0)]

      .. rust-output::

         [(0, 0, 200)]
         I/Q at cycle 100: (0.05, 0)
         tone: 1000000000.0 Hz, 0.0 rad
         [(Drive, 0)]

On the transmon chip the flux pulse starts at cycle 80, after the first
quarter turn, and holds 160 samples, one per program cycle; the export of
the rest holds the two drive pulses around it. On the cat chain the pump
is at the line's tone: its samples are its complex envelope, and its last
field, ``tone``, gives the tone's frequency and phase at its start (and how
each round of a loop around it changes them; it is in no loop here). The
export of the rest holds the buffer's drive alone.

.. lang-only:: rust

   The Rust cat example reads the pump envelope and its starting frequency
   and phase from ``Scheduled::detail()``. The pump occurs outside any loop.

What is not done yet
--------------------

- A pump's tone follows each phase or frequency change of the drive tones
  of its qudits. ``_coupling_pulses`` does not count such a change in the
  tone it gives yet: a program that makes one is refused with
  ``UnsupportedError``.
- ``export_to_emulator`` and ``classical.emulation.emulate`` refuse a
  program that holds a coupling line, and the GPU backend does not simulate
  one.
- A qudit that a call binds (a parameter annotated ``Qudit``) cannot reach
  a coupling line on a control system.

Where to go next
----------------

- :doc:`../user_guide/control_systems`: every field of a ``CouplingLine``,
  and which controller limits hold a coupling line.
- :doc:`../user_guide/operations`: pulses on a coupling line, its tone and
  how ``simulate`` treats them.
- :doc:`../user_guide/writing_backends`: a backend that drives coupling
  lines.
- :doc:`../targets/transmons/tutorials/flux_cz`: a flux CZ kept in the
  calibration database.
