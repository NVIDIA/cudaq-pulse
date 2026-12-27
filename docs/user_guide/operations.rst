..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _pulse-operations:

Operations and Waveforms
========================

.. meta::
   :description: Every pulse operation a kernel calls: lines, drives, readouts, waits, phase and frequency changes of a tone, and waveforms such as Gaussian and DRAG.

All operations listed here are used as bare names inside ``@pulse.kernel``
functions. They are intercepted during bytecode tracing and lowered
to MLIR operations in the Pulse dialect.

Channel Access
--------------

.. function:: get_drive_line(qudit) -> Line

   Obtain the drive line of a qudit. The line is passed to ``drive()``,
   ``wait()`` and ``sync()``; its tone, ``line.tone``, is passed to the phase
   and frequency ops, as in ``shift_phase(line.tone, math.pi)``. A line is
   one value: it is not unpacked or iterated.

   ``line.tone`` drives the qudit's default transition, which its quantum system's
   model declares (levels 0 and 1 unless the model says otherwise).
   ``line.tones`` maps each transition the model lists, as a
   ``(lower, upper)`` pair of levels, to its tone, so
   ``line.tones[(1, 2)]`` is the tone of the 1-2 transition; the default
   transition's entry is ``line.tone`` itself. A transition the model does
   not list raises a ``KeyError`` that names the ones it does. The mapping is
   read-only.

   A qudit has one drive line for the whole program. The first call
   acquires it; every later call, in the kernel or in a kernel it calls,
   returns the line in its current state. Pulses on it play one after
   another, and phase and frequency changes carry over: ``x90(q); x90(q)``,
   where ``x90`` calls ``get_drive_line(q)`` itself, plays two pulses in
   sequence. A loop whose body acquires the line of a qudit that exists
   before the loop acquires it once, before the loop, and stays rolled.

.. function:: get_readout_line(qudit) -> Line

   Obtain the readout line of a qudit: the same one value per qudit for the
   whole program, with its tone in ``line.tone``. A readout line has only
   its own tone, so its ``line.tones`` holds that one entry.

.. function:: get_coupling_line(*qudits) -> Line

   Obtain the coupling line of a control of the quantum system: of one
   qudit, the line that tunes it; of two, the line of the control of their
   coupling. The qudits name the line as a set, in any order (the IR lists
   them by ascending index), and it is the same one value for the whole
   program, as the other lines are. See
   :ref:`coupling-line-pulses`.

Scheduling Operations
---------------------

.. function:: drive(line, waveform, *, tone=None)

   Play a waveform envelope on a drive line, at the line's own tone or, given
   ``tone=``, at another one, such as ``drive(control, cr, tone=target.tone)``
   for a cross-resonance pulse. On a coupling line it plays the waveform
   itself, at baseband; ``drive(line, waveform, tone=line.tone)`` plays it
   at the line's own tone (a pump), on a coupling line that has one.

.. function:: readout(line, waveform, *, tone=None)

   Acquire a measurement through a readout line, at its own tone unless
   ``tone=`` gives another.

.. function:: probe(line, waveform, *, tone=None)

   Play a probe pulse on a readout line, as ``readout`` plays its pulse,
   without measuring: it returns the probe that ``acquire`` places its
   windows against.

.. function:: acquire(probe, offset, weights, levels=((0, 0, 0), (1, 0, 0)))

   Measure a window of the signal the probe's line receives: from *offset*
   cycles after the probe starts (negative starts it before), as long as
   *weights*. The signal, demodulated at the probe's tone, is integrated
   against the weights' complex conjugate into ``I + i Q``; the outcome is
   the level ``j`` whose row ``(a_j, b_j, c_j)`` of *levels* gives the
   largest ``a_j I + b_j Q + c_j``. *weights* is one complex waveform or a
   pair ``(weights_i, weights_q)``. Windows sit on no line: a probe may have
   several, and they may overlap the probe and what follows it.

   .. code-block:: python

      import cudaq_pulse as pulse

      @pulse.kernel
      def measure(qudit, threshold: float):
          readout_line = get_readout_line(qudit)
          p = probe(readout_line, square(400, 0.05))
          weights = (square(320, 1.0), square(320, 0.0))
          return acquire(p, 64, weights, ((0.0, 0.0, threshold), (1.0, 0.0, 0.0)))

   .. rust-code:: user_guide/operations.rs
      :region: probe

   .. lang-only:: python

      A backend reads the probe and its windows from
      ``ScheduledKernel.detail()`` (:doc:`backend_program`).

   .. lang-only:: rust

      Read the scheduled probe and its windows with ``Scheduled::detail``.
      Each acquisition names the probe in ``Detail::pulses`` and the
      integration weights by waveform index. Use ``Detail::waveform``
      to get the envelope or the weights for sampling. A single-controller
      target supplies the detector assignment for its acquired qudit.

.. function:: wait(line, duration, bounds=None)

   Insert an idle delay of *duration* on a line: an ``int`` number of clock
   cycles or a time, such as ``wait(line, 10 * pulse.ns)`` (see
   :ref:`durations`). A duration computed from ``float`` parameters stays a
   runtime value, rounded to the nearest cycle on each call; *bounds*,
   ``(lowest, highest)`` in cycles or as times, limits it. See
   :ref:`wait-lengths`.

.. function:: sync(line1, line2, ...)

   Synchronize lines to a common time point.
   All lines are padded to the latest time among them. A sync of one line
   does nothing, so ``sync(*[get_drive_line(q) for q in qudits])`` runs for
   one qudit as well as for many; a sync of no lines is an error.

.. function:: call(name, *qudits, **values)

   Run the quantum system's calibration definition *name* on *qudits*, its
   values given by keyword, as one unit; it returns the definition's
   measurements. A number given is the program's value
   ``<qudits>.<name>.<value>``. See :doc:`calibrations`.

.. _coupling-line-pulses:

Pulses on a coupling line
-------------------------

A two-qudit gate made by a baseband control, such as a flux pulse that
tunes a transmon or a tunable coupler, plays on a coupling line. The
amplitude is what the control receives, in the unit of the quantum
system's component (flux quanta from the idle point for a ``FluxTuning``),
real and signed; the values come in as kernel arguments, as any
calibration value does:

.. code-block:: python

   import cudaq_pulse as pulse
   from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
   from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

   qs = pulse.quantum_system(
       name="pair",
       qudits={
           0: PhysicalQudit(
               0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8,
               tuning=FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.5),
           ),
           1: PhysicalQudit(1, 5.1e9, 50.0, 30.0, anharmonicity_hz=-2.0e8),
       },
       couplings=[
           Coupling(
               (0, 1),
               strength_hz=4.0e6,
               control=ExchangeControl(
                   unit="volt", amplitudes=(0.0, 0.2), exchange_hz=(4.0e6, 2.4e7)
               ),
           )
       ],
   )

   @pulse.kernel
   def detune(a, d, amplitude: float, length: int):
       tuning = get_coupling_line(a)         # the line that tunes a
       pair = get_coupling_line(a, d)        # the control of the pair's coupling
       drive(tuning, square(length, amplitude))
       drive(tuning, square(length, -amplitude))   # back, with no net amplitude
       sync(tuning, pair, get_drive_line(a))
       wait(pair, 20 * pulse.ns)

   lowered = detune.lower(qs.qudits[0], qs.qudits[1], 0.31, 60)

.. rust-code:: user_guide/operations.rs
   :region: detune

A coupling line plays at baseband: ``drive(line, waveform)`` plays the
waveform itself. The phase a detuned qudit gains is not tracked for it: a
calibration corrects it with ``shift_phase`` on the qudit's drive tone. A
waveform played at baseband is real: a complex amplitude or a DRAG pulse
with a nonzero ``beta`` on it is a ``CompilationError``, at the kernel's
line where the kernel says so and when the program is verified otherwise
(a ``beta`` that is a kernel argument is not known to be 0).

The line of two qudits whose coupling's operator turns in the qudits'
references also has a tone, ``line.tone``, at the frequency it turns at:
``|p f_a + q f_b|`` for the operator's level changes ``(p, q)``, so 2 GHz for
``operator=lambda a, b: a @ a @ b.conj().T`` of qudits at 5 and 8 GHz, and
``|f_a - f_b|`` for the model's exchange. ``drive(line, waveform,
tone=line.tone)`` plays the waveform at that tone, a parametric pump: any
waveform, complex too, which the coupling's ``control`` takes as it is
(a function of the complex amplitude that gives Hz, complex where the
rate has a phase; a ``Table`` or an ``ExchangeControl`` gives its value at
the amplitude's modulus, turned by its phase). The phase and frequency ops change the tone as a drive
line's, and a phase or frequency change of either qudit's drive tone (a
virtual Z) turns the pump with it, scaled by the level change the operator
makes of that qudit (``2 x`` for a ``shift_phase(x)`` of the storage of
``a^2 b^dagger``, ``-x`` of the buffer), so the pump stays on the axis the
drives use. Each such change counts from where the program places it on
the timeline (after the waits and syncs before it on its qudit's line), not
from where the kernel writes it, and the compiler does not fold it into a
later pulse. A pump pulse takes the changes placed by its start; one placed
while it plays is a ``CompilationError`` naming the qudit and the time.
``set_phase`` and ``set_frequency`` on a qudit's drive tone that a pump
follows are refused, naming the ``shift_phase`` that says it. A line of
one qudit, an operator that does not turn, or one that turns at two
frequencies has no tone (a ``CompilationError`` names why), and a
coupling line plays at no other tone. ``line.tones`` holds the one tone,
by the level changes of the operator's part it is at. ``simulate`` takes a
pump in the rotating-wave form: with ``G = control(A) - control(0)`` at the
complex amplitude and ``theta`` the tone's phase, the pulse's real
modulation ``2 Re(G e^{-i theta})`` keeps, on each part of the operator,
the half that turns at ``|w| - f`` (the part's frequency ``w`` less the
tone's ``f``) and drops the half at ``|w| + f``; a part that does not turn
takes none. A
calibrated pulse (a ``DragPulse``, a ``ReadoutPulse``, a ``FluxCZ``) does
not play on it: a coupling line has no calibrated gates yet. ``wait`` and
``sync`` take it as any line, and it schedules as a line of its own, so a pulse on
it plays while the qudit's drive and readout lines play theirs. In
``lowered.schedule`` an event on a coupling line has the lowest of the
line's qudits as its ``qudit``. ``lowered.lines`` lists the program's lines, drive,
readout and coupling, in the order ``event.line`` numbers them: each with
its ``role`` and ``qudits``, and a coupling line with the ``component`` it
reaches, the qudit's ``tuning`` or the coupling's ``control``. With a
control system a line also has the ``controller`` that plays it, its
``delay_ns`` and its ``output_qudits``, every qudit that output reaches: the
lines of the qudits that share a drive or readout line have the same.

The line must exist. Without a control system, the quantum system must
have the control of exactly those qudits: the one qudit's tuning
(``PhysicalQudit(..., tuning=...)``), or the control of the coupling of the
two (``Coupling(..., control=...)``); a pair coupled through charge
(``charge_coupling_hz``) has no line of its own, and the error names the
qudits' lines. With a control system, one of its ``CouplingLine``\ s
must act on exactly those qudits, and the error names the lines that reach
them. The line of a qudit that a call binds (a parameter annotated
``Qudit``) can only be checked when the qudit is bound; a kernel with no
control system has no such check, so the line is a ``CompilationError``
there, and with a control system such a program does not compile yet (an
``UnsupportedError``): pass the qudit as a static argument (leave its
parameter unannotated).

A coupling line first fetched inside a loop is fetched once per program as
well, but that loop is unrolled; fetch the line before the loop to keep the
loop rolled. A program that holds a coupling line compiles for a control
system, which checks the limits of the controller that declares the line
on it (see "Coupling lines" in the control systems guide), and
``pulse.simulate`` simulates it. The formats of ``export_to_controller``
and ``export_to_emulator`` hold no pulse on one: both raise
``UnsupportedError``. ``classical.emulation.emulate`` does not
play a pulse on a coupling line yet either, and raises ``UnsupportedError``
too, as do the program's operator forms (``lowered.mlir("qop")``,
``"cudm"``, ``"llvm"``), which ``simulate`` does not need for it, and its
``summary()`` (``cudaq_pulse.summary``), which counts the lines a
controller plays; so does a program that holds
a coupling line beside a classical call, a kernel with its own
``schedule=`` (compile with ``flatten_schedules=True``) or a value a
measurement selects while the program runs, even when the line is never
used. ``pulse.load`` loads a function that holds a coupling line as the
compiled kernel (see "Loading a scheduled function" in the compilation
guide). Idle replacement (``replace_idle``) counts a
pulse on a coupling line as each qudit the line reaches being busy, as the
qudit's own readout is: an idle window ends where the pulse starts, and the
rest is filled. A fill drives drive lines, and a coupling line only at
its tone and only one that reaches the fill's own qudit. Beside none of those, a coupling line that is fetched and never
used is dropped, as any unused line: the program exports and simulates. The calibrated two-qudit gate of a
coupling, played as one call, comes with a later release.

``simulate`` plays a pulse on a coupling line with what the quantum system
it simulates says of the control. On the line of one qudit, the pulse's
amplitude at each program cycle moves the qudit's levels by its tuning's
change from amplitude 0: its frequency, and its anharmonicity where the
tuning gives one (for a ``FluxTuning``, the transmon circuit at that
flux); on the line of a pair, it changes the pair's exchange by its
control's. A tuning or a control is called with the pulse's samples as an
array, or at each sample where it does not take one. The step of the
integrator is shortened where a pulse moves a frequency faster than the
step given follows. The CPU backend simulates such a program; the GPU
backend and a qudit that a call binds are ``UnsupportedError`` for now,
and a qudit with no tuning on the simulated system is a ``NotFoundError``
that names it. A pair coupled through charge acts through the static
exchange of the two qudits as their frequencies move; the change of its
matrix elements with the flux is not modelled yet.

Phase and Frequency Control
---------------------------

These operations modify the rotating frame of a tone channel.

.. function:: shift_phase(tone, phase)

   Advance the tone's frame phase by *phase* (radians): a virtual Z rotation
   by *phase*, in the convention of McKay et al., PRA 96, 022330 (2017). A
   pulse played after it turns about an axis rotated by ``-phase``, so
   ``shift_phase(t, pi / 2)`` followed by an X90 pulse is an X90 about the
   -Y axis. It takes no time, and ``Pass.FOLD_PHASES`` folds it into the next
   drive. See :ref:`virtual-z`.

.. function:: set_phase(tone, phase)

   Set the tone's frame phase (radians), with the same sign as
   ``shift_phase``.

.. function:: shift_frequency(tone, frequency)

   Add a relative frequency offset (Hz) to the tone.

.. function:: set_frequency(tone, frequency)

   Set the absolute frequency (Hz) of the tone. The phase carries over
   continuously.

In the qudit's frame, which rotates at the frequency its 0-1 drive tone
plays at (its ``dressed_frequency_hz``), a tone at
``w_tone`` drives with ``H = (A/2)(E a^dagger + E^* a)`` and
``E(t) = envelope(t) exp(-i theta(t))``, where the frame phase
``theta(t) = theta_0 + (w_tone - w_q) t``: a tone above the qudit runs ahead of
its frame. The 1-2 transition of a transmon is driven resonantly by a tone at
``w_q + alpha``.

.. themed-figure:: figures/frame_phase.svg
   :alt: The phase of a drive tone's frame against time, above the three X90 pulses that take it. A shift_phase of π/2 at 40 ns is a step; a shift_frequency of +2.5 MHz at 80 ns makes the phase rise steadily from there. The phase each pulse starts with: 0 for the pulse from 0 ns, π/2 for the pulse from 40 ns, π for the pulse from 180 ns. Each pulse's small Q quadrature is drawn dashed.
   :width: 100%

   A frame over three X90 pulses: ``shift_phase(tone, pi / 2)`` after the
   first, and ``shift_frequency(tone, 2.5e6)`` and a 100 ns wait after the
   second. A phase shift is a step and a frequency shift a slope; each
   pulse takes the phase the frame has when it starts. Dashed blue is a
   pulse's Q quadrature.

.. _virtual-z:

Phase frames and virtual Z gates
--------------------------------

A Z rotation needs no pulse: advancing a tone's frame phase by ``phi``
turns every later pulse at that tone about an axis rotated by ``-phi``,
which is the same as applying ``Rz(phi) = exp(-i phi Z / 2)`` to the qudit
before those pulses. The phase gates ``pulse.gates.Z``, ``S`` and ``T`` are
these virtual Z rotations, by pi, pi / 2 and pi / 4 (each equal to its gate
up to a global phase). ``get_calibration`` gives each as a ``VirtualZ``, and
``drive(line, it)`` plays it as ``shift_phase(line.tone, phase_rad)``: it
takes no time and adds no error.

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def t_state(q):
       d = get_drive_line(q)
       drive(d, d.get_calibration(pulse.gates.Y90))   # |0> to |+>
       drive(d, d.get_calibration(pulse.gates.T))     # |+> to |T>, a frame change

.. rust-code:: user_guide/operations.rs
   :region: t_state

The sign convention is that of McKay et al., PRA 96, 022330 (2017): a
positive phase is a positive rotation about +Z, so ``T`` takes ``|+>`` to
``(|0> + e^{i pi/4} |1>) / sqrt(2)``. There are no inverse gates; a
calibration's ``replace`` gives one, ``t.replace(phase_rad=-t.phase_rad)``.

The frame is bookkeeping on the control side, so it changes what later pulses
do, never the state itself. ``simulate`` returns the state in the frame: a
virtual Z after the last pulse leaves ``density_matrix`` as it was, and the
state in the logical basis is ``Rz(phi)`` applied to it, for ``phi`` the
phase the qudit's tone has accumulated. Two consequences:

- A readout cannot see a virtual Z played just before it: a Z rotation
  leaves the populations a readout measures as they were.
- A pulse played after it, such as a tomography rotation before a readout,
  sees the frame and measures the logical state.

A virtual Z shifts the frame of one tone. A pulse played on another line at
that tone, such as a cross-resonance drive at the target's tone, sees the
shift; a pulse at another tone, such as the 1-2 tone, does not. A phase gate
of another transition, ``get_calibration(pulse.gates.S, transition=(1, 2))``,
is played at that tone: ``drive(d, s12, tone=d.tones[(1, 2)])``.

Waveform Constructors
---------------------

Each constructor returns a waveform value that can be passed to
``drive()`` or combined with waveform arithmetic. A *duration* or *width* is
an ``int`` number of clock cycles or a time such as ``20 * pulse.ns``;
*sigma* and *beta* take clock cycles, fractional too, or times. See
:ref:`durations`.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Function
     - Description
   * - ``gaussian(duration, amplitude, sigma)``
     - Gaussian envelope with standard deviation *sigma*:
       ``amplitude * exp(-(t - duration / 2)**2 / (2 * sigma**2))`` at time
       ``t`` from the start of the pulse. It is cut off at the ends of
       *duration*, with no offset subtracted: with ``duration = 4 * sigma``
       it starts and ends at about 14% of *amplitude*.
   * - ``square(duration, amplitude)``
     - Constant-amplitude (flat-top) envelope
   * - ``drag(duration, amplitude, sigma, beta)``
     - DRAG pulse for leakage suppression: ``G + i beta dG/dt`` for the
       Gaussian ``G``, with *beta* in clock cycles or a time, like *sigma*.
       Leakage of a transmon is smallest near ``beta = -1 / alpha``, for the
       anharmonicity ``alpha`` in radians per clock cycle (``2 pi f_alpha /
       f_clock``, negative for a transmon).
   * - ``cosine(duration, amplitude)``
     - Raised-cosine envelope:
       ``amplitude * (1 - cos(2 * pi * t / duration)) / 2`` at time ``t``
       from the start of the pulse. It starts at 0, peaks at *amplitude*
       in the middle, and returns to 0 at the end.
   * - ``tanh_ramp(duration, amplitude, sigma)``
     - Hyperbolic tangent ramp:
       ``amplitude * (1 + tanh((t - duration / 2) / sigma)) / 2`` at time
       ``t`` from the start of the pulse. It passes *amplitude* / 2 at the
       midpoint ``t = duration / 2``, rising from
       ``amplitude * (1 - tanh(duration / (2 * sigma))) / 2`` at the start
       to ``amplitude * (1 + tanh(duration / (2 * sigma))) / 2`` at the end:
       with ``duration = 4 * sigma``, about 2% and 98% of *amplitude*.
   * - ``gaussian_square(duration, amplitude, sigma, width)``
     - Flat-top pulse with Gaussian rise/fall edges: with
       ``edge = (duration - width) / 2`` the length of each edge, the
       envelope is ``amplitude * exp(-(t - edge)**2 / (2 * sigma**2))``
       while it rises, *amplitude* on the flat top, and
       ``amplitude * exp(-(t - (duration - edge))**2 / (2 * sigma**2))``
       while it falls. It starts and ends at
       ``amplitude * exp(-edge**2 / (2 * sigma**2))``.
   * - ``custom(duration, envelope_fn)``
     - A Python function ``f(t)`` of the time in clock cycles, sampled while
       tracing (below)
   * - ``custom_samples(samples, sample_rate_ghz=None)``
     - Waveform from a non-empty sequence of at most 252 real-valued samples
       (250 at a controller's own rate), made for one sample per clock cycle
       or for ``sample_rate_ghz`` (below)

For ``gaussian_square``, ``width`` is the flat-top width;
``duration - width`` must be a positive even number of clock cycles so the
two edges have the same integer duration.

.. _operations-waveform-explorer:

.. rubric:: Waveform explorer

Pick a waveform and move its sliders or type a value; the line under the
plot is the call that makes it. *combine* applies the waveform arithmetic
below to a second waveform, and *modulate* shows the drive in the qudit's
frame (see :ref:`conventions-frames`).

.. only:: html

   .. raw:: html

      <div class="pulse-waveform-explorer" data-shape="drag"></div>

.. themed-figure:: figures/waveform_envelopes.svg
   :figclass: pwe-fallback
   :width: 100%
   :alt: The I and Q envelopes of gaussian, drag, cosine, tanh_ramp,
         gaussian_square and square, each 40 clock cycles long.

   I (solid) and Q (dashed) of each parametric waveform, 40 clock cycles
   (20 ns) long, as ``sample_waveform`` samples them. With JavaScript on,
   the explorer replaces this figure.

.. lang-only:: rust

   :example:`29_waveform_envelopes.rs <rust/29_waveform_envelopes.rs>`
   compiles all eight envelopes, samples them with
   ``cudaq_pulse::export::sample_waveform`` and can save the I and Q traces
   as an SVG.

``custom(duration, f)`` calls ``f`` once per sample of the lines it plays on
while the kernel is traced, at the middle of each sample, and holds each
value until the next: the IR records the ``custom_samples`` of those values,
so a custom envelope compiles, schedules and simulates on the CPU and the
GPU like the built-in ones. On the program clock that is once per clock
cycle (``t = 0.5, 1.5, ..., duration - 0.5``); a controller with its own
clock, or several samples per cycle, plays at its own rate, and ``f`` is
sampled at that rate (at half the clock, ``t = 1, 3, ...``). Built-in
envelopes are evaluated continuously, so a function that reproduces one,
such as a Gaussian for ``gaussian``, matches it up to that sampling. ``f``
must be defined outside the kernel and return real numbers that do not
depend on kernel parameters; scale the waveform by a parameter with
``wf_scale(custom(duration, f), amplitude)``. The duration must be known
while tracing and at most 252 samples (250 at a controller's own rate), the
length of one sample record; play a longer envelope as consecutive drives.

A ``custom_samples`` array is made for one rate and plays only at that
rate: one sample per clock cycle, or ``sample_rate_ghz``. On lines whose
controller plays another rate (its ``sample_rate_ghz``)
it is a compile error, never a pulse that lasts longer or shorter than the
samples were made for; resample the array for the line and pass its rate,
or use ``custom``:

.. code-block:: python
   :class: fragment

   @pulse.kernel
   def raw(q):
       d = get_drive_line(q)
       # 1 GHz samples, for a controller at half of a 2 GHz program clock:
       # 8 samples last 16 clock cycles.
       drive(d, custom_samples(samples_1ghz, sample_rate_ghz=1.0))

.. rust-code:: user_guide/operations.rs
   :region: samples

.. _operations-area:

Ask for a rotation: ``area=``
-----------------------------

Every waveform constructor also takes the rotation it should make, in place
of an amplitude: ``area=`` in radians on the transition of ``tone=``, which
names the line, its qudit and the transition (``d.tone`` for the qudit's
default transition, ``d.tones[(1, 2)]`` for another). The constructor solves
the numbers it was not given from the qudit's Rabi rate and returns an
ordinary waveform holding them, so it prints, exports, combines and is
chosen in a measured ``if`` as any other:

.. code-block:: python

   import math

   import cudaq_pulse as pulse

   qs = pulse.quantum_system("transmon_surface17")


   @pulse.kernel
   def pi_pulses(q):
       d = get_drive_line(q)
       drive(d, gaussian(40 * pulse.ns, area=math.pi, tone=d.tone))   # amplitude solved
       drive(d, gaussian(amplitude=0.2, area=math.pi, tone=d.tone))   # length solved
       drive(d, gaussian(area=math.pi, tone=d.tone))                  # both solved
       drive(d, drag(area=math.pi, tone=d.tones[(1, 2)]), tone=d.tones[(1, 2)])


   events = pi_pulses.lower(qs.qudits[0]).export_to_controller()["events"]
   for event in events:
       print(event["waveform"]["params"])
   x = qs.qudits[0].get_calibration(pulse.gates.X)
   assert events[0]["waveform"]["params"]["amplitude"] == x.amplitude   # 0.1313: the X

.. rust-code:: user_guide/operations.rs
   :region: rotation_area

Rust's ``gaussian_area_auto`` and ``drag_area_auto`` use the default
shape parameters on a dedicated physical drive with a linear response.

.. lang-only:: rust

   Use ``area_pulse`` with ``AreaEnvelope`` for a square, raised cosine,
   Gaussian, or tanh ramp. ``AreaLength`` selects a fixed duration, an
   explicit peak ceiling, or the target's automatic limits. Use
   ``gaussian_square_area`` to solve a flat-topped Gaussian under the same
   duration choices.
   Use ``gaussian_square_area_with_shape`` to set sigma and the flat-top
   width for a fixed duration. Use ``gaussian_area_with_sigma`` and
   ``tanh_ramp_area_with_sigma`` to set sigma for a fixed duration, or
   ``drag_area_with_shape`` to set both sigma and beta for a transition.
   Use ``shaped_area_pulse`` with a Gaussian, tanh ramp, or DRAG
   ``AreaShape`` to keep sigma fixed while solving the duration from a
   known rotation. Choose a peak ceiling or the target's automatic limits.
   With ``AreaShape::GaussianSquare(sigma)``, the flat top is inferred
   and the rotation can be a runtime parameter.
   Use ``custom_area`` to sample a function on the drive's clock grid or
   ``custom_samples_area`` to scale existing samples. Both take a signed
   rotation in radians.

The rotation of a pulse is the Rabi rate integrated over it, ``integral
Omega(A s(t)) dt`` for the envelope ``A s(t)``; the qudit's drive gives
``Omega`` (``Drive.rabi_rate_rad_per_ns``). A ``Drive`` or ``MicrowaveDrive``
is linear, ``Omega(A) = A r`` with ``r`` its ``amplitude_scale_rad_per_ns``
(else the scale its published ``X`` makes, else 1.0) times ``sqrt(upper)``
on a ladder transition ``(upper - 1, upper)``: the amplitude is then
``area / (r S)``, ``S`` the envelope's area at amplitude 1. A drive line
that states its own ``amplitude_scale_rad_per_ns`` uses it on its
transition. A negative area turns the other way. The area is that of a
resonant drive: a tone moved off its transition (``shift_frequency``)
turns the qudit less, and ``area=`` does not count that. What is solved
depends on what the call gives:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Given with ``area=``
     - Solved
   * - a duration
     - the amplitude
   * - an amplitude
     - the length: the fewest whole cycles that reach the area with the
       amplitude as a ceiling; the amplitude is then trimmed so the area is
       exact
   * - neither
     - the length and the amplitude: the shortest pulse whose spectrum stays
       clear of the neighbouring transition and whose amplitude stays within
       the controller's ``max_amplitude``
   * - both
     - nothing: a ``CompilationError`` naming the conflict

Shape parameters not given scale with the length: the *sigma* of
``gaussian``, ``drag`` and ``tanh_ramp`` is a quarter of it, and a ``drag``
without *beta* takes ``-1 / alpha``, the anharmonicity in rad/ns (0 on a
qudit without one). ``gaussian_square`` solves its flat top instead: its
edges last at least ``2 * sigma`` each (*sigma* an eighth of a given length,
or that of the shortest clear Gaussian), and the flat top is the whole
cycles left or needed. ``custom`` and ``custom_samples`` keep their length
and are scaled (``wf_scale``); their area is the sum of their samples times
the time each lasts.

**The bandwidth rule.** A pulse is clear of the neighbouring transition, a
qudit's anharmonicity ``alpha`` away on a ladder, when the magnitude of its
envelope's spectrum ``|F(w)|`` stays within 1% of ``|F(0)|``, the area, at
every detuning ``w`` from ``2 pi |alpha|`` out: first-order the drive
reaches the neighbouring transition through that part of the spectrum. A
shape whose parameters scale with its length ``T`` has
``|F(w)| / |F(0)|`` a function of ``w T`` alone, so the rule is a shortest
length per shape (``|alpha|`` in GHz, the length in ns). With
``|alpha| = 184 MHz`` on a 2 GHz clock:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Shape
     - Shortest clear length
     - At 184 MHz
   * - ``cosine``
     - ``2.80 / |alpha|``
     - 31 cycles (15.5 ns): no step at its ends
   * - ``gaussian``, ``drag``
     - ``6.68 / |alpha|``
     - 73 cycles (36.5 ns): the 14% step at its ends sets it
   * - ``square``
     - ``31.5 / |alpha|``
     - 343 cycles (171.5 ns): sidelobes fall as ``1 / w``
   * - ``tanh_ramp``
     - ``31.6 / |alpha|``
     - 344 cycles (172 ns): a step at its end

A ``drag`` is checked as its Gaussian: with ``beta = -1 / alpha`` its
derivative term cancels the spectrum at the neighbouring transition the
anharmonicity points to and doubles it on the other side, where a
``drag`` on a transition above ``(0, 1)`` has a neighbour, which then sees
up to about 2% of the area. A shape with a *sigma* given is checked at each
length, and one whose *sigma* is too small to be clear at any length is
refused at once, naming the least *sigma* that is. On a qudit that
states no anharmonicity (a carrier per transition, or none given), the
amplitude limit alone bounds the pulse, and a call without a duration or
an amplitude needs the controller's ``max_amplitude``.

**Fine-tuning.** The common error of every area pulse on a qudit is its
Rabi rate: measure it and set it on the qudit's drive, and every ``area=``
pulse on that qudit follows. A per-gate residual on top goes on the
calibration: a ``DragPulse`` with ``area_rad`` in place of ``amplitude``
gives ``get_calibration`` the amplitude of that rotation, and ``X90``,
``Y`` and ``Y90`` derived from such an ``X`` follow it:

.. code-block:: python

   import math

   import cudaq_pulse as pulse
   from cudaq_pulse.gates import X
   from cudaq_pulse.quantum_systems import DragPulse, MicrowaveDrive, PhysicalQudit

   microwave = MicrowaveDrive(amplitude_scale_rad_per_ns=1.0)
   stored = pulse.quantum_system(
       name="chip",
       qudits={0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8, drive=microwave)},
   )
   measured = 1.03   # rad/ns at amplitude 1, from a Rabi curve
   q = stored.physical_qudits[0]
   tuned = stored.replace(
       qudits={0: q.replace(drive=microwave.replace(amplitude_scale_rad_per_ns=measured))}
   )
   x = DragPulse(duration_ns=40.0, sigma_ns=10.0, area_rad=math.pi * 1.004)
   tuned = tuned.replace(qudits={0: tuned.physical_qudits[0].replace(calibrations={X: x})})
   amplitude = tuned.qudits[0].get_calibration(X).amplitude
   area_ns = 10.0 * math.sqrt(2 * math.pi) * math.erf(40.0 / (2 * math.sqrt(2) * 10.0))
   print(amplitude)   # 0.1279..., pi * 1.004 / (1.03 * 23.93)
   assert amplitude is not None
   assert math.isclose(amplitude, math.pi * 1.004 / (measured * area_ns))

.. rust-code:: user_guide/operations.rs
   :region: calibrated_area

.. code-block:: text
   :class: output abridged

   0.1279...

A system file writes ``area_rad`` only for a pulse that has one; files
without it load as before.

**Sweeping the area.** A float kernel argument given as the area, with the
length fixed, is a runtime value: the amplitude is the area times a number
known while the kernel compiles, so a sweep compiles once:

.. code-block:: python

   import math

   import cudaq_pulse as pulse

   qs = pulse.quantum_system("transmon_surface17")


   @pulse.kernel
   def rabi(q, area: float):
       d = get_drive_line(q)
       drive(d, gaussian(40 * pulse.ns, area=area, tone=d.tone))


   compiled = pulse.compile(rabi, quantum_system=qs)
   for k in range(51):
       compiled.lower(qs.qudits[0], -math.pi + 2 * math.pi * k / 50)
   print(compiled.cache_info().compiled)   # 1

.. rust-code:: user_guide/operations.rs
   :region: area_sweep

Rust's ``drive_gaussian_area`` uses the physical carrier's dedicated default
``(0, 1)`` drive and its linear Rabi rate from the quantum system. The area
parameter binds to a concrete schedule on each call to ``lower``.

Without a duration the length is solved while the program runs as well:
it is the same formula of the area, rounded up to whole cycles in the
module, so a sweep still compiles once and each length is the one a
compile for that value gives:

.. code-block:: python

   import math

   import cudaq_pulse as pulse

   qs = pulse.quantum_system("transmon_surface17")


   @pulse.kernel
   def rabi_length(q, area: float):
       d = get_drive_line(q)
       drive(d, gaussian(amplitude=0.05, area=area, tone=d.tone))


   compiled = pulse.compile(rabi_length, quantum_system=qs)
   lengths = [
       compiled.lower(qs.qudits[0], math.pi * k / 4).export_to_controller()["events"][0][
           "waveform"
       ]["params"]["duration"]
       for k in range(1, 5)
   ]
   print(lengths, compiled.cache_info().compiled)

.. rust-code:: user_guide/operations.rs
   :region: area_length_sweep

Rust's ``drive_gaussian_area_with_ceiling`` solves the length on the
dedicated default drive with the specified peak amplitude ceiling.

A shape with a *sigma* given has no such formula: with a runtime area it
needs the duration (or leave *sigma* out). A drive whose response is not
linear takes its area while the kernel compiles.

**What is refused.** ``area=`` needs ``tone=``; a readout line's tone, a
qudit that is a runtime parameter (annotated ``Qudit``) and a drive that
states no Rabi response (a ``Drive`` subclass without its own
``rabi_rate_rad_per_ns``) are ``CompilationError`` naming what is missing. On
a broadcast line, ``qudit=`` says whose rotation it is, and is needed when
the qudits' rates differ or a response is not linear. A waveform made with
``area=`` (or arithmetic of one) and driven on a line of another qudit, or
on a readout or coupling line, is refused at that ``drive``.

**Driven at another tone.** The area stays with the waveform: driven at
another tone of its qudit, or on a line of the qudit with its own
``amplitude_scale_rad_per_ns``, it is solved again for that rate, scaled so
that it makes the same rotation there (``d.tones[(1, 2)]`` is ``sqrt(2)``
faster than ``d.tone`` on a ladder). Its length stays the one solved for
``tone=``, and whether that length is clear of the neighbouring transition
is judged for the transition of ``tone=``. A runtime area is solved again
the same way. A waveform that holds more than area waveforms of one rate,
scaled and summed (a sum with another waveform, say), or one of a drive
whose response is not linear, cannot be solved again and is refused there;
make it with ``tone=`` of the tone it is driven at.

.. lang-only:: rust

   Use ``area_pulse_with_tone`` to calibrate a waveform for a transition
   selected by ``transition_tone``. Play it on the same physical carrier
   with ``drive`` for the line's default tone or ``drive_with_tone`` for
   another transition. The recorder uses the ratio of the calibration rates
   and retains the original duration. An area pulse on a broadcast line
   calibrates every qudit on that line when they share a Rabi rate. When
   their rates differ, use ``area_pulse_for_qudit`` to choose whose rotation
   to calibrate. The drive reaches every qudit on the shared line.

   Register a nonlinear Rabi response with
   ``QuantumSystem::set_rabi_response``. The callback takes the
   amplitude, physical qudit, and transition, and returns radians per
   nanosecond. Rust evaluates it during kernel recording to solve a literal
   rotation. Play the waveform at the transition used to solve it, and
   select its physical carrier when using a broadcast line.

   A recorded loop can reuse a waveform from outside the loop. When each
   round transforms the waveform from the previous round, use a Rust
   ``for`` loop with an assignment to expand the rounds during recording.

Waveform Arithmetic
-------------------

Waveforms combine with Python's operators inside kernels, or with the
functions they stand for:

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def combined_waveform(qubit, duration):
       drive_line = get_drive_line(qubit)
       wide_sigma = 8 * pulse.ns
       narrow_sigma = 5 * pulse.ns
       envelope_a = gaussian(duration, 0.5, wide_sigma)
       envelope_b = gaussian(duration, 0.3, narrow_sigma)
       combined = envelope_a + envelope_b      # wf_add(envelope_a, envelope_b)
       scaled = 0.5 * envelope_a               # wf_scale(envelope_a, 0.5)
       inverted = -envelope_a                  # wf_neg(envelope_a)

.. rust-code:: user_guide/operations.rs
   :region: compose

A factor may be complex, a ``float`` argument of the kernel, or arithmetic
of both. With ``derivative``, the exact time derivative of an analytic
waveform per cycle, that makes the DRAG pulse of any shape:

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def x90(qudit, amp: float, beta: float):
       drive_line = get_drive_line(qudit)
       envelope = cosine(40, 1.0)
       drive(drive_line, amp * envelope + 1j * beta * derivative(envelope))

.. rust-code:: user_guide/operations.rs
   :region: derivative

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Function
     - Operation
   * - ``wf_add(left, right)``
     - ``left + right``
   * - ``wf_sub(left, right)``
     - ``left - right``
   * - ``wf_mul(left, right)``
     - ``left * right`` (element-wise)
   * - ``wf_scale(waveform, scalar)``
     - ``scalar * waveform``
   * - ``wf_neg(waveform)``
     - ``-waveform``
   * - ``derivative(waveform)``
     - ``d waveform / dt``, per cycle

A waveform also divides by a number, ``waveform / x``, a scale by
``1 / x``. ``derivative`` takes a square, Gaussian, flat-topped Gaussian,
raised cosine or tanh ramp, and sums, differences, multiples and
negations of those; samples, a product of two waveforms or a derivative
have none, a compile error.

The operands of ``wf_add``, ``wf_sub`` and ``wf_mul`` must have the same
duration; a mismatch is a compile error. For simulation and execution, a
sum, difference, scaling or negation lowers exactly: the drive Hamiltonian
is linear in the envelope, so each term plays as its own envelope. A
product is not linear and is sampled once per clock cycle into
piecewise-constant samples, as ``custom_samples`` would be.
