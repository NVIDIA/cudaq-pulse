..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Coherence: T1, Ramsey and Echo
==============================

A qubit forgets in two ways: it relaxes from the excited state, and its
phase drifts away from the drive's. This tutorial measures both on the
simulated qubit from :doc:`../../../tutorials/first_pulse_program`.

What you'll learn:

- how to use a quantum system's calibrated pulses;
- how to sweep a wait whose length is a kernel argument, and fit T1;
- how a Ramsey sequence records a detuning;
- how a spin echo cancels it.

All the code on this page is also one Python script,
:download:`coherence.py <../../../tutorials/scripts/coherence.py>`.

What the model knows
--------------------

Each qudit carries its measured coherence times, along with the pulses its
gates are calibrated for:

.. code-block:: python

   import numpy as np

   import cudaq_pulse as pulse

   system = pulse.quantum_system("transmon_surface17")
   qubit = system.qudits[0]
   d1 = system.physical_qudits[0]

   print(f"qubit:   {d1.label}")
   print(f"T1:      {d1.t1_us} µs")
   print(f"T2*:     {d1.t2_star_us} µs")
   print(f"T2 echo: {d1.t2_echo_us} µs")

.. code-block:: text
   :class: output

   qubit:   D1
   T1:      29.1 µs
   T2*:     35.0 µs
   T2 echo: 46.2 µs

Its π pulse is a 40 ns DRAG pulse: the Gaussian shape, with a small
correction in the other quadrature that keeps a transmon out of its third
level:

.. code-block:: python

   flip = qubit.get_calibration(pulse.gates.X)
   print(f"{flip.duration_ns} ns DRAG, amplitude {flip.amplitude:.4f}")

.. code-block:: text
   :class: output

   40.0 ns DRAG, amplitude 0.1313

Simulation includes the relaxation and dephasing these times describe.

Measure T1
----------

Excite the qubit, wait, then read it out. The longer the wait, the more of
the excitation has decayed:

.. code-block:: python

   @pulse.kernel
   def t1(qudit, wait_ns: float):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       flip = drive_line.get_calibration(pulse.gates.X)
       measurement = readout_line.get_calibration(pulse.gates.READOUT)

       drive(drive_line, flip)
       wait(drive_line, wait_ns * pulse.ns)
       sync(drive_line, readout_line)
       return readout(readout_line, measurement)

.. themed-figure:: ../../../tutorials/figures/t1_sequence.svg
   :alt: Timeline of the t1 kernel on D1's drive and readout lines: a pi pulse, a 10 microsecond wait, cut short here, and the readout.
   :width: 100%

   ``t1`` with a 10 µs wait, cut short.

What to notice:

- the π pulse and the readout come from the calibration, so the kernel
  holds no pulse parameters of its own;
- the wait comes from a ``float`` argument, so a sweep over it compiles
  once.

Sweep the wait from 0 to 60 µs:

.. code-block:: python

   waits = np.linspace(0, 60_000, 7)
   populations = []

   print("wait (µs)  excited")
   for wait_ns in waits:
       excited = pulse.simulate(t1, qubit, wait_ns).level_population(1)
       populations.append(excited)
       print(f"{wait_ns / 1000:9.0f}  {excited:.3f}")
   print("compilations:", t1.cache_info().compiled)

.. code-block:: text
   :class: output

   wait (µs)  excited
           0  0.968
          10  0.686
          20  0.491
          30  0.355
          40  0.259
          50  0.191
          60  0.143
   compilations: 1

The population falls toward the qubit's thermal population of 2.1%, not
toward zero, because the model's qubit sits in a slightly warm
environment.

Fit T1
------

Subtract the thermal population, and the decay is a straight line on a log
scale, whose slope gives T1:

.. code-block:: python

   excess = np.array(populations) - d1.thermal_population
   slope, intercept = np.polyfit(waits, np.log(excess), 1)
   fitted_t1_us = -1 / slope / 1000
   print(f"fitted T1: {fitted_t1_us:.1f} µs")

.. code-block:: text
   :class: output

   fitted T1: 29.3 µs

The fit gives 29.3 µs against the model's 29.1 µs. The small difference
comes from the transmon's third level. The warm environment that leaves
2.1% of the population excited also lifts part of level 1 to level 2, and
that part comes back later, so level 1 alone doesn't follow one
exponential. The readout pulse is not the cause: the qubit does keep
decaying while it is measured, but by the same factor at every wait, which
moves the line up or down and leaves its slope alone.

Check it. Look at level 2 after 20 µs, then simulate the same sweep with
two levels per transmon and fit again:

.. code-block:: python

   leaked = pulse.simulate(t1, qubit, 20_000.0).level_population(2)
   print(f"level 2 after 20 µs:   {leaked:.3f}")

   two_level = []
   for wait_ns in waits:
       result = pulse.simulate(t1, qubit, wait_ns, levels=2)
       two_level.append(result.level_population(1))
   excess = np.array(two_level) - d1.thermal_population
   slope, intercept = np.polyfit(waits, np.log(excess), 1)
   print(f"fitted T1, two levels: {-1 / slope / 1000:.1f} µs")

.. code-block:: text
   :class: output

   level 2 after 20 µs:   0.011
   fitted T1, two levels: 29.1 µs

With two levels the readout is still there, and the fit returns the
model's T1.

.. themed-figure:: ../../../tutorials/figures/t1_decay.svg
   :alt: Excited-state population of D1 after waits from 0 to 60 microseconds, falling from 0.97 toward the thermal population of 0.021. A straight-line fit to the log of the excess gives T1 = 29.3 microseconds; the exponential the model's 29.1 microseconds predicts runs through the points. A mark at the fitted T1 shows where the fit's excess has fallen to 1/e of its start, a population of 0.365.
   :width: 100%

   Excited-state population after each wait, with the exponential the
   model's T1 predicts and the T1 the log fit gives.

.. themed-figure:: ../../../tutorials/figures/t1_levels.svg
   :alt: Populations of D1's three levels after the T1 sweep's waits from 0 to 60 microseconds, on a log scale. Level 1 falls from 0.97 to 0.143 and level 0 rises from 0.031 to 0.852. Level 2 rises from 0.0010 to 0.011 at 20 microseconds and comes back down to 0.005; the point marks the 0.011 the page prints after 20 microseconds.
   :width: 100%

   All three levels of the same sweep. Level 2 fills to its peak at 20 µs
   and empties again; the part that comes back is why level 1 alone
   doesn't follow one exponential.

Ramsey fringes
--------------

A Ramsey sequence puts the qubit on the equator with a π/2 pulse, lets it
precess, and turns it back with a second π/2 pulse.

If the drive is detuned from the qubit, the phase that builds up during the
wait shows up as fringes. ``shift_frequency`` detunes the drive's tone by
1 MHz:

.. code-block:: python

   @pulse.kernel
   def ramsey(qudit, tau_ns: float):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       half_flip = drive_line.get_calibration(pulse.gates.X90)
       measurement = readout_line.get_calibration(pulse.gates.READOUT)

       shift_frequency(drive_line.tone, 1e6)
       drive(drive_line, half_flip)
       wait(drive_line, tau_ns * pulse.ns)
       drive(drive_line, half_flip)
       sync(drive_line, readout_line)
       return readout(readout_line, measurement)

The detuning is a frame change on the drive's tone, so it costs no pulse.

.. themed-figure:: ../../../tutorials/figures/ramsey_sequence.svg
   :alt: Timeline of the ramsey kernel on D1's drive and readout lines: a +1 MHz shift of the drive's tone, which takes no time, a pi/2 pulse, a 1 microsecond wait, a second pi/2 pulse and the readout.
   :width: 100%

   ``ramsey`` with a 1 µs wait, cut short.

What to notice: the +1 MHz shift is a point on the drive line, before the
first π/2 pulse.

Sweep the wait and find the first maximum after the start:

.. code-block:: python

   taus = np.linspace(0, 4_000, 41)
   fringes = []
   for tau_ns in taus:
       result = pulse.simulate(ramsey, qubit, tau_ns)
       fringes.append(result.level_population(1))

   # The first revival lies between the 5th and the 15th wait.
   first_peak = 5 + int(np.argmax(fringes[5:15]))
   print(f"first revival at {taus[first_peak]:.0f} ns")

.. code-block:: text
   :class: output

   first revival at 1000 ns

The population returns to its maximum after 1 µs, the period of the 1 MHz
detuning.

.. themed-figure:: ../../../tutorials/figures/ramsey_fringes.svg
   :alt: Excited-state population after the Ramsey sequence with a 1 MHz detuned drive, at the page's 41 waits from 0 to 4 microseconds. It oscillates between 0.05 and 0.95, with the first revival at 1000 ns, once per microsecond.
   :width: 100%

   The page's Ramsey sweep, with its first revival marked.

What to notice: over a few microseconds the fringes barely shrink, since
T2* is 35 µs. Their slow loss of contrast over a longer sweep is what a
Ramsey measurement of T2* fits.

Cancel the detuning with an echo
--------------------------------

A π pulse halfway through the wait reverses the phase the qubit has
gathered, so in the second half it unwinds again. Any detuning that stays
the same during the sequence cancels.

The kernel finds the same lines and pulses as ``ramsey``, plus a π pulse.
The only change in the sequence is that π pulse, which splits the wait in
two:

.. code-block:: python

   @pulse.kernel
   def echo(qudit, tau_ns: float):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       half_flip = drive_line.get_calibration(pulse.gates.X90)
       flip = drive_line.get_calibration(pulse.gates.X)
       measurement = readout_line.get_calibration(pulse.gates.READOUT)

       shift_frequency(drive_line.tone, 1e6)
       drive(drive_line, half_flip)
       wait(drive_line, tau_ns / 2 * pulse.ns)
       drive(drive_line, flip)
       wait(drive_line, tau_ns / 2 * pulse.ns)
       drive(drive_line, half_flip)
       sync(drive_line, readout_line)
       return readout(readout_line, measurement)

.. themed-figure:: ../../../tutorials/figures/echo_sequence.svg
   :alt: Timeline of the echo kernel on D1's drive and readout lines: the same +1 MHz shift and pi/2 pulse, half the 1 microsecond wait, a pi pulse, the other half, a second pi/2 pulse and the readout.
   :width: 100%

   ``echo`` with a 1 µs wait, cut short in each half.

What to notice: the π pulse sits exactly halfway, so each half of the wait
is the same length.

Run it at every fifth wait:

.. code-block:: python

   print("wait (ns)  excited")
   for tau_ns in taus[::5]:
       result = pulse.simulate(echo, qubit, tau_ns)
       excited = result.level_population(1)
       print(f"{tau_ns:9.0f}  {excited:.3f}")

.. code-block:: text
   :class: output

   wait (ns)  excited
           0  0.022
         500  0.031
        1000  0.035
        1500  0.047
        2000  0.048
        2500  0.055
        3000  0.061
        3500  0.074
        4000  0.073

The three pulses add up to a full turn, so the qubit ends close to its
ground state for every wait, with no fringes.

.. themed-figure:: ../../../tutorials/figures/ramsey_echo.svg
   :alt: Excited-state population against the total wait from 0 to 4 microseconds. The Ramsey curve oscillates between 0.03 and 0.95 once per microsecond, from the 1 MHz detuning. The echo stays near the ground state, climbing slowly from 0.02 to 0.07.
   :width: 100%

   With a 1 MHz detuning, the Ramsey sequence oscillates once per
   microsecond, while the echo stays near the ground state.

What to notice: what's left of the echo is a slow rise from decay and
dephasing during the wait.

.. _coherence-any-detuning:

Any detuning, not only this one
-------------------------------

The echo cancels a detuning whatever its size, as long as it stays the same
during the sequence. To see it, make the detuning an argument. This kernel
is ``echo`` with three switches: the detuning, whether the π pulse plays,
and the sign of the last π/2 pulse, which the next section uses:

.. code-block:: python

   @pulse.kernel
   def detuned(
       qudit,
       tau_ns: float,
       detuning_hz: float,
       refocus: int,
       last: int,
   ):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       half_flip = drive_line.get_calibration(pulse.gates.X90)
       flip = drive_line.get_calibration(pulse.gates.X)
       measurement = readout_line.get_calibration(pulse.gates.READOUT)

       shift_frequency(drive_line.tone, detuning_hz)
       drive(drive_line, half_flip)
       wait(drive_line, tau_ns / 2 * pulse.ns)
       if refocus:
           drive(drive_line, flip)
       wait(drive_line, tau_ns / 2 * pulse.ns)
       drive(
           drive_line, half_flip.replace(amplitude=last * half_flip.amplitude)
       )
       sync(drive_line, readout_line)
       return readout(readout_line, measurement)

Hold the wait at 2 µs and change the detuning, without the π pulse and
with it:

.. code-block:: python

   print("detuning (kHz)  no echo   echo")
   for detuning_hz in (0.0, 100e3, 250e3, 400e3, 1e6):
       excited = []
       for refocus in (0, 1):
           result = pulse.simulate(
               detuned, qubit, 2000.0, detuning_hz, refocus, 1
           )
           excited.append(result.level_population(1))
       print(f"{detuning_hz / 1e3:14.0f}  {excited[0]:7.3f}  {excited[1]:.3f}")

.. code-block:: text
   :class: output

   detuning (kHz)  no echo   echo
                0    0.940  0.049
              100    0.619  0.048
              250    0.049  0.048
              400    0.681  0.048
             1000    0.919  0.048

.. themed-figure:: ../../../tutorials/figures/echo_detunings.svg
   :alt: Excited-state population after the detuned kernel with a 2 microsecond wait, at detunings from 0 to 1000 kHz. Without the pi pulse it swings between 0.05 and 0.94, with minima at 240 and 730 kHz. With it, it stays between 0.048 and 0.052. Points mark the page's five detunings, 0, 100, 250, 400 and 1000 kHz.
   :width: 100%

   The table's two columns at every detuning up to 1 MHz, with the
   table's five rows marked.

What to notice: without the π pulse the result swings from one end to the
other with the detuning. With it, every detuning gives the same result.

Inside the wait, each detuning turns the qubit at its own rate. Step
through the 2 µs:

.. step-figure:: ../../../tutorials/figures/echo_refocus.svg
   :steps: 10
   :alt: The end of the 2000 ns wait, before the last pi/2 pulse. Bloch vectors of D1 seen from above the pole, against the drive's tone, for detunings of 0, 100, 250, 400 and 1000 kHz, each 0.90 long. Without the pi pulse they point at -90, -17, 92, -159, -81 degrees from x; with it, at 90, 89, 88, 87, 81 degrees.

   The Bloch vector of each row of the table, seen from above the pole and
   turning with the drive's tone, from ``pulse.simulate(..., t_end=...)``.
   All five start along the dotted line. Without the π pulse they fan out;
   the π pulse mirrors the fan, and in the second half it closes again.
   1 MHz turns twice in the wait, so it ends near 0 kHz either way.

That is what an echo refocuses on hardware: a qubit frequency that differs
from shot to shot but holds still during one shot.

Fit the echo's T2
-----------------

What the echo cannot cancel is dephasing that changes during the wait. Its
contrast decays with the wait, at the qubit's echo T2.

The simulator has one dephasing rate per qudit, and no slow noise for a π
pulse to refocus. By default that rate is the Ramsey T2*, which is why the
echo above rose as fast as the Ramsey fringes shrink.
``dephasing="t2_echo"`` uses the echo T2 instead: choose it for sequences
that refocus, such as this one.

Measure the contrast with the drive on resonance, as the difference
between ending the sequence with a -π/2 pulse and with a +π/2 pulse. The difference removes what the two have
in common, such as the decay during the readout:

.. code-block:: python

   def echo_t2_us(**options):
       contrast = []
       for tau_ns in waits:
           ends = []
           for last in (-1, 1):
               result = pulse.simulate(
                   detuned, qubit, tau_ns, 0.0, 1, last, **options
               )
               ends.append(result.level_population(1))
           contrast.append(ends[0] - ends[1])
       slope, intercept = np.polyfit(waits, np.log(contrast), 1)
       return -1 / slope / 1000


   print(f"default dephasing:     {echo_t2_us():.1f} µs")
   print(f"dephasing='t2_echo':   {echo_t2_us(dephasing='t2_echo'):.1f} µs")
   two_level = echo_t2_us(dephasing="t2_echo", levels=2)
   print(f"the same, two levels:  {two_level:.1f} µs")

.. code-block:: text
   :class: output

   default dephasing:     34.0 µs
   dephasing='t2_echo':   44.6 µs
   the same, two levels:  46.2 µs

.. themed-figure:: ../../../tutorials/figures/echo_contrast.svg
   :alt: The echo's contrast, ending with -pi/2 minus ending with +pi/2, after waits from 0 to 60 microseconds, on a log scale, with the straight-line fit of each setting. It falls from about 0.94 to between 0.16 and 0.26. The fits give T2: default dephasing, 34.0 microseconds; dephasing='t2_echo', 44.6 microseconds; the same, two levels, 46.2 microseconds.
   :width: 100%

   The contrast behind each of the three fits, on a log scale, where each
   decay is a straight line.

What to notice:

- with the default, the echo decays at the Ramsey T2*, 35 µs in the model;
- with ``dephasing="t2_echo"`` and two levels, the fit returns the 46.2 µs
  this page printed at the start;
- with three levels both fits read about 3% short, as the T1 fit read
  long: the warm environment also moves population from level 1 to
  level 2, which takes coherence with it.

The error of a gate
-------------------

Decay and a detuning also cost every gate. ``pulse.simulate_map`` simulates
a kernel from a basis of states and returns its map: what one run does to
any state. The map's figures read the qubit's levels 0 and 1, here for the
calibrated π pulse against an ideal X:

.. code-block:: python

   @pulse.kernel
   def x_gate(qubit):
       drive_line = get_drive_line(qubit)
       drive(drive_line, drive_line.get_calibration(pulse.gates.X))


   x_map = pulse.simulate_map(x_gate, qubit)
   print(
       f"error {x_map.error(pulse.gates.X):.2e}, leakage {x_map.leakage():.2e}"
   )
   for label, p in x_map.pauli_error(pulse.gates.X).items():
       print(f"{label}: {p:.2e}")

.. code-block:: text
   :class: output

   error 7.57e-04, leakage 1.45e-04
   X: 3.45e-04
   Y: 3.05e-04
   Z: 2.68e-04

What to notice: ``error`` is one minus the average gate fidelity, with the
population that leaves for level 2 counted; ``pauli_error`` splits the rest
into the Pauli errors that follow the gate, in the order ``cudaq.Pauli1``
takes them.

``simulate`` reports a state in the qubit's own reference, which turns at
the qubit's frequency in the simulated system. A map is seen from the
program's tones instead. On a qubit 100 kHz above its calibrated frequency,
a 1 µs wait shows no phase as ``simulate`` reports it, while the drive's
tone has fallen 0.628 rad behind:

.. code-block:: python

   moved_d1 = d1.replace(frequency_hz=d1.frequency_hz + 100e3)
   moved = system.replace(qudits={**system.physical_qudits, 0: moved_d1})


   @pulse.kernel
   def idle(qubit):
       wait(get_drive_line(qubit), 1 * pulse.us)


   plus = np.array([1, 1, 0]) / np.sqrt(2)
   reported = pulse.simulate(
       idle, qubit, initial_state=plus, quantum_system=moved
   )
   seen = pulse.simulate_map(idle, qubit, quantum_system=moved)(plus)
   for name, rho in (
       ("as simulate reports it", reported.density_matrix),
       ("seen from the tone", seen),
   ):
       print(f"{name}: {round(np.angle(rho[0, 1]), 3) + 0.0:+.3f} rad")
   x_moved = pulse.simulate_map(x_gate, qubit, quantum_system=moved)
   print(f"X at +100 kHz: error {x_moved.error(pulse.gates.X):.2e}")

.. code-block:: text
   :class: output

   as simulate reports it: +0.000 rad
   seen from the tone: +0.628 rad
   X at +100 kHz: error 7.79e-04

What to notice: the next pulse on the tone sees the phase the map shows, so
the maps of kernels run one after the other compose (``second @ first``)
to the map of the whole program.

Where to go next
----------------

- :example:`03_t1_t2_dissipator.py` compares a T1 sweep with the decay the
  model predicts, and compiles Ramsey and echo kernels.
- :example:`04_hahn_echo.py` builds the Hahn echo and a CPMG train.
- :example:`13_dynamical_decoupling.py` spaces many refocusing pulses as
  XY4, CPMG and Uhrig sequences.
- :doc:`adaptive_calibration` picks each wait from the last measurement to
  track a drifting qubit.

For the details, :doc:`../../../user_guide/kernels` describes waits whose length
is a parameter, and :doc:`../../../user_guide/quantum_systems` how coherence
times and calibrations are stored.
