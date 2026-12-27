..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Coherence: T1, Ramsey and Echo
==============================

.. meta::
   :description: Measure T1 and Ramsey T2* on a transmon, a cat's storage mode and a neutral atom, then use a Hahn echo to cancel a static detuning.

An excited atom can lose its phase long before it loses its energy.
How can we tell the two effects apart? Sweep the wait between preparing
a state and reading it. A single pulse reveals the energy relaxation
time T1. A pair of pulses reveals the coherence time T2*. Start with
the pulses from :doc:`first_pulse_program`.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Drive qubit ``D1`` of ``transmon_surface17`` with its calibrated
      pulses. See :doc:`../targets/transmons/target`.

      :download:`coherence-transmons.py <scripts/coherence-transmons.py>`.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Displace the storage mode ``C0`` of ``cat_chain:1`` and count
      photons. See :doc:`../targets/cat_qubits/target`.

      :download:`coherence-cat-qubits.py <scripts/coherence-cat-qubits.py>`.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Drive the atom in ``atom_array:1`` with a square laser pulse.
      See :doc:`../targets/neutral_atoms/target`.

      :download:`coherence-neutral-atoms.py <scripts/coherence-neutral-atoms.py>`.

What you'll learn:

- how to excite the system and measure the decay of that excitation
- how to use a second pulse to turn phase into a population difference
- how to fit both decays and check the times against the model
- how a Hahn echo refocuses a qubit with a static detuning

What the model knows
--------------------

Read the coherence times from the physical qudit. The simulation uses
these times during the pulses as well as during the wait.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         import numpy as np

         import cudaq_pulse as pulse

         system = pulse.quantum_system("transmon_surface17")
         qubit = system.qudits[0]
         physical = system.physical_qudits[0]

         print(f"qubit:   {physical.label}")
         print(f"T1:      {physical.t1_us} µs")
         print(f"T2*:     {physical.t2_star_us} µs")
         print(f"T2 echo: {physical.t2_echo_us} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: model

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

      .. rust-code:: tutorials/coherence.rs
         :region: calibration

      .. code-block:: text
         :class: output

         40.0 ns DRAG, amplitude 0.1313

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      A drive displaces the storage mode. A square pulse of amplitude
      ``a`` for 40 ns gives a displacement of size ``a * scale * 40 / 2``.
      Choose a displacement of 2 to prepare a coherent state with four
      photons on average. We measure the bare storage mode with its
      stabilizing pump off.

      .. code-block:: python

         import numpy as np

         import cudaq_pulse as pulse

         system = pulse.quantum_system("cat_chain:1")
         storage = system.qudit("C0")
         physical = system.physical_qudits[storage.index]
         scale = system.drive_amplitude_scale(storage.index)
         amplitude = 2 * 2.0 / (scale * 40)
         print(f"T1: {physical.t1_us} µs, T2*: {physical.t2_star_us} µs")
         print(f"displacement amplitude: {amplitude:.4f}")

      .. rust-code:: tutorials/coherence.rs
         :region: cat_model

      .. code-block:: text
         :class: output

         T1: 100.0 µs, T2*: 150.0 µs
         displacement amplitude: 0.7958

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The atom turns through ``amplitude * scale * duration_ns``
      radians. Solve for the amplitude of a π pulse lasting 250 ns.
      Halving the amplitude gives a π/2 pulse of the same length.

      .. code-block:: python

         import math

         import numpy as np

         import cudaq_pulse as pulse

         system = pulse.quantum_system("atom_array:1")
         atom = system.qudits[0]
         physical = system.physical_qudits[atom.index]
         scale = system.drive_amplitude_scale(atom.index)
         flip = math.pi / (scale * 250)
         print(f"T1: {physical.t1_us} µs, T2*: {physical.t2_star_us} µs")
         print(f"π pulse amplitude: {flip:.4f}")

      .. rust-code:: tutorials/coherence.rs
         :region: atom_model

      .. code-block:: text
         :class: output

         T1: 150.0 µs, T2*: 4.0 µs
         π pulse amplitude: 1.0000

Measure T1
----------

Excite the system once per run. Increase the wait from run to run
and measure how much excitation remains. Giving ``pulse.simulate``
an array of waits runs the whole :ref:`sweep <simulation-sweeps>`.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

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

      .. rust-code:: tutorials/coherence.rs
         :region: t1_kernel

      .. themed-figure:: figures/t1_sequence.svg
         :alt: Timeline of the t1 kernel on D1's drive and readout lines: a pi pulse, a 10 microsecond wait, cut short here, and the readout.
         :width: 100%

         ``t1`` with a 10 µs wait, cut short.

      What to notice:

      - the π pulse and the readout come from the calibration, so the kernel
        holds no pulse parameters of its own;
      - the wait comes from a ``float`` argument, so a sweep over it compiles
        once.

      Sweep the wait from 0 to 60 µs: an array of waits in place of one
      simulates the kernel at each, and the result reads them all
      (:ref:`simulation-sweeps`):

      .. code-block:: python

         waits = np.linspace(0, 60_000, 7)
         populations = pulse.simulate(t1, qubit, waits).level_population(1)

         print("wait (µs)  excited")
         for wait_ns, excited in zip(waits, populations):
             print(f"{wait_ns / 1000:9.0f}  {excited:.3f}")
         print("compilations:", t1.cache_info().compiled)

      .. rust-code:: tutorials/coherence.rs
         :region: t1_sweep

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

      The population falls toward the transmon's thermal population of 2.1%, not
      toward zero, because the model's qubit sits in a slightly warm
      environment.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The storage mode can hold several photons. Count them by weighting
      each level's simulated population by its photon number and summing.
      We read the populations directly at the end of the wait, with no
      readout pulse.

      .. code-block:: python

         @pulse.kernel
         def photon_decay(mode, amplitude: float, wait_ns: float):
             line = get_drive_line(mode)
             drive(line, square(40 * pulse.ns, amplitude))
             wait(line, wait_ns * pulse.ns)


         def mean_photons(sweep):
             levels = sweep.level_populations(storage)
             return levels @ np.arange(levels.shape[-1])


         waits = np.linspace(0, 200_000, 5)
         sweep = pulse.simulate(photon_decay, storage, amplitude, waits)
         populations = mean_photons(sweep)
         print("mean photons:", populations.round(3).tolist())

      .. rust-code:: tutorials/coherence.rs
         :region: cat_t1

      .. code-block:: text
         :class: output

         mean photons: [3.999, 2.426, 1.471, 0.892, 0.541]

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Excite the atom to its Rydberg level. Read the simulated level 1
      population at the end of each wait. This avoids including the
      extra decay during an imaging pulse.

      .. code-block:: python

         @pulse.kernel
         def t1(qudit, amplitude: float, wait_ns: float):
             line = get_drive_line(qudit)
             drive(line, square(250 * pulse.ns, amplitude))
             wait(line, wait_ns * pulse.ns)


         waits = np.linspace(0, 300_000, 7)
         populations = pulse.simulate(t1, atom, flip, waits).level_population(1)
         print("excited:", populations.round(3).tolist())

      .. rust-code:: tutorials/coherence.rs
         :region: atom_t1

      .. code-block:: text
         :class: output

         excited: [0.984, 0.705, 0.505, 0.362, 0.259, 0.186, 0.133]

Fit T1
------

An exponential decay is a straight line on a log scale. Subtract
the population left at equilibrium first. This is 2.1% on the
transmon and zero on the atom and the storage mode. The slope is
the negative inverse of the decay time in nanoseconds. Convert to
microseconds and check the result against the model to within 10%.

.. code-block:: python

   def fit_us(waits_ns, signal):
       slope, _ = np.polyfit(waits_ns, np.log(signal), 1)
       return -1 / slope / 1000


   excess = populations - physical.thermal_population
   fitted_t1_us = fit_us(waits, excess)
   assert np.isclose(fitted_t1_us, physical.t1_us, rtol=0.1)

.. rust-code:: tutorials/coherence.rs
   :region: fit_t1

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         print(f"fitted T1: {fitted_t1_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: t1_fit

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

         two_level = pulse.simulate(t1, qubit, waits, levels=2)
         excess = two_level.level_population(1) - physical.thermal_population
         two_level_us = fit_us(waits, excess)
         print(f"fitted T1, two levels: {two_level_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: t1_two_levels

      .. code-block:: text
         :class: output

         level 2 after 20 µs:   0.011
         fitted T1, two levels: 29.1 µs

      With two levels the readout is still there, and the fit returns the
      model's T1.

      .. themed-figure:: figures/t1_decay.svg
         :alt: Excited-state population of D1 after waits from 0 to 60 microseconds, falling from 0.97 toward the thermal population of 0.021. A straight-line fit to the log of the excess gives T1 = 29.3 microseconds; the exponential the model's 29.1 microseconds predicts runs through the points. A mark at the fitted T1 shows where the fit's excess has fallen to 1/e of its start, a population of 0.365.
         :width: 100%

         Excited-state population after each wait, with the exponential the
         model's T1 predicts and the T1 the log fit gives.

      .. themed-figure:: figures/t1_levels.svg
         :alt: Populations of D1's three levels after the T1 sweep's waits from 0 to 60 microseconds, on a log scale. Level 1 falls from 0.97 to 0.143 and level 0 rises from 0.031 to 0.852. Level 2 rises from 0.0010 to 0.011 at 20 microseconds and comes back down to 0.005; the point marks the 0.011 the page prints after 20 microseconds.
         :width: 100%

         All three levels of the same sweep. Level 2 fills to its peak at 20 µs
         and empties again; the part that comes back is why level 1 alone
         doesn't follow one exponential.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         print(f"fitted T1: {fitted_t1_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: cat_t1_fit

      .. code-block:: text
         :class: output

         fitted T1: 100.0 µs

      After 100 µs the mean photon number is 1.471, about four divided
      by ``e``.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         print(f"fitted T1: {fitted_t1_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: atom_t1_fit

      .. code-block:: text
         :class: output

         fitted T1: 150.0 µs

      The laser leaves 98.4% excited at zero wait. That initial value
      sets the intercept, so the slope still gives the atom's lifetime.

Ramsey fringes
--------------

Use two pulses with a wait between them. The first prepares a
superposition. The second turns the phase accumulated during the wait
into a population we can read. Detuning the drive makes the signal
oscillate. To isolate the decay, run on resonance and subtract the
signals for opposite signs of the last pulse.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      A Ramsey sequence puts the qubit on the equator with a π/2 pulse, lets it
      precess, and turns it back with a second π/2 pulse.

      Set the detuning with ``shift_frequency`` and use ``last`` to choose
      the sign of the second π/2 pulse. First try a 1 MHz detuning.

      .. code-block:: python

         @pulse.kernel
         def ramsey(qudit, tau_ns: float, detuning_hz: float, last: int):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             half_flip = drive_line.get_calibration(pulse.gates.X90)
             measurement = readout_line.get_calibration(pulse.gates.READOUT)

             shift_frequency(drive_line.tone, detuning_hz)
             drive(drive_line, half_flip)
             wait(drive_line, tau_ns * pulse.ns)
             final = half_flip.replace(amplitude=last * half_flip.amplitude)
             drive(drive_line, final)
             sync(drive_line, readout_line)
             return readout(readout_line, measurement)

      .. rust-code:: tutorials/coherence.rs
         :region: ramsey_kernel

      The detuning is a tone change on the drive's tone, so it costs no pulse.

      .. themed-figure:: figures/ramsey_sequence.svg
         :alt: Timeline of the ramsey kernel on D1's drive and readout lines: a +1 MHz shift of the drive's tone, which takes no time, a pi/2 pulse, a 1 microsecond wait, a second pi/2 pulse and the readout.
         :width: 100%

         ``ramsey`` with a 1 µs wait, cut short.

      What to notice: the +1 MHz shift is a point on the drive line, before the
      first π/2 pulse.

      Sweep the wait and find the first maximum after the start:

      .. code-block:: python

         taus = np.linspace(0, 4_000, 41)
         result = pulse.simulate(ramsey, qubit, taus, 1e6, 1)
         fringes = result.level_population(1)

         # The first revival lies between the 5th and the 15th wait.
         first_peak = 5 + int(np.argmax(fringes[5:15]))
         print(f"first revival at {taus[first_peak]:.0f} ns")

      .. rust-code:: tutorials/coherence.rs
         :region: ramsey_sweep

      .. code-block:: text
         :class: output

         first revival at 1000 ns

      The population returns to its maximum after 1 µs, the period of the 1 MHz
      detuning.

      .. themed-figure:: figures/ramsey_fringes.svg
         :alt: Excited-state population after the Ramsey sequence with a 1 MHz detuned drive, at the page's 41 waits from 0 to 4 microseconds. It oscillates between 0.05 and 0.95, with the first revival at 1000 ns, once per microsecond.
         :width: 100%

         The page's Ramsey sweep, with its first revival marked.

      What to notice: over a few microseconds the fringes barely shrink, since
      T2* is 35 µs. Their slow loss of contrast over a longer sweep is what a
      Ramsey measurement of T2* fits.

      Now set the detuning to zero and use the longer waits from the
      T1 sweep.

      .. code-block:: python

         ramsey_waits = waits
         plus, minus = (
             pulse.simulate(ramsey, qubit, ramsey_waits, 0.0, last)
             .level_population(1)
             for last in (1, -1)
         )
         contrast = plus - minus

      .. rust-code:: tutorials/coherence.rs
         :region: ramsey_contrast

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Two displacements in the same direction add. Reversing the
      second makes them cancel at zero wait. The difference in mean
      photon number between the two runs measures how much of the
      first displacement keeps its phase.

      Use a weak displacement of size 0.1. At 0.01 photons on average,
      almost all the state is in levels 0 and 1. Higher levels rotate
      at different rates because of the mode's self-Kerr. A large
      displacement would mix their beating into the decay.

      .. code-block:: python

         @pulse.kernel
         def ramsey(mode, amplitude: float, tau_ns: float, last: int):
             line = get_drive_line(mode)
             drive(line, square(40 * pulse.ns, amplitude))
             wait(line, tau_ns * pulse.ns)
             drive(line, square(40 * pulse.ns, last * amplitude))


         probe = 2 * 0.1 / (scale * 40)
         ramsey_waits = np.linspace(0, 225_000, 10)
         plus, minus = (
             mean_photons(
                 pulse.simulate(ramsey, storage, probe, ramsey_waits, last)
             )
             for last in (1, -1)
         )
         contrast = plus - minus
         print("contrast:", contrast[::3].round(4).tolist())

      .. rust-code:: tutorials/coherence.rs
         :region: cat_ramsey

      .. code-block:: text
         :class: output

         contrast: [0.04, 0.024, 0.0145, 0.0088]

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Two π/2 pulses in the same direction add to a π pulse at
      zero wait. Changing the sign of the last one brings the atom
      back near its ground state. The difference in Rydberg population
      measures the Ramsey contrast.

      The ``refocus`` switch inserts a π pulse halfway through the
      wait for the echo below. Leave it off for Ramsey.

      .. code-block:: python

         @pulse.kernel
         def ramsey(
             qudit,
             amplitude: float,
             tau_ns: float,
             last: int,
             refocus: int,
             detuning_hz: float,
         ):
             line = get_drive_line(qudit)
             shift_frequency(line.tone, detuning_hz)
             drive(line, square(250 * pulse.ns, amplitude / 2))
             wait(line, tau_ns / 2 * pulse.ns)
             if refocus:
                 drive(line, square(250 * pulse.ns, amplitude))
             wait(line, tau_ns / 2 * pulse.ns)
             drive(line, square(250 * pulse.ns, last * amplitude / 2))


         ramsey_waits = np.linspace(0, 8_000, 9)
         plus, minus = (
             pulse.simulate(ramsey, atom, flip, ramsey_waits, last, 0, 0.0)
             .level_population(1)
             for last in (1, -1)
         )
         contrast = plus - minus
         print("contrast:", contrast[::2].round(3).tolist())

      .. rust-code:: tutorials/coherence.rs
         :region: atom_ramsey

      .. code-block:: text
         :class: output

         contrast: [0.939, 0.57, 0.346, 0.21, 0.127]

Fit the Ramsey contrast
-----------------------

Subtracting the two signals removes their common background. Fit the
remaining contrast with the same exponential as for T1. The time it
takes to fall to ``1/e`` of its initial value is T2*.

.. code-block:: python

   fitted_t2_us = fit_us(ramsey_waits, contrast)
   assert np.isclose(fitted_t2_us, physical.t2_star_us, rtol=0.1)

.. rust-code:: tutorials/coherence.rs
   :region: fit_t2

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         print(f"fitted T2*: {fitted_t2_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: t2_fit

      .. code-block:: text
         :class: output

         fitted T2*: 34.1 µs

      D1's fit is close to the model's 35 µs. As with T1, some
      population reaches the third level.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         print(f"fitted T2*: {fitted_t2_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: cat_t2_fit

      .. code-block:: text
         :class: output

         fitted T2*: 149.6 µs

      The storage mode loses phase over about 150 µs. This measures the
      coherence between zero and one photon in the undriven mode.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         print(f"fitted T2*: {fitted_t2_us:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: atom_t2_fit

      .. code-block:: text
         :class: output

         fitted T2*: 4.0 µs

      The atom loses phase within a few microseconds even though its
      Rydberg population lasts for 150 µs.

Cancel the detuning with an echo
--------------------------------

On a two-level transition a π pulse halfway through the wait reverses
the phase accumulation. A detuning that stays constant during the
sequence then cancels during the two equal waits. The storage mode's
displacement moves a state through phase space and cannot swap its
first two levels like a π pulse.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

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

      .. rust-code:: tutorials/coherence.rs
         :region: echo_kernel

      .. themed-figure:: figures/echo_sequence.svg
         :alt: Timeline of the echo kernel on D1's drive and readout lines: the same +1 MHz shift and pi/2 pulse, half the 1 microsecond wait, a pi pulse, the other half, a second pi/2 pulse and the readout.
         :width: 100%

         ``echo`` with a 1 µs wait, cut short in each half.

      What to notice: the π pulse sits exactly halfway, so each half of the wait
      is the same length.

      Run it at every fifth wait:

      .. code-block:: python

         echoed = pulse.simulate(echo, qubit, taus[::5]).level_population(1)
         print("wait (ns)  excited")
         for tau_ns, excited in zip(taus[::5], echoed):
             print(f"{tau_ns:9.0f}  {excited:.3f}")

      .. rust-code:: tutorials/coherence.rs
         :region: echo_sweep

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

      .. themed-figure:: figures/ramsey_echo.svg
         :alt: Excited-state population against the total wait from 0 to 4 microseconds. The Ramsey curve oscillates between 0.03 and 0.95 once per microsecond, from the 1 MHz detuning. The echo stays near the ground state, climbing slowly from 0.02 to 0.07.
         :width: 100%

         With a 1 MHz detuning, the Ramsey sequence oscillates once per
         microsecond, while the echo stays near the ground state.

      What to notice: what's left of the echo is a slow rise from decay and
      dephasing during the wait.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      Switch the middle π pulse on. Compare the Rydberg population for
      a 2 µs wait with the laser on resonance and 250 kHz above it.
      That detuning gives half a turn during the wait.

      .. code-block:: python

         detunings = np.array([0.0, 250e3])
         plain, echoed = (
             pulse.simulate(ramsey, atom, flip, 2000.0, 1, refocus, detunings)
             .level_population(1)
             for refocus in (0, 1)
         )
         print("Ramsey:", plain.round(3).tolist())
         print("echo:", echoed.round(3).tolist())
         assert np.ptp(echoed) < np.ptp(plain) / 10

      .. rust-code:: tutorials/coherence.rs
         :region: atom_echo

      .. code-block:: text
         :class: output

         Ramsey: [0.784, 0.248]
         echo: [0.224, 0.233]

      The echo suppresses most of the change. The laser is detuned
      during the pulses too, so the rotations are slightly imperfect.

.. _coherence-any-detuning:

Any detuning, not only this one
-------------------------------

Sweep a range of detunings at the same total wait. With the drive
on resonance the rotations are most accurate. Away from resonance
the echo still cancels the phase picked up during the free waits.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Give ``echo`` three switches for the detuning, whether the π pulse
      plays and the sign of the last π/2 pulse.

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
             final = half_flip.replace(amplitude=last * half_flip.amplitude)
             drive(drive_line, final)
             sync(drive_line, readout_line)
             return readout(readout_line, measurement)

      .. rust-code:: tutorials/coherence.rs
         :region: detuned_kernel

      Hold the wait at 2 µs and sweep the detuning, without the π pulse and
      with it. ``refocus`` is an ``int`` switch, not a ``float``, so each value
      is a sweep of its own:

      .. code-block:: python

         detunings = np.array([0.0, 100e3, 250e3, 400e3, 1e6])
         plain, refocused = (
             pulse.simulate(detuned, qubit, 2000.0, detunings, refocus, 1)
             .level_population(1)
             for refocus in (0, 1)
         )
         print("detuning (kHz)  no echo   echo")
         for detuning_hz, a, b in zip(detunings, plain, refocused):
             print(f"{detuning_hz / 1e3:14.0f}  {a:7.3f}  {b:.3f}")

      .. rust-code:: tutorials/coherence.rs
         :region: detuning_sweep

      .. code-block:: text
         :class: output

         detuning (kHz)  no echo   echo
                      0    0.940  0.049
                    100    0.619  0.048
                    250    0.049  0.048
                    400    0.681  0.048
                   1000    0.919  0.048

      .. themed-figure:: figures/echo_detunings.svg
         :alt: Excited-state population after the detuned kernel with a 2 microsecond wait, at detunings from 0 to 1000 kHz. Without the pi pulse it swings between 0.05 and 0.94, with minima at 240 and 730 kHz. With it, it stays between 0.048 and 0.052. Points mark the page's five detunings, 0, 100, 250, 400 and 1000 kHz.
         :width: 100%

         The table's two columns at every detuning up to 1 MHz, with the
         table's five rows marked.

      What to notice: without the π pulse the result swings from one end to the
      other with the detuning. With it, every detuning gives the same result.

      Inside the wait, each detuning turns the qubit at its own rate. Step
      through the 2 µs:

      .. step-figure:: figures/echo_refocus.svg
         :steps: 10
         :alt: The end of the 2000 ns wait, before the last pi/2 pulse. Bloch vectors of D1 seen from above the pole, against the drive's tone, for detunings of 0, 100, 250, 400 and 1000 kHz, each 0.90 long. Without the pi pulse they point at -90, -17, 92, -159, -81 degrees from x; with it, at 90, 89, 88, 87, 81 degrees.

         The Bloch vector of each row of the table, seen from above the pole and
         turning with the drive's tone, from ``pulse.simulate(..., t_end=...)``.
         All five start along the dotted line. Without the π pulse they fan out;
         the π pulse mirrors the fan, and in the second half it closes again.
         1 MHz turns twice in the wait, so it ends near 0 kHz either way.

      That is what an echo refocuses on hardware: a qubit frequency that differs
      from shot to shot but holds still during one shot.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The detuning acts during each 250 ns pulse too. At 500 kHz that
      gives an eighth of a turn per pulse. The echo starts to change
      near the end of this sweep.

      .. code-block:: python

         detunings = np.linspace(0, 500e3, 5)
         for refocus in (0, 1):
             sweep = pulse.simulate(
                 ramsey, atom, flip, 2000.0, 1, refocus, detunings
             )
             excited = sweep.level_population(1)
             print("echo" if refocus else "Ramsey", excited.round(3).tolist())

      .. rust-code:: tutorials/coherence.rs
         :region: atom_detuning_sweep

      .. code-block:: text
         :class: output

         Ramsey [0.784, 0.429, 0.248, 0.689, 0.655]
         echo [0.224, 0.229, 0.233, 0.223, 0.26]

Fit the echo's T2
-----------------

The echo cannot cancel dephasing that changes during the wait.
Measure the contrast on resonance again. The π pulse reverses
which sign of the final pulse leaves more excitation.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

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
             minus, plus = (
                 pulse.simulate(detuned, qubit, waits, 0.0, 1, last, **options)
                 .level_population(1)
                 for last in (-1, 1)
             )
             contrast = minus - plus
             return fit_us(waits, contrast)


         print(f"default dephasing:     {echo_t2_us():.1f} µs")
         fitted_echo = echo_t2_us(dephasing="t2_echo")
         print(f"dephasing='t2_echo':   {fitted_echo:.1f} µs")
         two_level = echo_t2_us(dephasing="t2_echo", levels=2)
         print(f"the same, two levels:  {two_level:.1f} µs")

      .. rust-code:: tutorials/coherence.rs
         :region: echo_fit

      .. code-block:: text
         :class: output

         default dephasing:     34.0 µs
         dephasing='t2_echo':   44.6 µs
         the same, two levels:  46.2 µs

      .. themed-figure:: figures/echo_contrast.svg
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

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The atom has no separate echo T2. The model uses the same
      dephasing rate for the Ramsey sequence and the echo.

      .. code-block:: python

         minus, plus = (
             pulse.simulate(ramsey, atom, flip, ramsey_waits, last, 1, 0.0)
             .level_population(1)
             for last in (-1, 1)
         )
         echo_us = fit_us(ramsey_waits, minus - plus)
         print(f"echo T2: {echo_us:.1f} µs")
         assert np.isclose(echo_us, physical.t2_star_us, rtol=0.1)

      .. rust-code:: tutorials/coherence.rs
         :region: atom_echo_fit

      .. code-block:: text
         :class: output

         echo T2: 4.0 µs

The error of a gate
-------------------

The calibrated X gate on D1 lets us check how much these effects
cost over a single pulse.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      Decay and a detuning also cost every gate. A simulation's result reads
      what one run does to any state of the qubit: ``gate_error``, ``leakage``
      and ``pauli_error``, from levels 0 and 1, here for the calibrated π pulse
      against an ideal X:

      .. code-block:: python

         @pulse.kernel
         def x_gate(qubit):
             drive_line = get_drive_line(qubit)
             drive(drive_line, drive_line.get_calibration(pulse.gates.X))


         x_result = pulse.simulate(x_gate, qubit)
         print(
             f"error {x_result.gate_error(pulse.gates.X):.2e}, "
             f"leakage {x_result.leakage():.2e}"
         )
         for label, p in x_result.pauli_error(pulse.gates.X).items():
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

      What to notice: ``gate_error`` is one minus the average gate fidelity,
      with the population that leaves for level 2 counted; ``pauli_error``
      splits the rest into the Pauli errors that follow the gate, in the order
      ``cudaq.Pauli1`` takes them. The first of them read simulates the kernel
      from nine states, and the result keeps what they give for the others.

      ``simulate`` reports a state in the qubit's own reference, which turns at
      the qubit's frequency in the simulated system. The readers see the run
      from the program's tones instead, as the next pulse on the tone does. On a
      qubit 100 kHz above its calibrated frequency, a 1 µs wait shows no phase as
      ``simulate`` reports it, while the drive's tone has fallen 0.628 rad
      behind, a Z rotation the readers count as an error of the wait:

      .. code-block:: python

         moved_d1 = physical.replace(frequency_hz=physical.frequency_hz + 100e3)
         moved = system.replace(qudits={**system.physical_qudits, 0: moved_d1})


         @pulse.kernel
         def idle(qubit):
             wait(get_drive_line(qubit), 1 * pulse.us)


         plus = np.array([1, 1, 0]) / np.sqrt(2)
         reported = pulse.simulate(
             idle, qubit, initial_state=plus, quantum_system=moved
         )
         phase = np.angle(reported.density_matrix[0, 1])
         print(f"as simulate reports it: {round(phase, 3) + 0.0:+.3f} rad")
         waited = pulse.simulate(idle, qubit, quantum_system=moved)
         error = waited.gate_error(np.eye(2))
         print(f"the wait against the identity: error {error:.2e}")
         x_moved = pulse.simulate(x_gate, qubit, quantum_system=moved)
         print(f"X at +100 kHz: error {x_moved.gate_error(pulse.gates.X):.2e}")

      .. rust-code:: tutorials/coherence.rs
         :region: gate_drift

      .. code-block:: text
         :class: output

         as simulate reports it: +0.000 rad
         the wait against the identity: error 7.75e-02
         X at +100 kHz: error 7.79e-04

      .. rust-output::

         as simulate reports it: +0.000 rad
         the wait against the identity: error 7.75e-2
         X at +100 kHz: error 7.79e-4

      What to notice: the wait's error is mostly the 0.628 rad turn against the
      tone, which ``density_matrix`` does not show: a Z rotation by that angle
      alone is an error of 2/3 sin²(0.314), 0.064, and the decay and dephasing
      of the 1 µs wait add the rest.

Where to go next
----------------

- :doc:`../targets/cat_qubits/tutorials/storage_mode` follows how a
  storage mode loses photons.
- :doc:`../targets/neutral_atoms/atom_array` describes the atom's
  lifetime and imaging errors.
- :example:`03_t1_t2_dissipator.py` compares a T1 sweep with the decay the
  model predicts, and compiles Ramsey and echo kernels.
- :example:`04_hahn_echo.py` builds the Hahn echo and a CPMG train.
- :example:`13_dynamical_decoupling.py` spaces many refocusing pulses as
  XY4, CPMG and Uhrig sequences.
- :doc:`../targets/transmons/tutorials/adaptive_calibration` picks each
  wait from the last measurement to track a drifting qubit.

For the details, :doc:`../user_guide/kernels` describes waits whose length
is a parameter, and :doc:`../user_guide/quantum_systems` how coherence
times and calibrations are stored.
