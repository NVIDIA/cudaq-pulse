..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Your First Pulse Program
========================

.. meta::
   :description: A first pulse-level quantum program in Python: drive one qudit, simulate its populations, sweep the pulse amplitude for Rabi oscillations, read the schedule.

.. lang-only:: python

   This tutorial goes from installing CUDA-Q Pulse to a first simulated pulse
   program on one qudit: one pulse, the population of the qudit's levels after
   it, a sweep of the pulse's amplitude, shots, and the schedule the compiler
   made. Everything runs on a laptop CPU, with no GPU or quantum hardware.

   :doc:`../getting_started` installs CUDA-Q Pulse and compiles the transmon
   kernel of this page; this page explains it line by line and simulates it.

.. lang-only:: rust

   This tutorial builds a pulse program for one qudit, binds the drive
   amplitude and inspects the schedule and Pulse MLIR. The transmon and
   neutral-atom examples also simulate the pulse on the CPU.

   :doc:`../getting_started` installs the Rust crate and compiles the transmon
   kernel. This tutorial walks through the same program and two other targets.

Each step is the same for every type of QPU; its code is that QPU's own.
Pick the QPU here: every step of the page, and every tutorial with the same
choice, then shows that QPU's code.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      A transmon is a qudit of a few levels, the lowest two used as a
      qubit. The code drives it through a Rabi oscillation: the qubit's
      population swings between its two states as the drive's amplitude
      grows. It runs on the shipped quantum system ``transmon_surface17``;
      :doc:`../targets/transmons/target` describes the target.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`first_pulse_program-transmons.py <scripts/first_pulse_program-transmons.py>`.

      .. lang-only:: rust

         Download the :download:`complete Rust example <../rust/tutorials/first_pulse_program-transmons.rs>`
         or run it from the repository root.

         .. code-block:: bash

            cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
                --example tutorials--first_pulse_program-transmons

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      A cat qubit lives in a storage mode, a resonator of many nearly
      evenly spaced levels. The code drives a storage mode into a coherent
      state and counts its photons. It runs on the shipped quantum system
      ``cat_chain:1``, one cat: its storage mode and the buffer that
      stabilizes it. The target is in development:
      :doc:`../targets/cat_qubits/target` says what of it runs today.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`first_pulse_program-cat-qubits.py <scripts/first_pulse_program-cat-qubits.py>`.

      .. lang-only:: rust

         Download the :download:`complete Rust example <../rust/tutorials/first_pulse_program-cat-qubits.rs>`
         or run it from the repository root.

         .. code-block:: bash

            cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
                --example tutorials--first_pulse_program-cat-qubits

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      A neutral atom held in an optical tweezer is a qubit between its
      ground level and a Rydberg level. The code drives one atom through a
      Rabi oscillation with the laser and images it. It runs on an atom
      built in Python with ``NeutralAtomModel``. The target is in
      development: :doc:`../targets/neutral_atoms/target` says what of it
      runs today.

      .. lang-only:: python

         All the code of this tab is also one Python script,
         :download:`first_pulse_program-neutral-atoms.py <scripts/first_pulse_program-neutral-atoms.py>`.

      .. lang-only:: rust

         Download the :download:`complete Rust example <../rust/tutorials/first_pulse_program-neutral-atoms.rs>`
         or run it from the repository root.

         .. code-block:: bash

            cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets \
                --example tutorials--first_pulse_program-neutral-atoms

What you'll learn:

- how to pick a quantum system and one of its qudits;
- how to write a pulse kernel;
- how to simulate it, sweep its amplitude and take shots;
- how to see the schedule the compiler made.

Install
-------

.. lang-only:: python

   CUDA-Q Pulse needs Python 3.12 or newer, on Linux (x86_64 or aarch64, glibc
   2.28 or newer) or on macOS 11 or newer on arm64. Install it in a
   virtual environment, then run the doctor:

   .. code-block:: bash

      python -m venv .venv
      source .venv/bin/activate
      pip install cudaq-pulse
      python -m cudaq_pulse.doctor

   The doctor lists what was installed and checks that it works. Without a
   CUDA extra, it ends with:

   .. code-block:: text

      Result: OK, compilation and CPU simulation work; GPU simulation is not set up.

   That is all this tutorial needs. :doc:`../getting_started` lists the
   supported platforms and the GPU extras.

.. lang-only:: rust

   Build the native C API and install the Rust crate as described in
   :doc:`../getting_started`. The complete Rust examples and their target
   files are in ``docs/rust`` in the CUDA-Q Pulse checkout.

Pick a quantum system
---------------------

A pulse program runs on a *quantum system*: the calibrated physics of a
machine. It holds:

- each qudit's frequencies and coherence times;
- the couplings between qudits;
- the clock that pulses are timed against.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      CUDA-Q Pulse ships a model of a 17-qubit superconducting processor
      built for a distance-3 surface code. Take its first qubit:

      .. lang-only:: rust

         Save the :download:`transmon_surface17.json <../rust/targets/transmon_surface17.json>`
         target next to the example's ``tutorials`` directory in ``targets/``.

      .. code-block:: python

         import cudaq_pulse as pulse

         system = pulse.quantum_system("transmon_surface17")
         qubit = system.qudits[0]

         frequency_ghz = system.qudit_freq[0] / 1e9
         print(qubit)
         print(f"0-1 transition: {frequency_ghz} GHz")
         print(f"clock:          {system.clock_ghz} GHz")

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: target

      .. code-block:: text
         :class: output

         <Qudit 0 -> qudit 0 of transmon_surface17>
         0-1 transition: 3.885 GHz
         clock:          2.0 GHz

      .. rust-output::

         qudit: 0
         dressed transition: 3.884968867 GHz
         clock: 2.0 GHz

      CUDA-Q Pulse calls it a qudit because a transmon has more than two
      levels. The simulator keeps the lowest three, so a pulse that drives
      too hard shows up as population in level 2.

      .. themed-figure:: figures/qudit_levels.svg
         :alt: The three lowest levels of qudit 0, the levels the simulator keeps: the 0-1 transition at 3.885 GHz, the one the drive is tuned to, and the 1-2 transition at 3.701 GHz, 184 MHz lower.
         :width: 60%

         The three levels the simulator keeps for this qubit.

      What to notice: the 1-2 transition sits a little below the 0-1 one.
      A drive tuned to 0-1 mostly leaves level 2 alone.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      ``cat_chain:1`` is one cat: the storage mode ``C0`` that holds it and
      its buffer ``B0``. Its model, ``CatModel``, simulates the storage
      with 20 levels. A storage mode is a qudit
      whose levels are spaced by its frequency, less a small self-Kerr
      per photon. The system's values are illustrative, not those of a
      device:

      .. lang-only:: rust

         Save the :download:`cat_chain_1.json <../rust/targets/cat_chain_1.json>`
         target next to the example's ``tutorials`` directory in ``targets/``.

      .. code-block:: python

         import math

         import numpy as np

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems.cat import CatModel

         system = pulse.quantum_system("cat_chain:1")
         storage = system.qudit("C0")
         model = system.model
         assert isinstance(model, CatModel)
         LEVELS = model.levels_of(storage.index)
         print(model)
         print(model.energies_hz(system.physical_qudits[0], 4))

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: target

      .. code-block:: text
         :class: output

         CatModel(cats={0: 1}, photons=4.0, levels={0: 20, 1: 4}, dense_up_to=512)
         [0.0, 4000000000.0, 7999990000.0, 11999970000.0]

      .. rust-output::

         storage mode C0: qudit 0
         drive frequency: 4.0 GHz
         clock: 1.0 GHz

      .. themed-figure:: figures/storage_levels.svg
         :alt: The 5 lowest of the 20 levels the simulator keeps for the storage mode, nearly evenly spaced: every step is 4.000 GHz, the frequency the drive is tuned to, less 10 kHz for each photon already there, so a drive moves population up and down the whole ladder.
         :width: 60%

         The lowest levels the simulator keeps for this storage mode.

      What to notice: the levels are 4 GHz apart, less 10 kHz for each
      photon already there, the storage's self-Kerr: so close to evenly
      spaced that a drive tuned to the mode moves population up and down
      the whole ladder, not between two levels.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. lang-only:: python

         No neutral-atom system ships yet, so build one in Python: one atom
         at a site, two levels under ``NeutralAtomModel``, driven at a Rabi
         rate of 2 MHz at amplitude 1 and read by fluorescence imaging. The
         numbers are illustrative, not those of a device:

      .. lang-only:: rust

         Load the compile target exported from the same one-atom system.
         The drive frequency is an offset from the atom's resonance.

      .. lang-only:: rust

         Save the :download:`one_atom.json <../rust/targets/one_atom.json>`
         target next to the example's ``tutorials`` directory in ``targets/``.

      .. code-block:: python

         import math

         import cudaq_pulse as pulse
         from cudaq_pulse.quantum_systems import Drive, PhysicalQudit
         from cudaq_pulse.quantum_systems.neutral_atom import (
             FluorescenceReadout,
             NeutralAtomModel,
         )

         system = pulse.quantum_system(
             name="one-atom",
             qudits={
                 0: PhysicalQudit(
                     0,
                     None,
                     t1_us=150.0,
                     t2_star_us=4.0,
                     drive=Drive(
                         amplitude_scale_rad_per_ns=2 * math.pi * 2e6 * 1e-9
                     ),
                     readout=FluorescenceReadout(
                         error_1to0=0.02, error_0to1=0.01
                     ),
                     site=0,
                 )
             },
             sites=[(0.0, 0.0)],
             model=NeutralAtomModel(c6_hz_um6=862.69e9),
             clock_ghz=1.0,
         )
         atom = system.qudits[0]

         print(atom)
         print(system.model)
         print(f"clock: {system.clock_ghz} GHz")

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: target

      .. code-block:: text
         :class: output

         <Qudit 0 -> qudit 0 of one-atom>
         NeutralAtomModel(c6_hz_um6=862690000000.0)
         clock: 1.0 GHz

      .. rust-output::

         atom: qudit 0
         drive offset: 0 Hz
         clock: 1.0 GHz

      What to notice: the atom states no frequency (``None``). The laser's
      frequency is an offset from the atom's ground-Rydberg resonance,
      which is all the simulation needs. The model's ``c6_hz_um6`` is the
      interaction of two atoms in their Rydberg level; with one atom it
      does not enter.

      .. themed-figure:: figures/atom_levels.svg
         :alt: The two levels the simulator keeps for the atom: the ground level 0 and the Rydberg level 1, joined by the laser at a Rabi rate of 2 MHz at amplitude 1; the Rydberg level decays with a T1 of 150 microseconds.
         :width: 60%

         The two levels the simulator keeps for the atom.

Write a pulse kernel
--------------------

.. lang-only:: python

   A pulse program is a Python function with the ``@pulse.kernel`` decorator.

.. lang-only:: rust

   In Rust, write a function with ``#[kernel]`` and call it with the target
   to record its pulse operations.
   The ``Param<f64>`` at index zero leaves the drive amplitude open until
   you bind a value to it. Operations that advance a line take it by mutable
   reference so later operations use its latest state.

Each qudit has two lines:

- a drive line, which carries the microwave pulses that drive it;
- a readout line, which measures it.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      This kernel drives one pulse on the drive line, then reads the qubit
      out:

      .. code-block:: python

         @pulse.kernel
         def rabi(qudit, amplitude: float):
             drive_line = get_drive_line(qudit)
             readout_line = get_readout_line(qudit)
             flip = gaussian(
                 duration=32 * pulse.ns,
                 amplitude=amplitude,
                 sigma=8 * pulse.ns,
             )

             drive(drive_line, flip)
             # Start the readout after the drive pulse ends.
             sync(drive_line, readout_line)
             return readout(readout_line, square(300 * pulse.ns, 0.05))

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: kernel

      What the kernel does:

      - the drive is a Gaussian pulse, 32 ns long and 8 ns wide, at an
        amplitude you choose for each call;
      - ``sync`` lines the two lines up, so the 300 ns readout starts when
        the drive pulse ends;
      - the kernel returns the readout's outcome.

      .. themed-figure:: figures/rabi_pulse.svg
         :alt: The drive pulse of the rabi kernel at amplitude 0.16: a Gaussian 32 ns long, peaking in the middle and cut off at each end at about 14% of its peak.
         :width: 100%

         The drive pulse at amplitude 0.16, as the drive line plays it.

      What to notice: the pulse does not start or end at zero. The
      Gaussian is cut off two ``sigma`` from its peak, at about 14% of its
      height; a longer duration for the same ``sigma`` brings the ends
      closer to zero. Its smooth rise and fall keep its spectrum narrow.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      This kernel drives one pulse on the storage mode's drive line, then
      reads the mode out:

      .. code-block:: python

         @pulse.kernel
         def displace(mode, amplitude: float):
             drive_line = get_drive_line(mode)
             readout_line = get_readout_line(mode)
             push = square(40 * pulse.ns, amplitude)

             drive(drive_line, push)
             # Start the readout after the drive pulse ends.
             sync(drive_line, readout_line)
             return readout(readout_line, square(200 * pulse.ns, 0.05))

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: kernel

      What the kernel does:

      - the drive is a square pulse, 40 ns long, at an amplitude you
        choose for each call. On resonance it displaces the empty mode
        into a coherent state of amplitude ``beta = -i A s T / 2``, ``s``
        the drive line's scale in rad/ns at amplitude 1;
      - ``sync`` lines the two lines up, so the 200 ns readout starts when
        the drive pulse ends;
      - the kernel returns the readout's outcome: a readout of the mode
        itself counts its photons, every photon number an outcome of its
        own.

      The amplitude that makes ``|beta| = 2``, four photons on average:

      .. code-block:: python

         scale = system.drive_amplitude_scale(storage.index)
         amplitude = 2 * 2.0 / (scale * 40)
         print(f"scale {scale:.4f} rad/ns, amplitude {amplitude:.4f}")

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: amplitude

      .. code-block:: text
         :class: output

         scale 0.1257 rad/ns, amplitude 0.7958

      .. themed-figure:: figures/displace_pulse.svg
         :alt: The drive pulse of the displace kernel at amplitude 0.796: a square pulse 40 ns long, at one height from its start to its end.
         :width: 100%

         The drive pulse at that amplitude, as the drive line drives it.

      What to notice: the pulse is flat, and its area sets how far it
      displaces the state.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      This kernel drives one laser pulse on the atom's drive line, then
      images the atom on its readout line:

      .. code-block:: python

         @pulse.kernel
         def rabi(atom, amplitude: float):
             drive_line = get_drive_line(atom)
             readout_line = get_readout_line(atom)

             drive(drive_line, square(250 * pulse.ns, amplitude))
             # Image the atom after the laser pulse ends.
             sync(drive_line, readout_line)
             return readout(readout_line, square(10 * pulse.us, 0.1))

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: kernel

      What the kernel does:

      - the drive is a square pulse, 250 ns long, at an amplitude you
        choose for each call: at amplitude 1, a Rabi rate of 2 MHz, it is
        a π pulse, from the ground level to the Rydberg level;
      - ``sync`` lines the two lines up, so the image starts when the
        laser pulse ends;
      - the image is 10 µs here, far shorter than a real one, to keep the
        simulation short; the kernel returns its outcome.

      .. themed-figure:: figures/atom_rabi_pulse.svg
         :alt: The laser pulse of the rabi kernel at amplitude 1: a square pulse 250 ns long, at one height from its start to its end.
         :width: 100%

         The laser pulse at amplitude 1, on the atom's drive line.

.. lang-only:: python

   Inside a kernel, the operations are used by their bare names. Editors that
   use Pylance or pyright complete and check them with no setup (see
   :doc:`../user_guide/editors`).

.. lang-only:: rust

   The Rust examples use ``NS`` and ``US`` for durations.
   ``checked_scale`` constructs a time of the requested length, and the
   builder converts it to cycles using the target clock.

Durations carry units, so the same kernel runs unchanged on a quantum
system with another clock. The amplitude has no unit: it is a
dimensionless number that scales the samples the drive line plays, and the
quantum system says how fast a given amplitude drives the qudit (see
"Units" in :doc:`../user_guide/conventions`).

Simulate it
-----------

.. lang-only:: python

   ``pulse.simulate`` compiles the kernel for the qudit's quantum system and
   evolves it on the CPU with relaxation and dephasing included.

.. lang-only:: rust

   ``compile`` prepares the kernel, and ``lower`` binds the drive amplitude
   and schedules the pulses. ``simulate`` evolves that schedule on the CPU.
   Pass the number of levels and the qudit's relaxation and dephasing times
   in ``CpuProgramOptions``.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         result = pulse.simulate(rabi, qubit, 0.16)
         levels = result.level_populations(qubit)

         for level, population in enumerate(levels):
             print(f"level {level}: {population:.3f}")

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: simulate

      .. code-block:: text
         :class: output

         level 0: 0.036
         level 1: 0.963
         level 2: 0.001

      .. rust-output::

         level 0: 0.036
         level 1: 0.963
         level 2: 0.000

      .. themed-figure:: figures/rabi_levels.svg
         :alt: The population of each level of qudit 0 after the 0.16 pulse: level 0, 0.036; level 1, 0.963; level 2, 0.001.
         :width: 100%

         The population of each level after the pulse, on a log scale.

      Very little of the population reaches level 2, so the pulse barely
      leaks out of the qubit's two lowest levels.

      At amplitude 0.16 the pulse is close to a π pulse (the sweep below
      puts it at 0.165), and 96% of the population ends up excited. A π
      pulse is the pulse that takes the qubit from one state to the other,
      the X gate.

      Where the rest goes:

      - the qubit starts in a thermal mixture with about 2% already
        excited, which the pulse flips the other way;
      - it relaxes a little during the 300 ns readout.

      .. lang-only:: python

         ``pulse.simulate(rabi, qubit, 0.16, initial_state=[1, 0, 0])`` starts
         the qubit in level 0. The list holds one amplitude per level, so
         ``[1, 0, 0]`` puts all of the population in level 0.

      .. lang-only:: rust

         ``initial_density`` specifies the starting density matrix in row
         order. The example puts 97.9% of the population in level 0 and 2.1%
         in level 1. To start in level 0, leave ``initial_density`` empty.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      The storage loses photons slowly, at its T1 of 100 µs, so the
      readout leaves the photon numbers nearly as the pulse made them:

      .. lang-only:: rust

         Set the storage's 20 photon levels, Kerr anharmonicity, coherence
         times, and drive scale in ``CpuProgramOptions``.

      .. code-block:: python

         result = pulse.simulate(displace, storage, amplitude)
         levels = result.level_populations(storage)

         print("levels simulated:", result.dims)
         for photons, population in enumerate(levels[:8]):
             print(f"{photons} photons: {population:.3f}")
         mean = sum(n * population for n, population in enumerate(levels))
         print(f"mean photon number: {mean:.3f}")

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: simulate

      .. code-block:: text
         :class: output

         levels simulated: (20,)
         0 photons: 0.018
         1 photons: 0.074
         2 photons: 0.147
         3 photons: 0.196
         4 photons: 0.195
         5 photons: 0.156
         6 photons: 0.104
         7 photons: 0.059
         mean photon number: 3.991

      .. rust-output::

         levels simulated: [20]
         0 photons: 0.018
         1 photons: 0.074
         2 photons: 0.147
         3 photons: 0.196
         4 photons: 0.195
         5 photons: 0.156
         6 photons: 0.104
         7 photons: 0.059
         mean photon number: 3.991

      .. themed-figure:: figures/displace_photons.svg
         :alt: The population of each photon number of the storage mode after the pulse, from 0 to 14 photons, beside a Poisson distribution of the same mean, 3.991 photons. Both peak at 3 and 4 photons, at 0.196, and the two differ by less than 1e-6.
         :width: 100%

         The population of each photon number after the pulse, with a
         Poisson distribution of the same mean.

      What to notice: the simulation holds the storage's 20 levels alone.
      The buffer is not in the register: the program leaves it alone, and
      with the pump off it holds no photons. The photon numbers follow a Poisson distribution of mean ``|beta|^2``, near 4,
      the mark of a coherent state, and the levels above 7 hold the rest.
      A cat qubit's two states are two such coherent states, of
      amplitudes ``beta`` and ``-beta``.

      The readout counts the photons, and a photon number has no phase,
      so the state left after it has lost the coherent state's phase. To
      see the state the pulse made, drive the same pulse with no readout
      and ask for the density matrix:

      .. code-block:: python

         @pulse.kernel
         def displace_only(mode, amplitude: float):
             drive(get_drive_line(mode), square(40 * pulse.ns, amplitude))


         state = pulse.simulate(displace_only, storage, amplitude).density_matrix
         lowering = np.diag(np.sqrt(np.arange(1, len(state))), 1)
         beta = np.trace(state @ lowering)
         purity = np.real(np.trace(state @ state))
         print(f"<a> = {abs(beta.real):.3f} {beta.imag:+.3f}i")
         print(f"purity: {purity:.6f}")

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: displace_only

      .. code-block:: text
         :class: output

         <a> = 0.005 -2.000i
         purity: 0.999645

      Its Wigner function, a picture of the state in the plane of the
      complex amplitude, follows from the density matrix:

      .. themed-figure:: figures/displace_wigner.svg
         :alt: The Wigner function of the storage mode after the pulse with no readout, over the plane of the complex amplitude alpha: one round peak, the shape of the vacuum's, moved from the origin to the state's mean amplitude, beta = 0.01-2.00i, and nowhere negative but for a dip of 7e-05 of its peak. Its highest point is at 0.00-2.00i.
         :width: 60%

         The Wigner function of the mode after the pulse, with no readout.

      What to notice: the state is the vacuum's round peak moved to
      ``beta = -2i``, and it stays nearly pure: a coherent state.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         result = pulse.simulate(rabi, atom, 1.0)
         levels = result.level_populations(atom)

         for level, population in enumerate(levels):
             print(f"level {level}: {population:.3f}")

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: simulate

      .. code-block:: text
         :class: output

         level 0: 0.079
         level 1: 0.921

      .. rust-output::

         level 0: 0.079
         level 1: 0.921

      .. themed-figure:: figures/atom_rabi_levels.svg
         :alt: The population of each level of the atom after the pulse at amplitude 1: level 0, 0.079; level 1, 0.921.
         :width: 100%

         The population of each level after the pulse.

      What to notice: the π pulse does not reach the Rydberg level
      entirely. The atom dephases during the pulse, at its ``t2_star_us``
      of 4 µs, and its Rydberg level decays during the image, at its
      ``t1_us`` of 150 µs.

Sweep the amplitude
-------------------

An experiment repeats the program over a range of amplitudes.

.. lang-only:: python

   Give ``pulse.simulate`` an array of amplitudes to run the program once
   per value and read the results as a sweep.

.. lang-only:: rust

   Pass the compiled kernel, the sweep shape and one argument row per
   amplitude to ``simulate_sweep``. The result preserves the order of the
   supplied rows.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      A Rabi experiment reads the excited-state population after each
      pulse:

      .. code-block:: python

         import numpy as np

         amplitudes = np.linspace(0, 0.4, 41)
         sweep = pulse.simulate(rabi, qubit, amplitudes)
         populations = sweep.level_population(1)

         print("members:", sweep.shape, "populations:", populations.shape)
         print("compilations:", rabi.cache_info().compiled)
         best = np.argmax(populations)
         print(f"largest: {populations[best]:.3f} at {amplitudes[best]:.2f}")
         print(sweep[best])

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: sweep

      .. code-block:: text
         :class: output

         members: (41,) populations: (41,)
         compilations: 1
         largest: 0.963 at 0.16
         <SimulationResult qudits (0,), dims (3,), 1 measurement, 3 branches, no records, 0.0 to 332.0 ns>

      .. rust-output::

         members: [41], populations: 41
         largest: 0.963 at 0.16

      .. themed-figure:: figures/rabi_sweep.svg
         :alt: Simulated excited-state population after the 32 ns Gaussian pulse, for drive amplitudes from 0 to 0.4, with a cosine fit. The population rises from 0.02 to 0.96; the fit puts the pi pulse at amplitude 0.165, and the population falls back near 0.33, a full turn.
         :width: 100%

         The excited-state population after the pulse, for each amplitude,
         with a cosine fit.

      What to notice: the fit puts the π pulse at 0.165, and the
      population returns close to zero near 0.33, a full rotation.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      Read the mean photon number after each pulse, at amplitudes up to
      one and a half times the one above:

      .. code-block:: python

         amplitudes = np.linspace(0, 1.5, 16) * amplitude
         sweep = pulse.simulate(displace, storage, amplitudes)
         levels = sweep.level_populations(storage)  # one row per amplitude
         photons = levels @ np.arange(levels.shape[1])

         print("compilations:", displace.cache_info().compiled)
         for each, mean in zip(amplitudes[::5], photons[::5]):
             print(f"amplitude {each:.3f}: mean photon number {mean:.3f}")

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: sweep

      .. code-block:: text
         :class: output

         compilations: 1
         amplitude 0.000: mean photon number 0.000
         amplitude 0.398: mean photon number 0.998
         amplitude 0.796: mean photon number 3.991
         amplitude 1.194: mean photon number 8.978

      .. rust-output::

         amplitude 0.000: mean photon number 0.000
         amplitude 0.398: mean photon number 0.998
         amplitude 0.796: mean photon number 3.991
         amplitude 1.194: mean photon number 8.978

      .. themed-figure:: figures/displace_sweep.svg
         :alt: The simulated mean photon number after the 40 ns square pulse, for drive amplitudes from 0 to 1.194, with the closed form (A s T / 2) squared. It grows from 0.00 to 8.98 as the square of the amplitude, every simulated point on the curve, and has no maximum: a linear mode has no pi pulse.
         :width: 100%

         The mean photon number after the pulse, for each amplitude, with
         the closed form.

      What to notice: the photon number grows as the square of the
      amplitude, ``|beta|^2 = (A s T / 2)^2``, the simulated means a little
      below it as the storage loses photons at its T1 during the pulse and
      the readout. A linear mode has no π pulse: a stronger pulse only
      pushes the state further from the vacuum.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      A Rabi experiment reads the Rydberg population after each pulse:

      .. code-block:: python

         import numpy as np

         amplitudes = np.linspace(0, 2, 21)
         sweep = pulse.simulate(rabi, atom, amplitudes)
         populations = sweep.level_population(1)

         print("compilations:", rabi.cache_info().compiled)
         for amplitude, population in zip(amplitudes[::5], populations[::5]):
             print(
                 f"amplitude {amplitude:.1f}: "
                 f"Rydberg population {population:.3f}"
             )

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: sweep

      .. code-block:: text
         :class: output

         compilations: 1
         amplitude 0.0: Rydberg population 0.000
         amplitude 0.5: Rydberg population 0.458
         amplitude 1.0: Rydberg population 0.921
         amplitude 1.5: Rydberg population 0.471
         amplitude 2.0: Rydberg population 0.015

      .. rust-output::

         amplitude 0.0: Rydberg population 0.000
         amplitude 0.5: Rydberg population 0.458
         amplitude 1.0: Rydberg population 0.921
         amplitude 1.5: Rydberg population 0.471
         amplitude 2.0: Rydberg population 0.015

      .. themed-figure:: figures/atom_rabi_sweep.svg
         :alt: Simulated Rydberg population of the atom after the 250 ns laser pulse, for amplitudes from 0 to 2, with a cosine fit. The population rises from 0.00 to 0.92; the fit puts the pi pulse at amplitude 1.005, and the population falls back to 0.01 at 2, a full turn.
         :width: 100%

         The Rydberg population after the pulse, for each amplitude, with a
         cosine fit.

      What to notice: the population turns once from amplitude 0 to 2, a
      π pulse at 1 and a full turn at 2.

.. lang-only:: python

   The ``float`` annotation keeps ``amplitude`` as a parameter of the
   compiled program. A sweep compiles once, binds each amplitude, and on
   the CPU evolves every member's state together. Each result matches the
   result of its own ``pulse.simulate(rabi, qubit, amplitude)`` call.
   ``sweep[i]`` gives member ``i``. See :ref:`simulation-sweeps` for the
   NumPy broadcasting rules and an example grid.

.. lang-only:: rust

   The ``Param<f64>`` leaves the amplitude open in the compiled kernel.
   ``simulate_sweep`` binds and simulates each argument row in turn.
   ``sweep.get(&[i])`` reads member ``i``. To sweep more than one parameter,
   supply a shape with multiple axes and argument rows in row-major order.

Take shots
----------

A simulation gives probabilities, while an experiment gives one outcome per
shot. Ask for shots, and the simulator samples them from the same
evolution.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         result = pulse.simulate(
             rabi,
             qubit,
             0.16,
             shots_count=1000,
             seed=7,
         )
         outcomes = np.asarray(result.records)

         print("shape:", outcomes.shape)
         print("fraction that read 1:", outcomes.mean())

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: shots

      .. code-block:: text
         :class: output

         shape: (1000, 1)
         fraction that read 1: 0.956

      .. rust-output::

         shape: (1000, 1)
         fraction that read 1: 0.968

      ``records`` holds one row per shot and one column per readout, here
      the kernel's single readout.

      .. themed-figure:: figures/rabi_shots.svg
         :alt: The fraction of the first n of 1000 sampled shots that read 1, against n on a log scale. It wanders at first and settles at 0.956, inside a band of two standard errors around the excited-state population of 0.963, which narrows as the shots add up.
         :width: 100%

         The mean of the first *n* shots against *n*, with a band of two
         standard errors around the population.

      What to notice: the mean wanders while there are few shots, and
      settles near the population as the band narrows as 1/√n.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         result = pulse.simulate(
             displace,
             storage,
             amplitude,
             shots_count=1000,
             seed=7,
         )
         outcomes = np.asarray(result.records)

         print("shape:", outcomes.shape)
         print("first ten shots:", outcomes[:10, 0].tolist())
         print("mean photon number of the shots:", outcomes.mean())

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: shots

      .. code-block:: text
         :class: output

         shape: (1000, 1)
         first ten shots: [4, 5, 2, 3, 3, 2, 3, 8, 8, 5]
         mean photon number of the shots: 3.944

      .. rust-output::

         shape: (1000, 1)
         first ten shots: [3, 0, 7, 4, 4, 3, 4, 3, 2, 3]
         mean photon number of the shots: 3.947

      ``records`` holds one row per shot and one column per readout, here
      the kernel's single readout. Each outcome is the number of photons
      that shot found.

      .. themed-figure:: figures/displace_shots.svg
         :alt: The photon numbers that 1000 sampled shots found, as the fraction of the shots at each number from 0 to 11, beside the simulated population of each. The shots scatter around the populations; their mean, 3.94 photons, is near the simulated mean of 3.991.
         :width: 100%

         The photon numbers the 1000 shots found, with the population of
         each.

      What to notice: the shots scatter over the photon numbers, and their
      mean comes close to the mean photon number that the simulation
      gives exactly.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      The camera occasionally miscounts an atom's photons. The assignment
      probabilities model the resulting error in each shot.

      .. lang-only:: python

         ``readout="model"`` uses the errors from the quantum system.

      .. lang-only:: rust

         Each row of ``ReadoutAssignment.probabilities`` gives the chance of
         reporting 0 or 1 for one true level.

      .. code-block:: python

         result = pulse.simulate(
             rabi,
             atom,
             1.0,
             shots_count=1000,
             seed=7,
             readout="model",
         )
         outcomes = np.asarray(result.records)

         print("shape:", outcomes.shape)
         print("fraction that read 1:", outcomes.mean())

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: shots

      .. code-block:: text
         :class: output

         shape: (1000, 1)
         fraction that read 1: 0.892

      .. rust-output::

         shape: (1000, 1)
         fraction that read 1: 0.906

      ``records`` holds one row per shot and one column per readout, here
      the kernel's single image.

      .. themed-figure:: figures/atom_shots.svg
         :alt: What 1000 shots of the pi pulse read through the imaging's errors: the Rydberg population is 0.921; reporting a Rydberg atom as 0 with probability 0.02 and a ground atom as 1 with probability 0.01, the expected fraction that reads 1 is 0.903, and the shots read 1 in 0.892 of cases.
         :width: 100%

         The Rydberg population, the fraction expected to read 1 through
         the imaging's errors, and the fraction the shots read 1.

      What to notice: the fraction that read 1 falls below the Rydberg
      population, as the readout's ``error_1to0`` reports some atoms in
      the Rydberg level as 0.

See what was compiled
---------------------

.. lang-only:: python

   ``lower`` compiles and schedules a call without running it, so you can see
   when each pulse is driven:

.. lang-only:: rust

   ``compile`` prepares the kernel. ``lower`` fills in the amplitude and
   schedules the pulses. The event table shows when the drive and readout
   occur in clock cycles.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         scheduled = rabi.lower(qubit, 0.16)

         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: schedule

      .. code-block:: text
         :class: output

         kind      start length
         drive         0     64
         readout      64    600

      Times count cycles of the 2 GHz clock. The 32 ns drive pulse is 64
      cycles, and the readout starts at cycle 64, where ``sync`` put it.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         scheduled = displace.lower(storage, amplitude)

         print(f"clock: {system.clock_ghz} GHz")
         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: schedule

      .. code-block:: text
         :class: output

         clock: 1.0 GHz
         kind      start length
         drive         0     40
         readout      40    200

      Times count cycles of the system's 1 GHz clock. The 40 ns drive
      pulse is 40 cycles, and the readout starts at cycle 40, where
      ``sync`` put it.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         scheduled = rabi.lower(atom, 1.0)

         print(f"{'kind':8} {'start':>6} {'length':>6}")
         for event in scheduled.schedule:
             start = event.start_cycles
             length = event.duration_cycles
             print(f"{event.kind:8} {start:>6} {length:>6}")

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: schedule

      .. code-block:: text
         :class: output

         kind      start length
         drive         0    250
         readout     250  10000

      Times count cycles of the system's 1 GHz clock. The 250 ns laser
      pulse is 250 cycles, and the image starts at cycle 250, where
      ``sync`` put it.

Draw it
-------

.. lang-only:: python

   ``timeline()`` draws the schedule with matplotlib. Install it with the
   ``[viz]`` extra.

   .. code-block:: bash

      pip install "cudaq-pulse[viz]"

.. lang-only:: rust

   ``Timeline::from_schedule`` lays out the scheduled pulses in clock cycles
   and ``save_schedule`` writes the SVG.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python
         :class: viz

         figure = scheduled.timeline()
         figure.savefig("rabi_schedule.svg")

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: timeline

      .. themed-figure:: figures/rabi_schedule.svg
         :alt: Timeline of one call of the Rabi kernel on D1: a 32 ns Gaussian drive pulse, then, where sync puts it, a 300 ns square readout pulse on the readout line.
         :width: 100%

         The schedule of one call, in nanoseconds: each pulse is its
         envelope as the controller plays it. ``timeline()`` draws the
         same schedule as bars, in clock cycles.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python
         :class: viz

         figure = scheduled.timeline()
         figure.savefig("displace_schedule.svg")

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: timeline

      .. themed-figure:: figures/displace_schedule.svg
         :alt: Timeline of one call of the displace kernel on the storage mode: a 40 ns square drive pulse, then, where sync puts it, a 200 ns square readout pulse on the readout line.
         :width: 100%

         The schedule of one call, in nanoseconds: each pulse is its
         envelope as the controller drives it. ``timeline()`` draws the
         same schedule as bars, in clock cycles.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python
         :class: viz

         figure = scheduled.timeline()
         figure.savefig("atom_rabi_schedule.svg")

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: timeline

      .. themed-figure:: figures/atom_rabi_schedule.svg
         :alt: Timeline of one call of the rabi kernel on the atom: a 250 ns square laser pulse on its drive line, then, where sync puts it, the image on its readout line, shown for its first 1500 ns of 10 microseconds.
         :width: 100%

         The schedule of one call, in nanoseconds; the image goes on past
         the right edge.

The same program as MLIR
------------------------

.. lang-only:: python

   ``mlir()`` returns the program in the Pulse dialect, the form that compiler
   passes, simulators and controller backends read. The text has one operation
   per line. This page wraps the long lines to fit, and writes ``{...}`` for
   the module's attributes, one long line of settings, the clock and the qudit
   among them:

.. lang-only:: rust

   ``mlir(IrLevel::Pulse)`` returns the scheduled program in the Pulse
   dialect. The examples below abbreviate the module's attribute line and
   wrap long operation lines.

.. tab-set::
   :sync-group: target

   .. tab-item:: Transmons
      :sync: transmons

      .. code-block:: python

         print(scheduled.mlir())

      .. rust-code:: tutorials/first_pulse_program-transmons.rs
         :region: mlir

      .. code-block:: text
         :class: output abridged

         module @rabi attributes {...} {
           func.func @main()
               attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
             %cst = arith.constant 1.600000e-01 : f64
             %cst_0 = arith.constant 0.000000e+00 : f64
             %cst_1 = arith.constant 5.000000e-02 : f64
             %c600_i64 = arith.constant 600 : i64
             %cst_2 = arith.constant 1.600000e+01 : f64
             %c64_i64 = arith.constant 64 : i64
             %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
             %line, %tone = pulse.get_drive_line %0
                 {frequency_hz = 3884968867.2938495 : f64}
                 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
             %line_3, %tone_4 = pulse.get_readout_line %0
                 {frequency_hz = 6.769000e+09 : f64}
                 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
             %1 = pulse.gaussian %c64_i64, %cst, %cst_2
                 : i64, f64, f64 -> !pulse.waveform
             %updated_line, %updated_tone = pulse.drive %line, %1, %tone
                 <{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
                 : !pulse.drive_line, !pulse.waveform, !pulse.tone
                 -> !pulse.drive_line, !pulse.tone
             %2:2 = pulse.sync %updated_line, %line_3
                 : !pulse.drive_line, !pulse.readout_line
                 -> !pulse.drive_line, !pulse.readout_line
             %3 = pulse.square %c600_i64, %cst_1, %cst_0
                 : i64, f64, f64 -> !pulse.waveform
             %updated_line_5, %updated_tone_6, %result =
                 pulse.readout %2#1, %3, %tone_4, iq
                 <{duration_cycles = 600 : i64, start_cycles = 64 : i64}>
                 : !pulse.readout_line, !pulse.waveform, !pulse.tone
                 -> !pulse.readout_line, !pulse.tone, !pulse.measurement
             return
           }
         }

      .. rust-output::
         :class: abridged

         module @rabi attributes {...} {
           func.func @main()
               attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
             %cst = arith.constant 0.000000e+00 : f64
             %cst_0 = arith.constant 5.000000e-02 : f64
             %c600_i64 = arith.constant 600 : i64
             %cst_1 = arith.constant 1.600000e+01 : f64
             %c64_i64 = arith.constant 64 : i64
             %cst_2 = arith.constant 1.600000e-01 : f64
             %0 = pulse.qudit_alloc {qudit = 0 : i64}
                 : !pulse.qudit
             %line, %tone = pulse.get_drive_line %0
                 {frequency_hz = 3884968867.2938495 : f64}
                 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
             %line_3, %tone_4 = pulse.get_readout_line %0
                 {frequency_hz = 6.769000e+09 : f64}
                 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
             %1 = pulse.gaussian %c64_i64, %cst_2, %cst_1
                 : i64, f64, f64
                 -> !pulse.waveform
             %updated_line, %updated_tone = pulse.drive %line, %1, %tone
                 <{duration_cycles = 64 : i64, start_cycles = 0 : i64}>
                 : !pulse.drive_line, !pulse.waveform, !pulse.tone
                 -> !pulse.drive_line, !pulse.tone
             %2:2 = pulse.sync %updated_line, %line_3
                 : !pulse.drive_line, !pulse.readout_line
                 -> !pulse.drive_line, !pulse.readout_line
             %3 = pulse.square %c600_i64, %cst_0, %cst
                 : i64, f64, f64
                 -> !pulse.waveform
             %updated_line_5, %updated_tone_6, %result = pulse.readout %2#1, %3,
                 %tone_4, iq
                 <{duration_cycles = 600 : i64, start_cycles = 64 : i64}>
                 : !pulse.readout_line, !pulse.waveform, !pulse.tone
                 -> !pulse.readout_line, !pulse.tone, !pulse.measurement
             return
           }
         }

      What to notice: the kernel's ``drive``, ``sync`` and ``readout`` are
      ``pulse.drive``, ``pulse.sync`` and ``pulse.readout``, in that
      order. The drive and the readout carry the start and duration in
      cycles listed above, between ``<{`` and ``}>``. The constants at the
      top are the program's numbers, such as the pulse lengths of 64 and
      600 cycles and this call's amplitude, 0.16.

      .. lang-only:: python

         ``lower`` fills in the amplitude. The drive line's frequency is
         qudit 0's 0-1 transition with its couplings to its neighbours
         included, 31 kHz below the 3.885 GHz printed above. The model
         calls it ``dressed_frequency_hz``.

      .. lang-only:: rust

         ``lower`` fills in the amplitude. The drive line uses the
         dressed transition frequency from the target.

   .. tab-item:: Cat Qubits
      :sync: cat-qubits

      .. code-block:: python

         print(scheduled.mlir())

      .. rust-code:: tutorials/first_pulse_program-cat-qubits.rs
         :region: mlir

      .. code-block:: text
         :class: output abridged

         module @displace attributes {...} {
           func.func @main()
               attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
             %cst = arith.constant 0.79577471545947675 : f64
             %cst_0 = arith.constant 5.000000e-02 : f64
             %c200_i64 = arith.constant 200 : i64
             %cst_1 = arith.constant 0.000000e+00 : f64
             %c40_i64 = arith.constant 40 : i64
             %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
             %line, %tone = pulse.get_drive_line %0
                 {frequency_hz = 4.000000e+09 : f64}
                 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
             %line_2, %tone_3 = pulse.get_readout_line %0
                 {frequency_hz = 4.000000e+09 : f64}
                 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
             %1 = pulse.square %c40_i64, %cst, %cst_1
                 : i64, f64, f64 -> !pulse.waveform
             %updated_line, %updated_tone = pulse.drive %line, %1, %tone
                 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
                 : !pulse.drive_line, !pulse.waveform, !pulse.tone
                 -> !pulse.drive_line, !pulse.tone
             %2:2 = pulse.sync %updated_line, %line_2
                 : !pulse.drive_line, !pulse.readout_line
                 -> !pulse.drive_line, !pulse.readout_line
             %3 = pulse.square %c200_i64, %cst_0, %cst_1
                 : i64, f64, f64 -> !pulse.waveform
             %updated_line_4, %updated_tone_5, %result =
                 pulse.readout %2#1, %3, %tone_3, iq
                 <{duration_cycles = 200 : i64, start_cycles = 40 : i64}>
                 : !pulse.readout_line, !pulse.waveform, !pulse.tone
                 -> !pulse.readout_line, !pulse.tone, !pulse.measurement
             return
           }
         }

      .. rust-output::
         :class: abridged

         module @displace attributes {...} {
           func.func @main()
               attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
             %cst = arith.constant 5.000000e-02 : f64
             %c200_i64 = arith.constant 200 : i64
             %cst_0 = arith.constant 0.000000e+00 : f64
             %c40_i64 = arith.constant 40 : i64
             %cst_1 = arith.constant 0.79577471545947675 : f64
             %0 = pulse.qudit_alloc {qudit = 0 : i64}
                 : !pulse.qudit
             %line, %tone = pulse.get_drive_line %0
                 {frequency_hz = 4.000000e+09 : f64}
                 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
             %line_2, %tone_3 = pulse.get_readout_line %0
                 {frequency_hz = 4.000000e+09 : f64}
                 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
             %1 = pulse.square %c40_i64, %cst_1, %cst_0
                 : i64, f64, f64
                 -> !pulse.waveform
             %updated_line, %updated_tone = pulse.drive %line, %1, %tone
                 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
                 : !pulse.drive_line, !pulse.waveform, !pulse.tone
                 -> !pulse.drive_line, !pulse.tone
             %2:2 = pulse.sync %updated_line, %line_2
                 : !pulse.drive_line, !pulse.readout_line
                 -> !pulse.drive_line, !pulse.readout_line
             %3 = pulse.square %c200_i64, %cst, %cst_0
                 : i64, f64, f64
                 -> !pulse.waveform
             %updated_line_4, %updated_tone_5, %result = pulse.readout %2#1, %3,
                 %tone_3, iq
                 <{duration_cycles = 200 : i64, start_cycles = 40 : i64}>
                 : !pulse.readout_line, !pulse.waveform, !pulse.tone
                 -> !pulse.readout_line, !pulse.tone, !pulse.measurement
             return
           }
         }

      What to notice: the kernel's ``drive``, ``sync`` and ``readout`` are
      ``pulse.drive``, ``pulse.sync`` and ``pulse.readout``, in that
      order, as on any target. The drive and the readout carry the start
      and duration in cycles listed above, between ``<{`` and ``}>``. The
      constants at the top are the program's numbers, such as the pulse
      lengths of 40 and 200 cycles and this call's amplitude. The drive
      line's frequency is the storage mode's
      4 GHz.

   .. tab-item:: Neutral Atoms
      :sync: neutral-atoms

      .. code-block:: python

         print(scheduled.mlir())

      .. rust-code:: tutorials/first_pulse_program-neutral-atoms.rs
         :region: mlir

      .. code-block:: text
         :class: output abridged

         module @rabi attributes {...} {
           func.func @main()
               attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
             %cst = arith.constant 1.000000e+00 : f64
             %cst_0 = arith.constant 1.000000e-01 : f64
             %c10000_i64 = arith.constant 10000 : i64
             %cst_1 = arith.constant 0.000000e+00 : f64
             %c250_i64 = arith.constant 250 : i64
             %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
             %line, %tone = pulse.get_drive_line %0
                 {frequency_hz = 0.000000e+00 : f64}
                 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
             %line_2, %tone_3 = pulse.get_readout_line %0
                 {frequency_hz = 0.000000e+00 : f64}
                 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
             %1 = pulse.square %c250_i64, %cst, %cst_1
                 : i64, f64, f64 -> !pulse.waveform
             %updated_line, %updated_tone = pulse.drive %line, %1, %tone
                 <{duration_cycles = 250 : i64, start_cycles = 0 : i64}>
                 : !pulse.drive_line, !pulse.waveform, !pulse.tone
                 -> !pulse.drive_line, !pulse.tone
             %2:2 = pulse.sync %updated_line, %line_2
                 : !pulse.drive_line, !pulse.readout_line
                 -> !pulse.drive_line, !pulse.readout_line
             %3 = pulse.square %c10000_i64, %cst_0, %cst_1
                 : i64, f64, f64 -> !pulse.waveform
             %updated_line_4, %updated_tone_5, %result =
                 pulse.readout %2#1, %3, %tone_3, iq
                 <{duration_cycles = 10000 : i64, start_cycles = 250 : i64}>
                 : !pulse.readout_line, !pulse.waveform, !pulse.tone
                 -> !pulse.readout_line, !pulse.tone, !pulse.measurement
             return
           }
         }

      .. rust-output::
         :class: abridged

         module @rabi attributes {...} {
           func.func @main()
               attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
             %cst = arith.constant 1.000000e-01 : f64
             %c10000_i64 = arith.constant 10000 : i64
             %cst_0 = arith.constant 0.000000e+00 : f64
             %c250_i64 = arith.constant 250 : i64
             %cst_1 = arith.constant 1.000000e+00 : f64
             %0 = pulse.qudit_alloc {qudit = 0 : i64}
                 : !pulse.qudit
             %line, %tone = pulse.get_drive_line %0
                 {frequency_hz = 0.000000e+00 : f64}
                 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
             %line_2, %tone_3 = pulse.get_readout_line %0
                 {frequency_hz = 0.000000e+00 : f64}
                 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
             %1 = pulse.square %c250_i64, %cst_1, %cst_0
                 : i64, f64, f64
                 -> !pulse.waveform
             %updated_line, %updated_tone = pulse.drive %line, %1, %tone
                 <{duration_cycles = 250 : i64, start_cycles = 0 : i64}>
                 : !pulse.drive_line, !pulse.waveform, !pulse.tone
                 -> !pulse.drive_line, !pulse.tone
             %2:2 = pulse.sync %updated_line, %line_2
                 : !pulse.drive_line, !pulse.readout_line
                 -> !pulse.drive_line, !pulse.readout_line
             %3 = pulse.square %c10000_i64, %cst, %cst_0
                 : i64, f64, f64
                 -> !pulse.waveform
             %updated_line_4, %updated_tone_5, %result = pulse.readout %2#1, %3,
                 %tone_3, iq
                 <{duration_cycles = 10000 : i64, start_cycles = 250 : i64}>
                 : !pulse.readout_line, !pulse.waveform, !pulse.tone
                 -> !pulse.readout_line, !pulse.tone, !pulse.measurement
             return
           }
         }

      What to notice: the kernel's ``drive``, ``sync`` and ``readout`` are
      ``pulse.drive``, ``pulse.sync`` and ``pulse.readout``, as on any
      target. The drive line's frequency is 0 Hz: an offset from the
      atom's resonance, which the system does not state. Nothing of the
      program names the atom's site or its model, so the program exports
      as one on any other target does.

You don't need to read MLIR to use CUDA-Q Pulse, but it's there when you
want to check what the compiler did. :doc:`../architecture/dialects`
describes it.

Where to go next
----------------

Each of these examples takes one idea from this page further. Run them from
a clone of the repository with ``python examples/<file>``.

On transmons:

- :example:`01_single_qubit_rabi.py` sweeps a square pulse instead, and
  compiles the kernel for a quantum system with a 1 GHz clock.
- :example:`03_t1_t2_dissipator.py` compares a simulated T1 decay with the
  exponential the model predicts, alongside Ramsey and Hahn-echo kernels.
- :example:`08_readout_and_branching.py` branches on a measurement, as in
  an active reset.
- :example:`16_visualization.py` draws the schedules of a three-qubit
  program under two scheduling policies.
- :example:`transmon/transmon_surface17_rabi.py` drives qubit D5 with its
  calibrated π pulse and follows the program down to the operator form the
  simulator evolves.
- :doc:`../targets/transmons/tutorials/coherence` measures T1 and dephasing
  with the quantum system's calibrated pulses.

On cat qubits:

- :example:`cat/storage_mode_displacement.py` checks the displacement
  against the Poisson distribution, the amplitude and the purity.
- :example:`cat/storage_mode_loss.py` lets a coherent state lose photons
  and compares it with the closed forms.
- :doc:`../targets/cat_qubits/tutorials/storage_mode` goes on from here: a
  storage mode's loss, the dispersive shift of its ancilla and the parity
  of a cat, read through the ancilla.

On neutral atoms:

- :example:`neutral_atom/van_der_waals_blockade.py` drives two atoms with one
  global laser: close together they share one Rydberg excitation, the
  blockade, and turn faster than one atom.
- :doc:`../targets/neutral_atoms/target` describes the atoms, their
  interaction and how they are simulated.

The next tutorial, :doc:`several_qubits`, drives several qudits at once and
lines their pulses up.

For the details behind this page:

- :doc:`../user_guide/kernels` covers what a kernel can contain;
- :doc:`../user_guide/quantum_systems` covers how quantum systems are
  described and calibrated;
- :doc:`../user_guide/compilation` covers how calls compile and what they
  return.
