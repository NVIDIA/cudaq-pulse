..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Storage Mode and Its Ancilla
==============================

.. meta::
   :description: Simulate a cat qubit's storage mode: drive a coherent state, count photons, model photon loss and the dispersive shift, and read photon-number parity.

A cat qubit lives in a *storage mode*: a microwave resonator with many
photons in it, read through a transmon ancilla. This tutorial simulates the
parts of that device that run today, with ``OscillatorModel``: a storage
mode driven into a coherent state and counted, its loss of photons, the
dispersive shift an ancilla gives it, and its photon-number parity read
through the ancilla. :doc:`../target` describes the whole
target; its table, repeated here, says what is built and what is planned.

.. include:: ../status.inc

The code of each step is a part of one of the examples under
``examples/cat/``, shown here as the examples have it. The numbers are
illustrative, those of the library's physics tests, not those of a device.
The whole tutorial runs on a laptop CPU.

Download this tutorial's code as one script:
:download:`storage_mode.py <../../../tutorials/scripts/storage_mode.py>`.

A storage mode
--------------

A storage mode is a qudit that gives no ``anharmonicity_hz``: its levels
are evenly spaced, and ``OscillatorModel`` simulates it with as many levels
as it is given, here 30.

.. literalinclude:: ../../../../examples/cat/storage_mode_displacement.py
   :language: python
   :start-after: # [start storage mode]
   :end-before: # [end storage mode]

.. rust-code:: tutorials/storage_mode.rs
   :region: target

.. code-block:: text
   :class: output

   OscillatorModel(levels={0: 30})
   [0.0, 4000000000.0, 8000000000.0, 12000000000.0]

.. rust-output::

   Storage mode with 30 levels
   [0.0, 4000000000.0, 8000000000.0, 12000000000.0]

A resonant square pulse displaces the empty mode into a coherent state:
its photon numbers follow a Poisson distribution, ``<a>`` is the
displacement, and the state stays pure.

.. literalinclude:: ../../../../examples/cat/storage_mode_displacement.py
   :language: python
   :start-after: # [start displace]
   :end-before: # [end displace]

.. rust-code:: tutorials/storage_mode.rs
   :region: displace

.. code-block:: text
   :class: output

   mean photon number 4.000000 (|beta|^2 = 4)
   <a> = 0.000000 -2.000000i (beta = -2i)
   purity 1.000000000

.. themed-figure:: ../../../tutorials/figures/storage_wigner.svg
   :alt: The Wigner function of the storage mode after the displacing pulse, over the plane of the complex amplitude alpha: the vacuum's round peak moved to the mean amplitude <a> = 0.00-2.00i, and nowhere negative, as a pure coherent state's is.
   :width: 60%

   The Wigner function of the mode after the pulse.

What to notice: the vacuum's round peak, moved to ``<a> = -2i`` and
nowhere negative: a coherent state.

Counting photons
----------------

A readout of the mode itself measures its photon number. Every level is an
outcome of its own, and the simulation follows each, with its probability:

.. literalinclude:: ../../../../examples/cat/storage_mode_displacement.py
   :language: python
   :start-after: # [start count]
   :end-before: # [end count]

.. rust-code:: tutorials/storage_mode.rs
   :region: count

.. code-block:: text
   :class: output

   n = 0: probability 0.0183, Poisson 0.0183
   n = 1: probability 0.0733, Poisson 0.0733
   n = 2: probability 0.1465, Poisson 0.1465
   n = 3: probability 0.1954, Poisson 0.1954
   n = 4: probability 0.1954, Poisson 0.1954
   n = 5: probability 0.1563, Poisson 0.1563
   n = 6: probability 0.1042, Poisson 0.1042
   n = 7: probability 0.0595, Poisson 0.0595
   mean of 2000 shots 4.130

.. rust-output::

   n = 0: probability 0.0183, Poisson 0.0183
   n = 1: probability 0.0733, Poisson 0.0733
   n = 2: probability 0.1465, Poisson 0.1465
   n = 3: probability 0.1954, Poisson 0.1954
   n = 4: probability 0.1954, Poisson 0.1954
   n = 5: probability 0.1563, Poisson 0.1563
   n = 6: probability 0.1042, Poisson 0.1042
   n = 7: probability 0.0595, Poisson 0.0595
   mean of 2000 shots 4.005

.. lang-only:: rust

   The Rust and Python simulators draw different seeded samples from the
   same photon-number distribution.

.. themed-figure:: ../../../tutorials/figures/storage_counts.svg
   :alt: The photon numbers the readout of the displaced mode finds, from 0 to 12: the probability of each outcome, which equals the Poisson distribution of mean 4 to within a millionth, and the fraction of 2000 shots that found each, scattered around it.
   :width: 100%

   The photon numbers the readout finds: the probability of each
   outcome, the Poisson distribution, and the shots.

.. _storage-mode-losing-photons:

Losing photons
--------------

``t1_us`` on a storage mode is the loss of one photon at a time. It keeps a
coherent state coherent: the amplitude falls as ``e^(-t / (2 T1))`` and the
photon number as ``e^(-t / T1)``. On a cat this loss is the phase flip,
since each lost photon changes the parity.

.. literalinclude:: ../../../../examples/cat/storage_mode_loss.py
   :language: python
   :start-after: # [start lossy mode]
   :end-before: # [end lossy mode]

.. rust-code:: tutorials/storage_mode.rs
   :region: loss_target

.. literalinclude:: ../../../../examples/cat/storage_mode_loss.py
   :language: python
   :start-after: # [start coherent state]
   :end-before: # [end coherent state]

.. rust-code:: tutorials/storage_mode.rs
   :region: coherent_state

.. literalinclude:: ../../../../examples/cat/storage_mode_loss.py
   :language: python
   :start-after: # [start idle]
   :end-before: # [end idle]

.. rust-code:: tutorials/storage_mode.rs
   :region: idle

.. code-block:: text
   :class: output

   t =    250 ns: <n> = 3.115203 (closed form 3.115203), <a> = 1.764994 (closed form 1.764994), purity 1.000000000
   t =    500 ns: <n> = 2.426123 (closed form 2.426123), <a> = 1.557602 (closed form 1.557602), purity 1.000000000
   t =   1000 ns: <n> = 1.471518 (closed form 1.471518), <a> = 1.213061 (closed form 1.213061), purity 1.000000000

.. themed-figure:: ../../../tutorials/figures/storage_loss.svg
   :alt: A coherent state of 4 photons on a storage mode with a T1 of 1 microsecond, idling from 0 to 2000 ns: the simulated mean photon number falls from 4.00 to 0.54 and the mean amplitude from 2.00 to 0.74, each point on its closed form, the photon number at the rate 1 / T1 and the amplitude at half of it; the purity stays at 1.000000.
   :width: 100%

   The mean photon number and amplitude of the coherent state as it
   idles, with their closed forms.

What to notice: the amplitude falls half as fast as the photon number,
and the state stays pure all the way: loss shrinks a coherent state
towards the vacuum without blurring it.

Step through the waits to watch it go:

.. step-figure:: ../../../tutorials/figures/loss_wigner.svg
   :steps: 6
   :alt: After 2000 ns of idling on the storage mode with a T1 of 1 microsecond. The Wigner function is the same round peak, as high and as wide, moved to <a> = 0.74; the start's is dotted, at 2.00, and circles mark the earlier steps. Beside it, the photon numbers, a Poisson distribution of mean 0.54, with the start's marked. Purity 1.000000.

   The Wigner function and the photon numbers of the coherent state after
   each wait of ``idle_mode``, from the same simulation. The peak sits at
   ``<a>`` and keeps its height and width; the photon numbers stay a
   Poisson distribution whose mean falls with it.

The dispersive shift
--------------------

An ancilla reads a storage mode through the *dispersive shift*: coupled by
exchange to a detuned transmon, the mode's frequency moves with the
transmon's level, by chi between ``|0>`` and ``|1>``: the whole shift,
``chi = E11 - E10 - E01 + E00``, the number a ``residual_zz`` entry takes
as its ``rate_hz`` (part of the literature calls half of it chi). The
example first works chi out from the exact energies and from the
perturbative formula:

.. literalinclude:: ../../../../examples/cat/dispersive_shift.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. rust-code:: tutorials/storage_mode.rs
   :region: exchange_system

.. literalinclude:: ../../../../examples/cat/dispersive_shift.py
   :language: python
   :start-after: # [start exact chi]
   :end-before: # [end exact chi]

.. rust-code:: tutorials/storage_mode.rs
   :region: exact_chi

.. code-block:: text
   :class: output

   chi, exact energies: -2.5074 MHz
   chi, formula:        -2.5600 MHz

.. themed-figure:: ../../../tutorials/figures/dispersive_shift.svg
   :alt: The storage mode's frequency with its transmon ancilla in |0> and in |1>. Through their 80 MHz coupling, the ancilla in |1> moves the mode by chi, -2.5074 MHz from the exact energies; the perturbative formula puts it at -2.5600 MHz.
   :width: 80%

   The mode's frequency with the transmon in each level.

and then measures it in simulation, with a Ramsey of the mode for each
level of the transmon:

.. literalinclude:: ../../../../examples/cat/dispersive_shift.py
   :language: python
   :start-after: # [start ramsey]
   :end-before: # [end ramsey]

.. rust-code:: tutorials/storage_mode.rs
   :region: ramsey

.. code-block:: text
   :class: output

   chi, simulated Ramsey: -2.5078 MHz

.. themed-figure:: ../../../tutorials/figures/dispersive_ramsey.svg
   :alt: The phase the storage mode's coherence gains with its ancilla in |1> rather than |0>, against the idle time from 0 to 1000 ns, simulated, beside the line of slope chi from the exact energies. The points sit on the line, never more than 0.020 radians off; at 1000 ns the phase is -15.73 radians.
   :width: 100%

   The phase the mode gains with the transmon in ``|1>``, against the
   idle time, from the example's ``idle`` kernel at other waits.

.. _storage-mode-parity:

The parity, read through the ancilla
------------------------------------

A cat qubit's ``X`` is the photon-number parity of its storage. A
``residual_zz`` entry of rate chi gives the ancilla a shift of chi per
photon: a quarter turn, a wait of ``1 / (2 chi)`` and a quarter turn leave the
ancilla in ``|1>`` for an even photon number and in ``|0>`` for an odd
one.

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. rust-code:: tutorials/storage_mode.rs
   :region: parity_system

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start parity]
   :end-before: # [end parity]

.. rust-code:: tutorials/storage_mode.rs
   :region: parity_kernel

With no stabilization built yet, the cats are given as initial states:

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start three states]
   :end-before: # [end three states]

.. rust-code:: tutorials/storage_mode.rs
   :region: parity_states

.. code-block:: text
   :class: output

   even cat : P(ancilla reads 1) = 0.9977
   odd cat  : P(ancilla reads 1) = 0.0021
   coherent : P(ancilla reads 1) = 0.5054

Inside the measurement, each photon number of the coherent state turns the
ancilla at its own rate:

.. step-figure:: ../../../tutorials/figures/parity_turns.svg
   :steps: 9
   :alt: After the second quarter turn, 520 ns into the parity measurement of the coherent state of amplitude 1.5. Seen from above the pole, the ancilla's Bloch vectors, one for each photon number from 0 to 5, each point at a pole; even numbers solid, odd ones dashed. Its population of level 1, given each photon number, is 1.00, 0.00, 1.00, 0.00, 1.00 and 0.01.

   The ancilla's Bloch vector for each photon number of the coherent
   state, from 0 to 5, through ``parity``, from ``pulse.simulate(...,
   t_end=...)``, with its population of level 1. The first quarter turn
   tips each one towards -y. In the wait, n photons turn it clockwise at
   n times chi, so at the end of the wait the even numbers point along -y
   and the odd ones along +y, and the second quarter turn sends them to
   ``|1>`` and ``|0>``.

.. themed-figure:: ../../../tutorials/figures/cat_photons.svg
   :alt: The photon numbers of the three states given to the parity measurement, even numbers as solid bars and odd numbers hatched, with how often the ancilla reads 1 on each: the even cat, 0.998; the odd cat, 0.002; the coherent, 0.505. The even cat holds only even numbers, the odd cat only odd ones, and the coherent state both, in near equal parts.
   :width: 100%

   The photon numbers of the three states, and how often the ancilla
   reads 1 on each.

.. themed-figure:: ../../../tutorials/figures/cat_wigner.svg
   :alt: The Wigner functions of the even and odd cats of amplitude 1.5 given as initial states, over the plane of the complex amplitude alpha: each has two round peaks, at alpha = 1.5 and -1.5, and between them fringes that swing negative, dashed contours where they do. At the origin the even cat's is 0.64 and the odd cat's -0.64: the sign of the parity.
   :width: 100%

   The Wigner functions of the two cats given as initial states.

What to notice: the two cats differ only in the sign of their fringes,
and that sign is their parity: the even cat's Wigner function is
positive at the origin, the odd cat's negative. The parity readout
measures exactly that.

.. _storage-mode-phase-change:

``X`` as a phase change
-----------------------

A cat qubit's other single-qubit operation is free: a phase change of the
storage tone by pi, after which every pulse sees ``|beta>`` as
``|-beta>``. The same pulse that pushed the mode out then brings it back:

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start phase change]
   :end-before: # [end phase change]

.. rust-code:: tutorials/storage_mode.rs
   :region: phase_change

.. code-block:: text
   :class: output

   tone turned by 0.0000 rad: mean photon number 9.000000
   tone turned by 3.1416 rad: mean photon number 0.000000

.. themed-figure:: ../../../tutorials/figures/phase_change.svg
   :alt: The mean photon number of the storage mode after two equal pushes with the tone turned by an angle between them, from 0 to 2 pi: 9.00 photons with no turn, 0.00 with a turn of pi, when the second push undoes the first, and every simulated point on the closed form (2 beta cos(theta / 2)) squared.
   :width: 100%

   The photons left after the two pushes, for each turn of the tone
   between them, with the closed form.

Pick a turn to follow ``<a>`` through the two pushes:

.. choose-figure:: ../../../tutorials/figures/phase_path.svg
   :label: Turn
   :choices: turn 0; turn π/2; turn π; turn 3π/2
   :key: 3
   :alt: The storage mode's mean amplitude <a> in its phase plane through there_and_back, with the tone turned by pi between the two pushes. The first push takes it in a straight line from 0 to 0.00-1.50i; the second takes it as far along a line turned clockwise by 180 degrees, straight back, to <a> = 0.00+0.00i. Beside it, the mean photon number over the 40 ns: 2.25 after the first push and 0.00 at the end. The other turns are dotted.

   The mode's mean amplitude ``<a>`` through ``there_and_back`` for each
   turn, from ``pulse.simulate(..., t_end=...)``, and its mean photon
   number in time. After ``shift_phase`` by the turn, the same push goes
   as far again along a line turned clockwise by that angle: a turn of π
   takes the mode straight back to the vacuum.

Where to go next
----------------

- :doc:`../target`: the whole target, its stabilization,
  gates and errors, and the parts that are planned.
- The use-case tutorials with a tab for cat qubits, each opened on that
  tab: `Your First Pulse Program
  <../../../tutorials/first_pulse_program.html?target=cat-qubits>`__,
  `Several Qubits <../../../tutorials/several_qubits.html?target=cat-qubits>`__
  and `Measure and React
  <../../../tutorials/measure_and_react.html?target=cat-qubits>`__.
- The four examples this tutorial shows, each a script that checks itself:
  :example:`cat/storage_mode_displacement.py`,
  :example:`cat/storage_mode_loss.py`, :example:`cat/dispersive_shift.py`
  and :example:`cat/photon_number_parity.py`.
- :doc:`../../../simulation/index`: what the simulator models, and
  ``tests/physics/test_oscillator.py``, the closed forms it is checked
  against.
