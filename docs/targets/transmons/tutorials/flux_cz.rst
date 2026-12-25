..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Flux CZ in the Calibration Database
=====================================

.. meta::
   :description: Calibrate a flux-tuned CZ gate on transmons: one calibration-database definition with coupling-line pulses, its phase corrections, and its leakage.

On a chip of flux-tunable transmons, a CZ is not a microwave pulse. Each
transmon has a flux line, a current that threads its SQUID and moves its
frequency. A CZ moves two coupled qubits for a short time to where two of
their states have the same energy, lets those states swap and
come back, and moves the qubits home. This tutorial writes that gate for one
pair of ``transmon_surface17`` as a kernel, keeps it as one definition of
the device's calibration database, calls it from a shot, checks it against
the library's own CZ, sets its phase corrections, and reads its error as a
CZ from the simulator.

What you'll learn:

- what a flux CZ does on the chip, and which lines it uses;
- how one kernel kept as a definition drives the coupling line of each
  qudit, with every number of the gate a named value and its lengths
  ``int`` values;
- how a shot calls the gate by a name of its own, and what the simulator
  says of it;
- how the phase corrections are set, and how the simulation's
  ``gate_error`` gives the gate's error;
- how ``rebind`` gives the gate new numbers, and new lengths.

The Python code on this page is also available as one script,
:download:`flux_cz.py <../../../tutorials/scripts/flux_cz.py>`; it is the
example :example:`transmon/transmon_surface17_flux_cz.py`.

.. lang-only:: rust

   Rust loads the exported compile targets with the authored and shipped
   definitions. The simulator uses a table of calibrated flux amplitudes,
   frequencies and anharmonicities for X2 and D4. The Rust example shares
   the table and the measurement helpers with this tutorial. The helpers pass
   the sampled tuning to ``Scheduled::propagate_cpu``.

The gate on the chip
--------------------

The pair is X2 and D4 of :doc:`../transmon_surface17`. The auxiliary X2
idles above the data qubit D4, each at a sweet spot of its SQUID, where its
frequency does not change to first order in flux. The chip's CZ, as Krinner
et al. (Nature 605, 669 (2022)) run it:

- **The data qubit is pulsed up** to the pair's interaction frequency.
- **The auxiliary is parked** lower, so that its 1-2 transition
  is at that same frequency. Then ``|11>`` and ``|20>`` (the auxiliary doubly
  excited) have the same energy, and the coupling swaps them.
- **After a full swap and back**, ``|11>`` has gathered a sign that no other
  state has: the conditional phase of a CZ, 180 degrees. If the swap is not
  complete, some of ``|11>`` is left in ``|20>``: leakage.

The data qubit's pulse is *net-zero* (Negirneac et al., PRL 126, 220502
(2021)): two plateaus of opposite flux, joined by two short transition
sections. A transmon's frequency is even in flux about its sweet spot, so
both plateaus put the qubit at the same frequency, and the change of sign
between them moves nothing. The pulse integrates to zero, so the slow
distortions of a flux line (a bias tee, long cable tails) do not build up
from gate to gate. The amplitude of the transition sections sets how the
two halves of the swap add up.

The pulse does not jump to its plateau. During the gate the two qubits'
0-1 transitions come close, and the coupling joins ``|01>`` and ``|10>``
there too: a pulse that jumps in one sample of the line leaves part of
``|01>`` in ``|10>``, an error that neither the conditional phase nor the
leakage shows. Each pulse here ramps up and down over 32 cycles of the
program clock, a tanh the coupling line samples once a cycle, slowly enough
that both qubits follow.

In the library a qudit's flux line is its coupling line,
``get_coupling_line(q)``: a line with no tone that drives a real waveform
at baseband, in flux quanta here. What a pulse on it does is the qudit's
``tuning``, here the SQUID circuit the shipped calibration fits for each
qudit (:doc:`../target`).

The pair and its interaction point
----------------------------------

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start imports]
   :end-before: # [end imports]

.. rust-code:: tutorials/flux_cz.rs
   :region: imports

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start constants]
   :end-before: # [end constants]

.. rust-code:: tutorials/flux_cz.rs
   :region: constants

The numbers a call of the gate gives are named after the pair,
``X2__D4.cz.<name>``, as the calibration values of other devices are named
after their gates' loci.

The gate as a kernel
--------------------

The gate is written as any program is, as a ``@pulse.kernel`` of the two
qudits (``Qudit`` parameters) and of the gate's numbers. It gets the drive
line and the coupling line of each qudit:

- on the data qubit's coupling line, a ramp up to ``amplitude``, a plateau
  there, two transition sections at ``transition`` and its negative, a
  plateau at ``-amplitude`` and a ramp back to 0, between two buffers;
- on the auxiliary's coupling line, a ramp up to ``park``, ``park`` and
  then ``-park`` for the two halves, and a ramp back;
- both drive lines held for the whole gate, so that no other pulse drives
  the qubits while their frequencies move;
- after the gate, a turn of each drive tone, ``phase_aux`` and
  ``phase_data``: the single-qubit phases the gate leaves, corrected in the
  pulses that follow.

A ramp is a ``tanh_ramp`` over ``ramp`` cycles, eight of its sigmas, and
the ramp down is the ramp up less its top (``wf_sub``). The ramp down
starts at the top, so the second plateau is one cycle shorter than the
first, and the samples of each pulse add up to zero.

The ``float`` parameters are the gate's values, in flux quanta and
radians. The lengths are ``int`` parameters: ``plateau``, ``step`` (a
transition section), ``ramp`` and ``buffer``, in cycles of the program
clock, summed in the kernel for the waits that span them. Each one's
default is the length the gate is written at: plateaus of 51 cycles,
transition sections of 2, ramps of 32 and buffers of 8. A call that leaves
a length out runs the gate at it, as a Python default; one that passes
other lengths runs the gate timed for them.

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start cz definition]
   :end-before: # [end cz definition]

.. rust-code:: tutorials/flux_cz.rs
   :region: definition

``replace(mlir_definitions=...)`` compiles the kernel on the quantum
system to the gate's definition, Pulse MLIR, which the system keeps under
the gate's name and a system file keeps in its ``"calibrations"`` block
(:doc:`../../../user_guide/calibrations`); a system without it reads and
checks nothing more:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. rust-code:: tutorials/flux_cz.rs
   :region: system

.. code-block:: text
   :class: output

   X2 idles at 5.885 GHz
   D4 idles at 3.878 GHz
   X2-D4: interaction at 5.276 GHz
   program clock 2.0 GHz; gates kept: ['cz']

.. rust-output::

   X2 idles at 5.885 GHz
   D4 idles at 3.878 GHz
   X2-D4: interaction at 5.276 GHz
   program clock 2.0 GHz; gates kept: ["cz"]

The interaction frequency is the pair's, from the chip's calibrated CZ. The
two flux amplitudes follow from the qudits' tunings: the data qubit's puts
its 0-1 transition at the interaction frequency, and the auxiliary's puts
its 1-2 transition there, less a small offset that a calibration of the
gate picked (below):

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start amplitudes]
   :end-before: # [end amplitudes]

.. rust-code:: tutorials/flux_cz.rs
   :region: amplitudes

.. code-block:: text
   :class: output

   data -0.3015 flux quanta, auxiliary +0.2003 flux quanta
   auxiliary 1-2 transition at 5.2749 GHz

A shot that calls the gate by name
----------------------------------

``system.gate("cz")`` gives the system's gate, which the program binds to
the name ``cz``. The shot is a kernel that holds no pulse of its own:
``cz(aux, data, ...)`` runs the system's definition on the two qudits, and
the call fetches the drive line and the coupling line of each and hands
them to the gate. The amplitudes and the phase corrections are the shot's ``float``
arguments, which keep their names; the lengths are numbers the call gives,
which it names after the pair, ``X2__D4.cz.plateau`` and the others. The
shot gives them, so that it also runs the library's text definition,
which states no defaults:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start shot]
   :end-before: # [end shot]

.. rust-code:: tutorials/flux_cz.rs
   :region: shot

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start values]
   :end-before: # [end values]

.. rust-code:: tutorials/flux_cz.rs
   :region: values

.. code-block:: text
   :class: output

   drive 8 32
   drive 40 51
   drive 91 2
   drive 93 2
   drive 95 50
   drive 145 32
   drive 8 32
   drive 40 53
   drive 93 52
   drive 145 32
   gate length: 92.5 ns

The first six drives are the data qubit's pulse, the last four the
auxiliary's. The transition amplitude is 0.99 of the plateau's, the
plateaus 51 cycles and the auxiliary's 1-2 transition 1.125 MHz below the
interaction frequency: the values a calibration of the simulated gate
picked. The sweeps below vary two of them.

The same gate as the library's
------------------------------

The library ships this gate written as Pulse MLIR text,
``transmon_surface17_flux_cz()``. The shot compiled on a system that keeps
that text under ``cz`` places the same pulses, at the lengths the gate is
written at and at others, and the simulator ends in the same state:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start same as shipped]
   :end-before: # [end same as shipped]

.. rust-code:: tutorials/flux_cz.rs
   :region: same_schedule

.. code-block:: text
   :class: output

   plateau 51: same schedule True, largest difference of the simulated states 0.0e+00
   plateau 53: same schedule True, largest difference of the simulated states 0.0e+00

.. rust-output::

   plateau 51: same schedule and density
   plateau 53: same schedule and density

What the simulator says
-----------------------

The simulation runs the two qudits with three levels each, so that ``|20>``
is there to leak to. The conditional phase is read from a start in
``|++>``, as the phase ``|11>`` gathers beyond what ``|01>`` and ``|10>``
gather alone; the leakage from a start in ``|11>``, as the population that
ends outside the four states of the qubits; and the swap from a start in
``|01>``, as the population that ends in ``|10>``:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start measure]
   :end-before: # [end measure]

.. rust-code:: tutorials/flux_cz.rs
   :region: measure

.. code-block:: text
   :class: output

   conditional phase 179.9 degrees, leakage 8.7e-04, |01> to |10> 1.2e-05
   phase gathered alone: data 116.4 degrees, auxiliary -20.2 degrees

.. rust-output::

   conditional phase 179.9 degrees, leakage 8.7e-4, |01> to |10> 1.2e-5
   phase gathered alone: data 116.4 degrees, auxiliary -20.2 degrees

The qubits relax as they do on the chip, towards a small thermal
population, so most of that leakage is thermal excitation into the second
level; the pulses alone leak 3.9e-5.

The phase corrections and the gate's error
------------------------------------------

The phases each qubit gathers alone are what ``phase_data`` and
``phase_aux`` correct: each drive tone turns by **minus** the phase its
qubit gathered, so that the gates that follow drive in the qubit's new
phase. On the chip they are measured with a Ramsey sequence on each qubit
around the CZ. The simulation of the whole gate then gives its error
against a CZ, ``gate_error``: one less the average gate fidelity, leakage
counted. Python simulates the gate from 81 states and uses those runs for
``gate_error``, ``leakage`` and ``pauli_error``.

.. lang-only:: rust

   The Rust example computes the computational map from 16 initial density
   matrices. Four are basis states. Two superpositions for each pair of
   basis states recover the real and imaginary coherences. The helper
   changes the output to each final drive tone's frame before calculating
   error, leakage and Pauli error shares.

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start corrections]
   :end-before: # [end corrections]

.. rust-code:: tutorials/flux_cz.rs
   :region: corrections

.. code-block:: text
   :class: output

   CZ error 5.8e-03, fidelity 0.9942, leakage 2.6e-04
   largest Pauli errors: IZ 2.7e-03, ZX 5.5e-04, ZY 5.5e-04, IX 5.5e-04

.. rust-output::

   CZ error 5.8e-3, fidelity 0.9942, leakage 2.6e-4
   largest Pauli errors: IZ 2.7e-3, ZX 5.5e-4, ZY 5.5e-4, IX 5.5e-4

Most of that error is the qubits' decay and dephasing over the gate's
length (:doc:`../transmon_surface17` lists each qubit's T1 and T2*). Run on
the same pair with T1 and T2 made very long, the same pulses leave the
error of the pulses themselves:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start without decay]
   :end-before: # [end without decay]

.. rust-code:: tutorials/flux_cz.rs
   :region: without_decay

.. code-block:: text
   :class: output

   without decay: CZ error 4.8e-05, fidelity 0.99995

.. rust-output::

   without decay: CZ error 4.8e-5, fidelity 0.99995

So the pulses make a CZ to better than 1e-3, and the qubits' coherence
over the gate sets the rest of its error.

Sweeping the named values
-------------------------

Each amplitude of the gate is a value of the program. Python's
``rebind`` substitutes an amplitude in the schedule. Rust lowers the
compiled shot with the new amplitude and checks the scheduled events.
The transition amplitude moves the conditional phase and leaves the
leakage small:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sweep transition]
   :end-before: # [end sweep transition]

.. rust-code:: tutorials/flux_cz.rs
   :region: sweep_transition

.. code-block:: text
   :class: output

   transition 0.97 x amplitude:  160.1 degrees, leakage 9.3e-04
   transition 0.99 x amplitude:  179.9 degrees, leakage 8.7e-04
   transition 1.01 x amplitude:  199.4 degrees, leakage 8.5e-04

.. rust-output::

   transition 0.97 x amplitude:  160.1 degrees, leakage 9.3e-4
   transition 0.99 x amplitude:  179.9 degrees, leakage 8.7e-4
   transition 1.01 x amplitude:  199.4 degrees, leakage 8.5e-4

The auxiliary's park sets how close ``|11>`` and ``|20>`` come. A few MHz
off, the conditional phase moves, and the swap no longer closes:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sweep park]
   :end-before: # [end sweep park]

.. rust-code:: tutorials/flux_cz.rs
   :region: sweep_park

.. code-block:: text
   :class: output

   1-2 transition -3.000 MHz off:  200.8 degrees, leakage 1.9e-03
   1-2 transition -1.125 MHz off:  179.9 degrees, leakage 8.7e-04
   1-2 transition +1.000 MHz off:  156.4 degrees, leakage 1.3e-03

.. rust-output::

   1-2 transition -3.000 MHz off:  200.8 degrees, leakage 1.9e-3
   1-2 transition -1.125 MHz off:  179.9 degrees, leakage 8.7e-4
   1-2 transition +1.000 MHz off:  156.4 degrees, leakage 1.3e-3

These two sweeps are the two knobs a calibration of the chip's CZ turns.

A new length
------------

A value that sets a length is put into the program when it is compiled.
Python takes the plateau's name in ``rebind`` and compiles and schedules the
shot again. Rust compiles the shot with the new plateau length. The gate
gets longer by twice the change, one for each plateau.

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start rebind length]
   :end-before: # [end rebind length]

.. rust-code:: tutorials/flux_cz.rs
   :region: new_length

.. code-block:: text
   :class: output

   gate length: 92.5 ns, then 94.5 ns

The ramps are a length too. Ramps of one cycle, with the plateaus as much
longer, make a pulse of the same length that jumps, and the qubits swap:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sudden]
   :end-before: # [end sudden]

.. rust-code:: tutorials/flux_cz.rs
   :region: sudden

.. code-block:: text
   :class: output

   ramps of one cycle: |01> to |10> 2.4e-03

.. rust-output::

   ramps of one cycle: |01> to |10> 2.4e-3

On a chip with tunable couplers
-------------------------------

On chips whose pairs are joined by a tunable coupler, the CZ is a flux
pulse on the coupler instead: a line that reaches the pair, not one qudit.
The same gate name maps to that device's definition, which gets the pair's
coupling line, ``get_coupling_line(a, b)``, and drives it at
baseband as above; a shot of that device hands the call the pair's line.
A coupling whose exchange such a line turns on states it with ``control=``
(:doc:`../../../user_guide/quantum_systems`).

What this gate does not model
-----------------------------

- **The flux line's distortions.** The simulator moves each qubit with the
  samples the line is given; on the chip a bias tee, filters and cable tails
  distort them, and a calibration predistorts the pulse.
- **The exchange at the interaction point.** The simulator keeps each
  coupling at its idle strength while the qudits move. The system's charge
  model (``exchange_hz`` of its calibration) gives a stronger exchange at
  the interaction point, so the chip's swap is faster and its plateaus
  shorter than these.
- **Flux noise.** Away from its sweet spot a qubit dephases faster; the
  simulator dephases it at its T2* wherever it is.
- **The auxiliary's change of sign.** The coupling line takes one sample
  per cycle, so the change from ``park`` to ``-park`` at the middle of
  the gate is a one-sample jump that moves no frequency here; on hardware
  the filtered line passes it through the auxiliary's sweet spot.
- **The calibrated ``FluxCZ`` of the system is unchanged.** It still holds
  the chip's slot and sends no pulse; this gate is the definition the shot
  calls.
