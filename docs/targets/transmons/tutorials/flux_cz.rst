..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Flux CZ in the Calibration Database
=====================================

On a chip of flux-tunable transmons, a CZ is not a microwave pulse. Each
transmon has a flux line, a current that threads its SQUID and moves its
frequency. A CZ moves two coupled qubits for a short time to where two of
their states have the same energy, lets those states swap and
come back, and moves the qubits home. This tutorial writes that gate for one
pair of ``transmon_surface17`` as one definition of the device's calibration
database, calls it by name from a shot, sets its phase corrections, and
reads its error as a CZ from the simulator.

What you'll learn:

- what a flux CZ does on the chip, and which lines it uses;
- how one definition drives the coupling line of each qudit, with every
  number of the gate a named value;
- how a shot calls the gate by name, and what the simulator says of it;
- how the phase corrections are set, and how the simulation's
  ``gate_error`` gives the gate's error;
- how ``rebind`` gives the gate new numbers, and new lengths.

All the code on this page is also one Python script,
:download:`flux_cz.py <../../../tutorials/scripts/flux_cz.py>`; it is the
example :example:`transmon/transmon_surface17_flux_cz.py`.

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

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start constants]
   :end-before: # [end constants]

The pair's values are named after it, ``X2__D4.cz.<name>``, as the
calibration values of other devices are named after their gates' loci.

The gate as one definition
--------------------------

The gate is Pulse MLIR, one function ``@cz`` of the two qudits and of the
gate's numbers. It gets the drive line and the coupling line of each qudit,
and states the start and length of each operation:

- on the data qubit's coupling line, a ramp up to ``%amplitude``, a plateau
  there, two transition sections at ``%transition`` and its negative, a
  plateau at ``-%amplitude`` and a ramp back to 0, between two buffers;
- on the auxiliary's coupling line, a ramp up to ``%park``, ``%park`` and
  then ``-%park`` for the two halves, and a ramp back;
- both drive lines held for the whole gate, so that no other pulse drives
  the qubits while their frequencies move;
- after the gate, a turn of each drive tone, ``%phase_aux`` and
  ``%phase_data``: the single-qubit phases the gate leaves, corrected in the
  pulses that follow.

A ramp is ``pulse.tanh_ramp`` over ``%ramp`` cycles, eight of its sigmas,
and the ramp down is the ramp up less its top (``pulse.sub``). The ramp down
starts at the top, so the second plateau is one cycle shorter than the
first, and the samples of each pulse add up to zero.

The lengths are ``i64`` values: ``%plateau``, ``%step`` (a transition
section), ``%ramp`` and ``%buffer``, summed in the definition for the waits
that span them. The definition is written at plateaus of 51 cycles of the
program clock, transition sections of 2, ramps of 32 and buffers of 8, and
a load times it for the lengths a call passes.
``transmon_surface17_flux_cz()`` gives its text; a quantum system has it
only when it is given it, so a system without it reads and checks nothing
more:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start cz definition]
   :end-before: # [end cz definition]

.. code-block:: text
   :class: output

   module attributes {pulse.coupling_lines} {
     func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
         %phase_data: f64, %plateau: i64, %step: i64, %ramp: i64, %buffer: i64,
         %aux: !pulse.qudit, %data: !pulse.qudit)
             attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
       %zero = arith.constant 0.0 : f64
       %sigmas = arith.constant 8.0 : f64
       %one = arith.constant 1 : i64
       %second = arith.subi %plateau, %one : i64
       %held = arith.addi %plateau, %step : i64
       %held_second = arith.addi %second, %step : i64
       %half_ramped = arith.addi %held, %ramp : i64
       %half = arith.addi %half_ramped, %buffer : i64
       %twice = arith.addi %half, %half : i64
       %whole = arith.subi %twice, %one : i64
       %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
       %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
       %ramp_f = arith.sitofp %ramp : i64 to f64
       %sigma = arith.divf %ramp_f, %sigmas : f64
       %da, %ta = pulse.get_drive_line %aux
           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %dd, %td = pulse.get_drive_line %data
           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
       %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
       %minus_amplitude = arith.negf %amplitude : f64
       %minus_transition = arith.negf %transition : f64
       %minus_park = arith.negf %park : f64
       %rise = pulse.tanh_ramp %ramp, %amplitude, %sigma : i64, f64, f64 -> !pulse.waveform
       %top = pulse.square %ramp, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
       %fall = pulse.sub %rise, %top : !pulse.waveform
       %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
       %mid_up = pulse.square %step, %transition, %zero : i64, f64, f64 -> !pulse.waveform
       %mid_down = pulse.square %step, %minus_transition, %zero
           : i64, f64, f64 -> !pulse.waveform
       %down = pulse.square %second, %minus_amplitude, %zero
           : i64, f64, f64 -> !pulse.waveform
       %park_rise = pulse.tanh_ramp %ramp, %park, %sigma : i64, f64, f64 -> !pulse.waveform
       %park_top = pulse.square %ramp, %park, %zero : i64, f64, f64 -> !pulse.waveform
       %park_fall = pulse.sub %park_rise, %park_top : !pulse.waveform
       %park_up = pulse.square %held, %park, %zero : i64, f64, f64 -> !pulse.waveform
       %park_down = pulse.square %held_second, %minus_park, %zero : i64, f64, f64 -> !pulse.waveform
       %fd1 = pulse.wait %fd, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fd2 = pulse.drive_baseband %fd1, %rise
           <{duration_cycles = 32 : i64, start_cycles = 8 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd3 = pulse.drive_baseband %fd2, %up
           <{duration_cycles = 51 : i64, start_cycles = 40 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd4 = pulse.drive_baseband %fd3, %mid_up
           <{duration_cycles = 2 : i64, start_cycles = 91 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd5 = pulse.drive_baseband %fd4, %mid_down
           <{duration_cycles = 2 : i64, start_cycles = 93 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd6 = pulse.drive_baseband %fd5, %down
           <{duration_cycles = 50 : i64, start_cycles = 95 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd7 = pulse.drive_baseband %fd6, %fall
           <{duration_cycles = 32 : i64, start_cycles = 145 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd8 = pulse.wait %fd7, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 177 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fa1 = pulse.wait %fa, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fa2 = pulse.drive_baseband %fa1, %park_rise
           <{duration_cycles = 32 : i64, start_cycles = 8 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fa3 = pulse.drive_baseband %fa2, %park_up
           <{duration_cycles = 53 : i64, start_cycles = 40 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fa4 = pulse.drive_baseband %fa3, %park_down
           <{duration_cycles = 52 : i64, start_cycles = 93 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fa5 = pulse.drive_baseband %fa4, %park_fall
           <{duration_cycles = 32 : i64, start_cycles = 145 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fa6 = pulse.wait %fa5, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 177 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %da1 = pulse.wait %da, %whole_time
           <{duration_cycles = 185 : i64, start_cycles = 0 : i64}>
           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
       %dd1 = pulse.wait %dd, %whole_time
           <{duration_cycles = 185 : i64, start_cycles = 0 : i64}>
           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
       %ta1 = pulse.shift_phase %ta, %phase_aux
           <{duration_cycles = 0 : i64, start_cycles = 185 : i64}>
           : !pulse.tone, f64 -> !pulse.tone
       %td1 = pulse.shift_phase %td, %phase_data
           <{duration_cycles = 0 : i64, start_cycles = 185 : i64}>
           : !pulse.tone, f64 -> !pulse.tone
       return
     }
   }

The quantum system keeps it under its name, and a system file keeps it in
its ``"calibrations"`` block (:doc:`../../../user_guide/calibrations`):

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. code-block:: text
   :class: output

   X2 idles at 5.885 GHz
   D4 idles at 3.878 GHz
   X2-D4: interaction at 5.276 GHz
   program clock 2.0 GHz; gates kept: ['cz']

The interaction frequency is the pair's, from the chip's calibrated CZ. The
two flux amplitudes follow from the qudits' tunings: the data qubit's puts
its 0-1 transition at the interaction frequency, and the auxiliary's puts
its 1-2 transition there, less a small offset that a calibration of the
gate picked (below):

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start amplitudes]
   :end-before: # [end amplitudes]

.. code-block:: text
   :class: output

   data -0.3015 flux quanta, auxiliary +0.2003 flux quanta
   auxiliary 1-2 transition at 5.2749 GHz

A shot that calls the gate by name
----------------------------------

The shot holds no pulse of its own. It fetches the lines of its two qudits
and calls ``@cz``, which it does not define, so ``pulse.load`` runs the
system's definition there. The shot names each of the gate's numbers after
the pair in ``pulse.param_names``, and ``values=`` gives them:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start shot]
   :end-before: # [end shot]

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start values]
   :end-before: # [end values]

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

.. code-block:: text
   :class: output

   conditional phase 179.9 degrees, leakage 8.7e-04, |01> to |10> 1.2e-05
   phase gathered alone: data 116.4 degrees, auxiliary -20.2 degrees

The qubits relax as they do on the chip, towards a small thermal
population, so most of that leakage is thermal excitation into the second
level; the pulses alone leak 3.9e-5.

The phase corrections and the gate's error
------------------------------------------

The phases each qubit gathers alone are what ``%phase_data`` and
``%phase_aux`` correct: each drive tone turns by **minus** the phase its
qubit gathered, so that the gates that follow drive in the qubit's new
phase. On the chip they are measured with a Ramsey sequence on each qubit
around the CZ. The simulation of the whole gate then gives its error
against a CZ, ``gate_error``: one less the average gate fidelity, leakage
counted, which it reads from the gate simulated again from 81 states (its
``leakage`` and ``pauli_error`` read the same simulations):

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start corrections]
   :end-before: # [end corrections]

.. code-block:: text
   :class: output

   CZ error 5.8e-03, fidelity 0.9942, leakage 2.6e-04
   largest Pauli errors: IZ 2.7e-03, ZX 5.5e-04, ZY 5.5e-04, IX 5.5e-04

Most of that error is the qubits' decay and dephasing over the gate's
length (:doc:`../transmon_surface17` lists each qubit's T1 and T2*). Run on
the same pair with T1 and T2 made very long, the same pulses leave the
error of the pulses themselves:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start without decay]
   :end-before: # [end without decay]

.. code-block:: text
   :class: output

   without decay: CZ error 4.8e-05, fidelity 0.99995

So the pulses make a CZ to better than 1e-3, and the qubits' coherence
over the gate sets the rest of its error.

Sweeping the named values
-------------------------

Each number of the gate is a value of the loaded program, so ``rebind``
gives a program with another one, without loading or scheduling it again.
The transition amplitude moves the conditional phase and leaves the
leakage small:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sweep transition]
   :end-before: # [end sweep transition]

.. code-block:: text
   :class: output

   transition 0.97 x amplitude:  160.1 degrees, leakage 9.3e-04
   transition 0.99 x amplitude:  179.9 degrees, leakage 8.7e-04
   transition 1.01 x amplitude:  199.4 degrees, leakage 8.5e-04

The auxiliary's park sets how close ``|11>`` and ``|20>`` come. A few MHz
off, the conditional phase moves, and the swap no longer closes:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sweep park]
   :end-before: # [end sweep park]

.. code-block:: text
   :class: output

   1-2 transition -3.000 MHz off:  200.8 degrees, leakage 1.9e-03
   1-2 transition -1.125 MHz off:  179.9 degrees, leakage 8.7e-04
   1-2 transition +1.000 MHz off:  156.4 degrees, leakage 1.3e-03

These two sweeps are the two knobs a calibration of the chip's CZ turns.

A new length
------------

A value that sets a length is put into the program when it is loaded.
``rebind`` of a plateau's length loads the shot again with it and
schedules it, and the gate gets longer by twice the change, one for each
plateau. A new amplitude keeps every operation where it was:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start rebind length]
   :end-before: # [end rebind length]

.. code-block:: text
   :class: output

   gate length: 92.5 ns, then 94.5 ns

The ramps are a length too. Ramps of one cycle, with the plateaus as much
longer, make a pulse of the same length that jumps, and the qubits swap:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sudden]
   :end-before: # [end sudden]

.. code-block:: text
   :class: output

   ramps of one cycle: |01> to |10> 2.4e-03

On a chip with tunable couplers
-------------------------------

On chips whose pairs are joined by a tunable coupler, the CZ is a flux
pulse on the coupler instead: a line that reaches the pair, not one qudit.
The same gate name maps to that device's definition, which gets the pair's
coupling line, ``pulse.get_coupling_line %a, %b``, and drives it at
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
  per cycle, so the change from ``%park`` to ``-%park`` at the middle of
  the gate is a one-sample jump that moves no frequency here; on hardware
  the filtered line passes it through the auxiliary's sweet spot.
- **The calibrated ``FluxCZ`` of the system is unchanged.** It still holds
  the chip's slot and sends no pulse; this gate is the definition the shot
  calls.
