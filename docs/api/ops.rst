..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Pulse Operations API
====================

.. meta::
   :description: API reference for pulse operations: line access, scheduling, phase and frequency changes of a tone, and waveform constructors such as Gaussian and DRAG.

These are the operations a kernel calls: channel access, scheduling,
phase and frequency changes, and waveform constructors and arithmetic.
They are used as bare names inside a ``@pulse.kernel`` function, without
importing them. See :doc:`../user_guide/operations` for what each
operation does.

Channel Access
--------------

.. autofunction:: cudaq_pulse.ops.get_drive_line

.. autofunction:: cudaq_pulse.ops.get_readout_line

.. autofunction:: cudaq_pulse.ops.get_coupling_line

.. autofunction:: cudaq_pulse.ops.get_move_line

Scheduling
----------

.. autofunction:: cudaq_pulse.ops.drive

.. autofunction:: cudaq_pulse.ops.readout

.. autofunction:: cudaq_pulse.ops.probe

.. autofunction:: cudaq_pulse.ops.acquire

.. autofunction:: cudaq_pulse.ops.wait

.. autofunction:: cudaq_pulse.ops.sync

.. autofunction:: cudaq_pulse.ops.move

Calibration Definitions
-----------------------

.. autofunction:: cudaq_pulse.ops.call

Phase and Frequency
-------------------

.. autofunction:: cudaq_pulse.ops.shift_phase

.. autofunction:: cudaq_pulse.ops.set_phase

.. autofunction:: cudaq_pulse.ops.shift_frequency

.. autofunction:: cudaq_pulse.ops.set_frequency

Waveform Constructors
---------------------

.. themed-figure:: figures/waveform_spectra.svg
   :alt: Four waveforms, square(40, 0.3), gaussian_square(40, 0.3, 4, 20), gaussian(40, 0.3, 10) and cosine(40, 0.3), each 20 ns long with amplitude 0.3, above the spectrum of their samples from -60 to 0 dB within 500 MHz of the tone. A shaded band marks where 99% of each spectrum's energy up to half the clock lies: square ±427 MHz, gaussian_square ±105 MHz, gaussian ±59 MHz, cosine ±70 MHz. Outside its band the gaussian's spectrum still peaks at -41 dB between 400 and 500 MHz, and the cosine's is below -60 dB from 332 MHz on.
   :width: 100%

   ``square(40, 0.3)``, ``gaussian_square(40, 0.3, 4, 20)``,
   ``gaussian(40, 0.3, 10)`` and ``cosine(40, 0.3)`` as ``sample_waveform``
   samples them at a 2 GHz clock, and the spectrum of those samples
   relative to its peak. The shaded band holds 99% of the spectrum's energy
   up to half the clock. It says where the energy is, not how high the
   spectrum stays outside it: this gaussian has the narrowest band, but,
   cut off at its ends, it keeps a skirt that the cosine does not.

.. autofunction:: cudaq_pulse.ops.gaussian

.. autofunction:: cudaq_pulse.ops.square

.. autofunction:: cudaq_pulse.ops.drag

.. autofunction:: cudaq_pulse.ops.cosine

.. autofunction:: cudaq_pulse.ops.tanh_ramp

.. autofunction:: cudaq_pulse.ops.gaussian_square

.. autofunction:: cudaq_pulse.ops.custom

.. autofunction:: cudaq_pulse.ops.custom_samples

Waveform Arithmetic
-------------------

.. autofunction:: cudaq_pulse.ops.wf_add

.. autofunction:: cudaq_pulse.ops.wf_sub

.. autofunction:: cudaq_pulse.ops.wf_mul

.. autofunction:: cudaq_pulse.ops.wf_scale

.. autofunction:: cudaq_pulse.ops.wf_neg

.. autofunction:: cudaq_pulse.ops.derivative
