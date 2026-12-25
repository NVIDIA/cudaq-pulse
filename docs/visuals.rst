..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Visuals
=======

.. meta::
   :description: Every animated and interactive figure in the CUDA-Q Pulse docs: pulse schedules, waveforms, feedback rounds and decoders, each linked to its section.

Every animated and interactive figure in these docs. Each card leads to the
section the figure is in. An animated figure moves once by itself when it
comes into view, and its buttons pause it or go through it again; a reader
who asks for reduced motion sees it still. The animated figures are grouped
by the part of the docs they are in. An interactive figure changes only when
you pick an option or move a slider, and those are under
`Interactive figures`_.

.. contents:: On this page
   :local:
   :depth: 1

Transmon tutorials
------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: A text backend, event by event
      :link: kernel-to-controller-register
      :link-type: ref
      :link-alt: A text backend, event by event

      .. themed-thumbnail:: tutorials/figures/text_backend-step05.svg

      ``TextBackend.emit`` on an exported program: the format first, then
      each event and the check it meets.

   .. grid-item-card:: An echo refocuses any detuning
      :link: coherence-any-detuning
      :link-type: ref
      :link-alt: An echo refocuses any detuning

      .. themed-thumbnail:: tutorials/figures/echo_refocus-step10.svg

      Five Bloch vectors, one per detuning, through a spin echo, seen from
      above the pole.

   .. grid-item-card:: One readout moves the estimate
      :link: adaptive-calibration-estimator
      :link-type: ref
      :link-alt: One readout moves the estimate

      .. themed-thumbnail:: tutorials/figures/t1_belief.svg

      The prior over T1, and where one readout after a 50 µs wait moves it.

   .. grid-item-card:: The T1 estimate, shot by shot
      :link: adaptive-calibration-few-shots
      :link-type: ref
      :link-alt: The T1 estimate, shot by shot

      .. themed-thumbnail:: tutorials/figures/adaptive_steps-step04.svg

      The estimator's distribution over T1 along the likeliest branch, with
      each shot's wait.

   .. grid-item-card:: One pulse picks the tomography axis
      :link: t-state-tomography
      :link-type: ref
      :link-alt: One pulse picks the tomography axis

      .. themed-thumbnail:: tutorials/figures/tomography_axes.svg

      The three schedules of ``t_tomography``, one axis at a time.

   .. grid-item-card:: A heralded repeat-until-success loop
      :link: t-state-repeat-until-success
      :link-type: ref
      :link-alt: A heralded repeat-until-success loop

      .. themed-thumbnail:: tutorials/figures/herald_loop.svg

      ``heralded_t`` with at most two attempts, for each way a shot can go.

   .. grid-item-card:: What post-selection keeps
      :link: t-state-keep-successes
      :link-type: ref
      :link-alt: What post-selection keeps

      .. themed-thumbnail:: tutorials/figures/herald_branches.svg

      The branches of one attempt, measured on Z, one readout at a time.

   .. grid-item-card:: A CNOT from a cross-resonance pulse
      :link: t-state-cnot
      :link-type: ref
      :link-alt: A CNOT from a cross-resonance pulse

      .. themed-thumbnail:: tutorials/figures/cnot_turns-step06.svg

      The target's Bloch vector through ``cnot_check``, with the control in
      0 and in 1.

   .. grid-item-card:: One program, lowered for the GPU
      :link: gpu-simulation-what-runs
      :link-type: ref
      :link-alt: One program, lowered for the GPU

      .. themed-thumbnail:: tutorials/figures/lowering.svg

      ``evolve_pair`` at each level of ``mlir()``, one stage at a time.

Cat qubit tutorials
-------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Losing photons
      :link: storage-mode-losing-photons
      :link-type: ref
      :link-alt: Losing photons

      .. themed-thumbnail:: tutorials/figures/loss_wigner-step06.svg

      The Wigner function and photon numbers of a coherent state after each
      wait of ``idle_mode``.

   .. grid-item-card:: Parity, read through the ancilla
      :link: storage-mode-parity
      :link-type: ref
      :link-alt: Parity, read through the ancilla

      .. themed-thumbnail:: tutorials/figures/parity_turns-step09.svg

      The ancilla's Bloch vector through ``parity``, for each photon number
      from 0 to 5.

Control electronics tutorials
-----------------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: A reset, lowered to instructions
      :link: control-electronics-lower
      :link-type: ref
      :link-alt: A reset, lowered to instructions

      .. themed-thumbnail:: tutorials/figures/reset_listing-step07.svg

      ``listing`` on its channels, each instruction where its channel
      reaches it.

   .. grid-item-card:: A lowering, unit by unit
      :link: isa-lowering-together
      :link-type: ref
      :link-alt: A lowering, unit by unit

      .. themed-thumbnail:: tutorials/figures/lowering_units-step04.svg

      Each unit of the Ramsey program through the toy instruction set's
      ``lower``.

   .. grid-item-card:: A branch on another controller's readout
      :link: isa-limits-default-wait
      :link-type: ref
      :link-alt: A branch on another controller's readout

      .. themed-thumbnail:: tutorials/figures/isa_feedback.svg

      Two controllers' listings in time, once for each outcome of the
      readout.

   .. grid-item-card:: Instruction memory, with and without a loop
      :link: isa-limits-loops
      :link-type: ref
      :link-alt: Instruction memory, with and without a loop

      .. themed-thumbnail:: tutorials/figures/controller_memory-train.svg

      A train of 1,000 pulses against a controller's instruction memory,
      exported with and without a loop.

   .. grid-item-card:: A decoder between two controllers
      :link: isa-limits-decoder-across
      :link-type: ref
      :link-alt: A decoder between two controllers

      .. themed-thumbnail:: tutorials/figures/correct_across.svg

      A round across two controllers, once with the decoder's answer in
      time and once late.

   .. grid-item-card:: Waveform memory and tone frequencies
      :link: isa-limits-new-shapes
      :link-type: ref
      :link-alt: Waveform memory and tone frequencies

      .. themed-thumbnail:: tutorials/figures/controller_memory-rabi.svg

      A Rabi sweep, 30 pulse widths and 3 frequencies on one line against
      a channel's waveform memory and oscillators.

Calibration database tutorials
------------------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: From a gate's kernel to the program
      :link: calibration-database-shot
      :link-type: ref
      :link-alt: From a gate's kernel to the program

      .. themed-thumbnail:: tutorials/figures/calibration_path-step04.svg

      An X gate written as a kernel, the definition the system file keeps,
      the shot's call of it, and where ``pulse.compile`` places the call.

Architecture
------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: The dialects in the pipeline
      :link: dialects-in-the-pipeline
      :link-type: ref
      :link-alt: The dialects in the pipeline

      .. themed-thumbnail:: architecture/figures/dialect_flow-step06.svg

      Each form a program takes, named by its MLIR dialect, and the pass
      that leads to the next, one stage at a time.

Interactive figures
-------------------

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: A wait of run-time length
      :link: control-electronics-runtime-wait
      :link-type: ref
      :link-alt: A wait of run-time length

      .. themed-thumbnail:: tutorials/figures/runtime_wait-choice01.svg

      ``wait_listing`` in clock cycles, for the outcome you pick of
      ``m0``.

   .. grid-item-card:: Control systems, side by side
      :link: control-systems-tutorial-side-by-side
      :link-type: ref
      :link-alt: Control systems, side by side

      .. themed-thumbnail:: tutorials/figures/control_partition-choice01.svg

      Each control system's controllers over the chip, for the setup you
      pick.

   .. grid-item-card:: The levels of your own qudits
      :link: own-quantum-system-run
      :link-type: ref
      :link-alt: The levels of your own qudits

      .. themed-thumbnail:: tutorials/figures/excite_levels-choice01.svg

      The populations of a qudit's levels through ``excite``, for the
      qudit you pick.

   .. grid-item-card:: Filling an idle window with echoes
      :link: idle-replacement-echoes
      :link-type: ref
      :link-alt: Filling an idle window with echoes

      .. themed-thumbnail:: tutorials/figures/echo_fill-choice01.svg

      D5's conditional phase through its idle window, for the number of
      flips you pick.

   .. grid-item-card:: Extracting a syndrome
      :link: realtime-decoding-syndrome
      :link-type: ref
      :link-alt: Extracting a syndrome

      .. themed-thumbnail:: tutorials/figures/syndrome_turns-choice01.svg

      Each ancilla's Bloch vector through ``extract``, for the data qubit
      you flip.

   .. grid-item-card:: X as a phase change
      :link: storage-mode-phase-change
      :link-type: ref
      :link-alt: X as a phase change

      .. themed-thumbnail:: tutorials/figures/phase_path-choice03.svg

      A storage mode's mean amplitude through ``there_and_back``, for the
      turn you pick.

   .. grid-item-card:: Waveform explorer
      :link: operations-waveform-explorer
      :link-type: ref
      :link-alt: Waveform explorer

      .. themed-thumbnail:: user_guide/figures/waveform_envelopes.svg

      Each built-in envelope with sliders for its arguments, and the call
      that makes it.
