..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

CUDA-Q Pulse: Pulse-Level Quantum Control in Python for NVIDIA CUDA-Q
=====================================================================

.. meta::
   :description: CUDA-Q Pulse is pulse-level quantum control in Python for NVIDIA CUDA-Q: write pulse kernels, compile them for your control electronics, and simulate them.

.. image:: _static/cudaq-pulse-banner.svg
   :alt: CUDA-Q Pulse: a Python pulse kernel above a timeline of drive, readout and GPU lanes. As the kernel describes it, a readout result goes to a decoder on a GPU over NVQLink within a latency budget, and the answer conditions the next drive pulse. What Runs Today says which parts of this run.
   :width: 100%
   :class: mb-4 landing-banner-wide

.. image:: _static/cudaq-pulse-banner-narrow.svg
   :alt: CUDA-Q Pulse: a Python pulse kernel above a timeline of drive, readout and GPU lanes. As the kernel describes it, a readout result goes to a decoder on a GPU over NVQLink within a latency budget, and the answer conditions the next drive pulse. What Runs Today says which parts of this run.
   :width: 100%
   :class: mb-4 landing-banner-narrow

**CUDA-Q Pulse** compiles pulse programs for quantum control electronics.
It is for people who build and run QPUs and their control systems: hardware
and control engineers, calibration and quantum error correction
researchers, and controller vendors who want one open format to compile to.
You write the pulses, the measurements and the classical decisions between
them as one Python kernel, and you describe your control system as data. The
compiler schedules the program, checks it against that control system, and
hands a controller backend a timed program to turn into what your
sequencers execute. The same compiled program can also be simulated and
emulated.

CUDA-Q Pulse is released as a community-driven research project, for a
stable, universal pulse dialect that separates Python front ends from
quantum control interfaces.

Read the announcement: `Introducing CUDA-Q Pulse
<https://nvidia.github.io/cuda-quantum/blogs/blog/2026/11/16/introducing-cudaq-pulse/>`__.

If CUDA-Q Pulse is useful to you, a ⭐ on `GitHub
<https://github.com/NVIDIA/cudaq-pulse>`__ helps others find it.

Start here
----------

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Getting Started
      :link: getting_started
      :link-type: doc
      :link-alt: Getting Started

      New here? Start with this page. It installs CUDA-Q Pulse, compiles one kernel and prints the timed program a controller would run.

Then read :doc:`tutorials/first_pulse_program`: the tutorial explains that
kernel line by line and simulates it.

`Open Pulse Lab <https://nvidia.github.io/cudaq-pulse/pulse-lab/>`__ to try the
**Transmons** starter without installing anything.
Your browser saves the workspace locally.

Then pick what you are doing
----------------------------

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Bring up control electronics
      :link: tutorials/control_electronics
      :link-type: doc
      :link-alt: Bring up control electronics

      Describe your controllers, check programs against their limits and write the backend that feeds your sequencers.

   .. grid-item-card:: Calibrate a device
      :link: tutorials/coherence
      :link-type: doc
      :link-alt: Calibrate a device

      Sweep pulses, measure coherence and track a drifting qubit.

   .. grid-item-card:: Run feedback and error correction
      :link: tutorials/measure_and_react
      :link-type: doc
      :link-alt: Run feedback and error correction

      Branch on readouts and call decoders with a deadline during a shot.

   .. grid-item-card:: Describe a QPU
      :link: targets/transmons/tutorials/own_quantum_system
      :link-type: doc
      :link-alt: Describe a QPU

      Give your own qudits, couplings and calibrations, in Python or a system file.

   .. grid-item-card:: Estimate resources
      :link: tutorials/schedule_resources
      :link-type: doc
      :link-alt: Estimate resources

      Read what a program takes before it runs: its length and lines, how much of each controller limit it uses, a round's stages, and how large its simulation is.

   .. grid-item-card:: Simulate a device
      :link: simulation/index
      :link-type: doc
      :link-alt: Simulate a device

      Run a compiled program on a CPU or an NVIDIA GPU, or in virtual time against its classical services. Its CPU tutorial is "Your First Pulse Program". The calibrated CZ sends no pulse yet, so a simulated program has no entangling gate from it; a kernel can drive a flux pulse itself on a coupling line, on the CPU.

   .. grid-item-card:: Extend the compiler
      :link: architecture/pipeline
      :link-type: doc
      :link-alt: Extend the compiler

      Read the MLIR dialects and add passes of your own.

:doc:`use_cases` is the full list: every tutorial, guide page, reference
page and example under these seven, in reading order.

Each kind of device the library is built for has its pages under
:doc:`targets/index`: the device and how it maps onto the library, its
shipped systems, its tutorials and its examples. Transmons run today;
cat qubits and neutral atoms are in development.

.. grid:: 1 1 3 3
   :gutter: 3

   .. grid-item-card:: Transmons
      :link: targets/transmons/index
      :link-type: doc
      :link-alt: Transmons

      Superconducting qudits driven by microwave pulses. The shipped system transmon_surface17 is the one most tutorials run on.

   .. grid-item-card:: Cat Qubits
      :link: targets/cat_qubits/index
      :link-type: doc
      :link-alt: Cat Qubits

      A qubit in two coherent states of a resonator. A program on its storage, buffer, pump and ancilla compiles for a control system and simulates today.

   .. grid-item-card:: Neutral Atoms
      :link: targets/neutral_atoms/index
      :link-type: doc
      :link-alt: Neutral Atoms

      Atoms held in laser beams, coupled through a Rydberg level. An atom's carriers, its decay and the blockade run today.

Teaching with CUDA-Q Pulse? The tutorials form a sequence that runs on a
laptop CPU, and the challenges at the end of :doc:`examples` are exercises
that score themselves.

:doc:`status` says what runs on your machine today, what a backend you
write receives, and what is not available yet. The project gives no access
to a QPU.

Looking for something else?
---------------------------

CUDA-Q Pulse works below gates, at the level of pulses and their timing.
For gates, circuits and algorithms, and for GPU simulation of circuits, see
`CUDA-Q <https://nvidia.github.io/cuda-quantum/>`_. For course material,
see `CUDA-Q Academic <https://github.com/NVIDIA/cuda-q-academic>`_.

Project status
--------------

.. note::

   CUDA-Q Pulse is a research preview: expect bugs and incompatible changes
   between releases. It is not a supported CUDA-Q product feature.
   "Stability" in :doc:`status` says what may change.

.. toctree::
   :hidden:
   :caption: Start here

   getting_started
   status

.. toctree::
   :hidden:
   :caption: Control electronics

   user_guide/control_systems
   user_guide/hardware_composition
   user_guide/backend_program
   user_guide/writing_backends

.. toctree::
   :hidden:
   :caption: Learn

   tutorials/index
   user_guide/index
   simulation/index

.. toctree::
   :hidden:
   :caption: Reference

   use_cases
   api/index
   architecture/index
   examples
   challenge_results
   visuals
   Performance <performance>
   glossary


Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
