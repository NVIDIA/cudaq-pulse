..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Getting Started
===============

.. meta::
   :description: Install CUDA-Q Pulse with pip, write a first @pulse.kernel, compile it and print the timed pulse program a quantum controller would run.

.. note::

   CUDA-Q Pulse is a research preview: expect bugs and incompatible changes
   between releases. It is not a supported CUDA-Q product feature.
   "Stability" in :doc:`status` says what may change.

Installation
------------

.. lang-only:: python

   CUDA-Q Pulse requires Python 3.12 or newer and does not depend on CUDA-Q. Its
   wheels contain a statically linked MLIR, so ``pip`` is the only installer
   needed. Install it from PyPI; ``pip`` picks the wheel for your platform:

   .. code-block:: bash

      python -m venv .venv
      source .venv/bin/activate

      # The compiler, on Linux and macOS
      pip install cudaq-pulse

   Then check what was installed and whether it works:

   .. code-block:: bash

      python -m cudaq_pulse.doctor

   ``cudaq-pulse-opt``, the MLIR driver, comes along automatically: it is in
   ``cudaq-pulse-tools``, a wheel of its own, one per platform for every Python,
   which ``cudaq-pulse`` requires at the same version. The other dependencies
   come from PyPI too. Each release on the `GitHub
   releases page <https://github.com/NVIDIA/cudaq-pulse/releases>`_ also carries
   the wheels and the source distribution.

   The wheels are for Linux (x86_64 and aarch64, glibc 2.28 or newer) and for
   macOS 11 or newer on arm64, with Python 3.12 or newer. Every installation
   can trace, compile, transform and inspect kernels, and has the
   ``cudaq-pulse-opt`` MLIR driver on ``PATH``. If something does not work, run
   ``python -m cudaq_pulse.doctor`` first.

   Simulation is installed too: on a CPU with every installation, and on an
   NVIDIA GPU with one more extra. :ref:`simulation-install` has the extras,
   the platform table and the doctor's GPU options.

.. lang-only:: rust

   Install Rust 1.85 or newer, CMake 3.30 or newer, Ninja and Python
   3.12 or newer. The native library supports Linux x86_64, Linux aarch64
   and macOS arm64. From a checkout of CUDA-Q Pulse, build and install the
   C API into a prefix with the commands below.

   .. code-block:: bash

      cmake -S . -B build/rust-capi -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DCUDAQ_PULSE_BUILD_CAPI=ON -DCUDAQ_PULSE_BUILD_PYTHON=OFF \
          -DCUDAQ_PULSE_BUILD_OPT=OFF -DCUDAQ_PULSE_BUILD_TESTS=OFF \
          -DCMAKE_INSTALL_LIBDIR=lib
      cmake --build build/rust-capi --target cudaq_pulse_c
      cmake --install build/rust-capi --component CudaqPulseCAPI \
          --prefix "$PWD/build/rust-install"
      export CUDAQ_PULSE_C_DIR="$PWD/build/rust-install"

   CMake obtains the pinned MLIR toolchain during configuration. In a Cargo
   project next to the checkout, add the local crate to ``Cargo.toml``.

   .. code-block:: toml

      [dependencies]
      cudaq-pulse = { path = "../cudaq-pulse/rust/cudaq-pulse" }

   Cargo finds the C library in ``$CUDAQ_PULSE_C_DIR/lib``. For a binary built
   by your own Cargo project, add that directory to your platform's library
   search path in the shell where you run it.

   .. code-block:: bash

      # Linux
      export LD_LIBRARY_PATH="$CUDAQ_PULSE_C_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

      # macOS
      export DYLD_LIBRARY_PATH="$CUDAQ_PULSE_C_DIR/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"


Hello World
-----------

Define a pulse kernel, compile it for a quantum system, and read the timed
program: what each line of the control electronics does, and when.

.. lang-only:: rust

   Copy the Rust example below into ``src/main.rs``. Save the
   :download:`transmon_surface17.json <rust/targets/transmon_surface17.json>`
   compile target in ``src/targets/`` and run ``cargo run``.

.. code-block:: python

   import cudaq_pulse as pulse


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


   system = pulse.quantum_system("transmon_surface17")
   qubit = system.qudits[0]

   # lower() compiles the call and schedules it; nothing runs.
   scheduled = rabi.lower(qubit, 0.16)
   print("length:", scheduled.duration)
   for event in scheduled.schedule:
       print(f"{event.kind:8} line {event.line}  cycles {event.start} to {event.end}")

.. rust-code:: getting_started.rs
   :region: hello_world

.. code-block:: text
   :class: output

   length: 332 ns
   drive    line 0  cycles 0 to 64
   readout  line 1  cycles 64 to 664

.. themed-figure:: tutorials/figures/rabi_schedule.svg
   :alt: Timeline of one call of the Rabi kernel on D1: a 32 ns Gaussian drive pulse, then, where sync puts it, a 300 ns square readout pulse on the readout line.
   :width: 100%

   The same schedule as a timeline, in nanoseconds: the drive from 0 to
   32 ns, then the readout from 32 to 332 ns.

At amplitude 0.16 this drive pulse is close to a π pulse, the pulse that
takes the qubit from one state to the other;
:doc:`tutorials/first_pulse_program` shows it by simulating the kernel.

.. lang-only:: python

   This is the kernel of :doc:`tutorials/first_pulse_program`, which explains
   it line by line. ``scheduled.mlir()`` is the same program as MLIR, and
   ``scheduled.metrics.total_ms`` how long it took to compile.

.. lang-only:: rust

   The example compiles the recorded kernel and lowers it with a specific
   amplitude. Inspect its Pulse dialect with
   ``scheduled.mlir(IrLevel::Pulse)`` (import ``cudaq_pulse::IrLevel``).
   :doc:`tutorials/first_pulse_program` walks through each step.

The pulse lasts 32 ns, 64 cycles of the quantum system's 2 GHz clock.
A duration can be an integer number of cycles or a time with units. See
:ref:`durations`. Every
drive and readout has its line and its start and end in clock cycles: this
timed program is what a controller backend turns into the instructions of
your sequencers, and :doc:`tutorials/control_electronics` goes from here to
a control system of your own.

The same program can be simulated: a call of the kernel,
``rabi(qubit, 0.16)``, compiles it and simulates one shot on the CPU.
``pulse.simulate`` gives the whole state instead, and given an array of
amplitudes it sweeps them: the program compiles once and every amplitude is
simulated, together, from it.

.. code-block:: python

   import numpy as np

   amplitudes = np.linspace(0, 0.32, 5)
   sweep = pulse.simulate(rabi, qubit, amplitudes)
   for amplitude, p1 in zip(amplitudes, sweep.level_population(1)):
       print(f"amplitude {amplitude:.2f}: P(1) = {p1:.3f}")

.. rust-code:: getting_started.rs
   :region: sweep

.. code-block:: text
   :class: output

   amplitude 0.00: P(1) = 0.021
   amplitude 0.08: P(1) = 0.475
   amplitude 0.16: P(1) = 0.963
   amplitude 0.24: P(1) = 0.552
   amplitude 0.32: P(1) = 0.029

At 0.16 the pulse is close to a π pulse, and at 0.32 close to a full turn.
:ref:`simulation-first` continues from this kernel, and
:ref:`simulation-sweeps` sweeps several parameters at once.

.. lang-only:: rust

   From a source checkout, run the complete
   :download:`getting_started.rs <rust/getting_started.rs>` example with its sweep:

   .. code-block:: bash

      cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets --example getting_started -- --sweep

The Compiler Pipeline
---------------------

.. lang-only:: python

   CUDA-Q Pulse is a Python-first compiler pipeline:

   1. **Write a kernel in Python** -- the ``@pulse.kernel`` DSL
      (``get_drive_line``, ``drive``, ``gaussian``, ``wait``, ``sync``, ...).
   2. **Compile to MLIR** -- ``kernel.lower(*args)`` compiles and schedules a
      call without running it, and returns the compiled module, whose
      ``.mlir()`` is the scheduled Pulse dialect; ``pulse.compile(kernel)``
      compiles ahead of the call. Calling the kernel compiles it on first use
      and simulates one shot. See :doc:`user_guide/compilation`.
   3. **Extend the pipeline** -- check a compiled module's ``schedule`` in
      Python, or load your own MLIR passes into ``cudaq-pulse-opt`` as plugins.
      See :doc:`user_guide/custom_passes`.
   4. **Hand it to your control electronics** -- compiling for a control
      system (``pulse.compile(kernel, control_system=...)``) checks the
      scheduled program against each controller's limits, and a controller
      backend turns it into the controller's own instructions. See
      :doc:`tutorials/control_electronics`.
   5. **Or simulate it** -- ``pulse.simulate(kernel, *args)`` evolves the same
      program on a CPU or a GPU. See :doc:`simulation/index`.

.. lang-only:: rust

   1. **Write a kernel** with ``#[kernel]`` and pulse operations such as
      ``drive``, ``gaussian`` and ``sync``.
   2. **Record it for a device** by calling the function with a ``Target``
      followed by its declared arguments.
   3. **Compile and schedule the call** with ``compile`` and ``lower``. Pass
      runtime parameters to ``lower``.
   4. **Inspect the result** with ``Scheduled::events`` for timing or
      ``Scheduled::mlir`` for MLIR.

For how the compiler works inside, from bytecode tracing to scheduling and
lowering, see :doc:`architecture/pipeline`.

IDE Setup
---------

.. lang-only:: python

   None is needed. Pylance (in VS Code and VS Code-based editors), pyright and
   basedpyright know the operations used by bare name inside ``@pulse.kernel``
   functions, with
   completion, hover documentation and checked arguments, as soon as
   cudaq-pulse is installed. See :doc:`user_guide/editors`.

.. lang-only:: rust

   Rust-analyzer provides completion and type checking for the ``cudaq-pulse`` crate.

Doctor Options
--------------

The doctor takes at most one of ``--allow-no-gpu``, ``--expect-no-device``,
``--setup-editor`` or ``--system``, and none is needed for the check above.
``--json`` goes with any of them but ``--setup-editor``; ``--project`` and
``--yes`` go with ``--setup-editor``.

.. list-table:: Doctor options
   :name: doctor-options-table
   :header-rows: 1

   * - Option
     - What it does
     - See
   * - ``--allow-no-gpu``, ``--expect-no-device``
     - For GPU simulation.
     - :ref:`simulation-install`
   * - ``--setup-editor``
     - Show the mypy and ruff configuration the kernel language needs,
       and write it when confirmed (pyright-based editors need none).
     - :doc:`user_guide/editors`
   * - ``--system NAME|FILE``
     - Check a registered quantum system such as ``transmon_lattice:4`` or
       a system file. Show its controllers and links and check whether
       their backends are installed.
     - :doc:`user_guide/quantum_systems`
   * - ``--json``
     - Print the installation or ``--system`` report as one JSON object
       and nothing else, with the same exit code.
     - :ref:`doctor-json-keys-table`, :doc:`user_guide/quantum_systems`
   * - ``--project PROJECT``
     - Project directory for ``--setup-editor`` (default: the current
       directory).
     - :doc:`user_guide/editors`
   * - ``--yes``
     - With ``--setup-editor``, write without asking.
     - :doc:`user_guide/editors`

``doctor --json`` has one key for each line of the text report, made from the
same values:

.. list-table:: Keys of ``doctor --json``
   :name: doctor-json-keys-table
   :header-rows: 1

   * - Key
     - Value
   * - ``cudaq_pulse``
     - The version, as the first line prints it.
   * - ``python``
     - The Python version, implementation, system and machine.
   * - ``wheel_tags``
     - The wheel's tags, or ``null`` when not installed from a wheel.
   * - ``compiler``
     - ``ok`` and ``error`` of the MLIR JIT check.
   * - ``mlir_context``
     - ``ok``, ``max_modules``, ``max_words`` and the ``sources`` that set
       them, or ``error``.
   * - ``quantum_systems``
     - The names of the available quantum systems.
   * - ``controller_backends``
     - The names of the installed controller backends.
   * - ``process_quantum_system``
     - ``ok``, and ``name`` (``null`` when none is set), ``source`` and
       ``qudits``, or ``error``.
   * - ``kernel_cache``
     - ``ok``, ``size`` and ``source``, or ``error``.
   * - ``mlir_driver``
     - ``ok``, ``checked`` (``false`` in a source or build tree), ``path``,
       ``error``, and for an installed driver ``version``, ``llvm``,
       ``on_path`` and ``notes``.
   * - ``cpu_simulation``
     - ``checked``, ``ok`` and ``error``.
   * - ``gpu_runtime``
     - ``built_in``, and ``runtimes``: each built CUDA major's ``library``,
       ``cuda`` and ``cudensitymat`` versions.
   * - ``cuda_extra``
     - The installed CUDA extras.
   * - ``cuda_libraries``
     - On Linux, with a GPU runtime built in: ``cuda_major``, and for each
       library its ``path`` and ``error``.
   * - ``nvidia_driver``
     - On Linux: ``cuda``, the CUDA version the driver supports, or ``null``.
   * - ``gpu_simulation``
     - ``status`` (``ready``, ``unavailable`` or ``not set up``); when ready
       ``cuda_major``, ``runtime`` and ``devices``, else ``error_class``,
       ``error`` and ``advice`` (``null`` once GPU simulation is set up).
   * - ``result``
     - ``ok`` and ``message``, the text after ``Result:``.
   * - ``exit_code``
     - The exit code, the same as the text report's.

Running the Tests
-----------------

The test suite lives in the source repository rather than the wheel, and it
imports whichever ``cudaq_pulse`` is installed, so it checks the installation
you actually have:

.. code-block:: bash

   git clone https://github.com/NVIDIA/cudaq-pulse.git
   cd cudaq-pulse
   pip install --group test        # pytest, hypothesis, lit (pip 25.1+)

   pytest tests -m "not gpu"       # any installation
   pytest tests                    # GPU installations: also runs the GPU suite

"Run the GPU tests" in :doc:`simulation/index` says what the GPU suite
covers.

Building from Source
--------------------

.. lang-only:: python

   Contributors build with CMake against a pinned, checksum-verified MLIR
   toolchain that a script downloads; nothing else is compiled from source. The
   complete workflow, including GPU builds, linting, benchmarks, and building
   this documentation, is described in ``CONTRIBUTING.md`` at the repository
   root. In short:

   .. code-block:: bash

      uv sync
      python3 tools/fetch-mlir-toolchain.py   # optional; configuring fetches it too
      cmake --preset dev
      cmake --build --preset check        # builds, then runs check-pulse

   To build this documentation, run ``cmake --preset docs`` and
   ``cmake --build --preset docs``; the HTML is written to
   ``build/docs/docs/html``.

.. lang-only:: rust

   Build the native C API from the same source checkout using the
   Installation commands above. From the repository root, build and test
   the Rust workspace against that library.

   .. code-block:: bash

      cargo test --manifest-path rust/Cargo.toml --locked


Where to go next
----------------

The next page is :doc:`tutorials/first_pulse_program`: it explains the
kernel above line by line and simulates it. After it, choose what you are
doing in the table on :doc:`the landing page <index>`.

Kernels can also call classical functions while the QPU runs
(``@pulse.classical``, ``fn.submit(...).result()``): decoders, estimators or
calibration updates whose answers the same shot uses, scheduled with their
latency budget; see :doc:`user_guide/classical_calls`. A compiled kernel
exports to an out-of-tree controller backend with
``ScheduledKernel.export_to_controller()``, and ``cudaq_pulse.backends``
finds the backends installed beside cudaq-pulse; see
:doc:`user_guide/writing_backends`. :doc:`examples` lists the runnable
programs of the repository's ``examples/`` folder, ``examples/custom_passes/``
among them (passes in Python and as C++ plugins), and the hands-on
challenges you solve and score locally.
