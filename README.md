<p align="center">
  <img src="https://raw.githubusercontent.com/NVIDIA/cudaq-pulse/main/docs/_static/cudaq-pulse-banner.svg"
       alt="CUDA-Q Pulse: a Python pulse kernel above a timeline of drive, readout and GPU lanes. As the kernel describes it, a readout result goes to a decoder on a GPU over NVQLink within a latency budget, and the answer conditions the next drive pulse. What Runs Today says which parts of this run." width="100%">
</p>

<p align="center">
  <a href="https://github.com/NVIDIA/cudaq-pulse/actions/workflows/ci.yml"><img src="https://github.com/NVIDIA/cudaq-pulse/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://nvidia.github.io/cudaq-pulse/"><img src="https://github.com/NVIDIA/cudaq-pulse/actions/workflows/docs.yml/badge.svg?branch=main" alt="Docs"></a>
  <a href="https://github.com/NVIDIA/cudaq-pulse/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

# CUDA-Q Pulse

## About

`cudaq-pulse` is a Python library and compiler for programming quantum
processors at the pulse level: the drive and readout pulses, their timing,
and the real-time classical decisions between them. It is for people who
build and run QPUs and their control systems: hardware and control
engineers, calibration and quantum error correction researchers, and
controller vendors who want one open format to compile to. It works below
gates, at the level of pulses and their timing: for gates, circuits and
algorithms, and for GPU simulation of circuits, see
[CUDA-Q](https://nvidia.github.io/cuda-quantum/); for course material, see
[CUDA-Q Academic](https://github.com/NVIDIA/cuda-q-academic). It belongs to
the CUDA-Q family and shares its goal of one programming model across QPUs,
and installs on its own, without CUDA-Q. The
[documentation](https://nvidia.github.io/cudaq-pulse/) covers the tutorials,
user guide and API reference.

Read the announcement:
[Introducing CUDA-Q Pulse](https://nvidia.github.io/cuda-quantum/blogs/blog/2026/11/16/introducing-cudaq-pulse/).

## Get started in 2 minutes

```bash
pip install cudaq-pulse
```

Write a pulse kernel, compile it for a shipped 17-qubit transmon system, and
simulate it on your CPU:

```python
import cudaq_pulse as pulse


@pulse.kernel
def rabi(qudit, amplitude: float):
    flip = gaussian(duration=32 * pulse.ns, amplitude=amplitude, sigma=8 * pulse.ns)
    drive(get_drive_line(qudit), flip)


qubit = pulse.quantum_system("transmon_surface17").qudits[0]
print("length:", rabi.lower(qubit, 0.16).duration)  # compiled and scheduled
result = pulse.simulate(rabi, qubit, 0.16)  # simulated on the CPU
print("populations:", [round(p, 3) for p in result.level_populations(qubit)])
```

It prints the length of the scheduled program and the populations of the
qubit's lowest three levels after the pulse:

```text
length: 32 ns
populations: [0.026, 0.973, 0.001]
```

Next: [Getting Started](https://nvidia.github.io/cudaq-pulse/getting_started.html)
and the [documentation](https://nvidia.github.io/cudaq-pulse/), with
tutorials by use case, the user guide and the API reference.

If CUDA-Q Pulse is useful to you, a ⭐ on
[GitHub](https://github.com/NVIDIA/cudaq-pulse) helps others find it.

## Get started with Rust

Build the native library and set `CUDAQ_PULSE_C_DIR` using the Rust
installation steps in the documentation. Then run the transmon example
from the repository root. It compiles a 32 ns Gaussian drive and a 300 ns
readout and prints their schedule in cycles.
[Getting Started](https://nvidia.github.io/cudaq-pulse/getting_started.html?lang=rust)

```bash
cargo run --manifest-path rust/Cargo.toml -p cudaq-pulse-docs-snippets --example getting_started
```

```text
length: 332 ns
drive    line 0  cycles 0 to 64
readout  line 1  cycles 64 to 664
```

## Highlights and Key Features

`cudaq-pulse` lets developers write pulses, measurements and the real-time
classical logic between them as one Python program. That program compiles to
an open MLIR pulse dialect that any controller can target.

- **Real-time control:** measure-and-react, feedback and calls to classical
  services (such as decoders) are part of the program. The compiler checks
  each answer arrives before the pulse that depends on it, given the
  controller's latency.
- **QEC at scale:** syndrome-extraction cycles compile in milliseconds; one
  cycle of a distance-31 rotated surface code (1,921 qudits, 3,720 CNOTs as
  cross-resonance pulses, 960 readouts) compiles in 289 ms with the default
  passes
  ([Performance and Cost](https://nvidia.github.io/cudaq-pulse/performance.html)
  says what was measured).
- **Composable QPUs:** a QPU is described as data: its qudits, lines,
  controllers and the links between them. One program can span several
  controllers, and it is checked against that description when it compiles.
- **Hardware portability:** the same compiled program exports to controller
  backends, so Python front ends are decoupled from each underlying control
  interface.

Underneath are a Python kernel DSL, the Pulse and Classical MLIR dialects, and
their compiler passes. `cudaq-pulse` does not depend on CUDA-Q. The wheel
contains its own statically linked MLIR, so `pip` is the only installer you
need.

We're releasing `cudaq-pulse` now, as a community-driven research project,
because our partners want a stable, universal pulse dialect that separates
Python DSLs from quantum control interfaces.

Documentation: <https://nvidia.github.io/cudaq-pulse/>

## Project Status

> [!NOTE]
> CUDA-Q Pulse is a research preview: expect bugs and incompatible changes
> between releases. It is not a supported CUDA-Q product feature.
> ["Stability" in What Runs Today](https://nvidia.github.io/cudaq-pulse/status.html#stability)
> says what may change.

## Install

Install from PyPI; `pip` picks the wheel for your platform (Linux x86_64 and
aarch64 with glibc 2.28+, macOS 11+ arm64; Python 3.12+):

```bash
python -m venv .venv && source .venv/bin/activate

# The compiler, with CPU simulation: compile kernels, inspect the schedule
# and the MLIR, run cudaq-pulse-opt.
pip install cudaq-pulse
```

Then check what was installed and whether it works:

```bash
python -m cudaq_pulse.doctor
```

`cudaq-pulse-opt`, the MLIR driver, comes along automatically: it is in
`cudaq-pulse-tools`, a wheel of its own, one per platform for every Python,
which `cudaq-pulse` requires at the same version. Each release on the
[GitHub releases page](https://github.com/NVIDIA/cudaq-pulse/releases) also
carries the wheels and the source distribution.

GPU simulation is an optional extra, on Linux with an NVIDIA GPU. The NVIDIA
driver is its only system requirement: no CUDA toolkit, cuQuantum SDK, or
container is required.
[Install for GPU simulation](https://nvidia.github.io/cudaq-pulse/simulation/index.html#simulation-install)
in the documentation has the extras, the drivers they need and the platform
table.

## Quick example

```python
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

# The same call, made directly, simulates one shot on the CPU.
print(rabi(qubit, 0.16))  # the readout's outcome
```

The schedule it prints is what a controller would run:

```text
length: 332 ns
drive    line 0  cycles 0 to 64
readout  line 1  cycles 64 to 664
```

`kernel.lower(*args)` compiles the call for the quantum system of its qudit
handles, with frequencies from the quantum system, and schedules it without
running anything. Every drive and readout has its line and its start and end
in clock cycles (the 32 ns pulse is 64 cycles of this system's 2 GHz clock):
this timed program is what a controller backend turns into the instructions
of your sequencers. Calling the kernel compiles it the same way, simulates
one shot on the CPU, no GPU needed, and returns what the kernel returns:
here the outcome of its readout, the last line printed. This pulse leaves
the qubit almost fully excited, so most shots read 1. `pulse.compile(kernel)`
compiles ahead of the call. The amplitude is a `float` parameter, which
stays symbolic, so a sweep over it compiles once:
`pulse.simulate(rabi, qubit, np.linspace(0, 0.4, 41))` simulates all 41
amplitudes together and reads them back as arrays. The compiler traces the
Python kernel, builds Pulse dialect IR, applies the selected
transformations, and emits scheduled MLIR, which `scheduled.mlir()` returns.
This is the kernel of
[Getting Started](https://nvidia.github.io/cudaq-pulse/getting_started.html)
and of the tutorial
[Your First Pulse Program](https://nvidia.github.io/cudaq-pulse/tutorials/first_pulse_program.html),
which explains it line by line. The wheel also installs `cudaq-pulse-opt`,
the MLIR driver for the pulse dialects:

```bash
cudaq-pulse-opt --pulse-to-qop kernel.mlir
```

The [user guide](https://nvidia.github.io/cudaq-pulse/user_guide/index.html)
covers the kernel model, operations, compilation, control systems,
controller backends, custom passes, and GPU simulation.
[`examples/`](https://github.com/NVIDIA/cudaq-pulse/tree/main/examples) has runnable programs, and
[`examples/custom_passes/`](https://github.com/NVIDIA/cudaq-pulse/tree/main/examples/custom_passes) shows how to write
passes in Python and as C++ plugins.

[`challenges/`](https://github.com/NVIDIA/cudaq-pulse/tree/main/challenges) has
hands-on problems to solve and score locally.

Kernels can also call classical functions while the QPU runs
(`@pulse.classical`, `fn.submit(...).result()`): decoders, estimators or
calibration updates whose answers the same shot uses, scheduled with their
latency budget and simulated or emulated in virtual time. A compiled kernel
exports to an out-of-tree controller backend with
`ScheduledKernel.export_to_controller()`, and `cudaq_pulse.backends` finds the backends
installed beside cudaq-pulse; see the guides
[Call Classical Code During a Shot](https://nvidia.github.io/cudaq-pulse/user_guide/classical_calls.html) and
[Write and Validate a Backend](https://nvidia.github.io/cudaq-pulse/user_guide/writing_backends.html).

If you own the control electronics, start with the tutorial
[From a Kernel to Your Control Electronics](https://nvidia.github.io/cudaq-pulse/tutorials/control_electronics.html):
it describes a control system, compiles a kernel for it and lowers the
scheduled program to per-channel sequencer instructions.
[What Runs Today](https://nvidia.github.io/cudaq-pulse/status.html) says
what runs on your machine, what a backend you write receives, and what is
not available yet.

## Troubleshooting

Run `python -m cudaq_pulse.doctor` first. It prints the version, the wheel
platform, whether CPU simulation works, which CUDA extra is installed, each
GPU library with its path or load error, and the driver version and device
count. Without a CUDA extra it passes on CPU simulation alone and says how
to enable GPU simulation. With one installed, it exits non-zero if GPU
simulation does not work: a driver too old for the extra, both extras
installed, or a library that does not load.

Without a usable GPU, everything except GPU simulation still works, including
CPU simulation, the default. GPU simulation (`backend="gpu"`) fails with a
specific error rather than degrading;
[GPU Runtime Errors](https://nvidia.github.io/cudaq-pulse/user_guide/gpu_execution.html#gpu-errors)
in the documentation lists the three errors and when each is raised.

## Run the test suite against your installation

The tests live in this repository, not in the wheel. They import whichever
`cudaq_pulse` is installed, so they check exactly what you installed:

```bash
git clone https://github.com/NVIDIA/cudaq-pulse.git
cd cudaq-pulse
pip install --group test        # pytest, hypothesis, lit (pip 25.1+)

pytest tests -m "not gpu"       # any installation
pytest tests                    # GPU installations: also runs the GPU suite
```

Selecting the GPU tests on an installation that cannot run them stops pytest
immediately with the reason, instead of skipping them.

## Build from source

See [CONTRIBUTING.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/CONTRIBUTING.md). In short,
`pip install ./packaging/cudaq-pulse-tools .` from a clone builds the two
wheels, `cudaq-pulse-tools` and `cudaq-pulse`, locally against the pinned, checksum-verified MLIR
toolchain, which CMake downloads on supported platforms (or set `MLIR_DIR` to
your own MLIR 22 build). Nothing else is built from source. Each GitHub
release carries the wheels and the source distribution.

## Notice and disclaimer

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

What installing and building retrieve:

- The optional GPU extras install NVIDIA packages from PyPI under NVIDIA's
  own licenses. `[cu12]` (and `[gpu]`, the same set) installs
  [cudensitymat-cu12](https://pypi.org/project/cudensitymat-cu12/),
  [nvidia-cuda-runtime-cu12](https://pypi.org/project/nvidia-cuda-runtime-cu12/),
  [nvidia-cublas-cu12](https://pypi.org/project/nvidia-cublas-cu12/),
  [nvidia-cusolver-cu12](https://pypi.org/project/nvidia-cusolver-cu12/),
  [nvidia-cusparse-cu12](https://pypi.org/project/nvidia-cusparse-cu12/),
  [nvidia-curand-cu12](https://pypi.org/project/nvidia-curand-cu12/) and
  [nvidia-nvjitlink-cu12](https://pypi.org/project/nvidia-nvjitlink-cu12/);
  `[cu13]` installs [cudensitymat-cu13](https://pypi.org/project/cudensitymat-cu13/)
  and the CUDA runtime and libraries through
  [cuda-toolkit](https://pypi.org/project/cuda-toolkit/).
- Building from source downloads the pinned LLVM/MLIR 22.1.8 toolchain
  archive (Apache-2.0 WITH LLVM-exception) from this repository's
  [`mlir-toolchain-22.1.8` release](https://github.com/NVIDIA/cudaq-pulse/releases/tag/mlir-toolchain-22.1.8).
- pip and uv install the Python dependencies listed in `pyproject.toml`.

## Contributing and support

[CONTRIBUTING.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/CONTRIBUTING.md) covers building, testing and the
versioning policy, [SUPPORT.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/SUPPORT.md) where to ask for help, and
[CHANGELOG.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/CHANGELOG.md) what changed in each release. Everyone taking
part follows the [Code of Conduct](https://github.com/NVIDIA/cudaq-pulse/blob/main/CODE_OF_CONDUCT.md).

## License

cudaq-pulse is licensed under the [Apache License 2.0](https://github.com/NVIDIA/cudaq-pulse/blob/main/LICENSE). The
wheels also contain third-party software (LLVM and MLIR, nanobind,
robin-map) under the licenses listed, with their texts, in
[THIRD_PARTY_NOTICES](https://github.com/NVIDIA/cudaq-pulse/blob/main/THIRD_PARTY_NOTICES); the texts are also in
[LICENSES/](https://github.com/NVIDIA/cudaq-pulse/tree/main/LICENSES).

## Security

Report security vulnerabilities to NVIDIA as described in
[SECURITY.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/SECURITY.md), not through GitHub issues.
