<p align="center">
  <img src="https://nvidia.github.io/cudaq-pulse/_static/cudaq-pulse-banner.svg"
       alt="CUDA-Q Pulse: a Python pulse kernel above a timeline of drive, readout and GPU lanes. As the kernel describes it, a readout result goes to a decoder on a GPU over NVQLink within a latency budget, and the answer conditions the next drive pulse. What Runs Today says which parts of this run." width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/cudaq-pulse/"><img src="https://img.shields.io/pypi/v/cudaq-pulse" alt="PyPI"></a>
  <a href="https://pepy.tech/project/cudaq-pulse"><img src="https://static.pepy.tech/badge/cudaq-pulse/month" alt="Downloads"></a>
  <a href="https://github.com/NVIDIA/cudaq-pulse/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/NVIDIA/cudaq-pulse/ci.yml?branch=main&amp;label=CI" alt="CI"></a>
  <a href="https://nvidia.github.io/cudaq-pulse/"><img src="https://img.shields.io/github/actions/workflow/status/NVIDIA/cudaq-pulse/docs.yml?branch=main&amp;label=Docs" alt="Docs"></a>
  <a href="https://github.com/NVIDIA/cudaq-pulse/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

# CUDA-Q Pulse

**Program quantum processors at the pulse level, in Python.** Pulses, their
timing and the real-time decisions between them are one program, compiled to
an open MLIR dialect any controller can target.

```bash
pip install cudaq-pulse
```

## Get started in 2 minutes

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

```text
length: 32 ns
populations: [0.026, 0.973, 0.001]
```

Linux x86_64/aarch64 and macOS arm64, Python 3.12+. No GPU, CUDA toolkit or
container needed: the wheel carries its own MLIR.
Next: [Getting Started](https://nvidia.github.io/cudaq-pulse/getting_started.html).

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

## Why CUDA-Q Pulse

- **Real-time control in the program.** Measure-and-react, feedback and calls
  to decoders are code; the compiler checks each answer arrives in time.
- **Fast at QEC scale.** One distance-31 surface-code cycle (1,921 qudits,
  960 readouts) compiles in [289 ms](https://nvidia.github.io/cudaq-pulse/performance.html).
- **Your control system, described as data.** Qudits, lines and controllers;
  one program can span several controllers.
- **Portable.** The same compiled program exports to any controller backend.

## Start where you are

| You are… | Start here |
|---|---|
| New to pulse programming | [Your First Pulse Program](https://nvidia.github.io/cudaq-pulse/tutorials/first_pulse_program.html) |
| Owner of control electronics | [From a Kernel to Your Control Electronics](https://nvidia.github.io/cudaq-pulse/tutorials/control_electronics.html) |
| QEC researcher | [Run Feedback and Error Correction](https://nvidia.github.io/cudaq-pulse/tutorials/by_use_case/feedback_and_error_correction.html) |
| Calibration researcher | [Calibrate a Device](https://nvidia.github.io/cudaq-pulse/tutorials/by_use_case/calibration.html) |
| Writing a controller backend | [Write and Validate a Backend](https://nvidia.github.io/cudaq-pulse/user_guide/writing_backends.html) |
| Looking for a problem to solve | [`challenges/`](https://github.com/NVIDIA/cudaq-pulse/tree/main/challenges) |

> [!NOTE]
> Research preview, not a supported CUDA-Q product feature: expect bugs and
> incompatible changes between releases. [What Runs Today](https://nvidia.github.io/cudaq-pulse/status.html) says what runs now.

**If CUDA-Q Pulse is useful to you, a ⭐ helps others find it.**
Questions and ideas: [SUPPORT.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/SUPPORT.md) ·
contributing: [CONTRIBUTING.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/CONTRIBUTING.md) (building from source, tests) ·
changes: [CHANGELOG.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/CHANGELOG.md) ·
[announcement](https://nvidia.github.io/cuda-quantum/blogs/blog/2026/11/16/introducing-cudaq-pulse/)

## Related

For gates, circuits and algorithms, see [CUDA-Q](https://nvidia.github.io/cuda-quantum/);
for course material, [CUDA-Q Academic](https://github.com/NVIDIA/cuda-q-academic).
CUDA-Q Pulse installs on its own.

## License, security and notices

Apache License 2.0. The wheels also contain third-party software (LLVM and
MLIR, nanobind, robin-map); its licenses are in
[THIRD_PARTY_NOTICES](https://github.com/NVIDIA/cudaq-pulse/blob/main/THIRD_PARTY_NOTICES) and [LICENSES/](https://github.com/NVIDIA/cudaq-pulse/tree/main/LICENSES).
Report security vulnerabilities as described in [SECURITY.md](https://github.com/NVIDIA/cudaq-pulse/blob/main/SECURITY.md), not through GitHub issues.

<details>
<summary>Notice and disclaimer</summary>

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

</details>
