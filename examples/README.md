# cudaq-pulse examples

Run any example with the package installed:

```bash
python examples/01_single_qubit_rabi.py
```

Every example except `transmon/transmon_surface17_evolve_gpu.py` runs on a CPU-only
machine, Linux or macOS, and the test suite runs each of them. **Simulates**
means the example also evolves the program with the NumPy reference
(`pulse.simulate`); the others compile kernels and print their MLIR,
schedules or metrics. `cudaq-pulse-opt` is installed with the package (from
the `cudaq-pulse-tools` wheel, which `cudaq-pulse` requires).

The [tutorials](https://nvidia.github.io/cudaq-pulse/tutorials/index.html)
explain the same ideas step by step, and each one ends by naming the examples
that take it further. If you are new to cudaq-pulse, start with
[Your First Pulse Program](https://nvidia.github.io/cudaq-pulse/tutorials/first_pulse_program.html).
The built-in chip most examples run on is described in
[The transmon_surface17 Quantum System](https://nvidia.github.io/cudaq-pulse/user_guide/transmon_surface17.html).

The examples are in the groups of the documentation's
[examples page](https://nvidia.github.io/cudaq-pulse/examples.html): "Start",
for everyone, then its six use cases. Each example is listed once.

## Start

For everyone who writes kernels: the kernel language itself. This group
comes before the six use cases and is not one of them.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`05_waveform_gallery.py`](05_waveform_gallery.py) | Every waveform constructor and the waveform algebra | CPU |
| [`06_phase_frequency_control.py`](06_phase_frequency_control.py) | Phase and frequency control of tones | CPU |
| [`07_multi_qubit_sync.py`](07_multi_qubit_sync.py) | `sync` barriers and registers of qudit handles | CPU |
| [`16_visualization.py`](16_visualization.py) | Schedule timelines; plots with the `[viz]` extra | CPU |
| [`02_two_qubit_cross_resonance.py`](02_two_qubit_cross_resonance.py) | CNOT by echoed cross-resonance | CPU |
| [`17_ghz_state_prep.py`](17_ghz_state_prep.py) | GHZ state preparation with cross-resonance CNOTs | CPU |

## Bring up control electronics

For people who own the FPGA or AWG stack and write the backend that feeds
it.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`controller_backend/sequencer_backend.py`](controller_backend/sequencer_backend.py) | A generic FPGA-style sequencer backend: a scheduled program turned into a per-channel instruction list with a waveform table, measurement feedback and run-time waits | CPU |
| [`controller_backend/text_backend.py`](controller_backend/text_backend.py) | A small backend that plays a program as text, registered in the running process | CPU |
| [`controller_backend/toy_controller/__init__.py`](controller_backend/toy_controller/__init__.py) | A toy controller backend found by its entry point: limits, `emit` and `run` | CPU |
| [`isa_lowering/toy_isa.py`](isa_lowering/toy_isa.py) | Lowering to a toy controller instruction set: timestep, waveform table, oscillators, a shared feedline, feedback across two controllers, a decoder call | CPU |
| [`23_define_a_qpu.py`](23_define_a_qpu.py) | Define a QPU: two controllers from a description, a feedback link between them, compile checks and a system file | CPU |
| [`30_control_systems_compared.py`](30_control_systems_compared.py) | One QPU under five control systems defined in the file: the length of an active reset and of a surface-code round, the reset's ground-state population and a data qubit's idle error | CPU, simulates |
| [`29_waveform_envelopes.py`](29_waveform_envelopes.py) | The samples each built-in envelope plays, from `sample_waveform`, printed and plotted | CPU |
| [`transmon/transmon_surface17_multiplexed_readout.py`](transmon/transmon_surface17_multiplexed_readout.py) | One readout feedline shared by four qudits: the tones it plays at once, and its tone slots in the controller export | CPU |

## Calibrate a device

For people who tune up and characterize qubits.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`01_single_qubit_rabi.py`](01_single_qubit_rabi.py) | Rabi oscillation: an amplitude sweep that compiles once | CPU, simulates |
| [`03_t1_t2_dissipator.py`](03_t1_t2_dissipator.py) | T1 decay against its prediction; Ramsey and echo kernels | CPU, simulates |
| [`04_hahn_echo.py`](04_hahn_echo.py) | Hahn and CPMG echo sequences | CPU |
| [`13_dynamical_decoupling.py`](13_dynamical_decoupling.py) | XY4, Uhrig and CPMG dynamical decoupling | CPU |
| [`14_randomized_benchmarking.py`](14_randomized_benchmarking.py) | Randomized benchmarking: random Cliffords and their inverse | CPU, simulates |
| [`20_adaptive_calibration.py`](20_adaptive_calibration.py) | Adaptive calibration with variable waits against a drifting quantum system | CPU, simulates |
| [`21_calibration_protocol.py`](21_calibration_protocol.py) | A millisecond calibration chain on the controller, after Marciniak et al., arXiv:2602.11912 (2026), with adaptive T1 estimation after Berritta et al., arXiv:2506.09576 (2025) | CPU, simulates |
| [`24_pipelined_calibration.py`](24_pipelined_calibration.py) | Closed-loop calibration whose programs worker processes bind and export from one pickled compile, while the QPU runs the last batch | CPU, simulates |
| [`25_precompiled_branches.py`](25_precompiled_branches.py) | Every next program of an adaptive experiment compiled ahead in worker processes, looked up by the check's outcome | CPU, simulates |
| [`26_drift_following.py`](26_drift_following.py) | A background process recompiles on drift, by quantum system fingerprint; programs are swapped in between batches | CPU, simulates |

## Run feedback and error correction

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`08_readout_and_branching.py`](08_readout_and_branching.py) | Readout and branching on a measurement result | CPU, simulates |
| [`19_classical_calls.py`](19_classical_calls.py) | Classical calls at QPU runtime: decoding with feed-forward, slack and latency reports | CPU, simulates |
| [`transmon/transmon_surface17_surface_code_cycle.py`](transmon/transmon_surface17_surface_code_cycle.py) | The timeline of one surface-code cycle | CPU |
| [`27_realtime_decoding.py`](27_realtime_decoding.py) | Real-time QEC decoding with a deadline and a fallback table: the syndrome extracted with cross-resonance pulses on a five-transmon chain, and a CUDA-Q QEC decoder called with CUDA-Q QEC's own functions | CUDA-Q QEC (Linux) and an NVIDIA GPU for its decoder, simulates |
| [`28_t_state_injection.py`](28_t_state_injection.py) | T-state preparation with the virtual-Z `pulse.gates.T`, tomography, a herald repeated until it succeeds, and injection into a three-qubit repetition code with cross-resonance CNOTs on a custom chain | CPU, simulates |

## Describe a QPU

For people with a device of their own. `23_define_a_qpu.py` and
`transmon/transmon_surface17_multiplexed_readout.py`, under "Bring up control
electronics", attach controllers and lines to a quantum system.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`22_runtime_qudits.py`](22_runtime_qudits.py) | One compile for every qudit: qudits bound per call, extra frequencies passed as float parameters | CPU |

## Simulation

For people who run programs without control electronics. Examples in the
other groups simulate too, each to check what its program does: their rows
say "simulates".

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`31_driven_oscillator_with_loss.py`](31_driven_oscillator_with_loss.py) | A driven linear mode that loses photons, its photon number against the closed form, and how many levels it needs | CPU, simulates |
| [`transmon/transmon_surface17_rabi.py`](transmon/transmon_surface17_rabi.py) | Rabi drive on the 17-qubit transmon quantum system | CPU |
| [`transmon/transmon_surface17_evolve_gpu.py`](transmon/transmon_surface17_evolve_gpu.py) | `pulse.simulate(..., backend="gpu")` | GPU: Linux, an NVIDIA GPU and the `[cu12]` or `[cu13]` extra |
| [`transmon/transmon_surface17_full_pipeline.py`](transmon/transmon_surface17_full_pipeline.py) | Each stage of the lowering: Pulse, QOp and LLVM IR | CPU |

## Extend the compiler

For people who read or change what the compiler does with a kernel.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`09_compilation_pipeline.py`](09_compilation_pipeline.py) | `pulse.compile`, `lower()` and the compiler stages | CPU |
| [`10_scheduling_comparison.py`](10_scheduling_comparison.py) | ASAP, ALAP and resource-constrained schedules side by side | CPU |
| [`18_per_kernel_schedules.py`](18_per_kernel_schedules.py) | Per-kernel ASAP and ALAP policies in a stabilizer cycle | CPU |
| [`12_error_detection.py`](12_error_detection.py) | `pulse-verify` diagnostics for malformed Pulse MLIR | CPU |
| [`custom_passes/python_pass.py`](custom_passes/python_pass.py) | A schedule check written in Python | CPU |
| [`custom_passes/cpp/`](custom_passes/cpp) | An MLIR pass plugin for `cudaq-pulse-opt --load-pass-plugin` | CPU (builds with CMake) |

Numbers 11 and 15 were removed and are not reused. The
[examples page](https://nvidia.github.io/cudaq-pulse/examples.html) of the
documentation has the same index.
