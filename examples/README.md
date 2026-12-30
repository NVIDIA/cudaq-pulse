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
[The transmon_surface17 Quantum System](https://nvidia.github.io/cudaq-pulse/targets/transmons/transmon_surface17.html).

The examples are in the groups of the documentation's
[examples page](https://nvidia.github.io/cudaq-pulse/examples.html): "Start",
for everyone, then its six use cases. Each example is listed once.

## Start

For everyone who writes kernels: the kernel language itself. This group
comes before the six use cases and is not one of them.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`05_waveform_gallery.py`](05_waveform_gallery.py) | Every waveform constructor and the waveform algebra | CPU |
| [`06_phase_frequency_control.py`](06_phase_frequency_control.py) | Phase and frequency control of tones, and a qutrit driven from level 0 to 2 | CPU, simulates |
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
| [`controller_backend/laboneq_backend.py`](controller_backend/laboneq_backend.py) | Compile fixed pulses and local readout feedback for a reference SHFQC setup | CPU, optional LabOne Q 26.10.1 |
| [`controller_backend/text_backend.py`](controller_backend/text_backend.py) | A small backend that plays a program as text, registered in the running process | CPU |
| [`controller_backend/toy_controller/__init__.py`](controller_backend/toy_controller/__init__.py) | A toy controller backend found by its entry point: limits, `emit` and `run` | CPU |
| [`isa_lowering/toy_isa.py`](isa_lowering/toy_isa.py) | Lowering to a toy controller instruction set: timestep, waveform table, oscillators, a shared feedline, feedback across two controllers, a decoder call | CPU |
| [`23_define_a_qpu.py`](23_define_a_qpu.py) | Define a QPU: two controllers from a description, a feedback link between them, compile checks and a system file | CPU |
| [`35_compose_control_hardware.py`](35_compose_control_hardware.py) | Control hardware composed from parts with `pulse.electronics`: a four-core AWG declared once as a component, a readout unit and a tile whose outputs share one tone bank, drive lines, readout probe and return lines, and wires with a measured latency; the control system they derive, where each number comes from, and an active reset across instruments compiled against it | CPU |
| [`30_control_systems_compared.py`](30_control_systems_compared.py) | One QPU under five control systems defined in the file: the length of an active reset and of a surface-code round, the reset's ground-state population and a data qubit's idle error | CPU, simulates |
| [`32_qutrit_second_line.py`](32_qutrit_second_line.py) | A qutrit with two named drive lines, the second on its 1-2 transition with its own Rabi rate: the two lines in the export and the 1-2 Rabi oscillation | CPU, simulates |
| [`29_waveform_envelopes.py`](29_waveform_envelopes.py) | The samples each built-in envelope plays, from `sample_waveform`, printed and plotted | CPU |
| [`33_drag_and_custom_readout.py`](33_drag_and_custom_readout.py) | A DRAG x90 built from `derivative()`, simulated with three levels (a pi/2 turn that leaks less than without DRAG), and a readout built from `probe()` and an `acquire()` window, as a backend reads them from `detail()` | CPU, simulates |
| [`neutral_atom/drive_line_slew.py`](neutral_atom/drive_line_slew.py) | A drive line that limits how fast its output may change: a square pulse refused at compile time, a Gaussian of the same area kept | CPU |
| [`neutral_atom/control_electronics.py`](neutral_atom/control_electronics.py) | An atom array's electronics as lines of one controller: the global Rydberg laser, a deflector's spots, moving tweezers and the camera, the schedule they execute and what a backend reads | CPU |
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
| [`transmon/transmon_surface17_flux_cz.py`](transmon/transmon_surface17_flux_cz.py) | A flux CZ of one `transmon_surface17` pair written as a kernel on both qudits' coupling lines, kept as a calibration definition and called by name; the same schedule and state as the library's CZ, its phase corrections, its error as a CZ from the simulation's `gate_error`, and a sweep of its named values with `rebind` | CPU, simulates |
| [`transmon/transmon_surface17_flux_cz_call.py`](transmon/transmon_surface17_flux_cz_call.py) | A flux CZ kernel kept as a calibration definition, called from a shot with `cz = system.gate("cz")`; values rebound by name | CPU |

## Run feedback and error correction

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`08_readout_and_branching.py`](08_readout_and_branching.py) | Readout and branching on a measurement result | CPU, simulates |
| [`19_classical_calls.py`](19_classical_calls.py) | Classical calls at QPU runtime: decoding with feed-forward, slack and latency reports | CPU, simulates |
| [`transmon/transmon_surface17_surface_code_cycle.py`](transmon/transmon_surface17_surface_code_cycle.py) | The timeline of one surface-code cycle | CPU |
| [`transmon/transmon_surface17_memory_gadgets.py`](transmon/transmon_surface17_memory_gadgets.py) | A distance-3 surface-code memory experiment as three pulse gadgets, the number of rounds a parameter | CPU |
| [`27_realtime_decoding.py`](27_realtime_decoding.py) | Real-time QEC decoding with a deadline and a fallback table: the syndrome extracted with cross-resonance pulses on a five-transmon chain, and a CUDA-Q QEC decoder called with CUDA-Q QEC's own functions | CUDA-Q QEC (Linux) and an NVIDIA GPU for its decoder, simulates |
| [`28_t_state_injection.py`](28_t_state_injection.py) | T-state preparation with the virtual-Z `pulse.gates.T`, tomography, a herald repeated until it succeeds, and injection into a three-qubit repetition code with cross-resonance CNOTs on a custom chain | CPU, simulates |

## Describe a QPU

For people with a device of their own. `23_define_a_qpu.py` and
`transmon/transmon_surface17_multiplexed_readout.py`, under "Bring up control
electronics", attach controllers and lines to a quantum system.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`22_runtime_qudits.py`](22_runtime_qudits.py) | One compile for every qudit: qudits bound per call, extra frequencies passed as float parameters | CPU |
| [`31_pair_level_shift.py`](31_pair_level_shift.py) | Two transmons whose pair state with both in level 2 alone is shifted (`ResidualZZ(..., levels=(2, 2))`), beside the usual residual ZZ: each pair state's phase after an idle against its closed form | CPU, simulates |

## Simulation

For people who run programs without control electronics. Examples in the
other groups simulate too, each to check what its program does: their rows
say "simulates".

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`transmon/transmon_surface17_rabi.py`](transmon/transmon_surface17_rabi.py) | Rabi drive on the 17-qubit transmon quantum system | CPU |
| [`transmon/import_scqubits_device.py`](transmon/import_scqubits_device.py) | Import a scqubits device and use its four-level spectrum | CPU, simulates with optional scqubits 5.0 |
| [`transmon/import_metal_device.py`](transmon/import_metal_device.py) | Import a Quantum Metal device from a labeled capacitance matrix | CPU, simulates with optional Quantum Metal 0.10.2 and scqubits 5.0 |
| [`transmon/transmon_surface17_evolve_gpu.py`](transmon/transmon_surface17_evolve_gpu.py) | `pulse.simulate(..., backend="gpu")` | GPU: Linux, an NVIDIA GPU and the `[cu12]` or `[cu13]` extra |
| [`transmon/transmon_surface17_full_pipeline.py`](transmon/transmon_surface17_full_pipeline.py) | Each stage of the lowering: Pulse, QOp and LLVM IR | CPU |
| [`34_driven_oscillator_with_loss.py`](34_driven_oscillator_with_loss.py) | A driven linear mode that loses photons, its photon number against the closed form, and how many levels it needs | CPU, simulates |
| [`cat/storage_mode_displacement.py`](cat/storage_mode_displacement.py) | A storage mode of 30 levels driven into a coherent state, and its photon number read out | CPU, simulates |
| [`cat/storage_mode_loss.py`](cat/storage_mode_loss.py) | Single-photon loss keeps a coherent state pure and coherent | CPU, simulates |
| [`cat/dispersive_shift.py`](cat/dispersive_shift.py) | The dispersive shift of a mode by a transmon, against an exact diagonalization | CPU, simulates |
| [`cat/stabilized_cat.py`](cat/stabilized_cat.py) | A cat held by the pump and the buffer drive on the shipped `cat_chain:1`, its code states, the same hold with the buffer left out, and `pump_fill` holding a waiting cat of `cat_chain:2` | CPU, simulates |
| [`cat/photon_number_parity.py`](cat/photon_number_parity.py) | The photon-number parity of even and odd cats read through an ancilla, and `X` as a phase change of the storage tone | CPU, simulates |
| [`neutral_atom/transition_carriers.py`](neutral_atom/transition_carriers.py) | An atom of three levels, each transition driven on a carrier of its own, against the two-level closed form | CPU, simulates |
| [`neutral_atom/decay_per_transition.py`](neutral_atom/decay_per_transition.py) | An atom's decay and dephasing stated per transition (`t1_us` and `t2_star_us` mappings), against closed forms | CPU, simulates |
| [`neutral_atom/rydberg_blockade.py`](neutral_atom/rydberg_blockade.py) | Two atoms driven at once, with and without `ResidualZZ(..., levels=(2, 2))`: the blockade | CPU, simulates |
| [`neutral_atom/van_der_waals_blockade.py`](neutral_atom/van_der_waals_blockade.py) | Two atoms at sites under one global laser, simulated by `NeutralAtomModel`: the blockade and the collective Rabi rate, against numpy | CPU, simulates |

## Extend the compiler

For people who read or change what the compiler does with a kernel.

| Example | What it shows | Runs on |
| --- | --- | --- |
| [`09_compilation_pipeline.py`](09_compilation_pipeline.py) | `pulse.compile`, `lower()` and the compiler stages | CPU |
| [`10_scheduling_comparison.py`](10_scheduling_comparison.py) | ASAP, ALAP and resource-constrained schedules side by side | CPU |
| [`18_per_kernel_schedules.py`](18_per_kernel_schedules.py) | Per-kernel ASAP and ALAP policies in a stabilizer cycle | CPU |
| [`12_error_detection.py`](12_error_detection.py) | Kernels with mistakes and the errors the compiler gives for them | CPU |
| [`custom_passes/python_pass.py`](custom_passes/python_pass.py) | A schedule check written in Python | CPU |
| [`custom_passes/cpp/`](custom_passes/cpp) | An MLIR pass plugin for `cudaq-pulse-opt --load-pass-plugin` | CPU (builds with CMake) |

Numbers 11 and 15 were removed and are not reused. The
[examples page](https://nvidia.github.io/cudaq-pulse/examples.html) of the
documentation has the same index.
