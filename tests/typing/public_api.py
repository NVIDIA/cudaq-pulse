# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Type-checked use of the public API (mypy --strict in CI; not run by pytest).

assert_type pins what users see; a wrong call is marked with the error code
mypy must report, and --warn-unused-ignores fails if it stops reporting it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, assert_type

import cudaq_pulse as pulse
import cudaq_pulse.controller as controller_module
import numpy as np
import numpy.typing as npt
from cudaq_pulse import Controller
from cudaq_pulse.classical import Bits, ClassicalFunction, Pending
from cudaq_pulse.compiler import CompileMetrics, Line, ScheduledEvent
from cudaq_pulse.controller import (
    ControllerLimitError,
    ControllerModule,
    ControllerNames,
    CouplingLine,
    DriveLine,
    ExpressionTerm,
    Shot,
    WaveformMemoryScope,
)
from cudaq_pulse.ops import Waveform
from cudaq_pulse.quantum_systems import (
    Amplifier,
    Coupling,
    DispersiveReadout,
    DragPulse,
    Drive,
    FluxCZ,
    MicrowaveDrive,
    PhysicalQudit,
    Readout,
    ReadoutCrosstalk,
    ReadoutPulse,
    ResidualZZ,
    VirtualZ,
)
from cudaq_pulse.quantum_systems.cat import CatModel, pump_fill
from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout, NeutralAtomModel
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS, transmon_surface17_flux_cz
from cudaq_pulse.quantum_systems.tuning import CouplingPoint, ExchangeControl, FluxTuning, Table
from cudaq_pulse.runtime._expectations import CodeState
from cudaq_pulse.summary import summary
from cudaq_pulse.systems import cat_chain
from matplotlib.figure import Figure

wave = pulse.ops.gaussian(40, 0.1, 10.0)
pulse.ops.gaussian(40, 0.1)  # type: ignore[call-overload]
pulse.ops.drag(40, 0.1, 10.0)  # type: ignore[call-overload]
pulse.ops.gaussian(40, area=1.0)  # type: ignore[call-overload]
assert_type(wave, Waveform)
assert_type(pulse.ops.wf_scale(wave, 0.5), Waveform)
pulse.ops.wf_scale(0.5, wave)  # type: ignore[arg-type]
pulse.ops.wf_scale(waveform=wave, scalar=0.5)  # type: ignore[call-arg]
assert_type(pulse.ops.wf_add(wave, wave), Waveform)

dev = pulse.quantum_system("transmon_surface17")
assert_type(dev, pulse.QuantumSystem)
assert_type(pulse.quantum_system("transmon_surface17"), pulse.QuantumSystem)
assert_type(transmon_surface17_flux_cz(), str)
dev.replace(mlir_definitions={"cz": transmon_surface17_flux_cz()})
assert_type(
    pulse.quantum_system("transmon_surface17", layout=[4, 5], clock_ghz=1.0), pulse.QuantumSystem
)
assert_type(pulse.QuantumSystem.from_dict(dev.as_dict()), pulse.QuantumSystem)
assert_type(pulse.QuantumSystem.load("qpu.json"), pulse.QuantumSystem)
assert_type(dev.mlir_definitions, Mapping[str, str])
# A quantum system with other calibration definitions, by name.
assert_type(dev.replace(mlir_definitions={"x": "module {}"}), pulse.QuantumSystem)
assert_type(dev.replace(mlir_definitions={**dev.mlir_definitions}), pulse.QuantumSystem)
dev.replace(mlir_definitions=["x"])  # type: ignore[arg-type]


# A definition written as a kernel, beside definitions as text.
@pulse.kernel
def x_gate(amplitude: float, q: pulse.Qudit) -> None:
    pulse.ops.drive(pulse.ops.get_drive_line(q), pulse.ops.square(40, amplitude))


assert_type(dev.replace(mlir_definitions={"x": x_gate}), pulse.QuantumSystem)


# A kernel calls a definition by name: its qudits, then its values by keyword.
@pulse.kernel
def calls_x(q: pulse.Qudit, amplitude: float) -> None:
    pulse.ops.call("x", q, amplitude=amplitude)
    pulse.ops.call("x", q, amplitude=0.2, length=40)
    pulse.ops.call(q, amplitude=0.2)  # type: ignore[arg-type]
    pulse.ops.call("x", q, amplitude="high")  # type: ignore[arg-type]


# A definition bound to a Python name: the kernel calls it as a function, its
# qudits, then its values (floats, int lengths, or times) by keyword.
x_stored = dev.replace(mlir_definitions={"x": x_gate}).gate("x")
assert_type(x_stored.name, str)
dev.gate(3)  # type: ignore[arg-type]


@pulse.kernel
def calls_stored(q: pulse.Qudit, amplitude: float) -> None:
    x_stored(q, amplitude=amplitude)
    x_stored(q, amplitude=0.2, length=40, width=8 * pulse.ns)
    x_stored(q, amplitude="high")  # type: ignore[arg-type]


assert_type(
    dev.replace(mlir_definitions={**dev.mlir_definitions, "x": x_gate, "y": "module {}"}),
    pulse.QuantumSystem,
)
dev.replace(mlir_definitions={"x": 3})  # type: ignore[dict-item]
pulse.quantum_system({"name": "transmon_surface17"})  # type: ignore[arg-type]
pulse.quantum_system("transmon_surface17", [4, 5])  # type: ignore[call-arg, arg-type]
assert_type(dev.qudits[0], pulse.Qudit)
assert_type(dev.qudits[0:2], pulse.Register)
assert_type(dev.qudits[[0, 1]], pulse.Register)
assert_type(dev.qudits[0:2][0], pulse.Qudit)
# A qudit's frequencies are read-only float64 arrays, not Any.
assert_type(dev.qudit_freq, npt.NDArray[np.float64])
assert_type(dev.transition_freq, npt.NDArray[np.float64])


@pulse.kernel
def rabi(q: pulse.Qudit, amp: float) -> None:
    pass


@pulse.kernel
def chevron(q: pulse.Qudit, amplitude: float, detuning_hz: float) -> None:
    pass


@pulse.kernel
def pulse_pair(q: pulse.Qudit, amplitudes: list[float]) -> None:
    pass


@pulse.kernel
def partly(q: pulse.Qudit, samples) -> None:  # type: ignore[no-untyped-def]
    pass


@pulse.kernel
def untyped(q, amplitude):  # type: ignore[no-untyped-def]
    pass


@pulse.kernel(cache_size=4)
def idle(q: pulse.Qudit) -> None:
    pass


# A kernel keeps the signature of its function: calls are checked against it.
kernels: list[pulse.Kernel[...]] = [rabi, idle]
assert_type(rabi.cache_info().size, int)
rabi(dev.qudits[0])  # type: ignore[call-arg]
rabi(dev.qudits[0], 0.5, 1)  # type: ignore[call-arg]
rabi(dev.qudits[0], amp="high")  # type: ignore[arg-type]
rabi.lower(dev.qudits[0], ampl=0.5)  # type: ignore[call-arg]


@pulse.kernel
def spread(tau: float, *qudits: pulse.Qudit, amp: float = 0.1) -> None:
    pass


@pulse.kernel(unroll_threshold=0)
def periodic(q: pulse.Qudit) -> None:
    for _ in range(3):
        pulse.round_period(72)
        pulse.round_period(36 * pulse.ns)
        pulse.round_period(72.0)  # type: ignore[arg-type]


spread(1.0)
spread(1.0, *dev.qudits[0:3], amp=0.2)
assert_type(spread.lower(1.0, dev.qudits[0], dev.qudits[1]), pulse.ScheduledKernel)
spread(1.0, dev.qudits[0:2])  # type: ignore[arg-type]

lowered = rabi.lower(dev.qudits[0], 0.5)
assert_type(lowered, pulse.ScheduledKernel)
assert_type(lowered.mlir(), str)
assert_type(lowered.mlir("llvm"), str)
assert_type(lowered.metrics, CompileMetrics)
assert_type(lowered.schedule, Sequence[ScheduledEvent])
assert_type(lowered.lines, tuple[Line, ...])
assert_type(lowered.lines[0].qudits, tuple[int, ...])
assert_type(lowered.lines[0].controller, int | None)
assert_type(lowered.lines[0].output_qudits, tuple[int, ...] | None)
lowered.lines[0].role = "readout"  # type: ignore[misc]
assert_type(lowered.arguments, tuple[float, ...])
assert_type(summary(lowered), dict[str, Any])
summary(lowered, 1)  # type: ignore[call-overload]
assert_type(ControllerLimitError(["a limit"]).exceeded, tuple[dict[str, Any], ...])
pulse.viz.save_schedule(lowered, Path("schedule.png"))
pulse.viz.save_schedule(lowered, "schedule.png", dpi=300)  # type: ignore[call-arg]

compiled = pulse.compile(rabi, schedule="asap", quantum_system=dev)
compiled_kernels: list[pulse.CompiledKernel[...]] = [compiled]
assert_type(compiled.lower(dev.qudits[0], 0.5), pulse.ScheduledKernel)
assert_type(summary(compiled, dev.qudits[0], 0.5), dict[str, Any])
summary(compiled, dev.qudits[0])  # type: ignore[call-overload]
compiled(dev.qudits[0])  # type: ignore[call-arg]
assert_type(compiled.parameters, tuple[str, ...])
assert_type(compiled.metrics, CompileMetrics)
assert_type(compiled.schedule, Sequence[ScheduledEvent])
assert_type(compiled.timeline(), Figure)
pulse.compile(rabi, schedule=1)  # type: ignore[arg-type]

# Loaded lazily at runtime, but fully typed for checkers.
assert_type(pulse.simulate(lowered, shots_count=10), pulse.SimulationResult)
# One shot's time on the device.
assert_type(lowered.shot_duration(), pulse.Time)
assert_type(lowered.shot_duration(reset=200 * pulse.us), pulse.Time)
assert_type(lowered.shot_duration(reset="relax", residual=1e-3), pulse.Time)
lowered.shot_duration(residual="low")  # type: ignore[arg-type]
assert_type(pulse.Controller(shot=pulse.controller.Shot(overhead=2 * pulse.us)).shot, Shot | None)
assert_type(pulse.controller.Shot(period=1 * pulse.us).period, float | pulse.Time | None)
# Every module has a generic one, which binds a call's new values.
assert_type(lowered.generic, pulse.ScheduledKernel)
assert_type(pulse.simulate(lowered.generic, 0.7), pulse.SimulationResult)
# Readout errors by qudit for one simulation, and each shot's true levels.
modelled = pulse.simulate(lowered, readout={0: [[0.9, 0.1], [0.2, 0.8]]}, shots_count=10, iq=True)
assert_type(modelled.true_records, npt.NDArray[np.int64] | None)
assert_type(modelled.iq, npt.NDArray[np.complex128])
assert_type(modelled.iq_trace(0), npt.NDArray[np.complex64])
assert_type(modelled.iq_trace(modelled.measurements[0]), npt.NDArray[np.complex64])
modelled.iq_trace("0")  # type: ignore[arg-type]
assert_type(lowered.generic.bind([0.7]), pulse.ScheduledKernel)
# A program's values are rebound by name, the schedule kept.
assert_type(lowered.rebind({"amp": 0.7}), pulse.ScheduledKernel)
lowered.rebind([0.7])  # type: ignore[arg-type]
# A loaded program's gates are given new definitions by name, as a new program.
assert_type(lowered.rebind_definitions({"x": "module {}"}), pulse.ScheduledKernel)
lowered.rebind_definitions(["x"])  # type: ignore[arg-type]
# Whether a call's values or new line delays scheduled the program again, read-only.
assert_type(lowered.rescheduled, bool)
lowered.rescheduled = False  # type: ignore[misc]
assert_type(lowered.rescheduled_for_line_delays, bool)
lowered.rescheduled_for_line_delays = False  # type: ignore[misc]
# Times take units or numbers of ns.
assert_type(pulse.simulate(lowered, t_end=40 * pulse.ns, dt_ns=0.5), pulse.SimulationResult)
assert_type(pulse.simulate(rabi, dev.qudits[0], 0.5), pulse.SimulationResult)
assert_type(pulse.simulate(compiled, dev.qudits[0], 0.5), pulse.SimulationResult)
simulated = pulse.simulate(lowered, shots_count=10)
# What one run does, seen from the tones: read from the result.
assert_type(simulated.gate_error(pulse.gates.X), float)
assert_type(simulated.gate_error(np.eye(2)), float)
assert_type(simulated.leakage(), float)
assert_type(simulated.pauli_error(pulse.gates.X), dict[str, float])
# What simulate returns follows its arguments: a SimulationResult where each
# has its parameter's type, a SweepResult where an array, or a list of
# numbers, stands for a float (or an array of lists for a list[float]).
qubit = dev.qudits[0]
amplitudes = np.linspace(0.0, 0.4, 5)
assert_type(pulse.simulate(rabi, qubit, 0.5), pulse.SimulationResult)
assert_type(pulse.simulate(rabi, qubit, amplitudes), pulse.SweepResult)
assert_type(pulse.simulate(rabi, qubit, [0.1, 0.2]), pulse.SweepResult)
assert_type(pulse.simulate(compiled, qubit, amplitudes, seed=3), pulse.SweepResult)
assert_type(pulse.simulate(chevron, qubit, 0.1, 2e6), pulse.SimulationResult)
assert_type(pulse.simulate(chevron, qubit, 0.1, amplitudes), pulse.SweepResult)
assert_type(pulse.simulate(chevron, qubit, amplitudes[:, None], amplitudes), pulse.SweepResult)
assert_type(pulse.simulate(pulse_pair, qubit, [0.1, 0.2]), pulse.SimulationResult)
assert_type(pulse.simulate(pulse_pair, qubit, np.ones((3, 2))), pulse.SweepResult)
assert_type(pulse.simulate(spread, 40.0, qubit, qubit), pulse.SimulationResult)
assert_type(pulse.simulate(spread, amplitudes, qubit, qubit), pulse.SweepResult)
assert_type(pulse.simulate(lowered.generic, 0.7), pulse.SimulationResult)
assert_type(pulse.simulate(lowered.generic, amplitudes), pulse.SweepResult)
# The typed signature takes a kernel's arguments by position only, so a
# misspelled option is an error rather than a kernel argument; naming a
# kernel argument still runs, untyped.
pulse.simulate(rabi, qubit, shots=100)  # type: ignore[call-overload]
pulse.simulate(rabi, qubit, amplitude=0.16)  # type: ignore[call-overload]
# A parameter without an annotation takes any value as one value, an array
# included: the call is one simulation. Its type is Any, which both
# overloads accept, so mypy answers Any (pyright takes the first overload,
# SimulationResult).
assert_type(pulse.simulate(partly, qubit, amplitudes), Any)
# A kernel with no annotation at all is untyped to mypy: Any.
assert_type(pulse.simulate(untyped, qubit, 0.5), Any)
sweep = pulse.simulate(rabi, qubit, amplitudes)
assert_type(sweep.shape, tuple[int, ...])
assert_type(sweep.level_population(1), npt.NDArray[np.float64])
assert_type(sweep.level_populations(), npt.NDArray[np.float64])
assert_type(sweep.gate_error(pulse.gates.X), npt.NDArray[np.float64])
assert_type(sweep.pauli_error(pulse.gates.X), dict[str, npt.NDArray[np.float64]])
assert_type(sweep.density_matrix, npt.NDArray[np.complex128])
# A type does not say how many dimensions a sweep has: an int is typed as it
# reads a sweep of one dimension, a member; a slice, a list, an array, None
# and ... take a sweep; a tuple, and iterating, either.
assert_type(sweep[0], pulse.SimulationResult)
assert_type(sweep[np.int64(0)], pulse.SimulationResult)
assert_type(sweep[1:], pulse.SweepResult)
assert_type(sweep[[1, 0]], pulse.SweepResult)
assert_type(sweep[amplitudes > 0.1], pulse.SweepResult)
assert_type(sweep[...], pulse.SweepResult)
assert_type(sweep[None], pulse.SweepResult)
assert_type(sweep[0, 1], pulse.SimulationResult | pulse.SweepResult)
assert_type(sweep[0, 1:], pulse.SimulationResult | pulse.SweepResult)
sweep["amplitude"]  # type: ignore[call-overload]
sweep[0.5]  # type: ignore[call-overload]
for member in sweep:
    assert_type(member, pulse.SimulationResult | pulse.SweepResult)
assert_type(sweep[0].level_population(1), float)
# Every reader of a member reads the sweep, as an array over its shape.
assert_type(sweep.records, npt.NDArray[Any])
assert_type(sweep.true_records, npt.NDArray[Any])
assert_type(sweep.times_ns, npt.NDArray[np.float64])
assert_type(sweep.acceptance, npt.NDArray[np.float64])
assert_type(sweep.measurements, npt.NDArray[Any])
assert_type(sweep.branches, npt.NDArray[np.object_])
assert_type(sweep.code_state(), npt.NDArray[np.object_])
assert_type(sweep.code_state(qubit), npt.NDArray[np.object_])
assert_type(sweep.iq, npt.NDArray[Any])
assert_type(sweep.iq_trace(0), npt.NDArray[Any])
sweep.iq_trace("0")  # type: ignore[arg-type]
# What follows the kernel's return is an array, or a dict of arrays for a
# kernel that returns a dict.
assert_type(sweep.returned, npt.NDArray[Any] | dict[Any, Any])
assert_type(sweep.errors, npt.NDArray[Any] | dict[Any, Any])
assert_type(sweep.counts, npt.NDArray[Any] | dict[Any, Any])
assert_type(sweep.postselect(lambda branch: branch.levels[0] == 0), pulse.SweepResult)
sweep.postselect("levels")  # type: ignore[arg-type]
# A reader the members do not have is an error, not Any.
sweep.level_populaton(1)  # type: ignore[attr-defined]
_missing = sweep.record  # type: ignore[attr-defined]
kept = simulated.postselect(lambda branch: branch.levels[0] == 0)
assert_type(kept, pulse.SimulationResult)
assert_type(kept.acceptance, float)
simulated.postselect(lambda branch: branch.answers("decode")[-1])
# What the kernel returned, for all shots: read-only, shaped as the return.
assert_type(simulated.returned, Any)
simulated.returned = None  # type: ignore[misc]
# The state of the code space a qudit encodes, with its leakage probability.
assert_type(simulated.code_state(), CodeState)
assert_type(simulated.code_state().leakage, float)
assert_type(simulated.code_state().density_matrix, Any)
# A name a result does not hold is an error, also beside the name it reads lazily.
_ = simulated.rounds  # type: ignore[attr-defined]


def two_arguments(branch: object, extra: int) -> bool:
    return True


simulated.postselect(two_arguments)  # type: ignore[arg-type]


# pulse.classical is a module at run time; checkers see a callable decorator,
# and a classical function keeps the signature of its body.
@pulse.classical(max_latency_ns=400, link="gpu")
def decode(syndrome: Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=10)
def _scale(x: list[float], k: float) -> tuple[list[float], float]:
    return [k * v for v in x], k


@pulse.classical.external(max_latency_ns=10)
def table(index: pulse.Length[Bits, 2]) -> float:
    return float()


@pulse.classical.external(max_latency_ns=10)
def decode_surface(
    syndrome: pulse.Length[pulse.Bits, 8],
    counts: pulse.Length[list[int], 2],
) -> tuple[float, pulse.Length[pulse.Bits, 2]]:
    return (float(), pulse.Bits())


@pulse.classical.external(max_latency_ns=10)
def _halves(syndrome: pulse.Bits) -> tuple[float, pulse.Bits]:
    return (float(), syndrome[:2])


assert_type(pulse.Bits(), list[int])
assert_type(decode_surface.submit([1] * 8, [3, 4]).result(), tuple[float, list[int]])
assert_type(_halves.submit([0, 1, 1]).result(), tuple[float, list[int]])


def _double(x: float) -> float:
    return 2 * x


decode_as: ClassicalFunction[[Bits], bool] = decode
table_as: ClassicalFunction[[Bits], float] = table
double_as: ClassicalFunction[[float], float] = pulse.classical(_double, max_latency_ns=1.0)
double_too: ClassicalFunction[[float], float] = pulse.classical.function(_double, max_latency_ns=1)
mismatched: ClassicalFunction[[float], bool] = decode  # type: ignore[assignment]
assert_type(decode.submit([1]), Pending[bool])
assert_type(decode.submit([1]).result(), bool)
assert_type(decode.submit([1]).result(timeout=350 * pulse.ns), tuple[bool, bool])
assert_type(decode.submit([1]).result(timeout=700), tuple[bool, bool])
assert_type(_scale.submit([1.0], 2.0).result(), tuple[list[float], float])
assert_type(_scale.submit([1.0], 2.0).result(timeout=9), tuple[bool, list[float], float])
scale_3: ClassicalFunction[[list[float], float], tuple[list[float], float]] = _scale.specialize(x=3)
assert_type(_scale.specialize(x=3).submit([1.0], 2.0).result(), tuple[list[float], float])
assert_type(table.submit([0, 1]).result(), float)
assert_type(pulse.classical.random_index(4), ClassicalFunction[[], int])
assert_type(pulse.classical.dispatch_key("decode"), int)
functions: list[ClassicalFunction[..., Any]] = [decode, _scale, table]
decode.submit(0.5)  # type: ignore[arg-type]
decode.submit([1], [0])  # type: ignore[call-arg]
_scale.submit([1.0], k="x")  # type: ignore[arg-type]
pulse.classical(max_latency_ns="soon")  # type: ignore[call-overload]
pulse.classical(_double)  # type: ignore[call-overload]
pulse.classical(_double, max_latency_ns=1, lengths=3)  # type: ignore[call-overload]  # remnant-ok
pulse.classical.external(max_latency_ns=1, args=())  # type: ignore[call-arg]  # remnant-ok

# pulse.controller is a module and the loader of controller descriptions.
box = pulse.controller("reference.controller", drive_lines=[0, 1])
assert_type(box, pulse.Controller)
assert_type(pulse.Controller(instruction_cycles=2), Controller)
assert_type(pulse.controller.FORMAT, str)
assert_type(ExpressionTerm("select"), ExpressionTerm)
assert_type(pulse.controller.evaluate_expression({"const": 1.0}), float | int | bool)
assert_type(pulse.controller.unroll({"format": "cudaq-pulse.controller/2"}), dict[str, Any])
assert_type(
    pulse.controller.sample_waveform({}, 40, samples_per_cycle=2.5), npt.NDArray[np.complex128]
)
assert_type(pulse.controller.sample_waveform({}, 40).real, npt.NDArray[np.float64])
assert_type(pulse.controller.export(lowered, version=2), dict[str, Any])
assert_type(pulse.controller.shape_known({}), bool)
assert_type(pulse.controller.shape_known(None), bool)
assert_type(pulse.controller.WaveformMemoryScope("program"), WaveformMemoryScope)
pulse.controller.sample_waveform({}, 40, samples_per_cycles=2)  # type: ignore[call-arg]
# The module is what checkers take pulse.controller to be, but for the call.
module_names: ControllerNames = controller_module
declared: ControllerNames = pulse.controller
assert_type(pulse.controller, ControllerModule)
control = pulse.ControlSystem(controllers=[box], links={"feedback": pulse.Link(controllers=[box])})
assert_type(control.controllers, Sequence[pulse.Controller])
delayed = pulse.Controller(
    drive_lines=[pulse.controller.DriveLine(0, delay_ns=2 * pulse.ns), 1],
    readout_lines=[pulse.controller.ReadoutLine(0, delay_ns=1.5)],
)
assert_type(delayed.drive_lines, Sequence[DriveLine | int])
feedline = pulse.controller.ReadoutLine([0, 1, 2, 3], delay_ns=12.0, max_concurrent_tones=4)
assert_type(feedline.qudits, tuple[int, ...])
assert_type(feedline.max_concurrent_tones, int)
assert_type(pulse.controller.DriveLine(range(4)).qudits, tuple[int, ...])
pulse.controller.ReadoutLine([0, 1], 12.0, 2)  # type: ignore[call-arg]
tuned = pulse.Controller().with_coupling_lines(
    [
        pulse.controller.CouplingLine(0, amplitude_per_volt=0.52),
        pulse.controller.CouplingLine((1, 2), delay_ns=2.0),
        pulse.controller.CouplingLine([3, 4, 5], max_volts=1.0),
    ]
)
assert_type(tuned, pulse.Controller)
assert_type(tuned.coupling_lines, tuple[CouplingLine, ...])
assert_type(
    pulse.Controller(clock_ghz=1.0, coupling_lines=(pulse.controller.CouplingLine(0),)),
    pulse.Controller,
)
assert_type(pulse.controller.CouplingLine(0).qudits, tuple[int, ...])
assert_type(pulse.controller.CouplingLine(0).amplitude_per_volt, float | None)
assert_type(pulse.controller.CouplingLine(0).max_volts, float | None)
pulse.controller.CouplingLine(0, 0.52)  # type: ignore[call-arg]
pulse.ControlSystem(line_delays_ns={("drive", 0): 1.5})  # type: ignore[call-arg]
pulse.Link(fixed_ns=100 * pulse.ns, feedback_ns=20.0, per_controller=True)
assert_type(box.supports_capability(pulse.Capability.BRANCH), bool)
cores = pulse.Processor(
    links=("feedback",),
    cycles_per_op=pulse.controller.OpCycles(div=20),
    unsupported=[pulse.controller.OpClass.TRIG],
)
assert_type(cores.cycles_per_op.div, int)
pulse.Processor(cycles_per_op={"div": 20})  # type: ignore[arg-type]
pulse.controller.OpCycles(dvi=20)  # type: ignore[call-arg]
assert_type(pulse.controller.OpCounts(add=2).total, int)
assert_type(cores.max_ops_total, int | None)
assert_type(cores.dispatch_keys, Mapping[str, int])
assert_type(pulse.Controller(processors=[cores]).processors, Sequence[pulse.Processor])
qpu = pulse.quantum_system("transmon_surface17", control_system=control)
assert_type(qpu.control_system, pulse.ControlSystem | None)
assert_type(qpu.as_dict(), dict[str, Any])
pulse.compile(rabi, quantum_system=qpu, control_system=control)
pulse.compile(rabi, quantum_system=qpu, control_system=box)
pulse.controller(3)  # type: ignore[arg-type]

readout = DispersiveReadout(frequency_hz=7.0e9, linewidth_hz=1.0e6)
assert_type(readout.frequency_hz, float | None)
assert_type(readout.efficiency, float | None)
chained = DispersiveReadout(
    loss_db=1.0, amplifiers=[Amplifier(gain_db=20.0, noise_temperature_k=0.3)]
)
assert_type(chained.amplifiers, tuple[Amplifier, ...])
assert_type(chained.amplifiers[0].gain_db, float)
Amplifier(20.0, 0.3)  # type: ignore[call-arg]
assert_type(readout.confusion, tuple[tuple[float, ...], ...] | None)
DispersiveReadout(confusion=[[0.98, 0.02], [0.1, 0.9]])
assert_type(readout.replace(linewidth_hz=2.0e6), DispersiveReadout)
DispersiveReadout(7.0e9)  # type: ignore[call-arg]
DispersiveReadout(photon_number=4.0)  # type: ignore[call-arg]
assert_type(readout.photons_at_unit_amplitude, float | None)
DispersiveReadout(photons_at_unit_amplitude=1600.0)
ReadoutPulse(amplitude=0.05, photon_number=4.0)  # type: ignore[arg-type]
readout.linewidth_hz = 2.0e6  # type: ignore[misc]
imaged = FluorescenceReadout(error_1to0=0.01, error_0to1=0.002)
assert_type(imaged.error_1to0, float)
assert_type(imaged.replace(error_0to1=0.0), FluorescenceReadout)
FluorescenceReadout(0.01)  # type: ignore[call-arg]
imaged.error_1to0 = 0.0  # type: ignore[misc]
atoms_model = NeutralAtomModel(c6_hz_um6=862.69e9)
assert_type(atoms_model.c6_hz_um6, float)
assert_type(atoms_model.interaction_hz(5.0), float)
assert_type(atoms_model.blockade_radius_um(1.0e6), float)
atoms_model.c6_hz_um6 = 1.0  # type: ignore[misc]
cats_model = CatModel(cats={0: 1}, photons=4.0, levels={0: 20}, buffer="eliminated")
assert_type(cats_model.cats, Mapping[int, int])
assert_type(cats_model.photons, float | Mapping[int, float])
assert_type(cats_model.dense_up_to, int)
assert_type(cats_model.buffer, str)
assert_type(cats_model.alpha(0), float)
assert_type(cat_chain(2), pulse.QuantumSystem)
assert_type(pump_fill(cat_chain(2)), pulse.Kernel[...])
assert_type(pump_fill(cat_chain(2), pump=0.5), pulse.Kernel[...])
# The shipped quantum systems are functions in pulse.systems, and not in
# pulse.quantum_systems, which holds their parts.
assert_type(pulse.systems.transmon_surface17(), pulse.QuantumSystem)
assert_type(pulse.systems.transmon_surface17(calibration=None), pulse.QuantumSystem)
assert_type(pulse.systems.transmon_lattice(4), pulse.QuantumSystem)
assert_type(pulse.systems.transmon_lattice(4, topology="ring"), pulse.QuantumSystem)
assert_type(pulse.systems.cat_chain(3), pulse.QuantumSystem)
assert_type(pulse.systems.atom_array(16, grid=True), pulse.QuantumSystem)
assert_type(pulse.systems.available_quantum_systems(), list[str])
pulse.systems.register_quantum_system("pair", lambda arg: dev)
pulse.systems.transmon_lattice(4, base_frequency_hz=5.0e9)  # type: ignore[call-arg]
pulse.quantum_systems.cat_chain(3)  # type: ignore[attr-defined]
pulse.quantum_systems.transmon_surface17()  # type: ignore[attr-defined]
cats_model.photons = 1.0  # type: ignore[misc]
MicrowaveDrive(x_amplitude=0.2)  # type: ignore[call-arg]
assert_type(Drive(amplitude_scale_rad_per_ns=0.2).amplitude_scale_rad_per_ns, float | None)
assert_type(MicrowaveDrive().replace(amplitude_scale_rad_per_ns=0.2), MicrowaveDrive)
Drive(0.2)  # type: ignore[call-arg]

# A qudit's tuned pulses are its calibrations, by gate; get_calibration gives
# each as the type of its gate, on the qudit, a handle or a kernel's line.
x = DragPulse(duration_ns=40.0, sigma_ns=10.0)
assert_type(x.amplitude, float | None)
assert_type(x.replace(amplitude=0.1), DragPulse)
DragPulse(duration_ns=40.0)  # type: ignore[call-arg]
qudit = PhysicalQudit(
    0,
    5.0e9,
    50.0,
    30.0,
    anharmonicity_hz=-2.0e8,
    drive=MicrowaveDrive(amplitude_scale_rad_per_ns=0.2),
    readout=readout,
    calibrations={pulse.gates.X: x, pulse.gates.READOUT: ReadoutPulse(duration_ns=300.0)},
    metadata={"fridge": "B"},
)
assert_type(qudit.readout, Readout | None)
assert_type(qudit.metadata, Mapping[str, Any])
assert_type(qudit.get_calibration(pulse.gates.X), DragPulse)
assert_type(qudit.get_calibration(pulse.gates.Y90, transition=(1, 2)), DragPulse)
assert_type(qudit.get_calibration(pulse.gates.READOUT), ReadoutPulse)
assert_type(qudit.get_calibration(pulse.gates.T), VirtualZ)
assert_type(qudit.get_calibration(pulse.gates.S, transition=(1, 2)), VirtualZ)
t = qpu.qudits[0].get_calibration(pulse.gates.T)
assert_type(t, VirtualZ)
assert_type(t.phase_rad, float)
assert_type(t.replace(phase_rad=-t.phase_rad), VirtualZ)
VirtualZ()  # type: ignore[call-arg]
assert_type(qudit.replace(label="Q0"), PhysicalQudit)
assert_type(qudit.frequency_hz + 1.0e6, float)
PhysicalQudit(0, None, 50.0, 30.0)
assert_type(pulse.quantum_systems.Offset(1.5e8) + 1.0, float)
assert_type(pulse.quantum_systems.Offset(1.5e8) < pulse.quantum_systems.Offset(2.0e8), bool)
PhysicalQudit(1, pulse.quantum_systems.Offset(1.5e8), 50.0, 30.0)
assert_type(qpu.frequency_frame, str)
assert_type(qpu.sites, tuple[tuple[float, ...], ...])
assert_type(qpu.zones, Mapping[str, frozenset[int]])
assert_type(PhysicalQudit(0, None, 0.0, 0.0, site=3).site, int | None)
pulse.quantum_system(
    name="zoned",
    qudits={0: PhysicalQudit(0, None, 0.0, 0.0, site=0)},
    sites=[(0.0, 0.0), (4.0, 0.0)],
    zones={"entangling": range(1, 2)},
)
assert_type(qpu.qudits[0].get_calibration(pulse.gates.X90), DragPulse)
gate: pulse.gates.Gate = pulse.gates.CZ


def any_gate(which: pulse.gates.Gate) -> None:
    assert_type(qudit.get_calibration(which), DragPulse | VirtualZ | ReadoutPulse)


# A coupling gives its qudits and strength (None: not measured yet), and its
# CZ calibration is one object of typed fields; leaving a required field out,
# or giving one it does not have, is a type error.
cz = FluxCZ(duration_ns=98.0, buffer_ns=15.0, interaction_frequency_hz=4.4e9)
assert_type(cz.duration_ns, float)
assert_type(cz.interaction_frequency_hz, float | None)
FluxCZ(duration_ns=98.0, fidelity=0.99)  # type: ignore[call-arg]
FluxCZ()  # type: ignore[call-arg]
edge = Coupling((0, 1), 5.7e6, calibrations={pulse.gates.CZ: cz})
assert_type(edge.qudits, tuple[int, ...])
assert_type(edge.strength_hz, float | None)
assert_type(edge.get_calibration(pulse.gates.CZ), FluxCZ)
assert_type(qpu.coupling(qpu.qudits[13], qpu.qudits[0]), Coupling)
Coupling((0, 1), None)
Coupling((0, 1))  # type: ignore[call-arg]
Coupling((0, 1), 5.7e6, gate=cz)  # type: ignore[call-arg]
# A coupling may state its own operator: a callable of the two qudits'
# lowering operators.
pumped = Coupling((0, 1), 2.0e6, operator=lambda a, b: a @ a @ b.conj().T)
assert_type(pumped.operator, Callable[[Any, Any], Any] | None)
assert_type(edge.operator, Callable[[Any, Any], Any] | None)
zz = ResidualZZ((0, 1), 1.5e4)
assert_type(zz.rate_hz, float)
ResidualZZ((0, 1), 1.5e4, zz_coupling=0.5)  # type: ignore[call-arg]
crosstalk = ReadoutCrosstalk(resonator_of=14, qudit=4, chi_hz=-20e3)
assert_type(crosstalk.chi_hz, float | tuple[float, ...])
ReadoutCrosstalk(14, 4, (-20e3, -26e3))
pair = pulse.quantum_system(
    name="pair",
    qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.5e8)},
    couplings=[edge],
    residual_zz=[zz],
)
pulse.quantum_system(name="pair", crosstalk=[zz])  # type: ignore[call-arg]
assert_type(CZ_LAYERS, tuple[tuple[tuple[int, int], ...], ...])
assert_type(pair.coupling_map, list[tuple[int, ...]])
assert_type(pair.coupling(pair.qudits[0], pair.qudits[1]), Coupling)
pulse.quantum_system(name="pair", architecture="transmon")  # type: ignore[call-arg]
flux = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.5)
exchange = ExchangeControl(unit="volt", amplitudes=(0.0, 1.0), exchange_hz=(1e6, 2e6))


def linear(amplitude: float) -> float:
    return 5.0e9 - 2.0e8 * amplitude


tuned_qudit = PhysicalQudit(0, 5.0e9, 50.0, 30.0, tuning=flux)
assert_type(tuned_qudit, PhysicalQudit)
assert_type(tuned_qudit.tuning, Callable[[Any], Any] | None)
assert_type(PhysicalQudit(1, 5.0e9, 50.0, 30.0, tuning=linear).replace(tuning=None), PhysicalQudit)
controlled = Coupling((0, 1), 1e6, control=exchange)
assert_type(controlled.control, Callable[[Any], Any] | None)
assert_type(Coupling((0, 1), 1e6, charge_coupling_hz=3e6).charge_coupling_hz, float | None)
assert_type(PhysicalQudit(0, 5.0e9, 50.0, 30.0, linear), PhysicalQudit)
assert_type(Coupling((0, 1), 1e6, {}, None, exchange), Coupling)
assert_type(Coupling([0, 1], 1e6, {}, None, None, 3e6), Coupling)
PhysicalQudit(0, 5.0e9, 50.0, 30.0, None, -2e8)  # type: ignore[call-arg]
assert_type(flux(0.1), tuple[Any, Any])
assert_type(exchange.at(0.1), CouplingPoint)
assert_type(Table((0.0, 1.0), (1e6, 2e6))(0.5), Any)
assert_type(flux.frequency_at(0.1), Any)
PhysicalQudit(0, 5.0e9, 50.0, 30.0, tuning=3)  # type: ignore[arg-type]
pulse.quantum_system("transmon_lattice:3", tunings={0: flux})  # type: ignore[call-arg]


# Control hardware composed from parts (pulse.electronics).
class TypedCore(pulse.electronics.Component):
    sequencer = pulse.electronics.Sequencer(0.3, reference=pulse.electronics.Reference(0.1))
    tones = pulse.electronics.Tones(4)
    out = pulse.electronics.Output(
        sequencer,
        (pulse.electronics.DAC(2.4, grid_samples=16),),
        tones,
        pulse.electronics.Memory(64),
    )


typed_core = TypedCore(tones=pulse.electronics.Tones(8))
assert_type(typed_core.tones[1], pulse.electronics.Port)
assert_type(
    pulse.electronics.replace(typed_core, lambda c: c.tones, pulse.electronics.Tones(16)), TypedCore
)
typed_line = pulse.electronics.Line(
    typed_core.out,
    pulse.electronics.Cable(20.0, loss_db=2),
    pulse.electronics.QuantumElement(0).drive,
)
assert_type(typed_line.delay_ns, float)
assert_type(typed_line.element, int)
typed_fine = pulse.electronics.Output(
    TypedCore.sequencer,
    (pulse.electronics.DAC(2.4),),
    TypedCore.tones,
    pulse.electronics.Memory(64),
    pulse.electronics.FineDelay(0.5, 4.0),
)
assert_type(typed_fine.fine_delay, pulse.electronics.FineDelay | None)
typed_electronics = pulse.electronics.System(parts={"core": typed_core}, lines=[typed_line])
assert_type(typed_electronics.control_system, pulse.ControlSystem)
assert_type(typed_electronics.explain(), str)
pulse.electronics.Tones("4")  # type: ignore[arg-type]
pulse.electronics.Line(typed_core.out, typed_core.tones, pulse.electronics.QuantumElement(0).drive)  # type: ignore[arg-type]
