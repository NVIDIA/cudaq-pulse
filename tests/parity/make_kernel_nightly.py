# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate seeded kernels and Python recording, export and CPU simulation references."""

from __future__ import annotations

import argparse
import random
import runpy
from dataclasses import dataclass, replace
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import canonical_bytes, export
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import Parameter
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder

from tests.export_v2.plugin import canonical

# The first four cases cover every variant. Limit CPU simulation to those
# cases so growing the corpus does not increase the runtime of the CPU checks.
SIMULATED_CASES = 4
SIMULATION_STEP_NS = 0.05


@dataclass(frozen=True)
class Operation:
    kind: str
    line: int = 0
    duration: int = 0
    amplitude: float = 0.0
    parameterized: bool = False

    def source(self) -> tuple[str, str]:
        if self.kind == "sync":
            return "sync(d0, d1)", "sync(&mut d0, &mut d1)?;"
        if self.kind == "wait":
            return (
                f"wait(d{self.line}, {self.duration})",
                f"wait(&mut d{self.line}, {self.duration})?;",
            )
        amplitude = str(self.amplitude)
        py_amp, rs_amp = amplitude, amplitude
        if self.parameterized:
            py_amp = f"amplitude * {amplitude}"
            rs_amp = f"amplitude.expr() * {amplitude}"
        sigma = f", {self.duration // 6}" if self.kind == "gaussian" else ""
        return (
            f"drive(d{self.line}, {self.kind}({self.duration}, {py_amp}{sigma}))",
            f"drive(&mut d{self.line}, {self.kind}({self.duration}, {rs_amp}{sigma})?)?;",
        )


@dataclass(frozen=True)
class RetainedLoop:
    count: int
    pulse: Operation
    gap: int

    def source(self) -> tuple[list[str], list[str]]:
        line = f"d{self.pulse.line}"
        shape = f"square({self.pulse.duration}, {self.pulse.amplitude})"
        return (
            [
                f"    burst = {shape}",
                f"    for _ in range({self.count}):",
                f"        drive({line}, burst)",
                f"        wait({line}, {self.gap})",
            ],
            [
                f"    let burst = {shape}?;",
                f"    for _ in 0..{self.count} {{",
                f"        drive(&mut {line}, burst)?;",
                f"        wait(&mut {line}, {self.gap})?;",
                "    }",
            ],
        )


@dataclass(frozen=True)
class KernelSpec:
    name: str
    operations: tuple[Operation, ...]
    feedback: Operation | None
    loop: RetainedLoop | None
    bound_amplitude: float | None

    def source(self) -> tuple[str, str]:
        arguments = "q0, q1"
        if self.bound_amplitude is not None:
            arguments += ", amplitude: float"
        python = [
            "@pulse.kernel" if self.loop is None else "@pulse.kernel(unroll_threshold=0)",
            f"def {self.name}({arguments}):",
            "    d0 = get_drive_line(q0)",
            "    d1 = get_drive_line(q1)",
        ]
        rust = [
            "#[cudaq_pulse::kernel]"
            if self.loop is None
            else "#[cudaq_pulse::kernel(unroll_threshold = 0)]",
            f"fn {self.name}() -> BuildResult<()> {{",
            "    let q0 = qudit(0)?;",
            "    let q1 = qudit(1)?;",
            "    let mut d0 = drive_line(&q0)?;",
            "    let mut d1 = drive_line(&q1)?;",
        ]
        if self.bound_amplitude is not None:
            # Python and the Rust Param expression emit the packed PARAM on first use.
            rust.append('    let amplitude = cudaq_pulse::Param::<f64>::new(0, "amplitude");')
        for operation in self.operations:
            py, rs = operation.source()
            python.append(f"    {py}")
            rust.append(f"    {rs}")
        if self.loop is not None:
            py_loop, rs_loop = self.loop.source()
            python.extend(py_loop)
            rust.extend(rs_loop)
        if self.feedback is not None:
            py, rs = self.feedback.source()
            python.extend(
                [
                    "    receiver = get_readout_line(q0)",
                    "    sync(d0, d1, receiver)",
                    "    measured = readout(receiver, square(40, 0.125))",
                    "    if measured:",
                    f"        {py}",
                ]
            )
            rust.extend(
                [
                    "    let mut receiver = readout_line(&q0)?;",
                    "    sync(&mut d0, &mut d1, &mut receiver)?;",
                    "    let measured = readout(&mut receiver, square(40, 0.125)?)?;",
                    "    if measured {",
                    f"        {rs}",
                    "    }",
                ]
            )
        rust.extend(["    Ok(())", "}"])
        return "\n".join(python), "\n".join(rust)


def generate_specs(seed: int, count: int) -> list[KernelSpec]:
    rng = random.Random(seed)

    def draw(kind: str, line: int) -> Operation:
        return Operation(kind, line, rng.randrange(12, 73, 4), rng.randrange(1, 17) / 32)

    kinds = ("square", "gaussian")
    specs = []
    for index in range(count):
        operations = [draw(rng.choice(kinds), line) for line in (0, 1)]
        operations.extend(
            draw(rng.choice((*kinds, "wait", "sync")), rng.randrange(2))
            for _ in range(rng.randint(2, 8))
        )
        feedback = draw(rng.choice(kinds), 1) if rng.choice((False, True)) else None
        # Cycle through fixed, retained, parameterized, and combined kernels in every seed.
        variant = index % 4
        loop = None
        if variant in (1, 3):
            loop = RetainedLoop(rng.randrange(2, 6), draw("square", rng.randrange(2)), 8)
        bound_amplitude = None
        if variant in (2, 3):
            operations[0] = replace(operations[0], parameterized=True)
            bound_amplitude = rng.randrange(4, 17) / 16
        specs.append(
            KernelSpec(f"nightly_{index:04}", tuple(operations), feedback, loop, bound_amplitude)
        )
    return specs


def result_snapshot(program, arguments: list[float], *, simulate: bool) -> dict:
    result = {
        "arguments": arguments,
        "flat": canonical(pulse.controller.export(program, version=1)).decode(),
    }
    if simulate:
        ensemble = pulse.simulate(program, backend="cpu", levels=2, dt_ns=SIMULATION_STEP_NS)
        result["simulation"] = {
            "dims": list(ensemble.dims),
            "times_ns": list(ensemble.times_ns),
            "measurements": [
                [m.readout, list(m.iteration), m.qudit, m.start_ns, m.end_ns]
                for m in ensemble.measurements
            ],
            "branches": [[list(branch.levels), branch.probability] for branch in ensemble.branches],
            "density": [[float(z.real), float(z.imag)] for z in ensemble.density_matrix.flat],
        }
    return result


def python_cases(source: Path, specs: list[KernelSpec], seed: int) -> dict:
    namespace = runpy.run_path(str(source))
    system = pulse.quantum_system("transmon_surface17")
    qudits = list(system.qudits[:2])
    cases = []
    for index, spec in enumerate(specs):
        kernel = namespace[spec.name]
        builder = PackedIRBuilder(name=spec.name, clock_ghz=system.clock_ghz)
        builder.line_tones = system._line_tones
        builder.unroll_threshold = 0
        parameters = [] if spec.bound_amplitude is None else [Parameter("amplitude", 0, "f64")]
        arguments = [] if spec.bound_amplitude is None else [spec.bound_amplitude]
        _trace_kernel_with_builder(kernel.__wrapped__, builder, [*qudits, *parameters])
        compiled = pulse.compile(kernel, quantum_system=system, unroll_threshold=0)
        simulate = index < SIMULATED_CASES
        case = {
            "name": spec.name,
            "packed_words": list(builder.get_buffer()),
            "initial": result_snapshot(
                compiled.lower(*qudits, *arguments), arguments, simulate=simulate
            ),
        }
        if spec.bound_amplitude is not None:
            changed = [spec.bound_amplitude / 2]
            case["alternate"] = result_snapshot(
                compiled.lower(*qudits, *changed), changed, simulate=simulate
            )
        cases.append(case)
    return {
        "seed": seed,
        "quantum_system": system.name,
        "target": export(system),
        "simulation_step_ns": SIMULATION_STEP_NS,
        "cases": cases,
    }


def write_corpus(output: Path, seed: int, count: int) -> None:
    specs = generate_specs(seed, count)
    python, rust = zip(*(spec.source() for spec in specs), strict=True)
    output.mkdir(parents=True, exist_ok=True)
    source = output / "kernels.py"
    source.write_text(
        "import cudaq_pulse as pulse\n"
        "from cudaq_pulse.ops import drive, gaussian, get_drive_line, get_readout_line, "
        "readout, square, sync, wait\n\n" + "\n\n".join(python) + "\n",
        encoding="utf-8",
    )
    names = "\n".join(f"    {spec.name}," for spec in specs)
    (output / "kernels.rs").write_text(
        "\n\n".join(rust) + f"\n\nconst RECORDERS: &[RecordKernel] = &[\n{names}\n];\n",
        encoding="utf-8",
    )
    print(f"Generated {len(specs)} kernel pairs with seed {seed}", flush=True)
    cases = python_cases(source, specs, seed)
    (output / "cases.json").write_bytes(canonical_bytes(cases))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--cases", default=32, type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed < 1 << 64 or args.cases < 1:
        parser.error("the seed must fit in an unsigned 64-bit integer and --cases must be positive")
    write_corpus(args.output, args.seed, args.cases)


if __name__ == "__main__":
    main()
