# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observe fixed and specialized external list calls through the Python frontend."""

import json
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse._target import export as export_target
from cudaq_pulse.classical import emulation
from cudaq_pulse.quantum_systems import PhysicalQudit

GOLDEN = Path(__file__).with_name("classical_list_versions.json")


@pulse.classical.external(max_latency_ns=20, link="controller")
def decode_slice(syndrome: pulse.Bits) -> tuple[float, pulse.Bits]:
    return float(), syndrome[1:]


@pulse.classical.external(max_latency_ns=20, link="controller")
def fixed_pair(
    outcomes: pulse.Length[pulse.Bits, 2], counts: pulse.Length[list[int], 2]
) -> pulse.Length[pulse.Bits, 2]:
    return pulse.Bits()


@pulse.kernel
def list_calls(q, wrong_length):
    readouts = get_readout_line(q)
    m = readout(readouts, square(40, 0.05))
    _, first = decode_slice.submit([m, m]).result()
    decode_slice.submit([m, m, m]).result()
    fixed_pair.submit([m] if wrong_length else [m, m], [7, 11]).result()
    output = get_drive_line(q)
    sync(output, readouts)
    if first[0]:
        drive(output, square(40, 0.1))


def fixture():
    system = pulse.quantum_system(
        name="classical_list_versions",
        clock_ghz=2.0,
        qudits={0: PhysicalQudit(0, 5e9, 0.0, 0.0, anharmonicity_hz=-2e8)},
    )
    controls = pulse.ControlSystem(links={"controller": pulse.Link(slots=4)})
    compiled = pulse.compile(list_calls, quantum_system=system, control_system=controls)
    program = compiled.lower(system.qudits[0], False)
    try:
        compiled.lower(system.qudits[0], True)
    except pulse.CompilationError as error:
        argument_error = {"code": str(error.code), "message": str(error).splitlines()[0]}
    else:
        raise AssertionError("an external call with a short argument unexpectedly compiled")

    exported = program.export_to_emulator()
    descriptors = (
        "name",
        "dispatch_key",
        "argument_types",
        "result_types",
        "request_bytes",
        "answer_bytes",
    )
    versions = [
        {field: entry[field] for field in descriptors}
        for entry in exported["manifest"]["functions"]
    ]
    handlers = {
        "decode_slice__2": lambda _: (0.25, [1]),
        "decode_slice__3": lambda _: (0.5, [0, 1]),
        "fixed_pair": lambda *_: [1, 0],
    }
    result = pulse.simulate(program, levels=2, handlers=handlers)
    (branch,) = result.branches
    calls = [
        {"name": item.compiled_name, "inputs": item.inputs, "answer": item.answer}
        for item in branch.calls
    ]
    bad_handlers = {**handlers, "decode_slice__3": lambda _: (0.5, [1])}
    answer_errors = {}
    for name, run in (
        ("simulation", lambda: pulse.simulate(program, levels=2, handlers=bad_handlers)),
        (
            "emulation",
            lambda: emulation.emulate(
                program, handlers=bad_handlers, outcomes=lambda *_: 0, service_time="none"
            ),
        ),
    ):
        try:
            run()
        except (TypeError, ValueError) as error:
            answer_errors[name] = str(error).splitlines()[0]
        else:
            raise AssertionError(f"{name} accepted a short answer for decode_slice__3")

    return {
        "target": export_target(system, controls),
        "versions": versions,
        "calls": calls,
        "argument_error": argument_error,
        "answer_errors": answer_errors,
    }


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(fixture(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
