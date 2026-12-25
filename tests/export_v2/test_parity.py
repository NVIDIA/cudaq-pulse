# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run format /2 on the packed programs selected by the Rust parity corpus."""

from __future__ import annotations

import json
from array import array

import pytest
from cudaq_pulse._native._cudaq_pulse_native import PulseModuleBuilder
from cudaq_pulse.compiler import CompileMetrics, ScheduledKernel

from tests._handles import LADDER
from tests.parity.make_goldens import _OPTIONS, GOLDENS, corpus


@pytest.mark.level1
@pytest.mark.parametrize("name", [name for name, case in corpus().items() if case["export_v2"]])
def test_packed_parity_export(name):
    golden = json.loads((GOLDENS / f"{name}.json").read_text(encoding="utf-8"))
    inputs = golden["build_inputs"]
    module = PulseModuleBuilder().build_from_packed(
        array("q", golden["packed_words"]),
        inputs["clock_ghz"],
        inputs["qudit_count"],
        array("d", inputs["qubit_freqs"]),
        inputs["param_names"],
        inputs["param_types"],
        name=inputs["name"],
        readout_freqs=array("d", inputs["readout_freqs"]),
    )
    if golden["bind"]:
        floats, ints = [], []
        for kind, value in zip(inputs["param_types"], golden["bind"], strict=True):
            if kind == "f64":
                floats.append(float(value))
            else:
                ints.append(int(value))
        module = module.specialize(floats, ints, *golden["schedule_args"])
    module.run_passes(golden["passes"])
    module.schedule(*golden["schedule_args"])
    carriers = sorted({q for _, qudits in module.lines() for q in qudits})
    scheduled = ScheduledKernel(
        module,
        quantum_system=LADDER,
        metrics=CompileMetrics(op_count=golden["op_count"], quantum_system=LADDER.name),
        parameters=(),
        qudits=carriers,
        options=_OPTIONS,
    )
    assert scheduled.export_to_controller(version=2)["format"] == "cudaq-pulse.controller/2"
