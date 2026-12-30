# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

from cudaq_pulse.kernel._arm_lines import _length
from cudaq_pulse.kernel.packed_ir_builder import _FOR_BEGIN, _FOR_END, _PARAM

from tests.parity.make_kernel_nightly import generate_specs, write_corpus


def test_seeded_nightly_corpus_retains_loops_and_binds_parameters(tmp_path):
    seed = 20261228
    specs = generate_specs(seed, 4)
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_corpus(first, seed, len(specs))
    write_corpus(second, seed, len(specs))
    for name in ("kernels.py", "kernels.rs", "cases.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()

    corpus = json.loads((first / "cases.json").read_bytes())
    assert corpus["seed"] == seed
    for index, (spec, case) in enumerate(zip(specs, corpus["cases"], strict=True)):
        assert case["name"] == spec.name
        words = case["packed_words"]
        opcodes = []
        at = 0
        while at < len(words):
            opcodes.append(words[at] & 0xFF)
            at += _length(words, at)
        assert at == len(words)
        assert opcodes.count(_FOR_BEGIN) == opcodes.count(_FOR_END) == index % 2
        assert opcodes.count(_PARAM) == index // 2

        initial = case["initial"]
        simulation = initial["simulation"]
        assert simulation["dims"] == [2, 2]
        assert len(simulation["density"]) == 16
        assert len(simulation["measurements"]) == bool(spec.feedback)

        flat = json.loads(initial["flat"])
        assert flat["format"] == "cudaq-pulse.controller/1"
        drives = [event for event in flat["events"] if event["kind"] == "drive"]
        if spec.loop is not None:
            assert [event["iteration"] for event in drives if event["iteration"]] == [
                [iteration] for iteration in range(spec.loop.count)
            ]
        if spec.bound_amplitude is None:
            assert initial["arguments"] == []
            assert "alternate" not in case
        else:
            assert initial["arguments"] == [spec.bound_amplitude]
            first_drive = next(event for event in drives if event["qudit"] == 0)
            expected = spec.bound_amplitude * spec.operations[0].amplitude
            assert first_drive["amplitude"]["re"] == expected
            alternate = case["alternate"]
            assert alternate["arguments"] == [spec.bound_amplitude / 2]
            assert alternate["flat"] != initial["flat"]
            assert alternate["simulation"]["density"] != simulation["density"]
