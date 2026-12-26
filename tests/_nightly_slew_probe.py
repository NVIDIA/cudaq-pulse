# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch


def pytest_collection_modifyitems(items):
    if len(items) != 1:
        raise RuntimeError("the nightly slew probe expects its single property test")
    module = items[0].module
    lower = module._tone_lowered
    counted = module._counted_check
    walk = module._walked

    def trace_lower(plan, rounds):
        print(f"lower {rounds} {plan!r}", flush=True)
        result = lower(plan, rounds)
        print(f"lowered {rounds}", flush=True)
        return result

    def forbid_full_walk(*args, **kwargs):
        raise AssertionError("the summarizable plan requested a full walk")

    def trace_count(*args, **kwargs):
        print("summarize", flush=True)
        with patch("cudaq_pulse.controller._check_walk", side_effect=forbid_full_walk):
            result = counted(*args, **kwargs)
        print("summarized", flush=True)
        return result

    def trace_walk(*args, **kwargs):
        print("walk all thousand rounds", flush=True)
        result = walk(*args, **kwargs)
        print("walked all thousand rounds", flush=True)
        return result

    module._tone_lowered = trace_lower
    module._counted_check = trace_count
    module._walked = trace_walk
