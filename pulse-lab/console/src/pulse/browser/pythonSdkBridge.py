# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDK's pure Python frontend runs without its native extension in the browser."""

import sys
import types


def identity_keys(mapping, first, second):
    """Match the SDK's lookup of the first distinct keys by identity."""
    unset = object()
    first_key = second_key = unset
    for key, value in mapping.items():
        if first_key is unset and value is first:
            first_key = key
            if second_key is not unset:
                break
        elif second_key is unset and value is second:
            second_key = key
            if first_key is not unset:
                break
    return (None if first_key is unset else first_key, None if second_key is unset else second_key)


def unsupported(name):
    def missing(*args, **kwargs):
        raise NotImplementedError(f"Use the local Pulse Lab for {name}.")

    return missing


def controller_new(cls, *args, **kwargs):
    if "coupling_lines" in kwargs:
        raise NotImplementedError("Use the local Pulse Lab to compose coupling lines.")
    return object.__new__(cls)


native = types.ModuleType("cudaq_pulse._native._cudaq_pulse_native")
exports = {
    "PackedValueError": type("PackedValueError", (ValueError,), {}),
    "identity_keys": identity_keys,
    # The browser uses the SDK's Python constructors for electronics and has no coupling lines.
    "freeze_type": lambda cls: None,
    "take_coupling_lines": lambda cls: None,
    "controller_new": controller_new,
    "take_coupling_lines_init": lambda cls: None,
    "infer_list_lengths": unsupported("classical list inference"),
    "PulseModuleBuilder": unsupported("the native module builder"),
}
native.__dict__.update(exports)
native.__all__ = list(exports)
sys.modules[native.__name__] = native
