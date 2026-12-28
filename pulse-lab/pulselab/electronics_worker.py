# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Derive a control system in the workspace's own Pulse Python environment."""

import contextlib
import json
import sys
from pathlib import Path

from .electronics import build_system, describe_system
from .python_worker import apply_control_composition, resolve_quantum_system


def preview_mlir(pulse, device):
    @pulse.kernel
    def control_system_preview():
        pass

    compiled = pulse.compile(control_system_preview, quantum_system=device)
    return compiled.lower().mlir("pulse")


def describe(request):
    composition = build_system(request["document"])
    result = describe_system(composition)
    if request.get("target") is not None:
        import cudaq_pulse as pulse

        root = Path(request["root"]).resolve(strict=True)
        sys.path.insert(0, str(root))
        options = {**request["options"]}
        options.pop("control_composition", None)
        base = resolve_quantum_system(root, pulse, options, request["target"])
        device = apply_control_composition(base, composition)
        result["device"] = {
            "name": device.name,
            "clock_ghz": device.clock_ghz,
            "carriers": list(device.layout),
        }
        result["mlir"] = preview_mlir(pulse, device)
        if request.get("kind") == "rust":
            rust_target(device)
    return result


def rust_target(device):
    from cudaq_pulse._target import canonical_bytes, export

    target = export(device)
    return {
        "target": canonical_bytes(target).decode("utf-8"),
        "level_counts": {
            carrier: device.model.levels_of(carrier) for carrier in target["carrier_ids"]
        },
    }


def derive_rust_target(request):
    import cudaq_pulse as pulse

    root = Path(request["root"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    device = resolve_quantum_system(root, pulse, request["options"], request["target"])
    return rust_target(device)


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            request = json.load(sys.stdin)
            result = (
                derive_rust_target(request)
                if request.get("action") == "derive_rust_target"
                else describe(request)
            )
        response = json.dumps({"result": result}, allow_nan=False)
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as error:
        response = json.dumps({"error": str(error) or type(error).__name__})
    print(response)


if __name__ == "__main__":
    main()
