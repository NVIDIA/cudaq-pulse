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
        target = request["target"]
        base = None
        if inventory := request.get("preview_system_file"):
            try:
                base = resolve_quantum_system(
                    root, pulse, {**options, "system_file": inventory}, target
                )
            except (OSError, TypeError, ValueError, RuntimeError):
                # The physical profile is optional in a preview. Validate the wiring only
                # after selecting a readable system so a real rack error remains visible.
                pass
        if base is None:
            base = resolve_quantum_system(root, pulse, options, target)
        device = apply_control_composition(base, composition)
        result["device"] = {
            "name": device.name,
            "clock_ghz": device.clock_ghz,
            "carriers": list(device.layout),
        }
        result["mlir"] = preview_mlir(pulse, device)
    return result


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            request = json.load(sys.stdin)
            result = describe(request)
        response = json.dumps({"result": result}, allow_nan=False)
    except (ImportError, OSError, TypeError, ValueError, RuntimeError) as error:
        response = json.dumps({"error": str(error) or type(error).__name__})
    print(response)


if __name__ == "__main__":
    main()
