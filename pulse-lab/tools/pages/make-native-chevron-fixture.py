# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the browser parity fixture with a native CUDA-Q Pulse C ABI."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

APP = Path(__file__).resolve().parents[2]
STARTER = APP / "browser-starter"
RECIPE = STARTER / "experiments" / "browser-chevron.lab.json"
OUTPUT = Path(__file__).with_name("native-edited-chevron.json")
EDITS = [
    {"from": "32 ns Gaussian", "to": "40 ns Gaussian"},
    {"from": "arith.constant 64 : i64", "to": "arith.constant 80 : i64"},
]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def samples(axis):
    start, stop, count = (axis[key] for key in ("start", "stop", "count"))
    scale = {"": 1, "MHz": 1_000_000}[axis["unit"]]
    yield start * scale
    if count == 1:
        return
    for index in range(1, count - 1):
        fraction = index / (count - 1)
        yield (start * (1 - fraction) + stop * fraction) * scale
    yield stop * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Native C ABI built from the pinned Pulse source",
    )
    parser.add_argument(
        "--pulse-revision", required=True, help="Revision of the native Pulse checkout"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build_script = Path(__file__).with_name("build-browser-engine.sh").read_text(encoding="utf-8")
    pin = next(
        line.split("=", 1)[1]
        for line in build_script.splitlines()
        if line.startswith("pulse_revision=")
    )
    if args.pulse_revision != pin:
        parser.error(f"Use native Pulse revision {pin}, which is also pinned by the browser build")
    library = args.library.resolve(strict=True)
    recipe = json.loads(RECIPE.read_bytes())
    routine = recipe["routine"]
    routine["options"].pop("target_profile")
    original = (STARTER / routine["source"]).read_bytes()
    edited = original.decode("utf-8")
    for edit in EDITS:
        if edited.count(edit["from"]) != 1:
            raise ValueError(f"Expected one source occurrence of {edit['from']!r}")
        edited = edited.replace(edit["from"], edit["to"])

    amplitude, detuning = recipe["axes"]
    points = [
        {amplitude["name"]: a, detuning["name"]: f}
        for a in samples(amplitude)
        for f in samples(detuning)
    ]
    with TemporaryDirectory(prefix="pulse-native-chevron-") as temporary:
        work = Path(temporary)
        source = work / routine["source"]
        source.parent.mkdir(parents=True)
        source.write_text(edited, encoding="utf-8")
        request = {
            "version": 1,
            "action": "run",
            "target": recipe["target"],
            "backend": "simulator",
            "project_root": str(work),
            "artifacts_dir": str(work / "artifacts"),
            "environment": {"capi_library": str(library)},
            "routine": routine,
            "points": points,
        }
        run = subprocess.run(
            [sys.executable, str(APP / "native" / "worker.py")],
            input=json.dumps(request),
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(run.stdout)
        if not result["ok"]:
            raise RuntimeError(result)
        rows = []
        for row in result["results"]:
            artifact = work / "artifacts" / row["artifacts"]["scheduled_mlir"]
            rows.append(
                {
                    "point": row["point"],
                    "population": row["metrics"]["population"],
                    "scheduled_mlir_sha256": sha256(artifact.read_bytes().strip()),
                }
            )

    with library.open("rb") as stream:
        library_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = {
        "cudaq_pulse_revision": args.pulse_revision,
        "native_abi": result["capabilities"]["abi"],
        "native_build_stamp": result["capabilities"]["build"],
        "native_library_sha256": library_sha256,
        "starter_recipe_sha256": sha256(RECIPE.read_bytes()),
        "starter_source_sha256": sha256(original),
    }
    fixture = {
        "format": "cudaq-pulse.lab.native-chevron/1",
        "provenance": provenance,
        "edits": EDITS,
    }
    header = json.dumps(fixture, indent=2).removesuffix("\n}")
    rows_text = ",\n".join("    " + json.dumps(row, separators=(",", ":")) for row in rows)
    args.output.write_text(
        header + ',\n  "points": [\n' + rows_text + "\n  ]\n}\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
