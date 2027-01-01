#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the Lab QEC RPC with an installed, pinned CUDA-Q QEC wheel."""

import argparse
import hashlib
import json
import os
import sys
from base64 import urlsafe_b64encode
from contextlib import redirect_stdout
from importlib import import_module, metadata
from importlib.machinery import ExtensionFileLoader
from pathlib import Path
from tempfile import TemporaryDirectory

SDK_VERSION = "0.9.1"
SDK_EXTENSION = "cudaq_qec._pycudaqx_qec_the_suffix_matters_cudaq_qec"
# Upstream surface-code stabilizer grid, Steane Pauli words, and adjacent ZZ repetition checks.
FIXTURE_REVISION = "3e2180bc13a0ccb4db1ccb06d345a554a2aa5c38"
SURFACE_X = ((0, 3), (1, 2, 4, 5), (3, 4, 6, 7), (5, 8))
SURFACE_Z = ((1, 2), (0, 1, 3, 4), (4, 5, 7, 8), (6, 7))
STEANE = ((0, 1, 2, 3), (1, 2, 4, 5), (2, 3, 5, 6))
REPETITION = ((0, 1), (1, 2))
FIXTURES = (
    ("transmons", "X", 9, SURFACE_X),
    ("transmons", "Z", 9, SURFACE_Z),
    ("neutral-atoms", "X", 7, STEANE),
    ("neutral-atoms", "Z", 7, STEANE),
    ("cat-qubits", "X", 3, REPETITION),
)


def verify_sdk(flavor):
    package = f"cudaq-qec-{flavor}"
    try:
        distribution = metadata.distribution(package)
    except metadata.PackageNotFoundError as error:
        raise ValueError(f"Install {package}=={SDK_VERSION} in this interpreter first.") from error
    if distribution.version != SDK_VERSION:
        raise ValueError(f"Expected {package}=={SDK_VERSION}. Found {distribution.version}.")

    extension = import_module(SDK_EXTENSION)
    if not isinstance(extension.__loader__, ExtensionFileLoader):
        raise ValueError("CUDA-Q QEC did not load its compiled Python extension.")
    binary = Path(extension.__file__).resolve()
    entry = next(
        (
            item
            for item in distribution.files or ()
            if item.name == binary.name and distribution.locate_file(item).resolve() == binary
        ),
        None,
    )
    if entry is None or entry.hash is None or entry.hash.mode != "sha256":
        raise ValueError("The imported CUDA-Q QEC extension does not belong to the pinned wheel.")
    with binary.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    if urlsafe_b64encode(digest.digest()).decode().rstrip("=") != entry.hash.value:
        raise ValueError("The imported CUDA-Q QEC extension differs from the pinned wheel.")
    return {
        "distribution": package,
        "qec_version": distribution.version,
        "cudaq_version": metadata.version(f"cuda-quantum-{flavor}"),
        "numpy_version": metadata.version("numpy"),
        "extension_sha256": digest.hexdigest(),
    }


def verify_fixture(report, preset, basis, qubits, supports):
    check_rows = sorted(tuple(sorted(row)) for row in report["checks"])
    if report["qubit_count"] != qubits or check_rows != sorted(supports):
        raise ValueError(f"{preset} {basis} returned different stock parity checks.")
    if len(report["cases"]) != qubits:
        raise ValueError(f"{preset} {basis} did not exercise all {qubits} single-qubit faults.")

    # Two boundary faults can have the same surface-code syndrome. Their
    # Pauli product must be the corresponding weight-two stabilizer.
    opposite_checks = SURFACE_Z if basis == "X" else SURFACE_X
    boundary_pairs = (
        {frozenset(row) for row in opposite_checks if len(row) == 2}
        if preset == "transmons"
        else set()
    )
    by_syndrome = {}
    for case in report["cases"]:
        if not case["matched"] or len(case["correction"]) != 1:
            raise ValueError(f"{preset} {basis} has no one-qubit match for q{case['qubit']}.")
        qubit, corrected = case["qubit"], case["correction"][0]
        if corrected != qubit and frozenset((qubit, corrected)) not in boundary_pairs:
            raise ValueError(
                f"{preset} {basis} correction for q{qubit} is not equivalent to the injected fault."
            )
        by_syndrome.setdefault(tuple(case["syndrome"]), []).append(qubit)
    return {
        "distinct_syndrome_count": len(by_syndrome),
        "degenerate_fault_sets": sorted(
            sorted(faults) for faults in by_syndrome.values() if len(faults) > 1
        ),
    }


def exercise_workspace(service):
    document = {
        "version": 1,
        "name": "Two-carrier phase detector",
        "qubits": 2,
        "memory_basis": "X",
        "checks": [{"id": "X01", "basis": "X", "support": [0, 1]}],
        "logical": {"X": [0], "Z": [0, 1]},
    }
    service.call("create_file", {"path": "qec/memory.json", "text": json.dumps(document)})
    report = service.call("check_qec_decoder", {"code": "workspace", "basis": "X"})
    cases = sorted(report["cases"], key=lambda case: case["qubit"])
    if (
        report["check_ids"] != ["X01"]
        or report["checks"] != [[0, 1]]
        or [case["qubit"] for case in cases] != [0, 1]
        or any(
            not case["matched"] or case["syndrome"] != [1] or len(case["correction"]) != 1
            for case in cases
        )
        or cases[0]["correction"] != cases[1]["correction"]
        or {case["logical_flip"] for case in cases} != {False, True}
    ):
        raise ValueError(
            "The workspace decoder must match both identical syndromes "
            "and leave exactly one logical flip."
        )
    return report


def exercise():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from pulselab.service import Service

    reports = []
    with TemporaryDirectory(prefix="pulse-lab-stock-qec-") as scratch:
        directory = Path(scratch)
        project = directory / "project"
        project.mkdir()
        config = {
            "version": 1,
            "name": "Stock QEC acceptance",
            "environment": {
                "python": sys.executable,
                "variables": {"CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1"},
            },
        }
        (project / "pulse-lab.json").write_text(json.dumps(config), encoding="utf-8")
        service = Service(project, directory / "state")
        try:
            for preset, basis, qubits, supports in FIXTURES:
                report = service.call("check_qec_decoder", {"code": preset, "basis": basis})
                summary = verify_fixture(report, preset, basis, qubits, supports)
                reports.append({"preset": preset, "basis": basis, **report, **summary})
            workspace = exercise_workspace(service)
        finally:
            service.runs.close()
    return reports, workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flavor", choices=("cu12", "cu13"), default="cu13")
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        with redirect_stdout(sys.stderr):
            sdk = verify_sdk(args.flavor)
        reports, workspace = exercise()
    except (ImportError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Stock QEC acceptance failed. {error}\n")
    result = {
        "sdk": sdk,
        "fixture_revision": FIXTURE_REVISION,
        "reports": reports,
        "workspace": workspace,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
