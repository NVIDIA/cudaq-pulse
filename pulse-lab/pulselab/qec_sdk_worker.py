# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise a stock CUDA-Q QEC decoder in the selected interpreter."""

import json
import os
import re
import sys
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from time import perf_counter_ns

STOCK_CODES = {
    "transmons": ("surface_code", {"distance": 3, "orientation": "ZH"}),
    "neutral-atoms": ("steane", {}),
    "cat-qubits": ("repetition", {"distance": 3}),
}
STOCK_DECODER = "single_error_lut"
WORKSPACE_MEMORY_PATH = "qec/memory.json"
WHEEL_LIBRARIES = {
    "cu12": (
        ("nvidia-cuda-runtime-cu12", "libcudart.so.12"),
        ("custabilizer-cu12", "libcustabilizer.so.0"),
    ),
    "cu13": (
        ("nvidia-cuda-runtime", "libcudart.so.13"),
        ("custabilizer-cu13", "libcustabilizer.so.0"),
    ),
}


def _installed_wheel(name):
    try:
        return distribution(name)
    except PackageNotFoundError:
        return None


def _retry_with_wheel_libraries(error):
    message = str(error)
    if sys.platform != "linux" or "cannot open shared object file" not in message:
        return
    flavors = [
        flavor for flavor in WHEEL_LIBRARIES if _installed_wheel(f"cudaq-qec-{flavor}") is not None
    ]
    if len(flavors) != 1:
        return
    libraries = WHEEL_LIBRARIES[flavors[0]]
    if not any(f"{symbol}:" in message for _, symbol in libraries):
        return

    environment = os.environ.copy()
    original_path = environment.get("LD_LIBRARY_PATH", "")
    paths = set(original_path.replace(";", ":").split(":"))
    additions = []
    for name, symbol in libraries:
        wheel = _installed_wheel(name)
        if wheel is None:
            continue
        for record in wheel.files or ():
            if record.name != symbol:
                continue
            library = Path(str(wheel.locate_file(record))).absolute()
            directory = str(library.parent)
            if (
                library.is_file()
                and directory not in paths
                and ":" not in directory
                and ";" not in directory
            ):
                paths.add(directory)
                additions.append(directory)
    if not additions:
        return
    environment["LD_LIBRARY_PATH"] = ":".join(
        ([original_path] if original_path else []) + additions
    )
    original_arguments = getattr(
        sys, "orig_argv", [sys.executable, "-m", "pulselab.qec_sdk_worker"]
    )
    try:
        # The ELF loader reads LD_LIBRARY_PATH when this process starts.
        os.execve(sys.executable, [sys.executable, *original_arguments[1:]], environment)
    except OSError:
        # Continue with the original SDK import error if restarting is unavailable.
        return


def _valid_indices(values, count):
    return (
        isinstance(values, list)
        and all(type(value) is int and 0 <= value < count for value in values)
        and len(set(values)) == len(values)
    )


def workspace_decoder_input(document, basis):
    """Select the measured checks and logical operator from a saved CSS code."""
    name = document.get("name")
    qubits = document.get("qubits")
    if (
        type(document.get("version")) is not int
        or document["version"] != 1
        or not isinstance(name, str)
        or not name.strip()
        or len(name) > 80
        or type(qubits) is not int
        or not 2 <= qubits <= 16
        or document.get("memory_basis") not in ("X", "Z")
    ):
        raise ValueError("Provide version 1, a name, 2–16 data qubits, and an X or Z memory_basis.")
    checks = document.get("checks")
    if not isinstance(checks, list) or not 1 <= len(checks) < qubits:
        raise ValueError("Provide one or more checks, with fewer checks than data qubits.")
    supports = {"X": [], "Z": []}
    ids = set()
    for check in checks:
        if not isinstance(check, dict):
            raise ValueError("Each stabilizer check must be an object.")
        label, check_basis, indices = check.get("id"), check.get("basis"), check.get("support")
        if (
            not isinstance(label, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", label)
            or label in ids
            or check_basis not in ("X", "Z")
            or not _valid_indices(indices, qubits)
            or not indices
        ):
            raise ValueError(
                "Each check needs a unique id, an X or Z basis, and distinct zero-based "
                "qubit indices."
            )
        ids.add(label)
        supports[check_basis].append((label, sorted(indices)))

    def anticommutes(left, right):
        return len(set(left).intersection(right)) % 2 != 0

    logical = document.get("logical")
    if (
        not isinstance(logical, dict)
        or not all(_valid_indices(logical.get(key), qubits) and logical[key] for key in ("X", "Z"))
        or not anticommutes(logical["X"], logical["Z"])
        or any(
            anticommutes(indices, logical[other])
            for key, other in (("X", "Z"), ("Z", "X"))
            for _, indices in supports[key]
        )
    ):
        raise ValueError(
            "Logical X and Z must anticommute with one another and commute with every check."
        )
    if any(anticommutes(x, z) for _, x in supports["X"] for _, z in supports["Z"]):
        raise ValueError("All stabilizer checks must commute.")
    if not supports[basis]:
        raise ValueError(f"The saved code has no {basis}-basis parity checks.")
    check_ids, selected = zip(*supports[basis], strict=False)
    return {
        "code": name.strip(),
        "qubit_count": qubits,
        "checks": list(selected),
        "check_ids": list(check_ids),
        "logical": logical[basis],
    }


def _logical_flip(logical, fault, correction, matched):
    return bool(len(set(logical) & ({fault} ^ set(correction))) % 2) if matched else None


def validate_decoder_report(report, preset, workspace_code=None):
    """Check the fault coverage and recompute each reported syndrome match."""
    code_name = workspace_code["code"] if workspace_code else STOCK_CODES[preset][0]
    if not isinstance(report, dict) or (report.get("code"), report.get("decoder")) != (
        code_name,
        STOCK_DECODER,
    ):
        raise ValueError("Expected the requested stock code and decoder.")
    qubits = report.get("qubit_count")
    checks = report.get("checks")
    if (
        type(qubits) is not int
        or qubits < 1
        or not isinstance(checks, list)
        or not checks
        or not all(_valid_indices(row, qubits) for row in checks)
    ):
        raise ValueError("Expected valid parity check supports.")
    if workspace_code and (qubits, checks, report.get("check_ids")) != (
        workspace_code["qubit_count"],
        workspace_code["checks"],
        workspace_code["check_ids"],
    ):
        raise ValueError("The reported checks differ from the saved workspace code.")
    supports = [set(row) for row in checks]
    detectable = set().union(*supports)
    cases = report.get("cases")
    if not detectable or not isinstance(cases, list) or len(cases) != len(detectable):
        raise ValueError("Expected every detectable single-qubit fault.")

    reported = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError("Expected objects for the single-qubit fault cases.")
        qubit = case.get("qubit")
        if type(qubit) is not int or qubit not in detectable or qubit in reported:
            raise ValueError("Expected one case per detectable qubit.")
        reported.add(qubit)
        syndrome = case.get("syndrome")
        expected = [int(qubit in support) for support in supports]
        if (
            not isinstance(syndrome, list)
            or syndrome != expected
            or any(type(bit) is not int for bit in syndrome)
        ):
            raise ValueError("A fault syndrome does not match the parity checks.")
        correction = case.get("correction")
        elapsed = case.get("time_ns")
        if not _valid_indices(correction, qubits) or type(elapsed) is not int or elapsed < 0:
            raise ValueError("A fault case has invalid correction indices or decode timing.")
        corrected = set(correction)
        reproduced = [len(support & corrected) % 2 for support in supports]
        matched = case.get("matched")
        if type(matched) is not bool or matched != (reproduced == expected):
            raise ValueError("A reported match disagrees with the correction syndrome.")
        if workspace_code and (
            "logical_flip" not in case
            or case["logical_flip"]
            is not _logical_flip(workspace_code["logical"], qubit, correction, matched)
        ):
            raise ValueError("A reported logical flip disagrees with the residual error.")
    return report


def check_decoder(qec, np, preset, basis, workspace_code=None):
    if preset == "cat-qubits" and basis != "X":
        raise ValueError(
            "The cat starter defines X-basis repetition checks. Select X memory for its SDK check."
        )
    if workspace_code is None:
        code_name, options = STOCK_CODES[preset]
        code = qec.get_code(code_name, **options)
        # The cat workspace rotates the stock ZZ repetition checks into X.
        parity = (
            code.get_parity_x() if basis == "X" and preset != "cat-qubits" else code.get_parity_z()
        )
    else:
        code_name = workspace_code["code"]
        checks = workspace_code["checks"]
        parity = np.zeros((len(checks), workspace_code["qubit_count"]), dtype=np.uint8)
        for index, support in enumerate(checks):
            parity[index, support] = 1
    parity = np.asarray(parity)
    if parity.ndim != 2 or not parity.size:
        raise ValueError("The selected code and basis have no parity checks.")
    if not np.isin(parity, [0, 1]).all():
        raise ValueError("The installed code did not return a binary parity matrix.")
    if not parity.any():
        raise ValueError("The selected code and basis detect no single-qubit faults.")
    parity = np.ascontiguousarray(parity, dtype=np.uint8)
    decoder = qec.get_decoder(STOCK_DECODER, parity)
    cases = []
    for qubit in range(parity.shape[1]):
        syndrome = np.ascontiguousarray(parity[:, qubit])
        if not syndrome.any():
            continue
        start = perf_counter_ns()
        decoded = decoder.decode(syndrome)
        elapsed = perf_counter_ns() - start
        correction = np.asarray(decoded.result)
        if correction.shape != (parity.shape[1],) or not np.isin(correction, [0, 1]).all():
            raise ValueError("The installed decoder did not return a binary correction vector.")
        reproduced = (parity @ correction.astype(np.uint8)) % 2
        corrected = np.flatnonzero(correction).tolist()
        matched = bool(np.array_equal(reproduced, syndrome))
        case = {
            "qubit": qubit,
            "syndrome": syndrome.tolist(),
            "correction": corrected,
            "matched": matched,
            "time_ns": elapsed,
        }
        if workspace_code:
            case["logical_flip"] = _logical_flip(
                workspace_code["logical"], qubit, corrected, matched
            )
        cases.append(case)
    report = {
        "decoder": STOCK_DECODER,
        "code": code_name,
        "qubit_count": parity.shape[1],
        "checks": [np.flatnonzero(row).tolist() for row in parity],
        "cases": cases,
    }
    if workspace_code:
        report["check_ids"] = workspace_code["check_ids"]
    return report


def main():
    try:
        with redirect_stdout(sys.stderr):
            try:
                import cudaq_qec
            except ImportError as error:
                _retry_with_wheel_libraries(error)
                raise
            import numpy

            # Keep the request unread until the interpreter can load the SDK.
            request = json.load(sys.stdin)
            response = {
                "result": check_decoder(
                    cudaq_qec,
                    numpy,
                    request["code"],
                    request["basis"],
                    request.get("workspace_code"),
                )
            }
    except ImportError:
        response = {
            "error": "Install CUDA-Q QEC and NumPy in the Python selected for this SDK check.",
            "code": "qec_sdk_missing",
        }
    except (RuntimeError, ValueError) as error:
        response = {"error": str(error), "code": "qec_decoder_failed"}
    print(json.dumps(response, allow_nan=False))


if __name__ == "__main__":
    main()
