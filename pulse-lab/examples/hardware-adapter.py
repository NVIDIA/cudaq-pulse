# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Implement acquire_point() for your control system. The adapter
# handles per-point progress and the final JSON response.

"""Connect a site's Python integration to the Pulse Lab adapter protocol."""

import json
import os
import signal
import sys
from contextlib import redirect_stdout
from pathlib import Path


def acquire_point(request, point, index):
    """Return a result with metrics and optional relative artifact paths.

    Use request["recipe"] and request["routine"] for captured inputs,
    request["target"] and request["shots"] for acquisition settings,
    and point for the resolved parameters in SDK units. Write artifacts
    under request["artifacts_dir"] and use index in their filenames.
    Reserve the instrument through your site's SDK and release it in a
    finally block. Pulse Lab signals the adapter when the operator cancels.
    """
    raise RuntimeError(
        "Connect acquire_point() to your lab's Python integration first.",
    )


def stop(_signal, _frame):
    raise SystemExit(128 + signal.SIGTERM)


def publish_point(request, index, result):
    if path := request.get("partial_results_path"):
        with Path(path).open("a", encoding="utf-8") as preview:
            preview.write(
                json.dumps(
                    {"index": index, "metrics": result.get("metrics", {})},
                    allow_nan=False,
                )
                + "\n"
            )
    if path := request.get("progress_path"):
        progress = Path(path)
        temporary = progress.with_name(f".{progress.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps({"completed_points": index + 1}),
            encoding="utf-8",
        )
        temporary.replace(progress)


def main():
    signal.signal(signal.SIGTERM, stop)
    try:
        request = json.load(sys.stdin)
        if request.get("version") != 1 or request.get("action") != "run":
            raise ValueError("Expected a Pulse Lab version 1 run request.")
        with redirect_stdout(sys.stderr):
            results = []
            for index, point in enumerate(request["points"]):
                result = {**acquire_point(request, point, index), "point": point}
                publish_point(request, index, result)
                results.append(result)
        output = json.dumps(
            {"version": 1, "ok": True, "results": results},
            allow_nan=False,
        )
    except Exception as error:
        output = json.dumps({"version": 1, "ok": False, "error": str(error)})
    print(output)


if __name__ == "__main__":
    main()
