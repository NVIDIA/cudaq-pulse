# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Capture example 27 with the wire-compatible CPU repetition decoder."""

import contextlib
import io
import runpy
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from tests.classical.fake_cudaq_qec import Decoders, answering, qec, repetition

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = Path(__file__).with_name("realtime_decoding_example.txt")


def fixture():
    module = ModuleType("cudaq_qec")
    module.qec = qec
    module.configure_decoders_from_str = lambda _description: None
    module.finalize_decoders = lambda: None
    output = io.StringIO()
    with (
        patch.dict(sys.modules, {"cudaq_qec": module}),
        answering(Decoders(d0=repetition)),
        contextlib.redirect_stdout(output),
    ):
        runpy.run_path(str(ROOT / "examples/27_realtime_decoding.py"), run_name="__main__")
    return output.getvalue()


if __name__ == "__main__":
    GOLDEN.write_text(
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n"
        "# SPDX-License-Identifier: Apache-2.0\n\n" + fixture()
    )
