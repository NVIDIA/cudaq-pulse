#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the checked-in Rust bindings to the CUDA-Q Pulse C ABI."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "rust"
HEADER = ROOT / "core/capi/include/cudaq-pulse-c/cudaq_pulse.h"
BINDINGS = RUST / "cudaq-pulse-sys/src/bindings.rs"
COUNTED = BINDINGS.with_name("counted.rs")
BINDGEN_VERSION = "0.72.1"
LICENSE = """\
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
"""


def generate() -> str:
    bindgen = shutil.which("bindgen")
    if not bindgen or subprocess.check_output([bindgen, "--version"], text=True).strip() != (
        f"bindgen {BINDGEN_VERSION}"
    ):
        raise ValueError(
            f"install bindgen with cargo install bindgen-cli --version {BINDGEN_VERSION} --locked"
        )
    bindings = subprocess.check_output(
        [
            bindgen,
            str(HEADER),
            "--allowlist-function",
            "^cqp_.*",
            "--allowlist-type",
            "^cqp_.*",
            "--allowlist-var",
            "^CQP_.*",
            "--no-prepend-enum-name",
            "--no-doc-comments",
            "--no-layout-tests",
            "--rust-target",
            "1.85",
            "--rust-edition",
            "2024",
            "--",
            "-x",
            "c",
            "-std=c11",
            # Use Clang's own standard headers and a consistent 64-bit C layout.
            "-ffreestanding",
            "--target=x86_64-unknown-linux-gnu",
        ],
        cwd=RUST,
        env={**os.environ, "RUST_LOG": "error"},
        text=True,
    )
    return LICENSE + "\n" + bindings


def counted_bindings(bindings: str) -> str:
    declarations = re.findall(r'^unsafe extern "C" \{\n(.*?)\n\}', bindings, re.M | re.S)
    if not declarations:
        raise ValueError("no C API declarations were generated")
    return (
        LICENSE
        + "\n// Automatically generated from bindings.rs by tools/gen-rust-bindings.py.\n\n"
        + "pub use super::bindings::*;\n\n"
        + "counted_functions! {\n"
        + "\n".join(declarations)
        + "\n}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without rewriting the file")
    args = parser.parse_args()
    try:
        bindings = generate()
        for path, expected in ((BINDINGS, bindings), (COUNTED, counted_bindings(bindings))):
            if not args.check:
                path.write_text(expected, encoding="utf-8")
            elif not path.is_file() or path.read_text(encoding="utf-8") != expected:
                raise ValueError(f"{path.name} differs. Run python tools/gen-rust-bindings.py")
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"gen-rust-bindings: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
