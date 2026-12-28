# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package Pulse Lab into a fresh pulse-lab/ directory under a Pages HTML root."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

APP = Path(__file__).resolve().parents[2]
LICENSES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine-install", type=Path, required=True, help="CudaqPulseCAPI install prefix"
    )
    parser.add_argument(
        "--electronics-install", type=Path, help="Control electronics WebAssembly install prefix"
    )
    parser.add_argument(
        "--python-runtime", type=Path, help="Optional prepared browser Python runtime"
    )
    parser.add_argument(
        "--rust-runtime", type=Path, help="Optional prepared browser Rust source runtime"
    )
    parser.add_argument("--docs-html", type=Path, required=True, help="Root of the Pages artifact")
    parser.add_argument(
        "--console",
        type=Path,
        default=APP / "console",
        help="Console source with npm dependencies installed",
    )
    parser.add_argument(
        "--notices",
        type=Path,
        help="Engine notices directory when stored outside the install prefix",
    )
    parser.add_argument(
        "--require-provenance",
        action="store_true",
        help="Require provenance matching this runtime patch",
    )
    args = parser.parse_args()
    installed = args.engine_install.resolve(strict=True)
    electronics = (
        args.electronics_install.resolve(strict=True) if args.electronics_install else None
    )
    notices = (
        args.notices.resolve(strict=True)
        if args.notices
        else installed / "share" / "licenses" / "cudaq-pulse-c"
    )
    if not all((notices / name).is_file() and (notices / name).stat().st_size for name in LICENSES):
        parser.error(
            "Provide the installed C API notices under share/licenses/cudaq-pulse-c "
            "or by using --notices"
        )

    html = args.docs_html.resolve()
    html.mkdir(parents=True, exist_ok=True)
    lab = html / "pulse-lab"
    if lab.exists() or lab.is_symlink():
        parser.error(f"The build requires an unused pulse-lab/ directory under {html}")
    with TemporaryDirectory(prefix=".pulse-lab-", dir=html.parent) as scratch:
        site = Path(scratch) / "pulse-lab"
        subprocess.run(
            [
                sys.executable,
                str(APP / "tools" / "package-browser-lab.py"),
                "--engine",
                str(installed / "lib"),
                "--output",
                str(site),
                "--base",
                "/cudaq-pulse/pulse-lab/",
                "--console",
                str(args.console),
                "--notices",
                str(notices),
                *(["--electronics", str(electronics / "lib")] if electronics else []),
                *(
                    ["--python-runtime", str(args.python_runtime.resolve(strict=True))]
                    if args.python_runtime
                    else []
                ),
                *(
                    ["--rust-runtime", str(args.rust_runtime.resolve(strict=True))]
                    if args.rust_runtime
                    else []
                ),
                *(["--require-provenance"] if args.require_provenance else []),
            ],
            check=True,
        )
        # Builds are staged outside the existing documentation's file tree.
        site.rename(lab)
    print(f"Staged browser Lab in {lab}")


if __name__ == "__main__":
    main()
