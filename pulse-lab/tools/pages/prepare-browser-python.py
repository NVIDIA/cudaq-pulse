# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the pinned Pyodide distribution and CUDA-Q Pulse Python frontend."""

import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

FORMAT = "cudaq-pulse.lab.browser-python/1"
MANIFEST = "python-source.json"
FRONTEND = "pulse-frontend.tar.gz"
PYODIDE = {
    "version": "0.27.7",
    "source_revision": "8250fdc3dc7bfd587fd8f4cc267e173095c58445",
    "tarball": "https://registry.npmjs.org/pyodide/-/pyodide-0.27.7.tgz",
    "tarball_sha256": "89d5d952675eb08e11286e52c7238f1248ce71726e896db9703e73bef23dc343",
    "python": "3.12.7",
    "emscripten": "3.1.58",
}
CORE_REVISION = re.search(
    r"^pulse_revision=([0-9a-f]{40})$",
    Path(__file__).with_name("build-browser-engine.sh").read_text(encoding="utf-8"),
    re.MULTILINE,
).group(1)
RUNTIME = {
    "pyodide.mjs": "04c052c815abb0bf2981fa38c2dfa58e3120ee5288c956df2b2a15e301782c5f",
    "pyodide.asm.js": "6b4c90de5b7172873f04f21884d0e9d2274e305fe32116558fe3e4fbe3618d51",
    "pyodide.asm.wasm": "a50dd1843f805a0b7c45b61037ee0d7b26dfe85efe0e18ef95a34ad24e401f5f",
    "python_stdlib.zip": "16611534726e5d8ac2bd8f926410b2dcb8d6f49aa24913463533b457a2115c16",
    "pyodide-lock.json": "9c45b916001a750f4102fc287494f3eab215909c7535c626a20db80fd6333e2c",
}
NOTICES = {
    "PYODIDE-LICENSE": (
        "https://raw.githubusercontent.com/pyodide/pyodide/8250fdc3dc7bfd587fd8f4cc267e173095c58445/LICENSE",
        "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5",
    ),
    "CPYTHON-LICENSE": (
        "https://raw.githubusercontent.com/python/cpython/v3.12.7/LICENSE",
        "3b2f81fe21d181c499c59a256c8e1968455d6689d269aa85373bfb6af41da3bf",
    ),
    "EMSCRIPTEN-LICENSE": (
        "https://raw.githubusercontent.com/emscripten-core/emscripten/3.1.58/LICENSE",
        "620a78084fc7ca97c0b5dea9abf891f3ffcadfdbf305276f099c9c4e12fc1d86",
    ),
}
FRONTEND_NOTICES = {
    "LICENSE": "d07c0367e2861e7fe70fa1b679f879f4fa2f9138ade4457d44ecf8b2e135bb45",
    "NOTICE": "f062780a6d0af1c23aa17632a9a093f15697883d07cc2b1831ae34fe52782472",
}
CONFIG = b'''# SPDX-License-Identifier: Apache-2.0
"""Capabilities of the browser capture frontend."""
PACKAGE_VERSION = "0.0.0+browser"
LLVM_VERSION = "22.1.8"
GPU_RUNTIME_ENABLED = False
GPU_RUNTIME_LIBRARIES = {}
CUDENSITYMAT_VERSIONS = {}
CUDA_VERSIONS = {}
'''


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(prefix):
    return {
        "format": FORMAT,
        "core_revision": CORE_REVISION,
        "pyodide": PYODIDE,
        "assets": {**RUNTIME, FRONTEND: sha256(prefix / FRONTEND)},
        "notices": {
            **{name: {"source": url, "sha256": digest} for name, (url, digest) in NOTICES.items()},
            **{
                f"cudaq-pulse/{name}": {"sha256": digest}
                for name, digest in FRONTEND_NOTICES.items()
            },
        },
    }


def validate(prefix, engine):
    if engine is None or engine.get("core_revision") != CORE_REVISION:
        raise ValueError(
            "Browser Python requires verified engine provenance "
            "at its pinned CUDA-Q Pulse revision."
        )
    manifest = json.loads((prefix / MANIFEST).read_bytes())
    expected = describe(prefix)
    if (
        manifest != expected
        or any(sha256(prefix / name) != digest for name, digest in RUNTIME.items())
        or any(
            sha256(prefix / "licenses" / name) != notice["sha256"]
            for name, notice in expected["notices"].items()
        )
    ):
        raise ValueError("The staged browser Python files differ from their pinned metadata.")
    return manifest


def frontend_archive(repository, destination):
    root = "core/frontend/"
    archive = subprocess.check_output(
        ["git", "-C", str(repository), "archive", CORE_REVISION, root + "cudaq_pulse"]
    )
    with (
        tarfile.open(fileobj=io.BytesIO(archive)) as source,
        destination.open("wb") as output,
        gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w") as target,
    ):
        for member in source:
            if not member.isfile() or not member.name.startswith(root + "cudaq_pulse/"):
                continue
            mode = tarfile.TarInfo(member.name.removeprefix(root))
            mode.size = member.size
            target.addfile(mode, source.extractfile(member))
        config = tarfile.TarInfo("cudaq_pulse/_build_config.py")
        config.size = len(CONFIG)
        target.addfile(config, io.BytesIO(CONFIG))


def fetch_inputs(directory):
    pyodide = directory / "pyodide-0.27.7.tgz"
    inputs = {
        pyodide: PYODIDE["tarball"],
        **{directory / name: url for name, (url, _) in NOTICES.items()},
    }
    inputs[directory / "PYODIDE-LICENSE"] = (
        f"https://raw.githubusercontent.com/pyodide/pyodide/{PYODIDE['version']}/LICENSE"
    )
    for path, url in inputs.items():
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                "--max-time",
                "120",
                "--output",
                str(path),
                url,
            ],
            check=True,
        )
    return pyodide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch the official pinned tarball and upstream licenses with curl",
    )
    parser.add_argument(
        "--pyodide", type=Path, help="Offline input: official Pyodide 0.27.7 npm tarball"
    )
    parser.add_argument(
        "--notices",
        type=Path,
        help="Offline input: directory containing the three upstream license files",
    )
    parser.add_argument(
        "--pulse-repo",
        required=True,
        type=Path,
        help="Local Git repository containing the pinned SDK commit",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New directory for the prepared runtime"
    )
    args = parser.parse_args()
    if (args.fetch and (args.pyodide or args.notices)) or (
        not args.fetch and not (args.pyodide and args.notices)
    ):
        parser.error("Provide --fetch or both --pyodide and --notices.")
    output = args.output.absolute()
    try:
        if output.exists() or output.is_symlink():
            raise ValueError("Choose a new output directory for this runtime.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".pulse-python-", dir=output.parent) as scratch:
            directory = Path(scratch)
            pyodide = fetch_inputs(directory) if args.fetch else args.pyodide
            source_notices = directory if args.fetch else args.notices
            if sha256(pyodide) != PYODIDE["tarball_sha256"]:
                raise ValueError("Choose the official Pyodide 0.27.7 npm tarball.")
            prefix = directory / "runtime"
            prefix.mkdir()
            with tarfile.open(pyodide) as tarball:
                for name in RUNTIME:
                    with (prefix / name).open("wb") as stream:
                        shutil.copyfileobj(tarball.extractfile(f"package/{name}"), stream)
            licenses = prefix / "licenses"
            (licenses / "cudaq-pulse").mkdir(parents=True)
            for name in NOTICES:
                shutil.copyfile(source_notices / name, licenses / name)
            for name in FRONTEND_NOTICES:
                (licenses / "cudaq-pulse" / name).write_bytes(
                    subprocess.check_output(
                        [
                            "git",
                            "-C",
                            str(args.pulse_repo),
                            "show",
                            f"{CORE_REVISION}:{name}",
                        ]
                    )
                )
            frontend_archive(args.pulse_repo, prefix / FRONTEND)
            (prefix / MANIFEST).write_text(
                json.dumps(describe(prefix), indent=2) + "\n", encoding="utf-8"
            )
            validate(prefix, {"core_revision": CORE_REVISION})
            prefix.rename(output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"Prepared browser Python runtime at {output}")


if __name__ == "__main__":
    main()
