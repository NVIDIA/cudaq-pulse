# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the static Pulse Lab deployment for a GitHub Pages project path."""

import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

APP = Path(__file__).resolve().parents[1]
ENGINE = ("pulse_engine.mjs", "pulse_engine.wasm")
ENGINE_SOURCE = "engine-source.json"
ENGINE_FORMAT = "cudaq-pulse.lab.browser-engine/2"
PAGES_TOOLS = APP / "tools" / "pages"
BUILDER_FILES = (
    "pulse-builder.html",
    "pulse-builder.js",
    "pulse-builder.css",
    "phosphor-bridge.css",
    "visual.js",
    "visual.css",
    "style.css",
    "instrument.css",
    "charts.js",
    "workspace-context.js",
)
NPM_NOTICES = re.compile(r"^(?:licen[cs]es?|notice|copying|copyright|third[ ._-]?party)", re.I)
# These build dependencies contribute runtime JavaScript or CSS.
BROWSER_BUILD_PACKAGES = {"node_modules/esbuild", "node_modules/tailwindcss", "node_modules/vite"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_source(engine, checksums, required):
    path = engine / ENGINE_SOURCE
    if not path.exists():
        if required:
            raise ValueError(
                "Build and verify the engine to create engine-source.json "
                "before packaging a release."
            )
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("core_revision", "")))
        or manifest.get("engine") != checksums
    ):
        raise ValueError(
            "The installed browser-engine provenance does not match the engine binaries."
        )
    if manifest.get("format") == "cudaq-pulse.lab.browser-engine/1" and not required:
        if re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("runtime_patch_sha256", ""))):
            return manifest
    if (
        manifest.get("format") != ENGINE_FORMAT
        or type(manifest.get("abi")) is not int
        or not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("sdk_build_sha256", "")))
    ):
        raise ValueError("The installed engine is missing verified C SDK build provenance.")
    if required:
        build = (PAGES_TOOLS / "build-browser-engine.sh").read_text(encoding="utf-8")
        revision = re.search(r"^pulse_revision=([0-9a-f]{40})$", build, re.MULTILINE).group(1)
        sdk_build = re.search(r"^sdk_build_sha256=([0-9a-f]{64})$", build, re.MULTILINE).group(1)
        abi = int(re.search(r"^pulse_abi=(\d+)$", build, re.MULTILINE).group(1))
        if (
            manifest["core_revision"] != revision
            or manifest["sdk_build_sha256"] != sdk_build
            or manifest["abi"] != abi
        ):
            raise ValueError("The installed browser engine differs from the pinned C SDK or ABI.")
    return manifest


def copy_npm_notices(console, destination):
    packages = json.loads((console / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    inventory = []
    destination.mkdir(parents=True)
    for location, locked in sorted(packages.items()):
        if not location or (locked.get("dev") and location not in BROWSER_BUILD_PACKAGES):
            continue
        relative = Path(location).relative_to("node_modules")
        if ".." in relative.parts:
            raise ValueError(f"Invalid package location in the lockfile: {location}")
        package = console / location
        manifest = package / "package.json"
        if not manifest.is_file() and locked.get("optional"):
            continue
        installed = json.loads(manifest.read_text(encoding="utf-8"))
        if installed["version"] != locked["version"]:
            raise ValueError(f"Installed package differs from the lockfile: {location}")
        notices = [
            path for path in package.iterdir() if path.is_file() and NPM_NOTICES.match(path.name)
        ]
        if installed["name"] == "victory-vendor":
            notices.extend(
                path for path in (package / "lib-vendor").glob("*/LICENSE") if path.is_file()
            )
        published = []
        for source in sorted(notices):
            target = destination / relative / source.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            published.append(target.relative_to(destination).as_posix())
        inventory.append(
            {
                "name": installed["name"],
                "version": installed["version"],
                "license": installed.get("license"),
                "notices": published,
            }
        )
    (destination / "index.json").write_text(
        json.dumps(inventory, indent=2) + "\n", encoding="utf-8"
    )


def pack_starter_files(root):
    families = ("transmons", "neutral-atoms", "cat-qubits")
    files = {family: {} for family in families}
    for source in sorted(root.rglob("*")):
        if source.suffix not in (".json", ".mlir", ".py") or not source.is_file():
            continue
        relative = source.relative_to(root)
        section = relative.parts[0]
        if section in ("sdk-devices", "sdk-sources"):
            family = relative.parts[1]
        elif section in ("devices", "experiments", "routines", "python-examples"):
            family = "transmons"
        else:
            family = section
        if family in files:
            files[family][relative.as_posix()] = source.read_bytes().decode("utf-8")
    output = root / "packs"
    output.mkdir()
    for family, assets in files.items():
        (output / (family + ".json")).write_text(
            json.dumps(assets, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        type=Path,
        required=True,
        help="Directory containing the linked browser Pulse ABI",
    )
    parser.add_argument(
        "--python-runtime", type=Path, help="Optional runtime from pages/prepare-browser-python.py"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for the static application"
    )
    parser.add_argument(
        "--base",
        default="/cudaq-pulse/pulse-lab/",
        help="Absolute URL subpath with a trailing slash",
    )
    parser.add_argument(
        "--console",
        type=Path,
        default=APP / "console",
        help="Console source directory with npm dependencies installed",
    )
    parser.add_argument(
        "--notices",
        type=Path,
        help="Engine notices directory if it is outside the standard install tree",
    )
    parser.add_argument(
        "--require-provenance",
        action="store_true",
        help="Require provenance matching this runtime patch",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"/(?:[A-Za-z0-9_.-]+/)*", args.base) or any(
        part in {".", ".."} for part in args.base.split("/")
    ):
        parser.error("--base must be an absolute URL path ending with /")
    engine = args.engine.resolve(strict=True)
    if not all((engine / filename).is_file() for filename in ENGINE):
        parser.error("--engine must contain pulse_engine.mjs and pulse_engine.wasm")
    with (engine / ENGINE[1]).open("rb") as stream:
        if stream.read(8) != b"\0asm\x01\0\0\0":
            parser.error("pulse_engine.wasm is not a WebAssembly binary")
    checksums = {name: sha256(engine / name) for name in ENGINE}
    try:
        provenance = engine_source(engine, checksums, args.require_provenance)
        python_runtime = args.python_runtime.resolve(strict=True) if args.python_runtime else None
        python_tools = (
            runpy.run_path(str(PAGES_TOOLS / "prepare-browser-python.py"))
            if python_runtime
            else None
        )
        python_provenance = (
            python_tools["validate"](python_runtime, provenance) if python_tools else None
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    notices = args.notices or engine.parent / "share" / "licenses" / "cudaq-pulse-c"
    if not all(
        (notices / filename).is_file() for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES")
    ):
        parser.error(
            "Provide the installed engine LICENSE, NOTICE and THIRD_PARTY_NOTICES using --notices"
        )
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        parser.error("Choose a new output directory for this browser build")
    output.parent.mkdir(parents=True, exist_ok=True)
    console = args.console.resolve(strict=True)
    with TemporaryDirectory(prefix=".pulse-browser-", dir=output.parent) as path:
        site = Path(path) / "site"
        subprocess.run(
            [
                "npm",
                "run",
                "build",
                "--",
                "--base",
                args.base,
                "--outDir",
                str(site),
                "--emptyOutDir",
            ],
            cwd=console,
            env={
                **os.environ,
                "VITE_PULSE_RUNTIME": "browser",
                "VITE_PULSE_PYTHON_RUNTIME": "1" if python_runtime else "0",
            },
            check=True,
        )
        (site / "engine").mkdir()
        for filename in ENGINE:
            shutil.copy2(engine / filename, site / "engine" / filename)
        if any(sha256(site / "engine" / name) != digest for name, digest in checksums.items()):
            raise ValueError("The installed browser engine changed during packaging.")
        if provenance:
            (site / "engine" / ENGINE_SOURCE).write_text(
                json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
            )
        shutil.copytree(notices, site / "licenses" / "cudaq-pulse-c")
        copy_npm_notices(console, site / "licenses" / "npm")
        shutil.copytree(APP / "tools" / "pages" / "LICENSES", site / "licenses" / "frontend")
        shutil.copytree(APP / "browser-starter", site / "starter")
        shutil.copytree(
            console / "src" / "pulse" / "browser" / "examples",
            site / "starter" / "python-examples",
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        for starter in ("transmons", "neutral-atoms", "cat-qubits"):
            native = APP / "examples" / "starters" / starter
            destination = site / "starter" / "sdk-sources" / starter
            destination.mkdir(parents=True)
            for source in (native / "routines").glob("*.py"):
                shutil.copy2(source, destination / source.name)
            shutil.copytree(
                native / "examples",
                destination / "examples",
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            devices = site / "starter" / "sdk-devices" / starter
            devices.mkdir(parents=True)
            for profile in (native / "devices").glob("*.json"):
                shutil.copy2(profile, devices / profile.name)
            if starter == "neutral-atoms":
                for relative in (
                    "experiments/rydberg-array-transport.lab.json",
                    "routines/rydberg-array-transport.pulse.json",
                ):
                    shutil.copy2(native / relative, site / "starter" / starter / relative)
        pack_starter_files(site / "starter")
        builder = site / "builder"
        builder.mkdir()
        for filename in BUILDER_FILES:
            shutil.copy2(APP / "web" / filename, builder / filename)
        catalog = runpy.run_path(str(APP / "pulselab" / "visual_catalog.py"))["catalog"]()
        (builder / "catalog.json").write_text(
            json.dumps(catalog, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        metadata = {
            "format": "cudaq-pulse.lab.browser/1",
            "base": args.base,
            "engine": checksums,
            "licenses": {
                "engine": "licenses/cudaq-pulse-c/THIRD_PARTY_NOTICES",
                "npm": "licenses/npm/index.json",
                "frontend": "licenses/frontend/README.md",
            },
        }
        if provenance:
            metadata["engine_source"] = {
                key: value for key, value in provenance.items() if key != "engine"
            }
        if python_runtime and python_provenance:
            runtime = site / "engine" / "python"
            runtime.mkdir()
            for name, digest in python_provenance["assets"].items():
                shutil.copy2(python_runtime / name, runtime / name)
                if sha256(runtime / name) != digest:
                    raise ValueError("The prepared Python runtime changed during packaging.")
            licenses = site / "licenses" / "browser-python"
            for name, notice in python_provenance["notices"].items():
                target = licenses / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(python_runtime / "licenses" / name, target)
                if sha256(target) != notice["sha256"]:
                    raise ValueError("The Python runtime notice changed during packaging.")
            metadata["python"] = python_provenance
            metadata["licenses"]["python"] = "licenses/browser-python/"
        (site / "release.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (site / ".nojekyll").touch()
        site.rename(output)
    print(f"Built Pulse Lab at {output} for {args.base}")


if __name__ == "__main__":
    main()
