#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fetch the pinned distribution files for the i686 browser compiler build."""

import argparse
import base64
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import tomllib
from pathlib import Path

RUST_DIST = "https://static.rust-lang.org/dist/"
V86_SOURCE = "https://raw.githubusercontent.com/copy/v86/02983caf881d0f6b45552d112bf71487185ec33f/"
DEBIAN = "https://deb.debian.org/debian/pool/main/"
ASSETS = {
    "rustc-1.101.0-i686-unknown-linux-gnu.tar.xz": (
        RUST_DIST,
        "f3f02a7e806f5f377484592645bbd1ec5170280f6f6a0ec373f4f7574cd1cbdc",
    ),
    "cargo-1.101.0-i686-unknown-linux-gnu.tar.xz": (
        RUST_DIST,
        "f3bc1a74d8cf5cb81c4d54ce94c6f28d879bcd0a0d7a41e99652a053709a20db",
    ),
    "rust-std-1.101.0-i686-unknown-linux-gnu.tar.xz": (
        RUST_DIST,
        "fd094a7fb8aab2863cf903d90095118e1f3243068c433d8f50bd4a6fce82e70a",
    ),
    "rust-std-1.101.0-wasm32-unknown-unknown.tar.xz": (
        RUST_DIST,
        "1ab16d107993f17138ce172dcb414fa9d382b05e937e6467847008dff3bf801a",
    ),
    "seabios.bin": (
        V86_SOURCE + "bios/",
        "73e3f359102e3a9982c35fce98eb7cd08f18303ac7f1ba6ebfbe6cdc1c244d98",
    ),
    "vgabios.bin": (
        V86_SOURCE + "bios/",
        "a4bc0d80cc3ca028c73dafa8fee396b8d054ce87ebd8abfbd31b06b437607880",
    ),
    "buildroot-bzimage68.bin": (
        "https://i.copy.sh/",
        "507a759c70ab7a490a233be454d0b5b88bc667956a410b531cb4edc091e2eb1c",
    ),
    "libc6_2.36-9+deb12u14_i386.deb": (
        DEBIAN + "g/glibc/",
        "76b12e06be66ec3fc2c1791d7d8cf34c2b828ed210e3913feeeb8edc9688f820",
    ),
    "libgcc-s1_12.2.0-14+deb12u1_i386.deb": (
        DEBIAN + "g/gcc-12/",
        "56b95a550b342418f6c4765d5c9b08df2c7167134767e44f1f1bc82ced363ece",
    ),
    "gcc-12-base_12.2.0-14+deb12u1_i386.deb": (
        DEBIAN + "g/gcc-12/",
        "611c6f95b952c021a9cb3e02d8c10d0bdbf20c318be567a95fb79d8a44521844",
    ),
    "zlib1g_1.2.13.dfsg-1_i386.deb": (
        DEBIAN + "z/zlib/",
        "3ca84a1245347652b7e1f8694db222851f7f1e7060515b21e1439b0cf84f96e1",
    ),
    "fetch-and-build-seabios.sh": (
        V86_SOURCE + "bios/",
        "057856a817ae3dc85b18dc00f19274f6e877e6f28a36dce1afc5be751739e24a",
    ),
    "seabios.config": (
        V86_SOURCE + "bios/",
        "0d44b573a25c196349fe026fa53f0bb5c5e48db1125cd019313afc96a43f49cf",
    ),
    "COPYING.LESSER": (
        "https://raw.githubusercontent.com/coreboot/seabios/rel-1.16.2/",
        "a853c2ffec17057872340eee242ae4d96cbf2b520ae27d903e1b2fef1a5f9d1c",
    ),
    "LICENSE.MIT": (V86_SOURCE, "be2a564f95c110b381fde87ea17b24adb50a5cd4c279ecb7991dee7821041069"),
}
V86_URL = "https://registry.npmjs.org/v86/-/v86-0.5.530.tgz"
V86_HASH = base64.b64decode(
    "3nGHNJddZydBlLejAgn+MlyaW9rG/2qHzsxcmEDapbWQ9a0lEc0yBYDaK2cA/IwC5gQE7ucTapBy87qAeXre5w=="
).hex()
RUST_LICENSES = ("LICENSE-APACHE", "LICENSE-MIT", "COPYRIGHT")


def checksum(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def fetch(directory, name, url, expected, algorithm="sha256"):
    path = directory / name
    if path.is_file() and checksum(path, algorithm) == expected:
        return
    with tempfile.TemporaryDirectory(prefix=".download-", dir=directory) as scratch:
        candidate = Path(scratch) / name
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "4",
                "--connect-timeout",
                "15",
                "--max-time",
                "150",
                "--output",
                candidate,
                url,
            ],
            check=True,
        )
        if checksum(candidate, algorithm) != expected:
            raise ValueError(f"{name} differs from the pinned {algorithm} digest.")
        candidate.replace(path)


def copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def write_notices(inputs, sdk, vendor, notices, pages, runtime):
    copy(pages / "rust-recorder" / "SOURCES.md", notices / "SOURCES.md")
    for source, target in [
        ("LICENSE.MIT", "v86-MIT.txt"),
        ("COPYING.LESSER", "seabios/COPYING.LESSER"),
        ("fetch-and-build-seabios.sh", "seabios/fetch-and-build-seabios.sh"),
        ("seabios.config", "seabios/seabios.config"),
    ]:
        copy(inputs / source, notices / target)
    for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES"):
        copy(sdk / name, notices / "cudaq-pulse" / name)
    for component, archive_name in (
        ("rustc", "rustc-1.101.0-i686-unknown-linux-gnu"),
        ("rust-std", "rust-std-1.101.0-wasm32-unknown-unknown"),
    ):
        destination = notices / component
        destination.mkdir()
        with tarfile.open(inputs / f"{archive_name}.tar.xz", "r|xz") as archive:
            expected = {f"{archive_name}/{name}": name for name in RUST_LICENSES}
            if component == "rustc":
                expected.update(
                    {
                        f"{archive_name}/rustc/share/doc/rust/{name}": name
                        for name in ("COPYRIGHT.html", "COPYRIGHT-library.html")
                    }
                )
            for member in archive:
                if member.name in expected and member.isfile():
                    with (
                        archive.extractfile(member) as source,
                        (destination / expected.pop(member.name)).open("wb") as output,
                    ):
                        shutil.copyfileobj(source, output)
                if not expected:
                    break
            if expected:
                raise ValueError(
                    f"License files are missing from {archive_name}: "
                    f"{', '.join(expected.values())}."
                )

    lock = pages / "rust-recorder" / "Cargo.lock"
    copy(lock, notices / "crates" / "Cargo.lock")
    packages = []
    for package in tomllib.loads(lock.read_text())["package"]:
        if "checksum" not in package:
            continue
        name = f"{package['name']}-{package['version']}"
        for path in sorted((vendor / name).iterdir()):
            if path.is_file() and re.match(
                r"^(?:licen[cs]es?|unlicense|copyright|notice|copying)", path.name, re.I
            ):
                copy(path, notices / "crates" / name / path.name)
        packages.append({"package": name, "sha256": package["checksum"]})
    (notices / "crates" / "source-inventory.json").write_text(json.dumps(packages, indent=2) + "\n")
    for output, package in (("libc6", "libc6"), ("libgcc-s1", "gcc-12-base"), ("zlib1g", "zlib1g")):
        copy(
            runtime / "usr/share/doc" / package / "copyright",
            notices / "debian" / f"{output}-copyright.txt",
        )
    for name in ("GPL-2", "GPL-3", "LGPL-2.1", "LGPL-3"):
        copy(Path("/usr/share/common-licenses") / name, notices / "texts" / f"{name}.txt")
    debs = {name: entry[1] for name, entry in ASSETS.items() if name.endswith(".deb")}
    (notices / "debian" / "package-checksums.json").write_text(json.dumps(debs, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--sdk", type=Path)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--notices", type=Path)
    args = parser.parse_args()
    if any((args.sdk, args.vendor, args.notices)) and not all(
        (args.sdk, args.vendor, args.notices)
    ):
        parser.error("Use --sdk, --vendor and --notices together.")
    try:
        args.inputs.mkdir(parents=True, exist_ok=True)
        for name, (base, expected) in ASSETS.items():
            fetch(args.inputs, name, base + name, expected)
        fetch(args.inputs, "v86.tgz", V86_URL, V86_HASH, "sha512")
        if args.notices:
            with tempfile.TemporaryDirectory(dir=args.inputs) as scratch:
                runtime = Path(scratch)
                for name in ASSETS:
                    if name.endswith(".deb"):
                        subprocess.run(
                            ["dpkg-deb", "--extract", args.inputs / name, runtime], check=True
                        )
                with tarfile.open(args.inputs / "guest-runtime.tar", "w") as archive:
                    archive.add(runtime / "lib/i386-linux-gnu", arcname="lib/i386-linux-gnu")
                write_notices(
                    args.inputs,
                    args.sdk,
                    args.vendor,
                    args.notices,
                    Path(__file__).resolve().parent,
                    runtime,
                )
    except (OSError, ValueError, subprocess.CalledProcessError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
