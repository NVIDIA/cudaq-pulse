#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare an optional Rust source runtime from pinned local build inputs."""

import argparse
import base64
import gzip
import hashlib
import json
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath

FORMAT = "cudaq-pulse.lab.rust-source-runtime/1"
RUST_SDK_REVISION = "e7914ef0f00f59905473a3ab37752ac662b3abff"
RUST_VERSION = "1.101.0"
HOST = "i686-unknown-linux-gnu"
TARGET = "wasm32-unknown-unknown"
V86_VERSION = "0.5.530"
V86_COMMIT = "02983caf881d0f6b45552d112bf71487185ec33f"
V86_SHA512 = (
    "3nGHNJddZydBlLejAgn+MlyaW9rG/2qHzsxcmEDapbWQ9a0lEc0yBYDaK2cA/IwC5gQE7ucTapBy87qAeXre5w=="
)
FILES = (
    "v86.mjs",
    "v86.wasm",
    "seabios.bin",
    "vgabios.bin",
    "bzimage.bin",
    "toolchain.tar.gz",
    "example.rs",
    "example-target.json",
)
RUSTC_SHA256 = "f3f02a7e806f5f377484592645bbd1ec5170280f6f6a0ec373f4f7574cd1cbdc"
RUST_STD_SHA256 = "1ab16d107993f17138ce172dcb414fa9d382b05e937e6467847008dff3bf801a"
INPUTS = {
    "seabios.bin": "73e3f359102e3a9982c35fce98eb7cd08f18303ac7f1ba6ebfbe6cdc1c244d98",
    "vgabios.bin": "a4bc0d80cc3ca028c73dafa8fee396b8d054ce87ebd8abfbd31b06b437607880",
    "buildroot-bzimage68.bin": "507a759c70ab7a490a233be454d0b5b88bc667956a410b531cb4edc091e2eb1c",
    f"rustc-{RUST_VERSION}-{HOST}.tar.xz": RUSTC_SHA256,
    f"rust-std-{RUST_VERSION}-{TARGET}.tar.xz": RUST_STD_SHA256,
}
REQUIRED_NOTICES = {
    "licenses/SOURCES.md",
    "licenses/v86.txt",
    "licenses/seabios/COPYING.LESSER",
    "licenses/cudaq-pulse/LICENSE",
    "licenses/cudaq-pulse/NOTICE",
    "licenses/crates/Cargo.lock",
    "licenses/rustc/COPYRIGHT",
    "licenses/rust-std/COPYRIGHT",
}
V86_ASSETS = {"package/build/libv86.mjs": "v86.mjs", "package/build/v86.wasm": "v86.wasm"}
NATIVE_LIBS = {
    "ld-linux.so.2",
    "libc.so.6",
    "libm.so.6",
    "libdl.so.2",
    "librt.so.1",
    "libpthread.so.0",
    "libgcc_s.so.1",
    "libz.so.1",
    "libz.so.1.2.13",
}


def digest(path, name="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, name).digest()


def asset_record(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path).hex()}


def validate(runtime):
    with (runtime / "manifest.json").open(encoding="utf-8") as source:
        manifest = json.load(source)
    if (
        manifest.get("format") != FORMAT
        or manifest.get("core_revision") != RUST_SDK_REVISION
        or manifest.get("rustc_version") != RUST_VERSION
        or manifest.get("v86_version") != V86_VERSION
        or manifest.get("v86_commit") != V86_COMMIT
        or type(manifest.get("tar_bytes")) is not int
        or not 0 < manifest["tar_bytes"] <= 768 * 1024 * 1024
    ):
        raise ValueError(
            "The optional Rust source runtime does not match the pinned Lab toolchain."
        )
    if manifest.get("files") != {name: asset_record(runtime / name) for name in FILES}:
        raise ValueError("The optional Rust source runtime assets differ from their manifest.")
    if any(not 0 < asset["bytes"] <= 384 * 1024 * 1024 for asset in manifest["files"].values()):
        raise ValueError("An optional Rust source runtime asset exceeds the supported size.")
    notices = manifest.get("notices")
    if not isinstance(notices, dict) or not REQUIRED_NOTICES.issubset(notices):
        raise ValueError("The optional Rust source runtime is missing license notices.")
    actual = {
        path.relative_to(runtime).as_posix(): asset_record(path)
        for path in (runtime / "licenses").rglob("*")
        if path.is_file() and not path.is_symlink()
    }
    if notices != actual or any(not asset["bytes"] for asset in actual.values()):
        raise ValueError(
            "The license notices differ from the optional Rust source runtime manifest."
        )
    return manifest


def add_members(output, source, destination):
    with tarfile.open(source, "r|*") as archive:
        for member in archive:
            name = destination(PurePosixPath(member.name))
            if name is None:
                continue
            if member.isfile():
                with archive.extractfile(member) as content:
                    write_member(output, member, name, content)
            elif member.issym() and "/" not in member.linkname and member.linkname in NATIVE_LIBS:
                link = tarfile.TarInfo(name.as_posix())
                link.type = tarfile.SYMTYPE
                link.linkname = member.linkname
                output.addfile(link)


def write_member(output, member, name, content):
    entry = tarfile.TarInfo(name.as_posix())
    entry.size = member.size
    entry.mode = 0o755 if member.mode & 0o111 else 0o644
    output.addfile(entry, content)


def compiler_path(path):
    if len(path.parts) < 4 or path.parts[1] != "rustc":
        return None
    relative = PurePosixPath(*path.parts[2:])
    if (
        relative == PurePosixPath("bin/rustc")
        or relative == PurePosixPath(f"lib/rustlib/{HOST}/bin/rust-lld")
        or relative.parent == PurePosixPath("lib")
        and re.fullmatch(r"librustc_driver-[a-z0-9]+\.so", relative.name)
    ):
        return PurePosixPath("rust") / relative
    return None


def sysroot_path(path):
    relative = PurePosixPath(*path.parts[2:])
    prefix = PurePosixPath("lib/rustlib") / TARGET / "lib"
    return (
        PurePosixPath("rust") / relative
        if relative.is_relative_to(prefix) and ".." not in relative.parts
        else None
    )


def native_path(path):
    return (
        PurePosixPath("runtime") / path
        if path.parent == PurePosixPath("lib/i386-linux-gnu") and path.name in NATIVE_LIBS
        else None
    )


def dependency_path(path):
    allowed = path.parent == PurePosixPath("wasm") and re.fullmatch(
        r"lib[a-zA-Z0-9_-]+\.rlib", path.name
    )
    allowed = (
        allowed
        or path.parent == PurePosixPath("host")
        and re.fullmatch(r"lib[a-zA-Z0-9_-]+\.so", path.name)
    )
    return PurePosixPath("deps") / path if allowed else None


def write_toolchain(stream, inputs, dependencies, level=6):
    with gzip.GzipFile(
        fileobj=stream,
        filename="",
        mode="wb",
        compresslevel=level,
        mtime=0,
    ) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|") as tar:
            add_members(tar, inputs / f"rustc-{RUST_VERSION}-{HOST}.tar.xz", compiler_path)
            add_members(tar, inputs / f"rust-std-{RUST_VERSION}-{TARGET}.tar.xz", sysroot_path)
            add_members(tar, inputs / "guest-runtime.tar", native_path)
            add_members(tar, dependencies, dependency_path)
        size = compressed.tell()
    return size


def prepare(inputs, dependencies, notices, destination, app):
    for name, expected in INPUTS.items():
        if digest(inputs / name).hex() != expected:
            raise ValueError(f"{name} does not match the pinned input.")
    v86 = inputs / "v86.tgz"
    if base64.b64encode(digest(v86, "sha512")).decode("ascii") != V86_SHA512:
        raise ValueError("The v86 npm archive differs from its pinned integrity.")
    licenses = destination / "licenses"
    shutil.copytree(notices, licenses)
    with tarfile.open(v86, "r:gz") as archive:
        for name, target in {**V86_ASSETS, "package/LICENSE": "licenses/v86.txt"}.items():
            with archive.extractfile(name) as source, (destination / target).open("wb") as output:
                shutil.copyfileobj(source, output)
    shutil.copyfile(inputs / "seabios.bin", destination / "seabios.bin")
    shutil.copyfile(inputs / "vgabios.bin", destination / "vgabios.bin")
    shutil.copyfile(inputs / "buildroot-bzimage68.bin", destination / "bzimage.bin")
    shutil.copyfile(app / "examples" / "rust-browser-recorder.rs", destination / "example.rs")
    shutil.copyfile(
        app / "browser-starter/devices/chevron-target.json", destination / "example-target.json"
    )
    with (destination / "toolchain.tar.gz").open("wb") as stream:
        size = write_toolchain(stream, inputs, dependencies)
    manifest = {
        "format": FORMAT,
        "core_revision": RUST_SDK_REVISION,
        "rustc_version": RUST_VERSION,
        "v86_version": V86_VERSION,
        "v86_commit": V86_COMMIT,
        "tar_bytes": size,
        "files": {name: asset_record(destination / name) for name in FILES},
        "notices": {
            path.relative_to(destination).as_posix(): asset_record(path)
            for path in sorted(licenses.rglob("*"))
            if path.is_file()
        },
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    validate(destination)
    print(f"Prepared the optional Rust source runtime at {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Pinned v86, BIOS, kernel, Rust, and guest runtime files",
    )
    parser.add_argument(
        "--dependencies",
        type=Path,
        required=True,
        help="Rust SDK library archive from the offline i686 build",
    )
    parser.add_argument(
        "--notices",
        type=Path,
        required=True,
        help="License notices and corresponding source information for the guest and SDK",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A fresh directory for the optional browser runtime",
    )
    args = parser.parse_args()
    app = Path(__file__).resolve().parents[2]
    try:
        prepare(
            args.inputs.resolve(strict=True),
            args.dependencies.resolve(strict=True),
            args.notices.resolve(strict=True),
            args.output.resolve(),
            app,
        )
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
