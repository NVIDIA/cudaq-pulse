# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lower a pinned i686 Rust SDK's Wasm bitcode to reusable relocatable objects."""

import argparse
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

LIBRARY = re.compile(r"lib[\w-]+\.(?:rlib|so)", re.ASCII)
MEMBER = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def prelink_library(source, destination, rust_lld, llvm_ar, scratch):
    with TemporaryDirectory(prefix="objects-", dir=scratch) as directory:
        directory = Path(directory)
        names = subprocess.check_output([llvm_ar, "t", source], text=True).splitlines()
        if (
            not names
            or len(names) != len(set(names))
            or any(not MEMBER.fullmatch(name) for name in names)
        ):
            raise ValueError(f"Invalid member names in {source.name}")
        subprocess.run([llvm_ar, "x", source], cwd=directory, check=True)
        bitcode = []
        retained = []
        for name in names:
            member = directory / name
            with member.open("rb") as stream:
                (bitcode if stream.read(4) == b"BC\xc0\xde" else retained).append(member)
        if not bitcode:
            shutil.copyfile(source, destination)
            return
        object_file = directory / f"{source.stem}.rcgu.o"
        subprocess.run(
            [rust_lld, "-flavor", "wasm", "-r", "--lto-O0", "-o", object_file, *bitcode], check=True
        )
        with object_file.open("rb") as stream:
            if stream.read(8) != b"\0asm\x01\0\0\0":
                raise ValueError(f"The linked object for {source.name} is not valid WebAssembly")
        subprocess.run(
            [llvm_ar, "--format=gnu", "rcs", destination, *retained, object_file], check=True
        )


def prelink(dependencies, output, rust_lld, llvm_ar):
    with TemporaryDirectory(prefix="pulse-rust-closure-") as directory:
        scratch = Path(directory)
        libraries = scratch / "libraries"
        (libraries / "host").mkdir(parents=True)
        (libraries / "wasm").mkdir()
        with tarfile.open(dependencies, "r:*") as bundle:
            for member in bundle:
                path = PurePosixPath(member.name)
                if not member.isfile() or path.parent not in {
                    PurePosixPath("host"),
                    PurePosixPath("wasm"),
                }:
                    continue
                if not LIBRARY.fullmatch(path.name) or path.suffix != (
                    ".so" if path.parent.name == "host" else ".rlib"
                ):
                    continue
                target = libraries / path
                with bundle.extractfile(member) as content:
                    if path.parent.name == "host":
                        with target.open("xb") as stream:
                            shutil.copyfileobj(content, stream)
                        target.chmod(0o755 if member.mode & 0o111 else 0o644)
                    else:
                        source = scratch / path.name
                        with source.open("xb") as stream:
                            shutil.copyfileobj(content, stream)
                        prelink_library(source, target, rust_lld, llvm_ar, scratch)
        if not list((libraries / "host").glob("libcudaq_pulse_macros-*.so")) or not list(
            (libraries / "wasm").glob("libcudaq_pulse-*.rlib")
        ):
            raise ValueError(
                "The dependency archive is missing the pinned Rust SDK or i686 procedural macros."
            )
        with tarfile.open(output, "x") as bundle:
            for library in sorted(libraries.rglob("*")):
                bundle.add(library, arcname=library.relative_to(libraries), recursive=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dependencies", type=Path, required=True, help="Original Rust i686 SDK dependency archive"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New dependency archive with prelinked Wasm objects",
    )
    parser.add_argument(
        "--rust-lld",
        type=Path,
        required=True,
        help="rust-lld from the matching Rust 1.101.0 source toolchain",
    )
    parser.add_argument(
        "--llvm-ar", type=Path, required=True, help="LLVM archive tool that can index Wasm objects"
    )
    args = parser.parse_args()
    try:
        prelink(
            args.dependencies.resolve(strict=True),
            args.output.resolve(),
            args.rust_lld.resolve(strict=True),
            args.llvm_ar.resolve(strict=True),
        )
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
