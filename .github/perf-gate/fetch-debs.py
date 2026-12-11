#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download the perf gate image's packages, as packages.lock lists them.

Usage: python3 .github/perf-gate/fetch-debs.py DIR

Puts each package of ``packages.lock`` (next to this file) in DIR under its
pool file name and checks its size and SHA-256 against the lock, which holds
them as the snapshot's Packages index gives them. A file already in DIR with
the right hash is kept, so a cache of DIR, or a run that stopped half way,
only fetches what is missing: a slow mirror has to succeed once.

Each package is fetched from the Ubuntu snapshot the lock names and, when
that fails or is too slow, from Launchpad, which keeps every package the
archive published (the archive's own servers drop a version once a newer
one replaces it), and then from the archive's servers. Only the hash
decides what is kept, so any server with the same bytes will do; a server
with other bytes for that name is skipped.
"""

from __future__ import annotations

import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

LOCK = Path(__file__).with_name("packages.lock")
SNAPSHOT_HOST = "https://snapshot.ubuntu.com/ubuntu"
LAUNCHPAD = "https://launchpad.net/ubuntu/+archive/primary/+files"
MIRRORS = ("http://archive.ubuntu.com/ubuntu", "http://security.ubuntu.com/ubuntu")
ATTEMPTS = 4
TIMEOUT = 120
# A download slower than this (bytes per second, after a minute's grace)
# gives way to the next server.
SLOWEST = 100_000


def read_lock(path: Path = LOCK) -> tuple[str, list[dict[str, str | int]]]:
    """The lock's snapshot and its packages (name, version, arch, pool path,
    size, sha256), in the lock's order."""
    snapshot = ""
    packages: list[dict[str, str | int]] = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.startswith("# snapshot:"):
            snapshot = line.split(":", 1)[1].strip()
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 6 or len(fields[5]) != 64 or not fields[3].startswith("pool/"):
            raise SystemExit(f"{path}:{number}: expected 'name version arch pool-path size sha256'")
        name, version, arch, pool, size, sha256 = fields
        packages.append(
            {
                "name": name,
                "version": version,
                "arch": arch,
                "pool": pool,
                "size": int(size),
                "sha256": sha256,
            }
        )
    if not snapshot:
        raise SystemExit(f"{path}: no '# snapshot: <id>' line")
    return snapshot, packages


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, target: Path, size: int, sha256: str) -> bool:
    """Download *url* to *target*; True if it has the expected size and hash."""
    partial = target.with_name(target.name + ".part")
    deadline = time.monotonic() + 60 + size / SLOWEST
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as response, partial.open("wb") as out:
            for block in iter(lambda: response.read(1 << 16), b""):
                out.write(block)
                if time.monotonic() > deadline:
                    print(f"  {url}: slower than {SLOWEST} bytes/s", flush=True)
                    return False
    except (urllib.error.URLError, OSError) as error:
        print(f"  {url}: {error}", flush=True)
        return False
    if partial.stat().st_size != size or sha256_of(partial) != sha256:
        print(f"  {url}: other bytes than the lock's (size {partial.stat().st_size})", flush=True)
        return False
    partial.replace(target)
    return True


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        print(__doc__)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    snapshot, packages = read_lock()
    missing = []
    for package in packages:
        pool = str(package["pool"])
        file = pool.rsplit("/", 1)[1]
        target = out / file
        if target.is_file() and sha256_of(target) == package["sha256"]:
            continue
        urls = [f"{SNAPSHOT_HOST}/{snapshot}/{pool}", f"{LAUNCHPAD}/{file}"]
        urls += [f"{mirror}/{pool}" for mirror in MIRRORS]
        ok = False
        for attempt in range(ATTEMPTS):
            for url in urls:
                print(f"{package['name']} {package['version']}: {url}", flush=True)
                if fetch(url, target, int(package["size"]), str(package["sha256"])):
                    ok = True
                    break
            if ok:
                break
            time.sleep(30 * (attempt + 1))
        if not ok:
            missing.append(f"{package['name']} {package['version']}")
    if missing:
        print(f"could not fetch {len(missing)} package(s): {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"{len(packages)} packages in {out}, each matching packages.lock")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
