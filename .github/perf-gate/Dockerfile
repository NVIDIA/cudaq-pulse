# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The perf gate's image (ci.yml, perf-gate): the gate's base image with the
# compiler, Valgrind and the tools the job runs, exactly as packages.lock
# lists them (an Ubuntu archive snapshot's packages, pinned by version and
# SHA-256). The build reads them from debs/ beside this file, which
# fetch-debs.py fills, and fetches nothing: no package server is reached at
# build time or when the gate runs (CONTRIBUTING.md, The perf gate).
#
#   python3 .github/perf-gate/fetch-debs.py .github/perf-gate/debs
#   docker build .github/perf-gate

FROM ubuntu:24.04@sha256:24737cef17f4e22b1977df7d9a05e77c4e28b7da5b8911f8d8ccda136bf3573c

LABEL org.opencontainers.image.source="https://github.com/NVIDIA/cudaq-pulse"
LABEL org.opencontainers.image.description="cudaq-pulse perf gate toolchain (Ubuntu 24.04, snapshot packages)"

COPY packages.lock /usr/share/perf-gate/packages.lock

# Every listed file must be in debs/ with the lock's hash; apt installs them
# from there alone (no package lists), and each installed version must be
# the lock's.
RUN --mount=type=bind,source=debs,target=/debs \
    set -eu; \
    lock=/usr/share/perf-gate/packages.lock; \
    awk '!/^#/ && NF { n = split($4, p, "/"); print $6 "  /debs/" p[n] }' "$lock" \
      | sha256sum --strict --quiet -c -; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      $(awk '!/^#/ && NF { n = split($4, p, "/"); print "/debs/" p[n] }' "$lock"); \
    awk '!/^#/ && NF { print $1 ":" $3, $2 }' "$lock" | while read -r package version; do \
      installed="$(dpkg-query -W -f '${Version}' "$package")"; \
      [ "$installed" = "$version" ] || { echo "$package: $installed, not $version" >&2; exit 1; }; \
    done

CMD ["/bin/bash"]
