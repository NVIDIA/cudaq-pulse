#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
mkdir -p /tmp/pulse-rust
mount -t tmpfs -o size=768m,exec tmpfs /tmp/pulse-rust
tar -xf /mnt/pulse-toolchain.tar -C /tmp/pulse-rust
ln -s /tmp/pulse-rust/runtime/lib/i386-linux-gnu/ld-linux.so.2 /lib/ld-linux.so.2
mkdir -p /tmp/pulse-rust/work/src
