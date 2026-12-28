#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -eu
case "$1" in ''|*[!a-f0-9]*) exit 2 ;; esac
root=/tmp/pulse-rust
id=$1
work=$root/work/$id
libraries=$work/.libraries
trap 'rm -rf "$work"' EXIT
mkdir -p "$libraries"

set -- "$root/deps/wasm"/libcudaq_pulse-*.rlib "$root/deps/wasm"/libserde_json-*.rlib
if [ "$#" -ne 2 ] || [ ! -f "$1" ] || [ ! -f "$2" ]; then
    printf '%s\n' 'The pinned Rust SDK libraries are unavailable.'
    exit 2
fi
cudaq_pulse=$1
serde_json=$2

exec 3< "/mnt/sources-$id.txt"
IFS= read -r target <&3
IFS= read -r file_count <&3
index=0
while [ "$index" -lt "$file_count" ]; do
    IFS= read -r path <&3
    file=$work/$path
    mkdir -p "${file%/*}"
    cp "/mnt/source-$id-$index.rs" "$file"
    index=$((index + 1))
done
cp "/mnt/target-$id.json" "$work/$target"

rustc=$root/rust/bin/rustc
IFS= read -r crate_count <&3
index=0
while [ "$index" -lt "$crate_count" ]; do
    IFS= read -r source <&3
    IFS= read -r manifest <&3
    IFS= read -r edition <&3
    IFS= read -r crate <&3
    IFS= read -r package <&3
    IFS= read -r version <&3
    IFS= read -r dependency_count <&3
    set -- "$rustc" --sysroot "$root/rust" --target wasm32-unknown-unknown \
        --edition="$edition" --crate-name "$crate" -C opt-level=s -C panic=abort -C lto=off \
        -L "dependency=$root/deps/wasm" -L "dependency=$root/deps/host" -L "dependency=$libraries" \
        --remap-path-prefix="$work=/pulse-lab/rust-recorder"
    while [ "$dependency_count" -gt 0 ]; do
        IFS= read -r alias <&3
        IFS= read -r archive <&3
        case "$archive" in
            cudaq_pulse) library=$cudaq_pulse ;;
            serde_json) library=$serde_json ;;
            *) library=$libraries/$archive ;;
        esac
        set -- "$@" --extern "$alias=$library"
        dependency_count=$((dependency_count - 1))
    done
    if [ "$index" -eq "$((crate_count - 1))" ]; then
        set -- "$@" --crate-type cdylib -C strip=symbols -C link-arg=--lto-O0 \
            -C link-arg=--max-memory=67108864 -o "$work/recorder.wasm"
    else
        set -- "$@" --crate-type rlib -C "metadata=pulse_lab_$index" -o "$libraries/lib$crate-lab$index.rlib"
    fi
    (
        if [ -n "$manifest" ]; then
            release=${version%%+*}
            base=${release%%-*}
            minor_and_patch=${base#*.}
            pre=
            case "$release" in *-*) pre=${release#*-} ;; esac
            export CARGO_MANIFEST_DIR="$work/${manifest%/*}" CARGO_MANIFEST_PATH="$work/$manifest"
            export CARGO_PKG_NAME="$package" CARGO_PKG_VERSION="$version"
            export CARGO_PKG_VERSION_MAJOR="${base%%.*}" CARGO_PKG_VERSION_MINOR="${minor_and_patch%%.*}"
            export CARGO_PKG_VERSION_PATCH="${minor_and_patch#*.}" CARGO_PKG_VERSION_PRE="$pre"
            cd "$CARGO_MANIFEST_DIR"
        fi
        LD_LIBRARY_PATH="$root/runtime/lib/i386-linux-gnu:$root/runtime/usr/lib/i386-linux-gnu:$root/rust/lib" \
            "$@" "$work/$source" 3<&-
    )
    index=$((index + 1))
done
cp "$work/recorder.wasm" "/mnt/recorder-$id.wasm"
