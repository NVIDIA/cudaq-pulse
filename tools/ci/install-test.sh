#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Install cudaq-pulse from a directory of built wheels into fresh virtual
# environments and test the installed package. cudaq-pulse and the
# cudaq-pulse-tools it requires are both installed from that directory, never
# from an index; their other dependencies come from the index. The tests run
# from a copy of tests/ outside the checkout, so the source tree is never
# importable.
#
# Usage: tools/ci/install-test.sh [--python PY] [--wheelhouse DIR]
#                                 [--driver-only] [--allow-old-driver]
#                                 [--toolchain PREFIX] [--level N]
#                                 [--shard I/N] MODE...
#
# Modes:
#   base      install cudaq-pulse; compile a kernel (on a free-threaded
#             Python, without the GIL turning on), run the installed
#             cudaq-pulse-opt on it, the doctor (which must pass on CPU
#             simulation alone, with no CUDA extra), and
#             pytest -m "not gpu"; then, installed without its dependencies,
#             the doctor must fail and name the missing cudaq-pulse-tools
#   plugin    build the example pass plugin against the MLIR toolchain
#             (--toolchain, or tools/fetch-mlir-toolchain.py's) and run the
#             lit suite against the installed cudaq-pulse-opt
#             (tools/ci/opt-plugin-test.sh)
#   extras    install [cu12] and [cu13], each in its own environment; the
#             doctor must load every library and report that no device is
#             present
#   gpu-cu12  install [cu12] in a fresh environment; the doctor must pass and
#   gpu-cu13  pytest -m gpu must succeed (likewise for [cu13])
#   gpu       gpu-cu12, then gpu-cu13
#
# The GPU modes read the driver's CUDA version from libcuda.so.1 first. A
# driver older than the extra's minimum (CUDA 12.0 for [cu12], CUDA 13.0 for
# [cu13]) fails the test, unless --allow-old-driver is given: then the doctor
# must refuse that driver by name, and the GPU tests are not run.
# --driver-only fails if a CUDA toolkit is present, so that the GPU modes
# prove the extras alone supply every CUDA library.
#
# --level N runs the tests of level N and lower in base mode (every level
# without it), and --shard I/N part I of N of them (tests/_shard.py).

set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python="python3"
wheelhouse="${repo_root}/wheelhouse"
driver_only=false
allow_old_driver=false
toolchain_args=()
pytest_args=()
modes=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python) python="$2"; shift 2 ;;
    --wheelhouse) wheelhouse="$(cd "$2" && pwd)"; shift 2 ;;
    --driver-only) driver_only=true; shift ;;
    --allow-old-driver) allow_old_driver=true; shift ;;
    --toolchain) toolchain_args=(--toolchain "$(cd "$2" && pwd)"); shift 2 ;;
    --level)
      [[ "$2" =~ ^[0-3]$ ]] || { echo "error: --level takes 0 to 3, not $2" >&2; exit 2; }
      pytest_args+=(--level "$2"); shift 2 ;;
    --shard)
      [[ "$2" =~ ^[1-9][0-9]*/[1-9][0-9]*$ ]] || { echo "error: --shard takes I/N, not $2" >&2; exit 2; }
      pytest_args+=("--shard=$2"); shift 2 ;;
    base | plugin | extras | gpu) modes+=("$1"); shift ;;
    gpu-cu12 | gpu-cu13) modes+=("$1"); shift ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ ${#modes[@]} -eq 0 ]]; then
  echo "error: no mode given (base, plugin, extras, gpu-cu12, gpu-cu13, gpu)" >&2
  exit 2
fi

shopt -s nullglob
wheels=("$wheelhouse"/cudaq_pulse-*.whl)
shopt -u nullglob
if [[ ${#wheels[@]} -eq 0 ]]; then
  echo "error: no cudaq_pulse-*.whl in $wheelhouse" >&2
  exit 1
fi
version="$(basename "${wheels[0]}" | cut -d- -f2)"
shopt -s nullglob
tools_wheels=("$wheelhouse"/cudaq_pulse_tools-"${version}"-*.whl)
shopt -u nullglob
if [[ ${#tools_wheels[@]} -eq 0 ]]; then
  echo "error: no cudaq_pulse_tools-${version}-*.whl in $wheelhouse; cudaq-pulse" \
    "${version} requires it" >&2
  exit 1
fi
test_requirements=("pytest>=8" "pytest-xdist>=3.6" "hypothesis>=6")

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

venv=""

# new_venv NAME REQUIREMENT...: create $work/NAME, install into it, set $venv.
# cudaq-pulse and cudaq-pulse-tools come from the wheelhouse alone (--no-index),
# so that a release of the same version on the index is never tested instead;
# the second install adds their other dependencies and REQUIREMENTs.
new_venv() {
  venv="${work}/$1"
  shift
  echo "::group::Install $* into a fresh environment"
  "$python" -m venv "$venv"
  "${venv}/bin/python" -m pip install --quiet --no-cache-dir --upgrade pip
  "${venv}/bin/python" -m pip install --no-cache-dir --no-index --no-deps \
    --find-links "$wheelhouse" "cudaq-pulse==${version}" "cudaq-pulse-tools==${version}"
  "${venv}/bin/python" -m pip install --no-cache-dir "$@"
  "${venv}/bin/python" -m pip list
  echo "::endgroup::"
}

in_venv() {
  (cd "$work" && PATH="${venv}/bin:${PATH}" VIRTUAL_ENV="$venv" "$@")
}

drop_venv() {
  rm -rf "$venv"
  venv=""
}

run_pytest() {
  local markers="$1" dir parallel=() selected=() threads=()
  # The CPU suite runs in one worker process per CPU, an idle worker taking
  # tests from a busy one (pytest-xdist); in one process it outlasts the
  # job. The GPU tests share one device and stay in one process. One BLAS
  # and OpenMP thread per worker, as in ci.yml's test job: a worker per CPU
  # already fills the machine, and a BLAS thread per CPU in each worker as
  # well makes the numerical tests many times slower on Linux.
  if [[ "$markers" == "not gpu" ]]; then
    parallel=(-n auto --dist worksteal)
    threads=(OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1)
    # --level and --shard: which of the CPU tests run.
    selected=(${pytest_args[@]+"${pytest_args[@]}"})
  fi
  dir="${work}/tests-$(basename "$venv")"
  mkdir -p "$dir"
  # The files cibuildwheel gives a wheel's tests: test-sources of
  # [tool.cibuildwheel] in pyproject.toml, the one list of them. The check
  # fails here, before the long run, if the copy lacks one.
  "${venv}/bin/python" "${repo_root}/tests/_sources.py" copy "$dir"
  (cd "$dir" && "${venv}/bin/python" tests/_sources.py check)
  # A user's environment: no type checkers or matplotlib, and the slim images
  # have no C compiler. Without these, their tests skip here instead of failing.
  (cd "$dir" && env ${threads[@]+"${threads[@]}"} PATH="${venv}/bin:${PATH}" VIRTUAL_ENV="$venv" \
    CUDAQ_PULSE_OPTIONAL_TOOLS="pyright,mypy,matplotlib,cc" \
    python tests/_run.py ${parallel[@]+"${parallel[@]}"} ${selected[@]+"${selected[@]}"} \
      -m "$markers")
}

cat >"${work}/smoke_compile.py" <<'EOF'
import sys
import sysconfig
from pathlib import Path

import cudaq_pulse as pulse

package = Path(pulse.__file__).resolve()
assert package.is_relative_to(Path(sys.prefix).resolve()), f"not installed: {package}"
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    assert not sys._is_gil_enabled(), "importing cudaq_pulse enabled the GIL"


@pulse.kernel
def rabi(qudit, duration: int, amplitude: float):
    drive_line = get_drive_line(qudit)
    drive(drive_line, square(duration, amplitude))


qs = pulse.quantum_system("transmon_surface17")
compiled = pulse.compile(rabi).lower(qs.qudits[0], 100, 0.5)
assert compiled.mlir().strip(), "compile produced no MLIR"
Path("kernel.mlir").write_text(compiled.mlir())
print(f"compiled from {package.parent} in {compiled.metrics.total_ms:.3f} ms")
EOF

cat >"${work}/invalid.mlir" <<'EOF'
func.func @main() {
  %d = arith.constant 0 : i64
  %a = arith.constant 0.1 : f64
  %w = pulse.square %d, %a, %a : i64, f64, f64 -> !pulse.waveform
  return
}
EOF

# expect_in FILE TEXT: fail unless FILE contains TEXT.
expect_in() {
  if ! grep -qF -- "$2" "${work}/$1"; then
    echo "error: cudaq-pulse-opt output $1 lacks '$2'" >&2
    exit 1
  fi
}

# The installed cudaq-pulse-opt verifies, schedules and lowers the kernel
# smoke_compile.py wrote, and pulse-verify rejects invalid IR with its
# diagnostic. The kernel is lowered, so already timed: the passes that take
# an unscheduled function (pulse-merge-waits, ...) ran in lower().
opt_checks() {
  in_venv cudaq-pulse-opt --pulse-verify kernel.mlir -o verified.mlir
  expect_in verified.mlir "pulse.drive"
  in_venv cudaq-pulse-opt --pulse-schedule-asap kernel.mlir -o scheduled.mlir
  expect_in scheduled.mlir "start_cycles = 0"
  in_venv cudaq-pulse-opt --pulse-to-qop --qop-to-cudm --cudm-to-llvm --canonicalize \
    --convert-arith-to-llvm --convert-func-to-llvm --reconcile-unrealized-casts \
    kernel.mlir -o lowered.mlir
  expect_in lowered.mlir "llvm.call @cudm_evolve"
  if in_venv cudaq-pulse-opt --pulse-verify invalid.mlir -o /dev/null 2>"${work}/invalid.err"; then
    echo "error: cudaq-pulse-opt accepted invalid.mlir" >&2
    exit 1
  fi
  expect_in invalid.err "'pulse.square' op duration must be positive, got 0"
}

# The cudaq-pulse-opt on PATH is the cudaq-pulse-tools wheel's, of this
# version, its --version prints that version, and the doctor finds it there.
driver_checks() {
  in_venv cudaq-pulse-opt --version >"${work}/version.out"
  in_venv python - "${work}/version.out" <<'EOF'
import importlib.metadata as m
import re
import sys

printed = open(sys.argv[1]).read()
version = m.version("cudaq-pulse-tools")
if not re.fullmatch(rf"cudaq-pulse-opt {re.escape(version)} \(LLVM [0-9][^ ]*\)\n", printed):
    sys.exit(f"error: cudaq-pulse-opt --version printed {printed!r}; expected version {version}")
EOF
  local found
  found="$(in_venv command -v cudaq-pulse-opt)"
  if [[ "$found" != "${venv}/bin/cudaq-pulse-opt" ]]; then
    echo "error: cudaq-pulse-opt on PATH is ${found}, not the installed wheel's" >&2
    exit 1
  fi
  in_venv python -c "import importlib.metadata as m; v = m.version('cudaq-pulse-tools'); \
assert v == '${version}', f'cudaq-pulse-tools {v} is installed, expected ${version}'"
  # No CUDA extra is installed, so the doctor passes on CPU simulation alone.
  in_venv python -m cudaq_pulse.doctor >"${work}/doctor.out"
  cat "${work}/doctor.out"
  expect_in doctor.out "MLIR driver (cudaq-pulse-opt): ${version} (LLVM "
  expect_in doctor.out "CPU simulation (NumPy reference): ok"
  expect_in doctor.out "Result: OK, compilation and CPU simulation work; GPU simulation is not set up."
}

# Installed with --no-deps, cudaq-pulse lacks cudaq-pulse-tools: the doctor
# must fail and say how to install it.
missing_driver_check() {
  echo "::group::Install cudaq-pulse without its dependencies"
  venv="${work}/no-deps"
  "$python" -m venv "$venv"
  "${venv}/bin/python" -m pip install --quiet --no-cache-dir --upgrade pip
  "${venv}/bin/python" -m pip install --no-cache-dir --no-index --no-deps \
    --find-links "$wheelhouse" "cudaq-pulse==${version}"
  "${venv}/bin/python" -m pip install --no-cache-dir numpy
  echo "::endgroup::"
  if in_venv python -m cudaq_pulse.doctor >"${work}/doctor.out" 2>&1; then
    cat "${work}/doctor.out"
    echo "error: the doctor passed without cudaq-pulse-tools installed" >&2
    exit 1
  fi
  cat "${work}/doctor.out"
  expect_in doctor.out "pip install cudaq-pulse-tools==${version}"
  drop_venv
}

# Exits 0 if a CUDA toolkit is visible: nvcc, a toolkit directory, a CUDA
# runtime on the loader path, or CUDA_HOME/CUDA_PATH.
toolkit_present() {
  local dir
  command -v nvcc && return 0
  for dir in /usr/local/cuda /usr/local/cuda-* /opt/cuda; do
    [[ -e "$dir" ]] && { echo "$dir"; return 0; }
  done
  ldconfig -p 2>/dev/null | grep -F 'libcudart.so' && return 0
  [[ -n "${CUDA_HOME:-}${CUDA_PATH:-}" ]] && { echo "CUDA_HOME/CUDA_PATH is set"; return 0; }
  return 1
}

# cuDriverGetVersion from the driver's libcuda.so.1 (12080 is CUDA 12.8), or
# 0 without a driver; read directly, not through cudaq-pulse.
driver_cuda_version() {
  "$python" - <<'EOF'
import ctypes

try:
    libcuda = ctypes.CDLL("libcuda.so.1")
except OSError:
    print(0)
else:
    version = ctypes.c_int(0)
    print(version.value if libcuda.cuDriverGetVersion(ctypes.byref(version)) == 0 else 0)
EOF
}

# gpu_extra cuNN: the GPU tests from a fresh environment with only [cuNN].
gpu_extra() {
  local extra="$1" minimum driver
  case "$extra" in
    cu12) minimum=12000 ;;
    cu13) minimum=13000 ;;
  esac
  if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
  driver="$(driver_cuda_version)"
  if [[ "$driver" -eq 0 ]]; then
    echo "error: no NVIDIA driver (libcuda.so.1 is not loadable)" >&2
    exit 1
  fi
  new_venv "gpu-${extra}" "cudaq-pulse[${extra}]==${version}" "${test_requirements[@]}"
  if [[ "$driver" -ge "$minimum" ]]; then
    in_venv python -m cudaq_pulse.doctor
    run_pytest "gpu"
  elif [[ "$allow_old_driver" == true ]]; then
    # The doctor must fail on the driver's age alone: every library loads,
    # and the message names the extra and its minimum driver.
    if in_venv python -m cudaq_pulse.doctor >"${work}/doctor.out" 2>&1; then
      cat "${work}/doctor.out"
      echo "error: the doctor accepted a driver older than [${extra}] supports" >&2
      exit 1
    fi
    cat "${work}/doctor.out"
    if ! grep -qF "cudaq-pulse[${extra}] needs driver" "${work}/doctor.out"; then
      echo "error: the doctor did not refuse the driver by its version" >&2
      exit 1
    fi
    in_venv python -m cudaq_pulse.doctor --expect-no-device
    echo "::notice::driver supports CUDA $((driver / 1000)).$((driver % 1000 / 10)), older than" \
      "[${extra}] needs: the doctor refused it as expected; GPU tests not run"
  else
    echo "error: the driver supports CUDA $((driver / 1000)).$((driver % 1000 / 10));" \
      "[${extra}] needs CUDA $((minimum / 1000)).0 or newer" >&2
    exit 1
  fi
  drop_venv
}

if [[ "$driver_only" == true ]] && found="$(toolkit_present)"; then
  echo "error: a CUDA toolkit is present (${found}); --driver-only tests machines" \
    "that have only the NVIDIA driver" >&2
  exit 1
fi

for mode in "${modes[@]}"; do
  case "$mode" in
    base)
      new_venv base "cudaq-pulse==${version}" "${test_requirements[@]}"
      in_venv python smoke_compile.py
      driver_checks
      opt_checks
      run_pytest "not gpu"
      drop_venv
      missing_driver_check
      ;;
    plugin)
      new_venv plugin "cmake>=3.30" "ninja>=1.11" "lit>=18"
      in_venv bash "${repo_root}/tools/ci/opt-plugin-test.sh" --python "${venv}/bin/python" \
        ${toolchain_args[@]+"${toolchain_args[@]}"}
      drop_venv
      ;;
    extras)
      for extra in cu12 cu13; do
        new_venv "$extra" "cudaq-pulse[${extra}]==${version}"
        in_venv python -m cudaq_pulse.doctor --expect-no-device
        drop_venv
      done
      ;;
    gpu-cu12 | gpu-cu13) gpu_extra "${mode#gpu-}" ;;
    gpu)
      gpu_extra cu12
      gpu_extra cu13
      ;;
  esac
done
