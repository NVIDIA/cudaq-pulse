# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# A pickled Python program records this stamp. The C library reports the
# same stamp for the native sources and LLVM they were built with.
file(GLOB_RECURSE _cudaq_pulse_native_sources CONFIGURE_DEPENDS
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/*.cpp"
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/*.h"
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/*.td"
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/include/cudaq-pulse/Packed/*.inc"
  "${CUDAQ_PULSE_SOURCE_DIR}/core/mlir/core/*.inc")
set(_build_stamp_dir "${CUDAQ_PULSE_BINARY_DIR}/core/mlir/bindings")
set(_build_stamp_sources "${_build_stamp_dir}/build_stamp_sources.txt")
list(JOIN _cudaq_pulse_native_sources "\n" _build_stamp_list)
file(CONFIGURE OUTPUT "${_build_stamp_sources}" CONTENT "${_build_stamp_list}\n")
set(CUDAQ_PULSE_BUILD_STAMP "${_build_stamp_dir}/build_stamp.cpp")
add_custom_command(
  OUTPUT "${CUDAQ_PULSE_BUILD_STAMP}"
  COMMAND "${CMAKE_COMMAND}" "-DSOURCES=${_build_stamp_sources}"
    "-DLLVM_VERSION=${LLVM_PACKAGE_VERSION}" "-DOUTPUT=${CUDAQ_PULSE_BUILD_STAMP}"
    -P "${CUDAQ_PULSE_SOURCE_DIR}/cmake/write_build_stamp.cmake"
  DEPENDS ${_cudaq_pulse_native_sources} "${_build_stamp_sources}"
    "${CUDAQ_PULSE_SOURCE_DIR}/cmake/write_build_stamp.cmake"
  COMMENT "Stamping the native build"
  VERBATIM)
add_custom_target(CudaqPulseBuildStamp DEPENDS "${CUDAQ_PULSE_BUILD_STAMP}")
