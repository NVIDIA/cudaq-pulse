# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(cudaq_pulse_c SHARED
  lib/Classical.cpp
  lib/CpuSimulationModule.cpp
  lib/Errors.cpp
  lib/GpuRuntime.cpp
  lib/GpuSimulationModule.cpp
  lib/Limits.cpp
  lib/Load.cpp
  lib/Module.cpp
  lib/Simulation.cpp
  lib/Status.cpp
  lib/Target.cpp
  lib/Version.cpp
  lib/Walk.cpp
  ../mlir/core/WithoutCouplingLines.cpp
  $<TARGET_OBJECTS:CudaqPulseBroadcastLines>
  "${CUDAQ_PULSE_BUILD_STAMP}")
target_link_libraries(cudaq_pulse_c PRIVATE CudaqPulseCore)
add_dependencies(cudaq_pulse_c CudaqPulseBuildStamp)
target_include_directories(cudaq_pulse_c PRIVATE
  "${CUDAQ_PULSE_SOURCE_DIR}/core/runtime/cudm")
foreach(_major IN LISTS CUDAQ_PULSE_CUDA_MAJORS)
  target_compile_definitions(cudaq_pulse_c PRIVATE CQP_BUILT_CUDA${_major}=1)
endforeach()
target_include_directories(cudaq_pulse_c PUBLIC
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set_target_properties(cudaq_pulse_c PROPERTIES
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN TRUE
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
set(_abi_header "${CMAKE_CURRENT_SOURCE_DIR}/include/cudaq-pulse-c/cudaq_pulse.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_abi_header}")
file(STRINGS "${_abi_header}" _abi_define REGEX "^#define CQP_ABI_MAJOR [0-9]+$")
if(NOT _abi_define MATCHES "^#define CQP_ABI_MAJOR ([0-9]+)$")
  message(FATAL_ERROR "CQP_ABI_MAJOR is missing from cudaq_pulse.h")
endif()
if(CMAKE_MATCH_1 GREATER 0)
  set_target_properties(cudaq_pulse_c PROPERTIES SOVERSION "${CMAKE_MATCH_1}")
endif()

if(APPLE)
  set(_exports "${CMAKE_CURRENT_SOURCE_DIR}/exports.darwin.txt")
  target_link_options(cudaq_pulse_c PRIVATE "LINKER:-exported_symbols_list,${_exports}")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_exports "${CMAKE_CURRENT_SOURCE_DIR}/exports.linux.map")
  target_link_options(cudaq_pulse_c PRIVATE
    "LINKER:--version-script=${_exports}" "LINKER:--exclude-libs,ALL")
else()
  message(FATAL_ERROR "CUDAQ_PULSE_BUILD_CAPI is supported on macOS and Linux")
endif()
set_property(TARGET cudaq_pulse_c APPEND PROPERTY LINK_DEPENDS "${_exports}")

install(TARGETS cudaq_pulse_c
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  COMPONENT CudaqPulseCAPI)
install(DIRECTORY include/cudaq-pulse-c
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  COMPONENT CudaqPulseCAPI)

include(CudaqPulseNotices)
set(_capi_notices "${CMAKE_CURRENT_BINARY_DIR}/THIRD_PARTY_NOTICES")
set(_capi_license_dir "${CMAKE_INSTALL_DATADIR}/licenses/cudaq-pulse-c")
cudaq_pulse_third_party_notices(GENERATE
  NOTICES "${_capi_notices}" COMPONENT CudaqPulseCAPI TARGETS cudaq_pulse_c)
install(FILES "${CUDAQ_PULSE_SOURCE_DIR}/LICENSE"
  "${CUDAQ_PULSE_SOURCE_DIR}/NOTICE" "${_capi_notices}"
  DESTINATION "${_capi_license_dir}" COMPONENT CudaqPulseCAPI)
install(DIRECTORY "${CUDAQ_PULSE_SOURCE_DIR}/LICENSES"
  DESTINATION "${_capi_license_dir}" COMPONENT CudaqPulseCAPI)
