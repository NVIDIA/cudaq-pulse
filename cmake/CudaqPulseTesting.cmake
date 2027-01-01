# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

include_guard(DIRECTORY)

option(CUDAQ_PULSE_BUILD_TESTS "Build the cudaq-pulse test suites" ON)
if(NOT CUDAQ_PULSE_BUILD_TESTS)
  return()
endif()
if(NOT CUDAQ_PULSE_BUILD_PYTHON OR NOT CUDAQ_PULSE_BUILD_OPT)
  message(FATAL_ERROR
    "The tests need both the Python package and cudaq-pulse-opt: configure "
    "with CUDAQ_PULSE_BUILD_PYTHON and CUDAQ_PULSE_BUILD_OPT ON, or with "
    "-DCUDAQ_PULSE_BUILD_TESTS=OFF.")
endif()

enable_testing()
find_package(Threads REQUIRED)

set(CUDAQ_PULSE_TOOLS_DIR "${LLVM_RUNTIME_OUTPUT_INTDIR}")

# The pass-plugin example is built and loaded by the lit suite.
add_subdirectory(${CUDAQ_PULSE_SOURCE_DIR}/examples/custom_passes/cpp
                 ${CUDAQ_PULSE_BINARY_DIR}/examples/custom_passes)
set(CUDAQ_PULSE_EXAMPLE_PLUGIN
    "${CUDAQ_PULSE_BINARY_DIR}/lib/PulseExamplePlugin${LLVM_PLUGIN_EXT}")
if(CUDAQ_PULSE_BUILD_CAPI)
  set(CUDAQ_PULSE_CAPI_TEST "${CUDAQ_PULSE_BINARY_DIR}/cqp-capi-test${CMAKE_EXECUTABLE_SUFFIX}")
  set(CUDAQ_PULSE_CAPI_MODULE_TEST "${CUDAQ_PULSE_BINARY_DIR}/cqp-capi-module-test${CMAKE_EXECUTABLE_SUFFIX}")
  file(MAKE_DIRECTORY "${CUDAQ_PULSE_BINARY_DIR}/test/CAPI")
endif()
configure_file(
  ${CUDAQ_PULSE_SOURCE_DIR}/test/lit.site.cfg.py.in
  ${CUDAQ_PULSE_BINARY_DIR}/test/lit.site.cfg.py
  @ONLY)

# lit ships only as a console script (there is no runnable `lit.__main__`).
# Resolve it from the configured interpreter's own environment and run it
# through that interpreter so the launcher matches the installed packages.
get_filename_component(_cudaq_pulse_python_bindir "${Python_EXECUTABLE}" DIRECTORY)
find_program(CUDAQ_PULSE_LIT_EXECUTABLE NAMES lit
  HINTS "${_cudaq_pulse_python_bindir}"
  NO_DEFAULT_PATH)
if(NOT CUDAQ_PULSE_LIT_EXECUTABLE)
  message(FATAL_ERROR
    "lit was not found next to ${Python_EXECUTABLE}. Install the test "
    "dependencies with `uv sync` or `pip install lit`, or configure with "
    "-DCUDAQ_PULSE_BUILD_TESTS=OFF.")
endif()

set(_cudaq_pulse_lit_command
  ${Python_EXECUTABLE} ${CUDAQ_PULSE_LIT_EXECUTABLE} -sv
  ${CUDAQ_PULSE_BINARY_DIR}/test)
set(_cudaq_pulse_pytest_command
  ${CMAKE_COMMAND} -E env "PYTHONPATH=${CUDAQ_PULSE_PYTHONPATH}"
  ${Python_EXECUTABLE} ${CUDAQ_PULSE_SOURCE_DIR}/tests/_run.py
  ${CUDAQ_PULSE_SOURCE_DIR}/tests -q)

add_executable(cudaq-pulse-controller-unroll-test
  ${CUDAQ_PULSE_SOURCE_DIR}/test/Tools/controller_unroll_test.cpp)
target_compile_options(cudaq-pulse-controller-unroll-test PRIVATE -UNDEBUG)
target_link_libraries(cudaq-pulse-controller-unroll-test PRIVATE CudaqPulseCore)

# test/Python runs the frontend of the built package (%python).
add_custom_target(check-pulse-mlir
  COMMAND cudaq-pulse-controller-unroll-test
  COMMAND ${_cudaq_pulse_lit_command}
  DEPENDS cudaq-pulse-opt PulseExamplePlugin pulse cudaq-pulse-controller-unroll-test
  COMMENT "Running cudaq-pulse MLIR tests"
  USES_TERMINAL)

if(CUDAQ_PULSE_BUILD_CAPI)
  add_executable(cqp-capi-test EXCLUDE_FROM_ALL ${CUDAQ_PULSE_SOURCE_DIR}/test/CAPI/version.c)
  add_executable(cqp-capi-module-test EXCLUDE_FROM_ALL ${CUDAQ_PULSE_SOURCE_DIR}/test/CAPI/module.c)
  foreach(_capi_test IN ITEMS cqp-capi-test cqp-capi-module-test)
    set_target_properties(${_capi_test} PROPERTIES
      C_STANDARD 11 C_STANDARD_REQUIRED TRUE C_EXTENSIONS FALSE
      RUNTIME_OUTPUT_DIRECTORY "${CUDAQ_PULSE_BINARY_DIR}")
    target_compile_options(${_capi_test} PRIVATE -UNDEBUG -Wall -Wextra -Werror -pedantic)
    target_link_libraries(${_capi_test} PRIVATE cudaq_pulse_c Threads::Threads)
  endforeach()
  add_dependencies(cqp-capi-test cqp-capi-module-test)
  add_dependencies(check-pulse-mlir cqp-capi-test)

  add_custom_target(check-pulse-capi
    COMMAND ${_cudaq_pulse_lit_command} --filter " :: CAPI/"
    COMMAND "${Python_EXECUTABLE}" "${CUDAQ_PULSE_SOURCE_DIR}/tools/check-capi-abi.py"
      "$<TARGET_FILE:cudaq_pulse_c>"
    DEPENDS cqp-capi-test
    COMMENT "Checking the cudaq-pulse C API"
    USES_TERMINAL
    VERBATIM)
endif()

add_custom_target(check-pulse-python
  COMMAND ${_cudaq_pulse_pytest_command} -m "not gpu"
  DEPENDS pulse
  COMMENT "Running cudaq-pulse Python tests"
  USES_TERMINAL)

# The cuDensityMat runtime built against a host fake of cuDensityMat
# (tests/runtime/fake_cudensitymat), so its callback table, state handling and
# integrators are tested without CUDA.
add_executable(cudaq-pulse-cudm-host-test
  ${CUDAQ_PULSE_SOURCE_DIR}/core/runtime/cudm/cudm_runtime.cpp
  ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/fake_cudensitymat/fake_cudensitymat.cpp
  ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/cudm_callback_table_test.cpp)
target_include_directories(cudaq-pulse-cudm-host-test BEFORE PRIVATE
  ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/fake_cudensitymat/include
  ${CUDAQ_PULSE_SOURCE_DIR}/core/runtime/cudm)
target_link_libraries(cudaq-pulse-cudm-host-test PRIVATE Threads::Threads)

# The runtime's per-run table of classical handlers.
add_executable(cudaq-pulse-cudm-classical-test
  ${CUDAQ_PULSE_SOURCE_DIR}/core/runtime/cudm/cudm_runtime.cpp
  ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/fake_cudensitymat/fake_cudensitymat.cpp
  ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/cudm_classical_table_test.cpp)
target_include_directories(cudaq-pulse-cudm-classical-test BEFORE PRIVATE
  ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/fake_cudensitymat/include
  ${CUDAQ_PULSE_SOURCE_DIR}/core/runtime/cudm)
target_link_libraries(cudaq-pulse-cudm-classical-test PRIVATE Threads::Threads)

add_custom_target(check-pulse-runtime
  COMMAND cudaq-pulse-cudm-host-test
  COMMAND cudaq-pulse-cudm-classical-test
  DEPENDS cudaq-pulse-cudm-host-test cudaq-pulse-cudm-classical-test
  COMMENT "Running the cuDensityMat runtime host tests"
  USES_TERMINAL)

add_custom_target(check-pulse
  DEPENDS check-pulse-mlir check-pulse-python check-pulse-runtime)

add_test(NAME PulseMLIRTests COMMAND ${_cudaq_pulse_lit_command})
add_test(NAME PulseControllerUnrollTest COMMAND cudaq-pulse-controller-unroll-test)
set_tests_properties(PulseMLIRTests PulseControllerUnrollTest PROPERTIES LABELS "pulse;mlir")

add_test(NAME PulsePythonUnitTests
  COMMAND ${_cudaq_pulse_pytest_command} -m "not gpu")
set_tests_properties(PulsePythonUnitTests PROPERTIES LABELS "pulse;unit")

add_test(NAME PulseCuDensityMatHostTests COMMAND cudaq-pulse-cudm-host-test)
add_test(NAME PulseCuDensityMatClassicalTests COMMAND cudaq-pulse-cudm-classical-test)
set_tests_properties(PulseCuDensityMatClassicalTests PROPERTIES LABELS "pulse;unit")
set_tests_properties(PulseCuDensityMatHostTests PROPERTIES LABELS "pulse;unit")

if(NOT CUDAQ_PULSE_ENABLE_GPU)
  return()
endif()

# These private drivers are not installed. Without --gpu they verify
# cuDensityMat linkage and version discovery; with --gpu they require a usable
# device and exercise the basic cuDensityMat descriptors used by the runtime.
add_custom_target(check-pulse-cudm-link)
add_dependencies(check-pulse check-pulse-cudm-link)
set(_cudaq_pulse_smoke_targets "")
foreach(_major IN LISTS CUDAQ_PULSE_CUDA_MAJORS)
  set(_smoke cudaq-pulse-cudm-smoke-cu${_major})
  add_executable(${_smoke}
    ${CUDAQ_PULSE_SOURCE_DIR}/tests/runtime/cudm_runtime_smoke.cpp)
  target_link_libraries(${_smoke} PRIVATE
    cudm_runtime_cu${_major}
    cudaq_pulse_cuda${_major})
  set_target_properties(${_smoke} PROPERTIES
    BUILD_RPATH "$<TARGET_FILE_DIR:cudm_runtime_cu${_major}>;${CUDAQ_PULSE_CUDA${_major}_LIBRARY_DIRS}")
  list(APPEND _cudaq_pulse_smoke_targets ${_smoke})

  add_test(NAME PulseCuDensityMatLinkSmokeCu${_major} COMMAND ${_smoke})
  set_tests_properties(PulseCuDensityMatLinkSmokeCu${_major} PROPERTIES
    LABELS "pulse;gpu-build")
  add_custom_target(check-pulse-cudm-link-cu${_major}
    COMMAND ${_smoke}
    DEPENDS ${_smoke}
    COMMENT "Checking cuDensityMat linkage for CUDA ${_major}"
    USES_TERMINAL)
  add_dependencies(check-pulse-cudm-link check-pulse-cudm-link-cu${_major})

  add_test(NAME PulseCuDensityMatGpuSmokeCu${_major} COMMAND ${_smoke} --gpu)
  set_tests_properties(PulseCuDensityMatGpuSmokeCu${_major} PROPERTIES
    LABELS "pulse;gpu")
endforeach()

# The Python GPU suite runs against whichever runtime the loader selects from
# the installed [cuNN] extra.
add_test(NAME PulsePythonGpuTests COMMAND ${_cudaq_pulse_pytest_command} -m gpu)
set_tests_properties(PulsePythonGpuTests PROPERTIES LABELS "pulse;gpu")

# VERBATIM escapes the label's `$` for the build tool: unescaped, Ninja reads
# it as a line continuation and ctest gets a filter that matches no test.
# --no-tests=error makes an empty selection fail rather than pass.
add_custom_target(check-pulse-gpu
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --no-tests=error -L "^gpu$"
  DEPENDS ${_cudaq_pulse_smoke_targets} pulse
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  COMMENT "Running cudaq-pulse cuDensityMat and numerical GPU tests"
  USES_TERMINAL
  VERBATIM)
