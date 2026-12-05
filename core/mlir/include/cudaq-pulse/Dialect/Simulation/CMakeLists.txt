# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(LLVM_TARGET_DEFINITIONS SimulationOps.td)
mlir_tablegen(SimulationOps.h.inc -gen-op-decls)
mlir_tablegen(SimulationOps.cpp.inc -gen-op-defs)
mlir_tablegen(SimulationDialect.h.inc -gen-dialect-decls -dialect=simulation)
mlir_tablegen(SimulationDialect.cpp.inc -gen-dialect-defs -dialect=simulation)

add_public_tablegen_target(CudaqPulseSimulationIncGen)
add_dependencies(CudaqPulseSimulationIncGen CudaqPulsePulseIncGen)

set(LLVM_TARGET_DEFINITIONS SimulationOps.td)
mlir_tablegen(SimulationDialect.md -gen-dialect-doc -dialect=simulation)
add_custom_target(CudaqPulseSimulationDocGen
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/SimulationDialect.md)
