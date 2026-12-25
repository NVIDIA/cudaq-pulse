# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(CudaqPulseCore STATIC Packed.cpp PackedCoupled.cpp Module.cpp PassPipeline.cpp Schedule.cpp)
set_target_properties(CudaqPulseCore PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN TRUE)
# Match the optimization level used for the packed decoder in the native extension.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(CudaqPulseCore PRIVATE
    "$<$<CONFIG:Release,MinSizeRel,RelWithDebInfo>:-Os>")
endif()
target_include_directories(CudaqPulseCore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
add_dependencies(CudaqPulseCore
  CudaqPulsePulseIncGen
  CudaqPulseClassicalIncGen
  CudaqPulseSimulationIncGen)
target_link_libraries(CudaqPulseCore PRIVATE
  CudaqPulsePulse
  CudaqPulseClassical
  CudaqPulseSimulation
  CudaqPulsePulseTransforms
  CudaqPulseRunOutLoops
  CudaqPulsePulseToQOp
  CudaqPulseQOpToCuDensityMat
  CudaqPulseCuDensityMatToLLVM
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRSCFDialect
  MLIRTransforms
  MLIRUBDialect)
