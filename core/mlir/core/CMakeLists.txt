# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(Threads REQUIRED)
add_library(CudaqPulseCore STATIC
  CalibrationDefinitionsCore.cpp
  ContextDialects.cpp
  Contexts.cpp
  ControlSystemAttributes.cpp
  ControllerDetail.cpp
  ControllerDetailCoupled.cpp
  ControllerExportClassical.cpp
  ControllerExportHash.cpp
  ControllerExportPartition.cpp
  ControllerExportValue.cpp
  ControllerExportWaveforms.cpp
  CpuOperatorEvolution.cpp
  CpuPropagator.cpp
  DetectorLeases.cpp
  EventTiming.cpp
  EventWalk.cpp
  InPlacePool.cpp
  Jit.cpp
  Loader.cpp
  LoaderCoupled.cpp
  Module.cpp
  OperatorProgram.cpp
  Packed.cpp
  PackedCoupled.cpp
  PassPipeline.cpp
  RuntimeLibraries.cpp
  Schedule.cpp
  SegmentBoundaries.cpp
  SimulationStops.cpp
  SiteTree.cpp
  TimingBreaks.cpp
  $<TARGET_OBJECTS:CudaqPulseDefinitions>)
# InPlacePool derives from an LLVM class built without RTTI.
set_source_files_properties(InPlacePool.cpp PROPERTIES COMPILE_OPTIONS
  "$<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fno-rtti>")
set_target_properties(CudaqPulseCore PROPERTIES
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN TRUE)
# Match the optimization level used for the packed decoder in the native extension.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(CudaqPulseCore PRIVATE
    "$<$<CONFIG:Release,MinSizeRel,RelWithDebInfo>:-Os>")
endif()
target_include_directories(CudaqPulseCore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
add_dependencies(CudaqPulseCore
  CudaqPulseDialectSourceInc
  CudaqPulsePulseIncGen
  CudaqPulseClassicalIncGen
  CudaqPulseSimulationIncGen)
target_link_libraries(CudaqPulseCore PRIVATE
  CudaqPulsePulse
  CudaqPulseClassical
  CudaqPulseSimulation
  CudaqPulseQOp
  CudaqPulsePulseTransforms
  CudaqPulseRunOutLoops
  CudaqPulsePulseToQOp
  CudaqPulseQOpToCuDensityMat
  CudaqPulseCuDensityMatToLLVM
  MLIRAsmParser
  MLIRArithDialect
  MLIRBytecodeReader
  MLIRBytecodeWriter
  MLIRBuiltinToLLVMIRTranslation
  MLIRComplexDialect
  MLIRExecutionEngine
  MLIRFuncDialect
  MLIRLLVMToLLVMIRTranslation
  MLIRParser
  MLIRSCFDialect
  MLIRTransforms
  MLIRUBDialect
  Threads::Threads
  ${CMAKE_DL_LIBS})

target_sources(CudaqPulseCore PRIVATE Lowering.cpp)
add_dependencies(CudaqPulseCore CudaqPulseCuDensityMatIncGen CudaqPulseQOpIncGen)
target_link_libraries(CudaqPulseCore PRIVATE
  MLIRArithToLLVM
  MLIRFuncToLLVM
  MLIRLLVMDialect
  MLIRReconcileUnrealizedCasts)
