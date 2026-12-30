# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
  ControllerUnroll.cpp
  ControllerUnrollExpansion.cpp
  CpuOperatorEvolution.cpp
  CpuPropagator.cpp
  DetectorLeases.cpp
  EventTiming.cpp
  EventWalk.cpp
  InPlacePool.cpp
  Loader.cpp
  LoaderCoupled.cpp
  Module.cpp
  OperatorProgram.cpp
  Packed.cpp
  PackedCoupled.cpp
  PassPipeline.cpp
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
  MLIRAsmParser
  MLIRArithDialect
  MLIRBytecodeReader
  MLIRBytecodeWriter
  MLIRComplexDialect
  MLIRFuncDialect
  MLIRParser
  MLIRSCFDialect
  MLIRTransforms
  MLIRUBDialect)

target_sources(CudaqPulseCore PRIVATE Lowering.cpp)
add_dependencies(CudaqPulseCore CudaqPulseQOpIncGen)
if(EMSCRIPTEN)
  target_compile_options(CudaqPulseCore PRIVATE -fexceptions)
  # Spend optimization on the density-matrix time step while keeping the
  # compiler, scheduler, and export code optimized for browser download size.
  set_source_files_properties(CpuOperatorEvolution.cpp CpuPropagator.cpp
    PROPERTIES COMPILE_OPTIONS -O3)
else()
  find_package(Threads REQUIRED)
  target_sources(CudaqPulseCore PRIVATE Jit.cpp RuntimeLibraries.cpp)
  add_dependencies(CudaqPulseCore CudaqPulseCuDensityMatIncGen)
  target_link_libraries(CudaqPulseCore PRIVATE
    CudaqPulseQOpToCuDensityMat
    CudaqPulseCuDensityMatToLLVM
    MLIRArithToLLVM
    MLIRBuiltinToLLVMIRTranslation
    MLIRExecutionEngine
    MLIRFuncToLLVM
    MLIRLLVMDialect
    MLIRLLVMToLLVMIRTranslation
    MLIRReconcileUnrealizedCasts
    Threads::Threads
    ${CMAKE_DL_LIBS})
endif()
