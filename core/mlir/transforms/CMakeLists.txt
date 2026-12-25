# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# BroadcastLines.cpp registers its pass itself, and its object file goes
# into the native module and cudaq-pulse-opt directly, not through this
# library: the object files of the other passes, and of the binaries that
# list the passes, are then the same with it as without it.
set(LLVM_OPTIONAL_SOURCES BroadcastLines.cpp)
add_library(CudaqPulseBroadcastLines OBJECT BroadcastLines.cpp)
add_dependencies(CudaqPulseBroadcastLines CudaqPulsePulseIncGen)
set_target_properties(CudaqPulseBroadcastLines PROPERTIES POSITION_INDEPENDENT_CODE ON)
llvm_update_compile_flags(CudaqPulseBroadcastLines)

# RunOutLoops.cpp, the same way.
set(LLVM_OPTIONAL_SOURCES BroadcastLines.cpp RunOutLoops.cpp)
add_library(CudaqPulseRunOutLoops OBJECT RunOutLoops.cpp)
add_dependencies(CudaqPulseRunOutLoops CudaqPulsePulseIncGen)
set_target_properties(CudaqPulseRunOutLoops PROPERTIES POSITION_INDEPENDENT_CODE ON)
llvm_update_compile_flags(CudaqPulseRunOutLoops)

# Definitions.cpp, the same way: makeCallee (Definitions.h), which a host
# that resolves calls to calibration definitions links, and
# pulse-make-callees.
set(LLVM_OPTIONAL_SOURCES BroadcastLines.cpp RunOutLoops.cpp Definitions.cpp)
add_library(CudaqPulseDefinitions OBJECT Definitions.cpp)
add_dependencies(CudaqPulseDefinitions CudaqPulsePulseIncGen CudaqPulseClassicalIncGen)
set_target_properties(CudaqPulseDefinitions PROPERTIES POSITION_INDEPENDENT_CODE ON)
llvm_update_compile_flags(CudaqPulseDefinitions)

# ProgramWindow.cpp, the same way: programWindow (ProgramWindow.h), which
# cuts a program into the programs a controller runs back to back, and
# pulse-program-window.
set(LLVM_OPTIONAL_SOURCES BroadcastLines.cpp RunOutLoops.cpp Definitions.cpp ProgramWindow.cpp)
add_library(CudaqPulseProgramWindow OBJECT ProgramWindow.cpp)
add_dependencies(CudaqPulseProgramWindow CudaqPulsePulseIncGen CudaqPulseClassicalIncGen)
set_target_properties(CudaqPulseProgramWindow PROPERTIES POSITION_INDEPENDENT_CODE ON)
llvm_update_compile_flags(CudaqPulseProgramWindow)

add_mlir_dialect_library(CudaqPulsePulseTransforms
  PulseVerify.cpp
  StatedPeriods.cpp
  PermutedRounds.cpp
  PulseCallCheck.cpp
  PulseVerifyCoupled.cpp
  PulseProgramLimits.cpp
  Canonicalize.cpp
  VirtualZ.cpp
  Fusion.cpp
  FuseRounds.cpp
  Rewrite.cpp
  ScheduleAlap.cpp
  ScheduleCalls.cpp
  TimelineRounds.cpp
  PulseExpandCalls.cpp
  ScheduleAlapCoupled.cpp
  ClassicalCheck.cpp
  FrameChanges.cpp
  ToneChangesCoupled.cpp
  ToneChanges.cpp
  LowerSelects.cpp

  DEPENDS
  CudaqPulsePulseIncGen
  CudaqPulseClassicalIncGen
  CudaqPulseSimulationIncGen

  LINK_LIBS PUBLIC
  CudaqPulsePulse
  CudaqPulseClassical
  CudaqPulseSimulation
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRFuncDialect
  MLIRArithDialect
  MLIRSCFDialect
  MLIRTransformUtils
  MLIRPresburger
)
