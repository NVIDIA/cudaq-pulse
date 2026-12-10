//===- InPlacePool.h - A thread pool that runs each task where it is given
//-===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// The pool of the contexts load() reads modules into (bindings.cpp,
// CompileThreads::Pool::Load). In a unit of its own, built without RTTI as
// LLVM is: it derives from an LLVM class.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_INPLACEPOOL_H
#define CUDAQ_PULSE_BINDINGS_INPLACEPOOL_H

namespace llvm {
class ThreadPoolInterface;
} // namespace llvm

namespace cudaq_pulse {

/// A pool that runs each task as it is given, on the thread that gives it:
/// a context on it runs its work in order on the calling thread, and keeps
/// its uniquers' locks for the threads that share it. It has no thread of
/// its own, and is never destroyed.
llvm::ThreadPoolInterface &inPlacePool();

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_INPLACEPOOL_H
