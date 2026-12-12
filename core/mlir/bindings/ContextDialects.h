//===- ContextDialects.h - The dialects of a shared context ---------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// Which dialects a context that modules share is made with, and how a module
// reaches a context that has the others. These are in a translation unit of
// their own so that the code compiling a kernel is built as it is without
// them.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_CONTEXTDIALECTS_H
#define CUDAQ_PULSE_BINDINGS_CONTEXTDIALECTS_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"

#include <bit>
#include <stdexcept>
#include <string_view>

namespace mlir {
class PassManager;
} // namespace mlir

namespace cudaq_pulse {

/// The dialects of a context that the modules of compiled kernels share:
/// every dialect an operation on such a module can meet or make in the
/// module's own context. The dialects left out are the ones that only the
/// lowering to LLVM makes; that lowering works on a copy in a context of the
/// calling thread (copyForLowering()), and a pipeline that would
/// make them in a shared context is refused (requireLoadedDialects()).
///
/// MLIR registers a dialect's operations in tables of the context that other
/// threads read without a lock, so a context that more than one thread can
/// reach must never load a dialect. A shared context therefore loads all of
/// these when it is made, before any module is built in it, and its registry
/// names no other: text or bytecode that names another dialect does not parse
/// in it, rather than loading that dialect under the threads using it.
mlir::DialectRegistry sharedContextDialects();

/// sharedContextDialects() and the simulation dialect, which only the
/// program of a kernel that takes an expectation holds
/// (Dialect/Simulation/Simulation.h): the dialects of the shared contexts of
/// such programs. A shared context of any other program never loads it.
mlir::DialectRegistry simulationContextDialects();

/// Thrown where parsing text or bytecode that names the simulation dialect
/// fails in a context without it: a caller that can parses it again in a
/// context with the dialect; to any other caller it is the refusal of a
/// program that takes an expectation.
struct NeedsSimulationDialect : std::runtime_error {
  NeedsSimulationDialect();
};

/// Throws NeedsSimulationDialect if `text`, which did not parse in
/// `context`, names the simulation dialect and `context` has not loaded it.
void requireSimulationDialect(llvm::StringRef text, mlir::MLIRContext *context);

/// Thrown where parsing text that names what a context registers only for a
/// program that holds it (a probe, an acquisition, a derivative, a complex
/// number, a coupling line or a move line; pulse::namesRegisteredApart)
/// fails in a context that does not register it: the caller parses it again
/// in one that does. A text is searched for those names only once it has
/// failed to parse, so a program that names none is read as before they
/// existed.
struct NeedsRegisteredApart : std::runtime_error {
  NeedsRegisteredApart();
};

/// Throws NeedsRegisteredApart if `text`, which did not parse in `context`,
/// names what `context` does not register.
void requireRegisteredApart(llvm::StringRef text, mlir::MLIRContext *context);

/// The producer string of the bytecode this extension writes, a pickled
/// module's and a copy's: it states the source of the Pulse, Classical and
/// Simulation dialects the bytecode is written with
/// (cmake/write_dialect_source.cmake), which load() holds a bytecode module
/// to. Bytecode holds an operation's properties by position, in the shape of
/// the writer's dialects.
inline constexpr char kBytecodeProducer[] = "cudaq-pulse cudaq-pulse-dialects="
#include "cudaq-pulse/Dialect/DialectSource.inc"
    ;

/// The tool a pickled module that holds a coupling line names in its
/// producer string, in place of "cudaq-pulse": load() reads such a module
/// into a context that registers their ops (pulse/CouplingLines.h).
inline constexpr char kCoupledProducerTool[] = "cudaq-pulse-coupling-lines ";
inline constexpr char kCoupledBytecodeProducer[] =
    "cudaq-pulse-coupling-lines cudaq-pulse-dialects="
#include "cudaq-pulse/Dialect/DialectSource.inc"
    ;

/// Whether `bytes` is bytecode whose producer string names
/// kCoupledProducerTool: MLIR bytecode starts with four magic bytes, the
/// format's version as a variable-length integer (the low bits of its first
/// byte say how many bytes follow) and the producer string.
inline bool writtenWithCouplingLines(std::string_view bytes) {
  if (bytes.size() < 5 || bytes.substr(0, 4) != "ML\xefR")
    return false;
  unsigned char first = static_cast<unsigned char>(bytes[4]);
  size_t start = 4 + (first == 0 ? 9 : std::countr_zero(first) + 1);
  return bytes.size() > start &&
         bytes.substr(start).starts_with(kCoupledProducerTool);
}

/// `module` copied, through bytecode as a pickled module is, into a context
/// with every dialect of `registry()` loaded that the calling thread keeps
/// for its lowerings: no other thread reaches that context, so nothing in it
/// needs a lock, and it runs passes on the calling thread only. Making one
/// costs far more than a lowering needs of it, so the thread keeps it, and
/// replaces it once it has served 256 copies or 2^20 packed words of them
/// (bytes / 8), a shared context's default limits, so that what the copies
/// uniqued in it is freed. The copy and anything else made in its context
/// must be gone before the thread's next call. Throws std::runtime_error if
/// the module cannot be written or read back. The caller holds whatever
/// keeps `module` from changing.
mlir::OwningOpRef<mlir::ModuleOp>
copyForLowering(mlir::ModuleOp module,
                llvm::function_ref<mlir::DialectRegistry()> registry);

/// Throws std::runtime_error if a pass of `passes` declares a dialect that
/// `context` has not loaded: running it would load the dialect into a
/// context other threads may be working in. `what` starts the message.
void requireLoadedDialects(const mlir::PassManager &passes,
                           mlir::MLIRContext *context, const char *what);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_CONTEXTDIALECTS_H
