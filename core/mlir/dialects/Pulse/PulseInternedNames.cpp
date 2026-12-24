// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The attribute names the pulse dialect interns for the passes
// (PulseDialect::InternedNames, ToneChangeMarks), each set the first time
// it is asked for.

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/MLIRContext.h"

#include <atomic>
#include <mutex>

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"

namespace pulse {

struct PulseDialect::NameState {
  /// Held while names are made: passes on several functions at once may ask
  /// together.
  std::mutex lock;
  /// Set, after the names they stand for, once those are made: a reader
  /// that sees one set sees the names without taking the lock.
  std::atomic<bool> namesReady{false}, marksReady{false};
};

PulseDialect::NameStatePtr PulseDialect::makeNameState() {
  return {new NameState, [](NameState *state) { delete state; }};
}

PulseDialect::InternedNames
PulseDialect::internNames(mlir::MLIRContext *context) {
  auto name = [&](llvm::StringRef text) {
    return mlir::StringAttr::get(context, text);
  };
  return {name("pulse.hold_cycles"),    name("classical.variable"),
          name("pulse.schedule_state"), name("pulse.qudit_count"),
          name("pulse.control_system"), name("pulse.quantum_system"),
          name("frequency_hz")};
}

const PulseDialect::ToneChangeMarks *
PulseDialect::marksIn(mlir::MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<PulseDialect>();
  if (!dialect)
    return nullptr;
  NameState &state = *dialect->nameState;
  if (state.marksReady.load(std::memory_order_acquire)) [[likely]]
    return &dialect->marks;
  std::lock_guard<std::mutex> guard(state.lock);
  if (!state.marksReady.load(std::memory_order_relaxed)) {
    auto name = [&](llvm::StringRef text) {
      return mlir::StringAttr::get(context, text);
    };
    dialect->marks = {name("pulse.unconsumed"),   name("pulse.carried"),
                      name("pulse.carried_in"),   name("pulse.exit_updates"),
                      name("pulse.then_updates"), name("pulse.else_updates")};
    state.marksReady.store(true, std::memory_order_release);
  }
  return &dialect->marks;
}

const PulseDialect::InternedNames *
PulseDialect::namesIn(mlir::MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<PulseDialect>();
  if (!dialect)
    return nullptr;
  // Made the first time a compile asks, where it interned them before: a
  // context interns its strings in the order it did.
  NameState &state = *dialect->nameState;
  if (state.namesReady.load(std::memory_order_acquire)) [[likely]]
    return &dialect->names;
  std::lock_guard<std::mutex> guard(state.lock);
  if (!state.namesReady.load(std::memory_order_relaxed)) {
    dialect->names = internNames(context);
    state.namesReady.store(true, std::memory_order_release);
  }
  return &dialect->names;
}

} // namespace pulse
