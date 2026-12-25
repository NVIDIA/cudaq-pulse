// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_DIAGNOSTICS_H
#define CUDAQ_PULSE_CORE_DIAGNOSTICS_H

#include "Errors.h"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

#include "cudaq-pulse/Analysis/Variant.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/Diagnostics.h"

#include <string>
#include <thread>
#include <utility>

namespace cudaq_pulse {

/// Collects the error diagnostics emitted while it is alive, so that a
/// failure can report them with the operation that failed.
class DiagnosticCollector {
public:
  explicit DiagnosticCollector(mlir::MLIRContext *ctx)
      : owner_(std::this_thread::get_id()),
        handler_(ctx, [this](mlir::Diagnostic &diagnostic) {
          // Modules from specialize() share a context; another thread's
          // pipeline may be running on it too.
          if (diagnostic.getSeverity() != mlir::DiagnosticSeverity::Error ||
              std::this_thread::get_id() != owner_)
            return mlir::failure();
          llvm::raw_string_ostream os(messages_);
          // An op numbered for idle replacement reads as one with no
          // location, as the same op compiled without the rule does.
          mlir::Location where = diagnostic.getLocation();
          if (auto site = mlir::dyn_cast<mlir::FileLineColLoc>(where);
              site && site.getFilename().getValue() == "pulse.site")
            where = mlir::UnknownLoc::get(where.getContext());
          os << "\n  " << where << ": " << diagnostic;
          for (mlir::Diagnostic &note : diagnostic.getNotes())
            os << "\n    note: " << note;
          return mlir::success();
        }) {}

  [[noreturn]] void fail(const std::string &what) const {
    // What a pass refused of the kernel, by the code it left, is the
    // kernel's to fix.
    switch (std::exchange(pulse::lastRefusal, pulse::Refusal::None)) {
    case pulse::Refusal::None:
      break;
    case pulse::Refusal::ComplexWaveform:
      throw KernelRefused(what + messages_);
    case pulse::Refusal::NotSimulated:
      throw Unsupported(pulse::kNoOperatorProgram);
    }
    throw std::runtime_error(what + messages_);
  }

private:
  std::string messages_;
  std::thread::id owner_;
  mlir::ScopedDiagnosticHandler handler_;
};

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_DIAGNOSTICS_H
