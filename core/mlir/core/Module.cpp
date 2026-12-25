// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Module.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"

#include <stdexcept>

namespace cudaq_pulse {

std::string printModule(mlir::ModuleOp module, PrintVerification verification) {
  std::string result;
  llvm::raw_string_ostream output(result);
  mlir::OpPrintingFlags flags;
  // The printer verifies a module first, to print an invalid one in generic
  // form. A module verified since its last change can use the custom form.
  if (verification != PrintVerification::Automatic) {
    if (verification == PrintVerification::RecheckVerified &&
        mlir::failed(mlir::verify(module)))
      throw std::runtime_error(
          "print: a module noted as verified does not verify");
    flags.assumeVerified();
  }
  module.print(output, flags);
  return result;
}

} // namespace cudaq_pulse
