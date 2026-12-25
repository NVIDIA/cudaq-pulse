// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_OPERATORPROGRAM_H
#define CUDAQ_PULSE_CORE_OPERATORPROGRAM_H

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace mlir {
class ModuleOp;
template <class OpTy>
class OwningOpRef;
} // namespace mlir

namespace cudaq_pulse::simulation {

// Factor: mode, dimension and a column-major, interleaved complex matrix.
using Factor = std::tuple<int64_t, int64_t, std::vector<double>>;
using Term = std::tuple<double, double, int32_t, std::vector<double>,
                        std::vector<Factor>>;
using OperatorProgram =
    std::tuple<std::vector<int64_t>, std::vector<Term>, std::vector<Term>,
               double, double, int64_t, std::string>;

struct SymbolicParameter {
  size_t slot;
  size_t argument;
  double coefficient;
};
struct TermTemplate {
  Term term;
  std::vector<SymbolicParameter> symbolic;
};
struct ProgramTemplate {
  std::vector<int64_t> extents;
  std::vector<TermTemplate> hamiltonian, collapse;
  double tStart, tEnd;
  int64_t steps;
  std::string integrator;
  size_t arguments = 0;
};

/// The lowering was refused at something that is a number once the float
/// arguments have their values (pulse::kNeedsValuesAttr).
struct NeedsValues : std::runtime_error {
  using std::runtime_error::runtime_error;
};

OperatorProgram programAt(const ProgramTemplate &program,
                          const std::vector<double> &arguments);

ProgramTemplate lowerOperatorProgram(mlir::ModuleOp module,
                                     bool checkCouplingLines);

mlir::OwningOpRef<mlir::ModuleOp>
withFloatArguments(mlir::ModuleOp module, const std::vector<double> &values);

} // namespace cudaq_pulse::simulation

#endif // CUDAQ_PULSE_CORE_OPERATORPROGRAM_H
