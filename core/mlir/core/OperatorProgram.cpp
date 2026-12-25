// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "OperatorProgram.h"

#include "Errors.h"
#include "Lowering.h"
#include "PassPipeline.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"

#include <algorithm>

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/Execution.h"
// clang-format on

namespace cudaq_pulse::simulation {
namespace {

/// refuseSimulatedCouplingLines unless the module was asked to lower its
/// pulses on coupling lines for whoever maps them (PulseToQOp.cpp).
LLVM_ATTRIBUTE_NOINLINE __attribute__((cold)) inline void
refuseUnaskedCouplingLines(mlir::ModuleOp module) {
  auto asked =
      module->getAttrOfType<mlir::BoolAttr>("pulse.simulate_coupling_lines");
  if (!asked || !asked.getValue())
    refuseSimulatedCouplingLines(module);
}

} // namespace

/// A copy of the module with the float arguments of `main` replaced by
/// `values`; its schedule stands. The lowering reads a number through
/// the arithmetic on constants, so nothing is folded.
mlir::OwningOpRef<mlir::ModuleOp>
withFloatArguments(mlir::ModuleOp module, const std::vector<double> &values) {
  auto bound = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  auto funcOp = bound->lookupSymbol<mlir::func::FuncOp>("main");
  if (!funcOp)
    throw std::runtime_error("operator_program: no 'main' func in module");
  auto &entryBlock = funcOp.getBody().front();
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entryBlock);
  size_t next = 0;
  for (mlir::BlockArgument argument : entryBlock.getArguments()) {
    if (!mlir::isa<mlir::FloatType>(argument.getType()))
      continue;
    if (next >= values.size())
      throw std::invalid_argument(
          "operator_program: not enough float arguments");
    mlir::Value constant = mlir::arith::ConstantFloatOp::create(
        builder, funcOp.getLoc(), builder.getF64Type(),
        llvm::APFloat(values[next++]));
    argument.replaceAllUsesWith(constant);
  }
  return bound;
}

/// `program` evaluated at `arguments`.
OperatorProgram programAt(const ProgramTemplate &program,
                          const std::vector<double> &arguments) {
  if (program.arguments > arguments.size())
    throw std::invalid_argument("operator_program: the drives depend on " +
                                std::to_string(program.arguments) +
                                " float arguments, got " +
                                std::to_string(arguments.size()));
  auto bind = [&](const std::vector<TermTemplate> &terms) {
    std::vector<Term> bound;
    bound.reserve(terms.size());
    for (const TermTemplate &term : terms) {
      bound.push_back(term.term);
      auto &parameters = std::get<3>(bound.back());
      for (const SymbolicParameter &symbolic : term.symbolic)
        parameters[symbolic.slot] +=
            symbolic.coefficient * arguments[symbolic.argument];
    }
    return bound;
  };
  return {program.extents,        bind(program.hamiltonian),
          bind(program.collapse), program.tStart,
          program.tEnd,           program.steps,
          program.integrator};
}

ProgramTemplate lowerOperatorProgram(mlir::ModuleOp module,
                                     bool checkCouplingLines) {
  // The conversion maps no pulse on a coupling line itself: it lowers
  // one for whoever asked with pulse.simulate_coupling_lines.
  if (checkCouplingLines) [[unlikely]]
    refuseUnaskedCouplingLines(module);
  auto lowered = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  mlir::PassManager pm(module.getContext());
  pm.addPass(pulse::createPulseToQOpPass());
  try {
    runPipeline(pm, *lowered, "pulse-to-qop failed");
  } catch (const std::runtime_error &error) {
    if (lowered->getOperation()->hasAttr(pulse::kNeedsValuesAttr))
      throw NeedsValues(error.what());
    // Where the walk along the path stopped the lowering, it left what
    // stopped it on the module.
    if (auto failure = lowered->getOperation()->getAttrOfType<mlir::StringAttr>(
            pulse::kWalkFailureAttr))
      throw WalkError(failure.getValue().str());
    if (auto refused = lowered->getOperation()->getAttrOfType<mlir::StringAttr>(
            pulse::kInvalidValueAttr))
      throw InvalidValue(refused.getValue().str());
    // The program as written (a change that a drive at a coupling line's
    // tone follows, made while it plays).
    if (auto refused = lowered->getOperation()->getAttrOfType<mlir::StringAttr>(
            pulse::kRefusalAttr))
      throw Refused(refused.getValue().str());
    throw;
  }

  size_t arguments = 0;
  auto constantI64 = [](mlir::Value value) -> int64_t {
    mlir::Attribute attr;
    if (mlir::matchPattern(value, mlir::m_Constant(&attr)))
      if (auto integer = mlir::dyn_cast<mlir::IntegerAttr>(attr))
        return integer.getInt();
    throw std::runtime_error("qop operator target is not a constant");
  };
  auto spinData = [](llvm::StringRef kind) -> std::vector<double> {
    if (kind == "spin_x")
      return {0, 0, 1, 0, 1, 0, 0, 0};
    if (kind == "spin_y")
      return {0, 0, 0, 1, 0, -1, 0, 0};
    if (kind == "spin_z")
      return {1, 0, 0, 0, 0, 0, -1, 0};
    if (kind == "spin_i")
      return {1, 0, 0, 0, 0, 0, 1, 0};
    if (kind == "spin_lowering")
      return {0, 0, 0, 0, 1, 0, 0, 0};
    if (kind == "spin_raising")
      return {0, 0, 1, 0, 0, 0, 0, 0};
    throw std::runtime_error("unsupported qop spin kind " + kind.str());
  };
  auto term = [&](mlir::Value productValue) -> TermTemplate {
    mlir::Operation *product = productValue.getDefiningOp();
    if (!product || product->getName().getStringRef() != "qop.make_product")
      throw std::runtime_error("qop sum term is not a qop.make_product");
    TermTemplate result{{1.0, 0.0, 0, {}, {}}, {}};
    Term &data = result.term;
    mlir::Operation *scalar = product->getOperand(0).getDefiningOp();
    if (scalar->getName().getStringRef() == "qop.const_scalar") {
      std::get<0>(data) = mlir::cast<mlir::FloatAttr>(scalar->getAttr("real"))
                              .getValueAsDouble();
      std::get<1>(data) = mlir::cast<mlir::FloatAttr>(scalar->getAttr("imag"))
                              .getValueAsDouble();
    } else {
      std::get<2>(data) =
          mlir::cast<mlir::IntegerAttr>(scalar->getAttr("cudm.callback_kind"))
              .getInt();
      auto params = mlir::cast<mlir::DenseF64ArrayAttr>(
          scalar->getAttr("cudm.callback_params"));
      std::get<3>(data).assign(params.asArrayRef().begin(),
                               params.asArrayRef().end());
      if (auto slots = scalar->getAttrOfType<mlir::DenseI64ArrayAttr>(
              "cudm.callback_param_arguments")) {
        auto coefficients = scalar
                                ->getAttrOfType<mlir::DenseF64ArrayAttr>(
                                    "cudm.callback_param_coefficients")
                                .asArrayRef();
        for (size_t i = 0; i < coefficients.size(); ++i) {
          auto argument = static_cast<size_t>(slots[2 * i + 1]);
          result.symbolic.push_back(
              {static_cast<size_t>(slots[2 * i]), argument, coefficients[i]});
          arguments = std::max(arguments, argument + 1);
        }
      }
    }
    for (mlir::Value factor : product->getOperands().drop_front()) {
      mlir::Operation *leaf = factor.getDefiningOp();
      if (leaf->getName().getStringRef() == "qop.spin") {
        std::string kind;
        llvm::raw_string_ostream os(kind);
        leaf->getAttr("kind").print(os);
        llvm::StringRef name(kind);
        name = name.substr(name.rfind(' ') + 1).rtrim('>');
        std::get<4>(data).emplace_back(constantI64(leaf->getOperand(0)), 2,
                                       spinData(name));
      } else {
        auto targets =
            mlir::cast<mlir::DenseI64ArrayAttr>(leaf->getAttr("targets"));
        auto dims =
            mlir::cast<mlir::DenseI64ArrayAttr>(leaf->getAttr("dimensions"));
        mlir::Attribute matrix;
        if (!mlir::matchPattern(leaf->getOperand(0), mlir::m_Constant(&matrix)))
          throw std::runtime_error("qop matrix leaf data is not a constant");
        auto values = mlir::cast<mlir::DenseFPElementsAttr>(matrix);
        std::get<4>(data).emplace_back(
            targets[0], dims[0],
            std::vector<double>(values.getValues<double>().begin(),
                                values.getValues<double>().end()));
      }
    }
    return result;
  };

  mlir::Operation *lindblad = nullptr;
  lowered->walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() == "qop.evolve")
      lindblad = op->getOperand(0).getDefiningOp();
  });
  if (!lindblad || lindblad->getName().getStringRef() != "qop.lindblad")
    throw std::runtime_error("pulse-to-qop produced no qop.evolve of a "
                             "qop.lindblad");
  auto sumTerms = [&](mlir::Value sum, std::vector<TermTemplate> &terms) {
    for (mlir::Value product : sum.getDefiningOp()->getOperands())
      terms.push_back(term(product));
  };
  ProgramTemplate program;
  sumTerms(lindblad->getOperand(0), program.hamiltonian);
  for (mlir::Value op : lindblad->getOperands().drop_front())
    sumTerms(op, program.collapse);

  mlir::Operation *top = lowered->getOperation();
  if (auto attr =
          top->getAttrOfType<mlir::DenseI64ArrayAttr>("qop.mode_extents"))
    program.extents.assign(attr.asArrayRef().begin(), attr.asArrayRef().end());
  else {
    int64_t modes = 1;
    if (auto attr = top->getAttrOfType<mlir::IntegerAttr>("qop.qudit_count"))
      modes = attr.getInt();
    else if (auto attr =
                 top->getAttrOfType<mlir::IntegerAttr>("pulse.qudit_count"))
      modes = attr.getInt();
    for (const TermTemplate &t : program.hamiltonian)
      for (const Factor &f : std::get<4>(t.term))
        modes = std::max(modes, std::get<0>(f) + 1);
    program.extents.assign(static_cast<size_t>(modes), 2);
  }
  auto number = [&](llvm::StringRef name, double fallback) {
    if (auto attr = top->getAttrOfType<mlir::FloatAttr>(name))
      return attr.getValueAsDouble();
    return fallback;
  };
  program.tStart = number("qop.t_start", 0.0);
  program.tEnd = number("qop.t_end", 0.0);
  program.steps = 100;
  if (auto attr = top->getAttrOfType<mlir::IntegerAttr>("qop.step_count"))
    program.steps = attr.getInt();
  program.integrator = "rk4";
  if (auto attr = top->getAttrOfType<mlir::StringAttr>("qop.integrator"))
    program.integrator = attr.getValue().str();
  program.arguments = arguments;
  return program;
}

} // namespace cudaq_pulse::simulation
