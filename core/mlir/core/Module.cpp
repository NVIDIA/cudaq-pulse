// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Module.h"
#include "Contexts.h"
#include "ControlSystemAttributes.h"
#include "ControllerDetail.h"
#include "Diagnostics.h"
#include "Errors.h"
#include "Packed.h"
#include "PassPipeline.h"
#include "cudaq-pulse/Transforms/Passes.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include <algorithm>
#include <map>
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

void addLowerSelectsPass(mlir::PassManager &pm,
                         llvm::ArrayRef<std::string> runtime) {
  pm.addNestedPass<mlir::func::FuncOp>(
      pulse::createPulseLowerSelectsPass(runtime));
}

bool runLowerSelectsPass(mlir::PassManager &pm, mlir::ModuleOp module,
                         bool &runsAtRuntime) {
  runPipeline(pm, module, "lowering selects failed");
  bool kept = false, runTime = false;
  module.walk([&](mlir::Operation *op) {
    if (mlir::isa<mlir::arith::SelectOp>(op)) {
      kept = true;
      return mlir::WalkResult::interrupt();
    }
    if (mlir::isa<pulse::ShiftPhaseOp, pulse::SetPhaseOp,
                  pulse::ShiftFrequencyOp, pulse::SetFrequencyOp>(op))
      runTime |= op->getParentOfType<mlir::scf::IfOp>() != nullptr;
    else if (mlir::isa<classical::SubmitOp>(op))
      runTime = true;
    else if (mlir::isa<mlir::scf::IfOp>(op))
      runTime |= llvm::any_of(op->getResultTypes(), yieldsValue);
    return mlir::WalkResult::advance();
  });
  runsAtRuntime = kept || runTime;
  return kept;
}

void mergeModuleAttributes(mlir::ModuleOp module, mlir::Attribute attribute) {
  auto entries = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(attribute);
  if (!entries)
    throw std::invalid_argument("expected an MLIR dictionary attribute");
  // An attribute is uniqued. Values the module already holds require no write.
  for (mlir::NamedAttribute entry : entries)
    if (module->getAttr(entry.getName()) != entry.getValue())
      module->setAttr(entry.getName(), entry.getValue());
}

std::string writeModuleBytecode(mlir::ModuleOp module, const char *producer) {
  std::string bytes;
  llvm::raw_string_ostream output(bytes);
  if (mlir::failed(mlir::writeBytecodeToFile(
          module, output, mlir::BytecodeWriterConfig(producer))))
    throw std::runtime_error("cannot write the module as bytecode");
  return bytes;
}

namespace {

std::vector<int64_t> controllerOwners(const ControllerDetail &detail,
                                      pulse::ControlSystemAttr system) {
  std::map<std::pair<std::string, int64_t>, int64_t> owner;
  for (auto line : system.getLines()) {
    const char *role =
        line.getKind() == pulse::LineKind::Drive ? "drive" : "readout";
    for (int64_t qudit : line.getQudits())
      owner.emplace(std::pair{role, qudit}, line.getController());
  }
  std::vector<int64_t> owners;
  owners.reserve(detail.lines.size());
  for (const auto &line : detail.lines) {
    auto found = owner.find({std::get<0>(line), std::get<1>(line)});
    owners.push_back(found == owner.end() ? -1 : found->second);
  }
  return owners;
}

void checkOutcomeForwarding(const ControllerDetail &detail,
                            llvm::ArrayRef<int64_t> owners,
                            mlir::ArrayAttr refusals) {
  auto ownerOf = [&](int64_t line) {
    return line >= 0 && static_cast<size_t>(line) < owners.size() ? owners[line]
                                                                  : int64_t{-1};
  };
  for (const auto &event : detail.events) {
    if (event.kind != "drive" && event.kind != "readout" &&
        event.kind != "probe" && event.kind != "wait")
      continue;
    auto user = ownerOf(event.line);
    if (user < 0)
      continue;
    for (const auto &condition : event.conditions) {
      for (int64_t reference : condition.readouts) {
        if (reference < 0 ||
            static_cast<size_t>(reference) >= detail.events.size())
          continue;
        const auto &readout = detail.events[reference];
        auto reader = ownerOf(readout.line);
        if (reader < 0 || reader == user)
          continue;
        auto label = mlir::dyn_cast<mlir::StringAttr>(refusals[reader]);
        if (!label)
          continue;

        std::string message;
        llvm::raw_string_ostream out(message);
        if (label.getValue().empty())
          out << "controllers[" << reader << "]";
        else
          out << label.getValue();
        out << ": the " << readout.kind << " on line " << readout.line
            << " (qudit " << readout.qudit << ")";
        if (readout.start)
          out << " at cycle " << *readout.start;
        out << " needs 'forward_outcome', which the controller does not "
               "support; run that part of the program on a controller that "
               "supports it, or write it without 'forward_outcome'";
        throw ControllerLimitError(message);
      }
    }
  }
}

void checkUnclockedAlignment(const ControllerDetail &detail,
                             llvm::ArrayRef<int64_t> owners,
                             llvm::ArrayRef<pulse::ControllerAttr> controllers,
                             llvm::ArrayRef<int64_t> limits) {
  using Event = ControllerDetailEvent;
  std::vector<std::vector<const Event *>> played(owners.size());
  for (const Event &event : detail.events)
    if (event.start && event.line >= 0 &&
        (event.kind == "drive" || event.kind == "readout"))
      played.at(event.line).push_back(&event);
  for (auto &pulses : played)
    std::stable_sort(
        pulses.begin(), pulses.end(),
        [](const Event *a, const Event *b) { return *a->start < *b->start; });

  // A sync needs a shared start only when pulses follow it on at least
  // two controllers. Use the first scheduled pulse on each joined line.
  for (const Event &sync : detail.events) {
    if (sync.kind != "sync" || !sync.start)
      continue;
    std::map<int64_t, llvm::SmallVector<const Event *, 2>> paired;
    for (int64_t line : sync.joined) {
      if (line < 0 || static_cast<size_t>(line) >= owners.size() ||
          owners[line] < 0)
        continue;
      const auto &pulses = played[line];
      auto first = std::lower_bound(pulses.begin(), pulses.end(), *sync.start,
                                    [](const Event *pulse, int64_t start) {
                                      return *pulse->start < start;
                                    });
      if (first != pulses.end())
        paired[owners[line]].push_back(*first);
    }
    if (paired.size() < 2)
      continue;

    for (const auto &[index, pulses] : paired) {
      int64_t uncertainty = controllers[index].getStartUncertaintyCycles();
      if (uncertainty <= limits[index])
        continue;
      std::string message;
      llvm::raw_string_ostream out(message);
      out << "controllers[" << index << "]: the sync at " << *sync.start
          << " lines up ";
      llvm::interleaveComma(pulses, out, [&](const Event *pulse) {
        out << "the " << pulse->kind << " on line " << pulse->line;
      });
      out << " with the pulses of ";
      bool first = true;
      for (const auto &peer : paired) {
        if (peer.first == index)
          continue;
        if (!first)
          out << ", ";
        first = false;
        out << "controllers[" << peer.first << "]";
      }
      out << ", but they land within " << uncertainty
          << " of its cycles of where they are meant to (";
      if (uncertainty > 1)
        out << uncertainty - 1 << " of clock_skew_cycles, ";
      out << "1 without a shared reference_clock_ghz), more than its "
          << "alignment_tolerance_cycles of " << limits[index]
          << "; share a reference_clock_ghz between them, or raise its "
          << "alignment_tolerance_cycles to " << uncertainty;
      throw ControllerLimitError(message);
    }
  }
}

void checkControllerRestrictions(mlir::ModuleOp module) {
  auto tolerances =
      module->getAttrOfType<mlir::DenseI64ArrayAttr>(kUnclockedAlignmentAttr);
  auto refusals =
      module->getAttrOfType<mlir::ArrayAttr>(kOutcomeForwardingRefusalsAttr);
  if (!tolerances && !refusals)
    return;
  auto system = pulse::controlSystemOf(module);
  if (!system)
    throw InvalidValue("controller restrictions need a control system");
  auto controllers = system.getControllers();
  auto limits =
      tolerances ? tolerances.asArrayRef() : llvm::ArrayRef<int64_t>();
  if (tolerances && limits.size() != controllers.size())
    throw InvalidValue(
        "unclocked alignment needs one tolerance per controller");
  if (refusals && refusals.size() != controllers.size())
    throw InvalidValue(
        "outcome forwarding needs one capability per controller");
  bool alignment =
      tolerances &&
      llvm::any_of(llvm::enumerate(controllers), [&](auto indexed) {
        auto [index, controller] = indexed;
        return controller.getStartUncertaintyCycles() > limits[index];
      });
  if (!alignment && !refusals)
    return;

  // A representative loop traversal suffices for capabilities. Alignment
  // uses the exact first pulse following each individual sync.
  const auto detail = readControllerDetail(module, {.sampleLoops = !alignment});
  auto owners = controllerOwners(detail, system);
  if (refusals)
    checkOutcomeForwarding(detail, owners, refusals);
  if (alignment)
    checkUnclockedAlignment(detail, owners, controllers, limits);
}

} // namespace

void checkProgramLimits(mlir::ModuleOp module, int64_t readoutLatency) {
  DiagnosticCollector diagnostics(module.getContext());
  if (mlir::succeeded(pulse::checkScheduledLimits(module, readoutLatency))) {
    checkControllerRestrictions(module);
    return;
  }
  try {
    diagnostics.fail("pulse scheduling failed");
  } catch (const std::runtime_error &error) {
    throw ProgramLimitError(error.what());
  }
}

void dropModuleArguments(mlir::func::FuncOp funcOp) {
  auto &entryBlock = funcOp.getBody().front();
  while (entryBlock.getNumArguments() > 0)
    entryBlock.eraseArgument(entryBlock.getNumArguments() - 1);
  funcOp.setType(mlir::FunctionType::get(funcOp.getContext(), {}, {}));
  if (funcOp.getArgAttrsAttr())
    funcOp.removeArgAttrsAttr();
}

mlir::OwningOpRef<mlir::ModuleOp>
bindModuleValues(mlir::ModuleOp module, llvm::ArrayRef<double> f64_args,
                 const std::map<int64_t, std::vector<double>> &samples) {
  auto owning = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  auto funcOp = owning->lookupSymbol<mlir::func::FuncOp>("main");
  if (!funcOp || funcOp.isExternal())
    throw std::runtime_error("with_values: no 'main' func in module");
  mlir::Block &entryBlock = funcOp.getBody().front();
  // One f64 per value, and for a waveform value its samples (`samples`,
  // by argument; its f64 is not read).
  if (entryBlock.getNumArguments() != f64_args.size() ||
      !llvm::all_of(
          llvm::enumerate(entryBlock.getArgumentTypes()), [&](auto indexed) {
            auto [index, type] = indexed;
            return type.isF64() || (mlir::isa<pulse::WaveformType>(type) &&
                                    samples.count(static_cast<int64_t>(index)));
          }))
    throw std::invalid_argument(
        "with_values: main takes other arguments than one f64 or one "
        "waveform's samples per value");
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entryBlock);
  for (auto [index, arg, value] :
       llvm::enumerate(entryBlock.getArguments(), f64_args)) {
    if (mlir::isa<pulse::WaveformType>(arg.getType())) {
      const std::vector<double> &given =
          samples.at(static_cast<int64_t>(index));
      llvm::SmallVector<mlir::Attribute> numbers;
      numbers.reserve(given.size());
      for (double sample : given)
        numbers.push_back(builder.getF64FloatAttr(sample));
      auto made = pulse::CustomSamplesOp::create(
          builder, funcOp.getLoc(), arg.getType(),
          builder.getArrayAttr(numbers), mlir::DenseI64ArrayAttr());
      arg.replaceAllUsesWith(made.getResult());
      continue;
    }
    arg.replaceAllUsesWith(mlir::arith::ConstantFloatOp::create(
        builder, funcOp.getLoc(), builder.getF64Type(), llvm::APFloat(value)));
  }
  dropModuleArguments(funcOp);
  return owning;
}

void bindRuntimeQudits(mlir::ModuleOp module,
                       const RuntimeQuditPlacement &placement) {
  auto funcOp = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!funcOp || funcOp.isExternal())
    throw std::runtime_error("specialize: no 'main' function body in module");
  auto &entryBlock = funcOp.getBody().front();
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entryBlock);
  int64_t n = 0;
  if (auto attr = module->getAttrOfType<mlir::IntegerAttr>("pulse.qudit_count"))
    n = attr.getInt();
  // The names each line fetch is given, uniqued once, at the first.
  mlir::StringAttr frequencyName, slotName;
  for (unsigned i = 0; i < entryBlock.getNumArguments(); ++i) {
    auto slot = funcOp.getArgAttrOfType<mlir::IntegerAttr>(i, "pulse.slot");
    if (!slot)
      continue;
    int64_t k = slot.getInt();
    if (k < 0 || static_cast<size_t>(k) >= placement.carriers.size())
      throw std::invalid_argument("specialize: no carrier for slot " +
                                  std::to_string(k));
    int64_t carrier = placement.carriers[k];
    if (carrier < 0 ||
        static_cast<size_t>(carrier) >= placement.driveFrequencies.size())
      throw std::invalid_argument("specialize: carrier " +
                                  std::to_string(carrier) +
                                  " has no frequency");
    n = std::max(n, carrier + 1);
    auto arg = entryBlock.getArgument(i);
    if (!mlir::isa<pulse::QuditType>(arg.getType()))
      throw std::invalid_argument("specialize: pulse.slot must name a qudit");
    if (arg.use_empty())
      continue;
    auto qubit = builder.getI64IntegerAttr(carrier);
    auto frequency =
        builder.getF64FloatAttr(placement.driveFrequencies[carrier]);
    auto readoutFrequency =
        static_cast<size_t>(carrier) < placement.readoutFrequencies.size()
            ? builder.getF64FloatAttr(placement.readoutFrequencies[carrier])
            : frequency;
    for (mlir::Operation *user : arg.getUsers())
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(user)) {
        if (!frequencyName) {
          frequencyName = builder.getStringAttr("frequency_hz");
          slotName = builder.getStringAttr("pulse.slot");
        }
        // Both set at once: one dictionary made, not two.
        mlir::NamedAttrList attrs(user->getDiscardableAttrDictionary());
        attrs.set(frequencyName, mlir::isa<pulse::GetReadoutLineOp>(user)
                                     ? readoutFrequency
                                     : frequency);
        attrs.set(slotName, slot);
        user->setDiscardableAttrs(attrs.getDictionary(module.getContext()));
      }
    auto alloc = pulse::QuditAllocOp::create(
        builder, funcOp.getLoc(), pulse::QuditType::get(module.getContext()),
        qubit);
    arg.replaceAllUsesWith(alloc.getResult());
  }
  if (n < 0 || static_cast<size_t>(n) > placement.driveFrequencies.size())
    throw std::invalid_argument("specialize: missing static qudit frequencies");
  module->setAttr("pulse.qudit_count", builder.getI64IntegerAttr(n));
  module->setAttr(pulse::kQuantumSystemAttr,
                  pulse::quantumSystemAt(module.getContext(),
                                         placement.driveFrequencies.take_front(
                                             static_cast<size_t>(n))));
}

namespace {

// A straight-line pulse program of these operations only needs constant
// folding and dead-code removal after all its arguments have been bound.
// Other operations can expose region or dialect rewrites during binding.
bool canFoldSimpleBinding(mlir::ModuleOp module, mlir::func::FuncOp main) {
  if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
      !llvm::hasSingleElement(main.getBody()))
    return false;
  return llvm::all_of(main.getBody().front(), [](mlir::Operation &op) {
    return mlir::isa<mlir::func::ReturnOp, mlir::arith::ConstantOp,
                     mlir::arith::AddFOp, mlir::arith::FPToSIOp,
                     pulse::QuditAllocOp, pulse::GetDriveLineOp,
                     pulse::GetReadoutLineOp, pulse::SquarePulseOp,
                     pulse::DriveOp, pulse::ReadoutOp, pulse::WaitOp,
                     pulse::DurationFromIntOp, pulse::SyncOp>(op);
  });
}

void foldSimpleBinding(mlir::ModuleOp module, bool verify) {
  auto *context = module.getContext();
  auto patterns = ContextStore::frozen(context, "binding-fold", [context] {
    return mlir::RewritePatternSet(context);
  });
  mlir::GreedyRewriteConfig config;
  config.setRegionSimplificationLevel(mlir::GreedySimplifyRegionLevel::Normal);
  DiagnosticCollector diagnostics(context);
  if (mlir::failed(mlir::applyPatternsGreedily(module, *patterns, config)) ||
      (verify && mlir::failed(mlir::verify(module))))
    diagnostics.fail("specialize: canonicalization failed");
}

} // namespace

mlir::OwningOpRef<mlir::ModuleOp>
specializeModuleArguments(mlir::ModuleOp module, llvm::ArrayRef<double> floats,
                          llvm::ArrayRef<int64_t> integers, bool verify,
                          const RuntimeQuditPlacement *placement) {
  auto copy = mlir::OwningOpRef<mlir::ModuleOp>(module.clone());
  auto main = copy->lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.isExternal())
    throw std::invalid_argument("specialize: expected a main function body");

  if (placement)
    bindRuntimeQudits(*copy, *placement);
  auto &entry = main.getBody().front();
  mlir::OpBuilder builder(module.getContext());
  builder.setInsertionPointToStart(&entry);
  size_t floatIndex = 0;
  size_t integerIndex = 0;
  for (auto argument : entry.getArguments()) {
    if (placement && mlir::isa<pulse::QuditType>(argument.getType()) &&
        argument.use_empty())
      continue;
    mlir::Value constant;
    if (argument.getType().isF64() && floatIndex < floats.size()) {
      constant = mlir::arith::ConstantFloatOp::create(
          builder, main.getLoc(), builder.getF64Type(),
          llvm::APFloat(floats[floatIndex++]));
    } else if (argument.getType().isInteger(64) &&
               integerIndex < integers.size()) {
      constant = mlir::arith::ConstantIntOp::create(
          builder, main.getLoc(), integers[integerIndex++], 64);
    } else {
      throw std::invalid_argument(
          "specialize: missing or unsupported argument");
    }
    argument.replaceAllUsesWith(constant);
  }
  if (floatIndex != floats.size() || integerIndex != integers.size())
    throw std::invalid_argument("specialize: too many arguments");

  if (mlir::failed(
          main.eraseArguments(llvm::BitVector(entry.getNumArguments(), true))))
    throw std::runtime_error("specialize: could not remove bound arguments");
  if (canFoldSimpleBinding(*copy, main)) {
    foldSimpleBinding(*copy, verify);
    return copy;
  }
  auto *context = module.getContext();
  auto canonicalizer = ContextStore::takeSpecializationCanonicalizer(context);
  if (!canonicalizer) {
    canonicalizer = std::make_unique<mlir::PassManager>(context);
    canonicalizer->addPass(mlir::createCanonicalizerPass());
  }
  runPipelineVerifyingOnce(*canonicalizer, *copy,
                           "specialize: canonicalization failed", verify);
  ContextStore::keepSpecializationCanonicalizer(context,
                                                std::move(canonicalizer));
  return copy;
}

} // namespace cudaq_pulse
