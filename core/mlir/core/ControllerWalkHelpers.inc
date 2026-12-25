// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// The kernel's numbers of the readouts and acquisitions `value` is computed
/// from (`numbers`, pulse::measurementNumbers of the module), sorted, and
/// the acquisitions among them appended to `acquisitions`: what a branch on
/// `value` reads, in a program that holds a probe (ScheduledKernel.detail()
/// names a window a branch tests by them).
[[gnu::cold, gnu::noinline]] std::vector<int64_t>
measurementsRead(mlir::Value value,
                 const llvm::DenseMap<mlir::Operation *, int64_t> &numbers,
                 llvm::SmallVectorImpl<mlir::Operation *> *acquisitions) {
  std::vector<int64_t> read;
  llvm::SmallVector<mlir::Value> work{value};
  llvm::DenseSet<mlir::Value> seen;
  while (!work.empty()) {
    mlir::Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    mlir::Operation *def = v.getDefiningOp();
    if (!def || mlir::isa<classical::SubmitOp, classical::WaitOp>(def))
      continue;
    if (pulse::isOneOf<pulse::ReadoutOp, pulse::AcquireOp>(def)) {
      auto found = numbers.find(def);
      if (found != numbers.end())
        read.push_back(found->second);
      if (acquisitions && pulse::isOneOf<pulse::AcquireOp>(def))
        acquisitions->push_back(def);
      continue;
    }
    if (def->getNumRegions() == 0)
      work.append(def->getOperands().begin(), def->getOperands().end());
  }
  llvm::sort(read);
  read.erase(std::unique(read.begin(), read.end()), read.end());
  return read;
}

/// The kernel's numbers of a module's readouts and acquisitions, made once.
inline const llvm::DenseMap<mlir::Operation *, int64_t> &
numbersOf(std::optional<llvm::DenseMap<mlir::Operation *, int64_t>> &made,
          mlir::Value inside) {
  if (!made) {
    mlir::Operation *scope = inside.getParentRegion()->getParentOp();
    while (scope->getParentOp())
      scope = scope->getParentOp();
    made = pulse::measurementNumbers(scope);
  }
  return *made;
}

/// Refuse a waveform op's number `value` that is infinite: what a division
/// by a value bound to 0 gives (`w / x` with x 0), whose samples are not
/// numbers. ScheduledKernel's walks (the export, detail(), the controller
/// checks) raise it as an InvalidValueError.
[[noreturn, gnu::cold, gnu::noinline]] void
refuseInfiniteWaveform(mlir::Operation *op, double value) {
  throw std::invalid_argument(
      "a waveform's " + op->getName().stripDialect().str() + " is " +
      (value > 0 ? "inf" : "-inf") +
      ", so its samples are not finite: a value of the program makes it so "
      "(a division by a value bound to 0?); give values that keep every "
      "waveform finite");
}

/// The slot of a line `op` allocates: its own, or that of the argument of
/// `main` it is on; -1 for none.
static int64_t lineSlot(mlir::Operation *op) {
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>("pulse.slot"))
    return attr.getInt();
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(op->getOperand(0)))
    if (auto func =
            mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp()))
      if (auto attr = func.getArgAttrOfType<mlir::IntegerAttr>(
              arg.getArgNumber(), "pulse.slot"))
        return attr.getInt();
  return -1;
}

/// The native frequency of a runtime qudit's line stands in the arguments
/// of `main` a controller program depends on as its qudit's qref argument
/// plus this: 0 for a drive line (the 0-1 frequency), the number of qref
/// arguments for a readout line (the readout frequency).
static int64_t nativeOffset(mlir::Operation *line) {
  if (!mlir::isa<pulse::GetReadoutLineOp>(line))
    return 0;
  auto function = line->getParentOfType<mlir::func::FuncOp>();
  return llvm::count_if(function.getArgumentTypes(), [](mlir::Type type) {
    return mlir::isa<pulse::QuditType>(type);
  });
}
