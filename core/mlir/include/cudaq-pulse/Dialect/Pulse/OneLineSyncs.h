// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A pulse.sync of one line holds nothing back: its line is in step with
// itself. The verifier accepts one, and the kernel front end emits none, so
// MLIR read from text has its one-line syncs erased as it enters the
// compiler, before any pass, schedule or walk sees it: a program then
// schedules the same whichever way it came.

#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Operation.h"

namespace pulse {

/// Whether `text` may hold a pulse.sync of one line: one whose operands,
/// up to its `:`, have no comma between them (or an attribute or a
/// comment, which may). Text of syncs of two lines or more only is not
/// walked; bytecode, which names no op as text does, always is.
inline bool mayHoldOneLineSync(llvm::StringRef text) {
  if (text.starts_with("ML\xefR"))
    return true;
  constexpr llvm::StringLiteral name = "pulse.sync";
  for (size_t at = text.find(name); at != llvm::StringRef::npos;
       at = text.find(name, at + name.size())) {
    llvm::StringRef rest = text.drop_front(at + name.size());
    llvm::StringRef operands = rest.take_front(rest.find(':'));
    if (!operands.contains(',') || operands.contains('{') ||
        operands.contains("//"))
      return true;
  }
  return false;
}

/// Erase every pulse.sync of one line under `root`, its result replaced by
/// its line. `text` is what `root` was read from (assembly or bytecode):
/// text that holds no sync of one line is not walked.
inline void eraseOneLineSyncs(mlir::Operation *root, llvm::StringRef text) {
  if (!root || !mayHoldOneLineSync(text))
    return;
  llvm::SmallVector<mlir::Operation *> found;
  root->walk([&](mlir::Operation *op) {
    if (op->getNumOperands() == 1 && op->getNumResults() == 1 &&
        op->getName().getStringRef() == "pulse.sync")
      found.push_back(op);
  });
  for (mlir::Operation *sync : found) {
    sync->getResult(0).replaceAllUsesWith(sync->getOperand(0));
    sync->erase();
  }
}

} // namespace pulse
