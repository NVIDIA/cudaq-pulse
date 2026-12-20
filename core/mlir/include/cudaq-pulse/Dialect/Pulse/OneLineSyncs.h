// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A pulse.sync of one line holds nothing back: its line is in step with
// itself. The verifier accepts one, and the kernel front end emits none, so
// MLIR read from text has its one-line syncs erased as it enters the
// compiler, before any pass, schedule or walk sees it: a program then
// schedules the same whichever way it came.

#pragma once

#include <cstddef>
#include <cstring>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Operation.h"

namespace pulse {

/// Whether `text` may hold a pulse.sync of one line: one whose operands,
/// up to its `:`, have no comma between them (or an attribute or a
/// comment, which may). Text of syncs of two lines or more only is not
/// walked; bytecode, which names no op as text does, always is.
///
/// One pass over the text: memchr goes from one 'y' to the next (a rare
/// byte in Pulse assembly; "pulse.sync" has one). A 'y' in "pulse.sync" has
/// its operands read up to its ':', or up to the next "pulse.sync" before
/// it, which is read in turn: a sync named in a comment or a string before
/// a sync of one line never hides it. Every module read from text pays
/// this, so it is kept to that one pass.
inline bool mayHoldOneLineSync(llvm::StringRef text) {
  if (text.starts_with("ML\xefR"))
    return true;
  constexpr llvm::StringLiteral before = "pulse.s"; // "pulse.sync" up to 'y'
  if (text.size() < before.size() + 3)
    return false;
  const char *begin = text.begin();
  const char *end = text.end();
  // Whether the 'y' at `y` is the one of "pulse.sync".
  auto syncAt = [&](const char *y) {
    return end - y >= 3 && y[1] == 'n' && y[2] == 'c' &&
           y - begin >= static_cast<std::ptrdiff_t>(before.size()) &&
           std::memcmp(y - before.size(), before.data(), before.size()) == 0;
  };
  const char *at = begin + before.size();
  while (end - at >= 3) { // room for "ync"
    at = static_cast<const char *>(std::memchr(at, 'y', end - at));
    if (!at)
      return false;
    if (!syncAt(at)) {
      ++at;
      continue;
    }
    bool comma = false;
    const char *next = nullptr;
    for (at += 3; at != end && *at != ':'; ++at) {
      if (*at == ',') {
        comma = true;
      } else if (*at == '{' || (*at == '/' && at + 1 != end && at[1] == '/')) {
        return true;
      } else if (*at == 'y' && syncAt(at)) {
        // Another sync before this one's ':': its operands, up to the same
        // ':', are the end of these, so it decides for both.
        next = at;
        break;
      }
    }
    if (next)
      continue;
    if (!comma)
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
