// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CALIBRATIONDEFINITIONS_H
#define CUDAQ_PULSE_CORE_CALIBRATIONDEFINITIONS_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cudaq_pulse {

using DefinitionTexts = std::map<std::string, std::string>;

struct LoadedDefinitionSignature {
  // Value name, MLIR scalar type, and how the function uses it as a length.
  std::vector<std::tuple<std::string, std::string, int>> values;
  std::vector<std::pair<bool, bool>> qudits;
  std::vector<std::vector<int64_t>> coupling;
  int64_t readouts;
  std::vector<int64_t> returned;
  std::map<std::string, int64_t> lengthDefaults;
};

/// Resolves, in place and in `module`'s context, each pulse.call of
/// `module` that names a definition of `definitions` (by name: its text)
/// which the module does not hold: the callee of the definition, made for
/// the lines of its qudits, is put in the module and the call runs it.
/// `lines` gives, for each qudit argument of `entry` in order, whether its
/// controller has a drive line and a readout line for it (empty: both).
/// With `keepParsed`, the load context can retain unchanged definitions.
/// Whether a call was resolved; the module is then verified.
/// Throws std::invalid_argument with the reasons for a call or a definition
/// it cannot resolve, and for a module that does not verify with them.
bool resolveDefinitionsIn(mlir::ModuleOp module,
                          const DefinitionTexts &definitions,
                          const std::string &entry,
                          const std::vector<std::pair<bool, bool>> &lines,
                          bool keepParsed = false);

/// Gives the calls of each definition of `changed` (by name: its new text)
/// in `module`, a module resolveDefinitionsIn resolved, the callee of its
/// new text, made as resolveDefinitionsIn makes it, in the place of the
/// callee the call ran, which goes. A function the module holds of a
/// definition's own name is left as it is. Whether a call was changed; the
/// new callees are then verified. Each new text is checked as check_definitions
/// checks a system file's, against the program clock `clockGHz`. Throws as
/// resolveDefinitionsIn throws, and for a text that is not a definition.
bool swapDefinitionsIn(mlir::ModuleOp module, const DefinitionTexts &changed,
                       const std::string &entry,
                       const std::vector<std::pair<bool, bool>> &lines,
                       double clockGHz);

/// Copy a placed call schedule and install replacement callees with matching
/// timing. Return an empty result if a replacement could move an operation.
mlir::OwningOpRef<mlir::ModuleOp>
swapPlacedCallCallees(mlir::ModuleOp placed, mlir::ModuleOp replacement,
                      const std::vector<std::string> &names);

namespace definitions {

std::map<std::string, std::string> check(const DefinitionTexts &given,
                                         double clockGHz);

std::string ofKernel(const std::string &text, const std::string &name,
                     const std::vector<int64_t> &returned,
                     const std::string &timed,
                     const std::vector<int64_t> &lengths,
                     const std::map<std::string, int64_t> &defaults);

/// Turn kernel modules in the same context into a definition in place. For
/// length arguments, `module` is symbolic and `timed` was verified at the
/// default lengths. Otherwise `module` was scheduled and verified and
/// `timed` is empty.
std::string ofKernel(mlir::ModuleOp module, mlir::ModuleOp timed,
                     const std::string &name,
                     const std::vector<int64_t> &returned,
                     const std::vector<int64_t> &lengths,
                     const std::map<std::string, int64_t> &defaults);

LoadedDefinitionSignature
signature(const std::string &name, const std::string &text,
          const std::vector<std::pair<bool, bool>> &lines);

std::string resolve(const std::string &text, const DefinitionTexts &given,
                    const std::string &entry,
                    const std::vector<std::pair<bool, bool>> &lines);

} // namespace definitions
} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_CORE_CALIBRATIONDEFINITIONS_H
