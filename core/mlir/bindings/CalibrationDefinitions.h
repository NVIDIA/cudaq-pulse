//===- CalibrationDefinitions.h - A system file's definitions -------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What the extension does with the definitions of a system file's
// "calibrations" block (QuantumSystem.mlir_definitions): check each as the
// file is read, and resolve a loaded module's calls of them by name, each
// through makeCallee (cudaq-pulse/Transforms/Definitions.h). In a unit of
// its own, so that the rest of the extension is built as it is without it.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_BINDINGS_CALIBRATIONDEFINITIONS_H
#define CUDAQ_PULSE_BINDINGS_CALIBRATIONDEFINITIONS_H

#include <nanobind/nanobind.h>

#include "mlir/IR/BuiltinOps.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cudaq_pulse {

/// Resolves, in place and in `module`'s context, each pulse.call of
/// `module` that names a definition of `definitions` (by name: its text)
/// which the module does not hold: the callee of the definition, made for
/// the lines of its qudits, is put in the module and the call runs it.
/// `lines` gives, for each qudit argument of `entry` in order, whether its
/// controller has a drive line and a readout line for it (empty: both).
/// Whether a call was resolved; the module is then verified.
/// Throws std::invalid_argument with the reasons for a call or a definition
/// it cannot resolve, and for a module that does not verify with them.
bool resolveDefinitionsIn(mlir::ModuleOp module,
                          const std::map<std::string, std::string> &definitions,
                          const std::string &entry,
                          const std::vector<std::pair<bool, bool>> &lines);

/// Gives the calls of each definition of `changed` (by name: its new text)
/// in `module`, a module resolveDefinitionsIn resolved, the callee of its
/// new text, made as resolveDefinitionsIn makes it, in the place of the
/// callee the call ran, which goes. A function the module holds of a
/// definition's own name is left as it is. Whether a call was changed; the
/// new callees are then verified. Each new text is checked as check_definitions
/// checks a system file's, against the program clock `clockGHz`. Throws as
/// resolveDefinitionsIn throws, and for a text that is not a definition.
bool swapDefinitionsIn(mlir::ModuleOp module,
                       const std::map<std::string, std::string> &changed,
                       const std::string &entry,
                       const std::vector<std::pair<bool, bool>> &lines,
                       double clockGHz);

/// Adds check_definitions and resolve_definitions to the extension `m`.
void registerCalibrationDefinitions(nanobind::module_ &m);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_BINDINGS_CALIBRATIONDEFINITIONS_H
