//===- Loader.h       - A scheduled function of another compiler's module -===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// What load() reads from a module that another compiler wrote, and the module
// it writes from it. The module is untrusted input: what is checked of it is
// said at each function. These are in a translation unit of their own so
// that the code compiling a kernel is built as it is without them.
//
//===----------------------------------------------------------------------===//

#ifndef CUDAQ_PULSE_CORE_LOADER_H
#define CUDAQ_PULSE_CORE_LOADER_H

#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cudaq_pulse {

/// Parses a compiler-produced module, with the shared compile diagnostics.
mlir::OwningOpRef<mlir::ModuleOp> parseModule(const std::string &text,
                                              mlir::MLIRContext *ctx,
                                              const std::string &what);

} // namespace cudaq_pulse

namespace cudaq_pulse::loader {

/// What load() is given for a value argument of the entry: a number, and
/// whether it was given as an int (`whole`).
struct GivenValue {
  bool integer = false;
  int64_t whole = 0;
  double number = 0.0;
  /// A waveform value's samples, one per cycle (`listed`).
  bool listed = false;
  std::vector<double> samples;
};
/// The values load() is given, by the names the module lists.
using GivenValues = std::map<std::string, GivenValue>;

struct LoadFunctionInputs {
  std::string entry;
  double clockGHz = 0.0;
  int64_t qudits = 0;
  // The module's latency and dispatch key overrides by function name.
  std::map<std::string, std::array<double, 3>> latencies;
  std::map<std::string, int64_t> dispatchKeys;
  std::map<int64_t, int64_t> linkIds;
  // An empty schedule takes a timed function as written.
  std::string schedule;
  GivenValues values;
  bool copyCalledFunctions = false;
};

struct LoadedCallable {
  std::string name;
  int64_t dispatchKey;
  int64_t link;
  std::vector<std::string> arguments;
  std::vector<std::string> results;
  std::array<double, 3> latency;
  std::string mode;
  std::string submit;
  std::optional<double> timeout;
  std::optional<double> deadline;
  std::optional<double> reactionDeadline;
};

struct LoadedSubmission {
  std::string name;
  int64_t writtenCycles;
  int64_t neededCycles;
  std::vector<std::optional<int64_t>> words;
  bool indirect;
};

/// Parses an external module from assembly or bytecode. The depth and symbol
/// table limits of load() apply even when the caller defers verification. The
/// assembly or bytecode is borrowed only for the duration of the call.
mlir::OwningOpRef<mlir::ModuleOp> read(mlir::MLIRContext *ctx,
                                       llvm::StringRef text, bool verify);

/// Verifies a module that read() returned unverified.
void verify(mlir::ModuleOp module);

std::vector<LoadedCallable> callableData(mlir::ModuleOp module);
std::map<int64_t, std::string> linkNameData(mlir::ModuleOp module);
std::vector<LoadedSubmission> submissionData(mlir::MLIRContext *ctx,
                                             llvm::StringRef text);

/// The distinct names of the module's calls, in order of first occurrence.
std::vector<std::string> heldCalls(mlir::ModuleOp module);

/// Selects and binds the specified entry as main from a borrowed source.
mlir::OwningOpRef<mlir::ModuleOp> function(mlir::ModuleOp module,
                                           const LoadFunctionInputs &input);

/// Takes the module, selecting and binding the specified entry as main.
mlir::OwningOpRef<mlir::ModuleOp>
function(mlir::OwningOpRef<mlir::ModuleOp> module,
         const LoadFunctionInputs &input);

/// Whether the number `value` (a function's argument) sets a length in
/// `module`: a wait's, a waveform's, or one in a function a call passes it
/// to, as load() puts such a number in. With `widthOnly`, only a
/// waveform's length counts: a wait takes 0 cycles, a waveform 1 or more.
bool setsLength(mlir::Value value, mlir::ModuleOp module,
                bool widthOnly = false);

/// Each call of `module`'s main that passes a function numbers that set a
/// length in it runs that function's copy with those numbers in, timed for
/// them, as load() makes it when its passes schedule the function (a
/// kernel's calls of definitions by name): also at the lengths the function
/// is written with, so that a call whose number is an f64 is one unit of a
/// known length.
void retimeCalls(mlir::ModuleOp module);

/// For a `module` whose main function() gave to be scheduled with the
/// functions its calls run beside it, once it is scheduled: writes every
/// call of main out, as function() does for a function that came
/// scheduled, and takes the called functions away. Whether the module was
/// such a module; any other is left as it is.
bool writeCalls(mlir::MLIRContext *ctx, mlir::ModuleOp module);

/// For a `module` whose main function() gave as scheduled (timed), once its
/// control system is on it: each drive, readout and wait on a line with a
/// delay starts that line's delay later, as the schedule passes move them
/// after scheduling; main is then placed and its tone changes are placed
/// again with pulse-frame-changes at the given readout latency. Whether
/// some operation moved. Throws std::invalid_argument where the delays
/// take the program past 2^60 cycles.
bool applyLineDelays(mlir::ModuleOp module, int64_t readoutLatency);

/// applyLineDelays for a module that holds a coupling line, in the variant
/// that knows its ops (LoaderCoupled.cpp).
bool applyCoupledLineDelays(mlir::ModuleOp module);

/// A coupling line of a loaded function bound to its qudits: the indices of
/// the qudits it reaches, ascending, and whether a pulse on it is at a tone.
using LoadedCouplingLine = std::tuple<std::vector<int64_t>, bool>;

/// The coupling lines of the main function of `module`, which load() bound
/// to its qudits, one per set of qudits. A pulse on one is at baseband, or at
/// the line's own tone: a pulse.tone driven on that line alone. Throws
/// std::invalid_argument for a pulse at any other tone, or for two tones of
/// one line.
std::vector<LoadedCouplingLine> couplingLines(mlir::ModuleOp module);

/// Why `module`, whose main holds a coupling line, is refused for what the
/// passes do not do beside one yet, in the words compile refuses a kernel
/// in: a schedule block, or a select taken while the program runs (a
/// measurement's in compile's words, a value argument's in its own); null
/// for none.
const char *besideCouplingLines(mlir::ModuleOp module);

/// What a coupling line is given (CouplingLineFacts): its qudits as
/// couplingLines() gives them; the controller that drives it among several
/// (-1: none named), its delay and its own timestep in program cycles (0:
/// none), as the control system says; and for a line driven at its tone,
/// that tone's frequency in Hz and the qudits and scales of its following
/// (`pulse.coupling_tone`), as the quantum system says.
using CouplingLineFacts = std::tuple<
    std::vector<int64_t>, int64_t, int64_t, int64_t,
    std::optional<std::tuple<double, int64_t, int64_t, int64_t, int64_t>>>;

/// Gives each coupling line of `module`'s main what `facts` says of it, as
/// compile writes it on a line it fetches and on the line's tone.
void placeCouplingLines(mlir::ModuleOp module,
                        const std::vector<CouplingLineFacts> &facts);

} // namespace cudaq_pulse::loader

#endif // CUDAQ_PULSE_CORE_LOADER_H
