//===- ModuleLoader.cpp - A function of another compiler's module ---------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "ModuleLoader.h"
#include "cudaq-pulse/Dialect/Pulse/OneLineSyncs.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/SHA256.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

// The dialects' generated classes, in the order their definitions need,
// and after them the header that reads the timed operations.
// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/LineDelay.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Analysis/CallTiming.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Dialect/Simulation/Simulation.h"
#include "cudaq-pulse/Transforms/Passes.h"

#include "ContextDialects.h"
#include "LoadedLineDelays.h"

namespace pulse {
/// The rules a function a pulse.call runs keeps (PulseCallCheck.cpp).
mlir::LogicalResult checkCalledFunction(mlir::func::FuncOp callee);
} // namespace pulse
// clang-format on

namespace cudaq_pulse::loader {
namespace {

/// On the main of a module function() gave to be scheduled with the
/// functions its calls run beside it: the name the function had. writeCalls
/// takes it away.
constexpr llvm::StringLiteral kLoadedEntryAttr = "pulse.loaded_entry";
// A number retimeCalled put into a copy of a called function in place of its
// argument (the argument's index), until the calls are placed.
constexpr llvm::StringLiteral kArgumentOfAttr = "pulse.argument_of";
/// The name of the value a constant was put in for, or computed from, while
/// the function loads: what a length that cannot be fixed is refused by.
constexpr llvm::StringLiteral kValueOfAttr = "pulse.value_of";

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

/// Collects the error diagnostics this thread emits while it is alive, so
/// that a refusal carries them; another thread's go on to its own handler.
class DiagnosticCollector {
public:
  explicit DiagnosticCollector(mlir::MLIRContext *ctx)
      : owner_(std::this_thread::get_id()),
        handler_(ctx, [this](mlir::Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() != mlir::DiagnosticSeverity::Error ||
              std::this_thread::get_id() != owner_)
            return mlir::failure();
          llvm::raw_string_ostream os(messages_);
          os << "\n  " << diagnostic.getLocation() << ": " << diagnostic;
          for (mlir::Diagnostic &note : diagnostic.getNotes())
            os << "\n    note: " << note;
          return mlir::success();
        }) {}

  [[noreturn]] void fail(const std::string &what) const {
    throw std::runtime_error(what + messages_);
  }

private:
  std::string messages_;
  std::thread::id owner_;
  mlir::ScopedDiagnosticHandler handler_;
};

/// Parse `text`, verified unless `verify` is false, raising with the
/// parser's and the verifier's diagnostics on failure.
mlir::OwningOpRef<mlir::ModuleOp> parseModule(const std::string &text,
                                              mlir::MLIRContext *ctx,
                                              const std::string &what,
                                              bool verify = true) {
  DiagnosticCollector diagnostics(ctx);
  mlir::ParserConfig config(ctx, verify);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, config);
  if (!module) {
    // A module that takes an expectation, read again by the caller in a
    // context with the simulation dialect; one that names a probe, say, in
    // one that registers it.
    requireSimulationDialect(text, ctx);
    requireRegisteredApart(text, ctx);
    diagnostics.fail(what);
  }
  pulse::eraseOneLineSyncs(module.get(), text);
  return module;
}

class Loader {
public:
  explicit Loader(mlir::MLIRContext *ctx) : ctx_(ctx), builder_(ctx) {}

  /// The scheduled function `entry` of the module `text` (assembly or
  /// bytecode), as a module of its own whose `main` takes the function's
  /// qudits as slots, in argument order: what place_carriers() binds. The
  /// function's results and its attributes other than its schedule state are
  /// dropped.
  /// A module another compiler wrote, parsed and verified by MLIR as it is
  /// given: nothing here bounds the depth of that parse, text or bytecode.
  ///
  /// After parsing, the module's regions are measured without recursion,
  /// the module's own body counting as the first: one nested deeper than
  /// kMostNesting is refused before anything walks or copies it (254
  /// branches or loops nested in a function are the most that load), and
  /// so is any operation with a symbol table of its own below the module,
  /// so every symbol is one of the module's own table.
  static constexpr int kMostNesting = 256;
  static mlir::OwningOpRef<mlir::ModuleOp> parseForeign(const std::string &text,
                                                        mlir::MLIRContext *ctx,
                                                        bool verify = true) {
    auto source =
        parseModule(text, ctx, "load: cannot read the module", verify);
    // Depth first with an explicit stack: (operation, depth of its regions).
    llvm::SmallVector<std::pair<mlir::Operation *, int>> open;
    for (mlir::Operation &op : *source->getBody())
      open.emplace_back(&op, 1);
    while (!open.empty()) {
      auto [op, depth] = open.pop_back_val();
      if (op->hasTrait<mlir::OpTrait::SymbolTable>())
        throw std::invalid_argument(
            "load: the module holds '" + op->getName().getStringRef().str() +
            "', which has symbols of its own (a module inside the module); "
            "a loaded module is one module of functions");
      if (op->getNumRegions() && depth >= kMostNesting)
        throw std::invalid_argument(
            "load: the module nests regions deeper than " +
            std::to_string(kMostNesting) + "; write it with less nesting");
      for (mlir::Region &region : op->getRegions())
        for (mlir::Block &block : region)
          for (mlir::Operation &inner : block)
            open.emplace_back(&inner, depth + 1);
    }
    return source;
  }
  /// The most operations the calls of a loaded function may write in place,
  /// and the deepest its calls may nest.
  static constexpr int64_t kMostWritten = int64_t(1) << 20;
  static constexpr size_t kMostCallDepth = 256;
  /// What a function of a loaded module may not hold, whether it is the
  /// entry or a function the entry calls: a qudit of its own (the program's
  /// qudits are the entry's arguments), a function taken as a value, a raw
  /// IQ acquisition (it has no start, and a controller program no event for
  /// it), a time outside the range a schedule counts in. A called function
  /// also holds no region but a branch, and selects no value at run time.
  static void refuseUnsupported(mlir::func::FuncOp function, bool called,
                                bool written = false, bool bound = false) {
    std::string name = function.getSymName().str();
    if (called && function->hasAttr("pulse.selected_values"))
      throw std::invalid_argument(
          "load: " + name +
          " selects values at run time (pulse.selected_values), which a "
          "loaded function cannot do yet");
    // A loop that is left at run time has no schedule to load yet. Looked
    // for only in a process that has verified one.
    if (pulse::leaveIfVerified()) [[unlikely]]
      function.getBody().walk([&](mlir::Operation *op) {
        if (op->getName().getStringRef() == "pulse.leave_if")
          throw std::invalid_argument(
              "load: " + name +
              " leaves a loop at run time with pulse.leave_if, which is not "
              "scheduled yet; a loaded function runs every round of its "
              "loops");
      });
    // The operations of the body: the function is not one of them.
    function.getBody().walk([&](mlir::Operation *op) {
      llvm::StringRef kind = op->getName().getStringRef();
      if (kind == "pulse.iq_acquire")
        throw std::invalid_argument(
            "load: " + name +
            " acquires a raw IQ point with pulse.iq_acquire, which has no "
            "start and no event in a controller program; a loaded function "
            "measures with pulse.readout");
      // A function bound to its qudits holds them where it took them.
      if (kind == "pulse.qudit_alloc" && !bound)
        throw std::invalid_argument(
            "load: " + name +
            " allocates a qudit; a loaded function plays on the qudits it "
            "takes");
      if (kind == "func.call")
        throw std::invalid_argument(
            "load: " + name +
            " calls a function with func.call; a loaded function runs a "
            "function scheduled on its own with pulse.call");
      if (kind == "func.constant" || kind == "func.call_indirect")
        throw std::invalid_argument(
            "load: " + name +
            " takes a function as a value; a loaded function calls the "
            "module's functions by name");
      if (called && op->getNumRegions() && !mlir::isa<mlir::scf::IfOp>(op))
        throw std::invalid_argument(
            "load: " + name +
            " has a loop or a schedule block; a called function is written "
            "without them");
      constexpr int64_t most = int64_t(1) << 50;
      std::optional<int64_t> start = pulse::startCycles(op);
      std::optional<int64_t> duration = pulse::durationCycles(op);
      if ((start && (*start < 0 || *start > most)) ||
          (duration && (*duration < 0 || *duration > most)) ||
          llvm::any_of(pulse::periodCycles(op), [](int64_t period) {
            return period < 0 || period > most;
          }))
        throw std::invalid_argument(
            "load: " + name +
            " has an operation whose start, duration or period is outside 0 "
            "to 2^50 cycles" +
            (written ? " once its calls are written out" : ""));
      // In loops an operation starts a period later each trip: its last
      // start is held to the range too. That takes the trips of every loop
      // around it, whatever is between a loop and the operation: an
      // scf.for that counts signed, with bounds and a step that are
      // constants of at most 2^50 either way, so that counting its trips
      // cannot overflow here or in any pass; and no other kind of loop.
      if (!start)
        return;
      auto unbounded = [&](const char *why) {
        return std::invalid_argument(
            "load: " + name + " has a timed operation in " + why +
            (written ? " once its calls are written out" : ""));
      };
      llvm::SmallVector<int64_t, 2> trips;
      for (mlir::Operation *parent = op->getParentOp();
           parent && parent != function.getOperation();
           parent = parent->getParentOp()) {
        // Met before the loop or block that holds it (the walk is
        // post-order): a called function is refused for that, as below.
        if (called && !mlir::isa<mlir::scf::IfOp>(parent))
          throw std::invalid_argument(
              "load: " + name +
              " has a loop or a schedule block; a called function is written "
              "without them");
        // What reads a loaded function takes an operation in a schedule
        // block with every loop around the block, as one in a branch.
        if (mlir::isa<mlir::scf::IfOp, pulse::ScheduleBlockOp>(parent))
          continue;
        auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent);
        if (!loop)
          throw unbounded("a region that is neither a branch nor an scf.for "
                          "loop; a loaded function repeats with scf.for");
        auto within = [&](mlir::Value bound) {
          // An index: a wider constant would be cut to 64 bits.
          std::optional<int64_t> value = bound.getType().isIndex()
                                             ? pulse::constantIndex(bound)
                                             : std::nullopt;
          return value && *value >= -most && *value <= most;
        };
        // The bounds first: the count of bounds outside them can overflow.
        std::optional<int64_t> count;
        if (!loop.getUnsignedCmp() && within(loop.getLowerBound()) &&
            within(loop.getUpperBound()) && within(loop.getStep()))
          count = pulse::constantTripCount(loop);
        if (!count)
          throw unbounded(
              "a loop whose bounds are not constants; a loaded loop counts "
              "signed and gives its bounds and its step as index constants "
              "of at most 2^50, the step above 0");
        trips.push_back(*count);
      }
      // Outermost first, as the periods are.
      std::reverse(trips.begin(), trips.end());
      llvm::ArrayRef<int64_t> periods = pulse::periodCycles(op);
      int64_t last = *start;
      for (auto [count, period] : llvm::zip(trips, periods)) {
        // Within the range, `last` and `period` cannot overflow the sum.
        if (count > 1 && period > 0 && count - 1 > (most - last) / period)
          throw std::invalid_argument(
              "load: " + name +
              " has an operation in a loop whose last trip starts past 2^50 "
              "cycles" +
              (written ? " once its calls are written out" : ""));
        if (count > 1)
          last += (count - 1) * period;
      }
    });
  }
  /// Whether `attribute` of `op` is one of the two phases a drive is read
  /// with beside its tone's frame: `frame_phase_offset`, a constant phase
  /// shift folded into the drive (pulse-fold-phases writes it), which stays
  /// in the tone's frame, and `phase_offset`, the drive's own, which no
  /// pass sets (fusing two drives carries one over) and the export and the
  /// simulator read. Each is a finite f64 on a pulse.drive; under these
  /// names anything else, or on any other operation, is another compiler's
  /// attribute.
  static bool isDrivePhase(mlir::Operation *op,
                           mlir::NamedAttribute attribute) {
    llvm::StringRef name = attribute.getName().getValue();
    if (name != "frame_phase_offset" && name != "phase_offset")
      return false;
    auto phase = mlir::dyn_cast<mlir::FloatAttr>(attribute.getValue());
    return phase && mlir::isa<pulse::DriveOp>(op) && phase.getType().isF64() &&
           phase.getValue().isFinite();
  }
  /// The operations of `function` that compute from the answer of a
  /// classical call, through operations without regions: what the verifier
  /// takes for a value that depends on an answer.
  static llvm::DenseSet<mlir::Operation *>
  computedFromAnswers(mlir::func::FuncOp function) {
    llvm::DenseSet<mlir::Operation *> computed;
    llvm::SmallVector<mlir::Operation *, 16> open;
    function.walk([&](classical::WaitOp answer) { open.push_back(answer); });
    while (!open.empty())
      for (mlir::Operation *user : open.pop_back_val()->getUsers())
        if (user->getNumRegions() == 0 && computed.insert(user).second)
          open.push_back(user);
    return computed;
  }
  /// What telling such a wait takes: the function, its name for a refusal,
  /// and the operations computed from an answer, found when first needed.
  struct Marked {
    mlir::func::FuncOp function;
    const std::string &entry;
    std::optional<llvm::DenseSet<mlir::Operation *>> computed;
  };
  /// Whether `op`, which carries the mark of a wait whose length is the
  /// answer of a classical call (`classical.variable`), is such a wait: a
  /// pulse.wait whose length is computed from an answer. The verifier does
  /// not hold a marked operation to the length it takes, since the answer
  /// gives it while the program runs, so the mark is kept only where an
  /// answer does: on any other operation it is another compiler's
  /// attribute, and a drive, a readout or a wait of constant length is then
  /// verified for the length it has. A wait that keeps the mark states its
  /// lowest length (`pulse.min_cycles`, a 64-bit integer) and reserves
  /// that, as the scheduler places it.
  [[gnu::cold, gnu::noinline]] static bool isRunTimeWait(mlir::Operation *op,
                                                         Marked &marked) {
    const std::string &entry = marked.entry;
    std::optional<llvm::DenseSet<mlir::Operation *>> &computed =
        marked.computed;
    mlir::func::FuncOp function = marked.function;
    auto wait = mlir::dyn_cast<pulse::WaitOp>(op);
    if (!wait)
      return false;
    if (!computed)
      computed = computedFromAnswers(function);
    mlir::Operation *length = wait.getDuration().getDefiningOp();
    if (!length || !computed->contains(length))
      return false;
    auto lowest = op->getAttrOfType<mlir::IntegerAttr>("pulse.min_cycles");
    std::optional<int64_t> reserved = pulse::durationCycles(op);
    if (!lowest || !lowest.getType().isSignlessInteger(64))
      throw std::invalid_argument(
          "load: " + entry +
          " has a wait whose length is the answer of a classical call "
          "(classical.variable) without a lowest length; such a wait is a "
          "pulse.variable_wait that states it in pulse.min_cycles, a 64-bit "
          "integer");
    if (reserved && *reserved != lowest.getInt())
      throw std::invalid_argument(
          "load: " + entry +
          " has a wait whose length is the answer of a classical call "
          "(classical.variable) with duration_cycles = " +
          std::to_string(*reserved) +
          " and pulse.min_cycles = " + std::to_string(lowest.getInt()) +
          "; such a wait reserves its lowest length, and what follows it "
          "starts after that");
    return true;
  }
  /// Refuses the call of `name`, a function whose lines' delays are applied:
  /// which delays its schedule holds is not known.
  [[noreturn, gnu::cold, gnu::noinline]] static void
  refusePlaced(const std::string &caller, const std::string &name) {
    throw std::invalid_argument(
        "load: " + caller + " calls " + name +
        ", which is placed (its lines' delays applied); a function a call "
        "runs is timed, and load applies the control system's delays");
  }
  /// The function `caller` calls by `name`, checked to be one a call can be
  /// written in place of: defined, scheduled, one block that ends in a
  /// return, and no loop, schedule block or qudit of its own. With
  /// `copies`, for calls the schedule passes placed, it may be one of their
  /// copies for lines with a delay, which is placed.
  static mlir::func::FuncOp calledFunction(mlir::SymbolTable &source,
                                           const std::string &caller,
                                           const std::string &name,
                                           bool copies) {
    auto callee = source.lookup<mlir::func::FuncOp>(name);
    if (!callee || callee.isDeclaration())
      throw std::invalid_argument("load: " + caller + " calls " + name +
                                  ", which the module does not define");
    pulse::ScheduleState state = pulse::scheduleStateOf(callee);
    if (state == pulse::ScheduleState::Placed &&
        !(copies && callee->hasAttr(pulse::kLineDelaysAttr)))
      refusePlaced(caller, name);
    if (state != pulse::ScheduleState::Timed &&
        state != pulse::ScheduleState::Placed)
      throw std::invalid_argument("load: " + caller + " calls " + name +
                                  ", which is not scheduled");
    if (!llvm::hasSingleElement(callee.getBody()))
      throw std::invalid_argument("load: " + name + " has more than one block");
    if (callee.getBody().front().empty() ||
        !mlir::isa<mlir::func::ReturnOp>(callee.getBody().front().back()))
      throw std::invalid_argument("load: " + name +
                                  " does not end in a return");
    refuseUnsupported(callee, /*called=*/true);
    return callee;
  }
  /// A call states when it starts (the schedule passes place none), and one
  /// period per loop around it, as every timed operation there has. A
  /// function a call runs is `called`: it has no loop, and its calls take the
  /// periods of the call it is written for.
  /// Refuses `call`, about to be written out of `entry`, where it states a
  /// length shorter than the function it runs (of `source`): the verifier
  /// leaves that to the load for a call that passes numbers, which may time
  /// its function for them.
  static void refuseShorter(pulse::CallOp call, mlir::ModuleOp source,
                            const std::string &entry) {
    std::optional<int64_t> stated = call.getDurationCycles();
    if (!stated)
      return;
    auto runs =
        source.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr().getAttr());
    auto length =
        runs ? runs->getAttrOfType<mlir::IntegerAttr>(pulse::kLengthCyclesAttr)
             : mlir::IntegerAttr();
    if (length && *stated < length.getInt())
      throw std::invalid_argument(
          "load: " + entry + " calls " + shownName(call.getCallee()) + " for " +
          std::to_string(*stated) + " cycles, and it is " +
          std::to_string(length.getInt()) + " cycles long");
  }

  static void refuseUnplaced(pulse::CallOp call, const std::string &caller,
                             bool called) {
    std::string callee = call.getCallee().str();
    if (!call.getStartCycles())
      throw std::invalid_argument(
          "load: " + caller + " calls " + callee +
          " without stating when it starts; a call in a loaded function "
          "states its start in cycles");
    // The range every timed operation of a loaded function is held to.
    constexpr int64_t most = int64_t(1) << 50;
    auto outside = [&](int64_t cycles) { return cycles < 0 || cycles > most; };
    if (outside(static_cast<int64_t>(*call.getStartCycles())) ||
        outside(static_cast<int64_t>(call.getDurationCycles().value_or(0))) ||
        llvm::any_of(call.getPeriodCycles(), outside))
      throw std::invalid_argument(
          "load: " + caller + " calls " + callee +
          " with a start, duration or period outside 0 to 2^50 cycles");
    size_t periods = call.getPeriodCycles().size();
    if (called && periods)
      throw std::invalid_argument(
          "load: " + caller + " calls " + callee +
          " with a period_cycles; a called function has no loop, and its "
          "calls take the periods of the call it is written for");
    size_t loops = 0;
    for (mlir::Operation *parent = call->getParentOp();
         parent && !mlir::isa<mlir::func::FuncOp>(parent);
         parent = parent->getParentOp())
      loops += mlir::isa<mlir::scf::ForOp>(parent);
    if (periods != loops)
      throw std::invalid_argument(
          "load: " + caller + " calls " + callee + " inside " +
          std::to_string(loops) + " scf.for loop(s) and states " +
          std::to_string(periods) +
          " period(s); give period_cycles one period per scf.for around the "
          "call, outermost first (array<i64: outer, ..., inner>), and none "
          "outside a loop");
  }
  /// What a call of a function puts in its place.
  struct Written {
    /// Its operations and those of the functions it calls, counted up to
    /// just past the most a load writes.
    int64_t operations = 0;
    /// The calls below it: 1 for a function that calls none.
    size_t calls = 1;
    /// The branches around its innermost operation once its own calls are
    /// written out.
    int nesting = 0;
  };
  /// How many branches and loops of its function are around `op`.
  static int regionsAround(mlir::Operation *op) {
    int around = 0;
    for (mlir::Operation *parent = op->getParentOp();
         parent && !mlir::isa<mlir::func::FuncOp>(parent);
         parent = parent->getParentOp())
      ++around;
    return around;
  }
  /// The calls of `first` nest deeper than a load follows.
  [[noreturn]] static void refuseCallDepth(const std::string &first) {
    throw std::invalid_argument("load: the calls of " + first +
                                " nest deeper than " +
                                std::to_string(kMostCallDepth));
  }
  /// Written out, the calls of `first` nest regions deeper than a loaded
  /// module may: the bound parseForeign holds the module to, for the
  /// function its calls make.
  [[noreturn]] static void refuseNesting(const std::string &first) {
    throw std::invalid_argument("load: written in its place, the calls of " +
                                first + " nest regions deeper than " +
                                std::to_string(kMostNesting) +
                                "; write them with less nesting");
  }
  /// What a call of `name` writes in its place. `open` holds the functions
  /// being counted: one met again calls itself. A function counted before
  /// is not counted again, and is held to the same bounds from what was
  /// kept of it: how deep its calls go below it, and how deep they nest.
  static Written writtenBy(mlir::SymbolTable &source, const std::string &caller,
                           const std::string &name,
                           llvm::StringMap<Written> &known,
                           llvm::SmallVectorImpl<std::string> &open,
                           bool copies) {
    auto found = known.find(name);
    if (found != known.end()) {
      if (open.size() + found->second.calls > kMostCallDepth + 1)
        refuseCallDepth(open.front());
      return found->second;
    }
    if (llvm::is_contained(open, name))
      throw std::invalid_argument("load: " + name +
                                  " calls a function that calls itself");
    if (open.size() > kMostCallDepth)
      refuseCallDepth(open.front());
    mlir::func::FuncOp callee = calledFunction(source, caller, name, copies);
    open.push_back(name);
    Written written;
    // The callee's own calls are counted after the walk, not from inside
    // it: the stack then grows with the calls' nesting only.
    llvm::SmallVector<pulse::CallOp> nestedCalls;
    callee.walk([&](mlir::Operation *op) {
      if (op == callee.getOperation())
        return;
      written.operations = std::min(written.operations + 1, kMostWritten + 1);
      if (auto nested = mlir::dyn_cast<pulse::CallOp>(op))
        nestedCalls.push_back(nested);
      else if (op->getNumRegions())
        written.nesting = std::max(written.nesting, regionsAround(op) + 1);
    });
    for (pulse::CallOp nested : nestedCalls) {
      refuseUnplaced(nested, name, /*called=*/true);
      Written below = writtenBy(source, name, nested.getCallee().str(), known,
                                open, copies);
      written.operations =
          std::min(written.operations + below.operations, kMostWritten + 1);
      written.calls = std::max(written.calls, below.calls + 1);
      written.nesting =
          std::max(written.nesting, regionsAround(nested) + below.nesting);
      // The module's body and the function's are two of the regions.
      if (written.nesting > kMostNesting - 2)
        refuseNesting(open.front());
    }
    open.pop_back();
    return known[name] = written;
  }
  /// For a function that is scheduled after it is loaded: copies the
  /// functions its calls run, and theirs, from `source` beside `main`, as
  /// they are. The schedule passes place the calls, or refuse them where
  /// they are, and writeCalls then writes them out of the module itself.
  /// Whether `main` held a call.
  bool keepCalled(mlir::ModuleOp source, mlir::ModuleOp module,
                  mlir::func::FuncOp main, const std::string &entry) {
    llvm::StringSet<> kept;
    llvm::SmallVector<mlir::func::FuncOp> open{main};
    // Each function looked up once, in one table of the module.
    mlir::SymbolTable symbols(source);
    while (!open.empty()) {
      mlir::func::FuncOp function = open.pop_back_val();
      std::string caller =
          function == main ? entry : function.getSymName().str();
      function.walk([&](pulse::CallOp call) {
        std::string name = call.getCallee().str();
        if (!kept.insert(name).second)
          return;
        auto callee =
            symbols.lookup<mlir::func::FuncOp>(call.getCalleeAttr().getAttr());
        if (!callee || callee.isDeclaration())
          throw std::invalid_argument("load: " + caller + " calls " + name +
                                      ", which the module does not define");
        if (name == "main")
          throw std::invalid_argument(
              "load: " + entry +
              " calls a function named main, the name the "
              "loaded function takes");
        refuseUnsupported(callee, /*called=*/true);
        if (pulse::scheduleStateOf(callee) == pulse::ScheduleState::Placed)
          refusePlaced(caller, name);
        auto copy = mlir::cast<mlir::func::FuncOp>(callee->clone());
        module.push_back(copy);
        open.push_back(copy);
      });
    }
    return !kept.empty();
  }

  /// Writes every pulse.call of `main` out (pulse::expandCalls), with the
  /// functions the calls run copied from `source` for it. What the calls
  /// would write is counted before any is written: a function that calls
  /// another twice doubles at every level.
  /// Whether `main` held a call.
  bool writeCalls(mlir::ModuleOp source, mlir::ModuleOp module,
                  mlir::func::FuncOp main, const std::string &entry) {
    // The functions are beside `main` already where the module is its own
    // source (keepCalled).
    bool present = source == module;
    llvm::SmallVector<pulse::CallOp> calls;
    main.walk([&](pulse::CallOp call) { calls.push_back(call); });
    if (calls.empty())
      return false;
    llvm::StringMap<Written> counts;
    int64_t written = 0;
    // Each function looked up once, in one table of the module.
    mlir::SymbolTable symbols(source);
    for (pulse::CallOp call : calls) {
      refuseUnplaced(call, entry, /*called=*/false);
      // As written from the source: a call is held to its function's length
      // here (stateCallLengths holds the calls kept to be timed; the schedule
      // passes give a call its function's length).
      if (!present)
        refuseShorter(call, source, entry);
      llvm::SmallVector<std::string> open{entry};
      Written below = writtenBy(symbols, entry, call.getCallee().str(), counts,
                                open, present);
      if (regionsAround(call) + below.nesting > kMostNesting - 2)
        refuseNesting(entry);
      written += below.operations;
      if (written > kMostWritten)
        throw std::invalid_argument(
            "load: the calls of " + entry + " write more than " +
            std::to_string(kMostWritten) + " operations in its place");
    }
    for (const auto &counted : counts) {
      if (counted.getKey() == "main")
        throw std::invalid_argument(
            "load: " + entry +
            " calls a function named main, the name the "
            "loaded function takes");
      if (!present)
        module.push_back(
            symbols.lookup<mlir::func::FuncOp>(counted.getKey())->clone());
    }
    DiagnosticCollector diagnostics(ctx_);
    // Each called function keeps the rules for one (its results continue
    // its arguments in order, its recorded length is where its last
    // operation ends) before any call is written out by them.
    bool kept = true;
    for (auto function : module.getOps<mlir::func::FuncOp>())
      if (function != main)
        kept &= mlir::succeeded(pulse::checkCalledFunction(function));
    if (!kept ||
        mlir::failed(pulse::expandCallsMarked(module, main.getOperation())))
      diagnostics.fail("load: the calls of " + entry +
                       " cannot be written in its place");
    // The loaded module is the entry alone: a called function that
    // something still names (an attribute of another compiler) goes too.
    for (auto function :
         llvm::make_early_inc_range(module.getOps<mlir::func::FuncOp>()))
      if (function != main)
        function.erase();
    return true;
  }

  /// The name the module gives each link it states (`classical.links`), by
  /// link id; a link without a name is absent.
  std::map<int64_t, std::string> load_link_names(mlir::ModuleOp source) {
    std::map<int64_t, std::string> out;
    auto links = source->getAttrOfType<mlir::DictionaryAttr>("classical.links");
    if (!links)
      return out;
    for (mlir::NamedAttribute entry : links) {
      int64_t id = 0;
      auto facts = mlir::dyn_cast<mlir::DictionaryAttr>(entry.getValue());
      if (!facts || entry.getName().getValue().getAsInteger(10, id))
        continue;
      if (auto name = facts.getAs<mlir::StringAttr>("name"))
        if (!name.getValue().empty())
          out[id] = name.getValue().str();
    }
    return out;
  }

  using LoadedSubmission =
      std::tuple<std::string, int64_t, int64_t,
                 std::vector<std::optional<int64_t>>, bool>;
  /// Every submission of a module (assembly or bytecode): the function it
  /// calls, the cycles its schedule gives it, the cycles its link takes to
  /// send it as the classical check wrote them on it (-1 when the check
  /// wrote none), and its leading 64-bit integer arguments, each the
  /// constant it is or nothing; and whether its future goes anywhere but
  /// into a wait (it is yielded from a branch or a loop, or passed on), so
  /// that the wait that takes its answer does not name it directly.
  std::vector<LoadedSubmission> load_submissions(const std::string &text) {
    auto source = parseForeign(text, ctx_);
    std::vector<LoadedSubmission> out;
    source->walk([&](classical::SubmitOp submit) {
      auto needed =
          submit->getAttrOfType<mlir::IntegerAttr>("classical.submit_cycles");
      std::vector<std::optional<int64_t>> words;
      // Its first operand is the link; a message's words come next.
      for (mlir::Value operand : submit->getOperands().drop_front()) {
        if (!operand.getType().isInteger(64) || words.size() == kMostWords)
          break;
        llvm::APInt word;
        words.push_back(mlir::matchPattern(operand, mlir::m_ConstantInt(&word))
                            ? std::optional<int64_t>(word.getSExtValue())
                            : std::nullopt);
      }
      out.emplace_back(
          submit.getCallee().str(), pulse::durationCycles(submit).value_or(-1),
          needed ? needed.getInt() : int64_t(-1), std::move(words),
          !llvm::all_of(submit.getFuture().getUsers(),
                        [](mlir::Operation *user) {
                          return mlir::isa<classical::WaitOp>(user);
                        }));
    });
    return out;
  }
  /// The most leading integer arguments read per submission: a decoder
  /// message has four.
  static constexpr size_t kMostWords = 4;

  using LoadedCallable =
      std::tuple<std::string, int64_t, int64_t, std::vector<std::string>,
                 std::vector<std::string>, std::array<double, 3>, std::string,
                 std::string, std::optional<double>, std::optional<double>,
                 std::optional<double>>;
  /// The classical functions a module declares, in its order: name, dispatch
  /// key, link, argument and result descriptors, (min, nominal, max) latency
  /// in ns, mode, submit policy, timeout, deadline and reaction deadline.
  std::vector<LoadedCallable> load_callables(mlir::ModuleOp source) {
    auto strings = [](mlir::ArrayAttr values) {
      std::vector<std::string> out;
      for (mlir::Attribute value : values)
        out.push_back(mlir::cast<mlir::StringAttr>(value).getValue().str());
      return out;
    };
    auto number = [](std::optional<llvm::APFloat> value) {
      return value ? std::optional<double>(value->convertToDouble())
                   : std::nullopt;
    };
    std::vector<LoadedCallable> out;
    for (mlir::Operation &op : *source.getBody())
      if (auto fn = mlir::dyn_cast<classical::CallableOp>(op))
        out.emplace_back(
            fn.getSymName().str(), static_cast<int64_t>(fn.getDispatchKey()),
            static_cast<int64_t>(fn.getDevice()), strings(fn.getArgs()),
            strings(fn.getResults()),
            std::array<double, 3>{fn.getLatencyMinNs().convertToDouble(),
                                  fn.getLatencyNominalNs().convertToDouble(),
                                  fn.getLatencyMaxNs().convertToDouble()},
            fn.getMode().str(), fn.getSubmit().str(), number(fn.getTimeoutNs()),
            number(fn.getDeadlineNs()), number(fn.getReactionDeadlineNs()));
    return out;
  }

  /// `source` (a module read() gave, which this takes and changes) loaded
  /// as `entry`: see loader::function().
  mlir::OwningOpRef<mlir::ModuleOp>
  load_function(mlir::OwningOpRef<mlir::ModuleOp> source,
                const std::string &entry, double clock_ghz, int64_t qudits,
                const std::map<std::string, std::array<double, 3>> &latencies,
                const std::map<std::string, int64_t> &keys,
                const std::map<int64_t, int64_t> &devices,
                const std::string &schedule, const GivenValues &given,
                bool copies = false) {
    auto controlSystem = pulse::controlSystemAt(ctx_, clock_ghz);
    if (!controlSystem)
      throw std::invalid_argument("load: clock_ghz " +
                                  std::to_string(clock_ghz) +
                                  " has no exact period in femtoseconds");
    // A module that states its clock must state the quantum system's: its
    // times are counted in that clock's cycles.
    if (pulse::ControlSystemAttr stated = pulse::controlSystemOf(*source))
      if (stated.getClockPeriodFsNumerator() !=
              controlSystem.getClockPeriodFsNumerator() ||
          stated.getClockPeriodFsDenominator() !=
              controlSystem.getClockPeriodFsDenominator())
        throw std::invalid_argument(
            "load: the module counts time in cycles of a " +
            std::to_string(stated.clockGHz()) +
            " GHz clock, and the quantum system's clock is " +
            std::to_string(clock_ghz) + " GHz");
    // The entry is a function of the module's own symbol table, where the
    // functions it calls are found too.
    mlir::Operation *named = mlir::SymbolTable::lookupSymbolIn(
        source->getOperation(), llvm::StringRef(entry));
    if (!named)
      throw std::invalid_argument("load: the module has no function named " +
                                  entry);
    auto found = mlir::dyn_cast<mlir::func::FuncOp>(named);
    if (!found)
      throw std::invalid_argument("load: " + entry + " is not a function");
    if (found.isDeclaration())
      throw std::invalid_argument("load: " + entry + " is only declared");
    // The entry takes its values, each an f64 or an i64, and one qudit per
    // qudit it plays on.
    llvm::SmallVector<unsigned> valued;
    int64_t taken = 0;
    for (auto [index, type] : llvm::enumerate(found.getArgumentTypes())) {
      if (mlir::isa<pulse::QuditType>(type))
        ++taken;
      else if (type.isF64() || type.isSignlessInteger(64) ||
               mlir::isa<pulse::WaveformType>(type))
        valued.push_back(static_cast<unsigned>(index));
      else
        refuseArgument(entry, type);
    }
    if (taken != qudits) {
      if (taken == 0 && !found.getOps<pulse::QuditAllocOp>().empty())
        throw std::invalid_argument(
            "load: " + entry +
            " takes no qudits: it allocates its own (pulse.qudit_alloc), as "
            "the module of one call does; load program.generic.mlir(), whose "
            "function takes them as arguments");
      const std::string takenNoun = taken == 1 ? " qudit" : " qudits";
      const std::string givenVerb = qudits == 1 ? " was given" : " were given";
      throw std::invalid_argument("load: " + entry + " takes " +
                                  std::to_string(taken) + takenNoun + ", and " +
                                  std::to_string(qudits) + givenVerb);
    }
    std::vector<std::string> names;
    if (!valued.empty() || !given.empty())
      names = valueNames(*source, found, entry, valued, given);
    if (!llvm::hasSingleElement(found.getBody()))
      throw std::invalid_argument("load: " + entry +
                                  " has more than one block");
    // A value chosen at run time by a measurement is lowered with the
    // program it was compiled in; a loaded function has none of that.
    if (found->hasAttr("pulse.selected_values"))
      throw std::invalid_argument(
          "load: " + entry +
          " selects values at run time (pulse.selected_values), which a "
          "loaded function cannot do yet");
    // The values that set a length are put in first, so that what is
    // checked and scheduled below counts with them: a loop's bounds among
    // them. The others stay arguments, named in the loaded module.
    mlir::ArrayAttr keptNames;
    bool putIn = false;
    if (!valued.empty())
      keptNames = bindValues(*source, found, valued, names, given, putIn);
    if (putIn)
      refuseRunTimeLengths(found, entry);
    refuseUnsupported(found, /*called=*/false);
    // With a policy to schedule it by, the function is one that is not
    // scheduled, and its caller schedules what this returns.
    pulse::ScheduleState state = pulse::scheduleStateOf(found);
    if (!schedule.empty() && state != pulse::ScheduleState::Unscheduled)
      throw std::invalid_argument(
          "load: " + entry + " is scheduled already and schedule=\"" +
          schedule +
          "\" was given; drop schedule=, or give a function that is not "
          "scheduled");
    // A schedule as written is in scheduled time: the caller applies the
    // control system's line delays to it (applyLineDelays below).
    if (schedule.empty() && state == pulse::ScheduleState::Placed)
      throw std::invalid_argument(
          "load: " + entry +
          " is placed (pulse.schedule_state<placed>: its lines' delays are "
          "applied); load takes a function scheduled before its lines' "
          "delays (timed) and applies the control system's own");
    if (schedule.empty() && state != pulse::ScheduleState::Timed)
      throw std::invalid_argument(
          "load: " + entry +
          " is not scheduled; give schedule= (\"asap\", \"alap\", \"rcp\" or "
          "\"alap_rcp\") to schedule it, or a function whose operations all "
          "have their start and duration");
    auto loc = builder_.getUnknownLoc();
    mlir::OwningOpRef<mlir::ModuleOp> module(
        mlir::ModuleOp::create(loc, mlir::StringRef(entry)));
    module->getOperation()->setAttr(pulse::kControlSystemAttr, controlSystem);
    // A module that holds a coupling line says so, as its ops verify only
    // there.
    if ((*source)->hasAttr(pulse::kCouplingLinesAttr))
      module->getOperation()->setAttr(pulse::kCouplingLinesAttr,
                                      builder_.getUnitAttr());
    // The classical functions the program calls are stated by the module,
    // beside its functions; the links they travel on are the control
    // system's, written by the caller.
    for (mlir::Operation &op : *source->getBody())
      if (auto stated = mlir::dyn_cast<classical::CallableOp>(op)) {
        if (stated.getSymName() == "main")
          throw std::invalid_argument(
              "load: the module declares a classical function named main, "
              "the name the loaded function takes");
        mlir::Operation *callable = op.clone();
        // A latency given for the function replaces the one the module
        // states: (min, nominal, max) in ns.
        auto given = latencies.find(stated.getSymName().str());
        if (given != latencies.end()) {
          callable->setAttr("latency_min_ns",
                            builder_.getF64FloatAttr(given->second[0]));
          callable->setAttr("latency_nominal_ns",
                            builder_.getF64FloatAttr(given->second[1]));
          callable->setAttr("latency_max_ns",
                            builder_.getF64FloatAttr(given->second[2]));
        }
        // The control system's key for the function, and its id for the
        // link the function travels on, replace the module's.
        auto key = keys.find(stated.getSymName().str());
        if (key != keys.end() &&
            key->second != static_cast<int64_t>(stated.getDispatchKey())) {
          callable->setAttr("dispatch_key",
                            builder_.getI64IntegerAttr(key->second));
          callable->setAttr("dispatch_key_override", builder_.getUnitAttr());
        }
        auto device = devices.find(static_cast<int64_t>(stated.getDevice()));
        if (device != devices.end())
          callable->setAttr("device",
                            builder_.getI64IntegerAttr(device->second));
        module->push_back(callable);
      }
    auto main = mlir::cast<mlir::func::FuncOp>(found->clone());
    module->push_back(main);
    // Only a call the loader writes out names the call a pulse came from
    // (pulse::expandCallsMarked): a pulse.from_call the module writes is
    // not read.
    if ((*source)->hasAttr(pulse::kCouplingLinesAttr)) [[unlikely]] {
      mlir::StringAttr fromCall;
      main.walk([&](pulse::DriveBasebandOp baseband) {
        if (!fromCall)
          fromCall =
              mlir::StringAttr::get(main.getContext(), pulse::kFromCallAttr);
        baseband->removeAttr(fromCall);
      });
    }
    // What the calls wrote starts a call's start later, each level adding
    // its own: it is held to the range again.
    bool keepsCalls = false, wrote = false, written = false;
    if (!schedule.empty())
      keepsCalls = keepCalled(*source, *module, main, entry);
    else if (putIn && holdsCall(main)) [[unlikely]]
      // As written, with values put in: the calls are kept until each runs
      // its function timed for the numbers it passes (below).
      written = keepCalled(*source, *module, main, entry);
    else
      wrote = writeCalls(*source, *module, main, entry);
    // A value a call passes on reaches the lengths of the operations it
    // wrote: they are folded too, and the marks of the values go.
    if (putIn)
      putInLengths(main, entry, wrote, keepsCalls || written);
    // A call that gives a function it runs another length than the one the
    // function is timed at runs its copy timed for that length.
    if (keepsCalls || written)
      retimeCalled(*module, main, copies);
    if (written) {
      // Each call keeps the start it states and lasts what it runs, then is
      // written out as a call the passes placed is.
      stateCallLengths(*module, main, entry);
      restoreArguments(*module);
      wrote = writeCalls(*module, *module, main, entry);
      if (putIn)
        putInLengths(main, entry, wrote, /*kept=*/false);
    }
    if (wrote)
      refuseUnsupported(main, /*called=*/false, /*written=*/true);
    // One walk finds the links the function gets and what its lines, tones,
    // links and qudits go through. An operation of the Pulse dialect makes
    // one or continues the ones it takes, each result the operand in its
    // place; a branch or a loop that gives some is checked once the
    // function is known to be valid; nothing else makes one.
    llvm::SmallVector<mlir::Operation *> joins;
    mlir::Dialect *own = &controlSystem.getDialect();
    mlir::StringAttr deviceName;
    main.walk([&](mlir::Operation *op) {
      mlir::Dialect *dialect = op->getDialect();
      if (dialect == own)
        return;
      if (mlir::isa<mlir::scf::IfOp, mlir::scf::ForOp>(op)) {
        if (op->getNumResults())
          joins.push_back(op);
        return;
      }
      // Of the rest, only one that gives a line, tone, link or qudit is
      // looked at further: a classical operation may, and classical.get_link
      // names the link it gets.
      if (llvm::none_of(op->getResultTypes(), isHandle))
        return;
      if (!dialect || dialect->getNamespace() != "classical") {
        // An expectation passes its lines on, as an op of the Pulse dialect.
        if (mlir::isa<simulation::ExpectationOp>(op))
          return;
        refuseMade(op, entry);
      }
      if (op->getName().getStringRef() != "classical.get_link")
        return;
      if (auto stated = op->getAttrOfType<mlir::IntegerAttr>("device")) {
        auto device = devices.find(stated.getInt());
        if (device == devices.end())
          throw std::invalid_argument(
              "load: " + entry + " gets link " +
              std::to_string(stated.getInt()) +
              ", which none of the module's classical functions travels on");
        if (!deviceName)
          deviceName = builder_.getStringAttr("device");
        op->setAttr(deviceName, builder_.getI64IntegerAttr(device->second));
      }
    });
    mlir::NamedAttrList kept;
    for (mlir::NamedAttribute attribute : main->getAttrs()) {
      llvm::StringRef name = attribute.getName().getValue();
      if (name == "function_type" || name == pulse::kScheduleStateAttr)
        kept.append(attribute);
    }
    // Its calls are written out once they are placed (loader::writeCalls).
    if (keepsCalls)
      kept.append(kLoadedEntryAttr, builder_.getStringAttr(entry));
    main->setAttrs(kept);
    main.setSymName("main");
    main.setPublic();
    // Attributes of other compilers on the operations are not the program's:
    // only an operation's own attributes, the Pulse dialect's, the mark of
    // a wait whose length is an answer, on such a wait, and the two phases
    // of a drive are kept. What the classical check writes on a call it
    // writes again, and answers bound to a call (`classical.answers`, which
    // a simulation writes on its own copy) are not a module's to state: a
    // loaded program takes every answer while it runs.
    Marked marked{main, entry, std::nullopt};
    // The marks compile gives the tone of a coupling line and the changes
    // that tone follows are given again from the quantum system once the
    // function is bound (loader::placeCouplingLines): the module's are not
    // read.
    const bool coupled = (*source)->hasAttr(pulse::kCouplingLinesAttr);
    main.walk([&](mlir::Operation *op) {
      if (op == main.getOperation())
        return;
      // An operation's own attributes are all kept: only those beside
      // them are read (an operation that keeps its own in its properties
      // would build the whole list each time), and set again only when one
      // is dropped. One without them has none to drop.
      mlir::DictionaryAttr stated = op->getDiscardableAttrDictionary();
      if (stated.empty())
        return;
      llvm::ArrayRef<mlir::StringAttr> own = op->getName().getAttributeNames();
      mlir::NamedAttrList attributes;
      bool dropped = false;
      for (mlir::NamedAttribute attribute : stated)
        if ((attribute.getName().getValue().starts_with("pulse.") &&
             !(coupled && isToneMark(attribute.getName().getValue()))) ||
            (attribute.getName().getValue() == "classical.variable" &&
             isRunTimeWait(op, marked)) ||
            llvm::is_contained(own, attribute.getName()) ||
            isDrivePhase(op, attribute) ||
            // A statement's qudits and line offsets are the program's.
            (attribute.getName().getValue().starts_with("simulation.") &&
             mlir::isa<simulation::ExpectationOp>(op)))
          attributes.append(attribute);
        else
          dropped = true;
      if (dropped)
        op->setDiscardableAttrs(attributes.getDictionary(op->getContext()));
    });
    // Attributes on the arguments and results are another compiler's too.
    main.removeArgAttrsAttr();
    main.removeResAttrsAttr();
    int64_t slot = 0;
    for (unsigned i = 0; i < main.getNumArguments(); ++i)
      if (mlir::isa<pulse::QuditType>(main.getArgument(i).getType()))
        main.setArgAttr(i, "pulse.slot", builder_.getI64IntegerAttr(slot++));
    main.walk([&](mlir::func::ReturnOp ret) {
      if (ret->getParentOp() == main.getOperation())
        ret->setOperands({});
    });
    if (keptNames)
      module->getOperation()->setAttr("pulse.param_names", keptNames);
    main.setType(mlir::FunctionType::get(ctx_, main.getArgumentTypes(), {}));
    // What was written here from another compiler's module is checked as IR
    // before anything reads it; the verifier's reasons go with the refusal.
    {
      DiagnosticCollector diagnostics(ctx_);
      if (mlir::failed(mlir::verify(*module)))
        diagnostics.fail("load: " + entry +
                         " is not valid as a loaded function");
    }
    if (!joins.empty())
      refuseSwitched(joins, entry);
    return module;
  }

private:
  /// Whether `name` is a mark compile gives the tone of a coupling line, or a
  /// change that tone follows.
  static bool isToneMark(llvm::StringRef name) {
    return name == pulse::kCouplingToneAttr || name == pulse::kFollowedAttr ||
           name == pulse::kUnplacedAttr;
  }
  /// Whether a value of `type` stands for a physical line, tone or link, or
  /// for the qudit a line is acquired from.
  static bool isHandle(mlir::Type type) {
    return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                     pulse::ToneType, pulse::QuditType, classical::LinkType,
                     pulse::CouplingLineType>(type);
  }
  static const char *handleName(mlir::Type type) {
    if (mlir::isa<pulse::DriveLineType>(type))
      return "drive line";
    if (mlir::isa<pulse::CouplingLineType>(type))
      return "coupling line";
    if (mlir::isa<pulse::ReadoutLineType>(type))
      return "readout line";
    if (mlir::isa<pulse::QuditType>(type))
      return "qudit";
    return mlir::isa<pulse::ToneType>(type) ? "tone" : "link";
  }
  /// Refuses an argument of the entry that is neither a value nor a qudit.
  [[noreturn, gnu::cold, gnu::noinline]] static void
  refuseArgument(const std::string &entry, mlir::Type type) {
    std::string written;
    llvm::raw_string_ostream os(written);
    os << type;
    throw std::invalid_argument(
        "load: " + entry + " takes an argument of type '" + written +
        "'; a loaded function takes its values, each an f64 or an i64 that "
        "the module names in pulse.param_names, and one !pulse.qudit per "
        "qudit it plays on");
  }
  /// `names` as 'a', 'b' and 'c'.
  static std::string quoted(llvm::ArrayRef<std::string> names) {
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
      if (i)
        out += i + 1 == names.size() ? " and " : ", ";
      out += "'" + names[i] + "'";
    }
    return out;
  }
  /// The names of the entry's value arguments (the arguments `valued`, by
  /// index), which the module lists in pulse.param_names in argument order,
  /// checked against the values `given`: each name listed once, a value given
  /// for each, an int for an i64, and none given that the entry does not
  /// take.
  [[gnu::cold, gnu::noinline]] static std::vector<std::string>
  valueNames(mlir::ModuleOp source, mlir::func::FuncOp function,
             const std::string &entry, llvm::ArrayRef<unsigned> valued,
             const GivenValues &given) {
    std::vector<std::string> names;
    if (!valued.empty()) {
      mlir::Attribute stated = source->getAttr("pulse.param_names");
      auto listed = mlir::dyn_cast_or_null<mlir::ArrayAttr>(stated);
      std::string count = std::to_string(valued.size()) + " value argument" +
                          (valued.size() == 1 ? "" : "s");
      if (!stated)
        throw std::invalid_argument(
            "load: " + entry + " takes " + count +
            " (f64 or i64), and the module names none; list their names in "
            "the module's pulse.param_names, in argument order");
      if (!listed || !llvm::all_of(listed, [](mlir::Attribute name) {
            return mlir::isa<mlir::StringAttr>(name);
          }))
        throw std::invalid_argument(
            "load: the module's pulse.param_names is not a list of strings");
      if (listed.size() != valued.size())
        throw std::invalid_argument(
            "load: " + entry + " takes " + count +
            " (f64 or i64), and the module's pulse.param_names names " +
            std::to_string(listed.size()) +
            "; it names each value argument once, in argument order");
      for (mlir::Attribute stated : listed) {
        std::string name =
            mlir::cast<mlir::StringAttr>(stated).getValue().str();
        if (name.empty())
          throw std::invalid_argument(
              "load: the module's pulse.param_names holds an empty name");
        if (llvm::is_contained(names, name))
          throw std::invalid_argument("load: the module's pulse.param_names "
                                      "names '" +
                                      name + "' twice");
        names.push_back(std::move(name));
      }
    }
    std::vector<std::string> extra, missing;
    for (const auto &[name, value] : given)
      if (!llvm::is_contained(names, name))
        extra.push_back(name);
    if (!extra.empty())
      throw std::invalid_argument(
          "load: values= gives " + quoted(extra) + ", which " + entry +
          " does not take; " +
          (names.empty() ? "it takes no values" : "it takes " + quoted(names)));
    for (auto [name, index] : llvm::zip(names, valued)) {
      auto value = given.find(name);
      if (value == given.end())
        missing.push_back(name);
      else if (function.getArgumentTypes()[index].isSignlessInteger(64) &&
               !value->second.integer)
        throw std::invalid_argument("load: the value '" + name + "' of " +
                                    entry +
                                    " is an i64, and values= gives it a "
                                    "float; give it as an int");
      else if (mlir::isa<pulse::WaveformType>(
                   function.getArgumentTypes()[index]) != value->second.listed)
        throw std::invalid_argument(
            "load: the value '" + name + "' of " + entry +
            (value->second.listed
                 ? " is a number, and values= gives it a list"
                 : " is a waveform, and values= gives it a number; give its "
                   "samples, one per cycle, as a list"));
    }
    if (!missing.empty())
      throw std::invalid_argument(
          "load: " + entry + " takes the value" +
          (missing.size() == 1 ? " " : "s ") + quoted(missing) +
          " (pulse.param_names), and values= gives none of " +
          (missing.size() == 1 ? "that name" : "those names") +
          "; give each as values={name: number}");
    return names;
  }
  /// Whether `value` reaches a length: the length of a wait or of a
  /// waveform, through the numbers computed from it and the arguments of
  /// the functions its calls run in `module`. With `widthOnly`, only the
  /// length of a waveform counts: not a wait's, nor a loop's trips.
  static bool setsLength(mlir::Value value, mlir::ModuleOp module,
                         bool widthOnly = false) {
    // A waveform's numbers after the first that set no length: as
    // PulseModule::parameter_roles reads them.
    static const llvm::StringMap<llvm::SmallVector<unsigned, 2>> amplitudes = {
        {"pulse.square", {1, 2}},       {"pulse.gaussian", {1}},
        {"pulse.gaussian_square", {1}}, {"pulse.drag", {1}},
        {"pulse.cosine", {1}},          {"pulse.tanh_ramp", {1}},
        {"pulse.scale", {0}},
    };
    llvm::SmallVector<mlir::Value, 8> open{value};
    llvm::DenseSet<mlir::Value> seen;
    while (!open.empty()) {
      mlir::Value next = open.pop_back_val();
      if (!seen.insert(next).second)
        continue;
      for (mlir::OpOperand &use : next.getUses()) {
        mlir::Operation *user = use.getOwner();
        llvm::StringRef name = user->getName().getStringRef();
        if (mlir::isa<pulse::WaitOp>(user) ||
            name == "pulse.duration_from_int") {
          if (!widthOnly)
            return true;
          continue;
        }
        if (user->getNumResults() == 1 &&
            mlir::isa<pulse::WaveformType>(user->getResult(0).getType())) {
          // Its place among the operands that are numbers.
          unsigned index = 0;
          for (unsigned i = 0; i < use.getOperandNumber(); ++i)
            index +=
                !mlir::isa<pulse::WaveformType>(user->getOperand(i).getType());
          auto found = amplitudes.find(name);
          if (found != amplitudes.end() &&
              llvm::is_contained(found->second, index))
            continue;
          if (index == 0)
            return true;
          continue;
        }
        if (auto call = mlir::dyn_cast<pulse::CallOp>(user)) {
          auto callee = module.lookupSymbol<mlir::func::FuncOp>(
              call.getCalleeAttr().getAttr());
          if (callee && !callee.isDeclaration() &&
              use.getOperandNumber() < callee.getNumArguments())
            open.push_back(callee.getArgument(use.getOperandNumber()));
          continue;
        }
        // Across regions: a loop's bounds and step set its trips, and so
        // the schedule's length; a number it carries goes on as its
        // iteration argument and its result.
        unsigned number = use.getOperandNumber();
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
          unsigned control = loop.getNumControlOperands();
          if (number < control) {
            if (!widthOnly)
              return true;
            continue;
          }
          open.push_back(loop.getRegionIterArgs()[number - control]);
          open.push_back(loop.getResult(number - control));
          continue;
        }
        // What a region yields is its operation's result, and for a loop
        // the next trip's iteration argument too.
        if (user->hasTrait<mlir::OpTrait::IsTerminator>()) {
          mlir::Operation *parent = user->getParentOp();
          if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent))
            open.push_back(loop.getRegionIterArgs()[number]);
          if (number < parent->getNumResults())
            open.push_back(parent->getResult(number));
          continue;
        }
        // A schedule block's operand is its block's argument.
        if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(user)) {
          mlir::Block &body = block->getRegion(0).front();
          if (number < body.getNumArguments())
            open.push_back(body.getArgument(number));
          continue;
        }
        if (user->getNumRegions() == 0 &&
            llvm::all_of(user->getResultTypes(), [](mlir::Type type) {
              return type.isIntOrIndexOrFloat();
            }))
          for (mlir::Value result : user->getResults())
            open.push_back(result);
      }
    }
    return false;
  }
  /// Puts in `main` the values `given` of its value arguments (`valued`,
  /// named `names`) that set a length, as constants: an i64, or an f64 that
  /// reaches the length of a wait or of a waveform, or a loop's trips. A
  /// length is the schedule's. The other values stay arguments of `main`;
  /// their names, in argument order, are returned (none when all are put
  /// in), for the loaded module's pulse.param_names.
  [[gnu::cold, gnu::noinline]] mlir::ArrayAttr
  bindValues(mlir::ModuleOp module, mlir::func::FuncOp main,
             llvm::ArrayRef<unsigned> valued, llvm::ArrayRef<std::string> names,
             const GivenValues &given, bool &putIn) {
    mlir::Block &body = main.getBody().front();
    mlir::OpBuilder builder(ctx_);
    builder.setInsertionPointToStart(&body);
    llvm::BitVector fixed(main.getNumArguments());
    llvm::SmallVector<mlir::Attribute> kept;
    for (auto [index, name] : llvm::zip(valued, names)) {
      mlir::BlockArgument argument = body.getArgument(index);
      const GivenValue &value = given.at(name);
      bool whole = argument.getType().isSignlessInteger(64);
      // A waveform value stays an argument: with_values() puts its samples
      // in, as it puts in a number.
      if (mlir::isa<pulse::WaveformType>(argument.getType()) ||
          (!whole && !setsLength(argument, module))) {
        kept.push_back(builder.getStringAttr(name));
        continue;
      }
      // A length is a whole number of cycles up to 2**53, as a kernel's
      // call takes it: a wait's from 0, as load took it before, and a
      // waveform's width from 1. An f64 sets a wait; an i64 may set either,
      // or a loop's trips, and is looked up only when out of a width's
      // range.
      constexpr double kMaxCycles = 9007199254740992.0; // 2**53
      const double number =
          whole ? static_cast<double>(value.whole) : value.number;
      const bool width = whole && (number < 1 || number > kMaxCycles) &&
                         setsLength(argument, module, /*widthOnly=*/true);
      if ((!whole && !(std::isfinite(number) && std::trunc(number) == number &&
                       number >= 0 && number <= kMaxCycles)) ||
          width) [[unlikely]] {
        llvm::SmallString<24> text;
        if (whole)
          text = std::to_string(value.whole);
        else
          llvm::APFloat(number).toString(text);
        throw std::invalid_argument("load: the value " + name +
                                    " sets a length, a whole number of "
                                    "cycles from " +
                                    (width ? "1" : "0") + " to 2**53, got " +
                                    std::string(text.str()));
      }
      mlir::Value constant =
          whole ? mlir::Value(mlir::arith::ConstantIntOp::create(
                      builder, main.getLoc(), value.whole, 64))
                : mlir::Value(mlir::arith::ConstantFloatOp::create(
                      builder, main.getLoc(), builder.getF64Type(),
                      llvm::APFloat(value.number)));
      constant.getDefiningOp()->setAttr(kValueOfAttr,
                                        builder.getStringAttr(name));
      argument.replaceAllUsesWith(constant);
      fixed.set(index);
    }
    (void)main.eraseArguments(fixed);
    putIn = fixed.any();
    if (putIn)
      foldLengths(main);
    return kept.empty() ? mlir::ArrayAttr() : builder.getArrayAttr(kept);
  }

public:
  /// Once the calls of `main` are written out (`wrote`), folds the lengths
  /// the values put in reach through them, refuses one that is still not a
  /// constant, and takes the marks of the values away. While its calls are
  /// kept for the schedule passes (`kept`), the marks stay until writeCalls
  /// writes them out.
  [[gnu::cold, gnu::noinline]] static void
  putInLengths(mlir::func::FuncOp main, const std::string &entry, bool wrote,
               bool kept) {
    if (wrote)
      foldLengths(main);
    refuseRunTimeLengths(main, entry);
    if (!kept) {
      auto valueOf = mlir::StringAttr::get(main.getContext(), kValueOfAttr);
      main.walk([&](mlir::Operation *op) { op->removeAttr(valueOf); });
    }
  }

  /// The calls of `main`, and of the functions they run, kept beside it to
  /// be placed by the schedule passes: a function a call runs is timed at
  /// the lengths it is written with, its own number for each length it
  /// takes as an argument (as a gate's definition is). A call that passes
  /// constants (values put in, or numbers written) to arguments that set a
  /// length runs a copy of the function with those numbers in where a
  /// number gives an operation another length than written, re-timed: each
  /// operation starts as much later (or earlier) as the latest end of what
  /// it takes moved, a sync joins its lines at the latest of their ends,
  /// and the copy records its new length. With `always`, it runs such a copy
  /// at the written lengths too, for passes that schedule the function again
  /// (under resource limits, on a coarser grid), which read its lengths from
  /// the numbers in it; without, the function runs as written there. One
  /// copy is made per function and numbers, named after the function and a
  /// digest of the numbers (`@f.<digest>`); a function of that name that is
  /// another function is refused. A function a number re-times that holds a
  /// branch is refused. Once the calls are placed, the numbers go back to
  /// being the copy's arguments (restoreArguments), so a call written out
  /// reads what it passes, as the function as written would.
  /// setsLength, for a kernel's call of a definition (loader::setsLength).
  static bool setsLengthOf(mlir::Value value, mlir::ModuleOp module,
                           bool widthOnly) {
    return setsLength(value, module, widthOnly);
  }

  [[gnu::cold, gnu::noinline]] static void
  retimeCalled(mlir::ModuleOp module, mlir::func::FuncOp main, bool always) {
    Copies copies;
    copies.always = always;
    // A module none of whose functions takes a number that sets a length
    // has nothing to copy: its calls are not walked.
    bool lengths = false;
    for (auto function : module.getOps<mlir::func::FuncOp>())
      if (function != main && !function.isDeclaration())
        lengths |= !lengthsOf(function, module, copies).empty();
    if (!lengths)
      return;
    mlir::SymbolTable symbols(module);
    llvm::SmallVector<mlir::func::FuncOp> open{main};
    llvm::DenseSet<mlir::Operation *> seen{main};
    while (!open.empty()) {
      mlir::func::FuncOp caller = open.pop_back_val();
      llvm::SmallVector<pulse::CallOp> calls;
      caller.walk([&](pulse::CallOp call) { calls.push_back(call); });
      for (pulse::CallOp call : calls) {
        // The commonest case first: the same reference and the same values
        // for its lengths as the call before.
        mlir::FlatSymbolRefAttr ref = call.getCalleeAttr();
        if (ref == copies.lastRef && sameGiven(call, copies)) {
          if (copies.lastRuns.getOperation() != copies.lastCallee)
            call.setCalleeAttr(copies.names[copies.lastRuns]);
          continue;
        }
        auto callee = symbols.lookup<mlir::func::FuncOp>(ref.getAttr());
        if (!callee || callee.isDeclaration())
          continue;
        mlir::func::FuncOp runs =
            retimedFor(call, callee, module, symbols, copies);
        if (runs != callee) {
          // One reference per copy: made once, not once per call.
          mlir::FlatSymbolRefAttr &named = copies.names[runs];
          if (!named)
            named = mlir::FlatSymbolRefAttr::get(call.getContext(),
                                                 runs.getSymName());
          call.setCalleeAttr(named);
        }
        copies.lastRef = ref;
        if (seen.insert(runs).second)
          open.push_back(runs);
      }
    }
    if (copies.made.empty())
      return;
    // A function that only copies of it are run for is not kept: the
    // passes schedule every function beside main.
    for (auto function :
         llvm::make_early_inc_range(module.getOps<mlir::func::FuncOp>()))
      if (!seen.contains(function))
        symbols.erase(function);
  }

  /// Whether `function` holds a pulse.call.
  static bool holdsCall(mlir::func::FuncOp function) {
    return function
        .walk([](pulse::CallOp) { return mlir::WalkResult::interrupt(); })
        .wasInterrupted();
  }

  /// For a function loaded as written whose calls run the functions
  /// retimeCalled chose: a call that states its start alone lasts the
  /// length of the function it runs; a call that runs a copy timed for the
  /// numbers it passes and states its length states the copy's, else it is
  /// refused naming both. A call that runs its function as written keeps
  /// the length it states.
  /// The name of the definition a callee or its copy is named after: its
  /// name without the digests (`.` and 8 hex digits) its making added.
  static std::string shownName(llvm::StringRef name) {
    while (name.size() > 9 && name[name.size() - 9] == '.' &&
           llvm::all_of(name.take_back(8), llvm::isHexDigit))
      name = name.drop_back(9);
    return name.str();
  }

  [[gnu::cold, gnu::noinline]] static void
  stateCallLengths(mlir::ModuleOp module, mlir::func::FuncOp main,
                   const std::string &entry) {
    mlir::SymbolTable symbols(module);
    main.walk([&](pulse::CallOp call) {
      auto runs =
          symbols.lookup<mlir::func::FuncOp>(call.getCalleeAttr().getAttr());
      if (!runs || !call.getStartCycles())
        return;
      auto length =
          runs->getAttrOfType<mlir::IntegerAttr>(pulse::kLengthCyclesAttr);
      if (!length)
        return;
      std::optional<int64_t> stated = call.getDurationCycles();
      if (!stated) {
        call.setDurationCycles(length.getInt());
        return;
      }
      // A copy for the numbers is named after the function it was made of
      // and a digest; the function as written keeps its own name.
      bool copied =
          runs->hasAttr(kArgumentOfAttr) ||
          llvm::any_of(runs.getBody().front(), [](mlir::Operation &op) {
            return op.hasAttr(kArgumentOfAttr);
          });
      if (!copied && *stated < length.getInt())
        throw std::invalid_argument(
            "load: " + entry + " calls " + shownName(call.getCallee()) +
            " for " + std::to_string(*stated) + " cycles, and it is " +
            std::to_string(length.getInt()) + " cycles long");
      if (copied && *stated != length.getInt())
        throw std::invalid_argument(
            "load: " + entry + " calls " + shownName(call.getCallee()) +
            ", which lasts " + std::to_string(length.getInt()) +
            " cycles with the numbers the call passes, and the call states " +
            "duration_cycles = " + std::to_string(*stated) +
            "; state its start alone, or the length it lasts");
    });
    // Each call keeps the start it states: what follows a call on one of
    // its lines starts no earlier than the call now ends.
    std::string named = entry;
    main.walk([&](mlir::Operation *op) {
      std::optional<int64_t> start;
      if (auto call = mlir::dyn_cast<pulse::CallOp>(op))
        start = call.getStartCycles();
      else
        start = pulse::calls::startCycles(op);
      if (!start || !pulse::calls::periodCycles(op).empty())
        return;
      for (mlir::Value operand : op->getOperands()) {
        auto before = operand.getDefiningOp<pulse::CallOp>();
        if (!before || before->getBlock() != op->getBlock() ||
            !before.getStartCycles() || !before.getDurationCycles() ||
            !before.getPeriodCycles().empty())
          continue;
        int64_t end = *before.getStartCycles() + *before.getDurationCycles();
        if (*start >= end)
          continue;
        // The values the call passes that time what it runs.
        std::string values;
        for (mlir::Value argument : before.getArgs()) {
          mlir::Operation *made = argument.getDefiningOp();
          auto mark = made ? made->getAttrOfType<mlir::StringAttr>(kValueOfAttr)
                           : mlir::StringAttr();
          if (!mark)
            continue;
          std::string number;
          llvm::raw_string_ostream os(number);
          if (auto value = made->getAttrOfType<mlir::IntegerAttr>("value"))
            os << value.getInt();
          else if (auto real = made->getAttrOfType<mlir::FloatAttr>("value"))
            os << real.getValueAsDouble();
          values += (values.empty() ? " with " : ", ") + mark.getValue().str() +
                    " = " + number;
        }
        std::string what =
            mlir::isa<pulse::CallOp>(op)
                ? "the call of " +
                      shownName(mlir::cast<pulse::CallOp>(op).getCallee())
                : "a '" + op->getName().getStringRef().str() + "'";
        throw std::invalid_argument(
            "load: " + named + " calls " + shownName(before.getCallee()) +
            " at cycle " + std::to_string(*before.getStartCycles()) +
            ", which lasts " + std::to_string(*before.getDurationCycles()) +
            " cycles" + values + ", until cycle " + std::to_string(end) +
            ", and " + what + " that follows it on one of its lines starts " +
            "at cycle " + std::to_string(*start) +
            ": a call loaded as written keeps the start it states (load with "
            "schedule= to place it again)");
      }
    });
  }

  /// Once the calls are placed: each number retimeCalled put into a copy
  /// (and into the copies the passes made of it) is the copy's argument
  /// again. Whether any was.
  static bool restoreArguments(mlir::ModuleOp module) {
    bool any = false;
    for (auto function : module.getOps<mlir::func::FuncOp>()) {
      if (function.isDeclaration() || function.getSymName() == "main")
        continue;
      mlir::Block &body = function.getBody().front();
      for (mlir::Operation &op : llvm::make_early_inc_range(body)) {
        auto index = op.getAttrOfType<mlir::IntegerAttr>(kArgumentOfAttr);
        if (!index)
          continue;
        op.getResult(0).replaceAllUsesWith(
            function.getArgument(static_cast<unsigned>(index.getInt())));
        op.erase();
        any = true;
      }
    }
    return any;
  }

private:
  /// What retimeCalled keeps while it walks the calls: the copy made for
  /// each function and numbers, and whether each argument of a function
  /// sets a length.
  struct Copies {
    /// The copy for each function and numbers: (function, then each
    /// argument's index and number), as opaque pointers.
    std::map<llvm::SmallVector<const void *, 4>, mlir::func::FuncOp> made;
    /// By function, its number arguments that set a length in it.
    llvm::DenseMap<mlir::Operation *, llvm::SmallVector<unsigned, 2>> lengths;
    /// The last call's function and the values it passed to those
    /// arguments, and what it runs: calls that pass the same values run the
    /// same function.
    mlir::Operation *lastCallee = nullptr;
    mlir::FlatSymbolRefAttr lastRef;
    llvm::SmallVector<unsigned, 2> lastLengths;
    llvm::SmallVector<mlir::Value, 2> lastGiven;
    mlir::func::FuncOp lastRuns;
    /// Whether a call that gives a function the lengths it is written with
    /// runs a copy too: only where the passes schedule the function again.
    bool always = false;
    /// The reference each copy is called by.
    llvm::DenseMap<mlir::Operation *, mlir::FlatSymbolRefAttr> names;
  };
  /// `function` as printed under the name `callee`, for its digest and to
  /// compare two copies (as pulse::makeCallee prints a callee).
  static std::string printedAsCallee(mlir::func::FuncOp function) {
    std::string name = function.getSymName().str();
    function.setSymName("callee");
    // The function a copy was made of is not part of what it runs.
    mlir::Attribute from = function->removeAttr(pulse::kMadeFromAttr);
    std::string text;
    llvm::raw_string_ostream os(text);
    function->print(os, mlir::OpPrintingFlags().useLocalScope());
    function.setSymName(name);
    if (from)
      function->setAttr(pulse::kMadeFromAttr, from);
    return text;
  }
  /// The function `call` runs of `callee`: `callee` itself where the call
  /// passes no constant that sets a length in it, else the copy of it for
  /// those numbers (retimeCalled), made once.
  static mlir::func::FuncOp retimedFor(pulse::CallOp call,
                                       mlir::func::FuncOp callee,
                                       mlir::ModuleOp module,
                                       mlir::SymbolTable &symbols,
                                       Copies &copies) {
    llvm::ArrayRef<unsigned> lengths = lengthsOf(callee, module, copies);
    copies.lastLengths.assign(lengths.begin(), lengths.end());
    if (lengths.empty()) {
      copies.lastCallee = callee.getOperation();
      copies.lastGiven.clear();
      copies.lastRuns = callee;
      return callee;
    }
    llvm::SmallVector<mlir::Value, 2> given;
    for (unsigned index : lengths)
      given.push_back(index < call->getNumOperands() ? call->getOperand(index)
                                                     : mlir::Value());
    if (copies.lastCallee == callee.getOperation() && copies.lastGiven == given)
      return copies.lastRuns;
    mlir::func::FuncOp runs =
        copyFor(call, callee, lengths, module, symbols, copies);
    copies.lastCallee = callee.getOperation();
    copies.lastGiven = std::move(given);
    copies.lastRuns = runs;
    return runs;
  }
  /// The number arguments of `function` that set a length in it, found once.
  static llvm::ArrayRef<unsigned> lengthsOf(mlir::func::FuncOp function,
                                            mlir::ModuleOp module,
                                            Copies &copies) {
    auto [found, added] = copies.lengths.try_emplace(function.getOperation());
    if (added)
      for (unsigned index = 0; index < function.getNumArguments(); ++index)
        if (function.getArgument(index).getType().isIntOrIndexOrFloat() &&
            setsLength(function.getArgument(index), module))
          found->second.push_back(index);
    return found->second;
  }
  /// Whether `call` passes the values the call before passed to the
  /// arguments that set a length in what that call runs.
  static bool sameGiven(pulse::CallOp call, const Copies &copies) {
    unsigned operands = call->getNumOperands();
    for (auto [k, index] : llvm::enumerate(copies.lastLengths))
      if ((index < operands ? call->getOperand(index) : mlir::Value()) !=
          copies.lastGiven[k])
        return false;
    return true;
  }
  /// retimedFor of a call that passes other values than the call before.
  static mlir::func::FuncOp
  copyFor(pulse::CallOp call, mlir::func::FuncOp callee,
          llvm::ArrayRef<unsigned> lengths, mlir::ModuleOp module,
          mlir::SymbolTable &symbols, Copies &copies) {
    llvm::SmallVector<std::pair<unsigned, mlir::Operation *>> given;
    llvm::SmallVector<const void *, 4> key{callee.getOperation()};
    llvm::SmallVector<mlir::Attribute, 2> numbers;
    for (unsigned index : lengths) {
      if (index >= call->getNumOperands())
        continue;
      mlir::Value operand = call->getOperand(index);
      mlir::Attribute number;
      if (!mlir::matchPattern(operand, mlir::m_Constant(&number)))
        continue;
      given.emplace_back(static_cast<unsigned>(index), operand.getDefiningOp());
      numbers.push_back(number);
      key.push_back(reinterpret_cast<const void *>(uintptr_t(index)));
      key.push_back(number.getAsOpaquePointer());
    }
    if (given.empty())
      return callee;
    auto made = copies.made.find(key);
    if (made != copies.made.end())
      return made->second;
    auto copy = mlir::cast<mlir::func::FuncOp>(callee->clone());
    mlir::Block &body = copy.getBody().front();
    mlir::OpBuilder builder(&body, body.begin());
    for (auto [index, constant] : given) {
      mlir::Operation *number = builder.clone(*constant);
      number->removeAttr(kValueOfAttr);
      number->setAttr(kArgumentOfAttr, builder.getI64IntegerAttr(index));
      copy.getArgument(index).replaceAllUsesWith(number->getResult(0));
    }
    foldLengths(copy);
    if (!retime(copy) && !copies.always) {
      // The lengths it is written with: the function runs as written.
      copy.erase();
      copies.made[key] = callee;
      return callee;
    }
    // Named after the function and a digest of the numbers it is given (by
    // argument), so one function and numbers make one copy; the copy is
    // printed only to compare it with a function of that name.
    std::string written;
    {
      llvm::raw_string_ostream os(written);
      for (auto [at, number] : llvm::zip(given, numbers)) {
        os << at.first << '=';
        number.print(os);
        os << ';';
      }
    }
    llvm::SHA256 hash;
    hash.update(written);
    std::array<uint8_t, 32> sum = hash.final();
    std::string symbol =
        callee.getSymName().str() + "." +
        llvm::toHex(llvm::ArrayRef<uint8_t>(sum).take_front(4), true);
    if (auto existing = symbols.lookup<mlir::func::FuncOp>(symbol)) {
      std::string text = printedAsCallee(copy);
      copy.erase();
      if (printedAsCallee(existing) != text)
        throw std::invalid_argument(
            "load: the copy of " + callee.getSymName().str() +
            " for the lengths a call gives it is @" + symbol +
            ", and the module holds another @" + symbol);
      copies.made[key] = existing;
      return existing;
    }
    copy.setSymName(symbol);
    // A copy of a callee made of a definition names that definition.
    if (!copy->hasAttr(pulse::kMadeFromAttr))
      copy->setAttr(pulse::kMadeFromAttr, callee.getSymNameAttr());
    copy.setPrivate();
    symbols.insert(copy);
    copies.made[key] = copy;
    return copy;
  }

public:
  /// The length constants give `value`: a waveform's, which its first
  /// number sets (as setsLength reads it), or a number's. None when it is
  /// not a constant.
  static std::optional<int64_t> lengthOf(mlir::Value value) {
    for (int depth = 0; depth < 64; ++depth) {
      llvm::APInt number;
      if (mlir::matchPattern(value, mlir::m_ConstantInt(&number)))
        return number.getSExtValue();
      mlir::Operation *made = value.getDefiningOp();
      if (!made || !mlir::isa<pulse::WaveformType>(value.getType()) ||
          made->getNumOperands() == 0)
        return std::nullopt;
      // Waveform arithmetic has the length of its first waveform; a
      // waveform made of numbers, the length its first number sets.
      auto operands = made->getOperands();
      auto waveform = llvm::find_if(operands, [](mlir::Value operand) {
        return mlir::isa<pulse::WaveformType>(operand.getType());
      });
      value = waveform != operands.end() ? *waveform : operands.front();
    }
    return std::nullopt;
  }
  /// Re-times `function`, a timed function whose lengths are constants now,
  /// for the lengths its operations take. Each line and tone is followed
  /// with the end it has as written and the end it has now: an operation
  /// starts as much later (or earlier) than written as the latest of what
  /// it takes ends later, a sync joins its lines at the latest of their
  /// ends, and the recorded length moves with the latest end. Whether any
  /// length changed; a function with a branch whose lengths change is
  /// refused.
  static bool retime(mlir::func::FuncOp function) {
    // A line, a coupling line's included, or a tone: what an op's end is
    // followed on.
    auto followed = [](mlir::Type type) {
      return pulse::isLinearPulseType(type) ||
             mlir::isa<pulse::CouplingLineType>(type);
    };
    mlir::Block &body = function.getBody().front();
    // By line or tone: (its end as written, its end now).
    llvm::DenseMap<mlir::Value, std::pair<int64_t, int64_t>> ends;
    auto endOf = [&](mlir::Value value) {
      auto found = ends.find(value);
      return found == ends.end() ? std::pair<int64_t, int64_t>(0, 0)
                                 : found->second;
    };
    bool changed = false, regions = false;
    int64_t written = 0, now = 0;
    for (mlir::Operation &op : body) {
      regions |= op.getNumRegions() > 0;
      // What it takes: the latest end as written, the latest end now, and
      // how far the lines it plays on moved (its tones' for an operation on
      // tones alone: a tone follows its line, which may have moved since).
      int64_t was = 0, latest = 0, moved = INT64_MIN, toneMoved = INT64_MIN;
      for (mlir::Value operand : op.getOperands())
        if (followed(operand.getType())) {
          auto [before, after] = endOf(operand);
          was = std::max(was, before);
          latest = std::max(latest, after);
          int64_t &by =
              mlir::isa<pulse::ToneType>(operand.getType()) ? toneMoved : moved;
          by = std::max(by, after - before);
        }
      if (moved == INT64_MIN)
        moved = toneMoved == INT64_MIN ? 0 : toneMoved;
      std::optional<int64_t> start = pulse::calls::startCycles(&op);
      std::optional<int64_t> duration = pulse::calls::durationCycles(&op);
      std::pair<int64_t, int64_t> end{was, latest};
      if (start && duration) {
        std::optional<int64_t> cycles;
        if (auto drive = mlir::dyn_cast<pulse::DriveOp>(op))
          cycles = lengthOf(drive.getPulse());
        else if (pulse::isOneOf<pulse::ReadoutOp, pulse::ProbeOp>(op))
          cycles = lengthOf(op.getOperand(1));
        else if (auto wait = mlir::dyn_cast<pulse::WaitOp>(op)) {
          if (auto made =
                  wait.getDuration().getDefiningOp<pulse::DurationFromIntOp>())
            cycles = lengthOf(made.getCycles());
        } else if (auto baseband = mlir::dyn_cast<pulse::DriveBasebandOp>(op))
          cycles = lengthOf(baseband.getPulse());
        int64_t length = cycles ? *cycles : *duration;
        if (moved || length != *duration) {
          changed = true;
          pulse::calls::setTiming(&op, *start + moved, length,
                                  pulse::calls::periodCycles(&op));
        }
        end = {*start + *duration, *start + moved + length};
        written = std::max(written, end.first);
        now = std::max(now, end.second);
      }
      for (mlir::Value result : op.getResults())
        if (followed(result.getType()))
          ends[result] = end;
    }
    if (!changed)
      return false;
    if (regions)
      throw std::invalid_argument(
          "load: a call gives " + function.getSymName().str() +
          " a length that times it otherwise than it is written, and it holds "
          "a branch: write the function for that length");
    auto stated =
        function->getAttrOfType<mlir::IntegerAttr>(pulse::kLengthCyclesAttr);
    int64_t length = stated ? stated.getInt() : written;
    // What the function stated past its last end stays after the new end.
    length = std::max<int64_t>(now + (length - written), 0);
    function->setAttr(
        pulse::kLengthCyclesAttr,
        mlir::IntegerAttr::get(
            mlir::IntegerType::get(function.getContext(), 64), length));
    return true;
  }

private:
  /// Whether `value` is known when the program loads: a constant, or
  /// computed from constants by an operation without regions (`known`
  /// holds what was found).
  static bool knownAtLoad(mlir::Value value,
                          llvm::DenseMap<mlir::Value, bool> &known) {
    if (mlir::matchPattern(value, mlir::m_Constant()))
      return true;
    auto [at, added] = known.try_emplace(value, false);
    if (!added)
      return at->second;
    mlir::Operation *made = value.getDefiningOp();
    bool computed = made && made->getNumRegions() == 0 &&
                    made->getNumOperands() > 0 &&
                    llvm::all_of(made->getOperands(), [&](mlir::Value operand) {
                      return knownAtLoad(operand, known);
                    });
    known[value] = computed;
    return computed;
  }
  /// Refuses a length in `function` that a value put in sets (a marked
  /// constant reaches it) and that is still not a constant: it hangs on
  /// what is known only when the program runs. A length is a wait's that is
  /// not a pulse.variable_wait, a waveform's, and a loop's bounds and step.
  [[gnu::cold, gnu::noinline]] static void
  refuseRunTimeLengths(mlir::func::FuncOp function, const std::string &entry) {
    llvm::DenseMap<mlir::Value, bool> known;
    auto check = [&](mlir::Operation *op, mlir::Value length) {
      if (knownAtLoad(length, known))
        return;
      // Back from the length to a marked constant, through what computes
      // it, and how: a branch or a loop on the way.
      llvm::SmallVector<std::pair<mlir::Value, const char *>, 8> open{
          {length, nullptr}};
      llvm::DenseSet<mlir::Value> seen;
      while (!open.empty()) {
        auto [value, how] = open.pop_back_val();
        if (!seen.insert(value).second)
          continue;
        const char *branch = how ? how : "a branch taken at run time";
        const char *loop = how ? how : "a changing loop value";
        if (auto argument = mlir::dyn_cast<mlir::BlockArgument>(value)) {
          mlir::Operation *owner = argument.getOwner()->getParentOp();
          if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(owner)) {
            unsigned number = argument.getArgNumber();
            if (number == 0)
              continue;
            mlir::Operation *yield = forOp.getBody()->getTerminator();
            open.push_back({forOp.getInitArgs()[number - 1], loop});
            open.push_back({yield->getOperand(number - 1), loop});
          } else if (mlir::isa<pulse::ScheduleBlockOp>(owner) &&
                     argument.getArgNumber() < owner->getNumOperands()) {
            open.push_back({owner->getOperand(argument.getArgNumber()), how});
          }
          continue;
        }
        mlir::Operation *made = value.getDefiningOp();
        if (auto mark = made->getAttrOfType<mlir::StringAttr>(kValueOfAttr)) {
          std::string where;
          llvm::raw_string_ostream os(where);
          op->getLoc().print(os);
          throw std::invalid_argument(
              "load: the value '" + mark.getValue().str() + "' of entry '" +
              entry + "' sets the length of " +
              op->getName().getStringRef().str() + " at " + where +
              " through " + (how ? how : "a number computed at run time") +
              ", which is known only when the program runs");
        }
        unsigned number = mlir::cast<mlir::OpResult>(value).getResultNumber();
        if (auto ifOp = mlir::dyn_cast<mlir::scf::IfOp>(made)) {
          open.push_back({ifOp.thenYield()->getOperand(number), branch});
          if (ifOp.elseBlock())
            open.push_back({ifOp.elseYield()->getOperand(number), branch});
          continue;
        }
        if (auto forOp = mlir::dyn_cast<mlir::scf::ForOp>(made)) {
          open.push_back({forOp.getInitArgs()[number], loop});
          open.push_back(
              {forOp.getBody()->getTerminator()->getOperand(number), loop});
          continue;
        }
        bool select = made->getName().getStringRef() == "arith.select";
        for (mlir::Value operand : made->getOperands())
          if (operand.getType().isIntOrIndexOrFloat() ||
              mlir::isa<pulse::DurationType>(operand.getType()))
            open.push_back({operand, select ? branch : how});
      }
    };
    function.walk([&](mlir::Operation *op) {
      if (mlir::isa<pulse::WaitOp>(op)) {
        if (!op->hasAttr("pulse.variable_wait"))
          check(op, op->getOperand(1));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        for (mlir::Value bound :
             {loop.getLowerBound(), loop.getUpperBound(), loop.getStep()})
          check(op, bound);
      } else if (op->getNumResults() == 1 &&
                 mlir::isa<pulse::WaveformType>(op->getResult(0).getType()) &&
                 op->getName().getStringRef() != "pulse.scale") {
        for (mlir::Value operand : op->getOperands())
          if (!mlir::isa<pulse::WaveformType>(operand.getType())) {
            check(op, operand);
            break;
          }
      }
    });
  }
  /// Folds in `main` what is computed from constants to the constant a
  /// writer would state, which the schedule reads: arithmetic, a number a
  /// loop carries unchanged from a constant, and a number a branch gives
  /// that is known without running it.
  static void foldLengths(mlir::func::FuncOp main) {
    auto isNumber = [](mlir::Type type) { return type.isIntOrIndexOrFloat(); };
    auto constant = [](mlir::Value value) {
      return mlir::matchPattern(value, mlir::m_Constant());
    };
    for (bool changed = true; changed;) {
      changed = false;
      // Post-order: what an operation reads is folded before it.
      llvm::SmallVector<mlir::Operation *> ops;
      main.walk([&](mlir::Operation *op) { ops.push_back(op); });
      for (mlir::Operation *op : ops) {
        if (mlir::isa<mlir::arith::ArithDialect>(op->getDialect()) &&
            op->getNumRegions() == 0 &&
            !op->hasTrait<mlir::OpTrait::ConstantLike>()) {
          if (!llvm::all_of(op->getOperands(), constant))
            continue;
          mlir::OpBuilder before(op);
          llvm::SmallVector<mlir::Value, 1> folded;
          if (mlir::succeeded(before.tryFold(op, folded)) && !folded.empty()) {
            // A constant computed from a value is marked with its name.
            mlir::Attribute mark;
            for (mlir::Value operand : op->getOperands())
              if (!mark)
                mark = operand.getDefiningOp()->getAttr(kValueOfAttr);
            for (mlir::Value value : folded)
              if (mlir::Operation *made = value.getDefiningOp();
                  mark && made && !made->hasAttr(kValueOfAttr))
                made->setAttr(kValueOfAttr, mark);
            op->replaceAllUsesWith(folded);
            op->erase();
            changed = true;
          }
          continue;
        }
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
          mlir::Operation *yield = loop.getBody()->getTerminator();
          for (auto [i, carried] : llvm::enumerate(loop.getRegionIterArgs())) {
            mlir::Value init = loop.getInitArgs()[i];
            mlir::Value result = loop.getResult(i);
            if (!isNumber(carried.getType()) ||
                yield->getOperand(i) != carried || !constant(init))
              continue;
            auto read = [&](mlir::OpOperand &use) {
              return use.getOwner() != yield;
            };
            if (result.use_empty() && llvm::none_of(carried.getUses(), read))
              continue;
            carried.replaceUsesWithIf(init, read);
            result.replaceAllUsesWith(init);
            changed = true;
          }
          continue;
        }
        auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op);
        if (!branch || !branch.getNumResults() || !branch.elseBlock())
          continue;
        mlir::Operation *then = branch.thenBlock()->getTerminator();
        mlir::Operation *other = branch.elseBlock()->getTerminator();
        std::optional<bool> taken;
        llvm::APInt condition;
        if (mlir::matchPattern(branch.getCondition(),
                               mlir::m_ConstantInt(&condition)))
          taken = !condition.isZero();
        for (auto [i, result] : llvm::enumerate(branch.getResults())) {
          if (!isNumber(result.getType()) || result.use_empty())
            continue;
          mlir::Value first = then->getOperand(i);
          mlir::Value second = other->getOperand(i);
          mlir::Value known = first == second ? first
                              : taken         ? (*taken ? first : second)
                                              : mlir::Value();
          // Only a number from outside the branch stands in for its result.
          if (!known ||
              branch->isAncestor(known.getParentRegion()->getParentOp()))
            continue;
          result.replaceAllUsesWith(known);
          changed = true;
        }
        // A branch left with nothing to do and nothing read is dropped.
        if (branch->use_empty() &&
            llvm::hasSingleElement(*branch.thenBlock()) &&
            llvm::hasSingleElement(*branch.elseBlock()))
          branch.erase();
      }
    }
  }
  /// Refuses `op`, which gives a line, tone, link or qudit and is not one of
  /// the operations that make one or pass one on.
  [[noreturn, gnu::cold, gnu::noinline]] static void
  refuseMade(mlir::Operation *op, const std::string &entry) {
    mlir::Type made = *llvm::find_if(op->getResultTypes(), isHandle);
    throw std::invalid_argument(
        "load: " + entry + " makes a " + handleName(made) + " with '" +
        op->getName().getStringRef().str() +
        "'; a loaded function takes its qudits as arguments, gets a line "
        "and its tone from a qudit (pulse.get_drive_line, "
        "pulse.get_readout_line), a tone of its own with pulse.tone and a "
        "link with classical.get_link, and passes them on through Pulse and "
        "classical operations, scf.if and scf.for");
  }
  /// Where the lines, tones, links and qudits of a function start: each
  /// value followed back, as what reads the function follows it
  /// (pulse::linearPredecessor), to the value nothing continues: a result
  /// of an acquisition, of classical.get_link or of pulse.tone, or a qudit
  /// the function takes. Each value is followed once.
  class Roots {
  public:
    mlir::Value operator()(mlir::Value value) {
      llvm::SmallVector<mlir::Value, 16> chain;
      mlir::Value root;
      while (true) {
        auto known = memo.find(value);
        if (known != memo.end()) {
          root = known->second;
          break;
        }
        chain.push_back(value);
        mlir::Value before = pulse::linearPredecessor(value);
        if (!before) {
          root = value;
          break;
        }
        value = before;
      }
      for (mlir::Value followed : chain)
        memo[followed] = root;
      return root;
    }
    /// Whether two roots are one physical line, tone, link or qudit: one
    /// value, acquisitions of one kind on one qudit (a qudit has one drive
    /// and one readout line), or links of one id.
    bool same(mlir::Value first, mlir::Value second) {
      if (first == second)
        return true;
      mlir::Operation *one = first.getDefiningOp();
      mlir::Operation *other = second.getDefiningOp();
      if (!one || !other || one->getName() != other->getName())
        return false;
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(one))
        return (*this)(one->getOperand(0)) == (*this)(other->getOperand(0));
      // A coupling line is named by the set of its qudits.
      if (mlir::isa<pulse::GetCouplingLineOp>(one)) {
        if (one->getNumOperands() != other->getNumOperands())
          return false;
        for (mlir::Value qudit : one->getOperands())
          if (llvm::none_of(other->getOperands(), [&](mlir::Value given) {
                return (*this)(given) == (*this)(qudit);
              }))
            return false;
        return true;
      }
      if (one->getName().getStringRef() != "classical.get_link")
        return false;
      auto id = one->getAttrOfType<mlir::IntegerAttr>("device");
      auto otherId = other->getAttrOfType<mlir::IntegerAttr>("device");
      return id && otherId && id.getInt() == otherId.getInt();
    }
    /// The root `root`, of a value of `type`, for a refusal.
    std::string name(mlir::Type type, mlir::Value root) {
      auto qudit = [](mlir::Value value) {
        auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
        return argument && mlir::isa<pulse::QuditType>(value.getType())
                   ? "qudit " + std::to_string(argument.getArgNumber())
                   : std::string();
      };
      mlir::Operation *made = root.getDefiningOp();
      if (!made) {
        std::string taken = qudit(root);
        return taken.empty() ? std::string("a ") + handleName(type) +
                                   " the function does not acquire"
                             : taken;
      }
      if (mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(made)) {
        std::string line =
            mlir::isa<pulse::ToneType>(type) ? "the tone of " : "";
        line += mlir::isa<pulse::GetDriveLineOp>(made) ? "the drive line"
                                                       : "the readout line";
        std::string of = qudit((*this)(made->getOperand(0)));
        return of.empty() ? line : line + " of " + of;
      }
      if (mlir::isa<pulse::GetCouplingLineOp>(made)) {
        std::string line = "the coupling line";
        for (auto [index, given] : llvm::enumerate(made->getOperands())) {
          std::string of = qudit((*this)(given));
          line += (index ? " and " : " of ") + (of.empty() ? "a qudit" : of);
        }
        return line;
      }
      if (auto id = made->getAttrOfType<mlir::IntegerAttr>("device");
          id && made->getName().getStringRef() == "classical.get_link")
        return "link " + std::to_string(id.getInt());
      return std::string("a ") + handleName(type) + " made by '" +
             made->getName().getStringRef().str() + "'";
    }

  private:
    llvm::DenseMap<mlir::Value, mlir::Value> memo;
  };
  /// Refuses a branch or a loop that gives a qudit, a branch whose arms
  /// give two physical lines, tones or links as one result, and a loop that
  /// takes one in and yields another in its place. What reads the function
  /// takes such a value for the one the first arm gives, or the one the loop
  /// starts with, so it would play on one line what the function plays on
  /// another. `joins` are the scf.if and scf.for operations of the function
  /// that have results.
  static void refuseSwitched(llvm::ArrayRef<mlir::Operation *> joins,
                             const std::string &entry) {
    Roots roots;
    auto refuse = [&](mlir::Type type, mlir::Value first, mlir::Value second,
                      const char *before, const char *between,
                      const char *rule) {
      mlir::Value one = roots(first), other = roots(second);
      if (roots.same(one, other))
        return;
      throw std::invalid_argument("load: " + entry + " has " + before +
                                  roots.name(type, one) + between +
                                  roots.name(type, other) + rule);
    };
    for (mlir::Operation *op : joins) {
      // What reads the function finds a line's qudit at its acquisition:
      // the acquisition takes a qudit the function takes, as it is.
      if (llvm::any_of(op->getResultTypes(), [](mlir::Type type) {
            return mlir::isa<pulse::QuditType>(type);
          }))
        throw std::invalid_argument(
            "load: " + entry + " passes a qudit through an " +
            op->getName().getStringRef().str() +
            "; a loaded function acquires its lines from the qudits it "
            "takes, and a branch or a loop gives the lines");
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        // A branch with results has both arms.
        mlir::Operation *taken = branch.thenBlock()->getTerminator();
        mlir::Operation *otherwise = branch.elseBlock()->getTerminator();
        for (unsigned index = 0; index < op->getNumResults(); ++index)
          if (mlir::Type type = op->getResult(index).getType(); isHandle(type))
            refuse(type, taken->getOperand(index), otherwise->getOperand(index),
                   "an scf.if whose arms give, as one result, ", " and ",
                   "; a line, tone or link that leaves a branch is the same "
                   "one in both arms: write what follows in each arm");
        continue;
      }
      auto loop = mlir::cast<mlir::scf::ForOp>(op);
      mlir::Operation *yield = loop.getBody()->getTerminator();
      for (unsigned index = 0; index < op->getNumResults(); ++index)
        if (mlir::Type type = op->getResult(index).getType(); isHandle(type))
          refuse(type, loop.getInitArgs()[index], yield->getOperand(index),
                 "an scf.for that takes in ", " and yields, in its place, ",
                 "; a line, tone or link a loop carries is the same one in "
                 "every trip");
    }
  }

  mlir::MLIRContext *ctx_;
  mlir::OpBuilder builder_;
};

/// The GIL, given up while a module is read.
struct Released {
  PyThreadState *state = PyEval_SaveThread();
  ~Released() { PyEval_RestoreThread(state); }
};

/// A reference this scope owns.
struct Owned {
  PyObject *object;
  explicit Owned(PyObject *object) : object(object) {}
  ~Owned() { Py_XDECREF(object); }
  Owned(const Owned &) = delete;
  Owned &operator=(const Owned &) = delete;
  PyObject *release() {
    PyObject *given = object;
    object = nullptr;
    return given;
  }
};

[[noreturn]] void wrongArgument(const char *what) {
  PyErr_Clear();
  throw std::invalid_argument(std::string("load: ") + what);
}

std::string bytesOf(PyObject *module) {
  char *data = nullptr;
  Py_ssize_t size = 0;
  if (PyBytes_AsStringAndSize(module, &data, &size))
    wrongArgument("the module is given as bytes");
  return std::string(data, static_cast<size_t>(size));
}

std::string textOf(PyObject *text) {
  Py_ssize_t size = 0;
  const char *data = PyUnicode_AsUTF8AndSize(text, &size);
  if (!data)
    wrongArgument("a name is given as str");
  return std::string(data, static_cast<size_t>(size));
}

int64_t integerOf(PyObject *value) {
  long long number = PyLong_AsLongLong(value);
  if (number == -1 && PyErr_Occurred())
    wrongArgument("a key or a link id is given as int");
  return number;
}

double numberOf(PyObject *value) {
  double number = PyFloat_AsDouble(value);
  if (number == -1.0 && PyErr_Occurred())
    wrongArgument("a latency is given as a number");
  return number;
}

/// Calls `each(key, value)` (borrowed) for the items of the dict `table`.
template <typename Fn>
void forItems(PyObject *table, Fn &&each) {
  if (!PyDict_Check(table))
    wrongArgument("latencies, keys and devices are given as dicts");
  Py_ssize_t position = 0;
  PyObject *key = nullptr, *value = nullptr;
  while (PyDict_Next(table, &position, &key, &value))
    each(key, value);
}

PyObject *textObject(const std::string &text) {
  return PyUnicode_FromStringAndSize(text.data(),
                                     static_cast<Py_ssize_t>(text.size()));
}

PyObject *textList(const std::vector<std::string> &texts) {
  Owned list(PyList_New(static_cast<Py_ssize_t>(texts.size())));
  if (!list.object)
    return nullptr;
  for (size_t i = 0; i < texts.size(); ++i) {
    PyObject *text = textObject(texts[i]);
    if (!text)
      return nullptr;
    PyList_SetItem(list.object, static_cast<Py_ssize_t>(i), text);
  }
  return list.release();
}

PyObject *optionalNumber(const std::optional<double> &value) {
  if (value)
    return PyFloat_FromDouble(*value);
  Py_INCREF(Py_None);
  return Py_None;
}

PyObject *optionalInteger(const std::optional<int64_t> &value) {
  if (value)
    return PyLong_FromLongLong(*value);
  Py_INCREF(Py_None);
  return Py_None;
}

/// A new tuple of `items`, which it takes; null when any is null.
PyObject *tupleOf(std::initializer_list<PyObject *> items) {
  Owned tuple(PyTuple_New(static_cast<Py_ssize_t>(items.size())));
  bool complete = tuple.object != nullptr;
  for (PyObject *item : items)
    complete = complete && item;
  Py_ssize_t index = 0;
  for (PyObject *item : items) {
    if (complete)
      PyTuple_SetItem(tuple.object, index++, item);
    else
      Py_XDECREF(item);
  }
  return complete ? tuple.release() : nullptr;
}

} // namespace

mlir::OwningOpRef<mlir::ModuleOp> read(mlir::MLIRContext *ctx, PyObject *module,
                                       bool verify) {
  std::string text = bytesOf(module);
  Released released;
  return Loader::parseForeign(text, ctx, verify);
}

void verify(mlir::ModuleOp module) {
  DiagnosticCollector diagnostics(module.getContext());
  if (mlir::failed(mlir::verify(module)))
    diagnostics.fail("load: cannot read the module");
}

PyObject *callables(mlir::ModuleOp module) {
  std::vector<Loader::LoadedCallable> rows =
      Loader(module.getContext()).load_callables(module);
  Owned list(PyList_New(static_cast<Py_ssize_t>(rows.size())));
  if (!list.object)
    return nullptr;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto &[name, key, device, args, results, latency, mode, submit,
                 timeout, deadline, reaction] = rows[i];
    PyObject *row =
        tupleOf({textObject(name), PyLong_FromLongLong(key),
                 PyLong_FromLongLong(device), textList(args), textList(results),
                 tupleOf({PyFloat_FromDouble(latency[0]),
                          PyFloat_FromDouble(latency[1]),
                          PyFloat_FromDouble(latency[2])}),
                 textObject(mode), textObject(submit), optionalNumber(timeout),
                 optionalNumber(deadline), optionalNumber(reaction)});
    if (!row)
      return nullptr;
    PyList_SetItem(list.object, static_cast<Py_ssize_t>(i), row);
  }
  return list.release();
}

PyObject *linkNames(mlir::ModuleOp module) {
  std::map<int64_t, std::string> names =
      Loader(module.getContext()).load_link_names(module);
  Owned table(PyDict_New());
  if (!table.object)
    return nullptr;
  for (const auto &[link, name] : names) {
    Owned key(PyLong_FromLongLong(link)), value(textObject(name));
    if (!key.object || !value.object ||
        PyDict_SetItem(table.object, key.object, value.object))
      return nullptr;
  }
  return table.release();
}

PyObject *submissions(mlir::MLIRContext *ctx, PyObject *module) {
  std::string text = bytesOf(module);
  std::vector<Loader::LoadedSubmission> rows;
  {
    Released released;
    rows = Loader(ctx).load_submissions(text);
  }
  Owned list(PyList_New(static_cast<Py_ssize_t>(rows.size())));
  if (!list.object)
    return nullptr;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto &[name, written, needed, words, indirect] = rows[i];
    Owned sent(PyList_New(static_cast<Py_ssize_t>(words.size())));
    if (!sent.object)
      return nullptr;
    for (size_t at = 0; at < words.size(); ++at) {
      PyObject *word = optionalInteger(words[at]);
      if (!word)
        return nullptr;
      PyList_SetItem(sent.object, static_cast<Py_ssize_t>(at), word);
    }
    PyObject *row = tupleOf({textObject(name), PyLong_FromLongLong(written),
                             PyLong_FromLongLong(needed), sent.release(),
                             PyBool_FromLong(indirect ? 1 : 0)});
    if (!row)
      return nullptr;
    PyList_SetItem(list.object, static_cast<Py_ssize_t>(i), row);
  }
  return list.release();
}

/// The name `entry` gives: it is the name, or (name, policy) for a function
/// its caller schedules by `schedule`, or (name, policy or "", values) for
/// one given the values of its value arguments by name, each an int or a
/// float; a fourth item true makes a copy of each called function a call
/// gives its written lengths too (`copies`, Loader::retimeCalled).
std::string entryOf(PyObject *entry, std::string &schedule, GivenValues &given,
                    bool &copies) {
  Py_ssize_t size = 0;
  if (const char *data = PyUnicode_AsUTF8AndSize(entry, &size))
    return std::string(data, static_cast<size_t>(size));
  if (!PyTuple_Check(entry) || PyTuple_Size(entry) < 2 ||
      PyTuple_Size(entry) > 4)
    wrongArgument("a name is given as str");
  PyErr_Clear();
  schedule = textOf(PyTuple_GetItem(entry, 1));
  if (PyTuple_Size(entry) == 4)
    copies = PyObject_IsTrue(PyTuple_GetItem(entry, 3)) == 1;
  if (PyTuple_Size(entry) >= 3)
    forItems(PyTuple_GetItem(entry, 2), [&](PyObject *key, PyObject *value) {
      GivenValue &number = given[textOf(key)];
      if (PyTuple_Check(value)) {
        // A waveform value: its samples, as the frontend checked them.
        number.listed = true;
        Py_ssize_t count = PyTuple_Size(value);
        number.samples.reserve(static_cast<size_t>(count));
        for (Py_ssize_t i = 0; i < count; ++i) {
          number.samples.push_back(PyFloat_AsDouble(PyTuple_GetItem(value, i)));
          if (number.samples.back() == -1.0 && PyErr_Occurred())
            wrongArgument("a waveform value is a tuple of floats");
        }
        return;
      }
      number.integer = PyLong_Check(value);
      if (number.integer) {
        number.whole = PyLong_AsLongLong(value);
        if (number.whole == -1 && PyErr_Occurred())
          wrongArgument("a value given as an int fits in 64 bits");
        number.number = static_cast<double>(number.whole);
      } else {
        number.number = PyFloat_AsDouble(value);
        if (number.number == -1.0 && PyErr_Occurred())
          wrongArgument("a value is given as an int or a float");
      }
    });
  return textOf(PyTuple_GetItem(entry, 0));
}

mlir::OwningOpRef<mlir::ModuleOp>
function(mlir::OwningOpRef<mlir::ModuleOp> module, PyObject *entry,
         double clockGHz, int64_t qudits, PyObject *latencies, PyObject *keys,
         PyObject *devices) {
  std::string schedule;
  GivenValues given;
  bool copies = false;
  std::string name = entryOf(entry, schedule, given, copies);
  std::map<std::string, std::array<double, 3>> stated;
  forItems(latencies, [&](PyObject *key, PyObject *value) {
    std::array<double, 3> latency{};
    for (Py_ssize_t i = 0; i < 3; ++i) {
      Owned item(PySequence_GetItem(value, i));
      if (!item.object)
        wrongArgument("a latency is given as (min, nominal, max)");
      latency[static_cast<size_t>(i)] = numberOf(item.object);
    }
    stated[textOf(key)] = latency;
  });
  std::map<std::string, int64_t> dispatch;
  forItems(keys, [&](PyObject *key, PyObject *value) {
    dispatch[textOf(key)] = integerOf(value);
  });
  std::map<int64_t, int64_t> links;
  forItems(devices, [&](PyObject *key, PyObject *value) {
    links[integerOf(key)] = integerOf(value);
  });
  Released released;
  mlir::MLIRContext *ctx = module->getContext();
  return Loader(ctx).load_function(std::move(module), name, clockGHz, qudits,
                                   stated, dispatch, links, schedule, given,
                                   copies);
}

bool setsLength(mlir::Value value, mlir::ModuleOp module, bool widthOnly) {
  return Loader::setsLengthOf(value, module, widthOnly);
}

void retimeCalls(mlir::ModuleOp module) {
  if (auto main = module.lookupSymbol<mlir::func::FuncOp>("main"))
    Loader::retimeCalled(module, main, /*always=*/true);
}

bool writeCalls(mlir::MLIRContext *ctx, mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main)
    return false;
  auto loaded = main->getAttrOfType<mlir::StringAttr>(kLoadedEntryAttr);
  if (!loaded)
    return false;
  std::string entry = loaded.getValue().str();
  main->removeAttr(kLoadedEntryAttr);
  Loader loader(ctx);
  // The numbers put into the copies of the functions the calls run are their
  // arguments again: the calls written out read what they pass.
  Loader::restoreArguments(module);
  bool wrote = loader.writeCalls(module, module, main, entry);
  // Values put in when the function loaded reach what the calls wrote.
  bool marked = false;
  main.walk([&](mlir::arith::ConstantOp constant) {
    marked |= constant->hasAttr(kValueOfAttr);
  });
  if (marked)
    Loader::putInLengths(main, entry, wrote, /*kept=*/false);
  if (wrote)
    Loader::refuseUnsupported(main, /*called=*/false, /*written=*/true,
                              /*bound=*/true);
  return true;
}

bool applyLineDelays(mlir::ModuleOp module) {
  // A pulse on a coupling line is moved by its own line's delay, which the
  // variant that knows its ops reads (LoaderCoupled.cpp).
  if (pulse::saysCouplingLines(module)) [[unlikely]]
    return applyCoupledLineDelays(module);
  return moveByLineDelays(module);
}

namespace {

/// The acquisition (pulse.get_coupling_line, pulse.get_drive_line,
/// pulse.get_readout_line) or the pulse.tone each value is a version of,
/// followed back as what reads the program follows it; null for any other.
/// Each value is followed once: every pulse on a line asks for its line and
/// its tone, which thread through every pulse before it.
class MadeBy {
public:
  mlir::Operation *operator()(mlir::Value value) {
    llvm::SmallVector<mlir::Value, 16> chain;
    mlir::Operation *made = nullptr;
    while (value) {
      if (auto known = memo.find(value); known != memo.end()) {
        made = known->second;
        break;
      }
      chain.push_back(value);
      mlir::Operation *op = value.getDefiningOp();
      if (op && mlir::isa<pulse::GetCouplingLineOp, pulse::GetDriveLineOp,
                          pulse::GetReadoutLineOp, pulse::ToneOp>(op)) {
        made = op;
        break;
      }
      value = pulse::linearPredecessor(value);
    }
    for (mlir::Value followed : chain)
      memo[followed] = made;
    return made;
  }

private:
  llvm::DenseMap<mlir::Value, mlir::Operation *> memo;
};

/// The indices of the qudits the coupling line `fetch` reaches, ascending:
/// the line's name. -1 for a qudit not bound.
std::vector<int64_t> lineName(mlir::Operation *fetch) {
  std::vector<int64_t> qudits;
  for (mlir::Value qudit : fetch->getOperands()) {
    auto alloc = qudit.getDefiningOp<pulse::QuditAllocOp>();
    qudits.push_back(alloc ? alloc.getQuditAttr().getInt() : -1);
  }
  std::sort(qudits.begin(), qudits.end());
  return qudits;
}

std::string shownLine(const std::vector<int64_t> &qudits) {
  std::string shown = qudits.size() > 1 ? "qudits " : "qudit ";
  for (size_t i = 0; i < qudits.size(); ++i)
    shown += (i == 0                   ? ""
              : i + 1 == qudits.size() ? " and "
                                       : ", ") +
             std::to_string(qudits[i]);
  return "the coupling line of " + shown;
}

/// Each pulse at a tone on a coupling line of `main`: the line's name and
/// the pulse.tone the pulse is at, checked to be the line's own.
template <typename Each>
void tonedPulses(mlir::func::FuncOp main, Each &&each) {
  std::map<std::vector<int64_t>, mlir::Operation *> toneOf;
  llvm::DenseMap<mlir::Operation *, std::vector<int64_t>> lineOf;
  llvm::DenseMap<mlir::Operation *, std::vector<int64_t>> names;
  MadeBy madeBy;
  main.walk([&](pulse::DriveOp drive) {
    if (!mlir::isa<pulse::CouplingLineType>(drive.getLine().getType()))
      return;
    mlir::Operation *fetch = madeBy(drive.getLine());
    if (!fetch || !mlir::isa<pulse::GetCouplingLineOp>(fetch))
      return;
    auto named = names.find(fetch);
    if (named == names.end())
      named = names.try_emplace(fetch, lineName(fetch)).first;
    const std::vector<int64_t> &name = named->second;
    mlir::Operation *tone = madeBy(drive.getTone());
    auto refuse = [&](const std::string &why) {
      throw std::invalid_argument(
          "load: a pulse on " + shownLine(name) + " is at " + why +
          "; a coupling line plays at baseband (pulse.drive_baseband), or at "
          "its own tone, a pulse.tone driven on that line alone: a coupling "
          "line takes no other tone");
    };
    if (!tone || !mlir::isa<pulse::ToneOp>(tone))
      refuse(tone && mlir::isa<pulse::GetDriveLineOp>(tone)
                 ? "the tone of a drive line"
             : tone ? "the tone of a readout line"
                    : "a tone the function does not make");
    auto [line, made] = toneOf.try_emplace(name, tone);
    if (line->second != tone)
      refuse("a second pulse.tone of that line");
    auto [found, first] = lineOf.try_emplace(tone, name);
    if (found->second != name)
      refuse("the tone of " + shownLine(found->second));
    each(name, tone);
  });
}

} // namespace

std::vector<LoadedCouplingLine> couplingLines(mlir::ModuleOp module) {
  std::vector<LoadedCouplingLine> lines;
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || !pulse::saysCouplingLines(module))
    return lines;
  std::map<std::vector<int64_t>, bool> named;
  main.walk([&](pulse::GetCouplingLineOp fetch) {
    named.try_emplace(lineName(fetch), false);
  });
  tonedPulses(main, [&](const std::vector<int64_t> &name, mlir::Operation *) {
    named[name] = true;
  });
  for (const auto &[name, toned] : named)
    lines.emplace_back(name, toned);
  return lines;
}

const char *besideCouplingLines(mlir::ModuleOp module) {
  if (module
          ->walk([](pulse::ScheduleBlockOp) {
            return mlir::WalkResult::interrupt();
          })
          .wasInterrupted())
    return "a program that holds a coupling line cannot hold a schedule "
           "block (pulse.schedule_block) yet";
  llvm::SmallVector<mlir::Operation *> selects;
  module.walk([&](mlir::arith::SelectOp select) {
    if (!mlir::matchPattern(select.getCondition(), mlir::m_Constant()))
      selects.push_back(select);
  });
  if (selects.empty())
    return nullptr;
  // What a measurement reaches: what every op that takes a value it reaches
  // gives; a value that leaves a region (scf.yield, scf.condition) or enters
  // one (a loop's carried values, the arguments of the function a pulse.call
  // runs) is followed there too. Each value is followed once. A select is a
  // measurement's when its condition is reached, not one of the values it
  // selects between.
  llvm::DenseSet<mlir::Value> seen;
  llvm::SmallVector<mlir::Value> work;
  auto reach = [&](mlir::Value value) {
    if (value && seen.insert(value).second)
      work.push_back(value);
  };
  module.walk([&](mlir::Operation *op) {
    for (mlir::Value result : op->getResults())
      if (mlir::isa<pulse::MeasurementType>(result.getType()))
        reach(result);
  });
  while (!work.empty()) {
    mlir::Value value = work.pop_back_val();
    for (mlir::OpOperand &use : value.getUses()) {
      mlir::Operation *user = use.getOwner();
      unsigned at = use.getOperandNumber();
      for (mlir::Value result : user->getResults())
        reach(result);
      mlir::Operation *parent = user->getParentOp();
      if (mlir::isa<mlir::scf::YieldOp>(user)) {
        // Into the parent's result, and into the next round of a loop.
        if (at < parent->getNumResults())
          reach(parent->getResult(at));
        if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent))
          reach(loop.getRegionIterArgs()[at]);
        if (auto loop = mlir::dyn_cast<mlir::scf::WhileOp>(parent))
          reach(loop.getBeforeArguments()[at]);
      } else if (auto condition =
                     mlir::dyn_cast<mlir::scf::ConditionOp>(user)) {
        // Past the condition, into the loop's results and its after region.
        if (at > 0) {
          auto loop = mlir::cast<mlir::scf::WhileOp>(parent);
          reach(loop.getResult(at - 1));
          reach(loop.getAfterArguments()[at - 1]);
        }
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        // A carried value: the bounds and the step come first.
        unsigned first = loop.getNumControlOperands();
        if (at >= first)
          reach(loop.getRegionIterArgs()[at - first]);
      } else if (auto loop = mlir::dyn_cast<mlir::scf::WhileOp>(user)) {
        reach(loop.getBeforeArguments()[at]);
      } else if (auto call = mlir::dyn_cast<pulse::CallOp>(user)) {
        auto callee = module.lookupSymbol<mlir::func::FuncOp>(
            call.getCalleeAttr().getAttr());
        if (callee && !callee.isDeclaration() && at < callee.getNumArguments())
          reach(callee.getArgument(at));
      }
    }
  }
  if (llvm::any_of(selects, [&](mlir::Operation *select) {
        return seen.contains(
            mlir::cast<mlir::arith::SelectOp>(select).getCondition());
      }))
    return "a program that holds a coupling line cannot hold a value a "
           "measurement selects while the program runs yet";
  // Compile puts in a value argument such a select reads, and leaves none.
  return "a program that holds a coupling line cannot hold a value selected "
         "while the program runs (an arith.select whose condition is not a "
         "constant) yet";
}

void placeCouplingLines(mlir::ModuleOp module,
                        const std::vector<CouplingLineFacts> &facts) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main)
    return;
  std::map<std::vector<int64_t>, const CouplingLineFacts *> of;
  for (const CouplingLineFacts &given : facts)
    of[std::get<0>(given)] = &given;
  mlir::OpBuilder builder(module.getContext());
  mlir::Type i64 = builder.getI64Type();
  main.walk([&](pulse::GetCouplingLineOp fetch) {
    auto found = of.find(lineName(fetch));
    if (found == of.end())
      return;
    auto [qudits, controller, delay, grid, pump] = *found->second;
    // As compile writes them: each only where it says something.
    for (auto [name, value, said] :
         {std::make_tuple("controller", controller, controller >= 0),
          std::make_tuple("delay_cycles", delay, delay != 0),
          std::make_tuple("grid_cycles", grid, grid != 0)}) {
      if (said)
        fetch->setAttr(name, mlir::IntegerAttr::get(i64, value));
      else
        fetch->removeAttr(name);
    }
  });
  llvm::DenseSet<mlir::Operation *> given;
  tonedPulses(
      main, [&](const std::vector<int64_t> &name, mlir::Operation *tone) {
        auto found = of.find(name);
        if (found == of.end() || !std::get<4>(*found->second) ||
            !given.insert(tone).second)
          return;
        auto [hz, a, scaleA, b, scaleB] = *std::get<4>(*found->second);
        // The frequency the quantum system gives the line's tone, as a line's
        // tone gets its qudit's; the phase is the module's.
        builder.setInsertionPoint(tone);
        auto frequency = mlir::arith::ConstantFloatOp::create(
            builder, tone->getLoc(), builder.getF64Type(), llvm::APFloat(hz));
        mlir::Operation *stated = tone->getOperand(0).getDefiningOp();
        tone->setOperand(0, frequency.getResult());
        if (stated && stated->use_empty() &&
            mlir::isa<mlir::arith::ConstantOp>(stated))
          stated->erase();
        tone->setAttr(pulse::kCouplingToneAttr,
                      builder.getDenseI64ArrayAttr({a, scaleA, b, scaleB}));
      });
}

} // namespace cudaq_pulse::loader
