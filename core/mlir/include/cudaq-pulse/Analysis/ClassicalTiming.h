// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The timing of classical calls: what a link costs and how long an answer is
// budgeted, in clock cycles.
//
// A link's parameters come from the module attribute `classical.links`, a
// dictionary from the link id (as a string) to a dictionary with any of
// `fixed_ns` (fixed cost of sending a request), `bytes_per_ns` (bandwidth;
// 0 for unbounded), `feedback_ns` (from an answer arriving to a pulse being
// able to use it), `start_uncertainty_ns` (on a link that joins controllers,
// how far apart the starts of the two it joins known least well may be),
// `slots` (requests a link holds at once) and `slot_bytes` (the
// largest request or answer, header included). On several controllers, a
// link with `per_controller` (and its `name`) is one instance per
// controller, each with its own slots and its own order of submissions.
//
// An answer's budget adds the start uncertainty between the controller that
// sends the request and the one that takes the answer: none when one
// controller does both, the link's `start_uncertainty_ns` when the module's
// the control system (see Controllers.h) does not say which they are.
//
// `annotateClassicalCalls` writes on every `classical.submit` the attributes
// scheduling reads: `classical.submit_cycles` (how long the submission holds
// the link), `classical.budget_cycles` (from its end until the answer is due),
// `classical.device`, `classical.slots` and `classical.eager`; and on
// every `classical.wait` `classical.device` and, in blocking mode,
// `classical.blocking`. A call over a per-controller link gets, on its
// submission and its waits, `classical.instance`: the controller that sends
// its measurements and takes its answer, whose instance runs it.
//
// Lines that no run-time wait ties together wait independently: the
// scheduler numbers each such group of lines a timeline, `classical.timeline`
// on their allocations and on the calls made for them. A link used by
// several timelines shares out its slots between them and sends for each in
// turn, so each timeline's requests are timed as if the link were its own.
//
// Include after the Pulse and Classical op headers.

#pragma once

#include "cudaq-pulse/Analysis/Variant.h"

#include "cudaq-pulse/Analysis/Controllers.h"
#include "cudaq-pulse/Analysis/Timing.h"
#include "cudaq-pulse/Dialect/Classical/Schema.h"
#include "cudaq-pulse/Dialect/Pulse/Measurements.h"

#include "llvm/ADT/SmallBitVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace classical {
PULSE_VARIANT_OPEN

struct LinkModel {
  double fixedNs = 0.0;
  double bytesPerNs = 0.0;
  double feedbackNs = 0.0;
  double uncertaintyNs = 0.0;
  int64_t slots = 64;
  int64_t slotBytes = 1024;
  bool perController = false;
  llvm::StringRef name;
};

inline LinkModel linkModel(mlir::ModuleOp module, int64_t device) {
  LinkModel link;
  auto links = module->getAttrOfType<mlir::DictionaryAttr>("classical.links");
  if (!links)
    return link;
  auto entry = links.getAs<mlir::DictionaryAttr>(std::to_string(device));
  if (!entry)
    return link;
  auto number = [&](llvm::StringRef name, double fallback) {
    mlir::Attribute attr = entry.get(name);
    if (auto f = mlir::dyn_cast_or_null<mlir::FloatAttr>(attr))
      return f.getValueAsDouble();
    if (auto i = mlir::dyn_cast_or_null<mlir::IntegerAttr>(attr))
      return static_cast<double>(i.getInt());
    return fallback;
  };
  link.fixedNs = number("fixed_ns", link.fixedNs);
  link.bytesPerNs = number("bytes_per_ns", link.bytesPerNs);
  link.feedbackNs = number("feedback_ns", link.feedbackNs);
  link.uncertaintyNs = number("start_uncertainty_ns", link.uncertaintyNs);
  link.slots =
      static_cast<int64_t>(number("slots", static_cast<double>(link.slots)));
  link.slotBytes = static_cast<int64_t>(
      number("slot_bytes", static_cast<double>(link.slotBytes)));
  link.perController = static_cast<bool>(entry.get("per_controller"));
  if (auto name = entry.getAs<mlir::StringAttr>("name"))
    link.name = name.getValue();
  return link;
}

/// Wire bytes of the descriptors in `list`.
inline int64_t payloadBytes(mlir::ArrayAttr list) {
  int64_t bytes = 0;
  for (mlir::Attribute entry : list)
    if (auto desc = parseDescriptor(mlir::cast<mlir::StringAttr>(entry)))
      bytes += desc->wireBytes();
  return bytes;
}

constexpr int64_t kHeaderBytes = sizeof(cudaq_pulse::wire::RequestHeader);

inline int64_t requestBytes(CallableOp callable) {
  return kHeaderBytes + payloadBytes(callable.getArgs());
}

inline int64_t answerBytes(CallableOp callable) {
  return kHeaderBytes + payloadBytes(callable.getResults());
}

/// How long a submission holds the link: at least one cycle.
inline int64_t submitCycles(CallableOp callable, const LinkModel &link,
                            double clockGHz) {
  double ns = link.fixedNs;
  if (link.bytesPerNs > 0.0)
    ns += static_cast<double>(requestBytes(callable)) / link.bytesPerNs;
  return std::max<int64_t>(1, ceilCycles(ns, clockGHz));
}

/// From the end of a submission until its answer is due: the maximum
/// latency (the timeout in timeout mode, or the timeout of the wait that
/// takes the answer), the link's feedback latency and the start uncertainty
/// between sender and taker (`uncertaintyNs`, else the link's).
inline int64_t
budgetCycles(CallableOp callable, const LinkModel &link, double clockGHz,
             std::optional<double> waitTimeoutNs = std::nullopt,
             std::optional<double> uncertaintyNs = std::nullopt) {
  double latency = waitTimeoutNs ? *waitTimeoutNs
                   : callable.getMode() == "timeout"
                       ? callable.getTimeoutNs()->convertToDouble()
                       : callable.getLatencyMaxNs().convertToDouble();
  int64_t answer = ceilCycles(latency, clockGHz);
  int64_t after = ceilCycles(
      link.feedbackNs + uncertaintyNs.value_or(link.uncertaintyNs), clockGHz);
  return answer < INT64_MAX - after ? answer + after : INT64_MAX;
}

/// The most cycles a call takes to send, or from then to its answer: as
/// long as a program lasts.
constexpr int64_t kLongestCall = int64_t(1) << 60;

/// The waits that take `future`, following it into and out of
/// `pulse.schedule_block`s.
inline void waitsOf(mlir::Value future, llvm::SmallVectorImpl<WaitOp> &found) {
  for (mlir::OpOperand &use : future.getUses()) {
    mlir::Operation *user = use.getOwner();
    if (auto wait = mlir::dyn_cast<WaitOp>(user))
      found.push_back(wait);
    else if (auto block = mlir::dyn_cast<pulse::ScheduleBlockOp>(user))
      waitsOf(block.getBody().getArgument(use.getOperandNumber()), found);
    else if (mlir::isa<pulse::YieldOp>(user))
      if (auto block =
              mlir::dyn_cast<pulse::ScheduleBlockOp>(user->getParentOp()))
        waitsOf(block->getResult(use.getOperandNumber()), found);
  }
}

inline llvm::SmallVector<WaitOp, 1> waitsOf(SubmitOp submit) {
  llvm::SmallVector<WaitOp, 1> found;
  waitsOf(submit.getFuture(), found);
  return found;
}

/// Adds to `found` the controllers of the readouts `value` is computed from,
/// each once; false if one is on no known controller.
inline bool readers(mlir::Value value, const pulse::Controllers &controllers,
                    pulse::AllocationTracer &trace,
                    llvm::SmallVectorImpl<int64_t> &found,
                    llvm::DenseSet<mlir::Value> &seen) {
  // The values still to follow, the next one last: an operation's operands
  // in their order, each with all it is computed from before the next.
  llvm::SmallVector<mlir::Value, 16> todo{value};
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    if (mlir::Operation *def = next.getDefiningOp();
        pulse::makesMeasurement(def)) {
      if (next != pulse::measurementOf(def))
        continue;
      mlir::Operation *anchor = pulse::measurementAnchor(def);
      int64_t reader =
          anchor ? controllers.of(anchor->getOperand(0), trace) : -1;
      if (!llvm::is_contained(found, reader))
        found.push_back(reader);
      if (reader < 0)
        return false;
      continue;
    }
    if (mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType, pulse::ToneType,
#if PULSE_COUPLED
                  LinkType, pulse::MoveLineType>(next.getType()) ||
        (pulse::kCoupled && mlir::isa<pulse::CouplingLineType>(next.getType())))
#else
                  LinkType, pulse::MoveLineType>(next.getType()))
#endif
      continue;
    mlir::Operation *def = next.getDefiningOp();
    if (!def || mlir::isa<WaitOp, SubmitOp>(def) || def->getNumRegions())
      continue;
    for (mlir::Value operand : llvm::reverse(def->getOperands()))
      todo.push_back(operand);
  }
  return true;
}

/// The controllers of the pulses that use a value, or of the branches on
/// it, each once; not `known` if one of them is unknown, or the value
/// leaves what can be followed (the controllers then say nothing).
struct Takers {
  llvm::SmallVector<int64_t, 2> controllers;
  bool known = true;
  /// Being followed: its uses are not all done.
  bool open = false;
  /// For a value in a counted loop (see `TakersByValue`): the places the
  /// loop's body yields it at, or of the loop's results it reaches; the
  /// `controllers` are then those it reaches inside the loop.
  llvm::SmallBitVector exits;

  void add(int64_t controller) {
    if (!llvm::is_contained(controllers, controller))
      controllers.push_back(controller);
  }
};

/// The takers of the values followed so far in a function that does not
/// change meanwhile.
///
/// A value a loop carries can go round it once less than the loop runs. A
/// value needs at most as many rounds as the loop carries values to reach
/// all it ever reaches, so only a loop that runs no more times than that
/// is `counted`; in any other a value goes round without a count.
///
/// A value in a counted loop is kept with what it reaches in one round of
/// that loop: the controllers, and the places it is yielded at (`exits`).
/// What it reaches in the rounds the loop has left follows from that of
/// the loop's arguments at those places, round by round until no new place
/// comes up; and what it reaches after the loop from the loop's results at
/// the places reached. So the body of a loop is walked once whatever its
/// trip count and that of the loops around it.
struct TakersByValue {
  /// Whether a line that waited for a value is followed to its next pulse:
  /// the lines a branch on the value hands on, through every sync after
  /// it. Without it the takers are the pulses the value decides alone.
  bool waits = true;
  llvm::DenseMap<mlir::Value, Takers> of;
  /// For a value in a counted loop: what it reaches in all the rounds left
  /// to it, its own being the first.
  llvm::DenseMap<mlir::Value, Takers> whole;
  /// What the argument of a counted loop at a place reaches in all the
  /// rounds of the loop from its first on (by twice the place), or from
  /// its second on (one more).
  llvm::DenseMap<std::pair<mlir::Operation *, unsigned>, Takers> entered;
  /// Per loop looked at: its trip count if it is counted, else -1.
  llvm::DenseMap<mlir::Operation *, int64_t> loops;
  /// Per block looked at: the counted loop next around it, if any, and
  /// whether a counted loop around it never runs.
  struct Level {
    mlir::Operation *loop = nullptr;
    bool dead = false;
  };
  llvm::DenseMap<mlir::Block *, Level> levels;

  int64_t counted(mlir::scf::ForOp loop) {
    auto [known, isNew] = loops.try_emplace(loop.getOperation(), -1);
    if (isNew)
      if (auto trips = pulse::constantTripCount(loop);
          trips && *trips <= static_cast<int64_t>(loop->getNumResults()))
        known->second = *trips;
    return known->second;
  }

  Level levelOf(mlir::Block *block) {
    if (auto known = levels.find(block); known != levels.end())
      return known->second;
    Level level;
    for (mlir::Operation *op = block->getParentOp(); op; op = op->getParentOp())
      if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op))
        if (int64_t trips = counted(loop); trips >= 0) {
          if (!level.loop)
            level.loop = op;
          level.dead |= trips == 0;
        }
    return levels[block] = level;
  }

  /// The counted loop next around the place `value` is defined at.
  mlir::Operation *levelOf(mlir::Value value) {
    return levelOf(value.getParentBlock()).loop;
  }
};

inline bool takersInRound(mlir::Value value,
                          const pulse::Controllers &controllers,
                          pulse::AllocationTracer &trace, TakersByValue &kept);

/// Sets `reached` to what the arguments of the counted loop `loop` at the
/// places `from` reach in `rounds` rounds of it, theirs being the first:
/// the controllers, and as `exits` the places of the results of the loop.
/// False if a use cannot be followed.
inline bool takersInRounds(mlir::scf::ForOp loop,
                           const llvm::SmallBitVector &from, int64_t rounds,
                           const pulse::Controllers &controllers,
                           pulse::AllocationTracer &trace, TakersByValue &kept,
                           Takers &reached) {
  // A place is taken in the earliest round it comes up in, where the most
  // rounds are left to it.
  llvm::SmallBitVector seen = from;
  llvm::SmallVector<unsigned, 8> now(from.set_bits_begin(),
                                     from.set_bits_end()),
      next;
  for (int64_t round = 0; round < rounds && !now.empty(); ++round) {
    next.clear();
    for (unsigned place : now) {
      mlir::Value argument = loop.getRegionIterArg(place);
      if (!takersInRound(argument, controllers, trace, kept))
        return false;
      const Takers &taken = kept.of.find(argument)->second;
      for (int64_t controller : taken.controllers)
        reached.add(controller);
      reached.exits |= taken.exits;
      for (unsigned exit : taken.exits.set_bits())
        if (seen.size() <= exit || !seen.test(exit)) {
          if (seen.size() <= exit)
            seen.resize(loop->getNumResults());
          seen.set(exit);
          next.push_back(exit);
        }
    }
    std::swap(now, next);
  }
  return true;
}

/// As takersInRounds from the one place `place`, kept: for all the rounds
/// of the loop (`fromFirst`), or all but its first.
inline bool takersEntered(mlir::scf::ForOp loop, unsigned place, bool fromFirst,
                          const pulse::Controllers &controllers,
                          pulse::AllocationTracer &trace, TakersByValue &kept,
                          Takers &reached) {
  std::pair<mlir::Operation *, unsigned> key{loop.getOperation(),
                                             2 * place + !fromFirst};
  if (auto known = kept.entered.find(key); known != kept.entered.end()) {
    reached = known->second;
    return reached.known;
  }
  llvm::SmallBitVector from(loop->getNumResults());
  from.set(place);
  reached = {};
  reached.known = takersInRounds(loop, from, kept.counted(loop) - !fromFirst,
                                 controllers, trace, kept, reached);
  kept.entered[key] = reached;
  return reached.known;
}

/// Sets `reached` to what `value`, which is in a counted loop, reaches in
/// the rounds of that loop left to it, its own being the first.
inline bool takersInLoop(mlir::Value value,
                         const pulse::Controllers &controllers,
                         pulse::AllocationTracer &trace, TakersByValue &kept,
                         Takers &reached) {
  if (auto known = kept.whole.find(value); known != kept.whole.end()) {
    reached = known->second;
    return reached.known;
  }
  auto loop = mlir::cast<mlir::scf::ForOp>(kept.levelOf(value));
  reached = {};
  reached.known = takersInRound(value, controllers, trace, kept);
  if (reached.known) {
    const Takers &taken = kept.of.find(value)->second;
    reached.controllers = taken.controllers;
    llvm::SmallBitVector yielded = taken.exits;
    reached.exits = yielded;
    if (yielded.any())
      reached.known = takersInRounds(loop, yielded, kept.counted(loop) - 1,
                                     controllers, trace, kept, reached);
  }
  kept.whole[value] = reached;
  return reached.known;
}

/// Follows `value` to the controllers of the pulses that use it, or of the
/// branches on it, in `kept.of`; false if one of them is unknown, or
/// `value` leaves what can be followed.
///
/// A value is followed through the results of the ops that use it: a
/// branch on an answer gives the lines its arms touch, and a line goes on
/// through every sync and branch after it. That can be as long as the
/// program, so the walk keeps its own stack: per value its uses, and for
/// the use at hand the results still to follow, in the order a recursion
/// would visit them. And the calls of a program share most of it, so each
/// value's takers are kept and followed once for all calls.
///
/// A value a loop carries goes on as the loop written out would take it:
/// one given to an `scf.for` is its body's argument, and one its body
/// yields is the loop's result and, while an iteration follows, the
/// argument of the next one. For a counted loop (see `TakersByValue`) the
/// walk of a value in it ends at the yield, in its round; a value outside
/// takes what goes into the loop with all its rounds, and goes on from the
/// results reached. In any other loop the next iteration may lead back to
/// a value still being followed: the two then reach each other, so they
/// have the same takers. A value that reaches one still being followed
/// (its `root`, the lowest on the stack) is done when its root is, with
/// its root's takers.
inline bool takersInRound(mlir::Value value,
                          const pulse::Controllers &controllers,
                          pulse::AllocationTracer &trace, TakersByValue &kept) {
  llvm::DenseMap<mlir::Value, Takers> &takers = kept.of;
  if (auto old = takers.find(value); old != takers.end())
    return !old->second.open && old->second.known;
  struct Frame {
    mlir::Value value;
    mlir::Value::use_iterator use, end;
    llvm::SmallVector<mlir::Value, 2> results;
    unsigned next = 0;
    Takers taken;
    /// The lowest frame this one reaches: itself, unless a loop leads back.
    size_t root = 0;
    /// Whether a value is, or was, waiting for this frame as its root.
    bool awaited = false;
    /// Where the values done above this frame start in `waiting`.
    size_t waitingFrom = 0;
  };
  llvm::SmallVector<Frame, 8> frames;
  // The values whose uses are done and that reach a frame still open, with
  // that frame: in the order they were done.
  llvm::SmallVector<std::pair<mlir::Value, size_t>, 0> waiting;
  llvm::DenseMap<mlir::Value, size_t> rootOf;
  // Whether a value was followed from a loop's yield to its next
  // iteration with no count of the rounds: only then can the walk come
  // back to a value it is following.
  bool around = false;
  // The counted loop every value followed here is in, if any: a value in
  // one inside it is taken with all its rounds.
  mlir::Operation *level = kept.levelOf(value);
  auto reach = [](const Takers &reached, Takers &into) {
    for (int64_t controller : reached.controllers)
      into.add(controller);
    into.exits |= reached.exits;
  };
  // What `next` reaches goes to the value above it (`from`, if any): at
  // once if it was followed before, else when its own uses are done.
  auto follow = [&](mlir::Value next, Frame *from) {
    auto old = takers.find(next);
    if (old == takers.end()) {
      takers[next].open = true;
      frames.push_back({next,
                        next.use_begin(),
                        next.use_end(),
                        {},
                        0,
                        {},
                        frames.size(),
                        false,
                        waiting.size()});
      return true;
    }
    if (old->second.open) {
      // A value that uses itself, which a block nothing reaches may hold:
      // not followed. Else a loop's body led back to it.
      if (!from || !around)
        return false;
      size_t at = frames.size();
      while (frames[--at].value != next)
        ;
      frames[at].awaited = true;
      from->root = std::min(from->root, at);
      return true;
    }
    reach(old->second, from->taken);
    if (!rootOf.empty())
      if (auto root = rootOf.find(next); root != rootOf.end()) {
        frames[root->second].awaited = true;
        from->root = std::min(from->root, root->second);
      }
    return old->second.known;
  };
  // Every value on the stack, and every one waiting for one of them,
  // reaches the use that cannot be followed.
  auto unknown = [&] {
    for (Frame &frame : frames)
      takers[frame.value] = {{}, false, false, {}};
    for (auto &[waited, root] : waiting)
      takers[waited] = {{}, false, false, {}};
    return false;
  };
  if (!follow(value, nullptr))
    return false;
  while (!frames.empty()) {
    Frame &frame = frames.back();
    // What goes into the counted loop `loop`, `reached` there with all its
    // rounds, goes on from the results of the loop it reaches.
    auto leaves = [&](mlir::Operation *loop, const Takers &reached) {
      for (int64_t controller : reached.controllers)
        frame.taken.add(controller);
      for (unsigned place : reached.exits.set_bits())
        frame.results.push_back(loop->getResult(place));
    };
    if (frame.next < frame.results.size()) {
      // Not `frame` after this: following a value may move the frames.
      mlir::Value result = frame.results[frame.next++];
      TakersByValue::Level in = kept.levelOf(result.getParentBlock());
      if (in.dead)
        continue;
      if (in.loop != level) {
        Takers reached;
        if (!takersInLoop(result, controllers, trace, kept, reached))
          return unknown();
        leaves(in.loop, reached);
        continue;
      }
      if (!follow(result, &frame))
        return unknown();
      continue;
    }
    if (frame.use == frame.end) {
      Takers taken = std::move(frame.taken);
      mlir::Value done = frame.value;
      size_t at = frames.size() - 1, root = frame.root,
             from = frame.waitingFrom;
      bool awaited = frame.awaited;
      frames.pop_back();
      if (!frames.empty())
        reach(taken, frames.back().taken);
      if (root < at) {
        // Done with its root: so are the values that waited for it.
        frames.back().root = std::min(frames.back().root, root);
        frames[root].awaited = true;
        if (awaited)
          for (size_t k = from; k < waiting.size(); ++k)
            if (waiting[k].second == at)
              rootOf[waiting[k].first] = waiting[k].second = root;
        waiting.emplace_back(done, root);
        rootOf[done] = root;
        takers[done] = std::move(taken);
        continue;
      }
      if (awaited) {
        // All above it that waited for it have what it has.
        size_t left = from;
        for (size_t k = from; k < waiting.size(); ++k) {
          if (waiting[k].second != at) {
            waiting[left++] = waiting[k];
            continue;
          }
          takers[waiting[k].first] = taken;
          rootOf.erase(waiting[k].first);
        }
        waiting.truncate(left);
      }
      takers[done] = std::move(taken);
      continue;
    }
    mlir::OpOperand &use = *frame.use++;
    frame.results.clear();
    frame.next = 0;
    mlir::Operation *user = use.getOwner();
    // A use in a loop that never runs is none.
    if (kept.levelOf(user->getBlock()).dead)
      continue;
    auto pulse = [&](mlir::Operation *op) {
      int64_t taker = controllers.of(op->getOperand(0), trace);
      frame.taken.add(taker);
      return taker >= 0;
    };
    auto goesOn = [&](mlir::Value result) { frame.results.push_back(result); };
#if PULSE_COUPLED
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp>(user) ||
        (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(user))) {
#else
    if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                       pulse::WaitOp>(user)) {
#endif
      if (!pulse(user))
        return unknown();
    } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(user)) {
      bool known = true;
      branch->walk([&](mlir::Operation *inner) {
        if (!known)
          return;
        // A sync in an arm is no use of the value: every line leaves the
        // branch at the later of its arms' ends, whichever arm is taken
        // (a wait whose end only a run tells cannot be in an arm).
#if PULSE_COUPLED
        if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                           pulse::WaitOp>(inner) ||
            (pulse::kCoupled && mlir::isa<pulse::DriveBasebandOp>(inner)))
#else
        if (pulse::isOneOf<pulse::DriveOp, pulse::ReadoutOp, pulse::ProbeOp,
                           pulse::WaitOp>(inner))
#endif
          known = pulse(inner);
      });
      if (!known)
        return unknown();
      // What the branch hands on is decided by the value: a tone an arm
      // shifts, a measurement an arm takes, a number an arm sets. Not so
      // the lines: they waited for the value, their next pulses start by
      // it, at a cycle that does not depend on the arm taken.
      for (mlir::Value result : branch.getResults())
        if (kept.waits ||
            !mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                       pulse::MoveLineType>(result.getType()))
          goesOn(result);
    } else if (mlir::isa<mlir::scf::YieldOp>(user)) {
      mlir::Operation *parent = user->getParentOp();
      unsigned place = use.getOperandNumber();
      if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(parent)) {
        goesOn(branch->getResult(place));
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(parent)) {
        int64_t trips = kept.counted(loop);
        if (trips < 0) {
          goesOn(loop->getResult(place));
          goesOn(loop.getRegionIterArg(place));
          around = true;
        } else if (level == parent) {
          // The end of its round: what follows is taken from the place.
          if (frame.taken.exits.size() <= place)
            frame.taken.exits.resize(loop->getNumResults());
          frame.taken.exits.set(place);
        } else {
          // A value from outside the loop, yielded in every round of it:
          // the loop's result, and its argument from the second round on.
          goesOn(loop->getResult(place));
          Takers reached;
          if (!takersEntered(loop, place, false, controllers, trace, kept,
                             reached))
            return unknown();
          leaves(parent, reached);
        }
      } else {
        return unknown();
      }
    } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
      // Its bounds and step are no value of the program's.
      unsigned first = loop.getNumControlOperands();
      if (use.getOperandNumber() < first)
        return unknown();
      unsigned place = use.getOperandNumber() - first;
      int64_t trips = kept.counted(loop);
      if (trips < 0) {
        goesOn(loop.getRegionIterArg(place));
      } else if (trips == 0) {
        // A loop that does not run hands it on as it is.
        goesOn(loop->getResult(place));
      } else {
        Takers reached;
        if (!takersEntered(loop, place, true, controllers, trace, kept,
                           reached))
          return unknown();
        leaves(user, reached);
      }
    } else if (user->getNumRegions() || user->getNumResults() == 0 ||
               mlir::isa<SubmitOp>(user)) {
      return unknown();
    } else {
      llvm::for_each(user->getResults(), goesOn);
    }
  }
  return true;
}

/// Adds to `found` the controllers of the pulses that use `value`, or of
/// the branches on it, each once; false if one of them is unknown, or
/// `value` leaves what can be followed. A value in loops is in the first
/// round of each, where it reaches the most.
inline bool takers(mlir::Value value, const pulse::Controllers &controllers,
                   pulse::AllocationTracer &trace,
                   llvm::SmallVectorImpl<int64_t> &found, TakersByValue &kept) {
  auto add = [&](const Takers &reached) {
    for (int64_t controller : reached.controllers)
      if (!llvm::is_contained(found, controller))
        found.push_back(controller);
  };
  // The value, and the results of the counted loops around it that it
  // reaches.
  llvm::SmallVector<mlir::Value, 4> todo{value};
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    TakersByValue::Level in = kept.levelOf(next.getParentBlock());
    if (in.dead)
      continue;
    if (!in.loop) {
      if (!takersInRound(next, controllers, trace, kept))
        return false;
      add(kept.of.find(next)->second);
      continue;
    }
    Takers reached;
    if (!takersInLoop(next, controllers, trace, kept, reached))
      return false;
    add(reached);
    for (unsigned place : reached.exits.set_bits())
      todo.push_back(in.loop->getResult(place));
  }
  return true;
}

/// The takers of the answers of a function's calls, while it does not
/// change: by the pulses an answer decides and the lines that waited for
/// it, and by the pulses it decides alone.
///
/// A call over a link shared by the controllers, due at a cycle known when
/// compiling, is budgeted with every controller that waits for its answer.
/// A call over a link with an instance per controller runs on the
/// controller that uses its answer: the one that plays what the answer
/// decides. A line that only waited for an answer starts at a cycle that
/// does not depend on what the answer is, so a sync of it with another
/// controller's lines hands that controller nothing of the call. When the
/// wait ends at a time only a run tells (an answer taken when it comes),
/// the other controller has to learn when, not what: the schedule holds
/// its lines until it can (the scheduler's run-time waits), and the call
/// is again used where its answer decides, over either kind of link.
struct CallTakers {
  TakersByValue waiting;
  TakersByValue deciding;

  CallTakers() { deciding.waits = false; }
};

/// The timeout of the wait that takes the answer of `submit`, if it has one.
/// Kept out of line: inlined where the budgets are set it costs more.
LLVM_ATTRIBUTE_NOINLINE inline std::optional<double>
waitTimeoutNs(SubmitOp submit) {
  for (WaitOp wait : waitsOf(submit))
    if (auto timeout = wait.getTimeoutNs())
      return timeout->convertToDouble();
  return std::nullopt;
}

/// Whether the answer of a call of `callable` over `link` is used where
/// it decides a pulse only (see `CallTakers`): over a link with an instance
/// per controller, and, on several controllers, when it is taken when it
/// comes. The mode is read only on several controllers over a shared link.
inline bool usedWhereItDecides(CallableOp callable, const LinkModel &link,
                               const pulse::Controllers &controllers) {
  return link.perController ||
         (controllers.count() > 1 && callable.getMode() == "blocking");
}

/// The controllers that send the request of `submit` (`senders`) and take
/// its answer (`users`); false if one of them is not known. `takers`: one
/// for all the calls of a function, while it does not change; `deciding`:
/// whether the users are those of the pulses the answer decides alone (see
/// `CallTakers`).
inline bool callEnds(SubmitOp submit, const pulse::Controllers &controllers,
                     pulse::AllocationTracer &trace,
                     llvm::SmallVectorImpl<int64_t> &senders,
                     llvm::SmallVectorImpl<int64_t> &users, CallTakers &takers,
                     bool deciding) {
  llvm::DenseSet<mlir::Value> seen;
  for (mlir::Value operand : submit->getOperands())
    if (!readers(operand, controllers, trace, senders, seen))
      return false;
  TakersByValue &kept = deciding ? takers.deciding : takers.waiting;
  for (WaitOp wait : waitsOf(submit))
    for (mlir::Value value : wait.getValues())
      if (!classical::takers(value, controllers, trace, users, kept))
        return false;
  return true;
}

/// On several controllers, the start uncertainty between the controllers
/// that send the request of `submit` and take its answer, in ns: none when
/// one controller does both. Empty when they are not known. `takers` and
/// `deciding`: as for callEnds. An answer that is used where it decides
/// and decides no pulse (a branch on it that only syncs, or shifts a tone
/// nothing drives afterwards) is taken, over a shared `link`, by the lines
/// that waited for it. Over a link with an instance per controller it
/// reaches the controller that runs the call only, so a controller that
/// waited for it adds nothing: the schedule holds that controller's next
/// pulse until it can know the wait ended.
inline std::optional<double>
callUncertaintyNs(SubmitOp submit, const pulse::Controllers &controllers,
                  pulse::AllocationTracer &trace, CallTakers &takers,
                  bool deciding, const LinkModel &link) {
  if (!controllers.enabled())
    return std::nullopt;
  llvm::SmallVector<int64_t, 2> senders, users;
  if (!callEnds(submit, controllers, trace, senders, users, takers, deciding) ||
      senders.empty())
    return std::nullopt;
  if (users.empty() && deciding && !link.perController) {
    senders.clear();
    if (!callEnds(submit, controllers, trace, senders, users, takers,
                  /*deciding=*/false))
      return std::nullopt;
  }
  if (users.empty())
    return std::nullopt;
  double most = 0.0;
  for (int64_t sender : senders)
    for (int64_t user : users)
      if (sender != user)
        most = std::max(most, controllers.uncertainty(sender) +
                                  controllers.uncertainty(user));
  return most;
}

inline double moduleClockGHz(mlir::ModuleOp module) {
  return pulse::clockGHz(module);
}

/// Whether `module` declares any classical function: only then can it hold
/// classical calls. Looks at top-level ops only.
inline bool declaresClassicalCalls(mlir::ModuleOp module) {
  for (mlir::Operation &op : *module.getBody())
    if (mlir::isa<CallableOp>(op))
      return true;
  return false;
}

inline constexpr const char *kTimelineAttr = "classical.timeline";
inline constexpr const char *kInstanceAttr = "classical.instance";
/// On a request placed forward, the cycles it waited for the timestep every
/// controller shares (none for 0), in the first round of the loops around
/// it: the reaction check names them.
inline constexpr const char *kGridWaitAttr = "classical.grid_wait_cycles";

/// On several controllers, the controller whose instance of a per-controller
/// link runs each call of `function` over one: the controller that sends its
/// measurements and takes its answer. A call that is not due at a known
/// cycle and has neither (it sends no measurement and decides no pulse)
/// runs on the controller whose lines waited for it, when they are of one.
/// A link with a call whose controllers are not known, or that has none,
/// keeps one set of slots for all its calls (they get no entry). Fails,
/// with an error on the call, when a call uses several controllers.
inline mlir::LogicalResult
callInstances(mlir::func::FuncOp function, mlir::ModuleOp module,
              mlir::SymbolTable &symbols, const pulse::Controllers &controllers,
              pulse::AllocationTracer &trace, CallTakers &takers,
              llvm::DenseMap<mlir::Operation *, int64_t> &found) {
  auto links = module->getAttrOfType<mlir::DictionaryAttr>("classical.links");
  if (!controllers.enabled() || !links ||
      llvm::none_of(links, [](mlir::NamedAttribute entry) {
        auto link = mlir::dyn_cast<mlir::DictionaryAttr>(entry.getValue());
        return link && link.get("per_controller");
      }))
    return mlir::success();
  std::map<int64_t, bool> pooled;
  std::vector<std::tuple<mlir::Operation *, int64_t, int64_t>> calls;
  bool failed = false;
  function.walk([&](SubmitOp submit) {
    auto callable =
        symbols.lookup<CallableOp>(submit.getCalleeAttr().getAttr());
    if (!callable)
      return;
    int64_t device = callable.getDevice();
    LinkModel link = linkModel(module, device);
    if (!link.perController)
      return;
    llvm::SmallVector<int64_t, 2> ends, users;
    // Over a link with an instance per controller: used where it decides.
    bool known = callEnds(submit, controllers, trace, ends, users, takers,
                          /*deciding=*/true);
    ends.append(users.begin(), users.end());
    llvm::sort(ends);
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    if (known && ends.empty() &&
        (callable.getMode() != "bounded" || waitTimeoutNs(submit))) {
      // It sends no measurement and decides no pulse: it runs on the
      // controller whose lines waited for it, if they are of one.
      llvm::SmallVector<int64_t, 2> none, waited;
      if (callEnds(submit, controllers, trace, none, waited, takers,
                   /*deciding=*/false)) {
        llvm::sort(waited);
        waited.erase(std::unique(waited.begin(), waited.end()), waited.end());
        if (none.empty() && waited.size() == 1)
          ends.push_back(waited.front());
      }
    }
    bool &pool = pooled[device];
    if (!known || ends.empty()) {
      pool = true;
      return;
    }
    if (ends.size() > 1) {
      auto diag = submit.emitError("the call of '")
                  << submit.getCallee() << "' over link '" << link.name
                  << "', which has one instance per controller, uses ";
      for (auto [k, c] : llvm::enumerate(ends))
        diag << (k == 0                 ? ""
                 : k + 1 == ends.size() ? " and "
                                        : ", ")
             << "controllers[" << c << "]";
      diag << "; a call over it runs on one controller: play its "
              "measurements and the pulses that use its answer on one "
              "controller, or make the link shared (drop per_controller)";
      failed = true;
      return;
    }
    calls.emplace_back(submit, device, ends.front());
  });
  if (failed)
    return mlir::failure();
  for (auto [op, device, instance] : calls)
    if (!pooled[device])
      found[op] = instance;
  return mlir::success();
}

/// Write the timing attributes of every call in `function` (see the file
/// comment). Returns false if `function` makes no call; fails when a call
/// over a per-controller link uses several controllers, or takes longer to
/// send or to answer than a program lasts.
inline mlir::FailureOr<bool>
annotateClassicalCalls(mlir::func::FuncOp function) {
  auto module = function->getParentOfType<mlir::ModuleOp>();
  if (!module || !declaresClassicalCalls(module))
    return false;
  double clock = moduleClockGHz(module);
  mlir::SymbolTable symbols(module);
  mlir::Builder b(function.getContext());
  pulse::Controllers controllers(module);
  pulse::AllocationTracer trace;
  llvm::DenseMap<mlir::Operation *, int64_t> instances;
  // Setting attributes below changes no use, so one table serves all calls.
  CallTakers takers;
  if (mlir::failed(callInstances(function, module, symbols, controllers, trace,
                                 takers, instances)))
    return mlir::failure();
  bool any = false, failed = false;
  // Every name interned and every link read once, not once per call: each
  // interning is a lookup in the context's uniquer.
  mlir::MLIRContext *context = function.getContext();
  auto name = [&](llvm::StringRef text) {
    return mlir::StringAttr::get(context, text);
  };
  mlir::StringAttr submitName = name("classical.submit_cycles"),
                   budgetName = name("classical.budget_cycles"),
                   deviceName = name("classical.device"),
                   inFlightName = name("classical.slots"),
                   eagerName = name("classical.eager"),
                   blockingName = name("classical.blocking"),
                   instanceName = name(kInstanceAttr),
                   timelineName = name(kTimelineAttr);
  std::map<int64_t, LinkModel> links;
  auto linkOf = [&](int64_t device) -> const LinkModel & {
    auto [it, inserted] = links.try_emplace(device);
    if (inserted)
      it->second = linkModel(module, device);
    return it->second;
  };
  // Sets an i64 attribute, without making one when it holds the value.
  auto setInt = [&](mlir::NamedAttrList &attrs, mlir::StringAttr key,
                    int64_t value) {
    auto old = mlir::dyn_cast_or_null<mlir::IntegerAttr>(attrs.get(key));
    if (!old || old.getType() != b.getI64Type() || old.getInt() != value)
      attrs.set(key, b.getI64IntegerAttr(value));
  };
  auto calleeOf = [&](mlir::FlatSymbolRefAttr callee) {
    return symbols.lookup<CallableOp>(callee.getAttr());
  };
  // The timelines on each link (and instance), for the submissions that
  // have one.
  using Slots = std::pair<int64_t, int64_t>;
  std::vector<std::tuple<mlir::Operation *, int64_t, Slots>> shared;
  std::map<Slots, std::vector<int64_t>> timelines;
  function.walk([&](mlir::Operation *op) {
    if (auto submit = mlir::dyn_cast<SubmitOp>(op)) {
      auto callable = calleeOf(submit.getCalleeAttr());
      if (!callable)
        return;
      any = true;
      const LinkModel &link = linkOf(callable.getDevice());
      auto instance = instances.find(op);
      Slots slots{callable.getDevice(),
                  instance == instances.end() ? -1 : instance->second};
      mlir::NamedAttrList attrs(op->getDiscardableAttrDictionary());
      int64_t send = submitCycles(callable, link, clock);
      std::optional<double> timeout = waitTimeoutNs(submit);
      int64_t budget = budgetCycles(
          callable, link, clock, timeout,
          callUncertaintyNs(submit, controllers, trace, takers,
                            usedWhereItDecides(callable, link, controllers),
                            link));
      if (send > kLongestCall || budget > kLongestCall) {
        submit.emitError("the call of '")
            << submit.getCallee() << "' takes more than 2**60 cycles to "
            << (send > kLongestCall ? "send" : "answer")
            << ", longer than a program lasts";
        failed = true;
        return;
      }
      setInt(attrs, submitName, send);
      setInt(attrs, budgetName, budget);
      setInt(attrs, deviceName, callable.getDevice());
      setInt(attrs, inFlightName, link.slots);
      if (callable.getSubmit() == "eager")
        attrs.set(eagerName, b.getUnitAttr());
      else
        attrs.erase(eagerName);
      if (slots.second >= 0) {
        setInt(attrs, instanceName, slots.second);
        for (WaitOp wait : waitsOf(submit)) {
          mlir::NamedAttrList waitAttrs(wait->getDiscardableAttrDictionary());
          setInt(waitAttrs, instanceName, slots.second);
          wait->setDiscardableAttrs(waitAttrs.getDictionary(context));
        }
      } else {
        attrs.erase(instanceName);
      }
      if (auto timeline = attrs.get(timelineName)) {
        int64_t t = mlir::cast<mlir::IntegerAttr>(timeline).getInt();
        shared.emplace_back(op, t, slots);
        timelines[slots].push_back(t);
      }
      op->setDiscardableAttrs(attrs.getDictionary(context));
    } else if (auto wait = mlir::dyn_cast<WaitOp>(op)) {
      auto callable = calleeOf(wait.getCalleeAttr());
      if (!callable)
        return;
      any = true;
      mlir::NamedAttrList attrs(op->getDiscardableAttrDictionary());
      setInt(attrs, deviceName, callable.getDevice());
      if (callable.getMode() == "blocking")
        attrs.set(blockingName, b.getUnitAttr());
      op->setDiscardableAttrs(attrs.getDictionary(context));
    }
  });
  if (failed)
    return mlir::failure();
  // A link that T timelines use gives each its share of the slots, the
  // first ones one more when they do not divide evenly. A timeline sends one
  // request at a time, so each is sent at most after one pending send of
  // every other timeline: it holds the link for its own send and T - 1 of
  // the link's longest.
  auto cyclesOf = [&](mlir::Operation *op) {
    return mlir::cast<mlir::IntegerAttr>(op->getDiscardableAttr(submitName))
        .getInt();
  };
  std::map<Slots, int64_t> longest;
  for (auto [op, t, slots] : shared) {
    int64_t &most = longest[slots];
    most = std::max(most, cyclesOf(op));
  }
  for (auto &[slots, list] : timelines) {
    std::sort(list.begin(), list.end());
    list.erase(std::unique(list.begin(), list.end()), list.end());
  }
  for (auto [op, t, key] : shared) {
    const std::vector<int64_t> &list = timelines[key];
    auto count = static_cast<int64_t>(list.size());
    if (count <= 1)
      continue;
    auto rank = static_cast<int64_t>(
        std::lower_bound(list.begin(), list.end(), t) - list.begin());
    int64_t slots = linkOf(key.first).slots;
    int64_t share = slots / count + (rank < slots % count ? 1 : 0);
    int64_t send = cyclesOf(op) + (count - 1) * longest[key];
    mlir::NamedAttrList attrs(op->getDiscardableAttrDictionary());
    setInt(attrs, submitName, send);
    setInt(attrs, inFlightName, std::max<int64_t>(1, share));
    op->setDiscardableAttrs(attrs.getDictionary(context));
  }
  return any;
}

/// Why a wait cannot be in a `pulse.schedule_block`, which is placed whole:
/// the verifier and the scheduler, which may run without it, both say so.
inline constexpr const char *kVariableWaitInBlock =
    "a variable wait cannot be inside a pulse.schedule_block, whose length "
    "is fixed; call the kernel without schedule= or move the wait out of it";
inline constexpr const char *kBlockingWaitInBlock =
    "a blocking wait cannot be inside a pulse.schedule_block, whose length "
    "is fixed; return the future from the kernel and take the answer after "
    "it returns, or call the kernel without schedule=";

/// A controller that plays nothing while a call is out (`blocks_on_calls`
/// in the module's control system, see pulse::blocksOnCalls): each call
/// holds every line from its submission until its answer is due. On several
/// controllers, a call holds the lines of each of those that issues it,
/// reads a measurement it sends or plays an op that uses its answer.
inline constexpr const char *kBlockingCallInBlock =
    "the controller blocks on calls, holding every line while one is out, "
    "which a pulse.schedule_block, placed whole, cannot; call the kernel "
    "without schedule=, or compile with flatten_schedules=True";

inline int64_t intAttr(mlir::Operation *op, llvm::StringRef name,
                       int64_t fallback = 0) {
  if (auto attr = op->getAttrOfType<mlir::IntegerAttr>(name))
    return attr.getInt();
  return fallback;
}

/// intAttr() of a discardable attribute by its interned name.
inline int64_t intAttr(mlir::Operation *op, mlir::StringAttr name,
                       int64_t fallback = 0) {
  if (auto attr = mlir::dyn_cast_or_null<mlir::IntegerAttr>(
          op->getDiscardableAttr(name)))
    return attr.getInt();
  return fallback;
}

PULSE_VARIANT_CLOSE
} // namespace classical
