// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControlSystemAttributes.h"
#include "FloatChars.h"

#include "Diagnostics.h"
#include "Module.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>
#include <system_error>
#include <tuple>

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
// clang-format on

namespace cudaq_pulse {
namespace {

int64_t nonnegativeCycles(double value, const char *what) {
  // 2^63 is the first double above the signed range.
  if (!(0 <= value && value < 0x1p63))
    throw std::invalid_argument(std::string(what) +
                                " does not fit in signed 64-bit cycles");
  return static_cast<int64_t>(value);
}

std::string durationText(double ns) {
  std::array<char, 64> text;
  auto written = decimalChars(text.data(), text.data() + text.size(), ns,
                              std::chars_format::general, 6);
  if (written.ec != std::errc{})
    throw std::invalid_argument("cannot format the controller duration limit");
  return std::string(text.data(), written.ptr) + " ns";
}

mlir::ArrayAttr programLimits(mlir::Builder &builder,
                              const ControlSystemInputs &inputs) {
  std::map<int64_t, const ControlProgramLimitInput *> ordered;
  for (const auto &limit : inputs.programLimits) {
    if (limit.controller < 0 ||
        !ordered.try_emplace(limit.controller, &limit).second)
      throw std::invalid_argument(
          "invalid or duplicate program limit controller");
  }

  llvm::SmallVector<mlir::Attribute> limits;
  for (const auto &[controller, limit] : ordered) {
    if (!std::isfinite(limit->durationNs) || limit->durationNs < 0.0)
      throw std::invalid_argument("invalid controller duration limit");
    const double scaled = limit->durationNs * inputs.clockGHz;
    int64_t cycles = nonnegativeCycles(std::floor(scaled + 1.0e-9),
                                       "the controller duration limit");
    limits.push_back(builder.getDictionaryAttr({
        builder.getNamedAttr("controller",
                             builder.getI64IntegerAttr(controller)),
        builder.getNamedAttr(
            "cycles", builder.getI64IntegerAttr(std::max<int64_t>(1, cycles))),
        builder.getNamedAttr("name", builder.getStringAttr(limit->name)),
        builder.getNamedAttr(
            "duration", builder.getStringAttr(durationText(limit->durationNs))),
    }));
  }
  return builder.getArrayAttr(limits);
}

mlir::DictionaryAttr classicalLinks(mlir::Builder &builder,
                                    const ControlSystemInputs &inputs) {
  std::map<int64_t, const ControlLinkInput *> byId;
  for (const auto &link : inputs.links)
    if (link.id < 0 || !byId.try_emplace(link.id, &link).second)
      throw std::invalid_argument("invalid or duplicate classical link id");
  std::set<int64_t> used(inputs.usedLinks.begin(), inputs.usedLinks.end());
  llvm::SmallVector<mlir::NamedAttribute> links;
  for (int64_t id : used) {
    if (id < 0)
      throw std::invalid_argument("classical link ids are nonnegative");
    ControlLinkInput unlisted{};
    unlisted.id = id;
    const auto found = byId.find(id);
    const auto &link = found == byId.end() ? unlisted : *found->second;
    if (link.slots < 1 || link.slotBytes <= 24)
      throw std::invalid_argument("invalid classical link slot count or size");
    llvm::SmallVector<mlir::NamedAttribute> fields;
    auto addTime = [&](llvm::StringRef name, double value) {
      if (!std::isfinite(value) || value < 0.0)
        throw std::invalid_argument(
            "a classical link cost must be finite and nonnegative");
      fields.push_back(
          builder.getNamedAttr(name, builder.getF64FloatAttr(value)));
    };
    addTime("fixed_ns", link.fixedNs);
    addTime("bytes_per_ns", link.bytesPerNs);
    addTime("feedback_ns", link.feedbackNs);
    if (link.startUncertaintyNs != 0.0)
      addTime("start_uncertainty_ns", link.startUncertaintyNs);
    fields.push_back(
        builder.getNamedAttr("slots", builder.getI64IntegerAttr(link.slots)));
    fields.push_back(builder.getNamedAttr(
        "slot_bytes", builder.getI64IntegerAttr(link.slotBytes)));
    if (link.perController) {
      fields.push_back(
          builder.getNamedAttr("per_controller", builder.getUnitAttr()));
      fields.push_back(
          builder.getNamedAttr("name", builder.getStringAttr(link.name)));
    }
    links.push_back(builder.getNamedAttr(std::to_string(id),
                                         builder.getDictionaryAttr(fields)));
  }
  return builder.getDictionaryAttr(links);
}

pulse::ControlSystemAttr pulseControlSystem(mlir::ModuleOp module,
                                            const ControlSystemInputs &inputs) {
  auto *context = module.getContext();
  const auto period = pulse::ControlSystemAttr::periodFs(inputs.clockGHz);
  if (!period)
    throw std::invalid_argument(
        "control system clock has no exact period in femtoseconds");

  DiagnosticCollector diagnostics(context);
  auto emitError = [&] { return mlir::emitError(module.getLoc()); };
  auto lines = inputs.lines;
  llvm::sort(lines, [](const ControlLineInput &a, const ControlLineInput &b) {
    return std::tie(a.readout, a.qudit) < std::tie(b.readout, b.qudit);
  });
  llvm::SmallVector<pulse::LineAttr> lineAttrs;
  for (const auto &line : lines) {
    int64_t fine = 0;
    if (line.readout && line.fineDelayNs > 0.0) {
      const double scaled = line.fineDelayNs * inputs.clockGHz;
      fine = nonnegativeCycles(std::ceil(scaled - 1.0e-9),
                               "the readout fine delay");
    }
    auto kind =
        line.readout ? pulse::LineKind::Readout : pulse::LineKind::Drive;
    auto attr = pulse::LineAttr::getChecked(emitError, context, kind,
                                            {line.qudit}, int64_t{1},
                                            line.delayCycles, line.owner, fine);
    if (!attr)
      diagnostics.fail("invalid control-system line");
    lineAttrs.push_back(attr);
  }

  llvm::SmallVector<pulse::ControllerAttr> controllerAttrs;
  auto addController = [&](const ControlControllerInput &row) {
    auto peers = row.peerLatencies;
    llvm::sort(peers);
    auto attr = pulse::ControllerAttr::getChecked(
        emitError, context, row.gridCycles, row.clockRatioNumerator,
        row.clockRatioDenominator, row.feedbackLatencyCycles,
        row.peerLatency.value_or(0),
        llvm::ArrayRef<std::pair<int64_t, int64_t>>(peers),
        row.peerLatency.has_value(), row.startUncertaintyCycles,
        row.persistentFrames, row.blocksOnCalls,
        inputs.maxDurationCycles.value_or(0), row.loopExitCycles);
    if (!attr)
      diagnostics.fail("invalid control-system controller");
    controllerAttrs.push_back(attr);
  };
  for (const auto &controller : inputs.controllers)
    addController(controller);
  if (controllerAttrs.empty() && inputs.maxDurationCycles)
    addController(ControlControllerInput{});

  auto attr = pulse::ControlSystemAttr::getChecked(
      emitError, context, period->first, period->second,
      llvm::ArrayRef<pulse::LineAttr>(lineAttrs),
      llvm::ArrayRef<pulse::ControllerAttr>(controllerAttrs));
  if (!attr)
    diagnostics.fail("invalid pulse.control_system");
  return attr;
}

} // namespace

void applyControlSystemAttributes(mlir::ModuleOp module,
                                  const ControlSystemInputs &inputs) {
  const bool hasPulse = !inputs.lines.empty() || !inputs.controllers.empty() ||
                        inputs.maxDurationCycles.has_value();
  if ((hasPulse || !inputs.programLimits.empty()) &&
      (!std::isfinite(inputs.clockGHz) || inputs.clockGHz <= 0.0))
    throw std::invalid_argument("the control-system clock must be positive");
  mlir::Builder builder(module.getContext());
  llvm::SmallVector<mlir::NamedAttribute, 5> entries;
  if (!inputs.usedLinks.empty())
    entries.push_back(builder.getNamedAttr("classical.links",
                                           classicalLinks(builder, inputs)));
  if (!inputs.programLimits.empty())
    entries.push_back(builder.getNamedAttr("pulse.program_limits",
                                           programLimits(builder, inputs)));
  if (hasPulse)
    entries.push_back(builder.getNamedAttr("pulse.control_system",
                                           pulseControlSystem(module, inputs)));
  // The scheduler rounds readout fine delays to cycles. Export needs the
  // original hardware delay in nanoseconds for both drive and readout lines.
  llvm::SmallVector<mlir::NamedAttribute> fineDelays;
  if (inputs.preserveFineDelayNs) {
    for (const auto &line : inputs.lines) {
      if (line.fineDelayNs <= 0.0)
        continue;
      if (!std::isfinite(line.fineDelayNs))
        throw std::invalid_argument("the controller fine delay must be finite");
      fineDelays.push_back(
          builder.getNamedAttr(controllerFineDelayKey(line.readout, line.qudit),
                               builder.getF64FloatAttr(line.fineDelayNs)));
    }
    if (!fineDelays.empty())
      entries.push_back(builder.getNamedAttr(
          kControllerFineDelaysAttr, builder.getDictionaryAttr(fineDelays)));
  }
  const auto &tolerances = inputs.unclockedAlignmentTolerances;
  if (tolerances && !tolerances->empty()) {
    if (tolerances->size() < 2 ||
        tolerances->size() != inputs.controllers.size() ||
        llvm::any_of(*tolerances, [](int64_t cycles) { return cycles < 0; }))
      throw std::invalid_argument("invalid unclocked alignment tolerances");
    entries.push_back(builder.getNamedAttr(
        kUnclockedAlignmentAttr, builder.getDenseI64ArrayAttr(*tolerances)));
  }
  const auto &refusals = inputs.outcomeForwardingRefusals;
  if (refusals && !refusals->empty()) {
    llvm::SmallVector<mlir::Attribute> labels(inputs.controllers.size(),
                                              builder.getUnitAttr());
    for (const auto &[controller, name] : *refusals) {
      if (controller < 0 || static_cast<size_t>(controller) >= labels.size() ||
          mlir::isa<mlir::StringAttr>(labels[controller]))
        throw std::invalid_argument(
            "invalid or duplicate controller that refuses outcome forwarding");
      labels[controller] = builder.getStringAttr(name);
    }
    entries.push_back(builder.getNamedAttr(kOutcomeForwardingRefusalsAttr,
                                           builder.getArrayAttr(labels)));
  }
  mergeModuleAttributes(module, builder.getDictionaryAttr(entries));
  if (inputs.preserveFineDelayNs && hasPulse && fineDelays.empty())
    module->removeAttr(kControllerFineDelaysAttr);
  if (tolerances && tolerances->empty())
    module->removeAttr(kUnclockedAlignmentAttr);
  if (refusals && refusals->empty())
    module->removeAttr(kOutcomeForwardingRefusalsAttr);
}

} // namespace cudaq_pulse
