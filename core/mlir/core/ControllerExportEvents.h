// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CONTROLLEREXPORTEVENTS_H
#define CUDAQ_PULSE_CORE_CONTROLLEREXPORTEVENTS_H

#include "ControllerExportWaveforms.h"

#include "llvm/ADT/SmallVector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <type_traits>

namespace cudaq_pulse::controller_export {

struct UnknownTone {
  std::string kind;
  int64_t line;
  std::optional<int64_t> start;
};

struct ExportedEvents {
  Value::Array events;
  Value::Array finalFrames;
  Value runtimeTones = Value::Object{};
  std::array<std::optional<UnknownTone>, 2> firstUnknown;
};

struct CompactProgram : ExportedEvents {
  WaveformTable waveforms;
};

class Unsupported : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

inline Value::Array integers(const std::vector<int64_t> &values) {
  Value::Array out;
  out.reserve(values.size());
  for (auto value : values)
    out.emplace_back(value);
  return out;
}

inline Value optionalInteger(std::optional<int64_t> value) {
  return value ? Value(*value) : Value();
}

inline Value numberOrNull(double value) {
  return std::isnan(value) ? Value() : Value(value);
}

/// Some numeric expression operands were first represented as %.17g text.
inline Value expressionNumber(double value) {
  if (std::isfinite(value) && value == std::trunc(value) &&
      std::fabs(value) < 1e17)
    return Value(static_cast<int64_t>(value));
  return Value(value);
}

/// Read controller events from an already-locked native walk. The binding
/// can reuse the walk and its cached loop choice for compact exports.
template <typename Walk, typename Waveforms>
class ExportEvents {
  using Record = typename std::remove_cvref_t<
      decltype(std::declval<Walk>().result)>::value_type;
  using Expression = typename Walk::Expression;
  using Condition = typename Walk::Condition;
  using Update = typename Walk::FrameUpdate;
  using Known = typename Walk::Known;
  using Operands = std::vector<std::tuple<int64_t, int64_t, int32_t>>;

public:
  ExportEvents(Walk &walk, const Waveforms &waveforms)
      : walk(walk), waveforms(waveforms), made(waveforms.distinct.size()) {}

  CompactProgram build(const std::vector<ControllerLine> &lines,
                       std::span<const int64_t> slots) {
    size_t at = 0;
    out.events = range(at, walk.result.size());
    out.waveforms.inlineRuntimeOperands(out.events);
    finishFrames(out, lines, slots);
    return std::move(out);
  }

  ExportedEvents buildFlat(const std::vector<ControllerLine> &lines,
                           std::optional<SampleRatio> rate) {
    flat = true;
    flatWaveforms.resize(waveforms.distinct.size());
    ExportedEvents flatProgram;
    flatProgram.events.reserve(walk.result.size());
    for (size_t i = 0; i < walk.result.size(); ++i) {
      const auto &record = walk.result[i];
      auto event = flatRecord(record, i);
      details(record, event);
      if (record.known >= 0)
        runtime(record, walk.known[record.known], event);
      if (rate && record.played() && record.duration) {
        const auto &tree = *event.find("waveform");
        if (!std::holds_alternative<std::monostate>(tree.data)) {
          auto key =
              std::pair(waveforms.of.lookup(record.op), *record.duration);
          try {
            if (record.known >= 0 &&
                !walk.known[record.known].waveform.empty()) {
              event.set("samples",
                        sampleWaveform(tree, *record.duration, *rate));
            } else {
              auto found = flatSamples.find(key);
              if (found == flatSamples.end())
                found =
                    flatSamples
                        .try_emplace(
                            key, sampleWaveform(tree, *record.duration, *rate))
                        .first;
              event.set("samples", found->second);
            }
          } catch (const std::invalid_argument &error) {
            throw std::invalid_argument("event " + std::to_string(i) + " (" +
                                        record.kind + "): " + error.what());
          }
        }
      }
      flatProgram.events.push_back(std::move(event));
    }
    flatProgram.firstUnknown = std::move(out.firstUnknown);
    finishFrames(flatProgram, lines, {});
    return flatProgram;
  }

private:
  void finishFrames(ExportedEvents &program,
                    const std::vector<ControllerLine> &lines,
                    std::span<const int64_t> slots) {
    if (walk.persistent) {
      int64_t end = 0;
      for (const auto &item : walk.result)
        if (auto stop = item.stop())
          end = std::max(end, *stop);
      for (const auto &final : walk.finalFrames(end)) {
        Value item = Value::Object{{"line", Value(final.line)}};
        if (final.tone >= 0) {
          item.set("tone", Value(final.tone));
          item.set("frame_updates", frameUpdates(final.updates));
        } else {
          item.set("frequency_hz", numberOrNull(final.frequencyHz));
          item.set("phase_rad", numberOrNull(final.phase));
        }
        program.finalFrames.push_back(std::move(item));
      }
    }
    if (!walk.toneIds.empty()) {
      size_t index = 0;
      for (const auto &tone : walk.runtimeTones()) {
        const size_t ordinal = index++;
        if (tone.line >= 0 && static_cast<size_t>(tone.line) >= lines.size())
          continue;
        Value item = Value::Object{
            {"line", tone.line < 0 ? Value() : Value(tone.line)},
            {"reset_frequency_hz", numberOrNull(tone.frequencyHz)},
            {"reset_phase", numberOrNull(tone.phase)}};
        if (tone.line >= 0 && static_cast<size_t>(tone.line) < slots.size() &&
            slots[tone.line] >= 0) {
          const std::string slot = "s" + std::to_string(slots[tone.line]);
          const bool drive = std::get<0>(lines[tone.line]) == "drive";
          item.set(
              "symbols",
              Value::Object{{"qudit", slot},
                            {"reset_frequency_hz",
                             Value::Array{slot + (drive ? ".f01" : ".f_ro")}}});
        }
        program.runtimeTones.set(std::to_string(ordinal), std::move(item));
      }
    }
  }

  Value leaf(int32_t index, const std::vector<int64_t> *readouts,
             const std::vector<int64_t> *answers) const {
    const Expression &value = walk.expressions[index];
    switch (value.kind) {
    case Expression::Number:
      return expressionNumber(value.number);
    case Expression::Constant:
      return Value::Object{{"const", value.type == Expression::Bool
                                         ? Value(value.number != 0.0)
                                         : expressionNumber(value.number)}};
    case Expression::Readout:
      return Value::Object{
          {"readout",
           Value(readouts ? readouts->at(value.event) : value.event)}};
    case Expression::Answer:
      return Value::Object{
          {"answer", Value(answers ? answers->at(value.event) : value.event)},
          {"result", Value(value.result)}};
    case Expression::Unknown: {
      const std::string source = value.name.str();
      const std::string where = source.find('.') == source.npos
                                    ? source
                                    : "the operation '" + source + "'";
      throw Unsupported(
          "cannot export a value the program computes at run time from " +
          where +
          ": a controller program computes only the terms of its expression "
          "vocabulary (see the controller backends guide); compute this value "
          "while the kernel compiles");
    }
    default:
      throw std::invalid_argument("invalid controller expression leaf");
    }
  }

  Value expression(int32_t root, const std::vector<int64_t> *readouts = nullptr,
                   const std::vector<int64_t> *answers = nullptr) const {
    const auto &expressions = walk.expressions;
    if (expressions[root].kind != Expression::Op)
      return leaf(root, readouts, answers);
    llvm::SmallVector<int32_t, 8> named;
    walk.namedTerms(root, named);
    typename Walk::Places names;
    for (size_t i = 0; i < named.size(); ++i)
      names[named[i]] = static_cast<int32_t>(i);
    struct Open {
      int32_t index;
      Value::Array operands;
    };
    auto tree = [&](int32_t top, Value::Array table) -> Value {
      std::vector<Open> open = {{top, {}}};
      while (true) {
        Open &current = open.back();
        const Expression &value = expressions[current.index];
        if (current.operands.size() < value.of.size()) {
          const int32_t operand = value.of[current.operands.size()];
          if (expressions[operand].kind != Expression::Op)
            current.operands.push_back(leaf(operand, readouts, answers));
          else if (auto found = names.find(operand); found != names.end())
            current.operands.emplace_back(
                Value::Object{{"term", Value(int64_t(found->second))}});
          else
            open.push_back({operand, {}});
          continue;
        }
        Value::Object node;
        if (open.size() == 1 && !table.empty())
          node.emplace_back("terms", std::move(table));
        node.emplace_back("op", Expression::names[value.term]);
        node.emplace_back("type", Expression::typeNames[value.type]);
        node.emplace_back("of", std::move(current.operands));
        open.pop_back();
        if (open.empty())
          return node;
        open.back().operands.emplace_back(std::move(node));
      }
    };
    Value::Array table;
    for (int32_t term : named)
      table.push_back(tree(term, {}));
    return tree(root, std::move(table));
  }

  Value::Array conditions(const std::vector<Condition> &all) const {
    Value::Array out;
    out.reserve(all.size());
    for (const auto &[branch, arm, readouts, answers, test, computed, answer] :
         all) {
      Value item = Value::Object{
          {"branch", Value(branch)}, {"arm", Value(arm != 0)}, {"test", test}};
      if (flat || !readouts.empty())
        item.set("readouts", integers(readouts));
      if (flat || !answers.empty())
        item.set("answers", integers(answers));
      if (answer >= 0)
        item.set("result", Value(answer));
      if (computed >= 0)
        item.set("expression", expression(computed, &readouts, &answers));
      if (auto found = walk.measurementsOfBranch.find(branch);
          found != walk.measurementsOfBranch.end())
        item.set("measurements", integers(found->second));
      out.push_back(std::move(item));
    }
    return out;
  }

  Value::Array frameUpdates(const std::vector<Update> &updates) const {
    Value::Array out;
    out.reserve(updates.size());
    for (const auto &update : updates) {
      Value item =
          Value::Object{{"id", Value(static_cast<int64_t>(update.seq))},
                        {"op", update.op.str()},
                        {"start_cycles", optionalInteger(update.start)},
                        {"value", expression(update.value)}};
      if (flat || !update.conditions.empty())
        item.set("conditions", conditions(update.conditions));
      out.push_back(std::move(item));
    }
    return out;
  }

  void frame(const Record &record, Value &event) const {
    if (flat) {
      event.set("frequency_hz", numberOrNull(record.frequency));
      event.set("phase_rad", numberOrNull(record.phase));
      return;
    }
    Value tone = Value::Object{{"frequency_hz", numberOrNull(record.frequency)},
                               {"phase_rad", numberOrNull(record.phase)}};
    if (!record.steps.empty()) {
      Value::Array steps;
      for (const auto &step : record.steps)
        steps.push_back(numberOrNull(step.phase));
      tone.set("phase_step_rad", std::move(steps));
    }
    event.set("tones", Value::Array{std::move(tone)});
  }

  void paths(const std::vector<ControllerWaveformNode> &nodes, int64_t index,
             Value::Array &path, Value::Array &runtime,
             const Operands &operands) const {
    const auto &[name, values, children] = nodes.at(index);
    Value computed = Value::Object{};
    for (const auto &[at, operand, value] : operands)
      if (at == index)
        computed.set(waveformParameterName(name, values.size(), operand),
                     expression(value));
    if (!std::get<Value::Object>(computed.data).empty())
      runtime.emplace_back(
          Value::Object{{"path", path}, {"params", std::move(computed)}});
    for (size_t i = 0; i < children.size(); ++i) {
      path.emplace_back(static_cast<int64_t>(i));
      paths(nodes, children[i], path, runtime, operands);
      path.pop_back();
    }
  }

  void runtime(const Record &record, const Known &known, Value &event) const {
    if (record.played() && !known.waveform.empty()) {
      const auto &nodes = waveforms.distinct[waveforms.of.lookup(record.op)];
      auto operands = known.waveform;
      std::stable_sort(operands.begin(), operands.end(),
                       [](const auto &a, const auto &b) {
                         return std::tie(std::get<0>(a), std::get<1>(a)) <
                                std::tie(std::get<0>(b), std::get<1>(b));
                       });
      Value::Array path, resolved;
      paths(nodes, static_cast<int64_t>(nodes.size()) - 1, path, resolved,
            operands);
      if (flat)
        attachWaveformRuntime(*event.find("waveform"), resolved);
      else
        event.set("runtime", std::move(resolved));
    }
    if (known.tone >= 0) {
      event.set("tone", Value(known.tone));
      event.set("frame_updates", frameUpdates(known.updates));
      if (known.offset)
        event.set("phase_offset_rad", expressionNumber(*known.offset));
    }
    if (known.length >= 0) {
      event.set("length", expression(known.length));
      if (flat || known.minCycles)
        event.set("min_cycles", optionalInteger(known.minCycles));
      if (flat || known.maxCycles)
        event.set("max_cycles", optionalInteger(known.maxCycles));
    }
    if (known.operands) {
      Value::Array terms;
      terms.reserve(known.operands->size());
      for (int32_t operand : *known.operands)
        terms.push_back(expression(operand));
      event.set("operands", std::move(terms));
    }
  }

  Value flatRecord(const Record &record, size_t index) const {
    std::string_view kind = record.kind;
    bool sync = kind == "sync";
    bool call = kind == "submit" || kind == "answer";
    bool noLine = sync || (kind == "frame_update" && record.line < 0);
    return Value::Object{
        {"index", Value(static_cast<int64_t>(index))},
        {"kind", record.kind},
        {"line", noLine ? Value() : Value(record.line)},
        {"qudit", sync ? Value() : Value(call ? -1 : record.qudit)},
        {"start_cycles", optionalInteger(record.start)},
        {"duration_cycles", optionalInteger(record.duration)},
        {"end_cycles", optionalInteger(record.stop())},
        {"iteration", integers(record.iteration)},
        {"segment", Value(record.start ? record.segment : 0)},
        {"conditions", conditions(record.conditions)}};
  }

  Value common(const Record &record) const {
    const std::string_view kind = record.kind;
    const bool call = kind == "submit" || kind == "answer";
    const auto eventName = kind == "drive"    ? "play"
                           : kind == "submit" ? "call"
                                              : record.kind;
    Value item =
        Value::Object{{"kind", eventName},
                      {"start_cycles", optionalInteger(record.start)},
                      {"duration_cycles", optionalInteger(record.duration)}};
    if (kind != "loop" && kind != "sync" && !call)
      item.set("line", kind == "frame_update" && record.line < 0
                           ? Value()
                           : Value(record.line));
    if (!record.iteration.empty()) {
      Value::Array iteration;
      for (int64_t index : record.iteration)
        iteration.push_back(index < 0 ? Value() : Value(index));
      item.set("iteration", std::move(iteration));
    }
    if (record.start && record.segment)
      item.set("segment", Value(record.segment));
    if (record.start &&
        std::any_of(record.steps.begin(), record.steps.end(),
                    [](const auto &step) { return step.segment; })) {
      Value::Array steps;
      for (const auto &step : record.steps)
        steps.emplace_back(step.segment);
      item.set("segment_step", std::move(steps));
    }
    if (!record.conditions.empty())
      item.set("conditions", conditions(record.conditions));
    return item;
  }

  void details(const Record &record, Value &event) {
    const std::string_view kind = record.kind;
    if (record.played()) {
      if (kind != "drive" && kind != "readout")
        throw Unsupported(
            "controller export cannot carry a probe's acquisitions");
      const auto index = waveforms.of.lookup(record.op);
      if (flat) {
        auto &shape = flatWaveforms.at(index);
        if (!shape) {
          auto tree = waveformTree(waveforms.distinct[index]);
          auto amplitude = waveformAmplitude(tree);
          shape.emplace(std::move(tree), std::move(amplitude));
        }
        event.set("waveform", shape->first);
        event.set("amplitude", shape->second);
      } else {
        auto &id = made.at(index);
        if (!id)
          id = out.waveforms.add(waveforms.distinct[index]);
        event.set("waveform", Value(*id));
      }
      frame(record, event);
      if (!out.firstUnknown[0] && std::isnan(record.frequency))
        out.firstUnknown[0] =
            UnknownTone{record.kind, record.line, record.start};
      if (!out.firstUnknown[1] && std::isnan(record.phase))
        out.firstUnknown[1] =
            UnknownTone{record.kind, record.line, record.start};
    } else if (kind == "frame_update") {
      event.set("op", record.update.str());
      event.set("value", expression(record.value));
      frame(record, event);
    } else if (kind == "sync") {
      event.set("lines", integers(record.joined));
    } else if (kind == "submit" || kind == "answer") {
      event.set("link", Value(record.line));
      if (record.qudit >= 0)
        event.set("controller", Value(record.qudit));
      event.set("function", record.callee);
      if (kind == "submit") {
        event.set("measurements", integers(record.refs));
      } else {
        event.set("wait", record.mode);
        if (flat || !std::isnan(record.timeout))
          event.set("timeout_ns", numberOrNull(record.timeout));
      }
    }
  }

  Value::Array range(size_t &at, size_t stop) {
    Value::Array events;
    while (at < stop) {
      const auto &record = walk.result[at++];
      Value event = common(record);
      if (std::string_view(record.kind) == "loop") {
        event.set("trips", Value(record.trips));
        if (record.first)
          event.set("first_iteration", Value(record.first));
        event.set("period_cycles", Value(record.period));
        event.set("body", range(at, at + static_cast<size_t>(record.size)));
      } else {
        details(record, event);
        if (record.known >= 0)
          runtime(record, walk.known[record.known], event);
      }
      events.push_back(std::move(event));
    }
    return events;
  }

  Walk &walk;
  const Waveforms &waveforms;
  std::vector<std::optional<int64_t>> made;
  CompactProgram out;
  bool flat = false;
  std::vector<std::optional<std::pair<Value, Value>>> flatWaveforms;
  std::map<std::pair<int64_t, int64_t>, Value> flatSamples;
};

} // namespace cudaq_pulse::controller_export

#endif // CUDAQ_PULSE_CORE_CONTROLLEREXPORTEVENTS_H
