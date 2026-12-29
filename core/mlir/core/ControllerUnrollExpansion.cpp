// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "CheckedArithmetic.h"
#include "ControllerExportWaveforms.h"
#include "ControllerUnroll.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numbers>
#include <set>
#include <span>
#include <string_view>

namespace cudaq_pulse::controller_export {
namespace {

const Value &field(const Value &record, std::string_view key) {
  if (const auto *value = record.find(key))
    return *value;
  static const Value missing;
  return missing;
}

const Value::Array &array(const Value &value) {
  if (const auto *items = std::get_if<Value::Array>(&value.data))
    return *items;
  throw std::invalid_argument("unroll() expects an array");
}

const Value::Array &items(const Value &record, std::string_view key) {
  if (const auto *value = record.find(key))
    return array(*value);
  static const Value::Array empty;
  return empty;
}

const Value::Object &object(const Value &value) {
  if (const auto *fields = std::get_if<Value::Object>(&value.data))
    return *fields;
  throw std::invalid_argument("unroll() expects an object");
}

std::string_view text(const Value &value) {
  if (const auto *string = std::get_if<std::string>(&value.data))
    return *string;
  throw std::invalid_argument("unroll() expects a string");
}

int64_t integer(const Value &value) {
  if (const auto *number = std::get_if<int64_t>(&value.data))
    return *number;
  throw std::invalid_argument("unroll() expects an integer");
}

int64_t integerOr(const Value &record, std::string_view key, int64_t fallback) {
  const auto *value = record.find(key);
  return value ? integer(*value) : fallback;
}

double number(const Value &value) {
  if (const auto *real = std::get_if<double>(&value.data))
    return *real;
  return static_cast<double>(integer(value));
}

bool isNull(const Value &value) {
  return std::holds_alternative<std::monostate>(value.data);
}

int64_t coordinate(std::optional<int64_t> result) {
  if (result)
    return *result;
  throw std::invalid_argument("unroll() placement overflows a coordinate");
}

Value addTime(const Value &left, const Value &right) {
  if (std::holds_alternative<double>(left.data) ||
      std::holds_alternative<double>(right.data))
    return Value(number(left) + number(right));
  return Value(coordinate(checkedAdd(integer(left), integer(right))));
}

// Python's sum keeps rounding error separately when adding float terms.
struct FloatSum {
  double high = 0.0, low = 0.0;

  void add(double value) {
    const auto total = high + value;
    low += std::abs(high) >= std::abs(value) ? (high - total) + value
                                             : (value - total) + high;
    high = total;
  }

  double result() const {
    return low != 0.0 && std::isfinite(low) ? high + low : high;
  }
};

std::size_t index(const Value &value, std::size_t size, const char *message) {
  const int64_t number = integer(value);
  if (number < 0 || static_cast<uint64_t>(number) >= size)
    throw std::invalid_argument(message);
  return static_cast<std::size_t>(number);
}

int64_t eventIndex(std::size_t value) {
  if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    throw std::length_error(
        "unroll() event index is outside the supported range");
  return static_cast<int64_t>(value);
}

void copy(Value &destination, const Value &source, const char *name) {
  if (const auto *value = source.find(name))
    destination.set(name, *value);
}

struct LineHandles {
  int64_t firstQudit;
  std::map<int64_t, int64_t> byQudit;
  std::vector<int64_t> inOrder;
};

std::optional<int64_t> requestedQudit(const Value &record) {
  const auto &qudits = items(record, "qudits");
  if (qudits.size() > 1)
    throw UnrollUnsupported("unroll() needs single-carrier events and frames");
  return qudits.empty() ? std::nullopt : std::optional(integer(qudits.front()));
}

struct Lines {
  Value::Array rows;
  bool shared = false;
  std::map<int64_t, LineHandles> handles;

  std::pair<int64_t, int64_t> event(const Value &event) const {
    const auto found = handles.find(integer(field(event, "line")));
    if (found == handles.end())
      throw std::invalid_argument("unroll() refers to an unknown line");
    const auto &group = found->second;
    const auto qudit = requestedQudit(event).value_or(group.firstQudit);
    return {handle(group, qudit), qudit};
  }

  Value::Array synchronized(const Value &record) const {
    Value::Array result;
    for (const auto &line : array(field(record, "lines"))) {
      const auto found = handles.find(integer(line));
      if (found == handles.end())
        throw std::invalid_argument("unroll() synchronizes an unknown line");
      for (const auto id : found->second.inOrder)
        result.emplace_back(id);
    }
    return result;
  }

  Value remapFrames(Value frames) const {
    if (!shared)
      return frames;
    if (auto *list = std::get_if<Value::Array>(&frames.data))
      for (auto &frame : *list)
        remapFrame(frame);
    else
      for (auto &[id, frame] : std::get<Value::Object>(frames.data))
        remapFrame(frame);
    return frames;
  }

  Value remapSegments(const Value &source, const Value::Array &events) const {
    if (!shared)
      return source;
    std::vector<int64_t> barriers;
    for (const auto &event : events) {
      const auto kind = text(field(event, "kind"));
      if ((kind == "wait" && event.find("length")) ||
          (kind == "answer" && text(field(event, "wait")) == "blocking"))
        barriers.push_back(integer(field(event, "line")));
    }
    auto segments = array(source);
    for (auto &segment : segments) {
      const auto *opened = segment.find("opened_by");
      if (!opened || text(*opened) != "wait")
        continue;
      const auto found = handles.find(integer(field(segment, "line")));
      if (found == handles.end())
        continue;
      const auto &group = found->second.inOrder;
      const auto offset = integer(field(segment, "index"));
      int64_t id = group.front();
      if (offset > 0 && static_cast<uint64_t>(offset) <= barriers.size()) {
        const auto barrier = barriers[static_cast<std::size_t>(offset - 1)];
        if (std::ranges::find(group, barrier) != group.end())
          id = barrier;
      }
      segment.set("line", Value(id));
    }
    return segments;
  }

private:
  static int64_t handle(const LineHandles &group, int64_t qudit) {
    const auto found = group.byQudit.find(qudit);
    if (found == group.byQudit.end())
      throw std::invalid_argument(
          "unroll() has no line handle for its carrier");
    return found->second;
  }

  void remapFrame(Value &frame) const {
    const auto &line = field(frame, "line");
    if (isNull(line))
      return;
    const auto group = handles.find(integer(line));
    if (group == handles.end())
      return;
    const auto qudit = requestedQudit(frame);
    const auto id =
        qudit ? handle(group->second, *qudit) : group->second.inOrder.front();
    frame.set("line", Value(id));
    std::erase_if(std::get<Value::Object>(frame.data),
                  [](const auto &entry) { return entry.first == "qudits"; });
  }
};

Lines flatLines(const Value &document, const UnrollPlan &plan) {
  Lines result;
  const auto &wires = array(field(document, "lines"));
  result.shared = std::ranges::any_of(wires, [](const Value &line) {
    return line.find("max_concurrent_tones");
  });
  std::set<std::pair<int64_t, int64_t>> used;
  if (result.shared) {
    const auto mark = [&](const Value &record) {
      if (const auto qudit = requestedQudit(record))
        used.emplace(integer(field(record, "line")), *qudit);
    };
    for (const auto &event : plan.events)
      mark(*event.source);
    for (const auto &frame : items(document, "frame_state"))
      mark(frame);
    if (const auto *tones = document.find("runtime_tones"))
      for (const auto &[id, tone] : object(*tones))
        mark(tone);
  }
  for (const auto &line : wires) {
    const auto &qudits = array(field(line, "qudits"));
    const auto role = text(field(line, "role"));
    if ((role != "drive" && role != "readout") || line.find("broadcast"))
      throw UnrollUnsupported(
          "unroll() does not support coupling or broadcast lines");
    const auto *tones = line.find("max_concurrent_tones");
    if (qudits.empty() || (!tones && qudits.size() != 1))
      throw std::invalid_argument(
          "unroll() found an invalid line carrier table");
    const int64_t id = integer(field(line, "line"));
    const int64_t first = integer(qudits.front());
    auto [slot, inserted] =
        result.handles.try_emplace(id, LineHandles{first, {}, {}});
    if (id < 0 || first < 0 || !inserted)
      throw std::invalid_argument("unroll() found an invalid or repeated line");
    const auto *frequencies = line.find("native_frequencies_hz");
    if (frequencies && array(*frequencies).size() != qudits.size())
      throw std::invalid_argument(
          "unroll() expects one native frequency per carrier");
    auto &group = slot->second;
    const auto add = [&](std::size_t position, int64_t qudit) {
      const auto handle = result.shared ? eventIndex(result.rows.size()) : id;
      if (qudit < 0 || !group.byQudit.emplace(qudit, handle).second)
        throw std::invalid_argument(
            "unroll() found an invalid or repeated carrier");
      group.inOrder.push_back(handle);
      Value row = Value::Object{{"line", Value(handle)},
                                {"role", std::string(role)},
                                {"qudit", Value(qudit)}};
      if (tones) {
        row.set("qudits", qudits);
        row.set("max_concurrent_tones", *tones);
      }
      if (frequencies)
        row.set("native_frequency_hz", array(*frequencies)[position]);
      result.rows.push_back(std::move(row));
    };
    for (std::size_t position = 0; position < qudits.size(); ++position) {
      const auto qudit = integer(qudits[position]);
      if (!tones || used.contains({id, qudit}))
        add(position, qudit);
    }
    if (group.inOrder.empty())
      add(0, first);
  }
  return result;
}

struct Waveform {
  Value tree;
  Value amplitude;
  const Value *samples;
  bool runtime;
};

Value flatSampleRate(const Value &document) {
  if (!document.find("samples"))
    return {};
  const auto &rate = field(document, "sample_rate_ghz");
  if (!isNull(rate)) {
    const auto ratio = controllerSampleRatio(
        number(rate), number(field(document, "clock_ghz")));
    if (!ratio || ratio->denominator != 1)
      throw std::invalid_argument(
          "format /1 samples at a whole multiple of the program clock");
  }
  return rate;
}

bool normalizeWaveform(Value &tree) {
  if (isNull(tree))
    return false;
  Value runtime = Value::Object{};
  if (const auto *operands = tree.find("runtime"))
    runtime = *operands;
  if (auto *params = tree.find("params")) {
    for (const auto &[name, value] : object(*params))
      if (std::holds_alternative<Value::Object>(value.data) &&
          !runtime.find(name))
        runtime.set(name, value);
    for (const auto &[name, value] : object(runtime))
      if (auto *parameter = params->find(name))
        *parameter = Value();
  }
  bool hasRuntime = !object(runtime).empty();
  if (hasRuntime)
    tree.set("runtime", std::move(runtime));
  if (auto *children = tree.find("of")) {
    array(*children);
    for (auto &child : std::get<Value::Array>(children->data))
      hasRuntime |= normalizeWaveform(child);
  }
  return hasRuntime;
}

std::vector<Waveform> flatWaveforms(const Value &document) {
  const auto &wires = array(field(document, "waveforms"));
  const auto &samples = field(document, "samples");
  const auto *table = isNull(samples) ? nullptr : &array(samples);
  if (table && table->size() != wires.size())
    throw std::invalid_argument(
        "unroll() sample table does not match the waveform table");
  std::vector<Waveform> result;
  result.reserve(wires.size());
  for (const auto &wire : wires) {
    Value tree;
    if (!isNull(wire)) {
      Value::Object fields;
      for (const auto &[name, value] : object(wire))
        if (name != "id" && name != "shape_id")
          fields.emplace_back(name, value);
      tree = std::move(fields);
    }
    const bool runtime = normalizeWaveform(tree);
    auto amplitude = waveformAmplitude(tree);
    const auto *sample = table ? &(*table)[result.size()] : nullptr;
    result.push_back({std::move(tree), std::move(amplitude), sample, runtime});
  }
  return result;
}

struct Scope {
  const Value *loop;
  std::size_t begin, next, end;
  int64_t shift = 0;
  int64_t first = 0, offset = 0, trips = 1, period = 0;
  std::size_t depth = 0;
  const double *fractionalPeriod = nullptr;
  bool whole = true;
};

class Expansion {
public:
  Expansion(const UnrollPlan &plan, const Lines &lines,
            const std::vector<Waveform> &waveforms, std::size_t segments)
      : plan(plan), lines(lines), waveforms(waveforms), segments(segments),
        latest(plan.events.size()) {}

  Value::Array run() {
    events.reserve(plan.occurrences);
    scopes.push_back({nullptr, 0, 0, plan.events.size()});
    while (!scopes.empty()) {
      auto &scope = scopes.back();
      if (scope.next == scope.end) {
        if (scope.offset == scope.trips - 1) {
          scopes.pop_back();
        } else {
          ++scope.offset;
          if (scope.whole)
            scope.shift = coordinate(checkedAdd(scope.shift, scope.period));
          scope.next = scope.begin;
        }
        continue;
      }
      const std::size_t ordinal = scope.next;
      const auto &node = plan.events[ordinal];
      scope.next = node.subtreeEnd;
      if (node.occurrences == 0)
        continue;
      const Value &source = *node.source;
      const auto kind = text(field(source, "kind"));
      if (kind == "loop") {
        const auto &period = field(source, "period_cycles");
        const auto *fractional = std::get_if<double>(&period.data);
        const auto *boolean = std::get_if<bool>(&period.data);
        const auto whole = fractional ? 0
                           : boolean  ? int64_t(*boolean)
                                      : integer(period);
        scopes.push_back({&source, ordinal + 1, ordinal + 1, node.subtreeEnd,
                          scope.shift, integerOr(source, "first_iteration", 0),
                          0, integer(field(source, "trips")), whole,
                          items(source, "iteration").size(), fractional,
                          scope.whole && !fractional});
      } else {
        append(ordinal, source, kind);
      }
    }
    return std::move(events);
  }

  Value finalFrames(const Value &source) {
    auto result = array(source);
    for (auto &frame : result)
      if (const auto *updates = frame.find("frame_updates"))
        frame.set("frame_updates", frameUpdates(*updates, Value(int64_t(0))));
    return result;
  }

private:
  std::span<const Scope> rounds() const {
    return std::span<const Scope>(scopes).subspan(scopes.empty() ? 0 : 1);
  }

  Value timeShift() const {
    if (scopes.back().whole)
      return Value(scopes.back().shift);
    int64_t whole = 0;
    bool fractional = false;
    FloatSum sum;
    for (const auto &round : rounds()) {
      if (round.fractionalPeriod) {
        if (!fractional) {
          sum.high = static_cast<double>(whole);
          fractional = true;
        }
        sum.add(static_cast<double>(round.offset) * *round.fractionalPeriod);
      } else {
        const auto cycles = coordinate(checkedMul(round.offset, round.period));
        if (fractional)
          sum.add(static_cast<double>(cycles));
        else
          whole = coordinate(checkedAdd(whole, cycles));
      }
    }
    return Value(sum.result());
  }

  Value reference(const Value &id, std::string_view kind) const {
    const auto ordinal =
        index(id, latest.size(), "unroll() has an unknown event reference");
    if (!latest[ordinal] ||
        text(field(*plan.events[ordinal].source, "kind")) != kind)
      throw std::invalid_argument("unroll() references an unavailable " +
                                  std::string(kind));
    return Value(*latest[ordinal]);
  }

  Value expression(const Value &wire) const {
    if (const auto *readout = wire.find("readout"))
      return Value::Object{{"readout", reference(*readout, "readout")}};
    if (const auto *answer = wire.find("answer"))
      return Value::Object{{"answer", reference(*answer, "answer")},
                           {"result", field(wire, "result")}};
    Value result = wire;
    for (const char *name : {"of", "terms"})
      if (const auto *terms = wire.find(name)) {
        Value::Array resolved;
        for (const auto &term : array(*terms))
          resolved.push_back(expression(term));
        result.set(name, std::move(resolved));
      }
    return result;
  }

  Value::Array references(const Value &source, std::string_view key,
                          std::string_view kind) const {
    Value::Array resolved;
    for (const auto &id : items(source, key))
      resolved.push_back(reference(id, kind));
    return resolved;
  }

  void resolveWaveform(Value &tree) const {
    if (auto *runtime = tree.find("runtime"))
      for (auto &[name, operand] : std::get<Value::Object>(runtime->data))
        operand = expression(operand);
    if (auto *children = tree.find("of"))
      for (auto &child : std::get<Value::Array>(children->data))
        resolveWaveform(child);
  }

  Value::Array conditions(const Value &event) {
    Value::Array result;
    for (const auto &condition : items(event, "conditions")) {
      const int64_t branch = integer(field(condition, "branch"));
      std::vector<int64_t> coordinate;
      for (const auto &round : rounds()) {
        const auto &outer = items(*round.loop, "conditions");
        if (std::ranges::none_of(outer, [&](const Value &guard) {
              return integer(field(guard, "branch")) == branch;
            }))
          coordinate.push_back(round.offset);
      }
      const auto found = branches.try_emplace({branch, std::move(coordinate)},
                                              eventIndex(branches.size()));
      Value flat = Value::Object{
          {"branch", Value(found.first->second)},
          {"arm", field(condition, "arm")},
          {"readouts", references(condition, "readouts", "readout")},
          {"answers", references(condition, "answers", "answer")},
          {"test", field(condition, "test")}};
      copy(flat, condition, "result");
      if (const auto *value = condition.find("expression"))
        flat.set("expression", expression(*value));
      result.push_back(std::move(flat));
    }
    return result;
  }

  Value::Array frameUpdates(const Value &source, const Value &shift) {
    Value::Array result;
    for (const auto &update : array(source)) {
      Value flat = Value::Object{{"conditions", conditions(update)},
                                 {"id", field(update, "id")},
                                 {"op", field(update, "op")},
                                 {"start_cycles", shiftedStart(update, shift)},
                                 {"value", expression(field(update, "value"))}};
      copy(flat, update, "tone");
      result.push_back(std::move(flat));
    }
    return result;
  }

  static Value shiftedStart(const Value &source, const Value &shift) {
    const auto &base = field(source, "start_cycles");
    if (isNull(base))
      return {};
    return addTime(base, shift);
  }

  int64_t segment(const Value &event) const {
    int64_t result = integerOr(event, "segment", 0);
    const auto &steps = items(event, "segment_step");
    std::size_t at = 0;
    for (const auto &round : rounds()) {
      if (at == steps.size())
        break;
      const auto step =
          coordinate(checkedMul(round.offset, integer(steps[at++])));
      result = coordinate(checkedAdd(result, step));
    }
    if (result < 0 || static_cast<uint64_t>(result) >= segments)
      throw std::invalid_argument(
          "unroll() refers to an unknown timing segment");
    return result;
  }

  Value phase(const Value &tone) const {
    const auto &base = field(tone, "phase_rad");
    if (isNull(base))
      return base;
    const auto &steps = items(tone, "phase_step_rad");
    FloatSum stepsSum;
    std::size_t at = 0;
    for (const auto &round : rounds()) {
      if (at == steps.size())
        break;
      const auto &step = steps[at++];
      if (round.offset && !isNull(step)) {
        const double change = static_cast<double>(round.offset) * number(step);
        stepsSum.add(change);
      }
    }
    const auto shift = stepsSum.result();
    if (shift == 0.0)
      return base;
    const double total = number(base) + shift;
    if (!std::isfinite(total))
      throw std::invalid_argument("unroll() phase step overflows");
    const double moved = std::remainder(total, 2.0 * std::numbers::pi);
    return Value(moved == -std::numbers::pi && moved != total ? std::numbers::pi
                                                              : moved);
  }

  void append(std::size_t ordinal, const Value &source, std::string_view kind) {
    const bool classical = kind == "call" || kind == "answer";
    const bool sync = kind == "sync";
    const bool played = kind == "readout" || kind == "play";
    const std::string_view flatKind = kind == "play"   ? "drive"
                                      : kind == "call" ? "submit"
                                                       : kind;

    Value line, qudit;
    if (classical) {
      line = Value(integer(field(source, "link")));
      qudit = Value(int64_t(-1));
    } else if (kind == "frame_update" && isNull(field(source, "line"))) {
      qudit = Value(int64_t(-1));
    } else if (!sync) {
      const auto [handle, carrier] = lines.event(source);
      line = Value(handle);
      qudit = Value(carrier);
    }

    const auto shift = timeShift();
    Value start = shiftedStart(source, shift);
    Value end;
    const auto &duration = field(source, "duration_cycles");
    if (!isNull(start) && !isNull(duration))
      end = addTime(start, duration);
    Value::Array iteration = items(source, "iteration");
    for (const auto &round : rounds()) {
      if (round.depth >= iteration.size())
        throw std::invalid_argument(
            "unroll() has no iteration slot for its loop");
      iteration[round.depth] =
          Value(coordinate(checkedAdd(round.first, round.offset)));
    }
    const int64_t output = eventIndex(events.size());
    Value flat = Value::Object{{"index", Value(output)},
                               {"kind", std::string(flatKind)},
                               {"line", line},
                               {"qudit", qudit},
                               {"start_cycles", start},
                               {"duration_cycles", duration},
                               {"end_cycles", end},
                               {"iteration", std::move(iteration)},
                               {"segment", Value(segment(source))},
                               {"conditions", conditions(source)}};
    copy(flat, source, "symbols");
    copy(flat, source, "tone_slot");
    if (classical) {
      flat.set("link", std::move(line));
      flat.set("function", field(source, "function"));
      copy(flat, source, "controller");
      if (kind == "call")
        flat.set("measurements", references(source, "measurements", "readout"));
      else {
        flat.set("wait", field(source, "wait"));
        flat.set("timeout_ns", field(source, "timeout_ns"));
      }
    }
    if (source.find("operands")) {
      Value::Array operands;
      for (const auto &operand : items(source, "operands"))
        operands.push_back(expression(operand));
      flat.set("operands", std::move(operands));
    }
    if (const auto *length = source.find("length")) {
      flat.set("length", expression(*length));
      flat.set("min_cycles", field(source, "min_cycles"));
      flat.set("max_cycles", field(source, "max_cycles"));
    }
    if (sync)
      flat.set("lines", lines.synchronized(source));
    if (played || kind == "frame_update") {
      const auto &tones = array(field(source, "tones"));
      if (tones.size() != 1)
        throw std::invalid_argument("unroll() expects a single event tone");
      flat.set("frequency_hz", field(tones.front(), "frequency_hz"));
      flat.set("phase_rad", phase(tones.front()));
      if (played) {
        const auto &waveform =
            waveforms[index(field(source, "waveform"), waveforms.size(),
                            "unroll() refers to an unknown waveform")];
        auto tree = waveform.tree;
        if (waveform.runtime)
          resolveWaveform(tree);
        flat.set("waveform", std::move(tree));
        flat.set("amplitude", waveform.amplitude);
        if (const auto *samples = waveform.samples;
            samples && !isNull(*samples))
          flat.set("samples", *samples);
      } else {
        flat.set("op", field(source, "op"));
        flat.set("value", expression(field(source, "value")));
      }
    }
    if (const auto *tone = source.find("tone")) {
      flat.set("tone", *tone);
      flat.set("frame_updates",
               frameUpdates(field(source, "frame_updates"), shift));
      copy(flat, source, "phase_offset_rad");
    }
    if (kind == "answer" || kind == "readout")
      latest[ordinal] = output;
    events.push_back(std::move(flat));
  }

  const UnrollPlan &plan;
  const Lines &lines;
  const std::vector<Waveform> &waveforms;
  std::size_t segments;
  std::vector<std::optional<int64_t>> latest;
  std::vector<Scope> scopes;
  std::map<std::pair<int64_t, std::vector<int64_t>>, int64_t> branches;
  Value::Array events;
};

Value flatLinks(const Value &source) {
  Value::Object links;
  for (const auto &[name, link] : object(source)) {
    Value::Object fields;
    for (const auto &[name, value] : object(link)) {
      const auto flat = name == "send_ns"                  ? "fixed_ns"
                        : name == "bandwidth_bytes_per_ns" ? "bytes_per_ns"
                        : name == "answer_delay_ns"        ? "feedback_ns"
                                                           : name;
      fields.emplace_back(flat, value);
    }
    links.emplace_back(name, std::move(fields));
  }
  return links;
}

Value flatController(Value limits) {
  if (!isNull(limits)) {
    auto &fields = std::get<Value::Object>(limits.data);
    std::erase_if(fields, [](const auto &field) {
      return field.first == "processors" && array(field.second).empty();
    });
  }
  return limits;
}

} // namespace

Value unrollController(const Value &document, std::size_t maxEvents) {
  const auto plan = planUnroll(document, maxEvents);
  if (plan.passthrough)
    return document;
  for (const char *key : {"programs", "bindings"})
    if (const auto *value = document.find(key);
        value && !object(*value).empty())
      throw UnrollUnsupported("unroll() needs a standalone program");
  auto lines = flatLines(document, plan);
  auto rate = flatSampleRate(document);
  const auto waveforms = flatWaveforms(document);
  Expansion expansion(
      plan, lines, waveforms,
      std::max<std::size_t>(1, items(document, "segments").size()));
  auto events = expansion.run();
  Value segments;
  if (const auto *rows = document.find("segments"))
    segments = lines.remapSegments(*rows, events);
  Value::Object fields;
  for (const auto &[name, value] : object(document)) {
    if (name == "controller") {
      fields.emplace_back("limits", flatController(value));
    } else if (name == "links") {
      fields.emplace_back(name, flatLinks(value));
    } else if (name == "lines") {
      fields.emplace_back(name, std::move(lines.rows));
    } else if (name == "events") {
      fields.emplace_back(name, std::move(events));
    } else if (name == "frame_state") {
      fields.emplace_back(name,
                          lines.remapFrames(expansion.finalFrames(value)));
    } else if (name == "runtime_tones") {
      fields.emplace_back(name, lines.remapFrames(value));
    } else if (name == "segments") {
      fields.emplace_back(name, std::move(segments));
    } else if (name == "format") {
      fields.emplace_back(name, "cudaq-pulse.controller/1");
    } else if (name != "programs" && name != "bindings" && name != "samples" &&
               name != "parameters" && name != "waveforms" &&
               name != "sample_rate_ghz") {
      fields.emplace_back(name, value);
      if (name == "schedule")
        fields.emplace_back("sample_rate_ghz", std::move(rate));
    }
  }
  return fields;
}

} // namespace cudaq_pulse::controller_export
