// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/walk.h"
#include "cudaq-pulse-c/simulate.h"

#include "AbiSize.h"
#include "BrowserEvents.h"
#include "ControllerDetail.h"
#include "ControllerExportClassical.h"
#include "EventTiming.h"
#include "EventWalk.h"
#include "Handle.h"
#include "SimulationStops.h"
#include "SiteTree.h"
#include "Status.h"
#include "TimingBreaks.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Transforms/ProgramWindow.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace cudaq_pulse;

namespace {

// Stage copies from the native columns and commit them to one allocation.
class TableStorage {
public:
  template <typename View, typename T>
  void add(View *&field, const std::vector<T> &values) {
    static_assert(std::is_same_v<std::remove_const_t<View>, T>);
    static_assert(std::is_trivially_copyable_v<T>);
    if (values.empty())
      return;
    const size_t padding = (alignof(T) - size % alignof(T)) % alignof(T);
    if (padding > SIZE_MAX - size ||
        values.size() > (SIZE_MAX - size - padding) / sizeof(T))
      throw std::length_error("schedule table is too large");
    const size_t offset = size + padding;
    const size_t bytes = values.size() * sizeof(T);
    size = offset + bytes;
    copies.emplace_back(
        [&field, offset, bytes, data = values.data()](char *out) {
          std::memcpy(out + offset, data, bytes);
          field = reinterpret_cast<View *>(out + offset);
        });
  }

  template <typename Span, typename T>
  void addSpan(Span &field, const std::vector<T> &values) {
    field = {sizeof(Span), nullptr, values.size()};
    add(field.data, values);
  }

  void finish(cqp_buffer &storage) {
    if (!size)
      return;
    auto data = std::make_unique<char[]>(size);
    for (const auto &copy : copies)
      copy(data.get());
    storage = {data.release(), size};
  }

private:
  size_t size = 0;
  std::vector<std::function<void(char *)>> copies;
};

class StringTable {
public:
  size_t index(const std::string &value) {
    auto [it, inserted] = indices.try_emplace(value, offsets.size());
    if (inserted)
      append(value);
    return it->second;
  }

  void append(const std::string &value) {
    offsets.push_back(bytes.size());
    bytes.insert(bytes.end(), value.begin(), value.end());
    bytes.push_back('\0');
  }

  void pack(TableStorage &storage, cqp_walk_strings &view) const {
    view.count = offsets.size();
    view.byte_count = bytes.size();
    storage.add(view.bytes, bytes);
    storage.add(view.offsets, offsets);
  }

private:
  std::vector<char> bytes;
  std::vector<size_t> offsets;
  std::unordered_map<std::string, size_t> indices;
};

template <typename T>
cqp_walk_range append(std::vector<T> &column, const std::vector<T> &values) {
  size_t begin = column.size();
  column.insert(column.end(), values.begin(), values.end());
  return {begin, values.size()};
}

// All of these records have a size prefix. Pin the minimum to the end of
// the existing fields, including their alignment padding, so adding a new
// trailing field cannot change the minimum accepted from an older caller.
template <size_t PrefixEnd, typename T>
void writeResult(T *out, const T &value) {
  constexpr size_t minimum = capi::prefixSize<T>(PrefixEnd);
  capi::storeSizedOutput<minimum>(out, value, value.size);
}

template <size_t PrefixEnd, typename T>
size_t prepare(cqp_module module, T *out) {
  if (!out)
    throw std::invalid_argument("out must be provided");
  constexpr size_t minimum = capi::prefixSize<T>(PrefixEnd);
  const size_t size = out->size;
  if (size < minimum)
    throw capi::AbiError("schedule result struct is too small");
  T empty{};
  empty.size = size;
  writeResult<PrefixEnd>(out, empty);
  if (!module)
    throw std::invalid_argument("module must be provided");
  return size;
}

template <typename Read>
auto readModule(cqp_module module, Read read) {
  std::lock_guard guard(module->mutex);
  return read(*module->decoded.module);
}

void collectEvents(const EventTable &source, cqp_event_table &out) {
  out.layout = static_cast<uint8_t>(source.layout);
  out.count = source.nodes.size();
  out.root_end = source.rootEnd;
  StringTable strings;
  for (const std::string &value : source.strings)
    strings.append(value);

  std::vector<uint8_t> nodes, present, shiftPresent;
  std::vector<int64_t> qudits, starts, durations, shifts;
  std::vector<size_t> names = source.names;
  for (size_t index = 0; index < out.count; ++index) {
    nodes.push_back(static_cast<uint8_t>(source.nodes[index]));
    if (source.nodes[index] == EventNode::Loop)
      names[index] = CQP_INDEX_NONE;
    const auto &qudit = source.qudits[index];
    const auto &start = source.starts[index];
    const auto &duration = source.durations[index];
    qudits.push_back(qudit.value_or(0));
    starts.push_back(start.value_or(0));
    durations.push_back(duration.value_or(0));
    present.push_back(qudit.has_value() | (start.has_value() << 1) |
                      (duration.has_value() << 2));
  }
  for (auto time : source.shifts) {
    shifts.push_back(time.value_or(0));
    shiftPresent.push_back(time.has_value());
  }
  std::vector<cqp_event_definition> definitions;
  for (const auto &definition : source.definitions)
    definitions.push_back({definition.name, definition.begin, definition.end});

  TableStorage storage;
  strings.pack(storage, out.strings);
  storage.add(out.nodes, nodes);
  storage.add(out.subtree_ends, source.subtreeEnd);
  storage.add(out.names, names);
  storage.add(out.lines, source.lines);
  storage.add(out.qudits, qudits);
  storage.add(out.starts, starts);
  storage.add(out.durations, durations);
  storage.add(out.present, present);
  storage.add(out.trips, source.trips);
  storage.add(out.shift_offsets, source.shiftOffsets);
  storage.add(out.shifts, shifts);
  storage.add(out.shift_present, shiftPresent);
  storage.add(out.call_line_offsets, source.callLineOffsets);
  storage.add(out.call_lines, source.callLines);
  storage.add(out.definitions, definitions);
  out.definition_count = definitions.size();
  storage.addSpan(out.qudits_by_line, source.quditsByLine);
  storage.finish(out.storage);
}

class SiteColumns {
public:
  void collect(const SiteTree &source, cqp_site_table &out,
               const double **amounts = nullptr) {
    includeAmounts = amounts != nullptr;
    std::vector<cqp_site_line> lines;
    for (const SiteLine &line : source.lines)
      lines.push_back({static_cast<uint8_t>(line.role), line.carrier});
    for (const SiteNode &node : source.root)
      add(node);

    TableStorage storage;
    strings.pack(storage, out.strings);
    storage.add(out.lines, lines);
    storage.add(out.rows, rows);
    storage.addSpan(out.shifts, shifts);
    storage.add(out.shift_present, shiftPresent);
    storage.addSpan(out.operands, operands);
    if (amounts)
      storage.add(*amounts, toneAmounts);
    out.line_count = lines.size();
    out.row_count = rows.size();
    storage.finish(out.storage);
  }

private:
  void add(const SiteNode &node) {
    const size_t index = rows.size();
    const cqp_walk_range shiftRange{shifts.size(), node.shifts.size()};
    for (auto shift : node.shifts) {
      shifts.push_back(shift.value_or(0));
      shiftPresent.push_back(shift.has_value());
    }
    rows.push_back(
        {static_cast<uint8_t>(node.kind),
         static_cast<uint8_t>(
             node.site.has_value() | (node.start.has_value() << 1) |
             (node.duration.has_value() << 2) | (node.variable << 3)),
         strings.index(node.operation), node.site.value_or(0), node.line,
         node.tone, node.start.value_or(0), node.duration.value_or(0),
         node.trips, 0, 0, shiftRange, append(operands, node.operands),
         append(operands, node.fromSites), append(operands, node.toSites)});
    if (includeAmounts)
      toneAmounts.push_back(
          node.toneAmount.value_or(std::numeric_limits<double>::quiet_NaN()));
    for (const SiteNode &child : node.body)
      add(child);
    rows[index].body_end = rows.size();
    for (const SiteNode &child : node.otherwise)
      add(child);
    rows[index].subtree_end = rows.size();
  }

  StringTable strings;
  std::vector<cqp_site_row> rows;
  std::vector<int64_t> shifts;
  std::vector<uint8_t> shiftPresent;
  std::vector<int64_t> operands;
  bool includeAmounts = false;
  std::vector<double> toneAmounts;
};

void collectTiming(const TimingRead &source,
                   const std::vector<LoopTiming> &loops,
                   cqp_timing_table &out) {
  StringTable strings;
  std::vector<int64_t> lineLists;
  std::vector<cqp_timed_line> lineRows;
  std::vector<cqp_timing_break> breakRows;
  std::vector<cqp_loop_timing> loopRows;
  std::vector<cqp_reserved_time> reservedRows;
  const auto &[lines, breaks, reserved] = source;
  for (const auto &[role, qudit, end] : lines)
    lineRows.push_back({strings.index(role), qudit, end});
  for (const auto &[kind, site, line, function, lowest, highest, trips, start,
                    held, free, moved] : breaks)
    breakRows.push_back({strings.index(kind), site, line,
                         strings.index(function), lowest, highest, trips, start,
                         append(lineLists, held), append(lineLists, free),
                         append(lineLists, moved)});
  for (const auto &[trips, stated, first, repeat, span, parent, file, line] :
       loops)
    loopRows.push_back({trips, stated, first, repeat, span, parent,
                        strings.index(file), line});
  for (const auto &[function, calls, cycles] : reserved)
    reservedRows.push_back({strings.index(function), calls, cycles});

  TableStorage storage;
  strings.pack(storage, out.strings);
  storage.add(out.lines, lineRows);
  out.line_count = lineRows.size();
  storage.add(out.breaks, breakRows);
  out.break_count = breakRows.size();
  storage.add(out.loops, loopRows);
  out.loop_count = loopRows.size();
  storage.add(out.reserved, reservedRows);
  out.reserved_count = reservedRows.size();
  storage.addSpan(out.line_lists, lineLists);
  storage.finish(out.storage);
}

void collectClassicalReport(
    const std::vector<controller_export::ReportedClassicalCall> &source,
    cqp_classical_report &out) {
  StringTable strings;
  std::vector<cqp_classical_report_row> rows;
  std::vector<int64_t> iterations;
  rows.reserve(source.size());
  for (const auto &call : source) {
    const auto &[function, link, iteration, submit, length, due, taken,
                 firstUse, deadline, segment, controller] = call.timing;
    const auto present = static_cast<uint8_t>(
        (taken ? CQP_CLASSICAL_REPORT_TAKEN : 0U) |
        (firstUse ? CQP_CLASSICAL_REPORT_FIRST_USE : 0U) |
        (deadline ? CQP_CLASSICAL_REPORT_DEADLINE : 0U) |
        (controller ? CQP_CLASSICAL_REPORT_CONTROLLER : 0U) |
        (call.exposed ? CQP_CLASSICAL_REPORT_EXPOSED : 0U));
    rows.push_back({
        strings.index(function),
        call.linkName.empty() ? CQP_INDEX_NONE : strings.index(call.linkName),
        call.dispatchKey,
        present,
        link,
        segment,
        submit,
        length,
        due,
        taken.value_or(0),
        firstUse.value_or(0),
        deadline.value_or(0),
        controller.value_or(0),
        call.exposed.value_or(0),
        append(iterations, iteration),
    });
  }
  TableStorage storage;
  strings.pack(storage, out.strings);
  storage.add(out.calls, rows);
  out.count = rows.size();
  storage.addSpan(out.iterations, iterations);
  storage.finish(out.storage);
}

std::vector<cqp_segment> segmentRows(const std::vector<SegmentBoundary> &source,
                                     StringTable &strings) {
  std::vector<cqp_segment> rows;
  rows.reserve(source.size());
  for (const auto &[kind, line, start, lowest, highest, previous] : source)
    rows.push_back(
        {strings.index(kind), line, start, lowest, highest, previous});
  return rows;
}

void collectSegments(const std::vector<SegmentBoundary> &source,
                     cqp_segment_table &out) {
  StringTable strings;
  auto rows = segmentRows(source, strings);
  TableStorage storage;
  strings.pack(storage, out.strings);
  storage.add(out.segments, rows);
  out.count = rows.size();
  storage.finish(out.storage);
}

SimulationPathEntries simulationPathEntries(const cqp_span_i64 *path,
                                            size_t count) {
  constexpr size_t limit = std::numeric_limits<ptrdiff_t>::max();
  if (count && (!path || count > limit / sizeof(*path)))
    throw std::invalid_argument("invalid simulation path");
  SimulationPathEntries entries;
  entries.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const auto &entry = path[i];
    const size_t length = capi::spanCount(entry, "simulation path entry");
    if (!entry.data || length < 2 || length > limit / sizeof(int64_t))
      throw std::invalid_argument(
          "path entries are [readout index, iteration..., outcome]");
    entries.emplace_back(entry.data, entry.data + length);
  }
  return entries;
}

void collectClassicalCall(const SimulationClassicalCall &source,
                          cqp_classical_call_stop &view,
                          cqp_classical_call_iq_stop *iq = nullptr) {
  view.found = 1;
  view.index = source.index;
  view.start_ns = source.startNs;
  view.input_count = source.inputTypes.size();
  view.result_count = source.resultTypes.size();
  std::vector<char> texts(source.function.begin(), source.function.end());
  texts.push_back('\0');
  std::vector<size_t> offsets;
  for (const auto *types : {&source.inputTypes, &source.resultTypes})
    for (const auto &type : *types) {
      offsets.push_back(texts.size());
      texts.insert(texts.end(), type.begin(), type.end());
      texts.push_back('\0');
    }

  std::vector<const char *> pointers(offsets.size());
  const char **packedTypes = nullptr;
  std::vector<cqp_classical_iq_input> inputs;
  std::vector<cqp_walk_range> ranges;
  std::vector<int64_t> iterations;
  cqp_classical_iq_input *packedIq = nullptr;
  const int64_t *packedIterations = nullptr;
  if (iq) {
    inputs.reserve(source.iqInputs.size());
    ranges.reserve(source.iqInputs.size());
    for (const auto &input : source.iqInputs) {
      inputs.push_back(
          {input.valueOffset,
           input.readout,
           {sizeof(cqp_span_i64), nullptr, input.iteration.size()}});
      ranges.push_back(append(iterations, input.iteration));
    }
  }
  TableStorage storage;
  storage.add(view.function, texts);
  storage.add(packedTypes, pointers);
  storage.addSpan(view.input_values, source.inputs);
  storage.add(packedIq, inputs);
  storage.add(packedIterations, iterations);
  storage.finish(view.storage);
  for (size_t i = 0; i < offsets.size(); ++i)
    packedTypes[i] = view.function + offsets[i];
  if (view.input_count)
    view.input_types = packedTypes;
  if (view.result_count)
    view.result_types = packedTypes + view.input_count;
  if (iq) {
    for (size_t i = 0; i < ranges.size(); ++i)
      if (ranges[i].count)
        packedIq[i].iteration.data = packedIterations + ranges[i].begin;
    iq->iq_inputs = packedIq;
    iq->iq_count = inputs.size();
  }
}

void collectReadoutSignals(const std::vector<SimulationReadoutSignal> &source,
                           cqp_readout_signal_table &out) {
  struct Ranges {
    cqp_walk_range iteration;
    cqp_walk_range envelope;
    cqp_walk_range weights;
  };
  std::vector<cqp_readout_signal> rows;
  std::vector<Ranges> ranges;
  std::vector<int64_t> iterations;
  std::vector<cqp_complex_f64> samples;
  auto appendSamples = [&](const auto &values) -> cqp_walk_range {
    const size_t first = samples.size();
    for (const auto value : values)
      samples.push_back({value.real(), value.imag()});
    return {first, values.size()};
  };
  rows.reserve(source.size());
  ranges.reserve(source.size());
  for (const auto &signal : source) {
    rows.push_back(
        {signal.readout,
         {sizeof(cqp_span_i64), nullptr, signal.iteration.size()},
         signal.qudit,
         signal.startCycles,
         signal.frequencyHz,
         signal.peakAmplitude,
         signal.initialFrequencyHz,
         {sizeof(cqp_span_complex_f64), nullptr, signal.envelope.size()},
         signal.offsetCycles,
         signal.windowCycles,
         {sizeof(cqp_span_complex_f64), nullptr, signal.weights.size()},
         static_cast<uint8_t>(signal.acquisition)});
    ranges.push_back({append(iterations, signal.iteration),
                      appendSamples(signal.envelope),
                      appendSamples(signal.weights)});
  }
  cqp_readout_signal *packed = nullptr;
  const int64_t *packedIterations = nullptr;
  const cqp_complex_f64 *packedSamples = nullptr;
  TableStorage storage;
  storage.add(packed, rows);
  storage.add(packedIterations, iterations);
  storage.add(packedSamples, samples);
  storage.finish(out.storage);
  for (size_t i = 0; i < ranges.size(); ++i) {
    const auto &[iteration, envelope, weights] = ranges[i];
    if (iteration.count)
      packed[i].iteration.data = packedIterations + iteration.begin;
    if (envelope.count)
      packed[i].envelope.data = packedSamples + envelope.begin;
    if (weights.count)
      packed[i].weights.data = packedSamples + weights.begin;
  }
  out.signals = packed;
  out.count = rows.size();
}

void collectExpectationStops(
    const std::vector<SimulationExpectationStop> &source,
    cqp_expectation_stop_table &out) {
  std::vector<cqp_expectation_stop> stops;
  std::vector<std::pair<size_t, cqp_walk_range>> offsets;
  std::vector<int64_t> qudits;
  std::vector<char> names;
  stops.reserve(source.size());
  offsets.reserve(source.size());
  for (const auto &[number, name, on, start, before] : source) {
    offsets.emplace_back(names.size(), append(qudits, on));
    names.insert(names.end(), name.begin(), name.end());
    names.push_back('\0');
    stops.push_back({number,
                     nullptr,
                     name.size(),
                     {sizeof(cqp_span_i64), nullptr, on.size()},
                     start,
                     before});
  }

  TableStorage storage;
  cqp_expectation_stop *packed = nullptr;
  const int64_t *packedQudits = nullptr;
  const char *packedNames = nullptr;
  storage.add(packed, stops);
  storage.add(packedNames, names);
  storage.add(packedQudits, qudits);
  storage.finish(out.storage);
  for (size_t i = 0; i < offsets.size(); ++i) {
    const auto &[name, range] = offsets[i];
    packed[i].operator_name = packedNames + name;
    if (range.count)
      packed[i].qudits.data = packedQudits + range.begin;
  }
  out.stops = packed;
  out.count = stops.size();
}

uint8_t validity(bool first, bool second, bool third = false) {
  return static_cast<uint8_t>(first | (second << 1) | (third << 2));
}

class DetailColumns {
public:
  void collect(const ControllerDetail &source, cqp_detail_table &out) {
    for (size_t index = 0; index < source.lines.size(); ++index) {
      const auto &[role, qudit] = source.lines[index];
      lines.push_back({strings.index(role), qudit, source.slots[index]});
    }
    for (const ControllerDetailEvent &event : source.events)
      addEvent(event);
    for (const auto &[event, trips, first, body] : source.loops)
      loops.push_back({event, trips, first, body});
    for (const auto &repeat : source.timedRepeats)
      repeats.push_back({repeat.begin,
                         repeat.end,
                         repeat.copies,
                         repeat.period,
                         repeat.depth,
                         repeat.branch,
                         repeat.stride,
                         {repeat.periodBegin, repeat.periodCount}});
    for (const auto &[cycles, event, line] : source.timedLinePeriods)
      linePeriods.push_back({cycles, event.value_or(CQP_INDEX_NONE), line});
    boundaries = segmentRows(source.segmentBoundaries, strings);
    for (const auto &[before, first, step, copies] : source.timedSegmentSkips)
      segmentSkips.push_back({before, first, step, copies});
    for (const auto &tree : source.waveforms) {
      size_t begin = waveformNodes.size();
      for (const auto &[name, values, children] : tree)
        waveformNodes.push_back({strings.index(name), append(numbers, values),
                                 append(integers, children)});
      waveforms.push_back({begin, tree.size()});
    }
    for (const auto &acquisition : source.acquisitions) {
      size_t begin = numbers.size();
      for (const auto &row : acquisition.levels)
        numbers.insert(numbers.end(), row.begin(), row.end());
      acquisitions.push_back({acquisition.measurement,
                              acquisition.offset.value_or(0),
                              acquisition.duration.value_or(0),
                              validity(acquisition.offset.has_value(),
                                       acquisition.duration.has_value()),
                              acquisition.weights,
                              {begin, numbers.size() - begin}});
    }
    for (const auto &expression : source.expressions)
      expressions.push_back({static_cast<uint8_t>(expression.kind),
                             strings.index(expression.type),
                             strings.index(expression.operation),
                             expression.number, expression.event,
                             expression.result, strings.index(expression.name),
                             append(expressionIndices, expression.operands)});
    for (const auto &runtime : source.runtimeValues) {
      size_t begin = waveformOperands.size();
      for (const auto &[node, operand, expression] : runtime.waveform)
        waveformOperands.push_back({node, operand, expression});
      runtimeValues.push_back(
          {runtime.tone,
           addUpdates(runtime.updates),
           runtime.phaseOffset.value_or(0),
           {begin, runtime.waveform.size()},
           runtime.length,
           runtime.minCycles.value_or(0),
           runtime.maxCycles.value_or(0),
           validity(runtime.phaseOffset.has_value(),
                    runtime.minCycles.has_value(),
                    runtime.maxCycles.has_value()),
           runtime.submitOperands
               ? append(expressionIndices, *runtime.submitOperands)
               : cqp_walk_range{CQP_INDEX_NONE, 0}});
    }
    for (const auto &tone : source.finalFrames)
      finalToneStates.push_back(asTone(tone));
    for (const auto &tone : source.runtimeTones)
      runtimeTones.push_back(asTone(tone));

    out.clock_ghz = source.clockGHz;
    out.count = source.events.size();
    pack(out);
  }

private:
  cqp_walk_range
  addConditions(const std::vector<ControllerCondition> &conditions) {
    size_t begin = conditionRows.size();
    for (const auto &condition : conditions)
      conditionRows.push_back(
          {condition.branch, condition.arm,
           append(integers, condition.readouts),
           append(integers, condition.answers), strings.index(condition.test),
           condition.expression, condition.answerResult,
           condition.measurements ? append(integers, *condition.measurements)
                                  : cqp_walk_range{CQP_INDEX_NONE, 0}});
    return {begin, conditions.size()};
  }

  cqp_walk_range addUpdates(const std::vector<ControllerFrameUpdate> &updates) {
    size_t begin = toneStateUpdates.size();
    for (const auto &update : updates)
      toneStateUpdates.push_back(
          {update.sequence, strings.index(update.operation), update.expression,
           update.start.value_or(0), update.start.has_value(),
           addConditions(update.conditions)});
    return {begin, updates.size()};
  }

  cqp_detail_tone asTone(const ControllerTone &tone) {
    return {tone.line, tone.frequencyHz, tone.phase, tone.tone,
            addUpdates(tone.updates)};
  }

  void addEvent(const ControllerDetailEvent &event) {
    kinds.push_back(strings.index(event.kind));
    eventLines.push_back(event.line);
    qudits.push_back(event.qudit);
    starts.push_back(event.start.value_or(0));
    durations.push_back(event.duration.value_or(0));
    ends.push_back(event.end.value_or(0));
    present.push_back(validity(event.start.has_value(),
                               event.duration.has_value(),
                               event.end.has_value()));
    waveformIndices.push_back(event.waveform.value_or(CQP_INDEX_NONE));
    iterations.push_back(append(integers, event.iteration));
    frequencies.push_back(event.frequencyHz);
    phases.push_back(event.phase);
    conditions.push_back(addConditions(event.conditions));
    joined.push_back(append(integers, event.joined));
    refs.push_back(append(integers, event.refs));
    callees.push_back(strings.index(event.callee));
    waitModes.push_back(strings.index(event.waitMode));
    timeouts.push_back(event.timeout);
    toneStateChanges.push_back(strings.index(event.frameChange));
    toneStateValues.push_back(event.frameValue);
    segments.push_back(event.segment);
    runtimeIndices.push_back(event.runtimeValues);
    acquisitionsByEvent.push_back(
        {event.acquisitionBegin, event.acquisitionCount});
    operationIds.push_back(event.operationId);
  }

  void pack(cqp_detail_table &out) {
    TableStorage storage;
    strings.pack(storage, out.strings);
    storage.add(out.lines, lines);
    out.line_count = lines.size();
    storage.add(out.kinds, kinds);
    storage.add(out.event_lines, eventLines);
    storage.add(out.qudits, qudits);
    storage.add(out.starts, starts);
    storage.add(out.durations, durations);
    storage.add(out.ends, ends);
    storage.add(out.present, present);
    storage.add(out.waveform_indices, waveformIndices);
    storage.add(out.iterations, iterations);
    storage.add(out.frequencies_hz, frequencies);
    storage.add(out.phases, phases);
    storage.add(out.conditions, conditions);
    storage.add(out.joined, joined);
    storage.add(out.refs, refs);
    storage.add(out.callees, callees);
    storage.add(out.wait_modes, waitModes);
    storage.add(out.timeouts, timeouts);
    storage.add(out.tone_state_changes, toneStateChanges);
    storage.add(out.tone_state_values, toneStateValues);
    storage.add(out.segments, segments);
    storage.add(out.runtime_indices, runtimeIndices);
    storage.add(out.acquisitions_by_event, acquisitionsByEvent);
    storage.add(out.operation_ids, operationIds);
    storage.add(out.waveforms, waveforms);
    out.waveform_count = waveforms.size();
    storage.add(out.waveform_nodes, waveformNodes);
    out.waveform_node_count = waveformNodes.size();
    storage.add(out.acquisitions, acquisitions);
    out.acquisition_count = acquisitions.size();
    storage.add(out.condition_rows, conditionRows);
    out.condition_count = conditionRows.size();
    storage.add(out.expressions, expressions);
    out.expression_count = expressions.size();
    storage.add(out.runtime_values, runtimeValues);
    out.runtime_value_count = runtimeValues.size();
    storage.add(out.tone_state_updates, toneStateUpdates);
    out.tone_state_update_count = toneStateUpdates.size();
    storage.add(out.waveform_operands, waveformOperands);
    out.waveform_operand_count = waveformOperands.size();
    storage.add(out.final_tone_states, finalToneStates);
    out.final_tone_state_count = finalToneStates.size();
    storage.add(out.runtime_tones, runtimeTones);
    out.runtime_tone_count = runtimeTones.size();
    storage.addSpan(out.integers, integers);
    storage.add(out.expression_indices, expressionIndices);
    out.expression_index_count = expressionIndices.size();
    storage.addSpan(out.numbers, numbers);
    storage.add(out.loops, loops);
    out.loop_count = loops.size();
    storage.add(out.timed_repeats, repeats);
    out.timed_repeat_count = repeats.size();
    storage.add(out.timed_line_periods, linePeriods);
    out.timed_line_period_count = linePeriods.size();
    storage.add(out.segment_boundaries, boundaries);
    out.segment_boundary_count = boundaries.size();
    storage.add(out.timed_segment_skips, segmentSkips);
    out.timed_segment_skip_count = segmentSkips.size();
    storage.finish(out.storage);
  }

  StringTable strings;
  std::vector<cqp_detail_line> lines;
  std::vector<size_t> kinds, waveformIndices, callees, waitModes,
      toneStateChanges;
  std::vector<int64_t> eventLines, qudits, starts, durations, ends, segments,
      operationIds, integers;
  std::vector<uint8_t> present;
  std::vector<cqp_walk_range> iterations, conditions, joined, refs,
      acquisitionsByEvent, waveforms;
  std::vector<double> frequencies, phases, timeouts, numbers;
  std::vector<int32_t> toneStateValues, runtimeIndices, expressionIndices;
  std::vector<cqp_waveform_node> waveformNodes;
  std::vector<cqp_detail_acquisition> acquisitions;
  std::vector<cqp_detail_condition> conditionRows;
  std::vector<cqp_detail_expression> expressions;
  std::vector<cqp_detail_runtime_value> runtimeValues;
  std::vector<cqp_detail_tone_state_update> toneStateUpdates;
  std::vector<cqp_detail_waveform_operand> waveformOperands;
  std::vector<cqp_detail_tone> finalToneStates, runtimeTones;
  std::vector<cqp_detail_loop> loops;
  std::vector<cqp_detail_timed_repeat> repeats;
  std::vector<cqp_detail_timed_line_period> linePeriods;
  std::vector<cqp_segment> boundaries;
  std::vector<cqp_detail_timed_segment_skip> segmentSkips;
};

cqp_status moduleEvents(cqp_module module, int64_t inlineLimit,
                        cqp_event_table *out,
                        BroadcastEventLines *broadcastLines) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_event_table, qudits_by_line) +
                           sizeof(cqp_event_table::qudits_by_line);
    cqp_event_table view{};
    view.size = prepare<end>(module, out);
    auto events = readModule(module, [&](mlir::ModuleOp ir) {
      EventWalkOptions options;
      options.limit = inlineLimit;
      return broadcastLines ? readEventTable(ir, options, *broadcastLines)
                            : readEventTable(ir, options);
    });
    collectEvents(events, view);
    writeResult<end>(out, view);
  });
}

} // namespace

cqp_status
cudaq_pulse::browserModuleEvents(cqp_module module, int64_t inlineLimit,
                                 cqp_event_table *out,
                                 BroadcastEventLines &broadcastLines) {
  return moduleEvents(module, inlineLimit, out, &broadcastLines);
}

cqp_status cqp_module_duration_cycles(cqp_module module, int64_t *out) {
  return capi::protect([&] {
    if (!out)
      throw std::invalid_argument("out must be provided");
    *out = 0;
    if (!module)
      throw std::invalid_argument("module must be provided");
    *out = readModule(module, readDurationCycles);
  });
}

cqp_status cqp_module_events(cqp_module module, int64_t inline_limit,
                             cqp_event_table *out) {
  return moduleEvents(module, inline_limit, out, nullptr);
}

cqp_status cqp_module_lines(cqp_module module, cqp_program_line_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_program_line_table, qudits) +
                           sizeof(cqp_program_line_table::qudits);
    cqp_program_line_table view{};
    view.size = prepare<end>(module, out);
    const auto lines = readModule(module, readProgramLines);
    std::vector<cqp_program_line> records;
    records.reserve(lines.size());
    std::vector<int64_t> qudits;
    for (const auto &line : lines) {
      uint8_t role = CQP_SITE_COUPLING_LINE;
      if (line.role == ProgramLineRole::Drive)
        role = CQP_SITE_DRIVE_LINE;
      else if (line.role == ProgramLineRole::Readout)
        role = CQP_SITE_READOUT_LINE;
      records.push_back(
          {role, line.place, {qudits.size(), line.qudits.size()}});
      qudits.insert(qudits.end(), line.qudits.begin(), line.qudits.end());
    }
    TableStorage storage;
    storage.add(view.lines, records);
    view.line_count = records.size();
    storage.addSpan(view.qudits, qudits);
    storage.finish(view.storage);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_root_event_count(cqp_module module, size_t *out,
                                       uint8_t *available) {
  return capi::protect([&] {
    if (!out || !available)
      throw std::invalid_argument("out and available must be provided");
    *out = 0;
    *available = 0;
    if (!module)
      throw std::invalid_argument("module must be provided");
    if (const auto count = readModule(module, countRootEventsWithoutCalls)) {
      *out = *count;
      *available = 1;
    }
  });
}

cqp_status cqp_module_site_tree(cqp_module module, cqp_site_table *out) {
  return capi::protect([&] {
    constexpr size_t end =
        offsetof(cqp_site_table, operands) + sizeof(cqp_site_table::operands);
    cqp_site_table view{};
    view.size = prepare<end>(module, out);
    SiteColumns{}.collect(readModule(module, readSiteTree), view);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_site_tree_with_tones(cqp_module module,
                                           cqp_site_tone_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_site_tone_table, tone_amounts) +
                           sizeof(cqp_site_tone_table::tone_amounts);
    cqp_site_tone_table view{};
    view.size = prepare<end>(module, out);
    view.sites.size = sizeof(view.sites);
    SiteColumns{}.collect(readModule(module, readSiteTreeWithTones), view.sites,
                          &view.tone_amounts);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_detail(cqp_module module, uint32_t flags,
                             cqp_detail_table *out) {
  return capi::protect([&] {
    constexpr size_t end =
        offsetof(cqp_detail_table, numbers) + sizeof(cqp_detail_table::numbers);
    cqp_detail_table view{};
    view.size = prepare<end>(module, out);
    constexpr uint32_t accepted =
        CQP_DETAIL_SEGMENTS | CQP_DETAIL_ROLLED_LOOPS |
        CQP_DETAIL_INSTRUCTIONS | CQP_DETAIL_TIMED_CHECK |
        CQP_DETAIL_TIMED_REPEATS | CQP_DETAIL_TIMED_LINE_PERIODS |
        CQP_DETAIL_BOUNDED_REPLAY | CQP_DETAIL_TIMED_SEGMENTS;
    if (flags & ~accepted)
      throw std::invalid_argument("unknown controller detail flags");
    const bool instructions = (flags & CQP_DETAIL_INSTRUCTIONS) != 0;
    const bool timed = (flags & CQP_DETAIL_TIMED_CHECK) != 0;
    const bool summarize = (flags & CQP_DETAIL_TIMED_REPEATS) != 0;
    const bool unsynced = (flags & CQP_DETAIL_TIMED_LINE_PERIODS) != 0;
    const bool replay = (flags & CQP_DETAIL_BOUNDED_REPLAY) != 0;
    const bool timedSegments = (flags & CQP_DETAIL_TIMED_SEGMENTS) != 0;
    if ((!timed && (summarize || unsynced)) || (unsynced && !summarize) ||
        (timed &&
         (flags & (CQP_DETAIL_ROLLED_LOOPS | CQP_DETAIL_INSTRUCTIONS))))
      throw std::invalid_argument("incompatible timed controller detail flags");
    if (replay && (timed || instructions || (flags & CQP_DETAIL_ROLLED_LOOPS)))
      throw std::invalid_argument(
          "incompatible bounded controller replay flags");
    if (timedSegments && !timed)
      throw std::invalid_argument(
          "timed segment boundaries need the timed check walk");
    if (timed && view.size < CQP_ABI_SIZE_THROUGH(cqp_detail_table,
                                                  timed_line_period_count))
      throw capi::AbiError(
          "controller detail result has no timed repeat columns");
    if (timedSegments &&
        view.size <
            CQP_ABI_SIZE_THROUGH(cqp_detail_table, timed_segment_skip_count))
      throw capi::AbiError(
          "controller detail result has no timed segment columns");
    if (replay && view.size < CQP_ABI_SIZE_THROUGH(cqp_detail_table,
                                                   segment_boundary_count))
      throw capi::AbiError(
          "controller replay result has no segment boundaries");
    if (instructions &&
        view.size < CQP_ABI_SIZE_THROUGH(cqp_detail_table, loop_count))
      throw capi::AbiError("controller detail result has no loop column");
    auto detail = readModule(module, [&](mlir::ModuleOp ir) {
      if (timed)
        return readControllerTimedDetail(ir,
                                         {.runtime = module->decoded.runTime,
                                          .summarize = summarize,
                                          .unsynced = unsynced,
                                          .segments = timedSegments});
      ControllerDetailOptions options;
      options.runtime = module->decoded.runTime;
      options.segments = (flags & CQP_DETAIL_SEGMENTS) != 0;
      options.rolledLoops = (flags & CQP_DETAIL_ROLLED_LOOPS) != 0;
      options.instructions = instructions;
      options.boundedReplay = replay;
      return readControllerDetail(ir, options);
    });
    DetailColumns{}.collect(detail, view);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_acquisition_windows(cqp_module module,
                                          cqp_acquisition_window_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_acquisition_window_table, round_count) +
                           sizeof(cqp_acquisition_window_table::round_count);
    cqp_acquisition_window_table view{};
    view.size = prepare<end>(module, out);
    auto source = readModule(
        module, [](mlir::ModuleOp ir) { return readAcquisitionWindows(ir); });
    std::vector<cqp_acquisition_window> windows;
    std::vector<cqp_acquisition_round> rounds;
    windows.reserve(source.size());
    for (const auto &window : source) {
      windows.push_back(
          {window.qudit, window.end, {rounds.size(), window.rounds.size()}});
      for (const auto &[trips, shift] : window.rounds)
        rounds.push_back({trips, shift.value_or(0),
                          static_cast<uint8_t>(shift.has_value())});
    }
    TableStorage storage;
    storage.add(view.windows, windows);
    storage.add(view.rounds, rounds);
    view.window_count = windows.size();
    view.round_count = rounds.size();
    storage.finish(view.storage);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_window_tones(cqp_module module, int64_t start_cycles,
                                   cqp_window_tone_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_window_tone_table, storage) +
                           sizeof(cqp_window_tone_table::storage);
    cqp_window_tone_table view{};
    view.size = prepare<end>(module, out);
    if (start_cycles < 0)
      throw InvalidValue("a program window start must be nonnegative");
    const auto tones = readModule(module, [&](mlir::ModuleOp ir) {
      std::map<int64_t, std::pair<double, int64_t>> states;
      std::string error;
      if (!pulse::toneStatesAt(ir, start_cycles, pulse::clockGHz(ir), states,
                               error))
        throw InvalidValue(std::move(error));
      return states;
    });
    std::vector<cqp_window_tone> rows;
    rows.reserve(tones.size());
    for (const auto &[tone, state] : tones)
      rows.push_back({tone, state.first, state.second});
    TableStorage storage;
    storage.add(view.tones, rows);
    view.count = rows.size();
    storage.finish(view.storage);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_timing(cqp_module module, cqp_timing_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_timing_table, line_lists) +
                           sizeof(cqp_timing_table::line_lists);
    cqp_timing_table view{};
    view.size = prepare<end>(module, out);
    auto [timing, loops] = readModule(module, [](mlir::ModuleOp ir) {
      return std::pair{timingBreaks(ir), readLoopTimings(ir)};
    });
    collectTiming(timing, loops, view);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_classical_report(cqp_module module,
                                       cqp_span_f64 depletion,
                                       cqp_classical_report *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_classical_report, iterations) +
                           sizeof(cqp_classical_report::iterations);
    cqp_classical_report view{};
    view.size = prepare<end>(module, out);
    const auto count = capi::spanCount(depletion, "readout depletion");
    const auto times =
        capi::inputSpan(depletion.data, count, "readout depletion");
    if (std::any_of(times.begin(), times.end(), [](double value) {
          return !std::isfinite(value) || value < 0;
        }))
      throw std::invalid_argument(
          "readout depletion must be finite and nonnegative");
    auto source = readModule(module, [&](mlir::ModuleOp ir) {
      return controller_export::readClassicalReport(ir, times);
    });
    collectClassicalReport(source, view);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_segments(cqp_module module, cqp_segment_table *out) {
  return capi::protect([&] {
    constexpr size_t end =
        offsetof(cqp_segment_table, count) + sizeof(cqp_segment_table::count);
    cqp_segment_table view{};
    view.size = prepare<end>(module, out);
    auto segments = readModule(module, [](mlir::ModuleOp ir) {
      if (ir->hasAttr("pulse.coupling_lines"))
        throw Unsupported("segment export does not support coupling lines");
      return readSegments(ir);
    });
    collectSegments(segments, view);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_line_places(cqp_module module, cqp_buffer *out) {
  return capi::protect([&] {
    if (!out)
      throw std::invalid_argument("out must be provided");
    *out = {};
    if (!module)
      throw std::invalid_argument("module must be provided");
    auto places = readModule(module, readLinePlaces);
    const int64_t *data = nullptr;
    TableStorage storage;
    storage.add(data, places);
    storage.finish(*out);
  });
}

cqp_status cqp_module_next_measurement(cqp_module module,
                                       const cqp_span_i64 *path,
                                       size_t path_count,
                                       cqp_measurement_stop *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_measurement_stop, end_ns) +
                           sizeof(cqp_measurement_stop::end_ns);
    cqp_measurement_stop view{};
    view.size = prepare<end>(module, out);
    view.iteration.size = sizeof(view.iteration);
    view.kernel_iteration.size = sizeof(view.kernel_iteration);
    const auto entries = simulationPathEntries(path, path_count);
    SimulationReadoutKey kernelKey;
    auto stop = readModule(module, [&](mlir::ModuleOp ir) {
      return readMeasurementStop(ir, entries, &kernelKey);
    });
    if (stop) {
      const auto &[index, iteration, qudit, start, end] = *stop;
      view.found = 1;
      view.index = index;
      view.qudit = qudit;
      view.kernel_number = kernelKey.first;
      view.start_ns = start;
      view.end_ns = end;
      TableStorage storage;
      storage.addSpan(view.iteration, iteration);
      storage.addSpan(view.kernel_iteration, kernelKey.second);
      storage.finish(view.storage);
    }
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_next_classical_call(cqp_module module,
                                          const cqp_span_i64 *path,
                                          size_t path_count,
                                          cqp_classical_call_stop *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_classical_call_stop, input_values) +
                           sizeof(cqp_classical_call_stop::input_values);
    cqp_classical_call_stop view{};
    view.size = prepare<end>(module, out);
    view.input_values.size = sizeof(view.input_values);
    const auto entries = simulationPathEntries(path, path_count);
    auto stop = readModule(module, [&](mlir::ModuleOp ir) {
      return readClassicalCallStop(ir, entries);
    });
    if (stop)
      collectClassicalCall(*stop, view);
    writeResult<end>(out, view);
  });
}

static cqp_status nextClassicalCallWithIq(cqp_module module,
                                          const cqp_span_i64 *path,
                                          size_t path_count,
                                          cqp_classical_call_iq_stop *out,
                                          bool emulation) {
  return capi::protect([&] {
    if (!out)
      throw std::invalid_argument("out must be provided");
    constexpr size_t original = offsetof(cqp_classical_call_iq_stop, timing);
    constexpr size_t withTiming = original + sizeof(cqp_classical_call_timing);
    const size_t capacity = out->size;
    if (capacity < (emulation ? withTiming : original))
      throw capi::AbiError("classical call result struct is too small");
    const bool timed = capacity >= withTiming;
    const size_t written = timed ? withTiming : original;
    std::memset(out, 0, written);
    out->size = capacity;
    if (!module)
      throw std::invalid_argument("module must be provided");
    cqp_classical_call_iq_stop view{};
    view.size = capacity;
    view.call.size = sizeof(view.call);
    view.call.input_values.size = sizeof(view.call.input_values);
    const auto entries = simulationPathEntries(path, path_count);
    auto stop = readModule(module, [&](mlir::ModuleOp ir) {
      const auto mode = emulation ? SimulationCallMode::Emulation
                        : timed   ? SimulationCallMode::Timed
                                  : SimulationCallMode::Legacy;
      return readClassicalCallStop(ir, entries, /*includeIq=*/true, mode);
    });
    if (stop) {
      collectClassicalCall(*stop, view.call, &view);
      const auto &timing = stop->timing;
      view.timing = {timing.minimumNs, timing.nominalNs,
                     timing.maximumNs, timing.timeoutNs.value_or(-1.0),
                     timing.dueNs,     timing.takenNs.value_or(-1.0)};
    }
    std::memcpy(out, &view, written);
  });
}

cqp_status cqp_module_next_classical_call_iq(cqp_module module,
                                             const cqp_span_i64 *path,
                                             size_t path_count,
                                             cqp_classical_call_iq_stop *out) {
  return nextClassicalCallWithIq(module, path, path_count, out, false);
}

cqp_status cqp_module_next_emulation_call(cqp_module module,
                                          const cqp_span_i64 *path,
                                          size_t path_count,
                                          cqp_classical_call_iq_stop *out) {
  return nextClassicalCallWithIq(module, path, path_count, out, true);
}

cqp_status cqp_module_readout_signals(cqp_module module,
                                      const cqp_span_i64 *path,
                                      size_t path_count,
                                      cqp_readout_signal_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_readout_signal_table, count) +
                           sizeof(cqp_readout_signal_table::count);
    cqp_readout_signal_table view{};
    view.size = prepare<end>(module, out);
    const auto entries = simulationPathEntries(path, path_count);
    auto signals = readModule(module, [&](mlir::ModuleOp ir) {
      return readSimulationReadoutSignals(ir, entries);
    });
    collectReadoutSignals(signals, view);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_final_drive_tones(cqp_module module,
                                        const cqp_span_i64 *path,
                                        size_t path_count,
                                        cqp_final_drive_tone_table *out) {
  return capi::protect([&] {
    constexpr size_t end =
        offsetof(cqp_final_drive_tone_table, tones_on_branches) +
        sizeof(cqp_final_drive_tone_table::tones_on_branches);
    cqp_final_drive_tone_table view{};
    view.size = prepare<end>(module, out);
    const auto entries = simulationPathEntries(path, path_count);
    auto frames = readModule(module, [&](mlir::ModuleOp ir) {
      view.tones_on_branches = entries.empty() && simulationTonesOnBranches(ir);
      return readSimulationDriveFrames(ir, entries, 0, /*unknownTones=*/true,
                                       /*captureDrives=*/false);
    });
    std::vector<cqp_final_drive_tone> tones;
    for (const auto &[qudit, role, frequency, phase, at] : frames.second)
      if (role == "drive")
        tones.push_back({qudit, frequency, phase, at});
    view.count = tones.size();
    TableStorage storage;
    storage.add(view.tones, tones);
    storage.finish(view.storage);
    writeResult<end>(out, view);
  });
}

cqp_status cqp_module_expectation_stops(cqp_module module,
                                        cqp_expectation_stop_table *out) {
  return capi::protect([&] {
    constexpr size_t end = offsetof(cqp_expectation_stop_table, count) +
                           sizeof(cqp_expectation_stop_table::count);
    cqp_expectation_stop_table view{};
    view.size = prepare<end>(module, out);
    auto stops = readModule(module, [&](mlir::ModuleOp ir) {
      view.clock_ghz = simulationClockGHz(ir);
      return readExpectationStops(ir);
    });
    collectExpectationStops(stops, view);
    writeResult<end>(out, view);
  });
}
