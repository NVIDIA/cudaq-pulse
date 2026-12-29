// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerUnroll.h"

#include <array>
#include <cassert>
#include <limits>
#include <string_view>
#include <utility>

using cudaq_pulse::controller_export::planUnroll;
using cudaq_pulse::controller_export::unrollController;
using cudaq_pulse::controller_export::UnrollEventLimit;
using cudaq_pulse::controller_export::Value;

namespace {

Value event(const char *kind) { return Value::Object{{"kind", kind}}; }

Value loop(int64_t trips, Value::Array events) {
  return Value::Object{
      {"kind", "loop"}, {"trips", Value(trips)}, {"body", std::move(events)}};
}

Value structured(Value::Array events) {
  return Value::Object{{"format", "cudaq-pulse.controller/2"},
                       {"lines", Value::Array{}},
                       {"waveforms", Value::Array{}},
                       {"events", std::move(events)},
                       {"controller", Value()},
                       {"links", Value::Object{}}};
}

template <typename Error>
void checkError(const Value &document, std::size_t limit,
                std::string_view message) {
  try {
    (void)planUnroll(document, limit);
    assert(false && "expected an unroll error");
  } catch (const Error &error) {
    assert(error.what() == message);
  }
}

void nestedCounts() {
  const Value document =
      structured({event("play"),
                  loop(2, {event("readout"),
                           loop(3, {event("frame_update"), event("wait")}),
                           event("sync")}),
                  event("answer")});
  const auto plan = planUnroll(document, 18);
  assert(!plan.passthrough && plan.occurrences == 18);
  constexpr std::array<std::size_t, 8> ends = {1, 7, 3, 6, 5, 6, 7, 8};
  constexpr std::array<std::size_t, 8> counts = {1, 16, 1, 6, 1, 1, 1, 1};
  assert(plan.events.size() == ends.size());
  for (std::size_t index = 0; index < ends.size(); ++index) {
    assert(plan.events[index].subtreeEnd == ends[index]);
    assert(plan.events[index].occurrences == counts[index]);
  }
  const auto &roots = std::get<Value::Array>(document.find("events")->data);
  assert(plan.events[0].source == &roots[0]);
  assert(plan.events[7].source == &roots[2]);
  checkError<UnrollEventLimit>(document, 17,
                               "unrolling needs more than 17 output events");
}

void emptyAndOversized() {
  const int64_t huge = std::numeric_limits<int64_t>::max();
  const auto document =
      structured({loop(0, {loop(huge, {event("wait")})}), loop(huge, {})});
  const auto plan = planUnroll(document, 0);
  assert(plan.occurrences == 0 && plan.events.size() == 4);
  assert(plan.events[0].occurrences == 0);
  assert(!plan.events[1].occurrences);
  assert(plan.events[3].occurrences == 0);

  const auto oversized = structured({loop(huge, {loop(3, {event("play")})})});
  checkError<UnrollEventLimit>(oversized, 256,
                               "unrolling needs more than 256 output events");
}

void formatAndStructure() {
  const auto flat =
      planUnroll(Value::Object{{"format", "cudaq-pulse.controller/1"}}, 0);
  assert(flat.passthrough && flat.events.empty());
  checkError<std::invalid_argument>(
      Value::Object{{"format", "cudaq-pulse.controller/2"}}, 0,
      "cannot unroll a format /2 program without 'lines'");
  checkError<std::invalid_argument>(
      structured({event("loop")}), 1,
      "unroll() expects a nonnegative trip count");
  checkError<std::invalid_argument>(
      structured({loop(0, {event("z"), event("a")})}), 0,
      "cannot unroll events of kind 'a', 'z'");
}

void expandFromNonzeroIteration() {
  Value answer = Value::Object{
      {"kind", "answer"},
      {"link", Value(int64_t(0))},
      {"function", "decode"},
      {"wait", "blocking"},
      {"start_cycles", Value(int64_t(3))},
      {"duration_cycles", Value(int64_t(2))},
      {"iteration", Value::Array{Value()}},
  };
  Value condition = Value::Object{
      {"branch", Value(int64_t(0))},
      {"arm", Value(true)},
      {"answers", Value::Array{Value(int64_t(1))}},
      {"test", "answer"},
      {"expression", Value::Object{{"answer", Value(int64_t(1))},
                                   {"result", Value(int64_t(0))}}}};
  Value sync = Value::Object{{"kind", "sync"},
                             {"lines", Value::Array{}},
                             {"conditions", Value::Array{std::move(condition)}},
                             {"start_cycles", Value(int64_t(5))},
                             {"duration_cycles", Value(int64_t(0))},
                             {"iteration", Value::Array{Value()}}};
  auto rolled = loop(2, {std::move(answer), std::move(sync)});
  rolled.set("period_cycles", Value(int64_t(12)));
  rolled.set("first_iteration", Value(int64_t(7)));
  const auto flat = unrollController(structured({std::move(rolled)}), 4);
  const auto &events = std::get<Value::Array>(flat.find("events")->data);
  assert(events.size() == 4);
  for (int64_t round = 0; round < 2; ++round) {
    const auto &event = events[round * 2 + 1];
    assert(std::get<int64_t>(event.find("start_cycles")->data) ==
           5 + 12 * round);
    const auto &iteration =
        std::get<Value::Array>(event.find("iteration")->data);
    assert(std::get<int64_t>(iteration.at(0).data) == 7 + round);
    const auto &guard =
        std::get<Value::Array>(event.find("conditions")->data).at(0);
    assert(std::get<int64_t>(guard.find("branch")->data) == round);
    const auto &references =
        std::get<Value::Array>(guard.find("answers")->data);
    assert(std::get<int64_t>(references.at(0).data) == 2 * round);
    assert(std::get<int64_t>(guard.find("expression")->find("answer")->data) ==
           2 * round);
  }
}

} // namespace

int main() {
  nestedCounts();
  emptyAndOversized();
  formatAndStructure();
  expandFromNonzeroIteration();
}
