// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerUnroll.h"

#include <algorithm>
#include <array>
#include <set>
#include <string_view>
#include <variant>

namespace cudaq_pulse::controller_export {
namespace {

using Count = std::optional<std::size_t>;

const Value &required(const Value &object, std::string_view key) {
  if (const auto *value = object.find(key))
    return *value;
  throw std::invalid_argument("cannot unroll a format /2 program without " +
                              pythonRepr(Value(std::string(key))));
}

const Value::Array &array(const Value &value, std::string_view message) {
  if (const auto *items = std::get_if<Value::Array>(&value.data))
    return *items;
  throw std::invalid_argument(std::string(message));
}

Count add(Count a, Count b, std::size_t limit) {
  if (!a || !b || *b > limit - *a)
    return std::nullopt;
  return *a + *b;
}

Count multiply(Count body, uint64_t trips, std::size_t limit) {
  if (trips == 0 || body == Count{0})
    return 0;
  if (!body || trips > limit / *body)
    return std::nullopt;
  return *body * static_cast<std::size_t>(trips);
}

struct Scope {
  const Value::Array *items;
  std::optional<std::size_t> loop;
  uint64_t trips;
  std::size_t next = 0;
  Count occurrences = 0;
};

} // namespace

UnrollPlan planUnroll(const Value &document, std::size_t maxEvents) {
  if (!std::holds_alternative<Value::Object>(document.data))
    throw std::invalid_argument("unroll() takes an exported program object");
  const auto *format = document.find("format");
  if (!format)
    throw std::invalid_argument("unroll() takes a program with a format");
  const auto *name = std::get_if<std::string>(&format->data);
  UnrollPlan result;
  if (name && *name == "cudaq-pulse.controller/1") {
    result.passthrough = true;
    return result;
  }
  if (!name || *name != "cudaq-pulse.controller/2")
    throw std::invalid_argument("cannot unroll format " + pythonRepr(*format));

  array(required(document, "lines"), "unroll() expects a line array");
  array(required(document, "waveforms"), "unroll() expects a waveform array");
  const auto &events =
      array(required(document, "events"), "unroll() expects an event array");
  const auto &controller = required(document, "controller");
  if (!std::holds_alternative<std::monostate>(controller.data) &&
      !std::holds_alternative<Value::Object>(controller.data))
    throw std::invalid_argument("unroll() expects a controller object or null");
  if (!std::holds_alternative<Value::Object>(required(document, "links").data))
    throw std::invalid_argument("unroll() expects a link object");

  // Each scope's count can overflow independently of its parents. A
  // zero-trip loop remains empty even when its body exceeds maxEvents.
  std::vector<Scope> scopes{{&events, std::nullopt, 1}};
  const Count one = maxEvents > 0 ? Count{1} : std::nullopt;
  Count total;
  std::set<std::string_view> unknown;
  constexpr std::array<std::string_view, 7> leaves = {
      "play", "readout", "wait", "sync", "call", "answer", "frame_update"};

  while (!scopes.empty()) {
    auto &scope = scopes.back();
    if (scope.next == scope.items->size()) {
      const auto loop = scope.loop;
      const Count count = multiply(scope.occurrences, scope.trips, maxEvents);
      scopes.pop_back();
      if (loop) {
        auto &event = result.events[*loop];
        event.subtreeEnd = result.events.size();
        event.occurrences = count;
        auto &parent = scopes.back();
        parent.occurrences = add(parent.occurrences, count, maxEvents);
      } else {
        total = count;
      }
      continue;
    }

    const auto &event = (*scope.items)[scope.next++];
    const auto *kind = event.find("kind");
    const auto *tag = kind ? std::get_if<std::string>(&kind->data) : nullptr;
    if (!tag)
      throw std::invalid_argument("unroll() expects an event kind string");
    const std::size_t ordinal = result.events.size();
    if (*tag == "loop") {
      const auto *trips = event.find("trips");
      const auto *count = trips ? std::get_if<int64_t>(&trips->data) : nullptr;
      if (!count || *count < 0)
        throw std::invalid_argument(
            "unroll() expects a nonnegative trip count");
      const auto *body = event.find("body");
      if (!body)
        throw std::invalid_argument("unroll() expects a loop body");
      const auto &items = array(*body, "unroll() expects a loop body array");
      result.events.push_back({&event, 0, std::nullopt});
      scopes.push_back({&items, ordinal, static_cast<uint64_t>(*count)});
    } else {
      if (std::ranges::find(leaves, *tag) == leaves.end())
        unknown.insert(*tag);
      result.events.push_back({&event, ordinal + 1, one});
      scope.occurrences = add(scope.occurrences, one, maxEvents);
    }
  }

  if (!unknown.empty()) {
    std::string message = "cannot unroll events of kind ";
    for (auto kind : unknown) {
      if (kind != *unknown.begin())
        message += ", ";
      message += pythonRepr(Value(std::string(kind)));
    }
    throw std::invalid_argument(message);
  }
  if (!total)
    throw UnrollEventLimit("unrolling needs more than " +
                           std::to_string(maxEvents) + " output events");
  result.occurrences = *total;
  return result;
}

} // namespace cudaq_pulse::controller_export
