// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerExport.h"

#include "Errors.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace cudaq_pulse::controller_export {
namespace {

using Owners = std::set<int64_t>;

Value::Array &array(Value &item, std::string_view key) {
  return std::get<Value::Array>(item.find(key)->data);
}

const Value::Array &array(const Value &item, std::string_view key) {
  return std::get<Value::Array>(item.find(key)->data);
}

Value::Object &object(Value &item, std::string_view key) {
  return std::get<Value::Object>(item.find(key)->data);
}

std::string_view text(const Value &item, std::string_view key) {
  return std::get<std::string>(item.find(key)->data);
}

std::optional<int64_t> integer(const Value &item, std::string_view key) {
  if (const auto *value = item.find(key))
    if (const auto *number = std::get_if<int64_t>(&value->data))
      return *number;
  return std::nullopt;
}

int64_t indexOf(const Value &value) { return std::get<int64_t>(value.data); }

bool onLine(std::string_view kind) {
  return kind == "drive" || kind == "readout" || kind == "probe" ||
         kind == "wait";
}

/// The reference writer rounds every upper time field up and lower bounds
/// down, including when a relative time is negative.
class ControllerClock {
public:
  explicit ControllerClock(pulse::ControllerAttr controller)
      : num(controller.getClockRatioNumerator()),
        den(controller.getClockRatioDenominator()) {}

  void apply(Value &program) const {
    if (num == den)
      return;
    auto original = std::get<double>(program.find("clock_ghz")->data);
    program.set("program_clock_ghz", Value(original));
    program.set("clock_ghz", Value(original * factor()));
    for (auto &event : array(program, "events")) {
      times(event,
            {"start_cycles", "duration_cycles", "end_cycles", "max_cycles"});
      if (auto low = integer(event, "min_cycles"))
        event.set("min_cycles", Value(cycles(*low, false)));
      if (auto *updates = event.find("frame_updates"))
        for (auto &update : std::get<Value::Array>(updates->data))
          times(update, {"start_cycles"});
      if (auto *tree = event.find("waveform"))
        waveform(*tree);
      if (auto *windows = event.find("acquisitions"))
        for (auto &window : std::get<Value::Array>(windows->data)) {
          times(window, {"offset_cycles", "window_cycles"});
          waveform(*window.find("weights"));
        }
    }
    for (auto &segment : array(program, "segments")) {
      times(segment, {"start_cycles", "max_shift_cycles"});
      if (auto low = integer(segment, "min_shift_cycles"))
        segment.set("min_shift_cycles", Value(cycles(*low, false)));
    }
    for (auto &call : array(program, "calls"))
      times(call, {"submit_cycles", "submit_duration_cycles", "due_cycles",
                   "deadline_cycles", "exposed_cycles", "first_use_cycles",
                   "taken_cycles"});
  }

private:
  double factor() const {
    return static_cast<double>(num) / static_cast<double>(den);
  }

  int64_t cycles(int64_t time, bool upper) const {
    auto scaled = static_cast<__int128>(time) * num;
    auto remainder = scaled % den;
    auto rounded = scaled / den + (upper ? remainder > 0 : -(remainder < 0));
    if (rounded > INT64_MAX || rounded < INT64_MIN)
      throw std::overflow_error(
          "controller time is outside the supported range");
    return static_cast<int64_t>(rounded);
  }

  void times(Value &entry,
             std::initializer_list<std::string_view> fields) const {
    for (auto field : fields)
      if (auto value = integer(entry, field))
        entry.set(std::string(field), Value(cycles(*value, true)));
  }

  void waveform(Value &tree) const {
    if (std::holds_alternative<std::monostate>(tree.data))
      return;
    const auto shape = text(tree, "shape");
    if (auto *params = tree.find("params"))
      for (auto &[name, value] : std::get<Value::Object>(params->data)) {
        const bool scaled =
            (name == "duration" &&
             (shape == "square" || shape == "gaussian" || shape == "drag" ||
              shape == "gaussian_square" || shape == "cosine" ||
              shape == "tanh_ramp" || shape == "custom")) ||
            (name == "sigma" &&
             (shape == "gaussian" || shape == "drag" ||
              shape == "gaussian_square" || shape == "tanh_ramp")) ||
            (name == "beta" && shape == "drag") ||
            (name == "risefall" && shape == "gaussian_square");
        if (scaled)
          if (auto *number = std::get_if<double>(&value.data))
            *number *= factor();
      }
    if (auto *children = tree.find("of"))
      for (auto &child : std::get<Value::Array>(children->data))
        waveform(child);
  }

  int64_t num, den;
};

std::vector<int64_t> ownersOfLines(const Value::Array &lines,
                                   pulse::ControlSystemAttr control) {
  std::map<std::pair<std::string_view, int64_t>, int64_t> owners;
  for (auto row : control.getLines()) {
    std::string_view role =
        row.getKind() == pulse::LineKind::Drive ? "drive" : "readout";
    for (int64_t qudit : row.getQudits())
      owners[{role, qudit}] = row.getController();
  }
  std::vector<int64_t> result;
  result.reserve(lines.size());
  for (const auto &line : lines) {
    auto owner = owners.find({text(line, "role"), *integer(line, "qudit")});
    if (owner == owners.end())
      throw ControllerLimitError("line " +
                                 std::to_string(*integer(line, "line")) +
                                 " is on no controller");
    result.push_back(owner->second);
  }
  return result;
}

/// Select placements before moving records so their global indices continue
/// to identify readouts, answers and syncs across independently read parts.
class ControllerParts {
public:
  ControllerParts(Value &program, pulse::ControlSystemAttr control)
      : program(program), lines(array(program, "lines")),
        events(array(program, "events")),
        count(control.getControllers().size()),
        lineOwners(ownersOfLines(lines, control)),
        used(lineOwners.begin(), lineOwners.end()) {
    if (std::any_of(events.begin(), events.end(), [](const Value &event) {
          return text(event, "kind") == "answer";
        }))
      for (const auto &event : events)
        if (onLine(text(event, "kind"))) {
          const auto owner = lineOwners.at(*integer(event, "line"));
          for (const auto &condition : array(event, "conditions"))
            for (const auto &ref : array(condition, "answers"))
              takers[indexOf(ref)].insert(owner);
          collectAnswers(event, owner);
        }
  }

  int64_t select(int64_t selector) {
    if (selector < 0) {
      selector = implicit();
    }
    std::vector<bool> keep;
    keep.reserve(events.size());
    for (auto &event : events)
      keep.push_back(selected(event, selector));
    Value::Array chosen;
    std::set<std::string> functions;
    for (size_t i = 0; i < events.size(); ++i) {
      if (!keep[i])
        continue;
      auto &event = events[i];
      const auto kind = text(event, "kind");
      if (kind == "submit" || kind == "answer")
        functions.emplace(text(event, "function"));
      chosen.push_back(std::move(event));
    }
    events = std::move(chosen);
    std::erase_if(lines, [&](const Value &line) {
      return lineOwners.at(*integer(line, "line")) != selector;
    });
    program.set("controller", Value(selector));
    std::erase_if(std::get<Value::Object>(program.data), [](const auto &entry) {
      return entry.first == "frame_state";
    });
    if (program.find("runtime_tones")) {
      auto &tones = object(program, "runtime_tones");
      std::erase_if(tones, [&](const auto &entry) {
        auto line = integer(entry.second, "line");
        return line && lineOwners.at(*line) != selector;
      });
      if (tones.empty())
        std::erase_if(
            std::get<Value::Object>(program.data),
            [](const auto &entry) { return entry.first == "runtime_tones"; });
    }
    pruneClassical(functions, selector);
    return selector;
  }

private:
  void collectAnswers(const Value &value, int64_t owner) {
    if (auto *fields = std::get_if<Value::Object>(&value.data)) {
      if (auto answer = integer(value, "answer"))
        takers[*answer].insert(owner);
      for (const auto &[name, item] : *fields)
        collectAnswers(item, owner);
    } else if (auto *items = std::get_if<Value::Array>(&value.data)) {
      for (const auto &item : *items)
        collectAnswers(item, owner);
    }
  }

  Owners callers(const Value &event) const {
    if (auto instance = integer(event, "controller"))
      return {*instance};
    Owners found;
    if (text(event, "kind") == "submit") {
      for (const auto &ref : array(event, "measurements")) {
        auto line = integer(events.at(indexOf(ref)), "line");
        if (line)
          found.insert(lineOwners.at(*line));
      }
    } else if (auto at = takers.find(*integer(event, "index"));
               at != takers.end()) {
      found = at->second;
    }
    if (!found.empty())
      return found;
    const auto *link =
        program.find("links")->find(std::to_string(*integer(event, "link")));
    const auto *flag = link ? link->find("per_controller") : nullptr;
    if (!used.empty() && (!flag || !std::get<bool>(flag->data)))
      return used;
    return {0};
  }

  int64_t implicit() const {
    if (used.size() > 1) {
      std::string names;
      for (auto owner : used) {
        if (!names.empty())
          names += ", ";
        names += "controllers[" + std::to_string(owner) + "]";
      }
      throw InvalidValue(
          "the program plays lines of " + std::to_string(used.size()) +
          " controllers (" + names + "); pass controller= (0 to " +
          std::to_string(count - 1) + ") to export one controller's program");
    }
    if (!used.empty())
      return *used.begin();
    Owners calling;
    for (const auto &event : events)
      if (auto kind = text(event, "kind");
          kind == "submit" || kind == "answer") {
        auto parts = callers(event);
        calling.insert(parts.begin(), parts.end());
      }
    if (calling.size() > 1)
      throw InvalidValue("the program makes calls on several controllers");
    return calling.empty() ? 0 : *calling.begin();
  }

  bool selected(Value &event, int64_t selector) {
    auto kind = text(event, "kind");
    if (onLine(kind))
      return lineOwners.at(*integer(event, "line")) == selector;
    if (kind == "submit" || kind == "answer")
      return callers(event).contains(selector);
    if (kind != "sync")
      return used.contains(selector);
    auto &joined = array(event, "lines");
    std::erase_if(joined, [&](const Value &line) {
      return lineOwners.at(indexOf(line)) != selector;
    });
    auto &conditions = array(event, "conditions");
    std::erase_if(conditions, [&](const Value &condition) {
      const auto &answers = array(condition, "answers");
      return std::any_of(answers.begin(), answers.end(), [&](const Value &ref) {
        return integer(events.at(indexOf(ref)), "controller")
                   .value_or(selector) != selector;
      });
    });
    return !joined.empty();
  }

  void pruneClassical(const std::set<std::string> &functions,
                      int64_t selector) {
    std::set<std::string> links;
    auto &manifest = array(*program.find("manifest"), "functions");
    std::erase_if(manifest, [&](const Value &function) {
      if (!functions.contains(std::string(text(function, "name"))))
        return true;
      links.insert(std::to_string(*integer(function, "link")));
      return false;
    });
    std::erase_if(object(program, "links"), [&](const auto &item) {
      return !links.contains(item.first);
    });
    std::erase_if(array(program, "calls"), [&](const Value &call) {
      return !functions.contains(std::string(text(call, "function"))) ||
             integer(call, "controller").value_or(selector) != selector;
    });
  }

  Value &program;
  Value::Array &lines, &events;
  size_t count;
  std::vector<int64_t> lineOwners;
  Owners used;
  std::map<int64_t, Owners> takers;
};

} // namespace

void selectFlatController(mlir::ModuleOp module, Value &program,
                          int64_t selector) {
  auto control = pulse::controlSystemOf(module);
  if (!control || control.getControllers().empty())
    return;
  const auto controllers = control.getControllers();
  if (controllers.size() > 1)
    selector = ControllerParts(program, control).select(selector);
  else
    selector = 0;
  ControllerClock(controllers[selector]).apply(program);
}

void selectControllerDetailPart(mlir::ModuleOp module, Value &program,
                                int64_t selector) {
  auto control = pulse::controlSystemOf(module);
  if (!control || control.getControllers().empty()) {
    if (selector != 0)
      throw InvalidValue("controller index is outside the control system");
    return;
  }
  auto controllers = control.getControllers();
  if (selector < 0 || static_cast<uint64_t>(selector) >= controllers.size())
    throw InvalidValue("controller index is outside the control system");

  if (controllers.size() > 1) {
    auto &lines = array(program, "lines");
    auto owners = ownersOfLines(lines, control);
    const bool plays =
        std::find(owners.begin(), owners.end(), selector) != owners.end();
    std::erase_if(array(program, "events"), [&](const Value &record) {
      auto line = integer(record, "line");
      return line ? owners.at(*line) != selector : !plays;
    });
    std::erase_if(lines, [&](const Value &line) {
      return owners.at(*integer(line, "line")) != selector;
    });
  }
  ControllerClock(controllers[selector]).apply(program);
}

Value emulatorArtifact(Value program) {
  Value::Array events;
  const auto &segments = array(program, "segments");
  for (const auto &source : array(program, "events")) {
    auto kind = text(source, "kind");
    if (!onLine(kind) && kind != "submit" && kind != "answer")
      continue;
    int64_t segment = integer(source, "segment").value_or(0);
    if (segment < 0 || static_cast<uint64_t>(segment) >= segments.size())
      throw InvalidValue("emulator event refers to an unknown timing segment");
    Value event = Value::Object{
        {"kind", *source.find("kind")},
        {"line", *source.find("line")},
        {"link", source.find("link") ? *source.find("link") : Value{}},
        {"qudit", *source.find("qudit")},
        {"start_cycles", *source.find("start_cycles")},
        {"duration_cycles", *source.find("duration_cycles")},
        {"segment", Value(segment)},
        {"segment_start_cycles", *segments[segment].find("start_cycles")}};
    if (auto *qudits = source.find("qudits"))
      event.set("qudits", *qudits);
    events.push_back(std::move(event));
  }
  Value artifact = Value::Object{{"format", "cudaq-pulse.emulation/1"},
                                 {"events", std::move(events)}};
  for (const char *key :
       {"clock_ghz", "program_clock_ghz", "reference_clock_ghz", "controller",
        "links", "segments", "calls", "manifest"})
    if (auto *field = program.find(key))
      artifact.set(key, std::move(*field));
  return artifact;
}

} // namespace cudaq_pulse::controller_export
