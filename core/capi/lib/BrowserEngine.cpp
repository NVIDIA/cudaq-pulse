// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "BrowserEvents.h"
#include "cudaq-pulse-c/cudaq_pulse.h"

#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
namespace json = llvm::json;

constexpr size_t maxSourceBytes = 2 * 1024 * 1024;
constexpr size_t maxArtifactBytes = 64 * 1024 * 1024;
constexpr size_t maxWaveformPreviewSamples = 200000;
constexpr size_t maxEvents = 20000;
constexpr size_t maxPoints = 10000;
constexpr size_t maxSteps = 100000;
constexpr size_t maxBranchNodes = 2048;
constexpr size_t maxPendingDensityCells = 2000000;
constexpr size_t maxCheckpoints = 1000;
constexpr size_t maxShots = 1000000;
constexpr size_t maxShotColumns = 4000000;
constexpr double minimumBranchWeight = 1e-14;
constexpr double timeTolerance = 1e-9;

using Module = std::unique_ptr<std::remove_pointer_t<cqp_module>,
                               decltype(&cqp_module_free)>;

template <typename T>
T sized() {
  T table{};
  table.size = sizeof(table);
  return table;
}

struct OwnedBuffer {
  cqp_buffer data{};
  ~OwnedBuffer() { cqp_buffer_free(data); }
};

void check(cqp_status status) {
  if (status != CQP_OK) {
    const cqp_error *error = cqp_last_error();
    throw std::runtime_error(error->message ? error->message
                                            : "Pulse C ABI failed");
  }
}

std::string encodeJSON(const json::Value &value) {
  std::string encoded;
  llvm::raw_string_ostream stream(encoded);
  stream << value;
  return encoded;
}

cqp_load_text text(llvm::StringRef value) {
  return {value.data(), value.size()};
}

template <typename T>
std::vector<T> numbers(const json::Object &options, llvm::StringRef key) {
  const auto *values = options.getArray(key);
  if (!values) {
    if (options.get(key))
      throw std::invalid_argument(key.str() + " must be an array");
    return {};
  }
  if (values->size() > 4096)
    throw std::invalid_argument(key.str() +
                                " exceeds the maximum carrier span");
  std::vector<T> result;
  for (const auto &value : *values) {
    if constexpr (std::is_integral_v<T>) {
      auto integer = value.getAsInteger();
      if (!integer)
        throw std::invalid_argument(key.str() + " must contain integers");
      result.push_back(*integer);
    } else {
      auto number = value.getAsNumber();
      if (!number || !std::isfinite(*number))
        throw std::invalid_argument(key.str() + " must contain finite numbers");
      result.push_back(*number);
    }
  }
  return result;
}

void controlFields(const json::Object &object,
                   std::initializer_list<llvm::StringRef> allowed,
                   llvm::StringRef section = "control_attributes") {
  for (const auto &field : object) {
    const llvm::StringRef name = field.first;
    if (std::find(allowed.begin(), allowed.end(), name) == allowed.end())
      throw std::invalid_argument("Unknown " + section.str() + " field " +
                                  name.str());
  }
}

int64_t controlInteger(const json::Object &object, llvm::StringRef key,
                       std::optional<int64_t> fallback = std::nullopt) {
  if (!object.get(key) && fallback)
    return *fallback;
  const auto value = object.getInteger(key);
  if (!value)
    throw std::invalid_argument(key.str() + " must be an integer");
  return *value;
}

double controlNumber(const json::Object &object, llvm::StringRef key,
                     std::optional<double> fallback = std::nullopt) {
  if (!object.get(key) && fallback)
    return *fallback;
  const auto value = object.getNumber(key);
  if (!value || !std::isfinite(*value) || *value < 0)
    throw std::invalid_argument(key.str() +
                                " must be a finite nonnegative number");
  return *value;
}

bool controlFlag(const json::Object &object, llvm::StringRef key) {
  if (!object.get(key))
    return false;
  const auto value = object.getBoolean(key);
  if (!value)
    throw std::invalid_argument(key.str() + " must be a boolean");
  return *value;
}

template <typename Fn>
void controlRows(const json::Object &object, llvm::StringRef key, Fn fn) {
  if (!object.get(key))
    return;
  const auto *rows = object.getArray(key);
  if (!rows || rows->size() > 4096)
    throw std::invalid_argument(key.str() +
                                " must be an array of up to 4096 rows");
  for (const auto &row : *rows) {
    const auto *fields = row.getAsObject();
    if (!fields)
      throw std::invalid_argument(key.str() + " must contain object rows");
    fn(*fields);
  }
}

struct ControlAttributes {
  std::vector<cqp_control_line_input> lines;
  std::vector<cqp_control_controller_input> controllers;
  std::vector<std::vector<cqp_control_peer_input>> peers;
  std::vector<cqp_control_program_limit_input> limits;
  std::optional<std::vector<int64_t>> alignment;
  std::map<int64_t, double> returnDelays;
  int64_t acquisitionStopDeadCycles = 0;
  const bool explicitLines;

  explicit ControlAttributes(const json::Object &options)
      : explicitLines(options.get("lines") != nullptr) {
    controlFields(options, {"controllers", "lines", "program_limits",
                            "unclocked_alignment_tolerances"});
    controlRows(options, "lines", [&](const json::Object &line) {
      controlFields(line, {"kind", "qudit", "owner", "delay_cycles",
                           "fine_delay_ns", "return_delay_ns"});
      const auto kind = line.getString("kind");
      if (kind != "drive" && kind != "readout")
        throw std::invalid_argument("Line kind must be drive or readout");
      const auto qudit = controlInteger(line, "qudit");
      const auto fine = controlNumber(line, "fine_delay_ns", 0);
      if (line.get("return_delay_ns")) {
        if (kind != "readout")
          throw std::invalid_argument(
              "Only a readout line can state return_delay_ns");
        const auto returned = controlNumber(line, "return_delay_ns");
        if (returned > 0 || fine > 0)
          returnDelays.emplace(qudit, returned + fine);
      }
      lines.push_back(
          {static_cast<uint8_t>(kind == "readout" ? CQP_CONTROL_LINE_READOUT
                                                  : CQP_CONTROL_LINE_DRIVE),
           qudit, controlInteger(line, "owner"),
           controlInteger(line, "delay_cycles", 0), fine});
    });
    controlRows(options, "controllers", [&](const json::Object &controller) {
      controlFields(controller,
                    {"grid_cycles", "clock_ratio_numerator",
                     "clock_ratio_denominator", "feedback_latency_cycles",
                     "peer_latency_cycles", "peers", "start_uncertainty_cycles",
                     "persistent_frames", "blocks_on_calls",
                     "acquisition_stop_dead_cycles"});
      const auto stop =
          controlInteger(controller, "acquisition_stop_dead_cycles", 0);
      if (stop < 0)
        throw std::invalid_argument(
            "acquisition_stop_dead_cycles must be nonnegative");
      acquisitionStopDeadCycles = std::max(acquisitionStopDeadCycles, stop);
      uint32_t flags = 0;
      if (controller.get("peer_latency_cycles"))
        flags |= CQP_CONTROL_PEER_LATENCY_STATED;
      if (controlFlag(controller, "persistent_frames"))
        flags |= CQP_CONTROL_PERSISTENT_FRAMES;
      if (controlFlag(controller, "blocks_on_calls"))
        flags |= CQP_CONTROL_BLOCKS_ON_CALLS;
      auto &rows = peers.emplace_back();
      controlRows(controller, "peers", [&](const json::Object &peer) {
        controlFields(peer, {"controller", "latency_cycles"});
        rows.push_back({controlInteger(peer, "controller"),
                        controlInteger(peer, "latency_cycles")});
      });
      controllers.push_back(
          {controlInteger(controller, "grid_cycles", 1),
           controlInteger(controller, "clock_ratio_numerator", 1),
           controlInteger(controller, "clock_ratio_denominator", 1),
           controlInteger(controller, "feedback_latency_cycles", 0),
           controlInteger(controller, "peer_latency_cycles", 0), nullptr, 0,
           controlInteger(controller, "start_uncertainty_cycles", 0), flags});
    });
    controlRows(options, "program_limits", [&](const json::Object &limit) {
      controlFields(limit, {"controller", "duration_ns", "name"});
      const auto name = limit.getString("name");
      if (limit.get("name") && !name)
        throw std::invalid_argument("Program limit name must be text");
      const auto label = name.value_or("");
      // The request owns all JSON strings through compilation.
      limits.push_back({controlInteger(limit, "controller"),
                        controlNumber(limit, "duration_ns"),
                        {label.data(), label.size()}});
    });
    if (options.get("unclocked_alignment_tolerances"))
      alignment = numbers<int64_t>(options, "unclocked_alignment_tolerances");
  }

  static std::optional<ControlAttributes> read(const json::Object &options) {
    if (!options.get("control_attributes"))
      return std::nullopt;
    const auto *control = options.getObject("control_attributes");
    if (!control)
      throw std::invalid_argument("control_attributes must be an object");
    return ControlAttributes(*control);
  }

  void validateSource(cqp_module module, double clock, bool generic) const {
    OwnedBuffer printed;
    check(cqp_module_print(module, CQP_IR_PULSE, &printed.data));
    const llvm::StringRef source(
        reinterpret_cast<const char *>(printed.data.data), printed.data.size);
    auto control =
        source.split("#pulse.control_system<clock_period_fs = ").second;
    if (!control.empty()) {
      uint64_t numerator, denominator = 1;
      if (control.consumeInteger(10, numerator) ||
          (control.consume_front("/") &&
           control.consumeInteger(10, denominator)) ||
          numerator == 0 || denominator == 0)
        throw std::invalid_argument(
            "The source has an invalid controller clock");
      const double sourceClock = 1e6 * static_cast<double>(denominator) /
                                 static_cast<double>(numerator);
      if (std::abs(sourceClock - clock) / clock > 1e-12)
        throw std::invalid_argument(
            "The source clock differs from the composed control-system clock");
    }
    if ((!lines.empty() || !controllers.empty()) &&
        (source.contains("#pulse.line<") ||
         source.contains("#pulse.controller<")))
      throw std::invalid_argument(
          "A control composition cannot replace controllers or lines authored "
          "in the Pulse MLIR");
    if (!limits.empty() && source.contains("pulse.program_limits = "))
      throw std::invalid_argument("A control composition cannot replace "
                                  "program limits authored in the Pulse MLIR");
    if (alignment && source.contains("pulse.unclocked_alignment_tolerances = "))
      throw std::invalid_argument(
          "A control composition cannot replace alignment tolerances authored "
          "in the Pulse MLIR");
    if (generic && source.contains("pulse.schedule_block") &&
        source.contains("max_duration_cycles = "))
      throw std::invalid_argument(
          "Use an allocated @main entry to retain authored schedule block "
          "budgets with a control composition");
  }

  void apply(cqp_module module, double clock, bool includeDelays = true) const {
    auto bound = controllers;
    for (size_t index = 0; index < bound.size(); ++index) {
      bound[index].peers = peers[index].data();
      bound[index].peer_count = peers[index].size();
    }
    auto input = sized<cqp_control_system_input>();
    input.version = CQP_CONTROL_SYSTEM_INPUT_VERSION;
    input.clock_ghz = clock;
    input.max_duration_cycles = -1;
    auto projection = lines;
    if (!includeDelays)
      for (auto &line : projection) {
        line.delay_cycles = 0;
        line.fine_delay_ns = 0;
      }
    input.lines = projection.data();
    input.line_count = projection.size();
    input.controllers = bound.data();
    input.controller_count = bound.size();
    input.program_limits = limits.data();
    input.program_limit_count = limits.size();
    if (alignment)
      input.unclocked_alignment_tolerances = {alignment->data(),
                                              alignment->size()};
    else
      input.size =
          offsetof(cqp_control_system_input, unclocked_alignment_tolerances);
    check(cqp_control_system_attributes(module, &input));
  }

  void validateLineOwnership(cqp_module module) const {
    if (!explicitLines)
      return;
    auto sites = sized<cqp_site_table>();
    check(cqp_module_site_tree(module, &sites));
    OwnedBuffer storage{sites.storage};
    std::set<std::pair<uint8_t, int64_t>> owned;
    for (const auto &line : lines)
      owned.emplace(line.kind, line.qudit);

    const auto checkLine = [&](int64_t index) {
      if (index < 0)
        return;
      const auto &line = sites.lines[index];
      if (line.role != CQP_SITE_DRIVE_LINE &&
          line.role != CQP_SITE_READOUT_LINE)
        return;
      const bool readout = line.role == CQP_SITE_READOUT_LINE;
      const auto kind =
          readout ? CQP_CONTROL_LINE_READOUT : CQP_CONTROL_LINE_DRIVE;
      if (line.carrier < 0)
        throw std::invalid_argument(
            "Place used drive and readout lines on physical carriers to "
            "validate their control composition.");
      if (!owned.contains({kind, line.carrier}))
        throw std::invalid_argument(
            std::string("The control composition needs a ") +
            (readout ? "readout" : "drive") + " line for physical carrier " +
            std::to_string(line.carrier));
    };

    for (size_t index = 0; index < sites.row_count;) {
      const auto &row = sites.rows[index];
      if (row.kind == CQP_SITE_LOOP && row.trips == 0) {
        index = row.subtree_end;
        continue;
      }
      checkLine(row.line);
      checkLine(row.tone);
      if (row.kind == CQP_SITE_SYNC)
        for (size_t i = 0; i < row.operands.count; ++i)
          checkLine(sites.operands.data[row.operands.begin + i]);
      ++index;
    }
  }

  int64_t returnDelayCycles(int64_t qudit, double clock) const {
    const auto found = returnDelays.find(qudit);
    if (found == returnDelays.end())
      return 0;
    // The native detail reader rounds up the stated return and fine delay
    // together. The coarse output delay already placed the scheduled probe.
    const double cycles = std::ceil(found->second * clock - 1e-9);
    if (!(cycles < 0x1p63))
      throw std::overflow_error(
          "Readout return delay exceeds the supported cycle range");
    return static_cast<int64_t>(cycles);
  }
};

bool sameRate(double first, double second) {
  return std::isfinite(first) && std::isfinite(second) && first > 0 &&
         second > 0 &&
         std::abs(first - second) <= 1e-9 * std::max(first, second);
}

struct SharedLine {
  bool readout;
  int64_t owner;
  std::vector<int64_t> qudits;
  int64_t maxConcurrentTones;
  double clock;
  int64_t samplesNum;
  int64_t samplesDen;
  int64_t frequencyLimit;
  int64_t waveformLimit;

  std::string label() const {
    std::string result =
        "Controller " + std::to_string(owner) +
        (readout ? " shared readout line [" : " shared drive line [");
    for (size_t index = 0; index < qudits.size(); ++index) {
      if (index)
        result += ", ";
      result += std::to_string(qudits[index]);
    }
    return result + "]";
  }

  bool contains(int64_t qudit) const {
    return std::binary_search(qudits.begin(), qudits.end(), qudit);
  }
};

void readSharedLines(const json::Object &options,
                     const std::optional<ControlAttributes> &control,
                     double programClock, double fallbackRate,
                     const std::vector<double> &controllerRates, bool readout,
                     std::vector<SharedLine> &groups) {
  const llvm::StringRef key =
      readout ? "shared_readout_lines" : "shared_drive_lines";
  if (!options.get(key))
    return;
  std::map<int64_t, const cqp_control_line_input *> owned;
  if (control)
    for (const auto &line : control->lines)
      if (line.kind ==
              (readout ? CQP_CONTROL_LINE_READOUT : CQP_CONTROL_LINE_DRIVE) &&
          !owned.emplace(line.qudit, &line).second)
        throw std::invalid_argument(
            "Shared output ownership requires distinct logical lines by role");
  std::set<int64_t> members;
  controlRows(options, key, [&](const json::Object &row) {
    controlFields(row,
                  {"owner", "qudits", "max_concurrent_tones", "clock_ghz",
                   "sample_rate_ghz", "samples_num", "samples_den",
                   "max_frequencies_per_line", "waveform_memory_samples"},
                  key);
    SharedLine group{readout,
                     controlInteger(row, "owner"),
                     numbers<int64_t>(row, "qudits"),
                     controlInteger(row, "max_concurrent_tones"),
                     controlNumber(row, "clock_ghz"),
                     controlInteger(row, "samples_num"),
                     controlInteger(row, "samples_den"),
                     controlInteger(row, "max_frequencies_per_line", -1),
                     controlInteger(row, "waveform_memory_samples", -1)};
    if (!control || group.owner < 0 ||
        static_cast<uint64_t>(group.owner) >= control->controllers.size())
      throw std::invalid_argument(
          "A shared line needs a composed controller owner");
    if (group.qudits.size() < 2 || group.maxConcurrentTones < 1 ||
        static_cast<uint64_t>(group.maxConcurrentTones) > group.qudits.size())
      throw std::invalid_argument("A shared line needs at least two "
                                  "carriers and a valid tone capacity");
    if ((row.get("max_frequencies_per_line") && group.frequencyLimit < 1) ||
        (row.get("waveform_memory_samples") && group.waveformLimit < 1))
      throw std::invalid_argument(
          "Shared line frequency and waveform memory limits must be positive");
    std::sort(group.qudits.begin(), group.qudits.end());
    const cqp_control_line_input *first = nullptr;
    for (const auto qudit : group.qudits) {
      auto found = owned.find(qudit);
      if (qudit < 0 || !members.insert(qudit).second || found == owned.end() ||
          found->second->owner != group.owner)
        throw std::invalid_argument(group.label() +
                                    " requires distinct logical lines on its "
                                    "controller");
      if (!first)
        first = found->second;
      else if (found->second->delay_cycles != first->delay_cycles ||
               found->second->fine_delay_ns != first->fine_delay_ns)
        throw std::invalid_argument(group.label() +
                                    " needs one output delay for its members");
    }
    const auto &controller = control->controllers[group.owner];
    const auto rate = controlNumber(row, "sample_rate_ghz");
    const auto configuredRate =
        controllerRates.empty() ? fallbackRate : controllerRates[group.owner];
    if (group.samplesNum < 1 || group.samplesDen < 1 ||
        controller.clock_ratio_numerator < 1 ||
        controller.clock_ratio_denominator < 1 ||
        !sameRate(group.clock, programClock * controller.clock_ratio_numerator /
                                   controller.clock_ratio_denominator) ||
        !sameRate(rate, programClock * group.samplesNum / group.samplesDen) ||
        (configuredRate > 0 && !sameRate(rate, configuredRate)))
      throw std::invalid_argument(
          group.label() +
          " has sample or clock settings inconsistent with its controller");
    groups.push_back(std::move(group));
  });
}

struct Target {
  const std::string name;
  const std::string policy;
  const double clock;
  const std::vector<int64_t> carriers;
  const std::vector<double> driveFrequencies;
  const std::vector<double> readoutFrequencies;
  const std::vector<double> readoutDepletion;
  const cqp_schedule_options scheduling;
  const double sampleRate;
  const std::vector<double> controllerSampleRates;
  const bool place;
  const bool controllerExport;
  const int64_t controller;
  const int64_t controllerVersion;
  const std::optional<ControlAttributes> control;
  std::vector<SharedLine> sharedLines;
  bool ownCarrier = false;

  Target(llvm::StringRef name, const json::Object &options)
      : name(name.str()),
        policy(options.getString("schedule").value_or("asap").str()),
        clock(options.getNumber("clock_ghz").value_or(2)),
        carriers(options.get("carriers") ? numbers<int64_t>(options, "carriers")
                                         : std::vector<int64_t>{0}),
        driveFrequencies(numbers<double>(options, "drive_frequencies_hz")),
        readoutFrequencies(numbers<double>(options, "readout_frequencies_hz")),
        readoutDepletion(numbers<double>(options, "readout_depletion_ns")),
        scheduling{sizeof(cqp_schedule_options),
                   policy.c_str(),
                   options.getInteger("max_drives").value_or(-1),
                   options.getInteger("max_readouts").value_or(-1),
                   options.getInteger("readout_latency_cycles").value_or(0),
                   options.getInteger("switch_penalty_cycles").value_or(0)},
        sampleRate(sampleRateGHz(options)),
        controllerSampleRates(
            numbers<double>(options, "controller_sample_rates_ghz")),
        place(options.getBoolean("place_qudits").value_or(true)),
        controllerExport(exportRequested(options)),
        controller(controllerIndex(options)),
        controllerVersion(exportVersion(options)),
        control(ControlAttributes::read(options)) {
    if (!std::isfinite(clock) || clock <= 0)
      throw std::invalid_argument("clock_ghz must be positive");
    if (carriers.empty() ||
        std::any_of(carriers.begin(), carriers.end(),
                    [](int64_t carrier) { return carrier < 0; }))
      throw std::invalid_argument(
          "carriers must contain physical carrier indices");
    if (controllerVersion == 2 && controller > 0)
      throw std::invalid_argument(
          "Controller format /2 takes controller index 0");
    if (options.get("controller_sample_rates_ghz") &&
        (!control || controllerSampleRates.empty() ||
         controllerSampleRates.size() != control->controllers.size() ||
         std::any_of(controllerSampleRates.begin(), controllerSampleRates.end(),
                     [](double rate) { return rate <= 0; })))
      throw std::invalid_argument(
          "controller_sample_rates_ghz must give one positive waveform sample "
          "rate per composed controller");
    for (bool readout : {false, true})
      readSharedLines(options, control, clock, sampleRate,
                      controllerSampleRates, readout, sharedLines);
    if (!sharedLines.empty())
      ownCarrier = controlFlag(options, "own_carrier");
  }

  static double sampleRateGHz(const json::Object &options) {
    const auto *value = options.get("sample_rate_ghz");
    if (!value || value->kind() == json::Value::Null) {
      if (const auto *configuration = options.getObject("controller"))
        value = configuration->get("sample_rate_ghz");
    }
    if (!value || value->kind() == json::Value::Null)
      return 0;
    const auto rate = value->getAsNumber();
    if (!rate || !std::isfinite(*rate) || *rate <= 0)
      throw std::invalid_argument("The waveform sample rate must be positive");
    return *rate;
  }

  static int64_t controllerIndex(const json::Object &options) {
    if (!options.get("controller"))
      return -1;
    const auto *configuration = options.getObject("controller");
    if (!configuration)
      throw std::invalid_argument("controller options must be an object");
    if (!configuration->get("controller"))
      return -1;
    const auto index = configuration->getInteger("controller");
    if (!index || *index < 0)
      throw std::invalid_argument(
          "The controller index must be a nonnegative integer");
    return *index;
  }

  static bool exportRequested(const json::Object &options) {
    if (!options.get("controller_export"))
      return true;
    const auto flag = options.getBoolean("controller_export");
    if (!flag)
      throw std::invalid_argument("controller_export must be a boolean");
    return *flag;
  }

  static int64_t exportVersion(const json::Object &options) {
    const auto *configuration = options.getObject("controller");
    if (!configuration || !configuration->get("version"))
      return 1;
    const auto version = configuration->getInteger("version");
    if (!version || (*version != 1 && *version != 2))
      throw std::invalid_argument("controller.version must be 1 or 2");
    return *version;
  }
};

void schedulePhysical(cqp_module module, const Target &target) {
  if (target.control)
    target.control->apply(module, target.clock);
  check(cqp_module_schedule(module, &target.scheduling));
  if (target.control)
    target.control->validateLineOwnership(module);
}

bool hasPhysicalLines(cqp_module module) {
  auto detail = sized<cqp_detail_table>();
  if (cqp_module_detail(module, 0, &detail) != CQP_OK)
    return false;
  OwnedBuffer storage{detail.storage};
  bool allocated = false;
  for (size_t index = 0; index < detail.line_count; ++index) {
    const auto &line = detail.lines[index];
    if (line.slot >= 0)
      return false;
    allocated |= line.qudit >= 0;
  }
  return allocated;
}

bool hasNamedArguments(cqp_module module) {
  auto arguments = sized<cqp_loaded_argument_table>();
  if (cqp_module_loaded_arguments(module, &arguments) != CQP_OK)
    return false;
  OwnedBuffer storage{arguments.storage};
  return arguments.count != 0;
}

Module specialize(cqp_module source, llvm::StringRef entry,
                  const json::Object &point, const json::Object &bindings,
                  const Target &target, bool allocated) {
  json::Object supplied(bindings);
  for (const auto &parameter : point)
    supplied[parameter.first] = parameter.second;
  std::vector<cqp_load_value> values;
  values.reserve(supplied.size());
  for (const auto &parameter : supplied) {
    const llvm::StringRef name = parameter.first;
    const auto value = parameter.second.getAsNumber();
    if (!value || !std::isfinite(*value))
      throw std::invalid_argument("Pulse MLIR parameter " + name.str() +
                                  " must be numeric");
    const auto integer = parameter.second.getAsInteger();
    values.push_back({text(name),
                      integer ? CQP_LOAD_INTEGER : CQP_LOAD_FLOAT,
                      *value,
                      integer.value_or(0),
                      {}});
  }

  Module loaded(nullptr, cqp_module_free);
  if (!allocated) {
    auto options = sized<cqp_load_options>();
    options.version = CQP_LOAD_OPTIONS_VERSION;
    options.entry = text(entry);
    options.schedule = text(target.policy);
    options.clock_ghz = target.clock;
    options.qudit_count = target.place ? target.carriers.size() : 0;
    options.values = values.data();
    options.value_count = values.size();
    cqp_module handle = nullptr;
    check(cqp_module_load_function(source, &options, &handle, nullptr));
    loaded.reset(handle);
  }
  const auto entryModule = allocated ? source : loaded.get();
  auto arguments = sized<cqp_loaded_argument_table>();
  check(cqp_module_loaded_arguments(entryModule, &arguments));
  OwnedBuffer argumentStorage{arguments.storage};
  std::vector<double> floats;
  floats.reserve(arguments.count);
  std::set<llvm::StringRef> names;
  for (size_t i = 0; i < arguments.count; ++i) {
    const auto &argument = arguments.names[i];
    if (argument.kind != CQP_LOAD_FLOAT)
      throw std::invalid_argument(
          "Browser specialization supports numeric Pulse MLIR parameters");
    const llvm::StringRef name(argument.name.data, argument.name.size);
    const auto value = supplied.getNumber(name);
    if (!value)
      throw std::invalid_argument("Missing point value for " + name.str());
    if (allocated && !names.insert(name).second)
      throw std::invalid_argument("Duplicate Pulse MLIR parameter " +
                                  name.str());
    floats.push_back(*value);
  }
  if (allocated && names.size() != supplied.size())
    for (const auto &parameter : supplied)
      if (!names.contains(parameter.first))
        throw std::invalid_argument("Unknown Pulse MLIR parameter " +
                                    llvm::StringRef(parameter.first).str());
  const cqp_span_f64 remaining{floats.data(), floats.size()};
  cqp_module handle = nullptr;
  if (target.place) {
    const cqp_qudit_placement placement{
        sizeof(cqp_qudit_placement),
        {target.carriers.data(), target.carriers.size()},
        {target.driveFrequencies.data(), target.driveFrequencies.size()},
        {target.readoutFrequencies.data(), target.readoutFrequencies.size()},
    };
    check(cqp_module_specialize_placed(entryModule, remaining, {}, &placement,
                                       &handle));
  } else {
    check(cqp_module_specialize(entryModule, remaining, {}, &handle));
  }
  Module physical(handle, cqp_module_free);
  schedulePhysical(physical.get(), target);
  return physical;
}

json::Array motionEvents(cqp_module module, double clock, json::Array &timed) {
  auto sites = sized<cqp_site_table>();
  check(cqp_module_site_tree(module, &sites));
  OwnedBuffer storage{sites.storage};
  json::Array events;
  std::vector<size_t> parents;
  for (size_t i = 0; i < sites.row_count; ++i) {
    while (!parents.empty() && sites.rows[parents.back()].subtree_end <= i)
      parents.pop_back();
    const auto &row = sites.rows[i];
    if (row.kind == CQP_SITE_LOOP && row.trips == 0) {
      i = row.subtree_end - 1;
      continue;
    }
    if (row.kind == CQP_SITE_LOOP || row.kind == CQP_SITE_BRANCH)
      parents.push_back(i);
    const auto *line =
        row.line >= 0 && static_cast<size_t>(row.line) < sites.line_count
            ? &sites.lines[row.line]
            : nullptr;
    const bool move = row.kind == CQP_SITE_MOVE;
    const bool wait =
        row.kind == CQP_SITE_TIMED && line &&
        line->role == CQP_SITE_MOVE_LINE &&
        std::strcmp(sites.strings.bytes + sites.strings.offsets[row.operation],
                    "wait") == 0;
    if (!move && !wait)
      continue;
    if (timed.size() + events.size() >= maxEvents)
      throw std::invalid_argument(
          "The Pulse program has too many display events");

    auto operand = [&sites](cqp_walk_range range, size_t index) -> json::Value {
      if (index >= range.count)
        return nullptr;
      const auto value = sites.operands.data[range.begin + index];
      return value >= 0 ? json::Value(value) : json::Value(nullptr);
    };
    json::Array moves;
    for (size_t j = 0; j < row.operands.count; ++j)
      moves.emplace_back(json::Object{{"carrier", operand(row.operands, j)},
                                      {"from", operand(row.from_sites, j)},
                                      {"to", operand(row.to_sites, j)}});

    json::Array context;
    size_t shift = row.shifts.begin;
    for (size_t parentIndex : parents) {
      const auto &parent = sites.rows[parentIndex];
      if (parent.kind == CQP_SITE_LOOP) {
        const bool hasShift = shift < row.shifts.begin + row.shifts.count &&
                              sites.shift_present[shift];
        context.emplace_back(json::Object{
            {"kind", "loop"},
            {"trips", parent.trips},
            {"shift_cycles", hasShift ? json::Value(sites.shifts.data[shift])
                                      : json::Value(nullptr)},
        });
        ++shift;
      } else {
        context.emplace_back(
            json::Object{{"kind", "branch"},
                         {"arm", i < parent.body_end ? "then" : "else"}});
      }
    }
    const auto index = line ? line->carrier : -1;
    json::Object event{
        {"operation", move ? "move" : "wait"},
        {"kind", move ? "move" : "timed"},
        {"line", index < 0 ? json::Value(nullptr) : json::Value(index)},
        {"channel",
         index < 0 ? "motion" : "motion line " + std::to_string(index)},
        {"start_cycles",
         row.flags & 2 ? json::Value(row.start) : json::Value(nullptr)},
        {"duration_cycles",
         row.flags & 4 ? json::Value(row.duration) : json::Value(nullptr)},
        {"start_ns",
         row.flags & 2 ? json::Value(row.start / clock) : json::Value(nullptr)},
        {"duration_ns", row.flags & 4 ? json::Value(row.duration / clock)
                                      : json::Value(nullptr)},
        {"context", std::move(context)},
    };
    if (move) {
      event["moves"] = std::move(moves);
      events.emplace_back(std::move(event));
    } else {
      event["id"] = "motion-wait-" + std::to_string(i);
      event["node"] = "motion";
      event["qudit"] = nullptr;
      timed.emplace_back(std::move(event));
    }
  }
  return events;
}

json::Object schedule(cqp_module module, double clock) {
  constexpr const char *layouts[] = {"flat", "loops", "calls"};
  constexpr const char *nodes[] = {"timed", "loop", "call"};
  int64_t duration = 0;
  check(cqp_module_duration_cycles(module, &duration));
  auto table = sized<cqp_event_table>();
  cudaq_pulse::BroadcastEventLines broadcastLines;
  check(cudaq_pulse::browserModuleEvents(module, 128, &table, broadcastLines));
  OwnedBuffer storage{table.storage};
  if (table.count > maxEvents)
    throw std::invalid_argument(
        "The Pulse program has too many display events");
  auto name = [&table](size_t index) {
    return std::string(table.strings.bytes + table.strings.offsets[index]);
  };
  json::Array events;
  for (size_t i = 0; i < table.count; ++i) {
    const uint8_t kind = table.nodes[i];
    const uint8_t flags = table.present[i];
    const int64_t line = table.lines[i];
    auto operation = name(table.names[i]);
    json::Object event{
        {"id", static_cast<int64_t>(i)},
        {"operation", operation},
        {"node", nodes[kind]},
        {"kind", nodes[kind]},
        {"line", line < 0 ? json::Value(nullptr) : json::Value(line)},
        {"channel", line < 0 ? "program" : "line " + std::to_string(line)},
        {"qudit",
         flags & 1 ? json::Value(table.qudits[i]) : json::Value(nullptr)},
        {"start_cycles",
         flags & 2 ? json::Value(table.starts[i]) : json::Value(nullptr)},
        {"duration_cycles",
         flags & 4 ? json::Value(table.durations[i]) : json::Value(nullptr)},
        {"start_ns", flags & 2 ? json::Value(table.starts[i] / clock)
                               : json::Value(nullptr)},
        {"duration_ns", flags & 4 ? json::Value(table.durations[i] / clock)
                                  : json::Value(nullptr)},
    };
    // A retained function's local line numbers can overlap global lines.
    if (i < table.root_end && kind == CQP_EVENT_TIMED_NODE &&
        operation == "drive") {
      if (auto broadcast = broadcastLines.find(line);
          broadcast != broadcastLines.end()) {
        json::Array members;
        for (auto qudit : broadcast->second)
          members.emplace_back(qudit);
        event["qudits"] = std::move(members);
      }
    }
    if (kind != 0)
      event["subtree_end"] = static_cast<int64_t>(table.subtree_ends[i]);
    if (kind == 1) {
      event["trips"] = table.trips[i];
      json::Array shifts;
      for (size_t j = table.shift_offsets[i]; j < table.shift_offsets[i + 1];
           ++j)
        shifts.emplace_back(table.shift_present[j]
                                ? json::Value(table.shifts[j])
                                : json::Value(nullptr));
      event["shifts_cycles"] = std::move(shifts);
    }
    events.emplace_back(std::move(event));
  }
  json::Array definitions;
  for (size_t i = 0; i < table.definition_count; ++i) {
    const auto &item = table.definitions[i];
    definitions.emplace_back(
        json::Object{{"name", name(item.name)},
                     {"begin", static_cast<int64_t>(item.begin)},
                     {"end", static_cast<int64_t>(item.end)}});
  }
  // The duration query already rejects modules combining motion and retained
  // calls. The site tree does not walk retained calls.
  auto motion = table.layout == CQP_EVENT_CALLS
                    ? json::Array{}
                    : motionEvents(module, clock, events);
  const size_t rootEnd = table.root_end + (events.size() - table.count);
  json::Object result{{"clock_ghz", clock},
                      {"duration_cycles", duration},
                      {"duration_ns", duration / clock},
                      {"engine", "CUDA-Q Pulse WebAssembly"},
                      {"layout", layouts[table.layout]},
                      {"root_end", static_cast<int64_t>(rootEnd)},
                      {"definitions", std::move(definitions)},
                      {"events", std::move(events)},
                      {"motion_events", std::move(motion)}};
  OwnedBuffer places;
  check(cqp_module_line_places(module, &places.data));
  const auto *linePlaces = static_cast<const int64_t *>(places.data.data);
  const size_t placeCount = places.data.size / sizeof(int64_t);
  json::Array linePlacesJson;
  bool hasNamedPlace = false;
  for (size_t index = 0; index < placeCount; ++index) {
    linePlacesJson.emplace_back(linePlaces[index]);
    hasNamedPlace |= linePlaces[index] > 0;
  }
  if (hasNamedPlace)
    result["line_places"] = std::move(linePlacesJson);
  // Each event's line indexes this list, which names the line's role and
  // qudits so the Lab can label schedule rows by qudit. The calls layout
  // numbers each function's own lines, so it gets no list.
  if (table.layout == CQP_EVENT_CALLS)
    return result;
  auto programLines = sized<cqp_program_line_table>();
  check(cqp_module_lines(module, &programLines));
  OwnedBuffer programLineStorage{programLines.storage};
  auto lineHas = [&programLines](size_t index, int64_t qudit) {
    const auto &line = programLines.lines[index];
    for (size_t j = 0; j < line.qudits.count; ++j)
      if (programLines.qudits.data[line.qudits.begin + j] == qudit)
        return true;
    return false;
  };
  // The event walk and the line list number lines separately: check that
  // every event's line is a line of its qudit, so a row is never misnamed.
  for (size_t i = 0; i < table.root_end; ++i) {
    const int64_t line = table.lines[i];
    if (line < 0)
      continue;
    if (static_cast<size_t>(line) >= programLines.line_count ||
        ((table.present[i] & 1) && table.qudits[i] >= 0 &&
         !lineHas(static_cast<size_t>(line), table.qudits[i])))
      throw std::logic_error("Schedule event " + std::to_string(i) +
                             " names line " + std::to_string(line) +
                             ", which the program's line list does not match");
  }
  constexpr const char *roles[] = {"drive", "readout", "coupling"};
  json::Array lines;
  for (size_t index = 0; index < programLines.line_count; ++index) {
    const auto &line = programLines.lines[index];
    json::Array qudits;
    for (size_t j = 0; j < line.qudits.count; ++j) {
      const int64_t qudit =
          programLines.qudits.data[line.qudits.begin + j];
      qudits.emplace_back(qudit >= 0 ? json::Value(qudit)
                                     : json::Value(nullptr));
    }
    lines.emplace_back(json::Object{
        {"role", line.role < 3 ? roles[line.role] : "line"},
        {"qudits", std::move(qudits)}});
  }
  result["lines"] = std::move(lines);
  return result;
}

std::vector<cqp_complex_f64>
thermalDensity(const std::vector<int64_t> &modes,
               const std::vector<int64_t> &levels,
               const std::vector<double> &thermal) {
  if (thermal.empty())
    return {};
  if (modes.empty() || levels.empty())
    throw std::invalid_argument(
        "Thermal initialization needs modes and level_counts");
  std::vector<double> weights{1.0};
  std::vector<int64_t> seen;
  for (const int64_t mode : modes) {
    if (mode < 0 || static_cast<size_t>(mode) >= levels.size() ||
        std::find(seen.begin(), seen.end(), mode) != seen.end())
      throw std::invalid_argument(
          "Thermal initialization needs distinct configured physical modes");
    seen.push_back(mode);
    const int64_t count = levels[mode];
    if (count < 1 || static_cast<size_t>(count) >
                         CQP_CPU_PROGRAM_MAX_DIMENSION / weights.size())
      throw std::invalid_argument(
          "Thermal initialization exceeds the simulation dimension limit");
    const double excited =
        static_cast<size_t>(mode) < thermal.size() ? thermal[mode] : 0.0;
    if (excited < 0 || excited > 1)
      throw std::invalid_argument(
          "Thermal populations must be between zero and one");
    const double minority = std::min(excited, 1.0 - excited);
    const double ratio = minority / (1.0 - minority);
    std::vector<double> local;
    double total = 0.0;
    for (int64_t level = 0; level < count; ++level) {
      const double weight = std::pow(ratio, level);
      local.push_back(weight);
      total += weight;
    }
    if (excited > 0.5)
      std::reverse(local.begin(), local.end());
    std::vector<double> combined;
    for (const double weight : local)
      for (const double existing : weights)
        combined.push_back(existing * weight / total);
    weights = std::move(combined);
  }
  std::vector<cqp_complex_f64> density(weights.size() * weights.size());
  for (size_t i = 0; i < weights.size(); ++i)
    density[i * (weights.size() + 1)].real = weights[i];
  return density;
}

using Density = std::vector<cqp_complex_f64>;
using ReadoutPath = std::vector<std::vector<int64_t>>;
using ReadoutKey = std::pair<int64_t, std::vector<int64_t>>;

std::vector<cqp_span_i64> pathSpans(const ReadoutPath &path) {
  std::vector<cqp_span_i64> spans;
  spans.reserve(path.size());
  for (const auto &entry : path)
    spans.push_back({entry.data(), entry.size()});
  return spans;
}

std::vector<int64_t> copySpan(cqp_span_i64 values) {
  if (values.size == 0)
    return {};
  return {values.data, values.data + values.size};
}

struct Measurement {
  int64_t index;
  int64_t carrier;
  std::vector<int64_t> iteration;
  ReadoutKey key;
  double start;
  double end;
};

enum class Observable { Number, Parity };

struct Checkpoint {
  std::string metric;
  Observable observable;
  int64_t carrier;
  double time;
  int64_t readoutsBefore;

  bool precedes(const std::optional<Measurement> &stop) const {
    if (!stop)
      return true;
    const double difference = time - stop->end;
    return difference < -timeTolerance ||
           (std::abs(difference) <= timeTolerance &&
            readoutsBefore <= stop->index);
  }
};

bool validMetric(llvm::StringRef value) {
  const auto letter = [](char c) {
    return ('A' <= c && c <= 'Z') || ('a' <= c && c <= 'z');
  };
  return !value.empty() && value.size() <= 80 && letter(value.front()) &&
         value != "population" && value != "simulated_duration_ns" &&
         std::all_of(value.begin(), value.end(), [&](char c) {
           return letter(c) || ('0' <= c && c <= '9') || c == '_';
         });
}

std::vector<Checkpoint> checkpoints(const cqp_expectation_stop_table &table,
                                    const json::Object &options) {
  const auto *declared = options.getArray("visual_observations");
  if ((options.get("visual_observations") && !declared) ||
      table.count > maxCheckpoints ||
      (declared && declared->size() > maxCheckpoints))
    throw std::invalid_argument("Expect a list of at most 1,000 checkpoints");
  const bool hasDeclarations = declared && !declared->empty();
  if (hasDeclarations && table.count != declared->size())
    throw std::invalid_argument("The scheduled MLIR does not contain the "
                                "declared observation sequence");
  std::vector<const cqp_expectation_stop *> ordered;
  std::set<int64_t> numbers;
  for (size_t i = 0; i < table.count; ++i) {
    const auto &stop = table.stops[i];
    if (!numbers.insert(stop.number).second ||
        (hasDeclarations &&
         (stop.number < 0 ||
          static_cast<uint64_t>(stop.number) >= declared->size())))
      throw std::invalid_argument("The scheduled MLIR does not contain the "
                                  "declared observation sequence");
    if (stop.start_cycles < 0 || stop.readouts_before < 0)
      throw std::invalid_argument(
          "Expectation checkpoints need concrete timing and readout order");
    if (stop.qudits.size != 1)
      throw std::invalid_argument(
          "Checkpoints support single-carrier Number and Parity");
    ordered.push_back(&stop);
  }
  std::sort(ordered.begin(), ordered.end(), [](const auto *a, const auto *b) {
    return std::tie(a->start_cycles, a->readouts_before, a->number) <
           std::tie(b->start_cycles, b->readouts_before, b->number);
  });
  std::set<std::string> metrics;
  std::vector<Checkpoint> result;
  result.reserve(table.count);
  for (const auto *stop : ordered) {
    const llvm::StringRef name(stop->operator_name, stop->operator_name_size);
    llvm::StringRef operation = name;
    const int64_t carrier = stop->qudits.data[0];
    std::string metric = "expectation_" + std::to_string(stop->number);
    if (hasDeclarations) {
      const auto *spec =
          (*declared)[static_cast<size_t>(stop->number)].getAsObject();
      const auto givenMetric = spec ? spec->getString("metric") : std::nullopt;
      const auto givenCarrier =
          spec ? spec->getInteger("carrier") : std::nullopt;
      const auto givenOperation =
          spec ? spec->getString("operator") : std::nullopt;
      if (!spec || spec->size() != 3 || !givenMetric ||
          !validMetric(*givenMetric) || !givenCarrier || *givenCarrier < 0 ||
          *givenCarrier > 1000000 || !givenOperation)
        throw std::invalid_argument("An observation needs a valid metric, "
                                    "physical carrier and operator");
      metric = givenMetric->str();
      operation = *givenOperation;
      if (carrier != *givenCarrier ||
          (name != operation &&
           name != metric + "__" + std::to_string(stop->number)))
        throw std::invalid_argument(
            "Scheduled MLIR does not match the observation " + metric);
    }
    if (!metrics.insert(metric).second)
      throw std::invalid_argument("Observation metric " + metric +
                                  " is already used");
    if (operation != "number" && operation != "parity")
      throw std::invalid_argument(
          "Checkpoints support single-carrier Number and Parity");
    result.push_back(
        {std::move(metric),
         operation == "number" ? Observable::Number : Observable::Parity,
         carrier, stop->start_cycles / table.clock_ghz, stop->readouts_before});
  }
  return result;
}

std::optional<Measurement> nextMeasurement(cqp_module module,
                                           const ReadoutPath &path) {
  const auto spans = pathSpans(path);
  auto measurement = sized<cqp_measurement_stop>();
  check(cqp_module_next_measurement(module, spans.data(), spans.size(),
                                    &measurement));
  OwnedBuffer storage{measurement.storage};
  if (!measurement.found)
    return std::nullopt;
  auto iteration = copySpan(measurement.iteration);
  auto key = measurement.kernel_number >= 0
                 ? ReadoutKey{measurement.kernel_number,
                              copySpan(measurement.kernel_iteration)}
                 : ReadoutKey{measurement.index, iteration};
  return Measurement{measurement.index,    measurement.qudit,
                     std::move(iteration), std::move(key),
                     measurement.start_ns, measurement.end_ns};
}

struct ClassicalCall {
  int64_t index;
  double start;
  std::string function;
  std::string inputType;
  std::string resultType;
  std::optional<double> input;
};

std::optional<ClassicalCall> nextClassicalCall(cqp_module module,
                                               const ReadoutPath &path) {
  const auto spans = pathSpans(path);
  auto classical = sized<cqp_classical_call_stop>();
  check(cqp_module_next_classical_call(module, spans.data(), spans.size(),
                                       &classical));
  OwnedBuffer storage{classical.storage};
  if (!classical.found)
    return std::nullopt;
  return ClassicalCall{
      classical.index,
      classical.start_ns,
      classical.function,
      classical.input_count == 1 ? classical.input_types[0] : "",
      classical.result_count == 1 ? classical.result_types[0] : "",
      classical.input_values.size == 1
          ? std::optional<double>(classical.input_values.data[0])
          : std::nullopt};
}

struct Handler {
  enum Kind { Identity, NotBit, Lookup } kind;
  std::vector<std::pair<double, double>> values;
};
using Handlers = std::map<std::string, Handler>;

Handlers classicalHandlers(const json::Object &options) {
  if (!options.get("classical_handlers"))
    return {};
  const auto *definitions = options.getObject("classical_handlers");
  if (!definitions)
    throw std::invalid_argument(
        "classical_handlers must map function names to handler definitions");
  Handlers handlers;
  for (const auto &entry : *definitions) {
    const auto *specification = entry.second.getAsObject();
    const auto kind =
        specification ? specification->getString("kind") : std::nullopt;
    if (kind != "identity" && kind != "not_bit" && kind != "lookup")
      throw std::invalid_argument("Unknown simulated classical handler for " +
                                  llvm::StringRef(entry.first).str());
    const auto name = llvm::StringRef(entry.first).str();
    Handler handler{kind == "lookup"     ? Handler::Lookup
                    : kind == "identity" ? Handler::Identity
                                         : Handler::NotBit,
                    {}};
    if (handler.kind == Handler::Lookup) {
      const auto *values = specification->getArray("values");
      if (!values || values->empty() || values->size() > 256)
        throw std::invalid_argument("Classical lookup " + name +
                                    " needs 1 to 256 input and reply pairs");
      std::set<double> inputs;
      for (const auto &value : *values) {
        const auto *pair = value.getAsArray();
        const auto input =
            pair && pair->size() == 2 ? (*pair)[0].getAsNumber() : std::nullopt;
        const auto output =
            pair && pair->size() == 2 ? (*pair)[1].getAsNumber() : std::nullopt;
        if (!input || !output || !std::isfinite(*input) ||
            !std::isfinite(*output) || !inputs.insert(*input).second)
          throw std::invalid_argument("Classical lookup " + name +
                                      " needs finite pairs with unique inputs");
        handler.values.emplace_back(*input, *output);
      }
    }
    handlers.emplace(name, std::move(handler));
  }
  return handlers;
}

llvm::StringRef scalarType(llvm::StringRef descriptor) {
  if (descriptor == "bits:1" || descriptor == "levels:1")
    return "u8";
  descriptor.consume_back("[1]");
  return descriptor;
}

double scalarInput(llvm::StringRef descriptor, double raw) {
  const auto scalar = scalarType(descriptor);
  if (std::isfinite(raw)) {
    if (descriptor == "bits:1")
      return raw != 0;
    if (scalar == "f64")
      return raw;
    if (scalar == "f32" && std::isfinite(static_cast<float>(raw)))
      return static_cast<float>(raw);
    if (std::trunc(raw) == raw &&
        ((scalar == "u8" && raw >= 0 && raw <= 255) ||
         (scalar == "i32" && raw >= -2147483648.0 && raw <= 2147483647.0) ||
         (scalar == "i64" && std::abs(raw) <= 9007199254740991.0)))
      return raw;
  }
  throw std::invalid_argument("Classical input is outside the range for " +
                              descriptor.str());
}

bool supportedScalar(llvm::StringRef type) {
  return type == "u8" || type == "i32" || type == "i64" || type == "f32" ||
         type == "f64";
}

double tableScalar(llvm::StringRef descriptor, double raw) {
  if (descriptor == "bits:1" && raw != 0 && raw != 1)
    throw std::invalid_argument("A classical lookup bit must be 0 or 1");
  return scalarInput(descriptor, raw);
}

std::pair<double, double> classicalReply(const ClassicalCall &call,
                                         const Handlers &handlers) {
  const auto handler = handlers.find(call.function);
  if (handler == handlers.end())
    throw std::invalid_argument("Classical function " + call.function +
                                " has no simulator handler");
  const auto scalar = scalarType(call.inputType);
  const auto result = scalarType(call.resultType);
  if (!call.input || !supportedScalar(scalar) || !supportedScalar(result) ||
      (handler->second.kind != Handler::Lookup && scalar != result))
    throw std::invalid_argument(
        "Classical handler " + call.function +
        (handler->second.kind == Handler::Lookup
             ? " needs one scalar input and one scalar result"
             : " needs matching scalar input and result fields"));
  const double input = scalarInput(call.inputType, *call.input);
  if (handler->second.kind == Handler::Lookup) {
    std::optional<double> answer;
    std::set<double> inputs;
    for (const auto &[key, reply] : handler->second.values) {
      const auto argument = tableScalar(call.inputType, key);
      const auto value = tableScalar(call.resultType, reply);
      if (!inputs.insert(argument).second)
        throw std::invalid_argument(
            "Classical lookup " + call.function +
            " has duplicate inputs at the callable's precision");
      if (argument == input)
        answer = value;
    }
    if (!answer)
      throw std::invalid_argument("Classical lookup " + call.function +
                                  " has no reply for input " +
                                  std::to_string(input));
    return {input, *answer};
  }
  if (scalar == "u8" && (input == 0 || input == 1))
    return {input, handler->second.kind == Handler::NotBit ? 1 - input : input};
  if (scalar != "u8" && handler->second.kind == Handler::Identity)
    return {input, input};
  throw std::invalid_argument("Classical handler " + call.function +
                              " expects a one-bit input");
}

llvm::StringRef walkName(cqp_walk_strings strings, size_t index) {
  return strings.bytes + strings.offsets[index];
}

bool hasVariableWait(cqp_module module) {
  auto timing = sized<cqp_timing_table>();
  check(cqp_module_timing(module, &timing));
  OwnedBuffer storage{timing.storage};
  for (size_t i = 0; i < timing.break_count; ++i)
    if (walkName(timing.strings, timing.breaks[i].kind) == "wait")
      return true;
  return false;
}

json::Value optionalNumber(double value) {
  return std::isnan(value) ? json::Value(nullptr) : json::Value(value);
}

json::Array prefixIntegers(const cqp_detail_table &detail,
                           cqp_walk_range range) {
  json::Array values;
  for (size_t i = 0; i < range.count; ++i)
    values.emplace_back(detail.integers.data[range.begin + i]);
  return values;
}

json::Array prefixNumbers(const cqp_detail_table &detail,
                          cqp_walk_range range) {
  json::Array values;
  for (size_t i = 0; i < range.count; ++i)
    values.push_back(optionalNumber(detail.numbers.data[range.begin + i]));
  return values;
}

json::Value prefixWaveform(const cqp_detail_table &detail, size_t index) {
  if (index == CQP_INDEX_NONE)
    return nullptr;
  const auto range = detail.waveforms[index];
  json::Array waveform;
  for (size_t i = 0; i < range.count; ++i) {
    const auto &node = detail.waveform_nodes[range.begin + i];
    waveform.emplace_back(
        json::Array{walkName(detail.strings, node.operation).str(),
                    prefixNumbers(detail, node.numbers),
                    prefixIntegers(detail, node.children)});
  }
  return waveform;
}

json::Value physicalPrefix(cqp_module module, double cutoff) {
  auto detail = sized<cqp_detail_table>();
  check(cqp_module_detail(module, 0, &detail));
  OwnedBuffer storage{detail.storage};
  json::Array lines, pulses, acquisitions;
  for (size_t i = 0; i < detail.line_count; ++i) {
    const auto &line = detail.lines[i];
    lines.emplace_back(json::Array{walkName(detail.strings, line.role).str(),
                                   line.qudit, line.slot});
  }
  for (size_t i = 0; i < detail.count; ++i) {
    const auto kind = walkName(detail.strings, detail.kinds[i]);
    const auto flags = detail.present[i];
    if ((kind != "drive" && kind != "readout" && kind != "probe") ||
        !(flags & 1))
      continue;
    const auto start = detail.starts[i];
    if (start / detail.clock_ghz < cutoff) {
      pulses.emplace_back(json::Array{
          static_cast<int64_t>(i), kind.str(), detail.event_lines[i],
          detail.qudits[i], start,
          flags & 2 ? json::Value(detail.durations[i]) : json::Value(nullptr),
          prefixIntegers(detail, detail.iterations[i]),
          optionalNumber(detail.frequencies_hz[i]),
          optionalNumber(detail.phases[i]),
          prefixWaveform(detail, detail.waveform_indices[i])});
    }
    const auto range = detail.acquisitions_by_event[i];
    for (size_t j = 0; j < range.count; ++j) {
      const auto &window = detail.acquisitions[range.begin + j];
      if (!(window.present & 1) ||
          (static_cast<double>(start) + window.offset) / detail.clock_ghz >=
              cutoff)
        continue;
      acquisitions.emplace_back(json::Array{
          static_cast<int64_t>(i), window.measurement, start, window.offset,
          window.present & 2 ? json::Value(window.duration)
                             : json::Value(nullptr),
          prefixWaveform(detail, window.weights),
          prefixNumbers(detail, window.levels)});
    }
  }
  return json::Array{detail.clock_ghz, std::move(lines), std::move(pulses),
                     std::move(acquisitions)};
}

Module bindClassicalReply(cqp_module module, const ClassicalCall &call,
                          double reply, const Target &target) {
  cqp_module handle = nullptr;
  check(
      cqp_module_bind_classical_call(module, call.index, {&reply, 1}, &handle));
  Module bound(handle, cqp_module_free);
  if (hasVariableWait(module)) {
    check(cqp_module_schedule(bound.get(), &target.scheduling));
    check(cqp_module_check_program_limits(bound.get(),
                                          target.scheduling.readout_latency));
    if (physicalPrefix(module, call.start) !=
        physicalPrefix(bound.get(), call.start))
      throw std::invalid_argument("A classical reply rescheduled a pulse or "
                                  "acquisition that already started");
  }
  return bound;
}

const json::Array &interactionArray(const json::Object &options,
                                    llvm::StringRef key) {
  static const json::Array empty;
  const auto *value = options.get(key);
  if (!value)
    return empty;
  const auto *array = value->getAsArray();
  if (!array || array->size() > 4096)
    throw std::invalid_argument(key.str() +
                                " must be an array with at most 4096 entries");
  return *array;
}

const json::Object &interactionObject(const json::Value &value,
                                      llvm::StringRef option) {
  if (const auto *object = value.getAsObject())
    return *object;
  throw std::invalid_argument(option.str() + " must contain objects");
}

double interactionNumber(const json::Object &object, llvm::StringRef key) {
  const auto number = object.getNumber(key);
  if (!number || !std::isfinite(*number))
    throw std::invalid_argument(key.str() + " must be a finite number");
  return *number;
}

int64_t interactionIndex(const json::Object &object, llvm::StringRef key) {
  const auto index = object.getInteger(key);
  if (!index || *index < 0)
    throw std::invalid_argument(key.str() + " must be a nonnegative integer");
  return *index;
}

std::vector<int64_t> interactionCarriers(const json::Object &object) {
  auto carriers = numbers<int64_t>(object, "carriers");
  if (carriers.size() != 2)
    throw std::invalid_argument("A coupling needs two physical carriers");
  return carriers;
}

struct CpuInteractions {
  std::vector<std::vector<int64_t>> zzLevels;
  std::vector<std::vector<cqp_flux_tuning_point>> fluxPoints;
  std::vector<cqp_static_zz> staticZZ;
  std::vector<cqp_exchange_coupling> exchange;
  std::vector<cqp_flux_tuning> flux;
  std::vector<cqp_two_photon_coupling> twoPhoton;

  explicit CpuInteractions(const json::Object &options) {
    for (const auto &value : interactionArray(options, "static_zz")) {
      const auto &row = interactionObject(value, "static_zz");
      const auto carriers = interactionCarriers(row);
      const auto *provided = row.get("levels");
      const auto &levels = zzLevels.emplace_back(
          provided && provided->kind() != json::Value::Null
              ? numbers<int64_t>(row, "levels")
              : std::vector<int64_t>{});
      staticZZ.push_back({sizeof(cqp_static_zz),
                          {carriers[0], carriers[1]},
                          {levels.data(), levels.size()},
                          interactionNumber(row, "rate_hz")});
    }
    for (const auto &value : interactionArray(options, "exchange_couplings")) {
      const auto &row = interactionObject(value, "exchange_couplings");
      const auto carriers = interactionCarriers(row);
      exchange.push_back({sizeof(cqp_exchange_coupling),
                          {carriers[0], carriers[1]},
                          interactionNumber(row, "strength_hz")});
    }
    for (const auto &value : interactionArray(options, "flux_tunings")) {
      const auto &row = interactionObject(value, "flux_tunings");
      auto &points = fluxPoints.emplace_back();
      for (const auto &entry : interactionArray(row, "points")) {
        const auto &sample = interactionObject(entry, "points");
        points.push_back({interactionNumber(sample, "amplitude"),
                          interactionNumber(sample, "frequency_hz"),
                          interactionNumber(sample, "anharmonicity_hz")});
      }
      flux.push_back({sizeof(cqp_flux_tuning), interactionIndex(row, "carrier"),
                      points.data(), points.size()});
    }
    for (const auto &value :
         interactionArray(options, "two_photon_couplings")) {
      const auto &row = interactionObject(value, "two_photon_couplings");
      twoPhoton.push_back({sizeof(cqp_two_photon_coupling),
                           interactionIndex(row, "storage"),
                           interactionIndex(row, "buffer"),
                           interactionNumber(row, "strength_hz"),
                           row.get("pump_hz_per_amplitude")
                               ? interactionNumber(row, "pump_hz_per_amplitude")
                               : 0.0});
    }
  }

  void apply(cqp_cpu_program_options &options) const {
    options.static_zz = staticZZ.data();
    options.static_zz_count = staticZZ.size();
    options.exchange_couplings = exchange.data();
    options.exchange_coupling_count = exchange.size();
    options.flux_tunings = flux.data();
    options.flux_tuning_count = flux.size();
    options.two_photon_couplings = twoPhoton.data();
    options.two_photon_coupling_count = twoPhoton.size();
  }
};

struct CpuEvolution {
  const std::vector<int64_t> modes;
  const std::vector<int64_t> levels;
  const std::vector<double> frequencies;
  const std::vector<double> anharmonicity;
  const std::vector<double> t1;
  const std::vector<double> t2;
  const std::vector<double> drive;
  const std::vector<double> thermal;
  const CpuInteractions interactions;
  const double dt;
  const double finish;
  const cqp_module module;
  const bool boundedClassical;

  CpuEvolution(cqp_module module, const json::Object &options, double duration,
               bool boundedClassical)
      : modes(numbers<int64_t>(options, "modes")),
        levels(numbers<int64_t>(options, "level_counts")),
        frequencies(numbers<double>(options, "qudit_frequency_hz")),
        anharmonicity(numbers<double>(options, "anharmonicity_hz")),
        t1(numbers<double>(options, "t1_ns")),
        t2(numbers<double>(options, "t2_ns")),
        drive(numbers<double>(options, "drive_scale_rad_per_ns")),
        thermal(numbers<double>(options, "thermal_populations")),
        interactions(options), dt(options.getNumber("dt_ns").value_or(0.025)),
        finish(duration), module(module), boundedClassical(boundedClassical) {
    validateDuration(duration);
  }

  void validateDuration(double duration) const {
    if (!std::isfinite(dt) || dt <= 0 || !std::isfinite(duration) ||
        duration < 0 || std::ceil(duration / dt) > maxSteps)
      throw std::invalid_argument(
          "Simulation step count must be between 1 and 100,000");
  }

  size_t evolve(cqp_module active, Density &density, const Density &initial,
                const ReadoutPath &path = {},
                const cqp_cpu_window *window = nullptr) const {
    const auto spans = pathSpans(path);
    const double duration = window ? window->end_ns - window->start_ns : finish;
    auto inputs = sized<cqp_cpu_program_options>();
    inputs.version = CQP_CPU_SIMULATION_VERSION;
    inputs.modes = {modes.data(), modes.size()};
    inputs.level_counts = {levels.data(), levels.size()};
    inputs.qudit_frequency_hz = {frequencies.data(), frequencies.size()};
    inputs.anharmonicity_hz = {anharmonicity.data(), anharmonicity.size()};
    inputs.t1_ns = {t1.data(), t1.size()};
    inputs.t2_ns = {t2.data(), t2.size()};
    inputs.drive_scale_rad_per_ns = {drive.data(), drive.size()};
    inputs.thermal_populations = {thermal.data(), thermal.size()};
    interactions.apply(inputs);
    inputs.initial_density = {initial.data(), initial.size()};
    inputs.window = window;
    inputs.path = spans.data();
    inputs.path_count = spans.size();
    inputs.bounded_classical_window = boundedClassical && window;
    inputs.step_count =
        static_cast<size_t>(std::max(1.0, std::ceil(duration / dt)));
    size_t dimension = 0;
    check(cqp_module_simulate_cpu(active, &inputs, density.data(),
                                  density.size(), &dimension));
    return dimension;
  }
};

struct Branch {
  double probability;
  double time;
  double finish;
  Density density;
  ReadoutPath path;
  std::map<ReadoutKey, int64_t> outcomes;
  std::shared_ptr<std::remove_pointer_t<cqp_module>> bound;
  json::Array calls;
  size_t nextCheckpoint = 0;
  size_t shots = 0;
};

class ShotSampler {
public:
  explicit ShotSampler(uint64_t seed) : state(seed) {}

  double unit() {
    // SplitMix64, also used by the CUDA-Q Pulse Rust simulator.
    uint64_t value = (state += UINT64_C(0x9e3779b97f4a7c15));
    value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
    return static_cast<double>((value ^ (value >> 31)) >> 11) * 0x1.0p-53;
  }

  size_t draw(const std::vector<double> &cumulative) {
    const auto end = cumulative.back();
    const double target = std::min(unit() * end, std::nextafter(end, 0.0));
    return std::upper_bound(cumulative.begin(), cumulative.end(), target) -
           cumulative.begin();
  }

private:
  uint64_t state;
};

uint64_t randomSeed() {
  std::random_device random;
  return (static_cast<uint64_t>(random()) << 32) | random();
}

struct Sampling {
  size_t count;
  bool sampled;
  std::optional<uint64_t> seed;

  bool records() const { return count > 1 || sampled; }
};

using BasisGroups = std::vector<std::vector<size_t>>;

struct SimulationRegister {
  size_t dimension = 1;
  std::map<int64_t, BasisGroups> groups;

  explicit SimulationRegister(const CpuEvolution &evolution) {
    for (const int64_t carrier : evolution.modes) {
      if (carrier < 0 ||
          static_cast<size_t>(carrier) >= evolution.levels.size() ||
          groups.contains(carrier) || evolution.levels[carrier] < 1)
        throw std::invalid_argument(
            "Set modes to distinct physical carriers and give their "
            "level_counts to simulate readout or checkpoints");
      const auto count = static_cast<uint64_t>(evolution.levels[carrier]);
      if (count > CQP_CPU_PROGRAM_MAX_DIMENSION / dimension)
        throw std::invalid_argument(
            "The register exceeds the simulation dimension limit");
      dimension *= static_cast<size_t>(count);
      groups.emplace(carrier, BasisGroups(static_cast<size_t>(count)));
    }
    if (groups.empty())
      throw std::invalid_argument(
          "Set modes and level_counts to simulate readout or checkpoints");
    size_t stride = 1;
    for (const int64_t carrier : evolution.modes) {
      auto &byLevel = groups.at(carrier);
      for (size_t index = 0; index < dimension; ++index)
        byLevel[index / stride % byLevel.size()].push_back(index);
      stride *= byLevel.size();
    }
  }
};

double idealExpectation(const Density &density,
                        const SimulationRegister &layout,
                        const Checkpoint &checkpoint) {
  const auto carrier = layout.groups.find(checkpoint.carrier);
  if (carrier == layout.groups.end())
    throw std::invalid_argument(
        "An observation carrier is outside the simulation register");
  const auto &levels = carrier->second;
  double trace = 0;
  double weighted = 0;
  for (size_t level = 0; level < levels.size(); ++level) {
    const double value = checkpoint.observable == Observable::Number
                             ? static_cast<double>(level)
                             : (level % 2 ? -1.0 : 1.0);
    for (const size_t index : levels[level]) {
      const double population = density[index * (layout.dimension + 1)].real;
      trace += population;
      weighted += value * population;
    }
  }
  if (!std::isfinite(trace) || trace <= 0 || !std::isfinite(weighted))
    throw std::runtime_error(
        "The checkpoint density needs finite populations and positive trace");
  return weighted / trace;
}

void evolveBranch(const CpuEvolution &evolution, Branch &branch,
                  double eventEnd, size_t dimension) {
  if (!std::isfinite(eventEnd) || eventEnd < branch.time - timeTolerance ||
      eventEnd > branch.finish + timeTolerance)
    throw std::invalid_argument(
        "A simulation event falls outside the native simulation window");
  const double end = std::min(branch.finish, std::max(eventEnd, branch.time));
  if (end == branch.time)
    return;
  const cqp_cpu_window window{branch.time, end};
  Density state(dimension * dimension);
  const auto actual =
      evolution.evolve(branch.bound ? branch.bound.get() : evolution.module,
                       state, branch.density, branch.path, &window);
  if (actual != dimension)
    throw std::runtime_error(
        "Native evolution returned an unexpected register dimension");
  branch.density = std::move(state);
  branch.time = end;
}

void projectBranch(const Branch &branch, const Measurement &stop,
                   const SimulationRegister &layout,
                   std::vector<Branch> &pending, const Sampling &sampling,
                   ShotSampler &sampler) {
  const auto carrier = layout.groups.find(stop.carrier);
  if (carrier == layout.groups.end())
    throw std::invalid_argument(
        "A readout carrier is outside the simulation register");
  std::vector<int64_t> physical{stop.index};
  physical.insert(physical.end(), stop.iteration.begin(), stop.iteration.end());
  for (const auto &previous : branch.path) {
    if (previous.size() == physical.size() + 1 &&
        std::equal(physical.begin(), physical.end(), previous.begin()))
      throw std::runtime_error(
          "The native measurement walk revisited a resolved readout");
  }
  const size_t dimension = layout.dimension;
  const auto &groups = carrier->second;
  std::vector<double> weights(groups.size(), 0);
  for (size_t level = 0; level < groups.size(); ++level) {
    for (const size_t index : groups[level])
      weights[level] += branch.density[index * (dimension + 1)].real;
    if (!std::isfinite(weights[level]) || weights[level] < -timeTolerance)
      throw std::runtime_error(
          "Native simulation produced an invalid measurement probability");
  }
  std::vector<size_t> counts;
  if (sampling.sampled) {
    counts.resize(groups.size());
    std::vector<double> cumulative;
    double total = 0;
    for (const double weight : weights) {
      if (weight > minimumBranchWeight)
        total += weight;
      cumulative.push_back(total);
    }
    if (total <= 0)
      throw std::runtime_error("No readout level has positive probability");
    for (size_t shot = 0; shot < branch.shots; ++shot)
      ++counts[sampler.draw(cumulative)];
  }
  for (size_t index = 0; index < groups.size(); ++index) {
    const size_t level = sampling.sampled ? groups.size() - index - 1 : index;
    const auto &indices = groups[level];
    const double weight = weights[level];
    const double probability =
        sampling.sampled ? static_cast<double>(counts[level]) / sampling.count
                         : branch.probability * weight;
    if (weight <= minimumBranchWeight || probability <= minimumBranchWeight)
      continue;
    if (pending.size() >= maxPendingDensityCells / (dimension * dimension))
      throw std::invalid_argument(
          "The readout ensemble exceeds the pending density limit");
    Branch projected{
        probability,           branch.time,
        branch.finish,         Density(dimension * dimension),
        branch.path,           branch.outcomes,
        branch.bound,          branch.calls,
        branch.nextCheckpoint, sampling.sampled ? counts[level] : 0};
    for (const size_t row : indices)
      for (const size_t column : indices) {
        const size_t index = row * dimension + column;
        const auto &value = branch.density[index];
        projected.density[index] = {value.real / weight,
                                    value.imaginary / weight};
      }
    auto entry = physical;
    entry.push_back(static_cast<int64_t>(level));
    projected.path.push_back(std::move(entry));
    projected.outcomes[stop.key] = static_cast<int64_t>(level);
    pending.push_back(std::move(projected));
  }
}

struct EnsembleResult {
  json::Object report;
  std::vector<size_t> picks;
};

EnsembleResult ensemble(const CpuEvolution &evolution, const Target &target,
                        double clock, const Handlers &handlers,
                        const std::optional<Measurement> &first,
                        const std::optional<ClassicalCall> &initialCall,
                        const std::vector<Checkpoint> &checkpoints,
                        const Sampling &sampling, Density initial,
                        std::vector<double> &populations,
                        std::vector<double> &checkpointValues, double &longest,
                        Density *finalDensity) {
  const SimulationRegister layout(evolution);
  const size_t dimension = layout.dimension;
  if (initial.empty()) {
    initial.resize(dimension * dimension);
    initial[0].real = 1;
  }
  populations.assign(dimension, 0);
  if (finalDensity)
    finalDensity->resize(dimension * dimension);
  std::vector<Branch> pending;
  pending.push_back({1,
                     0,
                     evolution.finish,
                     std::move(initial),
                     {},
                     {},
                     {},
                     {},
                     0,
                     sampling.sampled ? sampling.count : 0});
  ShotSampler sampler(sampling.seed        ? *sampling.seed
                      : sampling.records() ? randomSeed()
                                           : 0);
  struct Leaf {
    double probability;
    std::map<ReadoutKey, int64_t> outcomes;
    json::Array calls;
    size_t shots;
  };
  std::vector<Leaf> leaves;
  std::map<ReadoutKey, Measurement> seen;
  double total = 0;
  size_t visited = 0;
  while (!pending.empty()) {
    Branch branch = std::move(pending.back());
    pending.pop_back();
    if (++visited > maxBranchNodes)
      throw std::invalid_argument(
          "The readout ensemble exceeds the branch limit");
    const auto active = branch.bound ? branch.bound.get() : evolution.module;
    const bool atRoot = branch.path.empty() && !branch.bound;
    const auto stop = atRoot ? first : nextMeasurement(active, branch.path);
    const auto call =
        atRoot ? initialCall : nextClassicalCall(active, branch.path);
    if (call && (!stop || call->start < stop->end - timeTolerance)) {
      if (!checkpoints.empty())
        throw std::invalid_argument("Expectation checkpoints require exact "
                                    "branches without classical callbacks");
      const auto [input, reply] = classicalReply(*call, handlers);
      evolveBranch(evolution, branch, call->start, dimension);
      auto bound = bindClassicalReply(active, *call, reply, target);
      int64_t durationCycles = 0;
      check(cqp_module_duration_cycles(bound.get(), &durationCycles));
      const double finish = durationCycles / clock;
      evolution.validateDuration(finish);
      if (finish < branch.time - timeTolerance)
        throw std::invalid_argument(
            "A classical reply ended the schedule before its submit");
      branch.finish = std::max(branch.time, finish);
      branch.bound = std::move(bound);
      branch.calls.emplace_back(
          json::Object{{"function", call->function},
                       {"start_ns", call->start},
                       {"in_time", true},
                       {"inputs", json::Array{json::Array{input}}},
                       {"answer", json::Array{json::Array{reply}}}});
      pending.push_back(std::move(branch));
      continue;
    }
    while (branch.nextCheckpoint < checkpoints.size()) {
      const auto &checkpoint = checkpoints[branch.nextCheckpoint];
      if (!checkpoint.precedes(stop))
        break;
      evolveBranch(evolution, branch, checkpoint.time, dimension);
      checkpointValues[branch.nextCheckpoint] +=
          branch.probability *
          idealExpectation(branch.density, layout, checkpoint);
      ++branch.nextCheckpoint;
    }
    evolveBranch(evolution, branch, stop ? stop->end : branch.finish,
                 dimension);
    if (stop) {
      const auto earlier = seen.find(stop->key);
      if (earlier == seen.end() || stop->end < earlier->second.end)
        seen.insert_or_assign(stop->key, *stop);
      if (sampling.records() && seen.size() > maxShotColumns / sampling.count)
        throw std::invalid_argument(
            "The browser shot table is too large. Reduce shots per point");
      projectBranch(branch, *stop, layout, pending, sampling, sampler);
    } else {
      for (size_t index = 0; index < dimension; ++index)
        populations[index] +=
            branch.probability * branch.density[index * (dimension + 1)].real;
      if (finalDensity)
        for (size_t index = 0; index < finalDensity->size(); ++index) {
          auto &entry = (*finalDensity)[index];
          entry.real += branch.probability * branch.density[index].real;
          entry.imaginary +=
              branch.probability * branch.density[index].imaginary;
        }
      total += branch.probability;
      longest = std::max(longest, branch.time);
      leaves.push_back({branch.probability, std::move(branch.outcomes),
                        std::move(branch.calls), branch.shots});
    }
  }
  if (!std::isfinite(total) || std::abs(total - 1) > 1e-7)
    throw std::runtime_error(
        "The readout ensemble failed to conserve probability");
  std::vector<const Measurement *> ordered;
  ordered.reserve(seen.size());
  for (const auto &[key, measurement] : seen)
    ordered.push_back(&measurement);
  std::sort(ordered.begin(), ordered.end(), [](const auto *a, const auto *b) {
    return std::tie(a->end, a->key) < std::tie(b->end, b->key);
  });
  json::Array measurements;
  for (const auto *stop : ordered)
    measurements.emplace_back(json::Object{{"readout", stop->key.first},
                                           {"iteration", stop->key.second},
                                           {"qudit", stop->carrier},
                                           {"start_ns", stop->start},
                                           {"end_ns", stop->end}});
  json::Array branches;
  for (auto &leaf : leaves) {
    json::Array selected;
    for (const auto *stop : ordered) {
      const auto outcome = leaf.outcomes.find(stop->key);
      selected.emplace_back(outcome == leaf.outcomes.end() ? -1
                                                           : outcome->second);
    }
    json::Object result{{"probability", leaf.probability},
                        {"levels", std::move(selected)}};
    if (!leaf.calls.empty())
      result["calls"] = std::move(leaf.calls);
    branches.emplace_back(std::move(result));
  }
  std::vector<size_t> picks;
  if (sampling.records() && !measurements.empty()) {
    picks.reserve(sampling.count);
    if (sampling.sampled) {
      for (size_t index = 0; index < leaves.size(); ++index)
        picks.insert(picks.end(), leaves[index].shots, index);
      if (picks.size() != sampling.count)
        throw std::runtime_error("The readout ensemble lost sampled shots");
      for (size_t remaining = picks.size(); remaining > 1; --remaining) {
        const auto selected = static_cast<size_t>(sampler.unit() * remaining);
        std::swap(picks[remaining - 1], picks[selected]);
      }
    } else {
      std::vector<double> cumulative;
      cumulative.reserve(leaves.size());
      double probability = 0;
      // The exact branch artifact retains the native walk's traversal order.
      // Draw in ascending outcome order, like the stock Rust sampler.
      for (auto leaf = leaves.rbegin(); leaf != leaves.rend(); ++leaf) {
        probability += leaf->probability;
        cumulative.push_back(probability);
      }
      for (size_t shot = 0; shot < sampling.count; ++shot)
        picks.push_back(leaves.size() - sampler.draw(cumulative) - 1);
    }
  }
  return {json::Object{{"measurements", std::move(measurements)},
                       {"branches", std::move(branches)}},
          std::move(picks)};
}

std::string shotRecords(const EnsembleResult &ensemble, size_t byteLimit) {
  const auto &report = ensemble.report;
  const auto &branches = *report.getArray("branches");
  std::vector<std::string> levels;
  levels.reserve(branches.size());
  for (const auto &branch : branches)
    levels.push_back(encodeJSON(*branch.getAsObject()->get("levels")));
  std::string records =
      "{\"measurements\":" + encodeJSON(*report.get("measurements")) +
      ",\"records\":[";
  if (records.size() + 2 > byteLimit)
    throw std::invalid_argument("The browser shot artifact is too large");
  for (size_t index = 0; index < ensemble.picks.size(); ++index) {
    const auto &row = levels[ensemble.picks[index]];
    if (row.size() + (index ? 1 : 0) + 2 > byteLimit - records.size())
      throw std::invalid_argument("The browser shot artifact is too large");
    if (index)
      records += ',';
    records += row;
  }
  records += "]}";
  return records;
}

struct SimulationArtifacts {
  std::optional<json::Object> measurements;
  std::optional<json::Object> densityMatrix;
  std::string records;
};

json::Object densityMatrix(const Density &density, size_t dimension,
                           const CpuEvolution &evolution,
                           llvm::StringRef source) {
  json::Array entries;
  entries.reserve(dimension * dimension);
  for (size_t index = 0; index < dimension * dimension; ++index) {
    const auto &entry = density[index];
    if (!std::isfinite(entry.real) || !std::isfinite(entry.imaginary))
      throw std::runtime_error(
          "The final density matrix contains a non-finite entry");
    entries.emplace_back(json::Array{entry.real, entry.imaginary});
  }
  json::Object artifact{
      {"format", "cudaq-pulse.lab.density-matrix/1"},
      {"dimension", static_cast<int64_t>(dimension)},
      {"source", source},
      {"row_major", std::move(entries)},
  };
  json::Array modes;
  size_t remaining = dimension;
  for (const auto carrier : evolution.modes) {
    if (carrier < 0 || static_cast<size_t>(carrier) >= evolution.levels.size())
      return artifact;
    const auto levels = evolution.levels[carrier];
    if (levels < 1 || static_cast<size_t>(levels) > remaining ||
        remaining % levels != 0)
      return artifact;
    modes.emplace_back(json::Object{{"carrier", carrier}, {"levels", levels}});
    remaining /= levels;
  }
  if (!modes.empty() && remaining == 1)
    artifact["modes_fastest_first"] = std::move(modes);
  return artifact;
}

SimulationArtifacts simulate(cqp_module module, const Target &target,
                             const json::Object &options, double clock,
                             double duration, bool hasClassicalInstructions,
                             const std::vector<Checkpoint> &checkpoints,
                             const Sampling &sampling, size_t byteLimit,
                             json::Object &result) {
  const auto *simulation = options.getObject("simulation");
  const auto *iq = simulation ? simulation->get("iq") : nullptr;
  if ((options.get("simulation") && !simulation) ||
      (iq && iq->kind() != json::Value::Null &&
       iq->getAsBoolean().value_or(true)) ||
      (simulation &&
       (simulation->getString("backend").value_or("cpu") != "cpu" ||
        simulation->get("handlers"))))
    throw std::invalid_argument(
        "Browser readout supports ideal level-resolving CPU simulation");
  if (!checkpoints.empty() && (sampling.sampled || sampling.count != 1))
    throw std::invalid_argument("Expectation checkpoints require exact "
                                "branches and one shot per point");
  const auto *densitySetting =
      simulation ? simulation->get("record_density_matrix") : nullptr;
  if (densitySetting && !densitySetting->getAsBoolean())
    throw std::invalid_argument(
        "simulation.record_density_matrix must be a Boolean");
  const bool recordDensity = densitySetting && *densitySetting->getAsBoolean();
  const auto handlers = classicalHandlers(options);
  const auto initialCall = nextClassicalCall(module, {});
  const bool hasClassical =
      hasClassicalInstructions || initialCall || !handlers.empty();
  if (hasClassical && !checkpoints.empty())
    throw std::invalid_argument("Expectation checkpoints require exact "
                                "branches without classical callbacks");
  const auto first = nextMeasurement(module, {});
  const CpuEvolution evolution(module, options, duration, hasClassical);
  auto initial =
      thermalDensity(evolution.modes, evolution.levels, evolution.thermal);
  std::vector<double> populations;
  std::vector<double> checkpointValues(checkpoints.size(), 0);
  double realizedDuration = 0;
  SimulationArtifacts artifacts;
  if (first || hasClassical || !checkpoints.empty()) {
    Density finalDensity;
    auto ensembleResult = ensemble(
        evolution, target, clock, handlers, first, initialCall, checkpoints,
        sampling, std::move(initial), populations, checkpointValues,
        realizedDuration, recordDensity ? &finalDensity : nullptr);
    const auto &measurements = *ensembleResult.report.getArray("measurements");
    const auto &branches = *ensembleResult.report.getArray("branches");
    if (recordDensity) {
      const auto source = measurements.empty() ? "direct"
                          : sampling.sampled   ? "sampled-ensemble"
                                               : "exact-ensemble";
      artifacts.densityMatrix =
          densityMatrix(finalDensity, populations.size(), evolution, source);
    }
    const bool recordedCall =
        std::any_of(branches.begin(), branches.end(), [](const auto &branch) {
          return branch.getAsObject()->get("calls");
        });
    if (!measurements.empty() || recordedCall) {
      result["measurements"] = ensembleResult.report["measurements"];
      json::Array preview;
      for (size_t i = 0; i < std::min<size_t>(64, branches.size()); ++i)
        preview.push_back(branches[i]);
      result["branches"] = std::move(preview);
      result["branch_count"] = static_cast<int64_t>(branches.size());
      if (!ensembleResult.picks.empty()) {
        result["record_count"] =
            static_cast<int64_t>(ensembleResult.picks.size());
        artifacts.records = shotRecords(ensembleResult, byteLimit);
      }
      artifacts.measurements = std::move(ensembleResult.report);
    }
  } else {
    Density density(CQP_CPU_PROGRAM_MAX_DIMENSION *
                    CQP_CPU_PROGRAM_MAX_DIMENSION);
    const auto dimension = evolution.evolve(module, density, initial);
    populations.reserve(dimension);
    for (size_t i = 0; i < dimension; ++i)
      populations.push_back(density[i * (dimension + 1)].real);
    if (recordDensity)
      artifacts.densityMatrix =
          densityMatrix(density, dimension, evolution, "direct");
  }
  const auto populationLevel =
      options.getInteger("population_level").value_or(1);
  if (populationLevel < 0 ||
      static_cast<size_t>(populationLevel) >= populations.size())
    throw std::invalid_argument(
        "population_level is outside the simulated basis");
  result["populations"] = json::Value(populations);
  json::Object metrics{{"population", populations[populationLevel]}};
  if (hasClassical)
    metrics["simulated_duration_ns"] = realizedDuration;
  for (size_t i = 0; i < checkpoints.size(); ++i)
    metrics[checkpoints[i].metric] = checkpointValues[i];
  result["metrics"] = std::move(metrics);
  return artifacts;
}

void addArtifact(json::Object &artifacts, llvm::StringRef name,
                 cqp_buffer payload, size_t &remainingBytes) {
  if (payload.size > remainingBytes)
    throw std::invalid_argument(
        "The sweep produces too much artifact data for the browser");
  remainingBytes -= payload.size;
  artifacts[name] =
      std::string(static_cast<const char *>(payload.data), payload.size);
}

int64_t addTimingCycles(int64_t first, int64_t second) {
  int64_t result;
  if (__builtin_add_overflow(first, second, &result))
    throw std::overflow_error("Timing exceeds the supported cycle range");
  return result;
}

int64_t multiplyTimingCycles(int64_t count, int64_t cycles) {
  int64_t result;
  if (__builtin_mul_overflow(count, cycles, &result))
    throw std::overflow_error("Timing exceeds the supported cycle range");
  return result;
}

std::optional<int64_t> latestBoundedEnd(cqp_module module,
                                        int64_t scheduledEnd) {
  auto timing = sized<cqp_timing_table>();
  check(cqp_module_timing(module, &timing));
  OwnedBuffer storage{timing.storage};
  std::vector<int64_t> added(timing.line_count);
  for (size_t index = 0; index < timing.break_count; ++index) {
    const auto &point = timing.breaks[index];
    if (point.highest < 0 || walkName(timing.strings, point.kind) != "wait")
      return {};
    const auto extra =
        multiplyTimingCycles(point.trips, point.highest - point.lowest);
    for (size_t i = 0; i < point.moved.count; ++i) {
      const auto line = timing.line_lists.data[point.moved.begin + i];
      added[line] = addTimingCycles(added[line], extra);
    }
  }
  for (size_t i = 0; i < timing.line_count; ++i)
    scheduledEnd = std::max(
        scheduledEnd, addTimingCycles(timing.lines[i].latest_end, added[i]));
  return scheduledEnd;
}

std::optional<json::Object>
acquisitionWindows(cqp_module module, double clock,
                   const ControlAttributes *control) {
  auto table = sized<cqp_acquisition_window_table>();
  const auto status = cqp_module_acquisition_windows(module, &table);
  OwnedBuffer storage{table.storage};
  check(status);
  if (table.window_count == 0)
    return {};
  json::Array windows;
  std::optional<int64_t> acquisitionEnd;
  for (size_t index = 0; index < table.window_count; ++index) {
    const auto &window = table.windows[index];
    const auto [begin, count] = window.rounds;
    if (begin > table.round_count || count > table.round_count - begin)
      throw std::runtime_error(
          "Native acquisition loop range is outside the table");
    json::Array rounds;
    bool reachable = true;
    int64_t lastRound = 0;
    for (size_t round = begin; round < begin + count; ++round) {
      const auto &item = table.rounds[round];
      rounds.emplace_back(json::Object{
          {"trips", item.trips},
          {"shift_cycles",
           item.has_shift ? json::Value(item.shift) : json::Value(nullptr)},
      });
      if (control && item.trips > 0 && item.has_shift && item.shift > 0)
        lastRound = addTimingCycles(
            lastRound, multiplyTimingCycles(item.trips - 1, item.shift));
      reachable &= item.trips > 0;
    }
    json::Object row{
        {"qudit",
         window.qudit >= 0 ? json::Value(window.qudit) : json::Value(nullptr)},
        {"end_cycles", window.end},
        {"rounds", std::move(rounds)},
    };
    if (control) {
      const auto returned = control->returnDelayCycles(window.qudit, clock);
      const auto inputEnd = addTimingCycles(window.end, returned);
      row["input_end_cycles"] = inputEnd;
      row["return_delay_cycles"] = returned;
      if (reachable) {
        const auto end = addTimingCycles(addTimingCycles(inputEnd, lastRound),
                                         control->acquisitionStopDeadCycles);
        acquisitionEnd = std::max(acquisitionEnd.value_or(0), end);
      }
    }
    windows.emplace_back(std::move(row));
  }
  json::Object report{{"format", "pulse-lab.acquisition-windows/1"},
                      {"clock_ghz", clock},
                      {"windows", std::move(windows)}};
  if (acquisitionEnd) {
    report["acquisition_end_cycles"] = *acquisitionEnd;
    report["acquisition_stop_dead_cycles"] = control->acquisitionStopDeadCycles;
  }
  return report;
}

bool exportController(cqp_module module, const cqp_export_options &options,
                      int64_t selection, OwnedBuffer &artifact,
                      json::Array &diagnostics, llvm::StringRef prefix = {},
                      int64_t version = 1) {
  const auto status =
      version == 2
          ? cqp_export_controller_v2(module, &options, &artifact.data, nullptr)
          : cqp_export_controller_v1(module, &options, selection,
                                     &artifact.data);
  if (status == CQP_OK)
    return true;
  const auto *error = cqp_last_error();
  diagnostics.emplace_back(json::Object{
      {"severity", "warning"},
      {"message", prefix.str() + (error->message ? error->message
                                                 : "Controller export failed")},
  });
  return false;
}

cqp_export_options controllerExportOptions(const Target &target) {
  auto options = sized<cqp_export_options>();
  options.quantum_system = target.name.c_str();
  options.schedule = target.policy.c_str();
  options.qudits = {target.carriers.data(), target.carriers.size()};
  options.drive_frequencies_hz = {target.driveFrequencies.data(),
                                  target.driveFrequencies.size()};
  options.readout_frequencies_hz = {target.readoutFrequencies.data(),
                                    target.readoutFrequencies.size()};
  if (target.controllerVersion == 2)
    options.readout_depletion_ns = {target.readoutDepletion.data(),
                                    target.readoutDepletion.size()};
  return options;
}

json::Value parseController(const OwnedBuffer &artifact) {
  const llvm::StringRef serialized(
      static_cast<const char *>(artifact.data.data), artifact.data.size);
  auto parsed = json::parse(serialized);
  if (!parsed)
    throw std::runtime_error(llvm::toString(parsed.takeError()));
  return std::move(*parsed);
}

Module controllerProjection(cqp_module module, const Target &target) {
  Module clone(nullptr, cqp_module_free);
  if (!target.control || target.sharedLines.empty() ||
      std::none_of(target.control->lines.begin(), target.control->lines.end(),
                   [](const auto &line) {
                     return line.delay_cycles || line.fine_delay_ns != 0;
                   }))
    return clone;

  // The schedule already includes the coarse delay applied by the compiler.
  // Clear the delay declarations on the export copy; format /1 carries
  // instruction timing and the per-line fine adjustment separately.
  OwnedBuffer printed;
  check(cqp_module_print(module, CQP_IR_PULSE, &printed.data));
  auto read = sized<cqp_read_options>();
  read.version = CQP_LOAD_OPTIONS_VERSION;
  read.entry = text("main");
  cqp_module handle = nullptr;
  check(cqp_module_read(printed.data.data, printed.data.size, &read, &handle));
  clone.reset(handle);
  target.control->apply(clone.get(), target.clock, false);
  return clone;
}

void restoreFineDelay(json::Value &projection,
                      const ControlAttributes &control) {
  auto *program = projection.getAsObject();
  auto *lines = program ? program->getArray("lines") : nullptr;
  if (!lines)
    throw std::runtime_error("The controller projection has no lines");
  for (auto &row : *lines) {
    auto *fields = row.getAsObject();
    if (!fields)
      continue;
    const auto role = fields->getString("role");
    const auto qudit = fields->getInteger("qudit");
    if (!qudit || (role != "drive" && role != "readout"))
      continue;
    const auto kind =
        role == "readout" ? CQP_CONTROL_LINE_READOUT : CQP_CONTROL_LINE_DRIVE;
    const auto line = std::find_if(
        control.lines.begin(), control.lines.end(), [&](const auto &candidate) {
          return candidate.kind == kind && candidate.qudit == *qudit;
        });
    if (line != control.lines.end())
      (*fields)["fine_delay_ns"] = line->fine_delay_ns;
  }
}

void checkSharedWaveformMemory(cqp_module module, const SharedLine &line) {
  if (line.waveformLimit < 0)
    return;
  std::vector<cqp_pulse_memory_line> members;
  for (int64_t qudit : line.qudits)
    members.push_back({qudit, static_cast<uint8_t>(line.readout)});
  auto limits = sized<cqp_controller_limits>();
  limits.samples_num = line.samplesNum;
  limits.samples_den = line.samplesDen;
  limits.granule = 1;
  limits.waveform_samples = line.waveformLimit;
  limits.max_frequencies_per_line = -1;
  limits.flags = CQP_LIMIT_MEMORY_ONLY | CQP_LIMIT_SHARED_MEMORY;
  limits.memory_lines = members.data();
  limits.memory_line_count = members.size();
  auto result = sized<cqp_controller_limit_result>();
  check(cqp_module_controller_check(module, &limits, &result));
  OwnedBuffer messages{result.messages};
  if (result.violation_count || result.unresolved_count || result.needs_summary)
    throw std::invalid_argument(
        line.label() + ": " +
        (messages.data.size ? static_cast<const char *>(messages.data.data)
                            : "waveform memory could not be verified"));
}

struct SharedUsage {
  using Arms = std::map<int64_t, bool>;

  struct Span {
    int64_t start;
    int64_t end;
    Arms arms;
  };

  std::map<int64_t, int64_t> transitions;
  std::set<std::pair<int64_t, double>> frequencies;
  std::vector<Span> spans;
  bool branched = false;

  void add(int64_t start, int64_t end, double frequency, int64_t carrier,
           Arms arms = {}) {
    frequencies.emplace(carrier, frequency);
    if (end > start) {
      ++transitions[start];
      --transitions[end];
      branched |= !arms.empty();
      spans.push_back({start, end, std::move(arms)});
    }
  }

  static void checkCapacity(const SharedLine &line, size_t concurrent,
                            int64_t cycle, bool programClock) {
    if (concurrent > static_cast<size_t>(line.maxConcurrentTones))
      throw std::invalid_argument(
          line.label() + " plays " + std::to_string(concurrent) +
          (programClock ? " tones at once from program cycle "
                        : " tones at once from cycle ") +
          std::to_string(cycle) + "; it plays at most " +
          std::to_string(line.maxConcurrentTones) + " (max_concurrent_tones)");
  }

  // Each controller event belongs to the intersection of its recorded branch
  // arms. Partition only ambiguous overlaps, without counting exclusive arms
  // together. A bounded search refuses rather than guessing on large trees.
  static size_t simultaneous(const SharedLine &line,
                             const std::vector<const Span *> &active,
                             Arms &assigned, size_t &budget) {
    if (active.size() <= static_cast<size_t>(line.maxConcurrentTones))
      return active.size();
    if (active.size() > budget)
      throw std::invalid_argument(
          line.label() + " exceeds the browser's branch validation budget");
    budget -= active.size();
    std::optional<int64_t> branch;
    for (const auto *span : active) {
      if (span->arms.size() > budget)
        throw std::invalid_argument(
            line.label() + " exceeds the browser's branch validation budget");
      budget -= span->arms.size();
      for (const auto &[id, arm] : span->arms)
        if (!assigned.contains(id) && (!branch || id < *branch))
          branch = id;
    }
    if (!branch)
      return active.size();
    std::vector<const Span *> arms[2];
    for (const auto *span : active) {
      const auto found = span->arms.find(*branch);
      if (found == span->arms.end()) {
        for (auto &arm : arms)
          arm.push_back(span);
      } else {
        arms[found->second].push_back(span);
      }
    }
    if (assigned.size() >= 64)
      throw std::invalid_argument(line.label() +
                                  " exceeds the browser's branch depth limit");
    size_t most = 0;
    for (bool arm : {false, true}) {
      assigned.emplace(*branch, arm);
      most = std::max(most, simultaneous(line, arms[arm], assigned, budget));
      assigned.erase(*branch);
      if (most > static_cast<size_t>(line.maxConcurrentTones))
        break;
    }
    return most;
  }

  void check(const SharedLine &line, bool programClock = false) const {
    if (branched) {
      std::multimap<int64_t, const Span *> starts;
      std::multimap<int64_t, const Span *> active;
      for (const auto &span : spans)
        starts.emplace(span.start, &span);
      size_t budget = 1'000'000;
      for (auto it = starts.begin(); it != starts.end();) {
        const auto cycle = it->first;
        active.erase(active.begin(), active.upper_bound(cycle));
        for (; it != starts.end() && it->first == cycle; ++it)
          active.emplace(it->second->end, it->second);
        if (active.size() <= static_cast<size_t>(line.maxConcurrentTones))
          continue;
        std::vector<const Span *> overlapping;
        for (const auto &[end, span] : active)
          overlapping.push_back(span);
        Arms assigned;
        checkCapacity(line, simultaneous(line, overlapping, assigned, budget),
                      cycle, programClock);
      }
    } else {
      int64_t concurrent = 0;
      for (const auto &[cycle, delta] : transitions) {
        concurrent += delta;
        checkCapacity(line, concurrent, cycle, programClock);
      }
    }
    if (line.frequencyLimit >= 0 &&
        frequencies.size() > static_cast<uint64_t>(line.frequencyLimit))
      throw std::invalid_argument(
          line.label() + ": " + std::to_string(frequencies.size()) +
          " tone frequencies; the controller holds " +
          std::to_string(line.frequencyLimit) + " per line");
  }
};

void checkSharedProjection(const SharedLine &line, const json::Array &lines,
                           const json::Array &events, bool ownCarrier) {
  const llvm::StringRef role = line.readout ? "readout" : "drive";
  std::map<int64_t, int64_t> logical;
  std::set<int64_t> placed;
  for (const auto &row : lines) {
    const auto *fields = row.getAsObject();
    if (!fields || fields->getString("role") != role)
      continue;
    const auto qudit = fields->getInteger("qudit");
    if (!qudit || !line.contains(*qudit))
      continue;
    const auto id = fields->getInteger("line");
    if (!id || !placed.insert(*qudit).second || fields->get("qudits") ||
        !logical.emplace(*id, *qudit).second)
      throw std::invalid_argument(line.label() +
                                  " requires independent logical lines");
  }

  SharedUsage usage;
  for (const auto &row : events) {
    const auto *event = row.getAsObject();
    if (!event || event->getString("kind") != role)
      continue;
    const auto qudit = event->getInteger("qudit");
    if (!qudit || !line.contains(*qudit))
      continue;
    const auto id = event->getInteger("line");
    if (!id || !logical.contains(*id) || logical.at(*id) != *qudit ||
        event->get("qudits"))
      throw std::invalid_argument(line.label() +
                                  " cannot identify a pulse's logical output");
    const auto start = event->getInteger("start_cycles");
    const auto duration = event->getInteger("duration_cycles");
    const auto end = event->getInteger("end_cycles");
    const auto *conditions = event->getArray("conditions");
    if (!start || !duration || !end || *start < 0 || *end < *start ||
        *end - *start != *duration || !conditions ||
        !event->getObject("waveform") || event->get("runtime"))
      throw std::invalid_argument(line.label() +
                                  " needs fixed waveform timing");
    const auto frequency = event->getNumber("frequency_hz");
    if (!frequency || !std::isfinite(*frequency))
      throw std::invalid_argument(line.label() +
                                  " needs finite, resolved pulse frequencies");
    SharedUsage::Arms arms;
    for (const auto &entry : *conditions) {
      const auto *fields = entry.getAsObject();
      const auto branch = fields ? fields->getInteger("branch") : std::nullopt;
      const auto arm = fields ? fields->getBoolean("arm") : std::nullopt;
      if (!branch || *branch < 0 || !arm || !arms.emplace(*branch, *arm).second)
        throw std::invalid_argument(
            line.label() + " needs a resolved branch arm for each pulse");
    }
    usage.add(*start, *end, *frequency, ownCarrier ? *qudit : -1,
              std::move(arms));
  }
  usage.check(line);
}

void checkSharedDetail(cqp_module module, const Target &target) {
  auto detail = sized<cqp_detail_table>();
  check(cqp_module_detail(module, 0, &detail));
  OwnedBuffer storage{detail.storage};
  std::map<std::pair<bool, int64_t>, std::pair<size_t, int64_t>> members;
  for (size_t index = 0; index < target.sharedLines.size(); ++index) {
    const auto &line = target.sharedLines[index];
    for (int64_t qudit : line.qudits)
      members.emplace(std::pair{line.readout, qudit}, std::pair{index, -1});
  }
  std::vector<SharedUsage> usage(target.sharedLines.size());
  for (size_t index = 0; index < detail.count; ++index) {
    const auto kind = walkName(detail.strings, detail.kinds[index]);
    if (kind != "drive" && kind != "readout" && kind != "probe")
      continue;
    const bool readout = kind != "drive";
    const auto qudit = detail.qudits[index];
    auto found = members.find({readout, qudit});
    if (found == members.end())
      continue;
    const auto nativeLine = detail.event_lines[index];
    const auto [group, previousLine] = found->second;
    const auto &line = target.sharedLines[group];
    if (nativeLine < 0 ||
        static_cast<size_t>(nativeLine) >= detail.line_count ||
        detail.lines[nativeLine].qudit != qudit ||
        (previousLine >= 0 && previousLine != nativeLine))
      throw std::invalid_argument(line.label() +
                                  " requires independent logical lines");
    found->second.second = nativeLine;
    const auto start = detail.starts[index];
    const auto end = detail.ends[index];
    const auto duration = detail.durations[index];
    const auto frequency = detail.frequencies_hz[index];
    if ((detail.present[index] & 7) != 7 || start < 0 || end < start ||
        end - start != duration || detail.conditions[index].count ||
        detail.runtime_indices[index] >= 0 || !std::isfinite(frequency) ||
        detail.waveform_indices[index] >= detail.waveform_count)
      throw std::invalid_argument(line.label() +
                                  " needs fixed unconditional waveform timing "
                                  "and finite, resolved frequencies");
    usage[group].add(start, end, frequency, target.ownCarrier ? qudit : -1);
  }
  for (size_t index = 0; index < target.sharedLines.size(); ++index) {
    const auto &line = target.sharedLines[index];
    usage[index].check(line, true);
    checkSharedWaveformMemory(module, line);
  }
}

void checkSharedLines(cqp_module module, cqp_module exportable,
                      const Target &target, const cqp_export_options &options,
                      const json::Object &timing,
                      bool hasClassicalInstructions) {
  if (target.sharedLines.empty())
    return;
  if (timing.getString("layout") == "calls" || hasClassicalInstructions)
    throw std::invalid_argument("Composed shared lines cannot validate "
                                "retained calls or external replies");
  auto sites = sized<cqp_site_table>();
  check(cqp_module_site_tree(module, &sites));
  OwnedBuffer siteStorage{sites.storage};
  bool hasLoop = false, hasBranch = false;
  for (size_t index = 0; index < sites.row_count; ++index) {
    const auto &site = sites.rows[index];
    hasBranch |= site.kind == CQP_SITE_BRANCH;
    hasLoop |= site.kind == CQP_SITE_LOOP;
    if (site.kind == CQP_SITE_LOOP && site.trips < 0)
      throw std::invalid_argument(
          "Composed shared lines need a fixed repeat count");
    if (site.kind == CQP_SITE_BARRIER || (site.flags & 8) ||
        (site.kind == CQP_SITE_TIMED && site.line >= 0 &&
         (site.flags & 6) != 6))
      throw std::invalid_argument("Composed shared lines do not support "
                                  "sliding or runtime timing");
  }
  if (hasLoop && hasBranch)
    throw std::invalid_argument("Composed shared lines cannot verify branches "
                                "across retained loop iterations");
  bool hasProbe = false;
  for (const auto &event : *timing.getArray("events")) {
    const auto *row = event.getAsObject();
    hasProbe |= row->getString("operation") == "probe";
    if (const auto *broadcast = row->getArray("qudits"))
      for (const auto &member : *broadcast)
        if (auto qudit = member.getAsInteger();
            qudit &&
            std::any_of(target.sharedLines.begin(), target.sharedLines.end(),
                        [&](const auto &line) {
                          return !line.readout && line.contains(*qudit);
                        }))
          throw std::invalid_argument("A broadcast drive cannot use a composed "
                                      "independent shared drive line");
  }

  // A raw probe acquisition is carried by the native detail table. The
  // controller /1 format intentionally has no payload for its windows.
  if (hasProbe) {
    if (hasLoop || hasBranch)
      throw std::invalid_argument(
          "Composed shared probes need flat timing for acquisition validation");
    checkSharedDetail(module, target);
    return;
  }

  std::map<int64_t, std::vector<const SharedLine *>> owners;
  for (const auto &line : target.sharedLines)
    owners[line.owner].push_back(&line);
  // Each controller's actual /1 projection provides the physical clock and
  // the finite, resolved timing and frequencies of its logical lines.
  for (const auto &[owner, groups] : owners) {
    OwnedBuffer projection;
    if (cqp_export_controller_v1(exportable, &options, owner,
                                 &projection.data) != CQP_OK) {
      const auto *error = cqp_last_error();
      throw std::invalid_argument(
          "Cannot verify shared lines on controller " + std::to_string(owner) +
          ": " +
          (error->message ? error->message : "controller export failed"));
    }
    auto parsed = parseController(projection);
    const auto *program = parsed.getAsObject();
    const auto *lines = program ? program->getArray("lines") : nullptr;
    const auto *events = program ? program->getArray("events") : nullptr;
    const auto clock = program ? program->getNumber("clock_ghz") : std::nullopt;
    const auto projected =
        program
            ? program->getInteger("controller")
                  .value_or(target.control->controllers.size() == 1 ? 0 : -1)
            : -1;
    if (!lines || !events || !clock || projected != owner)
      throw std::runtime_error("The shared line projection did not identify "
                               "its controller and clock");
    for (const auto *group : groups) {
      if (!sameRate(*clock, group->clock))
        throw std::invalid_argument(
            group->label() +
            " has a different clock from its controller projection");
      checkSharedProjection(*group, *lines, *events, target.ownCarrier);
      checkSharedWaveformMemory(module, *group);
    }
  }
}

void sampleComposedController(cqp_module module, cqp_export_options options,
                              const Target &target, OwnedBuffer &artifact,
                              json::Array &diagnostics) {
  auto parsed = parseController(artifact);
  const auto *program = parsed.getAsObject();
  const auto *events = program ? program->getArray("events") : nullptr;
  const auto clock = program ? program->getNumber("clock_ghz") : std::nullopt;
  // The native exporter only includes the controller index for a
  // multi-controller program. In that case it is the actual selection, even for
  // implicit calls.
  const auto selection =
      program ? program->getInteger("controller")
                    .value_or(target.controllerSampleRates.size() == 1 ? 0 : -1)
              : -1;
  if (!events || !clock || *clock <= 0 || selection < 0 ||
      static_cast<uint64_t>(selection) >= target.controllerSampleRates.size())
    throw std::runtime_error(
        "The controller export did not identify its clock and index");
  const double rate = target.controllerSampleRates[selection];
  const std::string prefix =
      "Controller " + std::to_string(selection) + " waveform preview: ";
  // Count only the projected part and include every expanded waveform event.
  // The native /1 exporter uses this part's clock when it samples the events.
  double waveformCycles = 0;
  for (const auto &event : *events)
    if (const auto *row = event.getAsObject();
        row && row->getObject("waveform"))
      waveformCycles += row->getInteger("duration_cycles").value_or(0);
  if (waveformCycles > 0 &&
      waveformCycles * (rate / *clock) > maxWaveformPreviewSamples) {
    diagnostics.emplace_back(json::Object{
        {"severity", "warning"},
        {"message", prefix + "skipped above 200,000 samples"},
    });
    return;
  }
  options.sample = 1;
  options.sample_rate_ghz = rate;
  OwnedBuffer sampled;
  if (exportController(module, options, selection, sampled, diagnostics,
                       prefix))
    std::swap(artifact.data, sampled.data);
}

void exportCompactController(cqp_module module, cqp_export_options options,
                             const Target &target, OwnedBuffer &artifact,
                             json::Array &diagnostics) {
  if (!target.sharedLines.empty()) {
    diagnostics.emplace_back(json::Object{
        {"severity", "warning"},
        {"message",
         "Controller format /2 does not carry composed shared outputs"},
    });
    return;
  }
  if (!exportController(module, options, target.controller, artifact,
                        diagnostics, {}, 2))
    return;
  const auto rate = target.controllerSampleRates.size() == 1
                        ? target.controllerSampleRates.front()
                        : target.sampleRate;
  if (rate <= 0)
    return;
  auto parsed = parseController(artifact);
  const auto *program = parsed.getAsObject();
  const auto *waveforms = program ? program->getArray("waveforms") : nullptr;
  const auto clock = program ? program->getNumber("clock_ghz") : std::nullopt;
  if (!waveforms || !clock || *clock <= 0)
    throw std::runtime_error(
        "The compact controller did not describe its waveforms and clock");
  // Compact export samples its waveform library once, regardless of loop trips.
  double waveformCycles = 0;
  for (const auto &waveform : *waveforms) {
    const auto *row = waveform.getAsObject();
    const auto *parameters = row ? row->getObject("params") : nullptr;
    const auto cycles =
        parameters ? parameters->getNumber("duration") : std::nullopt;
    if (!cycles || !std::isfinite(*cycles) || *cycles < 0) {
      diagnostics.emplace_back(json::Object{
          {"severity", "warning"},
          {"message",
           "Compact waveform preview needs resolved waveform durations"},
      });
      return;
    }
    waveformCycles += *cycles;
  }
  if (waveformCycles * (rate / *clock) > maxWaveformPreviewSamples) {
    diagnostics.emplace_back(json::Object{
        {"severity", "warning"},
        {"message", "Sample preview skipped above 200,000 samples"},
    });
    return;
  }
  options.sample = 1;
  options.sample_rate_ghz = rate;
  OwnedBuffer sampled;
  if (exportController(module, options, target.controller, sampled, diagnostics,
                       "Compact waveform preview: ", 2))
    std::swap(artifact.data, sampled.data);
}

json::Object runPoint(cqp_module module, const Target &target,
                      const json::Object &options, const json::Object &point,
                      bool evaluate, const Sampling &sampling,
                      size_t &remainingArtifactBytes) {
  check(cqp_module_check_program_limits(module,
                                        target.scheduling.readout_latency));
  auto stops = sized<cqp_expectation_stop_table>();
  check(cqp_module_expectation_stops(module, &stops));
  OwnedBuffer stopsStorage{stops.storage};
  if (!std::isfinite(stops.clock_ghz) || stops.clock_ghz <= 0)
    throw std::invalid_argument("The Pulse program needs a positive clock");
  if (options.get("clock_ghz") &&
      std::abs(target.clock - stops.clock_ghz) > 1e-9)
    throw std::invalid_argument(
        "The selected clock differs from the Pulse program clock");
  auto timing = schedule(module, stops.clock_ghz);
  if (evaluate && !timing.getArray("motion_events")->empty())
    throw std::invalid_argument(
        "Browser simulation cannot evolve qudit motion. Use Compile to "
        "inspect the scheduled moves.");
  const double duration = timing.getNumber("duration_ns").value();
  double waveformNanoseconds = 0;
  bool hasClassicalInstructions = false;
  for (const auto &event : *timing.getArray("events")) {
    const auto &fields = *event.getAsObject();
    waveformNanoseconds += fields.getNumber("duration_ns").value_or(0);
    const auto operation = fields.getString("operation").value_or("");
    hasClassicalInstructions |=
        operation == "submit" || operation == "answer" ||
        operation.ends_with(".submit") || operation.ends_with(".answer");
  }
  auto exporting = controllerExportOptions(target);
  auto projection = controllerProjection(module, target);
  const auto exportable = projection ? projection.get() : module;
  checkSharedLines(module, exportable, target, exporting, timing,
                   hasClassicalInstructions);
  json::Object row{{"point", json::Object(point)},
                   {"schedule", std::move(timing)}};
  json::Object artifacts;
  if (evaluate) {
    const auto observations = checkpoints(stops, options);
    auto simulation = simulate(module, target, options, stops.clock_ghz,
                               duration, hasClassicalInstructions, observations,
                               sampling, remainingArtifactBytes, row);
    if (simulation.densityMatrix) {
      const auto payload = encodeJSON(std::move(*simulation.densityMatrix));
      addArtifact(artifacts, "density_matrix", {payload.data(), payload.size()},
                  remainingArtifactBytes);
    }
    if (simulation.measurements) {
      const auto payload = encodeJSON(std::move(*simulation.measurements));
      addArtifact(artifacts, "measurement_branches",
                  {payload.data(), payload.size()}, remainingArtifactBytes);
    }
    if (!simulation.records.empty())
      addArtifact(artifacts, "shot_records",
                  {simulation.records.data(), simulation.records.size()},
                  remainingArtifactBytes);
  }

  OwnedBuffer printed;
  check(cqp_module_print(module, CQP_IR_PULSE, &printed.data));
  addArtifact(artifacts, "scheduled_mlir", printed.data,
              remainingArtifactBytes);
  json::Array diagnostics;
  std::optional<json::Object> acquisition;
  try {
    acquisition = acquisitionWindows(
        module, stops.clock_ghz, target.control ? &*target.control : nullptr);
  } catch (const std::runtime_error &error) {
    diagnostics.emplace_back(json::Object{
        {"severity", "warning"},
        {"message", error.what()},
        {"operation", "module_acquisition_windows"},
    });
  }
  if (acquisition) {
    if (const auto end = acquisition->getInteger("acquisition_end_cycles")) {
      auto &schedule = *row.getObject("schedule");
      schedule["acquisition_end_cycles"] = *end;
      schedule["acquisition_end_ns"] = *end / stops.clock_ghz;
      try {
        if (const auto latest = latestBoundedEnd(
                module, *schedule.getInteger("duration_cycles"))) {
          const auto shot = std::max(*latest, *end) / stops.clock_ghz;
          schedule["raw_shot_duration_ns"] = shot;
          (*acquisition)["raw_shot_duration_ns"] = shot;
        }
      } catch (const std::runtime_error &error) {
        diagnostics.emplace_back(json::Object{
            {"severity", "warning"},
            {"message", error.what()},
            {"operation", "module_timing"},
        });
      }
    }
    const auto payload = encodeJSON(std::move(*acquisition));
    addArtifact(artifacts, "acquisition_windows",
                {payload.data(), payload.size()}, remainingArtifactBytes);
  }
  if (target.controllerExport && target.controllerVersion == 1 &&
      target.controllerSampleRates.empty()) {
    if (waveformNanoseconds * target.sampleRate > maxWaveformPreviewSamples) {
      diagnostics.emplace_back(json::Object{
          {"severity", "warning"},
          {"message", "Sample preview skipped above 200,000 samples"},
      });
    } else if (target.sampleRate > 0) {
      exporting.sample = 1;
      exporting.sample_rate_ghz = target.sampleRate;
    }
  }
  OwnedBuffer controller;
  if (target.controllerExport && target.controllerVersion == 2) {
    exportCompactController(module, exporting, target, controller, diagnostics);
    if (controller.data.data)
      addArtifact(artifacts, "controller", controller.data,
                  remainingArtifactBytes);
  } else if (target.controllerExport &&
             exportController(exportable, exporting, target.controller,
                              controller, diagnostics)) {
    if (!target.controllerSampleRates.empty())
      sampleComposedController(exportable, exporting, target, controller,
                               diagnostics);
    if (projection) {
      auto artifact = parseController(controller);
      restoreFineDelay(artifact, *target.control);
      const auto payload = encodeJSON(std::move(artifact));
      addArtifact(artifacts, "controller", {payload.data(), payload.size()},
                  remainingArtifactBytes);
    } else
      addArtifact(artifacts, "controller", controller.data,
                  remainingArtifactBytes);
  }
  if (!diagnostics.empty())
    row["diagnostics"] = std::move(diagnostics);
  row["artifacts"] = std::move(artifacts);
  return row;
}

Sampling samplingOptions(const json::Object &request,
                         const json::Object &options) {
  const auto *simulation = options.getObject("simulation");
  const auto *nestedShots =
      simulation ? simulation->get("shots_count") : nullptr;
  const auto *requestedShots = request.get("shots");
  if (nestedShots && nestedShots->kind() == json::Value::Null)
    nestedShots = nullptr;
  if (requestedShots && nestedShots &&
      requestedShots->getAsInteger() != nestedShots->getAsInteger())
    throw std::invalid_argument("shots and simulation.shots_count must agree");
  const auto *shotsValue = requestedShots ? requestedShots : nestedShots;
  const auto shots = shotsValue ? shotsValue->getAsInteger().value_or(-1) : 1;
  if (shots < 0 || static_cast<uint64_t>(shots) > maxShots)
    throw std::invalid_argument(
        "Give an integer from 0 to 1,000,000 shots per point");
  const auto *coverage = simulation ? simulation->get("branches") : nullptr;
  const auto mode = coverage ? coverage->getAsString().value_or("") : "all";
  if (mode != "all" && mode != "sampled")
    throw std::invalid_argument("Choose all or sampled readout branches");
  if (mode == "sampled" && shots == 0)
    throw std::invalid_argument(
        "Sampled branches require at least one shot per point");
  const auto *seedValue = options.get("seed");
  if (!seedValue && simulation)
    seedValue = simulation->get("seed");
  std::optional<uint64_t> seed;
  if (seedValue && seedValue->kind() != json::Value::Null) {
    seed = seedValue->getAsUINT64();
    if (!seed)
      throw std::invalid_argument(
          "The shot seed must be an unsigned 64-bit integer");
  }
  return {static_cast<size_t>(shots), mode == "sampled", seed};
}

json::Object run(const json::Object &request) {
  const auto action = request.getString("action");
  const auto source = request.getString("source");
  const auto entry = request.getString("entry").value_or("main");
  const json::Object defaults;
  const json::Array defaultPoints{json::Object{}};
  const auto *requestedPoints = request.getArray("points");
  const auto &points = requestedPoints ? *requestedPoints : defaultPoints;
  const auto *configured = request.getObject("options");
  const auto &options = configured ? *configured : defaults;
  if (request.get("version") && request.getInteger("version") != 1)
    throw std::invalid_argument("Expected browser engine protocol version 1");
  if (!action || (*action != "compile" && *action != "run"))
    throw std::invalid_argument("Choose compile or run");
  if (!source || source->empty() || source->size() > maxSourceBytes)
    throw std::invalid_argument("Supply Pulse MLIR source of at most 2 MiB");
  if (request.get("options") && !configured)
    throw std::invalid_argument("Browser engine options must be an object");
  if ((request.get("points") && !requestedPoints) || points.empty() ||
      points.size() > maxPoints)
    throw std::invalid_argument(
        "Give the browser engine between 1 and 10,000 ordered points");
  if (request.get("backend") && request.getString("backend") != "simulator")
    throw std::invalid_argument(
        "The browser engine supports the CPU simulator");
  const bool evaluate = *action == "run";
  if (!evaluate && points.size() != 1)
    throw std::invalid_argument("Compile takes exactly one sweep point");
  const auto offset = request.get("point_offset")
                          ? request.getInteger("point_offset").value_or(-1)
                          : 0;
  if (offset < 0 || static_cast<uint64_t>(offset) > maxPoints - points.size())
    throw std::invalid_argument(
        "The sweep point offset is outside the browser limit");
  const auto sampling = evaluate ? samplingOptions(request, options)
                                 : Sampling{1, false, std::nullopt};
  const auto *settingsBindings = options.getObject("bindings");
  if (options.get("bindings") && !settingsBindings)
    throw std::invalid_argument("Browser runtime bindings must be an object");
  const auto &bindings = settingsBindings ? *settingsBindings : defaults;
  const bool concrete = options.getBoolean("concrete").value_or(false);
  const Target target(request.getString("target").value_or("Pulse Lab"),
                      options);

  auto read = sized<cqp_read_options>();
  read.version = CQP_LOAD_OPTIONS_VERSION;
  read.entry = text(entry);
  cqp_module handle = nullptr;
  check(cqp_module_read(source->data(), source->size(), &read, &handle));
  Module module(handle, cqp_module_free);
  const bool noPlacement = !concrete && !target.place;
  const bool noPointValues =
      noPlacement && bindings.empty() &&
      std::all_of(points.begin(), points.end(), [](const json::Value &value) {
        const auto *point = value.getAsObject();
        return point && point->empty();
      });
  // A portable @main can already own its lines and still take named values.
  const bool allocated = noPlacement && entry == "main" &&
                         (!noPointValues || hasNamedArguments(module.get())) &&
                         hasPhysicalLines(module.get());
  const bool directSchedule = noPlacement && noPointValues && !allocated;
  if (target.control) {
    if (concrete)
      throw std::invalid_argument(
          "A control composition requires scheduling Pulse MLIR. Use the "
          "original source rather than a concrete artifact.");
    target.control->validateSource(module.get(), target.clock,
                                   !directSchedule && !allocated);
  }
  if (directSchedule)
    schedulePhysical(module.get(), target);
  size_t remainingArtifactBytes = maxArtifactBytes;
  json::Array results;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto index = static_cast<uint64_t>(offset) + i;
    try {
      const auto *point = points[i].getAsObject();
      if (!point)
        throw std::invalid_argument("Each sweep point must be an object");
      if (concrete && (!point->empty() || !bindings.empty()))
        throw std::invalid_argument(
            "A concrete Pulse MLIR program has no parameters to bind");
      Module physical = concrete || directSchedule
                            ? Module(nullptr, cqp_module_free)
                            : specialize(module.get(), entry, *point, bindings,
                                         target, allocated);
      auto pointSampling = sampling;
      if (pointSampling.seed)
        *pointSampling.seed += index;
      results.emplace_back(runPoint(physical ? physical.get() : module.get(),
                                    target, options, *point, evaluate,
                                    pointSampling, remainingArtifactBytes));
    } catch (const std::exception &error) {
      throw std::runtime_error("Point " + std::to_string(index) + ": " +
                               error.what());
    }
  }
  auto &first = *results.front().getAsObject();
  json::Object response{{"ok", true}, {"version", 1}};
  if (evaluate) {
    response["schedule"] = first["schedule"];
    response["artifacts"] = first["artifacts"];
    response["results"] = std::move(results);
  } else {
    for (auto &entry : first)
      response[entry.first] = std::move(entry.second);
  }
  return response;
}

char *serialize(json::Object response) {
  const auto encoded = encodeJSON(std::move(response));
  auto *buffer = static_cast<char *>(std::malloc(encoded.size() + 1));
  if (buffer)
    std::memcpy(buffer, encoded.c_str(), encoded.size() + 1);
  return buffer;
}
} // namespace

extern "C" char *pulse_engine_run_json(const char *request) {
  try {
    if (!request)
      throw std::invalid_argument("Missing browser engine request");
    auto value = json::parse(request);
    if (!value)
      throw std::invalid_argument(llvm::toString(value.takeError()));
    const auto *object = value->getAsObject();
    if (!object)
      throw std::invalid_argument(
          "The browser engine request must be an object");
    return serialize(run(*object));
  } catch (const std::exception &error) {
    return serialize(json::Object{
        {"ok", false}, {"version", 1}, {"error", std::string(error.what())}});
  }
}

extern "C" void pulse_engine_free_json(char *value) { std::free(value); }
