// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/simulate.h"

#include "AbiSize.h"
#include "CpuOperatorEvolution.h"
#include "Handle.h"
#include "SimulationOptions.h"
#include "Status.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <string>
#include <tuple>

using namespace cudaq_pulse;

static_assert(CQP_CPU_PROGRAM_MAX_DIMENSION ==
              simulation::maxScheduledCpuDimension);
static_assert(CQP_CPU_TRAJECTORY_MAX_DIMENSION ==
              simulation::maxScheduledTrajectoryDimension);

struct cqp_cached_cpu_program {
  mlir::DictionaryAttr attributes;
  simulation::OperatorProgram program;
};

namespace {

template <class T>
std::span<const T> input(const T *data, size_t size) {
  return capi::inputSpan(data, size, "CPU simulation input array");
}

template <typename Span>
auto spanInput(const Span &span, const char *name) {
  const auto count = capi::spanCount(span, name);
  return capi::inputSpan(span.data, count, name);
}

mlir::DenseI64ArrayAttr integers(mlir::MLIRContext *context,
                                 std::span<const int64_t> data) {
  return mlir::DenseI64ArrayAttr::get(context, {data.data(), data.size()});
}

mlir::DenseF64ArrayAttr floats(mlir::MLIRContext *context,
                               const cqp_span_f64 &value, const char *name) {
  const auto data = spanInput(value, name);
  if (data.empty())
    return {};
  return mlir::DenseF64ArrayAttr::get(context, {data.data(), data.size()});
}

void applyCollapseOperators(mlir::ModuleOp program,
                            std::span<const cqp_collapse_operator> operators) {
  auto index = [](int64_t value) {
    // Each index must round-trip through the lowering's double encoding.
    constexpr int64_t limit = int64_t{1} << 53;
    if (value < 0 || value >= limit)
      throw InvalidValue("collapse operator index is outside the valid range");
    return static_cast<double>(value);
  };
  llvm::SmallVector<double> encoded;
  for (const auto &op : operators) {
    if (op.size != sizeof(op))
      throw capi::AbiError("unsupported collapse operator input layout");
    if (!op.entry_count)
      throw InvalidValue("a collapse operator requires at least one entry");
    auto entries = input(op.entries, op.entry_count);
    encoded.push_back(index(op.carrier));
    encoded.push_back(index(static_cast<int64_t>(entries.size())));
    for (const auto &entry : entries) {
      if (entry.size != sizeof(entry))
        throw capi::AbiError("unsupported collapse operator entry layout");
      if (!std::isfinite(entry.amplitude))
        throw InvalidValue("collapse operator amplitudes must be finite");
      encoded.push_back(index(entry.row));
      encoded.push_back(index(entry.column));
      encoded.push_back(entry.amplitude);
    }
  }
  program->setAttr("pulse.collapse_operators",
                   mlir::DenseF64ArrayAttr::get(program.getContext(), encoded));
}

mlir::ArrayAttr staticZzTerms(mlir::MLIRContext *context,
                              std::span<const cqp_static_zz> terms) {
  llvm::SmallVector<mlir::Attribute> attributes;
  for (const auto &term : terms) {
    if (term.size != sizeof(term))
      throw capi::AbiError("unsupported static ZZ input layout");
    const auto [a, b] = term.carriers;
    if (a < 0 || b < 0 || a == b)
      throw InvalidValue(
          "a static ZZ term requires two distinct physical carriers");
    const auto levels = spanInput(term.levels, "static ZZ levels");
    if (!levels.empty() &&
        (levels.size() != 2 || levels[0] < 0 || levels[1] < 0))
      throw InvalidValue(
          "a static ZZ term requires one valid level per carrier");
    if (!std::isfinite(term.rate_hz))
      throw InvalidValue("a static ZZ rate must be finite");
    attributes.push_back(pulse::StaticTermAttr::get(
        context, pulse::StaticTermKind::ZZ, term.carriers,
        {levels.data(), levels.size()}, llvm::APFloat(term.rate_hz)));
  }
  return mlir::ArrayAttr::get(context, attributes);
}

void applyExchangeCouplings(mlir::ModuleOp program,
                            std::span<const cqp_exchange_coupling> couplings) {
  llvm::SmallVector<int64_t> pairs;
  llvm::SmallVector<double> strengths;
  for (const auto &coupling : couplings) {
    if (coupling.size != sizeof(coupling))
      throw capi::AbiError("unsupported exchange coupling input layout");
    const auto [a, b] = coupling.carriers;
    if (a < 0 || b < 0 || a == b)
      throw InvalidValue("exchange requires two distinct physical carriers");
    if (!std::isfinite(coupling.strength_hz))
      throw InvalidValue(
          "an exchange coupling requires a finite strength in Hz");
    pairs.append({a, b});
    strengths.push_back(coupling.strength_hz);
  }
  auto *context = program.getContext();
  program->setAttr("pulse.coupling_pairs",
                   mlir::DenseI64ArrayAttr::get(context, pairs));
  program->setAttr("pulse.coupling_strength_hz",
                   mlir::DenseF64ArrayAttr::get(context, strengths));
}

constexpr auto twoPhotonSize =
    offsetof(cqp_cpu_program_options, two_photon_coupling_count) +
    sizeof(cqp_cpu_program_options::two_photon_coupling_count);

std::span<const cqp_two_photon_coupling>
twoPhotonCouplings(const cqp_cpu_program_options &options) {
  if (options.size < twoPhotonSize)
    return {};
  return input(options.two_photon_couplings, options.two_photon_coupling_count);
}

constexpr double radiansPerNs = 2.0 * std::numbers::pi * 1e-9;

/// Append a ladder matrix in the operator attribute's column-major format.
void appendLadder(llvm::SmallVectorImpl<double> &encoded, int64_t levels,
                  int64_t count, bool lowering, bool imaginary = false) {
  const auto offset = encoded.size();
  encoded.resize(offset + 2 * levels * levels, 0.0);
  for (int64_t n = count; n < levels; ++n) {
    const auto row = lowering ? n - count : n;
    const auto column = lowering ? n : n - count;
    const double weight = std::sqrt(count == 1 ? n : n * (n - 1));
    encoded[offset + 2 * (column * levels + row) + imaginary] =
        imaginary && !lowering ? -weight : weight;
  }
}

void applyTwoPhotonCouplings(mlir::ModuleOp program,
                             std::span<const cqp_two_photon_coupling> pairs) {
  const auto system = program->getAttrOfType<pulse::QuantumSystemAttr>(
      pulse::kQuantumSystemAttr);
  if (!system || !system.getLevelCounts() || !system.getQuditFrequencyHz())
    throw InvalidValue(
        "two-photon coupling needs level counts and frequencies");
  const auto levels = system.getLevelCounts().asArrayRef();
  const auto frequencies = system.getQuditFrequencyHz().asArrayRef();
  llvm::SmallVector<double> encoded;
  llvm::SmallVector<int64_t> used;
  auto valid = [&](int64_t carrier) {
    return carrier >= 0 && static_cast<size_t>(carrier) < levels.size() &&
           static_cast<size_t>(carrier) < frequencies.size() &&
           levels[carrier] > 1 &&
           levels[carrier] <= CQP_CPU_PROGRAM_MAX_DIMENSION;
  };
  for (const auto &pair : pairs) {
    if (pair.size != sizeof(pair))
      throw capi::AbiError("unsupported two-photon coupling input layout");
    const auto a = pair.storage;
    const auto b = pair.buffer;
    if (!valid(a) || !valid(b) || a == b ||
        (levels[a] < 3 && !program->hasAttr("qop.eliminated_cat_modes")) ||
        llvm::is_contained(used, a) || llvm::is_contained(used, b))
      throw InvalidValue("a two-photon coupling needs a distinct storage and "
                         "buffer with valid levels");
    used.append({a, b});
    if (!std::isfinite(pair.strength_hz) ||
        !std::isfinite(pair.pump_hz_per_amplitude))
      throw InvalidValue("two-photon coupling strengths must be finite");
    const double rate = radiansPerNs * (frequencies[b] - 2.0 * frequencies[a]);
    const double turning = rate != 0.0;
    const double amplitude =
        (turning ? 2.0 : 1.0) * radiansPerNs * pair.strength_hz;
    auto append = [&](bool conjugate, bool imaginary) {
      encoded.append({static_cast<double>(a), static_cast<double>(b), turning,
                      static_cast<double>(imaginary), rate, amplitude,
                      static_cast<double>(levels[a]),
                      static_cast<double>(levels[b])});
      appendLadder(encoded, levels[a], 2, !conjugate, imaginary);
      appendLadder(encoded, levels[b], 1, conjugate);
    };
    append(false, false);
    append(true, false);
    if (turning) {
      append(false, true);
      append(true, true);
    }
  }
  program->setAttr("pulse.operator_terms",
                   mlir::DenseF64ArrayAttr::get(program.getContext(), encoded));
}

using TuningPoint = cqp_flux_tuning_point;
using TuningPoints = std::span<const TuningPoint>;
using Tunings = std::map<int64_t, TuningPoints>;

struct PairControlTable {
  std::span<const double> amplitudes;
  std::span<const double> exchange;
  const char *label;

  double interpolate(double amplitude) const {
    if (!(amplitude >= amplitudes.front() && amplitude <= amplitudes.back()))
      throw InvalidValue(std::string(label) +
                         " amplitude is outside the calibrated range");
    auto upper = std::ranges::upper_bound(amplitudes, amplitude);
    if (upper == amplitudes.end())
      return exchange.back();
    const auto index = static_cast<size_t>(upper - amplitudes.begin());
    const double fraction = (amplitude - amplitudes[index - 1]) /
                            (amplitudes[index] - amplitudes[index - 1]);
    return std::lerp(exchange[index - 1], exchange[index], fraction);
  }

  simulation::Complex change(simulation::Complex amplitude, double idle) const {
    if (amplitude.imag() == 0.0)
      return interpolate(amplitude.real()) - idle;
    const double magnitude = std::abs(amplitude);
    return (interpolate(magnitude) / magnitude) * amplitude - idle;
  }
};
using PairControlTables =
    std::map<std::pair<int64_t, int64_t>, PairControlTable>;

PairControlTables pairControlTables(mlir::DenseF64ArrayAttr attr,
                                    const char *label) {
  PairControlTables tables;
  if (!attr)
    return tables;
  std::span<const double> data(attr.asArrayRef().data(), attr.size());
  while (!data.empty()) {
    auto index = [&](size_t offset, double maximum) {
      if (data.size() <= offset ||
          !(data[offset] >= 0.0 && data[offset] <= maximum) ||
          data[offset] != std::floor(data[offset]))
        throw InvalidValue(std::string(label) +
                           " calibration has an invalid table header");
      return static_cast<int64_t>(data[offset]);
    };
    const auto a = index(0, 0x1p53);
    const auto b = index(1, 0x1p53);
    const size_t count = index(2, data.size());
    if (count < 2 || count > (data.size() - 3) / 2)
      throw InvalidValue(std::string(label) +
                         " calibration table is incomplete");
    const auto amplitudes = data.subspan(3, count);
    const auto exchange = data.subspan(3 + count, count);
    auto finite = [](double value) { return std::isfinite(value); };
    if (!std::ranges::all_of(amplitudes, finite) ||
        !std::ranges::all_of(exchange, finite) ||
        std::ranges::adjacent_find(amplitudes, std::greater_equal{}) !=
            amplitudes.end() ||
        amplitudes.front() > 0.0 || amplitudes.back() < 0.0)
      throw InvalidValue(
          std::string(label) +
          " calibration needs increasing finite amplitudes including zero");
    if (!tables
             .try_emplace({std::min(a, b), std::max(a, b)}, amplitudes,
                          exchange, label)
             .second)
      throw InvalidValue(std::string(label) +
                         " calibration contains the same pair twice");
    data = data.subspan(3 + 2 * count);
  }
  return tables;
}

using ControlPair = std::pair<int64_t, int64_t>;

class PairControlCallbacks {
public:
  explicit PairControlCallbacks(const cqp_cpu_program_options &options) {
    if (!capi::hasPairControlCallbacks(options))
      return;
    for (const auto &callback : input(options.pair_control_callbacks,
                                      options.pair_control_callback_count)) {
      if (callback.size != sizeof(callback))
        throw capi::AbiError("unsupported pair control callback input layout");
      const auto a = callback.carriers[0];
      const auto b = callback.carriers[1];
      if (a < 0 || b < 0 || a == b || !callback.evaluate)
        throw InvalidValue(
            "a coupling control callback needs a pair and an evaluator");
      if (!callbacks.try_emplace({std::min(a, b), std::max(a, b)}, &callback)
               .second)
        throw InvalidValue(
            "a pair may have only one coupling control callback");
    }
  }

  bool empty() const { return callbacks.empty(); }

  const std::vector<simulation::Complex> *
  changes(ControlPair pair, bool pumped, std::span<const double> samples) {
    const auto control = callbacks.find(pair);
    if (control == callbacks.end())
      return nullptr;
    Key key{pair, pumped, {}};
    auto &bits = std::get<2>(key);
    bits.reserve(samples.size());
    for (double value : samples) {
      if (!std::isfinite(value))
        throw InvalidValue("coupling control callback input must be finite");
      bits.push_back(std::bit_cast<uint64_t>(value));
    }
    if (const auto present = cached.find(key); present != cached.end())
      return &present->second;

    const size_t stride = pumped ? 2 : 1;
    std::vector<cqp_complex_f64> amplitudes;
    amplitudes.reserve(samples.size() / stride);
    for (size_t i = 0; i < samples.size(); i += stride)
      amplitudes.push_back({samples[i], pumped ? samples[i + 1] : 0.0});
    const auto &callback = *control->second;
    const double invalid = std::numeric_limits<double>::quiet_NaN();
    std::vector<cqp_complex_f64> rates(amplitudes.size(), {invalid, invalid});
    cqp_complex_f64 idle{invalid, invalid};
    const cqp_span_complex_f64 input = {sizeof(input), amplitudes.data(),
                                        amplitudes.size()};
    if (callback.evaluate(callback.context, pumped, input, rates.data(),
                          &idle) != CQP_OK)
      throw InvalidValue(
          "coupling control callback failed for physical carriers " +
          std::to_string(pair.first) + " and " + std::to_string(pair.second));
    auto finite = [](cqp_complex_f64 rate) {
      return std::isfinite(rate.real) && std::isfinite(rate.imaginary);
    };
    if (!finite(idle) || !std::ranges::all_of(rates, finite))
      throw InvalidValue("coupling control callback rates must be finite");
    if (!pumped && (idle.imaginary != 0.0 ||
                    std::ranges::any_of(rates, [](cqp_complex_f64 rate) {
                      return rate.imaginary != 0.0;
                    })))
      throw InvalidValue(
          "a baseband coupling control callback must give real rates");
    std::vector<simulation::Complex> changes;
    changes.reserve(rates.size());
    for (const auto rate : rates) {
      const cqp_complex_f64 difference{rate.real - idle.real,
                                       rate.imaginary - idle.imaginary};
      if (!finite(difference))
        throw InvalidValue("coupling control callback changes must be finite");
      changes.emplace_back(difference.real, difference.imaginary);
    }
    return &cached.emplace(std::move(key), std::move(changes)).first->second;
  }

private:
  using Key = std::tuple<ControlPair, bool, std::vector<uint64_t>>;
  std::map<ControlPair, const cqp_pair_control_callback *> callbacks;
  std::map<Key, std::vector<simulation::Complex>> cached;
};

TuningPoint calibrated(TuningPoints points, double amplitude) {
  if (!std::isfinite(amplitude) || amplitude < points.front().amplitude ||
      amplitude > points.back().amplitude)
    throw InvalidValue("flux pulse amplitude is outside its calibrated range");
  auto hi =
      std::ranges::lower_bound(points, amplitude, {}, &TuningPoint::amplitude);
  if (hi->amplitude == amplitude)
    return *hi;
  const auto &lo = *std::prev(hi);
  const double width = hi->amplitude - lo.amplitude;
  // Evaluate the ratio at half scale if opposite-sign endpoints overflow.
  const double fraction = std::isfinite(width)
                              ? (amplitude - lo.amplitude) / width
                              : (0.5 * amplitude - 0.5 * lo.amplitude) /
                                    (0.5 * hi->amplitude - 0.5 * lo.amplitude);
  return {sizeof(TuningPoint), amplitude,
          std::lerp(lo.frequency_hz, hi->frequency_hz, fraction),
          std::lerp(lo.anharmonicity_hz, hi->anharmonicity_hz, fraction)};
}

Tunings fluxTunings(const cqp_cpu_program_options &options) {
  Tunings tunings;
  if (!capi::hasFluxTunings(options))
    return tunings;
  for (const auto &table :
       input(options.flux_tunings, options.flux_tuning_count)) {
    if (table.size != sizeof(table))
      throw capi::AbiError("unsupported flux tuning input layout");
    if (table.carrier < 0)
      throw InvalidValue("a flux tuning needs a valid physical carrier");
    auto points = input(table.points, table.point_count);
    if (points.empty())
      throw InvalidValue("a flux tuning must cover zero amplitude");
    capi::checkFixedLayout(points.front(), "flux tuning point");
    capi::checkFixedLayout(points.back(), "flux tuning point");
    if (points.front().amplitude > 0.0 || points.back().amplitude < 0.0)
      throw InvalidValue("a flux tuning must cover zero amplitude");
    double previous = -std::numeric_limits<double>::infinity();
    for (const auto &point : points) {
      capi::checkFixedLayout(point, "flux tuning point");
      if (!std::isfinite(point.amplitude) || point.amplitude <= previous ||
          !std::isfinite(point.frequency_hz) ||
          !std::isfinite(point.anharmonicity_hz))
        throw InvalidValue(
            "flux tuning samples must be finite with increasing amplitudes");
      previous = point.amplitude;
    }
    if (!tunings.try_emplace(table.carrier, points).second)
      throw InvalidValue("a carrier may have only one flux tuning");
  }
  return tunings;
}

void resolveCouplingDrives(simulation::OperatorProgram &program,
                           const Tunings &tunings,
                           std::span<const cqp_two_photon_coupling> pairs,
                           mlir::DenseF64ArrayAttr catCalibration,
                           mlir::DenseF64ArrayAttr pairCalibration,
                           PairControlCallbacks &callbacks, double clockGHz,
                           bool chooseSteps) {
  // PulseToQOp emits the sampled waveform header followed by the observable,
  // sign, carrier count, carrier IDs, and the original envelope samples.
  constexpr int32_t sampled = 7;
  constexpr int32_t unmapped = sampled | kDerivativeFlag;
  constexpr size_t h = kWaveformHeader;
  double fastest = 0.0;
  bool mapped = false;
  auto &terms = std::get<1>(program);
  const auto catTables = pairControlTables(catCalibration, "cat pump");
  const auto controls = pairControlTables(pairCalibration, "coupling control");
  const bool customControl = pairCalibration || !callbacks.empty();
  std::vector<simulation::Term> extra;
  for (auto &[real, imaginary, kind, parameters, factors] : terms) {
    if (kind != unmapped) {
      if (kind && kind != kSumKind && parameters.size() >= h &&
          (!customControl || kind != 1 || parameters[2] != 0.0))
        fastest = std::max(fastest, std::abs(parameters[9]));
      continue;
    }
    if (parameters.size() >= h + 6 &&
        (parameters[h] == 2.0 || parameters[h] == 3.0) &&
        parameters[h + 2] == 2.0) {
      const auto a = static_cast<int64_t>(parameters[h + 3]);
      const auto b = static_cast<int64_t>(parameters[h + 4]);
      const ControlPair key{std::min(a, b), std::max(a, b)};
      const auto sampleBegin = h + 5;
      const auto *changes = callbacks.changes(
          key, false, std::span<const double>(parameters).subspan(sampleBegin));
      const auto table = controls.find(key);
      if (!changes && table == controls.end())
        throw InvalidValue("no control calibration for this coupling line");
      const double idle = changes ? 0.0 : table->second.interpolate(0.0);
      const double scale =
          (parameters[h] == 2.0 ? radiansPerNs : 2.0 * radiansPerNs) *
          parameters[h + 1];
      for (size_t i = sampleBegin; i < parameters.size(); ++i) {
        const double change =
            changes ? (*changes)[i - sampleBegin].real()
                    : table->second.interpolate(parameters[i]) - idle;
        const double coefficient = scale * change;
        parameters[i - 5] = coefficient;
        fastest = std::max(fastest, std::abs(coefficient));
      }
      fastest = std::max(fastest, std::abs(parameters[9]));
      parameters.resize(parameters.size() - 5);
      kind = sampled;
      mapped = true;
      continue;
    }
    if (parameters.size() >= h + 9 &&
        (parameters[h] == 4.0 || parameters[h] == 5.0) &&
        parameters[h + 2] == 2.0 && (parameters.size() - h - 7) % 2 == 0) {
      const auto a = static_cast<int64_t>(parameters[h + 3]);
      const auto b = static_cast<int64_t>(parameters[h + 4]);
      const auto pair = std::ranges::find_if(pairs, [&](const auto &candidate) {
        return (candidate.storage == a && candidate.buffer == b) ||
               (candidate.storage == b && candidate.buffer == a);
      });
      const double rate = parameters[9];
      const double side = rate < 0.0 ? 1.0 : -1.0;
      const ControlPair key{std::min(a, b), std::max(a, b)};
      const auto sampleBegin = h + 7;
      const auto *changes = callbacks.changes(
          key, true, std::span<const double>(parameters).subspan(sampleBegin));
      const auto control = controls.find(key);
      const auto cat = catTables.find(key);
      const auto *table = control != controls.end() ? &control->second
                          : cat != catTables.end()  ? &cat->second
                                                    : nullptr;
      if (!changes && control == controls.end() &&
          (pair == pairs.end() || (catCalibration && !table)))
        throw InvalidValue(
            "no two-photon pump calibration for this coupling line");
      const double idle = table ? table->interpolate(0.0) : 0.0;
      const double gain =
          rate == 0.0
              ? 0.0
              : (parameters[h] == 5.0 ? radiansPerNs : 2.0 * radiansPerNs) *
                    parameters[h + 1];
      const double scale =
          table || changes ? gain : gain * pair->pump_hz_per_amplitude;
      // Keep the sideband close to resonance. A term at a negative rate
      // uses the conjugate of the complex pump amplitude.
      std::fill(parameters.begin() + 2, parameters.begin() + 7, 0.0);
      parameters[7] += side * parameters[h + 6];
      parameters[9] += side * parameters[h + 5];
      auto quadrature =
          std::vector<double>(parameters.begin(), parameters.begin() + h);
      quadrature[7] += std::numbers::pi / 2.0;
      bool hasQuadrature = false;
      bool nonzero = false;
      size_t at = h;
      for (size_t i = sampleBegin; i < parameters.size(); i += 2) {
        const simulation::Complex input(parameters[i], parameters[i + 1]);
        const auto change = changes ? (*changes)[(i - sampleBegin) / 2]
                            : table ? table->change(input, idle)
                                    : input;
        const double x = scale * change.real();
        const double y = -side * scale * change.imag();
        parameters[at++] = x;
        quadrature.push_back(y);
        hasQuadrature |= y != 0.0;
        nonzero |= x != 0.0 || y != 0.0;
        fastest = std::max(fastest, std::hypot(x, y));
      }
      if (!customControl || nonzero)
        fastest = std::max(fastest, std::abs(parameters[9]));
      parameters.resize(at);
      kind = sampled;
      if (hasQuadrature)
        extra.emplace_back(real, imaginary, kind, std::move(quadrature),
                           factors);
      mapped = true;
      continue;
    }
    if (parameters.size() < h + 4 || parameters[h + 2] != 1.0 ||
        (parameters[h] != 0.0 && parameters[h] != 1.0))
      throw Unsupported(
          "sampled flux tuning requires a single carrier driven at baseband");
    const auto carrier = static_cast<int64_t>(parameters[h + 3]);
    const auto table = tunings.find(carrier);
    if (table == tunings.end())
      throw InvalidValue("no flux tuning for physical carrier " +
                         std::to_string(carrier));
    const auto points = table->second;
    const auto idle = calibrated(points, 0.0);
    const bool frequency = parameters[h] == 0.0;
    const double sign = parameters[h + 1];
    for (size_t i = h + 4; i < parameters.size(); ++i) {
      const auto point = calibrated(points, parameters[i]);
      // A sampled waveform returns half of its coefficient. The
      // anharmonicity operator already includes the compensating factor.
      const double coefficient =
          sign * radiansPerNs *
          (frequency ? 2.0 * (point.frequency_hz - idle.frequency_hz)
                     : point.anharmonicity_hz - idle.anharmonicity_hz);
      parameters[i - 4] = coefficient;
      fastest = std::max(fastest, std::abs(coefficient));
    }
    parameters.resize(parameters.size() - 4);
    kind = sampled;
    mapped = true;
  }
  terms.insert(terms.end(), std::make_move_iterator(extra.begin()),
               std::make_move_iterator(extra.end()));
  if ((mapped || customControl) && chooseSteps) {
    // Resolve the fast phase of a flux shift with steps that subdivide
    // scheduled cycles. Use at most 0.05 radians per step.
    const double minSteps =
        customControl ? std::ceil(1.0 / (0.05 * clockGHz)) : 1.0;
    const double perCycle =
        std::max(minSteps, std::ceil(fastest / (0.05 * clockGHz)));
    const double cycles =
        (std::get<4>(program) - std::get<3>(program)) * clockGHz;
    const double steps = std::max(1.0, std::round(cycles * perCycle));
    if (!(steps <= 20'000'000.0))
      throw InvalidValue(
          "coupling drive requires more than 20000000 CPU steps");
    std::get<5>(program) = static_cast<int64_t>(steps);
  }
}

} // namespace

void cudaq_pulse::capi::applySimulationOptions(
    mlir::ModuleOp program, const cqp_cpu_program_options &opts) {
  auto *context = program.getContext();
  if (const auto modes = spanInput(opts.modes, "simulation modes");
      !modes.empty())
    program->setAttr("pulse.modes", integers(context, modes));
  // A window may end at the first measurement, before it has an outcome.
  if (opts.path_count || opts.window) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (const auto &entry : input(opts.path, opts.path_count))
      entries.push_back(
          integers(context, spanInput(entry, "simulation path entry")));
    program->setAttr("pulse.path", mlir::ArrayAttr::get(context, entries));
  }
  if (opts.window) {
    const auto &window = *opts.window;
    capi::checkFixedLayout(window, "simulation window");
    const auto start = window.start_ns;
    const auto end = window.end_ns;
    if (!std::isfinite(start) || !std::isfinite(end) || end < start)
      throw InvalidValue("simulation has an invalid window");
    auto f64 = mlir::Float64Type::get(context);
    program->setAttr("qop.t_start", mlir::FloatAttr::get(f64, start));
    program->setAttr("qop.t_end", mlir::FloatAttr::get(f64, end));
  }
  if (opts.step_count) {
    if (opts.step_count > std::numeric_limits<int64_t>::max())
      throw InvalidValue("simulation step count exceeds the scheduler's range");
    program->setAttr(
        "qop.step_count",
        mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64),
                               static_cast<int64_t>(opts.step_count)));
  }
  constexpr auto thermalSize =
      offsetof(cqp_cpu_program_options, collapse_operators);
  if (opts.size >= thermalSize) {
    auto populations =
        spanInput(opts.thermal_populations, "simulation thermal populations");
    for (double population : populations)
      if (!(population >= 0.0 && population <= 1.0))
        throw InvalidValue("simulation thermal populations must be in [0, 1]");
    if (!populations.empty())
      program->setAttr("pulse.thermal_populations",
                       mlir::DenseF64ArrayAttr::get(
                           context, {populations.data(), populations.size()}));
  }
  constexpr auto collapseSize =
      offsetof(cqp_cpu_program_options, collapse_operator_count) +
      sizeof(opts.collapse_operator_count);
  if (opts.size >= collapseSize && opts.collapse_operator_count)
    applyCollapseOperators(
        program, input(opts.collapse_operators, opts.collapse_operator_count));
  constexpr auto staticZzSize =
      offsetof(cqp_cpu_program_options, static_zz_count) +
      sizeof(opts.static_zz_count);
  const bool hasStaticZz = opts.size >= staticZzSize && opts.static_zz_count;
  constexpr auto exchangeSize =
      offsetof(cqp_cpu_program_options, exchange_coupling_count) +
      sizeof(opts.exchange_coupling_count);
  if (opts.size >= exchangeSize && opts.exchange_coupling_count)
    applyExchangeCouplings(
        program, input(opts.exchange_couplings, opts.exchange_coupling_count));
  constexpr auto frequencySize =
      offsetof(cqp_cpu_program_options, qudit_frequency_hz) +
      sizeof(opts.qudit_frequency_hz);
  auto frameFrequencies = opts.size >= frequencySize
                              ? floats(context, opts.qudit_frequency_hz,
                                       "simulation frame frequencies")
                              : mlir::DenseF64ArrayAttr{};
  if (frameFrequencies)
    for (double frequency : frameFrequencies.asArrayRef())
      if (!std::isfinite(frequency))
        throw InvalidValue("simulation frame frequencies must be finite");
  const auto levels = spanInput(opts.level_counts, "simulation level counts");
  const auto anharmonicity =
      floats(context, opts.anharmonicity_hz, "simulation anharmonicities");
  const auto t1 = floats(context, opts.t1_ns, "simulation T1 times");
  const auto t2 = floats(context, opts.t2_ns, "simulation T2 times");
  const auto driveScale =
      floats(context, opts.drive_scale_rad_per_ns, "simulation drive scales");
  if (!levels.empty() || anharmonicity || t1 || t2 || driveScale ||
      hasStaticZz || frameFrequencies) {
    auto system = program->getAttrOfType<pulse::QuantumSystemAttr>(
        pulse::kQuantumSystemAttr);
    if (!system)
      system = pulse::quantumSystemAt(context, {});
    program->setAttr(
        pulse::kQuantumSystemAttr,
        pulse::QuantumSystemAttr::get(
            context,
            frameFrequencies ? frameFrequencies : system.getQuditFrequencyHz(),
            levels.empty() ? system.getLevelCounts()
                           : integers(context, levels),
            anharmonicity ? anharmonicity : system.getAnharmonicityHz(),
            t1 ? t1 : system.getT1Ns(), t2 ? t2 : system.getT2Ns(),
            driveScale ? driveScale : system.getDriveScaleRadPerNs(),
            hasStaticZz ? staticZzTerms(context, input(opts.static_zz,
                                                       opts.static_zz_count))
                        : system.getStaticTerms()));
  }
  if (const auto pairs = twoPhotonCouplings(opts); !pairs.empty())
    applyTwoPhotonCouplings(program, pairs);
}

static std::shared_ptr<const cqp_cached_cpu_program>
prepareCpuProgram(cqp_module module, const cqp_cpu_program_options *options) {
  const auto tunings = fluxTunings(*options);
  const auto pairs = twoPhotonCouplings(*options);
  PairControlCallbacks callbacks(*options);
  // Measurement branches have varying paths. Flux data also affects the
  // program after the attributes have been lowered.
  const bool cacheable = !options->path_count && tunings.empty() &&
                         pairs.empty() && callbacks.empty();
  std::unique_lock guard(module->mutex);
  auto lowered =
      mlir::OwningOpRef<mlir::ModuleOp>(module->decoded.module->clone());
  capi::applySimulationOptions(*lowered, *options);
  auto pairCalibration = (*lowered)->getAttrOfType<mlir::DenseF64ArrayAttr>(
      "qop.coupling_control_tables");
  if (pairCalibration && pairCalibration.asArrayRef().empty())
    pairCalibration = {};
  constexpr auto boundedClassicalSize =
      offsetof(cqp_cpu_program_options, bounded_classical_window) +
      sizeof(options->bounded_classical_window);
  if (options->size >= boundedClassicalSize &&
      options->bounded_classical_window) {
    if (!options->window)
      throw InvalidValue("a bounded classical interval needs a window");
    (*lowered)->setAttr("pulse.bounded_classical_window",
                        mlir::UnitAttr::get(lowered->getContext()));
  }
  if (!tunings.empty() || !pairs.empty() || pairCalibration ||
      !callbacks.empty())
    (*lowered)->setAttr("pulse.simulate_coupling_lines",
                        mlir::BoolAttr::get(lowered->getContext(), true));
  const auto attributes = (*lowered)->getAttrDictionary();
  const auto *cache = module->cache.get();
  if (cacheable && cache && cache->cpuProgram &&
      cache->cpuProgram->attributes == attributes)
    return cache->cpuProgram;
  auto program = simulation::programAt(
      simulation::lowerOperatorProgram(*lowered, true), {});
  const double clockGHz = pulse::clockGHz(*lowered);
  if (!callbacks.empty())
    guard.unlock();
  if (!tunings.empty() || !pairs.empty() || pairCalibration ||
      !callbacks.empty())
    resolveCouplingDrives(
        program, tunings, pairs,
        attributes.getAs<mlir::DenseF64ArrayAttr>("qop.cat_coupling_tables"),
        pairCalibration, callbacks, clockGHz,
        !options->step_count && !attributes.get("qop.eliminated_cat_modes"));
  auto result = std::make_shared<const cqp_cached_cpu_program>(
      attributes, std::move(program));
  if (cacheable)
    module->ensureCache().cpuProgram = result;
  return result;
}

cqp_status cqp_module_simulate_cpu(cqp_module module,
                                   const cqp_cpu_program_options *inputOptions,
                                   cqp_complex_f64 *result, size_t result_count,
                                   size_t *dimension) {
  return capi::protect([&] {
    if (!module || !inputOptions || !result || !dimension)
      throw InvalidValue("CPU simulation needs its module, options and result");
    const auto options = capi::readSimulationOptions(
        inputOptions, "unsupported CPU program simulation input layout");
    const auto cells =
        capi::spanCount(options.initial_density, "initial density");
    if (cells > CQP_CPU_PROGRAM_MAX_DIMENSION * CQP_CPU_PROGRAM_MAX_DIMENSION)
      throw InvalidValue("CPU simulation initial density is too large");
    simulation::DenseMatrix initial;
    for (const auto &[real, imaginary] :
         input(options.initial_density.data, cells))
      initial.emplace_back(real, imaginary);

    const auto prepared = prepareCpuProgram(module, &options);
    const auto &program = prepared->program;
    std::vector<simulation::CatEliminationPair> catPairs;
    if (const auto pairs = prepared->attributes.getAs<mlir::DenseI64ArrayAttr>(
            "qop.eliminated_cat_modes")) {
      const auto modes = pairs.asArrayRef();
      if (modes.size() % 2)
        throw InvalidValue(
            "cat elimination needs paired storage and buffer modes");
      for (size_t index = 0; index < modes.size(); index += 2)
        catPairs.emplace_back(modes[index], modes[index + 1]);
    }
    const size_t n =
        catPairs.empty()
            ? simulation::cpuDimension(program)
            : simulation::cpuEliminatedCatDimension(program, catPairs);
    if (result_count < n * n)
      throw InvalidValue("CPU simulation result span is too small");
    capi::inputSpan(result, n * n, "CPU simulation result");
    simulation::CpuAccuracy accuracy;
    if (n > simulation::CpuPropagator::maxDimension)
      if (const auto cycle = prepared->attributes.getAs<mlir::FloatAttr>(
              "qop.cpu_adaptive_cycle_ns")) {
        accuracy.cycleNs = cycle.getValueAsDouble();
        accuracy.adaptiveLarge =
            std::isfinite(accuracy.cycleNs) && accuracy.cycleNs > 0.0;
      }
    if (const auto tolerance = prepared->attributes.getAs<mlir::FloatAttr>(
            "qop.cpu_tolerance_per_ns")) {
      const auto maximum = prepared->attributes.getAs<mlir::FloatAttr>(
          "qop.cpu_maximum_step_ns");
      const auto cycle =
          prepared->attributes.getAs<mlir::FloatAttr>("qop.cpu_cycle_ns");
      if (maximum && cycle)
        accuracy = {tolerance.getValueAsDouble(), maximum.getValueAsDouble(),
                    cycle.getValueAsDouble()};
    }
    const auto state = [&] {
      if (catPairs.empty())
        return simulation::evolveCpu(program, initial, accuracy);
      const auto cycle = prepared->attributes.getAs<mlir::FloatAttr>(
          "qop.eliminated_cat_cycle_ns");
      if (!cycle || !std::isfinite(cycle.getValueAsDouble()) ||
          !(cycle.getValueAsDouble() > 0.0))
        throw InvalidValue("cat elimination needs a positive clock cycle");
      return simulation::evolveCpuEliminatedCat(program, initial, catPairs,
                                                cycle.getValueAsDouble(),
                                                options.step_count != 0);
    }();
    for (size_t i = 0; i < state.size(); ++i)
      result[i] = {state[i].real(), state[i].imag()};
    *dimension = n;
  });
}

static std::shared_ptr<const cqp_cached_cpu_program>
prepareTrajectoryProgram(cqp_module module,
                         const cqp_cpu_program_options *inputOptions) {
  if (!module || !inputOptions)
    throw InvalidValue("CPU trajectory needs its module and options");
  const auto options = capi::readSimulationOptions(
      inputOptions, "unsupported CPU program simulation input layout");
  if (capi::spanCount(options.initial_density, "initial density") ||
      options.path_count)
    throw InvalidValue(
        "CPU trajectory takes a ket and a measurement-free path");
  const auto prepared = prepareCpuProgram(module, &options);
  if (prepared->attributes.get("qop.eliminated_cat_modes"))
    throw Unsupported("CPU trajectories require modeled cat buffers");
  return prepared;
}

static simulation::DenseMatrix
trajectoryKet(const simulation::OperatorProgram &program,
              std::span<const cqp_complex_f64> state) {
  if (state.size() != simulation::cpuTrajectoryDimension(program))
    throw InvalidValue("the trajectory state does not match the register");
  simulation::DenseMatrix ket;
  ket.reserve(state.size());
  for (const auto &[real, imaginary] : state)
    ket.emplace_back(real, imaginary);
  return ket;
}

cqp_status
cqp_module_evolve_cpu_trajectory(cqp_module module,
                                 const cqp_cpu_program_options *options,
                                 cqp_complex_f64 *state, size_t state_count,
                                 double *threshold, uint64_t *random_state) {
  return capi::protect([&] {
    if (!state || !threshold || !random_state)
      throw InvalidValue("CPU trajectory needs its state and random inputs");
    const auto prepared = prepareTrajectoryProgram(module, options);
    const auto initial =
        trajectoryKet(prepared->program, input(state, state_count));
    double next = *threshold;
    auto random = *random_state;
    const auto result = simulation::evolveCpuTrajectory(prepared->program,
                                                        initial, next, random);
    for (size_t index = 0; index < result.size(); ++index)
      state[index] = {result[index].real(), result[index].imag()};
    *threshold = next;
    *random_state = random;
  });
}

static cqp_cpu_jump_kind
trajectoryJumpKind(const std::vector<simulation::Factor> &factors) {
  if (factors.size() != 1)
    return CQP_CPU_JUMP_OTHER;
  const auto &[mode, levels, entries] = factors.front();
  bool hasUpper = false, hasLower = false, hasDiagonal = false;
  for (int64_t column = 0; column < levels; ++column)
    for (int64_t row = 0; row < levels; ++row) {
      const auto offset = 2 * (column * levels + row);
      if (entries[offset] == 0.0 && entries[offset + 1] == 0.0)
        continue;
      hasUpper |= row < column;
      hasLower |= row > column;
      hasDiagonal |= row == column;
    }
  if (!hasLower && !hasDiagonal)
    return CQP_CPU_JUMP_DECAY;
  if (!hasUpper && !hasDiagonal)
    return CQP_CPU_JUMP_EXCITATION;
  if (!hasUpper && !hasLower)
    return CQP_CPU_JUMP_DEPHASING;
  return CQP_CPU_JUMP_OTHER;
}

cqp_status cqp_module_cpu_trajectory_first_jumps(
    cqp_module module, const cqp_cpu_program_options *options,
    cqp_span_complex_f64 state, cqp_cpu_first_jumps *result) {
  return capi::protect([&] {
    if (!result)
      throw InvalidValue("CPU trajectory needs a first-jump output");
    if (result->size < CQP_ABI_SIZE_THROUGH(cqp_cpu_first_jumps, count))
      throw capi::AbiError(
          "unsupported CPU trajectory first-jump output layout");
    const auto ket = spanInput(state, "trajectory state");
    const auto prepared = prepareTrajectoryProgram(module, options);
    const auto initial = trajectoryKet(prepared->program, ket);
    const auto norm = std::accumulate(
        initial.begin(), initial.end(), 0.0,
        [](double total, auto value) { return total + std::norm(value); });
    if (!(std::isfinite(norm) && std::abs(norm - 1.0) <= 2e-9))
      throw InvalidValue("CPU first-jump probabilities need a unit ket");
    const auto probabilities =
        simulation::cpuTrajectoryFirstJumps(prepared->program, initial);
    const size_t bytes = probabilities.size() * sizeof(cqp_cpu_first_jump);
    auto owner = bytes ? std::make_unique<char[]>(bytes) : nullptr;
    const auto channels = reinterpret_cast<cqp_cpu_first_jump *>(owner.get());
    const auto &collapse = std::get<2>(prepared->program);
    for (size_t index = 0; index < probabilities.size(); ++index) {
      const auto &factors = std::get<4>(collapse[index]);
      const int64_t mode =
          factors.size() == 1 ? std::get<0>(factors.front()) : -1;
      std::construct_at(channels + index,
                        cqp_cpu_first_jump{probabilities[index], mode,
                                           trajectoryJumpKind(factors)});
    }
    result->storage = {owner.release(), bytes};
    result->channels = channels;
    result->count = probabilities.size();
  });
}
