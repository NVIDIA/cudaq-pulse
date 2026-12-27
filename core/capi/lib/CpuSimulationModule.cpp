// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/simulate.h"

#include "CpuOperatorEvolution.h"
#include "Handle.h"
#include "SimulationOptions.h"
#include "Status.h"
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <numbers>
#include <span>

using namespace cudaq_pulse;

static_assert(CQP_CPU_PROGRAM_MAX_DIMENSION ==
              simulation::maxScheduledCpuDimension);

struct cqp_cached_cpu_program {
  mlir::DictionaryAttr attributes;
  simulation::OperatorProgram program;
};

namespace {

template <class T>
std::span<const T> input(const T *data, size_t size) {
  if (!size)
    return {};
  if (!data || size > std::numeric_limits<ptrdiff_t>::max() / sizeof(T))
    throw InvalidValue("CPU simulation has an invalid input array");
  return {data, size};
}

mlir::DenseI64ArrayAttr integers(mlir::MLIRContext *context,
                                 cqp_span_i64 value) {
  const auto data = input(value.data, value.size);
  return mlir::DenseI64ArrayAttr::get(context, {data.data(), data.size()});
}

mlir::DenseF64ArrayAttr floats(mlir::MLIRContext *context, cqp_span_f64 value,
                               mlir::DenseF64ArrayAttr fallback) {
  if (!value.size)
    return fallback;
  const auto data = input(value.data, value.size);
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
    const auto levels = input(term.levels.data, term.levels.size);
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
    if (!valid(a) || !valid(b) || a == b || levels[a] < 3 ||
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
  return {amplitude, std::lerp(lo.frequency_hz, hi->frequency_hz, fraction),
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
    if (points.empty() || points.front().amplitude > 0.0 ||
        points.back().amplitude < 0.0)
      throw InvalidValue("a flux tuning must cover zero amplitude");
    double previous = -std::numeric_limits<double>::infinity();
    for (const auto &point : points) {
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
                           double clockGHz, bool chooseSteps) {
  // PulseToQOp emits the sampled waveform header followed by the observable,
  // sign, carrier count, carrier IDs, and the original envelope samples.
  constexpr int32_t sampled = 7;
  constexpr int32_t unmapped = sampled | kDerivativeFlag;
  constexpr size_t h = kWaveformHeader;
  double fastest = 0.0;
  bool mapped = false;
  auto &terms = std::get<1>(program);
  std::vector<simulation::Term> extra;
  for (auto &[real, imaginary, kind, parameters, factors] : terms) {
    if (kind != unmapped) {
      if (kind && kind != kSumKind && parameters.size() >= h)
        fastest = std::max(fastest, std::abs(parameters[9]));
      continue;
    }
    if (parameters.size() >= h + 9 && parameters[h] == 4.0 &&
        parameters[h + 2] == 2.0 && (parameters.size() - h - 7) % 2 == 0) {
      const auto a = static_cast<int64_t>(parameters[h + 3]);
      const auto b = static_cast<int64_t>(parameters[h + 4]);
      const auto pair = std::ranges::find_if(pairs, [&](const auto &candidate) {
        return (candidate.storage == a && candidate.buffer == b) ||
               (candidate.storage == b && candidate.buffer == a);
      });
      if (pair == pairs.end())
        throw InvalidValue(
            "no two-photon pump calibration for this coupling line");
      const double rate = parameters[9];
      const double side = rate < 0.0 ? 1.0 : -1.0;
      const double gain = rate == 0.0 ? 0.0
                                      : 2.0 * radiansPerNs * parameters[h + 1] *
                                            pair->pump_hz_per_amplitude;
      // Keep the sideband close to resonance. A term at a negative rate
      // uses the conjugate of the complex pump amplitude.
      std::fill(parameters.begin() + 2, parameters.begin() + 7, 0.0);
      parameters[7] += side * parameters[h + 6];
      parameters[9] += side * parameters[h + 5];
      fastest = std::max(fastest, std::abs(parameters[9]));
      auto quadrature =
          std::vector<double>(parameters.begin(), parameters.begin() + h);
      quadrature[7] += std::numbers::pi / 2.0;
      bool hasQuadrature = false;
      size_t at = h;
      for (size_t i = h + 7; i < parameters.size(); i += 2) {
        const double x = gain * parameters[i];
        const double y = -side * gain * parameters[i + 1];
        parameters[at++] = x;
        quadrature.push_back(y);
        hasQuadrature |= y != 0.0;
        fastest = std::max(fastest, std::hypot(x, y));
      }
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
  if (mapped && chooseSteps) {
    // Resolve the fast phase of a flux shift with steps that subdivide
    // scheduled cycles. Use at most 0.05 radians per step.
    const double perCycle =
        std::max(1.0, std::ceil(fastest / (0.05 * clockGHz)));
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
  if (opts.modes.size)
    program->setAttr("pulse.modes", integers(context, opts.modes));
  // A window may end at the first measurement, before it has an outcome.
  if (opts.path_count || opts.window) {
    llvm::SmallVector<mlir::Attribute> entries;
    for (auto entry : input(opts.path, opts.path_count))
      entries.push_back(integers(context, entry));
    program->setAttr("pulse.path", mlir::ArrayAttr::get(context, entries));
  }
  if (opts.window) {
    const auto [start, end] = *opts.window;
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
  if (opts.size >= thermalSize && opts.thermal_populations.size) {
    auto populations =
        input(opts.thermal_populations.data, opts.thermal_populations.size);
    for (double population : populations)
      if (!(population >= 0.0 && population <= 1.0))
        throw InvalidValue("simulation thermal populations must be in [0, 1]");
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
                              ? floats(context, opts.qudit_frequency_hz, {})
                              : mlir::DenseF64ArrayAttr{};
  if (frameFrequencies)
    for (double frequency : frameFrequencies.asArrayRef())
      if (!std::isfinite(frequency))
        throw InvalidValue("simulation frame frequencies must be finite");
  if (opts.level_counts.size || opts.anharmonicity_hz.size || opts.t1_ns.size ||
      opts.t2_ns.size || opts.drive_scale_rad_per_ns.size || hasStaticZz ||
      frameFrequencies) {
    auto system = program->getAttrOfType<pulse::QuantumSystemAttr>(
        pulse::kQuantumSystemAttr);
    if (!system)
      system = pulse::quantumSystemAt(context, {});
    program->setAttr(
        pulse::kQuantumSystemAttr,
        pulse::QuantumSystemAttr::get(
            context,
            frameFrequencies ? frameFrequencies : system.getQuditFrequencyHz(),
            opts.level_counts.size ? integers(context, opts.level_counts)
                                   : system.getLevelCounts(),
            floats(context, opts.anharmonicity_hz, system.getAnharmonicityHz()),
            floats(context, opts.t1_ns, system.getT1Ns()),
            floats(context, opts.t2_ns, system.getT2Ns()),
            floats(context, opts.drive_scale_rad_per_ns,
                   system.getDriveScaleRadPerNs()),
            hasStaticZz ? staticZzTerms(context, input(opts.static_zz,
                                                       opts.static_zz_count))
                        : system.getStaticTerms()));
  }
  if (const auto pairs = twoPhotonCouplings(opts); !pairs.empty())
    applyTwoPhotonCouplings(program, pairs);
}

cqp_status cqp_module_simulate_cpu(cqp_module module,
                                   const cqp_cpu_program_options *options,
                                   cqp_complex_f64 *result, size_t result_count,
                                   size_t *dimension) {
  return capi::protect([&] {
    if (!module || !options || !result || !dimension)
      throw InvalidValue("CPU simulation needs its module, options and result");
    if (options->size < capi::simulationOptionsRequiredSize ||
        options->version != CQP_CPU_SIMULATION_VERSION)
      throw capi::AbiError("unsupported CPU program simulation input layout");
    if (options->initial_density.size >
        CQP_CPU_PROGRAM_MAX_DIMENSION * CQP_CPU_PROGRAM_MAX_DIMENSION)
      throw InvalidValue("CPU simulation initial density is too large");
    simulation::DenseMatrix initial;
    for (const auto &[real, imaginary] :
         input(options->initial_density.data, options->initial_density.size))
      initial.emplace_back(real, imaginary);

    const auto tunings = fluxTunings(*options);
    const auto pairs = twoPhotonCouplings(*options);
    // Measurement branches have varying paths. Flux data also affects the
    // program after the attributes have been lowered.
    const bool cacheable =
        !options->path_count && tunings.empty() && pairs.empty();
    const auto prepared = [&] {
      std::lock_guard guard(module->mutex);
      auto lowered =
          mlir::OwningOpRef<mlir::ModuleOp>(module->decoded.module->clone());
      capi::applySimulationOptions(*lowered, *options);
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
      if (!tunings.empty() || !pairs.empty())
        (*lowered)->setAttr("pulse.simulate_coupling_lines",
                            mlir::BoolAttr::get(lowered->getContext(), true));
      const auto attributes = (*lowered)->getAttrDictionary();
      const auto *cache = module->cache.get();
      if (cacheable && cache && cache->cpuProgram &&
          cache->cpuProgram->attributes == attributes)
        return cache->cpuProgram;
      auto program = simulation::programAt(
          simulation::lowerOperatorProgram(*lowered, true), {});
      if (!tunings.empty() || !pairs.empty())
        resolveCouplingDrives(program, tunings, pairs,
                              pulse::clockGHz(*lowered), !options->step_count);
      auto result = std::make_shared<const cqp_cached_cpu_program>(
          attributes, std::move(program));
      if (cacheable)
        module->ensureCache().cpuProgram = result;
      return result;
    }();
    const auto &program = prepared->program;
    const size_t n = simulation::cpuDimension(program);
    if (result_count < n * n)
      throw InvalidValue("CPU simulation result span is too small");
    const auto state = simulation::evolveCpu(program, initial);
    for (size_t i = 0; i < state.size(); ++i)
      result[i] = {state[i].real(), state[i].imag()};
    *dimension = n;
  });
}
