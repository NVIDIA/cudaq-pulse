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

void resolveFluxTunings(simulation::OperatorProgram &program,
                        const Tunings &tunings, double clockGHz,
                        bool chooseSteps) {
  // PulseToQOp emits the sampled waveform header followed by the observable,
  // sign, carrier count, carrier IDs, and the original envelope samples.
  constexpr int32_t sampled = 7;
  constexpr int32_t unmapped = sampled | kDerivativeFlag;
  constexpr size_t h = kWaveformHeader;
  constexpr double radians = 2.0 * std::numbers::pi * 1e-9;
  double fastest = 0.0;
  bool mapped = false;
  for (auto &[real, imaginary, kind, parameters, factors] :
       std::get<1>(program)) {
    if (kind != unmapped) {
      if (kind && kind != kSumKind && parameters.size() >= h)
        fastest = std::max(fastest, std::abs(parameters[9]));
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
          sign * radians *
          (frequency ? 2.0 * (point.frequency_hz - idle.frequency_hz)
                     : point.anharmonicity_hz - idle.anharmonicity_hz);
      parameters[i - 4] = coefficient;
      fastest = std::max(fastest, std::abs(coefficient));
    }
    parameters.resize(parameters.size() - 4);
    kind = sampled;
    mapped = true;
  }
  if (mapped && chooseSteps) {
    // Resolve the fast phase of a flux shift with steps that subdivide
    // scheduled cycles. Use at most 0.05 radians per step.
    const double perCycle =
        std::max(1.0, std::ceil(fastest / (0.05 * clockGHz)));
    const double cycles =
        (std::get<4>(program) - std::get<3>(program)) * clockGHz;
    const double steps = std::max(1.0, std::round(cycles * perCycle));
    if (!(steps <= 20'000'000.0))
      throw InvalidValue("flux tuning requires more than 20000000 CPU steps");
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
    const auto program = [&] {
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
      if (!tunings.empty())
        (*lowered)->setAttr("pulse.simulate_coupling_lines",
                            mlir::BoolAttr::get(lowered->getContext(), true));
      auto program = simulation::programAt(
          simulation::lowerOperatorProgram(*lowered, true), {});
      if (!tunings.empty())
        resolveFluxTunings(program, tunings, pulse::clockGHz(*lowered),
                           !options->step_count);
      return program;
    }();
    const size_t n = simulation::cpuDimension(program);
    if (result_count < n * n)
      throw InvalidValue("CPU simulation result span is too small");
    const auto state = simulation::evolveCpu(program, initial);
    for (size_t i = 0; i < state.size(); ++i)
      result[i] = {state[i].real(), state[i].imag()};
    *dimension = n;
  });
}
