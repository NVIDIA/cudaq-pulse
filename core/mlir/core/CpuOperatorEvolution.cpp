// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include "CpuOperatorEvolution.h"
#include "Errors.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <utility>

using namespace cudaq_pulse;
using namespace cudaq_pulse::simulation;

namespace {
using Size = std::size_t;
using Range = std::pair<Size, Size>;
constexpr Size stepsPerChunk = 512;

Size registerDimension(std::span<const int64_t> extents) {
  Size dimension = 1;
  for (int64_t extent : extents) {
    if (extent <= 0 ||
        static_cast<uint64_t>(extent) > CpuPropagator::maxDimension / dimension)
      throw Unsupported("CPU simulation requires at most four register levels");
    dimension *= static_cast<Size>(extent);
  }
  return dimension;
}

DenseMatrix identity(Size n) {
  DenseMatrix matrix(n * n);
  for (Size i = 0; i < n; ++i)
    matrix[i * (n + 1)] = 1.0;
  return matrix;
}

DenseMatrix product(Size n, const DenseMatrix &a, const DenseMatrix &b) {
  DenseMatrix matrix(n * n);
  for (Size row = 0; row < n; ++row)
    for (Size i = 0; i < n; ++i)
      for (Size column = 0; column < n; ++column)
        matrix[row * n + column] += a[row * n + i] * b[i * n + column];
  return matrix;
}

DenseMatrix wholeOperator(Size dimension, std::span<const int64_t> extents,
                          const std::vector<Factor> &factors) {
  std::vector<DenseMatrix> onMode;
  onMode.reserve(extents.size());
  for (int64_t dimension : extents)
    onMode.push_back(identity(static_cast<Size>(dimension)));
  for (const auto &[mode, dimension, entries] : factors) {
    if (mode < 0 || static_cast<Size>(mode) >= extents.size() ||
        dimension != extents[mode] ||
        entries.size() != static_cast<Size>(dimension * dimension * 2))
      throw InvalidValue("CPU simulation operator does not match its mode");
    const Size n = static_cast<Size>(dimension);
    DenseMatrix matrix(n * n);
    for (Size i = 0; i < n; ++i)
      for (Size j = 0; j < n; ++j) {
        const Size columnMajor = 2 * (j * n + i);
        matrix[i * n + j] = {entries[columnMajor], entries[columnMajor + 1]};
      }
    onMode[mode] = product(n, matrix, onMode[mode]);
  }
  DenseMatrix full(dimension * dimension, {1.0, 0.0});
  Size stride = dimension;
  // QOp stores mode zero in the lowest-order part of the basis index.
  for (Size mode = extents.size(); mode-- > 0;) {
    const Size n = static_cast<Size>(extents[mode]);
    stride /= n;
    for (Size i = 0; i < dimension; ++i)
      for (Size j = 0; j < dimension; ++j)
        full[i * dimension + j] *=
            onMode[mode][(i / stride % n) * n + j / stride % n];
  }
  return full;
}

void scale(DenseMatrix &matrix, Complex coefficient) {
  for (Complex &entry : matrix)
    entry *= coefficient;
}

struct DriveCallback {
  int32_t kind;
  const std::vector<double> *parameters;
  Range steps;
  Size drive;
};

Range stepRange(int32_t kind, std::span<const double> parameters, double start,
                double step, Size steps) {
  if (kind == kSumKind)
    throw Unsupported("CPU simulation cannot evaluate combined QOp callbacks");
  if (parameters.size() < kWaveformHeader)
    throw InvalidValue("CPU simulation waveform header is incomplete");
  const double first = parameters[0];
  double last = first + std::max(parameters[1], 0.0);
  if (kind & kTrainFlag) {
    if (parameters.size() <= kWaveformHeader)
      throw InvalidValue("CPU simulation waveform train is missing its levels");
    const auto count = parameters[kWaveformHeader];
    const Size available = (parameters.size() - kWaveformHeader - 1) / 3;
    if (!(count >= 0 && count <= static_cast<double>(available)) ||
        count != std::floor(count))
      throw InvalidValue(
          "CPU simulation waveform train has an invalid level count");
    for (Size level = 0; level < static_cast<Size>(count); ++level) {
      const Size at = kWaveformHeader + 1 + 3 * level;
      const double period = parameters[at];
      const double repeats = parameters[at + 1];
      if (period > 0 && repeats >= 1)
        last += (repeats - 1) * period;
    }
  }
  const double count = static_cast<double>(steps);
  const double lo = std::clamp((first - start) / step - 1.0, 0.0, count);
  const double hi = std::clamp((last - start) / step + 1.0, 0.0, count);
  return {static_cast<Size>(std::floor(lo)), static_cast<Size>(std::ceil(hi))};
}

std::array<double, 3> stepTimes(double start, double step, Size index) {
  const double left = start + static_cast<double>(index) * step;
  const double right = left + step;
  // Waveforms are right-continuous. The last RK4 point stays on this step.
  const double margin =
      std::max(step * 1e-9, 8 * std::numeric_limits<double>::epsilon() *
                                std::max(1.0, std::abs(right)));
  return {left, left + step * 0.5, std::max(left, right - margin)};
}

using Samples = std::array<std::vector<double>, 3>;

Samples sampleStep(std::span<const DriveCallback> callbacks, Size drives,
                   double start, double step, Size index) {
  Samples result;
  for (auto &values : result)
    values.resize(drives);
  const auto times = stepTimes(start, step, index);
  for (const auto &callback : callbacks) {
    if (index < callback.steps.first || index >= callback.steps.second)
      continue;
    const auto &parameters = *callback.parameters;
    for (Size sample = 0; sample < times.size(); ++sample) {
      double value = 0.0;
      if (evaluateCallback(callback.kind, parameters.data(), parameters.size(),
                           times[sample], value))
        throw InvalidValue("CPU simulation could not evaluate a waveform");
      result[sample][callback.drive] += value;
    }
  }
  return result;
}

bool constant(const Samples &samples) {
  return samples[0] == samples[1] && samples[1] == samples[2];
}

void evolveDriven(const CpuPropagator &propagator,
                  std::span<const DriveCallback> callbacks, double start,
                  double step, Range range, DenseMatrix &state) {
  std::vector<Samples> varying;
  varying.reserve(stepsPerChunk);
  auto applyVarying = [&] {
    if (varying.empty())
      return;
    std::vector<double> values;
    for (Size drive = 0; drive < propagator.driveCount(); ++drive)
      for (const auto &samples : varying)
        for (const auto &point : samples)
          values.push_back(point[drive]);
    state = propagator.apply(propagator.rk4Map(step, varying.size(), values),
                             state);
    varying.clear();
  };
  auto appendVarying = [&](Samples samples) {
    varying.push_back(std::move(samples));
    if (varying.size() == stepsPerChunk)
      applyVarying();
  };
  std::vector<double> held;
  Size heldSteps = 0;
  auto applyHeld = [&] {
    // The reference only switches to exact evolution on a run of at least
    // two flat drive steps. An isolated flat step stays with its RK4 stretch.
    if (heldSteps == 1) {
      appendVarying({held, held, held});
    } else if (heldSteps > 1) {
      applyVarying();
      state = propagator.apply(propagator.constantMap(heldSteps * step, held),
                               state);
    }
    heldSteps = 0;
  };
  for (Size index = range.first; index < range.second; ++index) {
    auto samples =
        sampleStep(callbacks, propagator.driveCount(), start, step, index);
    if (constant(samples)) {
      if (heldSteps && samples[0] != held)
        applyHeld();
      held = std::move(samples[0]);
      ++heldSteps;
    } else {
      applyHeld();
      appendVarying(std::move(samples));
    }
  }
  applyHeld();
  applyVarying();
}
} // namespace

std::size_t
cudaq_pulse::simulation::cpuDimension(const OperatorProgram &program) {
  return registerDimension(std::get<0>(program));
}

DenseMatrix
cudaq_pulse::simulation::evolveCpu(const OperatorProgram &program,
                                   std::span<const Complex> initial) {
  const auto &[extents, hamiltonian, collapse, start, end, stepCount,
               integrator] = program;
  const Size dim = registerDimension(extents);
  if (!initial.empty() && initial.size() != dim * dim)
    throw InvalidValue("CPU simulation initial state does not match its modes");
  if (!std::isfinite(start) || !std::isfinite(end) || end < start ||
      stepCount <= 0 || !std::isfinite(end - start))
    throw InvalidValue("CPU simulation has an invalid time interval");
  if (!std::ranges::all_of(initial, [](Complex value) {
        return std::isfinite(value.real()) && std::isfinite(value.imag());
      }))
    throw InvalidValue("CPU simulation initial state must be finite");
  if (integrator != "rk4")
    throw Unsupported("CPU simulation requires the RK4 integrator");
  DenseMatrix state(initial.begin(), initial.end());
  if (state.empty()) {
    state.resize(dim * dim);
    state.front() = 1.0;
  }
  if (end == start)
    return state;
  const Size steps = static_cast<Size>(stepCount);
  const double step = (end - start) / static_cast<double>(steps);
  if (step == 0.0)
    throw InvalidValue("CPU simulation step underflows");
  DenseMatrix staticHamiltonian(dim * dim);
  DenseMatrix jumps, drives;
  std::vector<DenseMatrix> operators;
  std::vector<DriveCallback> callbacks;
  for (const auto &[real, imaginary, kind, parameters, factors] : hamiltonian) {
    auto matrix = wholeOperator(dim, extents, factors);
    if (!kind) {
      scale(matrix, {real, imaginary});
      for (Size i = 0; i < matrix.size(); ++i)
        staticHamiltonian[i] += matrix[i];
      continue;
    }
    if (!std::ranges::all_of(parameters,
                             [](double value) { return std::isfinite(value); }))
      throw InvalidValue("CPU simulation waveform parameters must be finite");
    const auto range = stepRange(kind, parameters, start, step, steps);
    if (range.first >= range.second)
      continue;
    const auto existing = std::find(operators.begin(), operators.end(), matrix);
    const Size drive = static_cast<Size>(existing - operators.begin());
    if (existing == operators.end())
      operators.push_back(std::move(matrix));
    callbacks.push_back({kind, &parameters, range, drive});
  }
  for (const auto &matrix : operators)
    drives.insert(drives.end(), matrix.begin(), matrix.end());
  for (const auto &[real, imaginary, kind, parameters, factors] : collapse) {
    if (kind)
      throw Unsupported("CPU simulation requires constant collapse operators");
    auto matrix = wholeOperator(dim, extents, factors);
    scale(matrix, {real, imaginary});
    jumps.insert(jumps.end(), matrix.begin(), matrix.end());
  }
  const CpuPropagator propagator(dim, staticHamiltonian, jumps, drives);
  std::vector<Range> ranges;
  ranges.reserve(callbacks.size());
  for (const auto &callback : callbacks)
    ranges.push_back(callback.steps);
  std::ranges::sort(ranges);
  std::vector<Range> active;
  for (const auto &range : ranges) {
    if (!active.empty() && range.first <= active.back().second)
      active.back().second = std::max(active.back().second, range.second);
    else
      active.push_back(range);
  }
  Size done = 0;
  for (const auto &range : active) {
    if (done < range.first)
      state = propagator.apply(
          propagator.constantMap((range.first - done) * step), state);
    evolveDriven(propagator, callbacks, start, step, range, state);
    done = range.second;
  }
  if (done < steps)
    state =
        propagator.apply(propagator.constantMap((steps - done) * step), state);
  return state;
}
