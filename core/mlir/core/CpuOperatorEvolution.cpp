// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "CpuOperatorEvolution.h"
#include "Errors.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <string>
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
        static_cast<uint64_t>(extent) > maxScheduledCpuDimension / dimension)
      throw Unsupported("CPU simulation requires at most " +
                        std::to_string(maxScheduledCpuDimension) +
                        " register levels");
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

struct MatrixEntry {
  Size row;
  Size column;
  Complex value;
};

using SparseMatrix = std::vector<MatrixEntry>;

SparseMatrix sparse(Size n, std::span<const Complex> dense) {
  SparseMatrix entries;
  for (Size row = 0; row < n; ++row)
    for (Size column = 0; column < n; ++column)
      if (const auto value = dense[row * n + column]; value != Complex{})
        entries.push_back({row, column, value});
  return entries;
}

struct CollapseAction {
  SparseMatrix jump;
  SparseMatrix norm;
};

CollapseAction collapseAction(Size n, std::span<const Complex> matrix) {
  CollapseAction action{sparse(n, matrix), {}};
  DenseMatrix norm(n * n);
  for (auto left = action.jump.begin(); left != action.jump.end(); ++left)
    for (auto right = left;
         right != action.jump.end() && right->row == left->row; ++right) {
      const Complex term = std::conj(left->value) * right->value;
      norm[left->column * n + right->column] += term;
      if (left != right)
        norm[right->column * n + left->column] += std::conj(term);
    }
  action.norm = sparse(n, norm);
  return action;
}

void accumulateProducts(Size n, const SparseMatrix &matrix,
                        const DenseMatrix &state, DenseMatrix &out,
                        Complex leftScale, Complex rightScale) {
  for (const auto &[row, column, value] : matrix) {
    const Complex left = leftScale * value;
    const Complex right = rightScale * value;
    for (Size k = 0; k < n; ++k) {
      out[row * n + k] += left * state[column * n + k];
      out[k * n + column] += right * state[k * n + row];
    }
  }
}

void accumulateCollapse(Size n, const CollapseAction &collapse,
                        const DenseMatrix &state, DenseMatrix &scratch,
                        DenseMatrix &out) {
  std::ranges::fill(scratch, Complex{});
  for (const auto &[row, column, value] : collapse.jump)
    for (Size k = 0; k < n; ++k)
      scratch[row * n + k] += value * state[column * n + k];
  for (const auto &[row, column, value] : collapse.jump)
    for (Size k = 0; k < n; ++k)
      out[k * n + row] += scratch[k * n + column] * std::conj(value);
  accumulateProducts(n, collapse.norm, state, out, -0.5, -0.5);
}

/// Apply each Lindblad derivative to a density directly. Keeping the
/// operators sparse avoids materializing a register-size-to-the-fourth
/// superoperator and makes oscillator ladders practical on the CPU.
void evolveDensity(Size n, const DenseMatrix &hamiltonian,
                   std::span<const DenseMatrix> operators,
                   std::span<const Complex> jumps,
                   std::span<const DriveCallback> callbacks, double start,
                   double step, Size steps, DenseMatrix &state) {
  const auto staticOperator = sparse(n, hamiltonian);
  std::vector<SparseMatrix> drives;
  drives.reserve(operators.size());
  for (const auto &matrix : operators)
    drives.push_back(sparse(n, matrix));
  const Size cells = state.size();
  std::vector<CollapseAction> collapse;
  for (Size index = 0; index < jumps.size(); index += cells)
    collapse.push_back(collapseAction(n, jumps.subspan(index, cells)));
  DenseMatrix intermediate(cells);
  DenseMatrix scratch(cells);
  std::array<DenseMatrix, 4> slopes;
  for (auto &slope : slopes)
    slope.resize(cells);
  auto derivative = [&](const DenseMatrix &density,
                        std::span<const double> coefficients,
                        DenseMatrix &out) {
    std::ranges::fill(out, Complex{});
    accumulateProducts(n, staticOperator, density, out, {0, -1}, {0, 1});
    for (Size drive = 0; drive < drives.size(); ++drive) {
      const double coefficient = coefficients[drive];
      if (coefficient != 0)
        accumulateProducts(n, drives[drive], density, out, {0, -coefficient},
                           {0, coefficient});
    }
    for (const auto &action : collapse)
      accumulateCollapse(n, action, density, scratch, out);
  };
  auto advance = [&](const DenseMatrix &slope, double distance) {
    for (Size i = 0; i < cells; ++i)
      intermediate[i] = state[i] + distance * slope[i];
  };
  for (Size index = 0; index < steps; ++index) {
    const auto samples =
        sampleStep(callbacks, drives.size(), start, step, index);
    derivative(state, samples[0], slopes[0]);
    advance(slopes[0], step * 0.5);
    derivative(intermediate, samples[1], slopes[1]);
    advance(slopes[1], step * 0.5);
    derivative(intermediate, samples[1], slopes[2]);
    advance(slopes[2], step);
    derivative(intermediate, samples[2], slopes[3]);
    for (Size i = 0; i < cells; ++i)
      state[i] +=
          (step / 6.0) *
          (slopes[0][i] + 2.0 * (slopes[1][i] + slopes[2][i]) + slopes[3][i]);
  }
  if (!std::ranges::all_of(state, [](Complex value) {
        return std::isfinite(value.real()) && std::isfinite(value.imag());
      }))
    throw InvalidValue("CPU simulation diverged; use smaller time steps");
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
  for (const auto &[real, imaginary, kind, parameters, factors] : collapse) {
    if (kind)
      throw Unsupported("CPU simulation requires constant collapse operators");
    auto matrix = wholeOperator(dim, extents, factors);
    scale(matrix, {real, imaginary});
    jumps.insert(jumps.end(), matrix.begin(), matrix.end());
  }
  if (dim > CpuPropagator::maxDimension) {
    evolveDensity(dim, staticHamiltonian, operators, jumps, callbacks, start,
                  step, steps, state);
    return state;
  }
  for (const auto &matrix : operators)
    drives.insert(drives.end(), matrix.begin(), matrix.end());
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
