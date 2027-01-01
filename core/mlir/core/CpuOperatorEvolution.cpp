// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "CpuOperatorEvolution.h"
#include "Errors.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>

using namespace cudaq_pulse;
using namespace cudaq_pulse::simulation;

namespace {
using Size = std::size_t;
using Range = std::pair<Size, Size>;
using TimeRange = std::pair<double, double>;
constexpr Size stepsPerChunk = 512;
constexpr std::array<Size, 13> stepDivisors{1,  2,  4,  5,  8,  10, 16,
                                            20, 25, 40, 50, 80, 100};
constexpr Size minimumEstimateMultiple = 8;

Size registerDimension(std::span<const int64_t> extents,
                       Size limit = maxScheduledCpuDimension) {
  Size dimension = 1;
  for (int64_t extent : extents) {
    if (extent <= 0 || static_cast<uint64_t>(extent) > limit / dimension)
      throw Unsupported("CPU simulation requires at most " +
                        std::to_string(limit) + " register levels");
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

TimeRange driveSupport(int32_t kind, std::span<const double> parameters) {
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
  return {first, last};
}

Range stepRange(int32_t kind, std::span<const double> parameters, double start,
                double step, Size steps) {
  const auto [first, last] = driveSupport(kind, parameters);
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

void sampleStep(std::span<const DriveCallback> callbacks, Size drives,
                double start, double step, Size index, Samples &result) {
  for (auto &values : result)
    values.assign(drives, 0.0);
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
}

bool constant(const Samples &samples) {
  return samples[0] == samples[1] && samples[1] == samples[2];
}

DenseMatrix advanceStretch(const CpuPropagator &propagator,
                           std::span<const Samples> samples, double step,
                           Size multiple, const DenseMatrix &state) {
  std::vector<double> coefficients;
  coefficients.reserve(propagator.driveCount() * (samples.size() / multiple) *
                       3);
  for (Size drive = 0; drive < propagator.driveCount(); ++drive) {
    for (Size first = 0; first < samples.size(); first += multiple) {
      coefficients.push_back(samples[first][0][drive]);
      coefficients.push_back(
          samples[first + multiple / 2][multiple % 2][drive]);
      coefficients.push_back(samples[first + multiple - 1][2][drive]);
    }
  }
  return propagator.apply(propagator.rk4Map(step * multiple,
                                            samples.size() / multiple,
                                            coefficients),
                          state);
}

Size cycleSteps(double cycleNs, double step) {
  const auto ratio = cycleNs / step;
  const auto rounded = std::round(ratio);
  if (!(rounded >= 1 && rounded <= stepsPerChunk) ||
      std::abs(ratio - rounded) > 1e-6 * rounded)
    return 0;
  return static_cast<Size>(rounded);
}

double envelopeBound(std::span<const Samples> samples, Size drives, double step,
                     double maximumStep) {
  double rate = 0.0;
  for (Size drive = 0; drive < drives; ++drive) {
    double peak = 0.0, change = 0.0;
    for (const auto &value : samples) {
      peak = std::max(peak, std::abs(value[1][drive]));
      change = std::max(change,
                        std::min(std::abs(value[1][drive] - value[0][drive]),
                                 std::abs(value[2][drive] - value[1][drive])));
    }
    if (peak > 0.0)
      rate = std::max(rate, change / (peak * step * 0.5));
  }
  return std::min(maximumStep, 2.0 * std::numbers::pi / (20.0 * rate));
}

bool adaptStretch(const CpuPropagator &propagator,
                  std::span<const Samples> samples, double step,
                  CpuAccuracy accuracy, DenseMatrix &state) {
  const Size count = samples.size();
  if (!(accuracy.tolerancePerNs > 0.0) || count < 64)
    return false;
  const Size perCycle = cycleSteps(accuracy.cycleNs, step);
  if (perCycle < minimumEstimateMultiple)
    return false;
  const double maximumStep = envelopeBound(samples, propagator.driveCount(),
                                           step, accuracy.maximumStepNs);
  std::vector<Size> allowed;
  for (Size divisor : stepDivisors) {
    if (perCycle % divisor != 0)
      continue;
    const Size multiple = perCycle / divisor;
    if (multiple > 1 && count % multiple == 0 &&
        step * multiple <= maximumStep * (1.0 + 1e-9))
      allowed.push_back(multiple);
  }
  if (allowed.empty() || allowed.front() < minimumEstimateMultiple)
    return false;
  const Size candidate = allowed.front();
  const Size coarse = count % (2 * candidate) == 0 ? 2 * candidate : candidate;
  if (coarse % 2)
    return false;
  const Size fine = coarse / 2;
  try {
    auto roughState = advanceStretch(propagator, samples, step, coarse, state);
    auto fineState = advanceStretch(propagator, samples, step, fine, state);
    double difference = 0.0;
    for (Size i = 0; i < state.size(); ++i)
      difference = std::max(difference, std::abs(roughState[i] - fineState[i]));
    const double tolerance = accuracy.tolerancePerNs * step * count;
    const double coarseError = difference * 16.0 / 15.0;
    for (const Size multiple : allowed) {
      if (multiple == coarse && coarseError <= tolerance) {
        state = std::move(roughState);
        return true;
      }
      if (multiple == fine && difference / 15.0 <= tolerance) {
        state = std::move(fineState);
        return true;
      }
      if (multiple != coarse && multiple != fine &&
          count / coarse + count / fine + count / multiple < count &&
          coarseError * std::pow(static_cast<double>(multiple) / coarse, 4) <=
              0.5 * tolerance) {
        state = advanceStretch(propagator, samples, step, multiple, state);
        return true;
      }
    }
  } catch (const std::invalid_argument &) {
    // A non-finite trial falls back to the schedule step.
  }
  return false;
}

// A detuned exchange between two qubits is static in a common rotating frame.
// Recover that frame from the terms, using the RK4 path for other operators.
bool evolveDetunedIdle(std::span<const int64_t> extents,
                       const DenseMatrix &staticHamiltonian,
                       const std::vector<DenseMatrix> &operators,
                       const DenseMatrix &jumps,
                       std::span<const DriveCallback> callbacks, double start,
                       double end, DenseMatrix &state) {
  constexpr Size dim = 4;
  constexpr Size cells = dim * dim;
  constexpr double zero = 1e-13;
  constexpr double tolerance = 1e-8;
  if (extents.size() != 2 || extents[0] != 2 || extents[1] != 2 ||
      callbacks.empty())
    return false;
  std::map<double, DenseMatrix> harmonics;
  for (const auto &callback : callbacks) {
    const auto &p = *callback.parameters;
    // Only the constant-envelope terms from static exchange play throughout.
    if (callback.kind != 1 || p.size() != kWaveformHeader || p[1] < 1e300 ||
        p[0] > start || end > p[0] + p[1])
      return false;
    const double phaseAtZero = p[7] - p[9] * p[0];
    if (!std::isfinite(phaseAtZero))
      return false;
    const auto envelope = Complex(p[2], p[3]) * std::polar(1.0, phaseAtZero);
    const auto positive =
        envelope * (p[8] == 0.0 ? Complex(0.25, 0.0) : Complex(0.0, -0.25));
    auto add = [&](double rate, Complex coefficient) {
      auto &part = harmonics.try_emplace(rate, cells).first->second;
      for (Size entry = 0; entry < cells; ++entry)
        part[entry] += coefficient * operators[callback.drive][entry];
    };
    add(p[9], positive);
    add(-p[9], std::conj(positive));
  }

  DenseMatrix coupled(cells);
  double scale = 1e-300;
  for (Size entry = 0; entry < cells; ++entry) {
    for (const auto &[rate, part] : harmonics)
      coupled[entry] += part[entry];
    scale = std::max(
        {scale, std::abs(coupled[entry]), std::abs(staticHamiltonian[entry])});
  }
  std::optional<double> detuning;
  for (const auto &[rate, part] : harmonics) {
    for (Size entry = 0; entry < cells; ++entry) {
      if (std::abs(part[entry]) <= zero * scale)
        continue;
      const Size row = entry / dim, column = entry % dim;
      if ((row == 1 && column == 2) || (row == 2 && column == 1)) {
        const double found = row == 1 ? rate : -rate;
        if (detuning && *detuning != found)
          return false;
        detuning = found;
      } else if (rate != 0.0) {
        return false;
      }
    }
  }
  if (!detuning || *detuning == 0.0 ||
      !std::isfinite(*detuning * std::max(std::abs(start), std::abs(end))))
    return false;

  const std::array<double, dim> phase{0.0, 0.0, -*detuning, -*detuning};
  const auto turn = [&](Size entry) {
    return phase[entry / dim] - phase[entry % dim];
  };
  const double frequencyTolerance =
      tolerance * std::max(1.0, std::abs(*detuning));
  for (Size entry = 0; entry < cells; ++entry) {
    if (std::abs(staticHamiltonian[entry]) > zero * scale &&
        std::abs(turn(entry)) > frequencyTolerance)
      return false;
    if (std::abs(coupled[entry]) <= zero * scale)
      coupled[entry] = 0.0;
  }
  for (Size jump = 0; jump < jumps.size(); jump += cells) {
    const auto action = std::span(jumps).subspan(jump, cells);
    double maximum = 0.0;
    for (const auto entry : action)
      maximum = std::max(maximum, std::abs(entry));
    std::optional<double> rate;
    for (Size entry = 0; entry < cells; ++entry) {
      if (std::abs(action[entry]) <= zero * maximum)
        continue;
      if (rate && std::abs(turn(entry) - *rate) > frequencyTolerance)
        return false;
      rate = turn(entry);
    }
  }

  // Verify the reconstruction against the native waveform callbacks.
  const double speed = std::max(std::abs(*detuning), 1e-3);
  for (const double time : {start + 1.3 / speed, start + 977.0 / speed}) {
    std::array<Complex, cells> direct{};
    for (const auto &callback : callbacks) {
      const auto &p = *callback.parameters;
      double coefficient = 0.0;
      if (evaluateCallback(callback.kind, p.data(), p.size(), time,
                           coefficient))
        return false;
      for (Size entry = 0; entry < cells; ++entry)
        direct[entry] += coefficient * operators[callback.drive][entry];
    }
    for (Size entry = 0; entry < cells; ++entry) {
      if (std::abs(direct[entry] -
                   coupled[entry] * std::polar(1.0, turn(entry) * time)) >
          tolerance * scale)
        return false;
    }
  }

  DenseMatrix hamiltonian = staticHamiltonian;
  for (Size entry = 0; entry < cells; ++entry)
    hamiltonian[entry] += coupled[entry];
  for (Size level = 0; level < dim; ++level)
    hamiltonian[level * (dim + 1)] += phase[level];
  const CpuPropagator propagator(dim, hamiltonian, jumps, {});
  for (Size entry = 0; entry < cells; ++entry)
    state[entry] *= std::polar(1.0, -turn(entry) * start);
  state = propagator.apply(propagator.constantMap(end - start), state);
  for (Size entry = 0; entry < cells; ++entry)
    state[entry] *= std::polar(1.0, turn(entry) * end);
  return true;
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

// The Dormand–Prince 5(4) tableau. The last stage is the fifth-order state.
constexpr std::array adaptiveNodes{0.0,     1.0 / 5, 3.0 / 10, 4.0 / 5,
                                   8.0 / 9, 1.0,     1.0};
constexpr std::array<std::array<double, 6>, 7> adaptiveStages{{
    {},
    {1.0 / 5},
    {3.0 / 40, 9.0 / 40},
    {44.0 / 45, -56.0 / 15, 32.0 / 9},
    {19372.0 / 6561, -25360.0 / 2187, 64448.0 / 6561, -212.0 / 729},
    {9017.0 / 3168, -355.0 / 33, 46732.0 / 5247, 49.0 / 176, -5103.0 / 18656},
    {35.0 / 384, 0.0, 500.0 / 1113, 125.0 / 192, -2187.0 / 6784, 11.0 / 84},
}};
constexpr std::array adaptiveError{
    71.0 / 57600,      0.0,        -71.0 / 16695, 71.0 / 1920,
    -17253.0 / 339200, 22.0 / 525, -1.0 / 40};

struct AdaptiveDrive {
  TimeRange support;
  double quarterTurn;
};

template <typename Derivative>
Size evolveAdaptiveDensity(std::span<const DriveCallback> callbacks,
                           Size driveCount, double start, double grid,
                           Size steps, double cycle, DenseMatrix &state,
                           Derivative derivative) {
  const double end = start + grid * steps;
  std::vector<AdaptiveDrive> drives;
  drives.reserve(callbacks.size());
  for (const auto &callback : callbacks) {
    const auto &parameters = *callback.parameters;
    const auto support = driveSupport(callback.kind, parameters);
    const double quarterTurn = 0.5 * std::numbers::pi / std::abs(parameters[9]);
    if (quarterTurn < 3.0 * grid && support.first < end &&
        support.second > start)
      return 0;
    drives.push_back({support, quarterTurn});
  }

  const Size cells = state.size();
  DenseMatrix trial(cells);
  std::array<DenseMatrix, 7> slopes;
  for (auto &slope : slopes)
    slope.resize(cells);
  std::vector<double> stages(driveCount);
  std::array<std::pair<Size, double>, 6> recent{};
  Size count = 0, used = 0, refused = 0;
  double time = start, step = grid, stop = end;
  bool firstReady = false;
  while (time < stop) {
    const double epsilon = 1e-12 * std::max(1.0, std::abs(time));
    double edge = stop;
    double quarterTurn = std::numeric_limits<double>::infinity();
    bool duringPulse = false;
    for (const auto &drive : drives) {
      const auto [begin, finish] = drive.support;
      if (finish <= time + epsilon)
        continue;
      if (begin > time + epsilon) {
        edge = std::min(edge, begin);
      } else {
        quarterTurn = std::min(quarterTurn, drive.quarterTurn);
        if (finish < 1e300) {
          duringPulse = true;
          edge = std::min(edge, finish);
        }
      }
    }
    if (duringPulse) {
      const double cycleEdge = (std::floor(time / cycle + 1e-9) + 1.0) * cycle;
      edge = std::min(edge, cycleEdge);
    }
    if (edge - time <= epsilon) {
      time = edge;
      firstReady = false;
      continue;
    }
    step = std::min({step, edge - time, quarterTurn});
    if (time + step <= time)
      throw InvalidValue("the adaptive CPU simulation did not converge");
    const double inside = stepTimes(time, step, 0)[2];
    for (Size stage = firstReady ? 1 : 0; stage < slopes.size(); ++stage) {
      const double at = stage < 5 ? time + adaptiveNodes[stage] * step : inside;
      std::ranges::fill(stages, 0.0);
      for (Size index = 0; index < callbacks.size(); ++index) {
        if (at < drives[index].support.first ||
            at >= drives[index].support.second)
          continue;
        const auto &callback = callbacks[index];
        const auto &parameters = *callback.parameters;
        double value = 0.0;
        if (evaluateCallback(callback.kind, parameters.data(),
                             parameters.size(), at, value))
          throw InvalidValue("CPU simulation could not evaluate a waveform");
        stages[callback.drive] += value;
      }
      trial = state;
      for (Size prior = 0; prior < stage; ++prior)
        if (const double weight = adaptiveStages[stage][prior] * step; weight)
          for (Size cell = 0; cell < cells; ++cell)
            trial[cell] += weight * slopes[prior][cell];
      derivative(trial, stages, slopes[stage]);
      ++used;
    }
    double largest = 0.0, difference = 0.0;
    for (Size cell = 0; cell < cells; ++cell) {
      Complex error = 0.0;
      for (Size stage = 0; stage < slopes.size(); ++stage)
        error += adaptiveError[stage] * slopes[stage][cell];
      if (!std::isfinite(std::abs(error)) ||
          !std::isfinite(std::abs(trial[cell]))) {
        difference = std::numeric_limits<double>::infinity();
        break;
      }
      difference = std::max(difference, std::abs(error) * step);
      largest =
          std::max({largest, std::abs(state[cell]), std::abs(trial[cell])});
    }
    const double ratio = difference / (1e-12 + 1e-10 * largest);
    if (ratio <= 1.0) {
      const double next = time + step;
      firstReady = next < edge - epsilon;
      time = firstReady ? next : edge;
      state.swap(trial);
      slopes.front().swap(slopes.back());
      refused = 0;
      recent[count++ % recent.size()] = {used, step};
      used = 0;
      if (stop == end && count >= recent.size()) {
        Size evaluations = 0;
        double covered = 0.0;
        for (const auto &[work, duration] : recent) {
          evaluations += work;
          covered += duration;
        }
        if (evaluations > 1.5 * covered / grid)
          stop = std::min(end, start + std::ceil((time - start) / grid - 1e-9) *
                                           grid);
      }
    } else {
      firstReady = true;
      if (++refused > 50 || step <= epsilon)
        throw InvalidValue("the adaptive CPU simulation did not converge");
    }
    step *= std::clamp(0.9 * std::pow(ratio, -0.2), 0.2, 5.0);
  }
  return std::min(steps, static_cast<Size>(std::round((stop - start) / grid)));
}

struct CatPart {
  DenseMatrix matrix;
  const Term *drive;
  double rate;
  bool bufferOnly;
};

struct CatCluster {
  double coherence;
  std::vector<CatPart> parts;
};

double coefficient(const Term *drive, double time) {
  if (!drive)
    return 1.0;
  const auto &[real, imaginary, kind, parameters, factors] = *drive;
  double value = 0.0;
  if (evaluateCallback(kind, parameters.data(), parameters.size(), time, value))
    throw InvalidValue("CPU simulation could not evaluate a waveform");
  return value;
}

struct CatAction {
  CollapseAction collapse;
  SparseMatrix shift;
};

CatAction catAction(Size dimension, const CatCluster &cluster, double time) {
  DenseMatrix forcing(dimension * dimension);
  DenseMatrix response(forcing.size());
  for (const auto &part : cluster.parts) {
    const double amplitude = coefficient(part.drive, time);
    if (amplitude == 0.0)
      continue;
    const auto weight = amplitude / Complex(cluster.coherence, part.rate);
    for (Size index = 0; index < forcing.size(); ++index) {
      forcing[index] += amplitude * part.matrix[index];
      response[index] += weight * part.matrix[index];
    }
  }
  // F is the operator raising the buffer, and W includes its complex
  // susceptibility. The reduced generator adds D[sqrt(2 Gamma) W] and
  // the Hamiltonian i(W† F - F† W)/2.
  DenseMatrix cross(forcing.size());
  for (const auto &[row, column, value] : sparse(dimension, forcing))
    for (Size k = 0; k < dimension; ++k)
      cross[column * dimension + k] +=
          std::conj(value) * response[row * dimension + k];
  DenseMatrix shift(cross.size());
  for (Size row = 0; row < dimension; ++row)
    for (Size column = 0; column < dimension; ++column)
      shift[row * dimension + column] =
          Complex(0, 0.5) * (std::conj(cross[column * dimension + row]) -
                             cross[row * dimension + column]);
  scale(response, std::sqrt(2.0 * cluster.coherence));
  return {collapseAction(dimension, response), sparse(dimension, shift)};
}

/// Apply each Lindblad derivative to a density directly. Keeping the
/// operators sparse avoids materializing a register-size-to-the-fourth
/// superoperator and makes oscillator ladders practical on the CPU.
template <bool EliminateCat = false>
void evolveDensity(Size n, const DenseMatrix &hamiltonian,
                   std::span<const DenseMatrix> operators,
                   std::span<const Complex> jumps,
                   std::span<const DriveCallback> callbacks, double start,
                   double step, Size steps, DenseMatrix &state,
                   double adaptiveCycle,
                   std::span<const CatCluster> cats = {}) {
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
  auto derivative =
      [&](const DenseMatrix &density, std::span<const double> coefficients,
          std::span<const CatAction> catActions, DenseMatrix &out) {
        std::ranges::fill(out, Complex{});
        accumulateProducts(n, staticOperator, density, out, {0, -1}, {0, 1});
        for (Size drive = 0; drive < drives.size(); ++drive) {
          const double coefficient = coefficients[drive];
          if (coefficient != 0)
            accumulateProducts(n, drives[drive], density, out,
                               {0, -coefficient}, {0, coefficient});
        }
        for (const auto &action : collapse)
          accumulateCollapse(n, action, density, scratch, out);
        if constexpr (EliminateCat)
          for (const auto &action : catActions) {
            accumulateProducts(n, action.shift, density, out, {0, -1}, {0, 1});
            accumulateCollapse(n, action.collapse, density, scratch, out);
          }
      };
  auto advance = [&](const DenseMatrix &slope, double distance) {
    for (Size i = 0; i < cells; ++i)
      intermediate[i] = state[i] + distance * slope[i];
  };
  Size first = 0;
  if constexpr (!EliminateCat)
    if (adaptiveCycle > 0.0 && steps >= 4)
      first = evolveAdaptiveDensity(
          callbacks, drives.size(), start, step, steps, adaptiveCycle, state,
          [&](const DenseMatrix &density, std::span<const double> coefficients,
              DenseMatrix &out) {
            derivative(density, coefficients, {}, out);
          });
  Samples samples;
  for (Size index = first; index < steps; ++index) {
    sampleStep(callbacks, drives.size(), start, step, index, samples);
    std::array<std::vector<CatAction>, EliminateCat ? 3 : 0> catSamples;
    std::array<std::span<const CatAction>, 3> actions{};
    if constexpr (EliminateCat) {
      const auto times = stepTimes(start, step, index);
      for (Size point = 0; point < times.size(); ++point) {
        catSamples[point].reserve(cats.size());
        for (const auto &cat : cats)
          catSamples[point].push_back(catAction(n, cat, times[point]));
        actions[point] = catSamples[point];
      }
    }
    derivative(state, samples[0], actions[0], slopes[0]);
    advance(slopes[0], step * 0.5);
    derivative(intermediate, samples[1], actions[1], slopes[1]);
    advance(slopes[1], step * 0.5);
    derivative(intermediate, samples[1], actions[1], slopes[2]);
    advance(slopes[2], step);
    derivative(intermediate, samples[2], actions[2], slopes[3]);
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
                  double step, Range range, DenseMatrix &state,
                  CpuAccuracy accuracy) {
  std::vector<Samples> varying;
  varying.reserve(stepsPerChunk);
  const Size perCycle =
      accuracy.tolerancePerNs > 0.0 ? cycleSteps(accuracy.cycleNs, step) : 0;
  const Size chunk =
      perCycle ? stepsPerChunk - stepsPerChunk % perCycle : stepsPerChunk;
  auto applyVarying = [&] {
    if (varying.empty())
      return;
    if (accuracy.tolerancePerNs > 0.0 &&
        adaptStretch(propagator, varying, step, accuracy, state)) {
      varying.clear();
      return;
    }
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
    if (varying.size() == chunk)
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
  Samples samples;
  for (Size index = range.first; index < range.second; ++index) {
    sampleStep(callbacks, propagator.driveCount(), start, step, index, samples);
    if (constant(samples)) {
      if (heldSteps && samples[0] != held)
        applyHeld();
      if (!heldSteps)
        held = samples[0];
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

std::size_t cudaq_pulse::simulation::cpuTrajectoryDimension(
    const OperatorProgram &program) {
  return registerDimension(std::get<0>(program),
                           maxScheduledTrajectoryDimension);
}

namespace {
double trajectoryUnit(uint64_t &random) {
  random += UINT64_C(0x9e3779b97f4a7c15);
  auto value = random;
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  const double unit =
      static_cast<double>((value ^ (value >> 31)) >> 11) * 0x1p-53;
  return unit > 0.0 ? unit : 0x1p-54;
}

double squaredNorm(std::span<const Complex> state) {
  double norm = 0.0;
  for (const auto value : state)
    norm += std::norm(value);
  return norm;
}

struct TrajectoryFactor {
  Size extent;
  Size stride;
  SparseMatrix entries;
};

using TrajectoryOperator = std::vector<TrajectoryFactor>;

TrajectoryOperator trajectoryOperator(Size dimension,
                                      std::span<const int64_t> extents,
                                      const std::vector<Factor> &factors) {
  constexpr Size expandUpTo = 128;
  if (dimension <= expandUpTo)
    return {{dimension, 1,
             sparse(dimension, wholeOperator(dimension, extents, factors))}};

  std::vector<Size> strides;
  Size stride = 1;
  for (const auto extent : extents) {
    strides.push_back(stride);
    stride *= static_cast<Size>(extent);
  }
  TrajectoryOperator result;
  for (const auto &[mode, extent, entries] : factors) {
    if (mode < 0 || static_cast<Size>(mode) >= extents.size() ||
        extent != extents[mode] ||
        entries.size() != static_cast<Size>(extent * extent * 2))
      throw InvalidValue("CPU simulation operator does not match its mode");
    const auto levels = static_cast<Size>(extent);
    SparseMatrix sparseEntries;
    for (Size column = 0; column < levels; ++column)
      for (Size row = 0; row < levels; ++row) {
        const Size offset = 2 * (column * levels + row);
        const Complex value{entries[offset], entries[offset + 1]};
        if (value != Complex{})
          sparseEntries.push_back({row, column, value});
      }
    result.push_back({levels, strides[mode], std::move(sparseEntries)});
  }
  return result;
}

// The adjoint reverses the sequence of factors. Two scratch kets suffice
// for any number of factors, even when the input is the last result.
std::span<const Complex> applyTrajectory(const TrajectoryOperator &op,
                                         std::span<const Complex> input,
                                         std::array<DenseMatrix, 2> &scratch,
                                         bool adjoint = false) {
  for (Size index = 0; index < op.size(); ++index) {
    const auto &factor = op[adjoint ? op.size() - 1 - index : index];
    auto &out = input.data() == scratch[0].data() ? scratch[1] : scratch[0];
    std::ranges::fill(out, Complex{});
    const Size block = factor.extent * factor.stride;
    for (const auto &[row, column, value] : factor.entries) {
      const auto from = (adjoint ? row : column) * factor.stride;
      const auto to = (adjoint ? column : row) * factor.stride;
      const auto amplitude = adjoint ? std::conj(value) : value;
      for (Size base = 0; base < input.size(); base += block)
        for (Size offset = 0; offset < factor.stride; ++offset)
          out[base + to + offset] += amplitude * input[base + from + offset];
    }
    input = out;
  }
  return input;
}

void accumulateState(std::span<const Complex> input, Complex coefficient,
                     std::span<Complex> out) {
  for (Size index = 0; index < input.size(); ++index)
    out[index] += coefficient * input[index];
}

struct TrajectoryDrive {
  const Term *term;
  TrajectoryOperator op;
  Complex amplitude;
};

struct TrajectoryCollapse {
  TrajectoryOperator op;
  Complex amplitude;
};

struct TrajectoryRandom {
  double threshold;
  uint64_t state;
};

DenseMatrix integrateCpuTrajectory(const OperatorProgram &program,
                                   std::span<const Complex> initial,
                                   TrajectoryRandom *random,
                                   std::span<double> firstJumps) {
  const auto &[extents, hamiltonian, collapse, start, end, stepCount,
               integrator] = program;
  const Size dimension = cpuTrajectoryDimension(program);
  if (initial.size() != dimension)
    throw InvalidValue("the trajectory state does not match the register");
  const double norm = squaredNorm(initial);
  if (!(norm > 0.0 && std::isfinite(norm)))
    throw InvalidValue("the trajectory needs a finite, nonzero state");
  if (random && (!(random->threshold > 0.0 && random->threshold < 1.0) ||
                 norm + 1e-12 < random->threshold))
    throw InvalidValue(
        "the trajectory needs a threshold below its state norm and in (0, 1)");
  if (integrator != "rk4")
    throw Unsupported("CPU trajectories require the RK4 integrator");
  if (!std::isfinite(start) || !std::isfinite(end) || end < start ||
      !std::isfinite(end - start) || stepCount <= 0)
    throw InvalidValue("the trajectory has an invalid time interval");
  DenseMatrix state(initial.begin(), initial.end());
  if (end == start)
    return state;
  const auto steps = static_cast<Size>(stepCount);
  const double step = (end - start) / steps;
  if (!(step > 0.0))
    throw InvalidValue("CPU trajectory step underflows");
  std::vector<TrajectoryDrive> drives;
  for (const auto &term : hamiltonian) {
    const auto &[real, imaginary, kind, parameters, factors] = term;
    drives.push_back({kind ? &term : nullptr,
                      trajectoryOperator(dimension, extents, factors),
                      kind ? Complex{1.0, 0.0} : Complex{real, imaginary}});
  }
  std::vector<TrajectoryCollapse> jumps;
  for (const auto &[real, imaginary, kind, parameters, factors] : collapse) {
    if (kind)
      throw Unsupported("CPU trajectories require constant collapse operators");
    jumps.push_back(
        {trajectoryOperator(dimension, extents, factors), {real, imaginary}});
  }

  DenseMatrix trial(dimension), intermediate(dimension);
  std::array<DenseMatrix, 2> scratch{DenseMatrix(dimension),
                                     DenseMatrix(dimension)};
  std::array<DenseMatrix, 4> slopes;
  for (auto &slope : slopes)
    slope.resize(dimension);
  auto derivative = [&](std::span<const Complex> input, double time,
                        double probabilityWeight, std::span<Complex> output) {
    std::ranges::fill(output, Complex{});
    for (const auto &drive : drives) {
      const auto applied = applyTrajectory(drive.op, input, scratch);
      const Complex weight{0.0, -coefficient(drive.term, time)};
      accumulateState(applied, weight * drive.amplitude, output);
    }
    for (Size index = 0; index < jumps.size(); ++index) {
      const auto &action = jumps[index];
      const auto applied = applyTrajectory(action.op, input, scratch);
      const double strength = std::norm(action.amplitude);
      if (!firstJumps.empty())
        firstJumps[index] +=
            probabilityWeight * strength * squaredNorm(applied);
      const auto normal = applyTrajectory(action.op, applied, scratch, true);
      accumulateState(normal, -0.5 * strength, output);
    }
  };
  auto advance = [&](double time, double length) {
    const auto points = stepTimes(time, length, 0);
    const double weight = length / 6.0;
    derivative(state, points[0], weight, slopes[0]);
    for (Size stage = 1; stage < slopes.size(); ++stage) {
      const bool midpoint = stage < 3;
      const double distance = midpoint ? length * 0.5 : length;
      for (Size index = 0; index < dimension; ++index)
        intermediate[index] =
            state[index] + distance * slopes[stage - 1][index];
      derivative(intermediate, points[midpoint ? 1 : 2],
                 midpoint ? 2.0 * weight : weight, slopes[stage]);
    }
    for (Size index = 0; index < dimension; ++index)
      trial[index] =
          state[index] +
          (length / 6.0) *
              (slopes[0][index] + 2.0 * (slopes[1][index] + slopes[2][index]) +
               slopes[3][index]);
  };
  std::vector<double> weights(jumps.size());
  auto jump = [&] {
    double total = 0.0;
    for (Size index = 0; index < jumps.size(); ++index) {
      const auto &action = jumps[index];
      const auto applied = applyTrajectory(action.op, trial, scratch);
      total += weights[index] =
          std::norm(action.amplitude) * squaredNorm(applied);
    }
    if (!(total > 0.0 && std::isfinite(total)))
      throw InvalidValue(
          "the trajectory crossed its threshold without a jump channel");
    double draw = trajectoryUnit(random->state) * total;
    Size chosen = 0;
    for (Size index = 0; index < jumps.size(); ++index)
      if (weights[index] > 0.0) {
        chosen = index;
        if ((draw -= weights[index]) <= 0.0)
          break;
      }
    const auto &action = jumps[chosen];
    const auto applied = applyTrajectory(action.op, trial, scratch);
    const auto scale = action.amplitude / std::sqrt(weights[chosen]);
    for (Size index = 0; index < dimension; ++index)
      state[index] = scale * applied[index];
    random->threshold = trajectoryUnit(random->state);
  };

  for (Size index = 0; index < steps; ++index) {
    double time = start + index * step;
    const double limit = index + 1 == steps ? end : start + (index + 1) * step;
    for (Size crossings = 0; time < limit; ++crossings) {
      if (crossings == 128)
        throw InvalidValue("too many jumps in one CPU trajectory step");
      const double length = limit - time;
      advance(time, length);
      const double trialNorm = squaredNorm(trial);
      if (!std::isfinite(trialNorm) || (random && trialNorm <= 0.0))
        throw InvalidValue("CPU trajectory integration diverged");
      if (!random && trialNorm == 0.0)
        return trial;
      if (!random || jumps.empty() || trialNorm > random->threshold) {
        state.swap(trial);
        break;
      }
      double low = 0.0, high = length;
      for (int halve = 0; halve < 52; ++halve) {
        const double middle = std::midpoint(low, high);
        advance(time, middle);
        if (squaredNorm(trial) > random->threshold)
          low = middle;
        else
          high = middle;
      }
      advance(time, high);
      jump();
      time += high;
    }
  }
  return state;
}

} // namespace

DenseMatrix cudaq_pulse::simulation::evolveCpuTrajectory(
    const OperatorProgram &program, std::span<const Complex> initial,
    double &threshold, uint64_t &random) {
  TrajectoryRandom draws{threshold, random};
  auto result = integrateCpuTrajectory(program, initial, &draws, {});
  threshold = draws.threshold;
  random = draws.state;
  return result;
}

std::vector<double> cudaq_pulse::simulation::cpuTrajectoryFirstJumps(
    const OperatorProgram &program, std::span<const Complex> initial) {
  std::vector<double> probabilities(std::get<2>(program).size());
  if (!probabilities.empty())
    integrateCpuTrajectory(program, initial, nullptr, probabilities);
  return probabilities;
}

DenseMatrix cudaq_pulse::simulation::evolveCpu(const OperatorProgram &program,
                                               std::span<const Complex> initial,
                                               CpuAccuracy accuracy) {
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
  if (evolveDetunedIdle(extents, staticHamiltonian, operators, jumps, callbacks,
                        start, end, state))
    return state;
  if (dim > CpuPropagator::maxDimension) {
    evolveDensity(dim, staticHamiltonian, operators, jumps, callbacks, start,
                  step, steps, state,
                  accuracy.adaptiveLarge ? accuracy.cycleNs : 0.0);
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
    evolveDriven(propagator, callbacks, start, step, range, state, accuracy);
    done = range.second;
  }
  if (done < steps)
    state =
        propagator.apply(propagator.constantMap((steps - done) * step), state);
  return state;
}

namespace {
[[noreturn]] void refusedCat(const std::string &reason) {
  throw Unsupported("CatModel(buffer=\"eliminated\") does not simulate " +
                    reason + "; simulate it with the buffer modeled");
}

struct CatLayout {
  std::vector<int64_t> extents;
  std::vector<int64_t> reduced;
  std::map<int64_t, int64_t> storage;

  CatLayout(std::span<const int64_t> full,
            std::span<const CatEliminationPair> pairs)
      : reduced(full.size(), -1) {
    for (const auto &[kept, buffer] : pairs) {
      if (kept < 0 || buffer < 0 || kept == buffer ||
          full.size() <= Size(kept) || full.size() <= Size(buffer) ||
          full[buffer] < 2 || !storage.try_emplace(buffer, kept).second)
        throw InvalidValue(
            "cat elimination needs distinct storage and buffer modes");
    }
    for (const auto &[buffer, kept] : storage)
      if (storage.contains(kept))
        throw InvalidValue("an eliminated cat buffer cannot also be a storage");
    for (Size mode = 0; mode < full.size(); ++mode) {
      if (storage.contains(mode))
        continue;
      reduced[mode] = static_cast<int64_t>(extents.size());
      extents.push_back(full[mode]);
    }
  }
};

struct CatFactors {
  std::optional<int64_t> buffer;
  DenseMatrix matrix;
  DenseMatrix kept;
  bool bufferOnly;
};

CatFactors catFactors(const CatLayout &layout, Size dimension,
                      const std::vector<Factor> &factors) {
  std::optional<int64_t> buffer;
  std::vector<Factor> eliminated, kept;
  for (const auto &[mode, levels, entries] : factors) {
    if (mode < 0 || Size(mode) >= layout.reduced.size())
      throw InvalidValue("CPU simulation operator does not match its mode");
    if (const auto reduced = layout.reduced[mode]; reduced >= 0) {
      kept.emplace_back(reduced, levels, entries);
    } else {
      if (buffer && *buffer != mode)
        refusedCat("a term that reaches two buffers");
      buffer = mode;
      eliminated.emplace_back(0, levels, entries);
    }
  }
  DenseMatrix onBuffer;
  if (!eliminated.empty()) {
    const std::array extents{std::get<1>(eliminated.front())};
    onBuffer = wholeOperator(extents[0], extents, eliminated);
  }
  return {buffer, std::move(onBuffer),
          wholeOperator(dimension, layout.extents, kept), kept.empty()};
}

struct CatTone {
  double start;
  double end;
  double rate;
};

CatTone catTone(int32_t kind, std::span<const double> data) {
  if (kind == kSumKind) {
    CatTone result{std::numeric_limits<double>::infinity(),
                   -std::numeric_limits<double>::infinity(), 0.0};
    if (data.empty() || !(data[0] >= 1 && data[0] <= data.size()))
      throw InvalidValue("CPU simulation waveform sum is incomplete");
    Size offset = 1;
    for (Size index = 0; index < Size(data[0]); ++index) {
      if (data.size() - offset < 2 ||
          !(data[offset + 1] >= kWaveformHeader &&
            data[offset + 1] <= data.size() - offset - 2) ||
          data[offset] == kSumKind)
        throw InvalidValue("CPU simulation waveform sum is incomplete");
      const Size count = Size(data[offset + 1]);
      const auto item =
          catTone(int32_t(data[offset]), data.subspan(offset + 2, count));
      if (index && result.rate != item.rate)
        refusedCat("a sum of pulses at different frequencies on a buffer");
      result = {std::min(result.start, item.start),
                std::max(result.end, item.end), item.rate};
      offset += 2 + count;
    }
    return result;
  }
  if (data.size() < kWaveformHeader ||
      !std::ranges::all_of(data, [](double x) { return std::isfinite(x); }))
    throw InvalidValue("CPU simulation waveform header is incomplete");
  double end = data[0] + data[1];
  if (kind & kTrainFlag) {
    if (data.size() <= kWaveformHeader ||
        !(data[kWaveformHeader] >= 0 &&
          data[kWaveformHeader] <= (data.size() - kWaveformHeader - 1) / 3))
      throw InvalidValue("CPU simulation waveform train is incomplete");
    for (Size level = 0; level < Size(data[kWaveformHeader]); ++level) {
      const Size at = kWaveformHeader + 1 + 3 * level;
      end += data[at] * (data[at + 1] - 1);
    }
  }
  return {data[0], end, std::round(data[9] * 1e12) * 1e-12};
}

CatTone catTone(const Term &term) {
  return catTone(std::get<2>(term), std::get<3>(term));
}

double norm(Size dimension, std::span<const Complex> matrix) {
  double largest = 0.0;
  for (Size column = 0; column < dimension; ++column) {
    double sum = 0.0;
    for (Size row = 0; row < dimension; ++row)
      sum += std::abs(matrix[row * dimension + column]);
    largest = std::max(largest, sum);
  }
  return largest;
}

struct CatProbe {
  double start;
  double step;
  Size count;

  template <class Callback>
  void each(Callback callback) const {
    for (Size index = 0; index < count; ++index)
      for (const double point : stepTimes(start, step, index))
        callback(point);
  }

  double peak(const Term *term) const {
    if (!term)
      return 1.0;
    double largest = 0.0;
    each([&](double time) {
      largest = std::max(largest, std::abs(coefficient(term, time)));
    });
    return largest;
  }
};

struct CatBufferTerms {
  double loss = 0.0;
  double coherence = 0.0;
  std::vector<CatPart> parts;
};

constexpr double catToneThreshold = 0.05;

void validateCatTones(const CatBufferTerms &buffer) {
  for (const auto &part : buffer.parts) {
    if (!part.drive)
      continue;
    if (buffer.coherence > (0.5 + 1e-9) * buffer.loss &&
        std::abs(part.rate) > catToneThreshold * buffer.coherence)
      refusedCat("a dephasing buffer driven or pumped off its resonance");
    if (part.bufferOnly)
      continue;
    const auto pumpTone = catTone(*part.drive);
    if (pumpTone.end >= 1e300)
      continue;
    for (const auto &drive : buffer.parts) {
      if (!drive.drive || !drive.bufferOnly)
        continue;
      const auto bufferTone = catTone(*drive.drive);
      const double overlap = std::min(pumpTone.end, bufferTone.end) -
                             std::max(pumpTone.start, bufferTone.start);
      if (overlap > 1e-6 && std::abs(part.rate - drive.rate) * 0.5 >
                                catToneThreshold * buffer.coherence)
        refusedCat("a cat held while its storage tone is moved");
    }
  }
}

std::vector<CatCluster> clusterCatTerms(CatBufferTerms buffer) {
  if (!(buffer.loss > 0.0))
    throw InvalidValue(
        "a buffer left out must lose its photons: give it a t1_us");
  validateCatTones(buffer);
  std::ranges::sort(buffer.parts, {}, &CatPart::rate);
  std::vector<CatCluster> clusters;
  for (auto &part : buffer.parts) {
    if (clusters.empty() || part.rate - clusters.back().parts.back().rate >
                                100.0 * buffer.coherence)
      clusters.push_back({buffer.coherence, {}});
    clusters.back().parts.push_back(std::move(part));
  }
  return clusters;
}

void validateCatStrength(const CatCluster &cluster, const CatProbe &probe,
                         Size twoPhotons, double loss) {
  double maximum = 0.0;
  probe.each([&](double time) {
    Complex response = 0.0;
    for (const auto &part : cluster.parts)
      response += coefficient(part.drive, time) * part.matrix[twoPhotons] /
                  Complex(cluster.coherence, part.rate);
    maximum = std::max(maximum, std::abs(response));
  });
  const double ratio =
      2.0 * maximum * cluster.coherence * std::numbers::sqrt2 / loss;
  if (ratio * ratio > 1.0 + 1e-9)
    refusedCat("a pump too strong for its buffer to be left out");
}

} // namespace

std::size_t cudaq_pulse::simulation::cpuEliminatedCatDimension(
    const OperatorProgram &program, std::span<const CatEliminationPair> pairs) {
  return registerDimension(CatLayout(std::get<0>(program), pairs).extents);
}

DenseMatrix cudaq_pulse::simulation::evolveCpuEliminatedCat(
    const OperatorProgram &program, std::span<const Complex> initial,
    std::span<const CatEliminationPair> pairs, double cycleNs,
    bool explicitSteps) {
  const auto &[extents, hamiltonian, collapse, start, end, stepCount,
               integrator] = program;
  const CatLayout layout(extents, pairs);
  const Size dimension = registerDimension(layout.extents);
  if (!initial.empty() && initial.size() != dimension * dimension)
    throw InvalidValue(
        "initial density does not match the register without the buffers");
  DenseMatrix state(initial.begin(), initial.end());
  if (state.empty()) {
    state.resize(dimension * dimension);
    state.front() = 1.0;
  }
  if (end == start)
    return state;
  const double span = end - start;
  const double count = std::ceil(span / cycleNs);
  if (!(count >= 1 && count <= 20'000'000) || stepCount <= 0)
    throw InvalidValue("cat elimination has an invalid time grid");
  if (integrator != "rk4")
    refusedCat("with a CPU integrator other than RK4");
  const CatProbe probe{start, span / count, Size(count)};
  DenseMatrix staticHamiltonian(dimension * dimension);
  DenseMatrix jumps;
  std::vector<DenseMatrix> driven;
  std::vector<DriveCallback> callbacks;
  std::map<int64_t, CatBufferTerms> buffers;
  for (const auto &[buffer, kept] : layout.storage)
    buffers.try_emplace(buffer);
  double fastest = 0.0, generatorNorm = 0.0;
  for (const auto &term : hamiltonian) {
    const auto &[real, imaginary, kind, parameters, factors] = term;
    if (!kind && real == 0.0 && imaginary == 0.0)
      continue;
    auto split = catFactors(layout, dimension, factors);
    if (!split.buffer) {
      if (kind) {
        const auto tone = catTone(term);
        if (tone.start >= end || tone.end <= start)
          continue;
        fastest = std::max(fastest, std::abs(tone.rate));
        generatorNorm += probe.peak(&term) * norm(dimension, split.kept);
        callbacks.push_back({kind, &parameters, {}, driven.size()});
        driven.push_back(std::move(split.kept));
      } else {
        for (Size index = 0; index < staticHamiltonian.size(); ++index)
          staticHamiltonian[index] +=
              Complex(real, imaginary) * split.kept[index];
      }
      continue;
    }
    const Size levels = extents[*split.buffer];
    const Complex raised = split.matrix[levels];
    if (raised == Complex{})
      continue;
    double rate = 0.0;
    if (kind) {
      const auto tone = catTone(term);
      if (tone.start >= end || tone.end <= start || probe.peak(&term) == 0.0)
        continue;
      rate = tone.rate;
    }
    scale(split.kept,
          raised * (kind ? Complex(1.0) : Complex(real, imaginary)));
    buffers.at(*split.buffer)
        .parts.push_back({std::move(split.kept), kind ? &term : nullptr, rate,
                          split.bufferOnly});
  }
  generatorNorm += norm(dimension, staticHamiltonian);
  for (const auto &[real, imaginary, kind, parameters, factors] : collapse) {
    if (kind)
      refusedCat("with a driven collapse operator");
    auto split = catFactors(layout, dimension, factors);
    if (split.buffer) {
      if (!split.bufferOnly)
        refusedCat("a decay that reaches a buffer and another qudit");
      const Size levels = extents[*split.buffer];
      auto &buffer = buffers.at(*split.buffer);
      const double strength = std::norm(Complex(real, imaginary));
      const double loss = strength * std::norm(split.matrix[1]);
      buffer.loss += loss;
      buffer.coherence +=
          0.5 * (loss + strength * std::norm(split.matrix[levels + 1] -
                                             split.matrix[0]));
    } else {
      scale(split.kept, {real, imaginary});
      const double strength = norm(dimension, split.kept);
      generatorNorm += strength * strength;
      jumps.insert(jumps.end(), split.kept.begin(), split.kept.end());
    }
  }
  std::vector<CatCluster> cats;
  for (auto &[mode, buffer] : buffers) {
    const auto storage = layout.reduced[layout.storage.at(mode)];
    Size stride = 1;
    for (Size index = 0; index < Size(storage); ++index)
      stride *= layout.extents[index];
    const double loss = buffer.loss;
    auto clusters = clusterCatTerms(std::move(buffer));
    for (const auto &cluster : clusters) {
      if (layout.extents[storage] > 2)
        validateCatStrength(cluster, probe, 2 * stride, loss);
      double strength = 0.0;
      for (const auto &part : cluster.parts) {
        strength += norm(dimension, part.matrix) * probe.peak(part.drive);
        fastest = std::max(fastest, std::abs(part.rate));
      }
      generatorNorm += 3.0 * strength * strength / cluster.coherence;
    }
    cats.insert(cats.end(), std::make_move_iterator(clusters.begin()),
                std::make_move_iterator(clusters.end()));
  }
  double bound = generatorNorm > 0.0 ? 0.25 / generatorNorm : cycleNs;
  if (fastest > 0.0)
    bound = std::min(bound, std::numbers::pi / (10.0 * fastest));
  if (explicitSteps)
    bound = std::min(bound, span / stepCount);
  const double perCycle = std::max(1.0, std::ceil(cycleNs / bound - 1e-9));
  const double steps =
      std::max(1.0, std::ceil(span * perCycle / cycleNs - 1e-9));
  if (!(steps <= 20'000'000))
    throw InvalidValue("cat elimination requires more than 20000000 CPU steps");
  for (auto &callback : callbacks)
    callback.steps = {0, Size(steps)};
  evolveDensity<true>(dimension, staticHamiltonian, driven, jumps, callbacks,
                      start, span / steps, Size(steps), state, 0.0, cats);
  return state;
}
