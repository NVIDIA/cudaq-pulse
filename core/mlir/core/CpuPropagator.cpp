// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#include "CpuPropagator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace cudaq_pulse::simulation;

namespace {

using Size = std::size_t;
using View = std::span<const Complex>;

constexpr std::array padeCoefficients{64764752532480000.0,
                                      32382376266240000.0,
                                      7771770303897600.0,
                                      1187353796428800.0,
                                      129060195264000.0,
                                      10559470521600.0,
                                      670442572800.0,
                                      33522128640.0,
                                      1323241920.0,
                                      40840800.0,
                                      960960.0,
                                      16380.0,
                                      182.0,
                                      1.0};
constexpr double padeThreshold = 5.371920351148152;
constexpr Size stepsPerChunk = 512;

bool finite(Complex value) {
  return std::isfinite(value.real()) && std::isfinite(value.imag());
}

bool finiteMatrix(View values) { return std::ranges::all_of(values, finite); }

void verifyResult(View values) {
  if (!finiteMatrix(values))
    throw std::invalid_argument("CPU propagation produced a non-finite result");
}

void checkTime(double time) {
  if (!std::isfinite(time) || time < 0.0)
    throw std::invalid_argument(
        "CPU propagation time must be nonnegative and finite");
}

DenseMatrix identity(Size n) {
  DenseMatrix result(n * n);
  for (Size i = 0; i < n; ++i)
    result[i * n + i] = 1.0;
  return result;
}

void addScaled(std::span<Complex> output, View source, double factor) {
  for (Size i = 0; i < output.size(); ++i)
    output[i] += factor * source[i];
}

DenseMatrix combine(std::initializer_list<std::pair<double, View>> terms) {
  DenseMatrix result(terms.begin()->second.size());
  for (const auto &[factor, values] : terms)
    addScaled(result, values, factor);
  return result;
}

DenseMatrix multiply(Size n, View a, View b) {
  DenseMatrix product(n * n);
  for (Size row = 0; row < n; ++row)
    for (Size k = 0; k < n; ++k)
      for (Size column = 0; column < n; ++column)
        product[row * n + column] += a[row * n + k] * b[k * n + column];
  return product;
}

// Solve the square system a x = b by elimination with partial pivoting,
// using every column of b as a right hand side.
DenseMatrix solve(Size n, DenseMatrix a, DenseMatrix b) {
  for (Size column = 0; column < n; ++column) {
    Size pivot = column;
    for (Size row = column + 1; row < n; ++row)
      if (std::abs(a[row * n + column]) > std::abs(a[pivot * n + column]))
        pivot = row;
    const Complex diagonal = a[pivot * n + column];
    if (diagonal == Complex{} || !finite(diagonal))
      throw std::invalid_argument(
          "CPU propagation has a singular matrix exponential denominator");
    if (pivot != column) {
      std::swap_ranges(a.begin() + pivot * n, a.begin() + (pivot + 1) * n,
                       a.begin() + column * n);
      std::swap_ranges(b.begin() + pivot * n, b.begin() + (pivot + 1) * n,
                       b.begin() + column * n);
    }
    for (Size row = column + 1; row < n; ++row) {
      const Complex factor = a[row * n + column] / diagonal;
      for (Size j = column + 1; j < n; ++j)
        a[row * n + j] -= factor * a[column * n + j];
      for (Size j = 0; j < n; ++j)
        b[row * n + j] -= factor * b[column * n + j];
    }
  }
  for (Size row = n; row-- > 0;)
    for (Size j = 0; j < n; ++j) {
      for (Size k = row + 1; k < n; ++k)
        b[row * n + j] -= a[row * n + k] * b[k * n + j];
      b[row * n + j] /= a[row * n + row];
    }
  return b;
}

DenseMatrix exponential(Size n, DenseMatrix a) {
  double norm = 0.0;
  for (Size column = 0; column < n; ++column) {
    double sum = 0.0;
    for (Size row = 0; row < n; ++row)
      sum += std::abs(a[row * n + column]);
    if (!std::isfinite(sum))
      throw std::invalid_argument(
          "CPU propagation generator has non-finite norm");
    norm = std::max(norm, sum);
  }
  const int squarings =
      norm > padeThreshold
          ? static_cast<int>(std::ceil(std::log2(norm / padeThreshold)))
          : 0;
  if (squarings) {
    const double factor = std::ldexp(1.0, -squarings);
    for (Complex &value : a)
      value *= factor;
  }
  const auto &b = padeCoefficients;
  const DenseMatrix ident = identity(n);
  const DenseMatrix a2 = multiply(n, a, a);
  const DenseMatrix a4 = multiply(n, a2, a2);
  const DenseMatrix a6 = multiply(n, a4, a2);
  const DenseMatrix odd =
      multiply(n, a6, combine({{b[13], a6}, {b[11], a4}, {b[9], a2}}));
  const DenseMatrix even =
      multiply(n, a6, combine({{b[12], a6}, {b[10], a4}, {b[8], a2}}));
  const DenseMatrix u = multiply(
      n, a,
      combine({{1.0, odd}, {b[7], a6}, {b[5], a4}, {b[3], a2}, {b[1], ident}}));
  const DenseMatrix v =
      combine({{1.0, even}, {b[6], a6}, {b[4], a4}, {b[2], a2}, {b[0], ident}});
  DenseMatrix result =
      solve(n, combine({{1.0, v}, {-1.0, u}}), combine({{1.0, v}, {1.0, u}}));
  for (int i = 0; i < squarings; ++i)
    result = multiply(n, result, result);
  verifyResult(result);
  return result;
}

DenseMatrix commutator(Size n, View h) {
  const Size size = n * n;
  DenseMatrix result(size * size);
  constexpr Complex minusI(0.0, -1.0);
  for (Size i = 0; i < n; ++i)
    for (Size j = 0; j < n; ++j) {
      const Size row = (i * n + j) * size;
      for (Size k = 0; k < n; ++k) {
        result[row + k * n + j] += minusI * h[i * n + k];
        result[row + i * n + k] -= minusI * h[k * n + j];
      }
    }
  return result;
}

void addDissipator(Size n, std::span<Complex> generator, View jump) {
  const Size size = n * n;
  DenseMatrix decay(size);
  for (Size i = 0; i < n; ++i)
    for (Size j = 0; j < n; ++j)
      for (Size k = 0; k < n; ++k)
        decay[i * n + j] += std::conj(jump[k * n + i]) * jump[k * n + j];
  for (Size i = 0; i < n; ++i)
    for (Size j = 0; j < n; ++j) {
      const Size row = (i * n + j) * size;
      for (Size k = 0; k < n; ++k) {
        for (Size l = 0; l < n; ++l)
          generator[row + k * n + l] +=
              jump[i * n + k] * std::conj(jump[j * n + l]);
        generator[row + k * n + j] -= 0.5 * decay[i * n + k];
        generator[row + i * n + k] -= 0.5 * decay[k * n + j];
      }
    }
}

DenseMatrix oneStep(Size size, View ident, View start, View middle, View end,
                    double h) {
  DenseMatrix k2 =
      multiply(size, middle, combine({{1.0, ident}, {0.5 * h, start}}));
  DenseMatrix k3 =
      multiply(size, middle, combine({{1.0, ident}, {0.5 * h, k2}}));
  DenseMatrix k4 = multiply(size, end, combine({{1.0, ident}, {h, k3}}));
  DenseMatrix slope = combine({{1.0, start}, {2.0, k2}, {2.0, k3}, {1.0, k4}});
  return combine({{1.0, ident}, {h / 6.0, slope}});
}

} // namespace

CpuPropagator::CpuPropagator(Size dimension, View hamiltonian, View jumps,
                             View drives)
    : dim(dimension) {
  if (dim == 0 || dim > maxDimension)
    throw std::invalid_argument(
        "CPU propagation supports registers with one to four levels");
  const Size size = dim * dim;
  if (hamiltonian.size() != size || jumps.size() % size || drives.size() % size)
    throw std::invalid_argument(
        "CPU propagation operators do not match the register dimension");
  if (!finiteMatrix(hamiltonian) || !finiteMatrix(jumps) ||
      !finiteMatrix(drives))
    throw std::invalid_argument("CPU propagation operators must be finite");
  staticTerm = commutator(dim, hamiltonian);
  for (Size offset = 0; offset < jumps.size(); offset += size)
    addDissipator(dim, staticTerm, jumps.subspan(offset, size));
  for (Size offset = 0; offset < drives.size(); offset += size)
    driveTerms.push_back(commutator(dim, drives.subspan(offset, size)));
  verifyResult(staticTerm);
  for (const auto &term : driveTerms)
    verifyResult(term);
}

DenseMatrix
CpuPropagator::constantMap(double duration,
                           std::span<const double> amplitudes) const {
  checkTime(duration);
  if (!amplitudes.empty() && amplitudes.size() != driveCount())
    throw std::invalid_argument(
        "CPU propagation requires one coefficient per drive");
  DenseMatrix generator = staticTerm;
  for (Size drive = 0; drive < amplitudes.size(); ++drive) {
    if (!std::isfinite(amplitudes[drive]))
      throw std::invalid_argument(
          "CPU propagation drive coefficients must be finite");
    addScaled(generator, driveTerms[drive], amplitudes[drive]);
  }
  const Size size = dim * dim;
  if (duration == 0.0)
    return identity(size);
  for (Complex &value : generator)
    value *= duration;
  return exponential(size, std::move(generator));
}

DenseMatrix CpuPropagator::rk4Map(double step, Size stepCount,
                                  std::span<const double> coefficients) const {
  checkTime(step);
  if (stepCount > std::numeric_limits<Size>::max() / 3)
    throw std::invalid_argument(
        "CPU propagation has too many integration steps");
  const Size samples = stepCount * 3;
  if ((samples && driveCount() > std::numeric_limits<Size>::max() / samples) ||
      coefficients.size() != driveCount() * samples)
    throw std::invalid_argument(
        "CPU propagation sample table does not match its drives and steps");
  if (!std::ranges::all_of(coefficients,
                           [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument(
        "CPU propagation drive coefficients must be finite");
  const Size size = dim * dim;
  const DenseMatrix ident = identity(size);
  if (step == 0.0 || stepCount == 0)
    return ident;

  auto generator = [&](Size time) {
    DenseMatrix result = staticTerm;
    for (Size drive = 0; drive < driveCount(); ++drive)
      addScaled(result, driveTerms[drive],
                coefficients[drive * samples + time]);
    return result;
  };
  DenseMatrix total;
  for (Size offset = 0; offset < stepCount;) {
    const Size count = std::min(stepsPerChunk, stepCount - offset);
    std::vector<DenseMatrix> maps;
    maps.reserve(count);
    for (Size i = 0; i < count; ++i) {
      const Size start = (offset + i) * 3;
      maps.push_back(oneStep(size, ident, generator(start),
                             generator(start + 1), generator(start + 2), step));
    }
    // A later step acts on the left. Pairwise products match the reference
    // composition and the work of the chunk bounds memory.
    while (maps.size() > 1) {
      const Size half = maps.size() / 2;
      for (Size index = 0; index < half; ++index)
        maps[index] = multiply(size, maps[2 * index + 1], maps[2 * index]);
      if (maps.size() % 2)
        maps[half] = std::move(maps.back());
      maps.resize(half + maps.size() % 2);
    }
    total = total.empty() ? std::move(maps.front())
                          : multiply(size, maps.front(), total);
    offset += count;
  }
  verifyResult(total);
  return total;
}

DenseMatrix CpuPropagator::apply(View map, View density) const {
  const Size size = dim * dim;
  if (map.size() != size * size || density.size() != size)
    throw std::invalid_argument(
        "CPU propagation state and map must match the register dimension");
  DenseMatrix result(size);
  for (Size row = 0; row < size; ++row)
    for (Size column = 0; column < size; ++column)
      result[row] += map[row * size + column] * density[column];
  verifyResult(result);
  return result;
}

Complex CpuPropagator::expectation(View observable, View density) const {
  const Size size = dim * dim;
  if (observable.size() != size || density.size() != size)
    throw std::invalid_argument(
        "CPU expectation operands must match the register dimension");
  Complex result{};
  for (Size row = 0; row < dim; ++row)
    for (Size column = 0; column < dim; ++column)
      result += observable[row * dim + column] * density[column * dim + row];
  if (!finite(result))
    throw std::invalid_argument("CPU expectation produced a non-finite result");
  return result;
}
