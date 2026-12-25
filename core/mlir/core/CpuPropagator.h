// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved. SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CPUPROPAGATOR_H
#define CUDAQ_PULSE_CORE_CPUPROPAGATOR_H

#include <complex>
#include <cstddef>
#include <span>
#include <vector>

namespace cudaq_pulse::simulation {

using Complex = std::complex<double>;
using DenseMatrix = std::vector<Complex>;

/// A Lindblad propagator for a small register with at most four levels.
/// Operators and density matrices are stored in row-major order. Time in the
/// caller's intervals is reciprocal to the supplied Hamiltonian and rates.
class CpuPropagator {
public:
  static constexpr std::size_t maxDimension = 4;

  /// Each operator has dimension squared elements; jumps and drives contain
  /// zero or more consecutive operators.
  CpuPropagator(std::size_t dimension, std::span<const Complex> hamiltonian,
                std::span<const Complex> jumps,
                std::span<const Complex> drives);

  std::size_t dimension() const { return dim; }
  std::size_t driveCount() const { return driveTerms.size(); }

  /// Exponentiate a constant Lindbladian. Empty amplitudes use the static
  /// Hamiltonian alone.
  DenseMatrix constantMap(double duration,
                          std::span<const double> amplitudes = {}) const;

  /// Compose RK4 maps at times start, middle, end of each step. Coefficients
  /// are laid out as driveCount() by stepCount by 3 in row-major order.
  DenseMatrix rk4Map(double step, std::size_t stepCount,
                     std::span<const double> coefficients) const;

  /// Apply a density-matrix superoperator to one state.
  DenseMatrix apply(std::span<const Complex> map,
                    std::span<const Complex> density) const;

  /// Compute the complex trace of observable times density.
  Complex expectation(std::span<const Complex> observable,
                      std::span<const Complex> density) const;

private:
  std::size_t dim;
  DenseMatrix staticTerm;
  std::vector<DenseMatrix> driveTerms;
};

} // namespace cudaq_pulse::simulation

#endif // CUDAQ_PULSE_CORE_CPUPROPAGATOR_H
