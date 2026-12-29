// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/simulate.h"

#include "AbiSize.h"
#include "CpuPropagator.h"
#include "Status.h"

#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

using cudaq_pulse::simulation::CpuPropagator;
using cudaq_pulse::simulation::DenseMatrix;

namespace {
template <typename T>
std::span<const T> input(const T *data, size_t count, const char *name) {
  if (!count)
    return {};
  if (!data || count > std::numeric_limits<ptrdiff_t>::max() / sizeof(T))
    throw std::invalid_argument(std::string("CPU simulation has an invalid ") +
                                name + " span");
  return {data, count};
}

DenseMatrix matrix(cqp_span_complex_f64 span, const char *name) {
  DenseMatrix result;
  const auto data = input(span.data, span.size, name);
  result.reserve(data.size());
  for (const auto &[real, imaginary] : data)
    result.emplace_back(real, imaginary);
  return result;
}
} // namespace

static_assert(CQP_CPU_MAX_DIMENSION == CpuPropagator::maxDimension);

cqp_status cqp_simulate_cpu(const cqp_cpu_simulation *inputs,
                            cqp_complex_f64 *result, size_t result_count) {
  return cudaq_pulse::capi::protect([&] {
    if (!inputs)
      throw std::invalid_argument("CPU simulation inputs must be provided");
    if (inputs->size <
            CQP_ABI_SIZE_THROUGH(cqp_cpu_simulation, interval_count) ||
        inputs->version != CQP_CPU_SIMULATION_VERSION)
      throw cudaq_pulse::capi::AbiError(
          "unsupported CPU simulation input layout");
    const size_t dim = inputs->dimension;
    if (!dim || dim > CQP_CPU_MAX_DIMENSION)
      throw std::invalid_argument(
          "CPU simulation supports registers with one to four levels");
    if (!result || result_count < dim * dim)
      throw std::invalid_argument("CPU simulation result span is too small");
    if (inputs->initial_density.size != dim * dim)
      throw std::invalid_argument("CPU simulation requires one density matrix");

    DenseMatrix state = matrix(inputs->initial_density, "initial density");
    for (const auto value : state)
      if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
        throw std::invalid_argument(
            "CPU simulation initial density must be finite");
    const CpuPropagator propagator(
        dim, matrix(inputs->hamiltonian, "Hamiltonian"),
        matrix(inputs->collapse_operators, "collapse operator"),
        matrix(inputs->drive_operators, "drive operator"));
    for (const auto &interval :
         input(inputs->intervals, inputs->interval_count, "interval")) {
      auto coefficients = input(interval.coefficients.data,
                                interval.coefficients.size, "coefficient");
      DenseMatrix map;
      switch (interval.kind) {
      case CQP_CPU_CONSTANT:
        if (interval.step_count)
          throw std::invalid_argument(
              "CPU simulation constant interval has a step count");
        map = propagator.constantMap(interval.time_ns, coefficients);
        break;
      case CQP_CPU_SAMPLED:
        map = propagator.rk4Map(interval.time_ns, interval.step_count,
                                coefficients);
        break;
      default:
        throw std::invalid_argument(
            "CPU simulation has an unknown interval kind");
      }
      state = propagator.apply(map, state);
    }
    for (size_t i = 0; i < state.size(); ++i)
      result[i] = {state[i].real(), state[i].imag()};
  });
}
