// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CPUOPERATOREVOLUTION_H
#define CUDAQ_PULSE_CORE_CPUOPERATOREVOLUTION_H

#include "CpuPropagator.h"
#include "OperatorProgram.h"

#include <utility>

namespace cudaq_pulse::simulation {

inline constexpr std::size_t maxScheduledCpuDimension = 512;
inline constexpr std::size_t maxScheduledTrajectoryDimension = 2147483647;

std::size_t cpuDimension(const OperatorProgram &program);

/// Optional CPU settings for adaptive integration of shaped drives.
struct CpuAccuracy {
  double tolerancePerNs = 0.0;
  double maximumStepNs = 0.0;
  double cycleNs = 0.0;
  bool adaptiveLarge = false;
};

/// Evolve the density over one lowered Pulse interval. The QOp lowering
/// chooses its measurement path before this call. Empty input starts in the
/// register's ground state.
DenseMatrix evolveCpu(const OperatorProgram &program,
                      std::span<const Complex> initial,
                      CpuAccuracy accuracy = {});

std::size_t cpuTrajectoryDimension(const OperatorProgram &program);

/// Carry the unnormalized no-jump state and its threshold into the next
/// interval. The random state is independent for each trajectory.
DenseMatrix evolveCpuTrajectory(const OperatorProgram &program,
                                std::span<const Complex> initial,
                                double &threshold, uint64_t &random);

/// Integrate each first-jump channel's probability from a pure state.
std::vector<double> cpuTrajectoryFirstJumps(const OperatorProgram &program,
                                            std::span<const Complex> initial);

/// Logical mode indices of a storage and its eliminated buffer.
using CatEliminationPair = std::pair<int64_t, int64_t>;

std::size_t
cpuEliminatedCatDimension(const OperatorProgram &program,
                          std::span<const CatEliminationPair> pairs);

DenseMatrix evolveCpuEliminatedCat(const OperatorProgram &program,
                                   std::span<const Complex> initial,
                                   std::span<const CatEliminationPair> pairs,
                                   double cycleNs, bool explicitSteps);

} // namespace cudaq_pulse::simulation

#endif // CUDAQ_PULSE_CORE_CPUOPERATOREVOLUTION_H
