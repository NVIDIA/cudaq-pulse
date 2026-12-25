// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_CORE_CPUOPERATOREVOLUTION_H
#define CUDAQ_PULSE_CORE_CPUOPERATOREVOLUTION_H

#include "CpuPropagator.h"
#include "OperatorProgram.h"

namespace cudaq_pulse::simulation {

inline constexpr std::size_t maxScheduledCpuDimension = 64;

std::size_t cpuDimension(const OperatorProgram &program);

/// Evolve the density over one lowered Pulse interval. The QOp lowering
/// chooses its measurement path before this call. Empty input starts in the
/// register's ground state.
DenseMatrix evolveCpu(const OperatorProgram &program,
                      std::span<const Complex> initial);

} // namespace cudaq_pulse::simulation

#endif // CUDAQ_PULSE_CORE_CPUOPERATOREVOLUTION_H
