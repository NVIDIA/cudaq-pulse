// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_BROWSER_EVENTS_H
#define CUDAQ_PULSE_C_BROWSER_EVENTS_H

#include "EventWalk.h"
#include "cudaq-pulse-c/walk.h"

namespace cudaq_pulse {

// Read the existing event table and its broadcast lines in a single walk.
cqp_status browserModuleEvents(cqp_module module, int64_t inlineLimit,
                               cqp_event_table *out,
                               BroadcastEventLines &broadcastLines);

} // namespace cudaq_pulse

#endif // CUDAQ_PULSE_C_BROWSER_EVENTS_H
