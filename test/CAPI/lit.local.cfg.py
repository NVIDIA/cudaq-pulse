# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

config.suffixes = [".c"]
if not config.cudaq_pulse_capi_test:
    config.unsupported = True
config.substitutions.append(("%cqp_capi_test", f'"{config.cudaq_pulse_capi_test}"'))
config.substitutions.append(("%cqp_capi_module_test", f'"{config.cudaq_pulse_capi_module_test}"'))
