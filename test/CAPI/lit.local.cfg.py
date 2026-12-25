# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

config.suffixes = [".c"]
lib_dir = config.cudaq_pulse_capi_lib_dir
if not lib_dir:
    config.unsupported = True

include_dir = os.path.join(config.cudaq_pulse_src_root, "core", "capi", "include")
flags = f'-Wall -Wextra -Werror -pedantic -I"{include_dir}"'
config.substitutions.extend(
    [
        ("%cqp_cc", f'"{config.cudaq_pulse_cc}" -std=c11 {flags}'),
        ("%cqp_cxx", f'"{config.cudaq_pulse_cxx}" -x c++ -std=c++20 {flags}'),
        ("%cqp_link", f'-L"{lib_dir}" -Wl,-rpath,"{lib_dir}" -lcudaq_pulse_c -pthread'),
    ]
)
