// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Status.h"

#include <string>

namespace cudaq_pulse::capi {
namespace {
thread_local cqp_error error{sizeof(cqp_error), CQP_OK, CQP_CODE_NONE, -1,
                             nullptr};
thread_local std::string message;
} // namespace

void resetError() noexcept {
  error = {sizeof(cqp_error), CQP_OK, CQP_CODE_NONE, -1, nullptr};
}

const cqp_error *lastError() noexcept { return &error; }

cqp_status setError(cqp_status status, const char *text, cqp_error_code code,
                    int64_t packedWord) noexcept {
  try {
    message = text;
    text = message.c_str();
  } catch (...) {
    text = "could not keep the CUDA-Q Pulse error message";
  }
  error = {sizeof(cqp_error), status, code, packedWord, text};
  return status;
}

cqp_error_code packedCode(PackedFailure failure) noexcept {
  switch (failure) {
  case PackedFailure::WrongArgument:
    return CQP_CODE_WRONG_ARGUMENT;
  case PackedFailure::InvalidWaveform:
    return CQP_CODE_INVALID_WAVEFORM;
  case PackedFailure::Calibration:
    return CQP_CODE_CALIBRATION;
  case PackedFailure::LimitExceeded:
    return CQP_CODE_LIMIT_EXCEEDED;
  }
  return CQP_CODE_OTHER;
}
} // namespace cudaq_pulse::capi
