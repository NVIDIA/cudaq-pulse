// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_STATUS_H
#define CUDAQ_PULSE_C_STATUS_H

#include "Errors.h"
#include "cudaq-pulse-c/types.h"
#include "cudaq-pulse/Analysis/DiagnosticCode.h"

#include <stdexcept>
#include <utility>

namespace cudaq_pulse::capi {

struct AbiError : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};

void resetError() noexcept;
const cqp_error *lastError() noexcept;
cqp_status setError(cqp_status status, const char *message,
                    cqp_error_code code = CQP_CODE_OTHER,
                    int64_t packedWord = -1) noexcept;
cqp_error_code packedCode(PackedFailure failure) noexcept;

template <typename F>
cqp_status protect(F &&call) noexcept {
  resetError();
  try {
    std::forward<F>(call)();
    return CQP_OK;
  } catch (const AbiError &error) {
    return setError(CQP_ERR_ABI, error.what());
  } catch (const PackedValueError &error) {
    return setError(CQP_ERR_PACKED, error.what(), packedCode(error.failure),
                    static_cast<int64_t>(error.word));
  } catch (const PassError &error) {
    switch (error.failure) {
    case PassFailure::Other:
      return setError(CQP_ERR_INTERNAL, error.what(), CQP_CODE_OTHER,
                      error.word);
    case PassFailure::Timing:
      return setError(CQP_ERR_TIMING, error.what(), CQP_CODE_TIMING,
                      error.word);
    case PassFailure::ScheduleBlock:
      return setError(CQP_ERR_COMPILATION, error.what(),
                      CQP_CODE_SCHEDULE_BLOCK, error.word);
    case PassFailure::ControlSystem:
      return setError(CQP_ERR_COMPILATION, error.what(),
                      CQP_CODE_CONTROL_SYSTEM, error.word);
    }
    return setError(CQP_ERR_INTERNAL, error.what(), CQP_CODE_OTHER, error.word);
  } catch (const InvalidValue &error) {
    return setError(CQP_ERR_INVALID_VALUE, error.what(),
                    CQP_CODE_WRONG_ARGUMENT);
  } catch (const std::invalid_argument &error) {
    return setError(CQP_ERR_INVALID_VALUE, error.what(),
                    CQP_CODE_WRONG_ARGUMENT);
  } catch (const std::out_of_range &error) {
    return setError(CQP_ERR_INDEX_OUT_OF_RANGE, error.what(),
                    CQP_CODE_WRONG_ARGUMENT);
  } catch (const ProgramLimitError &error) {
    return setError(CQP_ERR_COMPILATION, error.what(), CQP_CODE_LIMIT_EXCEEDED);
  } catch (const ControlSystemAlignmentError &error) {
    return setError(CQP_ERR_CONTROLLER_LIMIT, error.what(),
                    CQP_CODE_CONTROL_SYSTEM);
  } catch (const ControllerLimitError &error) {
    return setError(CQP_ERR_CONTROLLER_LIMIT, error.what(),
                    CQP_CODE_CONTROLLER_LIMIT);
  } catch (const KernelRefused &error) {
    return setError(CQP_ERR_COMPILATION, error.what());
  } catch (const Refused &error) {
    return setError(CQP_ERR_COMPILATION, error.what());
  } catch (const NotSupportedYet &error) {
    return setError(CQP_ERR_UNSUPPORTED, error.what(),
                    CQP_CODE_UNSUPPORTED_CONSTRUCT);
  } catch (const Unsupported &error) {
    return setError(CQP_ERR_UNSUPPORTED, error.what(),
                    CQP_CODE_UNSUPPORTED_CONSTRUCT);
  } catch (const WalkError &error) {
    return setError(CQP_ERR_EXECUTION, error.what(), CQP_CODE_RUNTIME_VALUE);
  } catch (const std::exception &error) {
    return setError(CQP_ERR_INTERNAL, error.what());
  } catch (...) {
    return setError(CQP_ERR_INTERNAL, "unknown C++ exception");
  }
}

} // namespace cudaq_pulse::capi

#endif // CUDAQ_PULSE_C_STATUS_H
