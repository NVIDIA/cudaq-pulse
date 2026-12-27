// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/gpu.h"

#include "GpuRuntime.h"
#include "Status.h"

#include <atomic>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unistd.h>
#include <utility>

using namespace cudaq_pulse;

namespace {

std::atomic<pid_t> cudaProcess = 0;

template <typename F>
F requiredSymbol(const RuntimeLibraries &libraries, const char *name) {
  auto *symbol = libraries.lookup(name);
  if (!symbol)
    throw std::runtime_error(std::string("GPU runtime does not export ") +
                             name);
  return reinterpret_cast<F>(symbol);
}

std::string runtimePath(const cqp_gpu_runtime_options &options) {
  if (options.library && options.library[0])
    return options.library;
  if (const char *path = std::getenv("CUDM_RUNTIME_LIB"); path && path[0])
    return path;
  constexpr bool cuda12 =
#ifdef CQP_BUILT_CUDA12
      true;
#else
      false;
#endif
  constexpr bool cuda13 =
#ifdef CQP_BUILT_CUDA13
      true;
#else
      false;
#endif
  if (!cuda12 && !cuda13)
    return {};
  if (const char *major = std::getenv("CUDAQ_PULSE_CUDA"); major && major[0]) {
    if (std::string_view(major) == "12" && cuda12)
      return "libcudm-runtime-cu12.so";
    if (std::string_view(major) == "13" && cuda13)
      return "libcudm-runtime-cu13.so";
    throw std::runtime_error(
        "CUDAQ_PULSE_CUDA must select a CUDA major built into this package");
  }
  if (cuda12 == cuda13)
    throw std::runtime_error(
        "select one CUDA runtime with CUDAQ_PULSE_CUDA or CUDM_RUNTIME_LIB");
  return cuda12 ? "libcudm-runtime-cu12.so" : "libcudm-runtime-cu13.so";
}

bool inheritedCuda() {
  const auto process = cudaProcess.load(std::memory_order_relaxed);
  return process != 0 && process != getpid();
}

} // namespace

cqp_gpu_runtime_s::cqp_gpu_runtime_s(std::vector<std::string> paths)
    : paths(std::move(paths)), libraries(this->paths), owner(getpid()),
      version(
          requiredSymbol<decltype(version)>(libraries, "cudm_runtime_version")),
      setInitial(requiredSymbol<decltype(setInitial)>(
          libraries, "cudm_set_initial_state")),
      resultSize(requiredSymbol<decltype(resultSize)>(libraries,
                                                      "cudm_last_result_size")),
      copyResult(requiredSymbol<decltype(copyResult)>(libraries,
                                                      "cudm_last_result_copy")),
      lastError(requiredSymbol<decltype(lastError)>(
          libraries, "cudm_last_error_message")) {}

void cqp_gpu_runtime_s::checkProcess() const {
  if (owner != getpid())
    throw std::runtime_error("GPU execution is unavailable after a fork from "
                             "an initialized CUDA process");
}

std::string cqp_gpu_runtime_s::errorMessage() const {
  const char *message = lastError();
  return message && message[0] ? message : "unknown cuDensityMat error";
}

cqp_status cqp_gpu_runtime_load(const cqp_gpu_runtime_options *options,
                                cqp_gpu_runtime *out,
                                cqp_gpu_runtime_info *info) {
  const auto status = capi::protect([&] {
    if (!out || !info)
      throw InvalidValue(
          "GPU runtime load needs an output handle and runtime info");
    *out = nullptr;
    if (info->size < sizeof(*info))
      throw capi::AbiError(
          "GPU runtime info is smaller than this ABI requires");
    *info = {sizeof(*info), CQP_GPU_RUNTIME_OK, 0, 0};
    const cqp_gpu_runtime_options defaults{sizeof(cqp_gpu_runtime_options),
                                           CQP_GPU_RUNTIME_OPTIONS_VERSION,
                                           nullptr,
                                           nullptr,
                                           0,
                                           0};
    if (!options)
      options = &defaults;
    if (options->size < sizeof(*options) ||
        options->version != CQP_GPU_RUNTIME_OPTIONS_VERSION)
      throw capi::AbiError("unsupported GPU runtime options layout");

    if (inheritedCuda()) {
      info->problem = CQP_GPU_DEVICE_UNAVAILABLE;
      throw std::runtime_error("GPU execution is unavailable after a fork from "
                               "an initialized CUDA process");
    }
    info->problem = CQP_GPU_RUNTIME_LOAD_FAILED;
    auto path = runtimePath(*options);
    if (path.empty()) {
      info->problem = CQP_GPU_SUPPORT_NOT_BUILT;
      throw Unsupported("this build has no GPU runtime; specify a CUDA runtime "
                        "or rebuild with GPU support");
    }
    if (options->expected_cudensitymat_abi < 0 ||
        (options->dependency_count && !options->dependencies) ||
        options->dependency_count >=
            std::numeric_limits<ptrdiff_t>::max() / sizeof(const char *))
      throw InvalidValue(
          "GPU runtime options contain an invalid dependency list or version");
    std::vector<std::string> paths;
    paths.reserve(options->dependency_count + 1);
    for (size_t i = 0; i < options->dependency_count; ++i) {
      if (!options->dependencies[i] || !options->dependencies[i][0])
        throw InvalidValue("GPU runtime dependency path must be provided");
      paths.emplace_back(options->dependencies[i]);
    }
    paths.push_back(std::move(path));
    auto runtime = std::make_unique<cqp_gpu_runtime_s>(std::move(paths));
    const int64_t version = runtime->version();
    if (version <= 0)
      throw std::runtime_error(
          "GPU runtime returned an invalid cuDensityMat version");
    const int64_t expected = options->expected_cudensitymat_abi;
    const int64_t unit = expected >= 10000 ? 10000 : 100;
    if (expected && version / unit != expected / unit)
      throw std::runtime_error(
          "installed cuDensityMat version does not match the requested ABI");
    const auto getCount = requiredSymbol<int (*)(int *)>(runtime->libraries,
                                                         "cudaGetDeviceCount");
    const auto getError = requiredSymbol<const char *(*)(int)>(
        runtime->libraries, "cudaGetErrorString");
    cudaProcess.store(getpid(), std::memory_order_relaxed);
    info->problem = CQP_GPU_DEVICE_UNAVAILABLE;
    int devices = 0;
    const int status = getCount(&devices);
    if (status || devices <= 0) {
      const char *reason = status ? getError(status) : nullptr;
      throw std::runtime_error(
          std::string("no usable NVIDIA device: ") +
          (reason ? reason : "CUDA reported zero devices"));
    }
    *info = {sizeof(*info), CQP_GPU_RUNTIME_OK, devices, version};
    *out = runtime.release();
  });
  if (status == CQP_ERR_INTERNAL && info && info->size >= sizeof(*info) &&
      info->problem != CQP_GPU_RUNTIME_OK)
    return capi::setError(CQP_ERR_EXECUTION, capi::lastError()->message);
  return status;
}

void cqp_gpu_runtime_free(cqp_gpu_runtime runtime) {
  capi::resetError();
  // A child must avoid running a CUDA library destructor inherited from its
  // parent.
  if (runtime && runtime->owner == getpid())
    delete runtime;
}
