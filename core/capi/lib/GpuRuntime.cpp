// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/gpu.h"

#include "AbiSize.h"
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

constexpr char kForkedCudaMessage[] =
    "This process was forked from one that had already initialized CUDA, and "
    "CUDA cannot be used in a forked child. Start GPU workers with "
    "multiprocessing's 'spawn' or 'forkserver' method "
    "(multiprocessing.get_context('spawn')), or fork before the first GPU "
    "simulation.";

template <typename F>
F requiredSymbol(const RuntimeLibraries &libraries, const char *name) {
  auto *symbol = libraries.lookup(name);
  if (!symbol)
    throw std::runtime_error(std::string("GPU runtime does not export ") +
                             name);
  return reinterpret_cast<F>(symbol);
}

struct SelectedRuntime {
  std::string path;
  int32_t cudaMajor = 0;
};

int32_t configuredCudaMajor(const char *value) {
  if (value == nullptr)
    return 0;
  const std::string_view major(value);
  if (major == "12")
    return 12;
  if (major == "13")
    return 13;
  return 0;
}

SelectedRuntime selectRuntime(const cqp_gpu_runtime_options &options) {
  if (options.library && options.library[0])
    return {options.library};
  const char *forced = std::getenv("CUDAQ_PULSE_CUDA");
  if (const char *path = std::getenv("CUDM_RUNTIME_LIB"); path && path[0])
    return {path, configuredCudaMajor(forced)};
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
  if (forced && forced[0]) {
    const auto major = configuredCudaMajor(forced);
    if (major == 12 && cuda12)
      return {"libcudm-runtime-cu12.so", 12};
    if (major == 13 && cuda13)
      return {"libcudm-runtime-cu13.so", 13};
    throw std::runtime_error(
        "CUDAQ_PULSE_CUDA must select a CUDA major built into this package");
  }
  if (cuda12 == cuda13)
    throw std::runtime_error(
        "select one CUDA runtime with CUDAQ_PULSE_CUDA or CUDM_RUNTIME_LIB");
  return cuda12 ? SelectedRuntime{"libcudm-runtime-cu12.so", 12}
                : SelectedRuntime{"libcudm-runtime-cu13.so", 13};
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

bool cqp_gpu_runtime_s::inOwnerProcess() const noexcept {
  return owner == getpid();
}

void cqp_gpu_runtime_s::checkProcess() const {
  if (!inOwnerProcess())
    throw std::runtime_error(kForkedCudaMessage);
}

std::string cqp_gpu_runtime_s::errorMessage() const {
  const char *message = lastError();
  return message && message[0] ? message : "unknown cuDensityMat error";
}

cqp_status cqp_gpu_runtime_load(const cqp_gpu_runtime_options *options,
                                cqp_gpu_runtime *out,
                                cqp_gpu_runtime_info *info) {
  constexpr size_t minimum =
      CQP_ABI_SIZE_THROUGH(cqp_gpu_runtime_info, cudensitymat_version);
  const auto status = capi::protect([&] {
    if (!out || !info)
      throw InvalidValue(
          "GPU runtime load needs an output handle and runtime info");
    *out = nullptr;
    const size_t capacity = info->size;
    if (capacity < minimum)
      throw capi::AbiError(
          "GPU runtime info is smaller than this ABI requires");
    const size_t written = std::min(capacity, sizeof(*info));
    capi::storeSizedOutput<minimum>(
        info,
        cqp_gpu_runtime_info{written, CQP_GPU_RUNTIME_OK, 0, 0, nullptr, 0},
        capacity);
    const cqp_gpu_runtime_options defaults{sizeof(cqp_gpu_runtime_options),
                                           CQP_GPU_RUNTIME_OPTIONS_VERSION,
                                           nullptr,
                                           nullptr,
                                           0,
                                           0};
    if (!options)
      options = &defaults;
    if (options->size < CQP_ABI_SIZE_THROUGH(cqp_gpu_runtime_options,
                                             expected_cudensitymat_abi) ||
        options->version != CQP_GPU_RUNTIME_OPTIONS_VERSION)
      throw capi::AbiError("unsupported GPU runtime options layout");

    if (inheritedCuda()) {
      info->problem = CQP_GPU_DEVICE_UNAVAILABLE;
      throw std::runtime_error(kForkedCudaMessage);
    }
    info->problem = CQP_GPU_RUNTIME_LOAD_FAILED;
    auto [path, cudaMajor] = selectRuntime(*options);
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
    if (status != 0) {
      const char *reason = getError(status);
      throw std::runtime_error(
          "The cudaq-pulse GPU runtime (" + runtime->paths.back() +
          ") loaded, but CUDA reports no usable device: cudaGetDeviceCount "
          "returned error " +
          std::to_string(status) + " (" +
          (reason && reason[0] ? reason : "unknown") +
          "). Check the NVIDIA driver and CUDA_VISIBLE_DEVICES.");
    }
    if (devices <= 0) {
      throw std::runtime_error(
          "The cudaq-pulse GPU runtime (" + runtime->paths.back() +
          ") loaded, but CUDA reports zero devices. Check the NVIDIA driver "
          "and CUDA_VISIBLE_DEVICES.");
    }
    capi::storeSizedOutput<minimum>(
        info,
        cqp_gpu_runtime_info{written, CQP_GPU_RUNTIME_OK, devices, version,
                             runtime->paths.back().c_str(), cudaMajor},
        capacity);
    *out = runtime.release();
  });
  if (status == CQP_ERR_INTERNAL && info && info->size >= minimum &&
      info->problem != CQP_GPU_RUNTIME_OK)
    return capi::setError(CQP_ERR_EXECUTION, capi::lastError()->message);
  return status;
}

void cqp_gpu_runtime_free(cqp_gpu_runtime runtime) {
  capi::resetError();
  // A child must avoid running a CUDA library destructor inherited from its
  // parent.
  if (runtime && runtime->inOwnerProcess())
    delete runtime;
}

cqp_status cqp_gpu_runtime_lookup_symbol(cqp_gpu_runtime runtime,
                                         const char *name, void **out) {
  capi::resetError();
  if (!out)
    return capi::setError(CQP_ERR_INVALID_VALUE,
                          "GPU runtime symbol lookup requires an output");
  *out = nullptr;
  if (!runtime || !name || !name[0])
    return capi::setError(CQP_ERR_INVALID_VALUE,
                          "GPU runtime symbol lookup requires a runtime and a "
                          "non-empty symbol name");
  if (!runtime->inOwnerProcess())
    return capi::setError(CQP_ERR_EXECUTION, kForkedCudaMessage, CQP_CODE_NONE);
  *out = runtime->libraries.lookupLast(name);
  if (!*out)
    return capi::setError(CQP_ERR_NOT_FOUND,
                          "the GPU runtime library has no address for the "
                          "requested symbol",
                          CQP_CODE_NONE);
  return CQP_OK;
}
