// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_GPU_H
#define CUDAQ_PULSE_C_GPU_H

#include "simulate.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_GPU_RUNTIME_OPTIONS_VERSION 1U

typedef struct cqp_gpu_runtime_s *cqp_gpu_runtime;

typedef enum {
  CQP_GPU_RUNTIME_OK = 0,
  CQP_GPU_SUPPORT_NOT_BUILT,
  CQP_GPU_RUNTIME_LOAD_FAILED,
  CQP_GPU_DEVICE_UNAVAILABLE
} cqp_gpu_runtime_problem;

typedef struct {
  size_t size;
  uint32_t version;
  /* Optional explicit runtime, ahead of CUDM_RUNTIME_LIB and built defaults. */
  const char *library;
  /* Optional dependency libraries in load order, opened with RTLD_LOCAL. */
  const char *const *dependencies;
  size_t dependency_count;
  /* Expected cuDensityMat major*10000 + minor*100, or zero to accept the
   * runtime's installed cuDensityMat ABI. */
  int64_t expected_cudensitymat_abi;
} cqp_gpu_runtime_options;

typedef struct {
  size_t size;
  cqp_gpu_runtime_problem problem;
  int32_t device_count;
  int64_t cudensitymat_version;
  /* Runtime identifier passed to the platform loader. Borrowed until free. */
  const char *path;
  /* Selected CUDA major, or zero when the runtime's major is unknown. */
  int32_t cuda_major;
} cqp_gpu_runtime_info;

/* A successful runtime is owned by the caller. Initialize info->size. On
 * availability failures the problem class and thread-local diagnostic are set.
 */
CQP_API cqp_status cqp_gpu_runtime_load(const cqp_gpu_runtime_options *options,
                                        cqp_gpu_runtime *out,
                                        cqp_gpu_runtime_info *info);
CQP_API void cqp_gpu_runtime_free(cqp_gpu_runtime runtime);

/* Resolve a symbol in the loaded runtime library's loader scope. The caller
 * supplies a NUL-terminated name and a writable output slot. The returned
 * address is borrowed until cqp_gpu_runtime_free. The caller must use the
 * symbol's actual type and calling convention and use it only in the process
 * that loaded the runtime. On failure, a supplied *out is set to NULL. */
CQP_API cqp_status cqp_gpu_runtime_lookup_symbol(cqp_gpu_runtime runtime,
                                                 const char *name, void **out);

/* Evolve one concrete scheduled Pulse interval on the GPU, returning a
 * row-major density matrix of dimension squared cqp_complex_f64 elements.
 * The input mode and per-carrier options match the CPU path. Free the
 * result with cqp_buffer_free. */
CQP_API cqp_status
cqp_module_simulate_gpu(cqp_gpu_runtime runtime, cqp_module module,
                        const cqp_cpu_program_options *options,
                        cqp_buffer *result, size_t *dimension);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_GPU_H */
