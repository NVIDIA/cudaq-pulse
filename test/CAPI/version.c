// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: %cqp_capi_test | FileCheck %s

#include "cudaq-pulse-c/cudaq_pulse.h"

#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

static void *check_thread(void *context) {
  const cqp_error *const *main_error = (const cqp_error *const *)context;
  const cqp_error *thread_error = cqp_last_error();
  assert(thread_error != *main_error);
  assert(thread_error->status == CQP_OK);
  return NULL;
}

int main(void) {
  uint32_t version = cqp_abi_version();
  assert(version >> 16 == CQP_ABI_MAJOR);
  assert((version & UINT32_C(0xffff)) == CQP_ABI_MINOR);
  printf("ABI: %" PRIu32 ".%" PRIu32 "\n", version >> 16,
         version & UINT32_C(0xffff));
  // CHECK: ABI: {{[0-9]+\.[0-9]+}}

  const char *stamp = cqp_build_stamp();
  assert(stamp != NULL);
  assert(strlen(stamp) == 16);
  printf("Build stamp: %s\n", stamp);
  // CHECK: Build stamp: {{[0-9a-f]{16}$}}

  const cqp_error *error = cqp_last_error();
  assert(error == cqp_last_error());
  assert(error->size == sizeof(*error));
  assert(error->status == CQP_OK);
  assert(error->code == CQP_CODE_NONE);
  assert(error->packed_word == -1);
  assert(error->message == NULL);
  assert(strcmp(cqp_error_code_name(CQP_CODE_WRONG_ARGUMENT),
                "wrong_argument") == 0);
  assert(cqp_error_code_name(UINT32_MAX) == NULL);

  pthread_t thread;
  assert(pthread_create(&thread, NULL, check_thread, &error) == 0);
  assert(pthread_join(thread, NULL) == 0);
  return 0;
}
