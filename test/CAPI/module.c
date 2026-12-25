// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: %cqp_capi_module_test | FileCheck %s

#include "cudaq-pulse-c/cudaq_pulse.h"

#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

struct reads {
  cqp_module first;
  cqp_module second;
};

static void read_ir(cqp_module module) {
  cqp_buffer ir = {0};
  assert(cqp_module_print(module, CQP_IR_PULSE, &ir) == CQP_OK);
  assert(ir.data != NULL && ir.size > 0);
  assert(strstr((const char *)ir.data, "func.func") != NULL);
  cqp_buffer_free(ir);
}

static void *read_modules(void *data) {
  const struct reads *modules = data;
  for (int i = 0; i < 8; ++i) {
    read_ir(modules->first);
    read_ir(modules->second);
  }
  return NULL;
}

static void check_modules(void) {
  cqp_context context = NULL;
  cqp_module first = NULL, second = NULL, loaded = NULL;
  assert(cqp_context_acquire(&context) == CQP_OK);

  cqp_build_inputs inputs = {0};
  inputs.size = sizeof(inputs);
  inputs.schema_major = CQP_PACKED_SCHEMA_MAJOR + 1;
  inputs.schema_minor = CQP_PACKED_SCHEMA_MINOR;
  inputs.clock_ghz = 2.0;
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &first) ==
         CQP_ERR_ABI);
  assert(first == NULL && cqp_last_error()->status == CQP_ERR_ABI);
  assert(cqp_last_error()->message != NULL);

  inputs.schema_major = CQP_PACKED_SCHEMA_MAJOR;
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &first) == CQP_OK);
  inputs.name = "second";
  assert(cqp_module_build_packed(context, NULL, 0, &inputs, &second) == CQP_OK);
  cqp_context_release(context);

  struct reads left = {first, second};
  struct reads right = {second, first};
  pthread_t threads[2];
  assert(pthread_create(&threads[0], NULL, read_modules, &left) == 0);
  assert(pthread_create(&threads[1], NULL, read_modules, &right) == 0);
  assert(pthread_join(threads[0], NULL) == 0);
  assert(pthread_join(threads[1], NULL) == 0);

  cqp_schedule_options schedule = {0};
  schedule.size = sizeof(schedule);
  schedule.policy = "asap";
  schedule.max_drives = 4;
  schedule.max_readouts = 2;
  assert(cqp_module_schedule(first, &schedule) == CQP_OK);
  cqp_event_table events = {0};
  events.size = sizeof(events);
  assert(cqp_module_events(first, 100, &events) == CQP_OK);
  assert(events.root_end == 0);
  cqp_buffer_free(events.storage);

  cqp_buffer bytecode = {0};
  assert(cqp_module_serialize(first, &bytecode) == CQP_OK);
  assert(cqp_module_read(bytecode.data, bytecode.size, NULL, &loaded) ==
         CQP_OK);
  cqp_buffer_free(bytecode);
  read_ir(loaded);
  cqp_module_free(loaded);
  cqp_module_free(second);
  cqp_module_free(first);
}

static void check_wire(void) {
  cqp_wire_descriptor arg = {"f64", 3};
  cqp_classical_schema schema = {0};
  schema.size = sizeof(schema);
  assert(cqp_classical_schema_build(&arg, 1, NULL, 0, &schema) == CQP_OK);
  uint32_t key = 0;
  assert(cqp_dispatch_key("verify", 6, &key) == CQP_OK);

  double value = 1.25, unpacked = 0.0;
  cqp_wire_value field = {&value, 1};
  cqp_buffer payload = {0};
  assert(cqp_wire_pack_payload(&schema, CQP_WIRE_ARGUMENTS, &field, 1,
                               &payload) == CQP_OK);
  const unsigned char exact[] = {0, 0, 0, 0, 0, 0, 0xf4, 0x3f};
  assert(payload.size == sizeof(exact));
  assert(memcmp(payload.data, exact, sizeof(exact)) == 0);

  cqp_wire_packet request = {0};
  request.size = sizeof(request);
  request.dispatch_key = key;
  request.request_id = 42;
  request.payload = payload.data;
  request.payload_size = payload.size;
  cqp_buffer encoded = {0};
  assert(cqp_wire_encode_request(&request, &encoded) == CQP_OK);
  cqp_wire_packet decoded = {0};
  decoded.size = sizeof(decoded);
  assert(cqp_wire_decode_request(encoded.data, encoded.size, &key, &decoded) ==
         CQP_OK);
  assert(decoded.request_id == 42 && decoded.dispatch_key == key);
  cqp_wire_output destination = {&unpacked, 1};
  assert(cqp_wire_unpack_payload(&schema, CQP_WIRE_ARGUMENTS, decoded.payload,
                                 decoded.payload_size, &destination,
                                 1) == CQP_OK);
  assert(unpacked == value);
  cqp_buffer_free(encoded);
  cqp_buffer_free(payload);
}

int main(void) {
  check_modules();
  check_wire();
  puts("Module and classical wire checks passed");
  // CHECK: Module and classical wire checks passed
  return 0;
}
