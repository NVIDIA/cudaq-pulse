// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_CLASSICAL_H
#define CUDAQ_PULSE_C_CLASSICAL_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_CLASSICAL_MAX_ARGS 8
#define CQP_CLASSICAL_MAX_RESULTS 4
#define CQP_CLASSICAL_SCHEMA_VERSION 1U
#define CQP_CLASSICAL_OP_COUNT 12

#define CQP_WIRE_UINT8 0x10
#define CQP_WIRE_INT32 0x11
#define CQP_WIRE_INT64 0x12
#define CQP_WIRE_FLOAT32 0x13
#define CQP_WIRE_FLOAT64 0x14
#define CQP_WIRE_ARRAY_UINT8 0x20
#define CQP_WIRE_ARRAY_INT32 0x21
#define CQP_WIRE_ARRAY_FLOAT32 0x22
#define CQP_WIRE_ARRAY_FLOAT64 0x23
#define CQP_WIRE_BIT_PACKED 0x30
#define CQP_WIRE_ARGUMENTS 0
#define CQP_WIRE_RESULTS 1

typedef struct {
  const char *data;
  size_t size;
} cqp_wire_descriptor;

typedef struct {
  uint8_t type_id;
  uint8_t reserved[3];
  uint32_t size_bytes;
  uint32_t num_elements;
} cqp_wire_type;

typedef struct {
  size_t size;
  uint32_t version;
  uint8_t arg_count;
  uint8_t result_count;
  cqp_wire_type args[CQP_CLASSICAL_MAX_ARGS];
  cqp_wire_type results[CQP_CLASSICAL_MAX_RESULTS];
} cqp_classical_schema;

typedef struct {
  const void *data;
  size_t count;
} cqp_wire_value;

typedef struct {
  void *data;
  size_t count;
} cqp_wire_output;

typedef struct {
  size_t size;
  uint32_t dispatch_key;
  int32_t status;
  uint32_t request_id;
  uint64_t timestamp;
  const void *payload;
  size_t payload_size;
} cqp_wire_packet;

/* Counts and costs are ordered add, mul, div, compare, branch, load, convert,
 * popcount, sqrt, exp, log, trig. Cycle costs include a final loop cost.
 * Counts include one add and branch per iteration. Payload bytes exclude
 * wire headers. has_loops and supports_loops must be 0 or 1. */
typedef struct {
  size_t size;
  uint64_t counts[CQP_CLASSICAL_OP_COUNT];
  uint64_t cycles[CQP_CLASSICAL_OP_COUNT + 1];
  uint64_t iterations;
  uint64_t stored_ops;
  uint64_t unrolled_ops;
  uint64_t locals;
  uint64_t argument_bytes;
  uint64_t result_bytes;
  uint8_t has_loops;
  uint8_t supports_loops;
} cqp_classical_cost_input;

typedef struct {
  size_t size;
  uint64_t operations;
  uint64_t state_bytes_low;
  uint64_t state_bytes_high;
  uint64_t cycles_low;
  uint64_t cycles_high;
  uint8_t unrolled;
} cqp_classical_cost_metrics;

/* Set input->size and out->size. Malformed counts return an invalid-value
 * status. Cycle totals above 128 bits return an unsupported status. */
CQP_API cqp_status cqp_evaluate_classical_cost(
    const cqp_classical_cost_input *input, cqp_classical_cost_metrics *out);

/* The dispatch key of a compiled name given as UTF-8 bytes. */
CQP_API cqp_status cqp_dispatch_key(const char *name, size_t name_size,
                                    uint32_t *out);

/* Set out->size. Descriptors use the frontend spelling, such as f64,
 * i32[6], bits:128, levels:4 and iq:2. */
CQP_API cqp_status
cqp_classical_schema_build(const cqp_wire_descriptor *args, size_t arg_count,
                           const cqp_wire_descriptor *results,
                           size_t result_count, cqp_classical_schema *out);

/* Fields use the native scalar type for their descriptor and have exactly
 * num_elements entries. Bits are one uint8_t per bit in fields and packed
 * least significant bit first on the wire. IQ fields use interleaved
 * float values. Unpacking requires output fields disjoint from each
 * other and the packed payload. Release packed results with
 * cqp_buffer_free. */
CQP_API cqp_status cqp_wire_pack_payload(const cqp_classical_schema *schema,
                                         uint8_t part,
                                         const cqp_wire_value *fields,
                                         size_t field_count, cqp_buffer *out);
CQP_API cqp_status cqp_wire_unpack_payload(const cqp_classical_schema *schema,
                                           uint8_t part, const void *payload,
                                           size_t payload_size,
                                           const cqp_wire_output *fields,
                                           size_t field_count);

/* Request uses dispatch_key and response uses status. Set packet->size.
 * Encoding takes an already packed payload and returns an owned frame.
 * Decoding accepts a padded slot and borrows its payload. */
CQP_API cqp_status cqp_wire_encode_request(const cqp_wire_packet *packet,
                                           cqp_buffer *out);
CQP_API cqp_status cqp_wire_encode_response(const cqp_wire_packet *packet,
                                            cqp_buffer *out);
CQP_API cqp_status cqp_wire_decode_request(const void *slot, size_t slot_size,
                                           const uint32_t *expected_key,
                                           cqp_wire_packet *out);
CQP_API cqp_status cqp_wire_decode_response(const void *slot, size_t slot_size,
                                            cqp_wire_packet *out);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_CLASSICAL_H */
