// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_LOAD_H
#define CUDAQ_PULSE_C_LOAD_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_LOAD_OPTIONS_VERSION 1U
#define CQP_LOAD_COPY_CALLED_FUNCTIONS 1U

typedef struct {
  const char *data;
  size_t size;
} cqp_load_text;

typedef struct {
  cqp_load_text name;
  cqp_load_text module;
} cqp_load_definition;

typedef struct {
  uint8_t drive;
  uint8_t readout;
} cqp_load_qudit_lines;

typedef struct {
  size_t size;
  uint32_t version;
  cqp_load_text entry;
  const cqp_load_definition *definitions;
  size_t definition_count;
  const cqp_load_qudit_lines *lines;
  size_t line_count;
} cqp_read_options;

#define CQP_LOAD_FLOAT 0U
#define CQP_LOAD_INTEGER 1U
#define CQP_LOAD_WAVEFORM 2U

typedef struct {
  cqp_load_text name;
  uint32_t kind;
  double floating;
  int64_t integer;
  cqp_span_f64 samples;
} cqp_load_value;

typedef struct {
  cqp_load_text name;
  double minimum_ns;
  double nominal_ns;
  double maximum_ns;
} cqp_load_latency;

typedef struct {
  cqp_load_text name;
  int64_t key;
} cqp_load_dispatch_key;

typedef struct {
  int64_t written_id;
  int64_t device_id;
} cqp_load_link_id;

typedef struct {
  size_t size;
  uint32_t version;
  uint32_t flags;
  cqp_load_text entry;
  double clock_ghz;
  int64_t qudit_count;
  /* Omit for an entry already timed. */
  cqp_load_text schedule;
  const cqp_load_value *values;
  size_t value_count;
  const cqp_load_latency *latencies;
  size_t latency_count;
  const cqp_load_dispatch_key *dispatch_keys;
  size_t dispatch_key_count;
  const cqp_load_link_id *link_ids;
  size_t link_id_count;
} cqp_load_options;

typedef struct {
  size_t size;
  const cqp_load_text *names;
  size_t count;
  cqp_buffer storage;
} cqp_held_call_table;

typedef struct {
  int64_t id;
  cqp_load_text name;
} cqp_loaded_link_name;

typedef struct {
  size_t size;
  const cqp_loaded_link_name *names;
  size_t count;
  cqp_buffer storage;
} cqp_link_name_table;

typedef struct {
  cqp_load_text name;
  /* CQP_LOAD_FLOAT or CQP_LOAD_WAVEFORM. */
  uint32_t kind;
} cqp_loaded_argument;

typedef struct {
  size_t size;
  const cqp_loaded_argument *names;
  size_t count;
  cqp_buffer storage;
} cqp_loaded_argument_table;

typedef struct {
  const cqp_load_text *data;
  size_t size;
} cqp_load_text_span;

typedef struct {
  cqp_load_text name;
  cqp_load_text_span arguments;
  cqp_load_text_span results;
  cqp_load_text latency_mode;
  cqp_load_text submission_policy;
} cqp_classical_declaration;

typedef struct {
  size_t size;
  const cqp_classical_declaration *declarations;
  size_t count;
  cqp_buffer storage;
} cqp_classical_declaration_table;

/* Read verified MLIR assembly or bytecode of exactly byte_count bytes.
 * The library acquires a loader context and the returned handle owns it.
 * Options may be NULL. Set size and version on any input options. */
CQP_API cqp_status cqp_module_read(const void *data, size_t byte_count,
                                   const cqp_read_options *options,
                                   cqp_module *out);

/* Copy the definitions for a packed module's named calls. The scheduler
 * resolves them after the pre-schedule passes. The packed entry is main. */
CQP_API cqp_status cqp_module_resolve_definitions(
    cqp_module module, const cqp_read_options *options);

/* Swap definitions in a copy of a module read with resolved callees.
 * Replacement options name the entry, definitions to replace, and lines.
 * The returned module preserves the input's context and reader state. */
CQP_API cqp_status cqp_module_swap_definitions(
    cqp_module source, const cqp_read_options *replacement, double clock_ghz,
    cqp_module *out);

/* Select an entry and apply the loader's values and link overrides on a
 * copy of source. Request a new module, bytecode, or both. Release outputs
 * with cqp_module_free and cqp_buffer_free, respectively. */
CQP_API cqp_status cqp_module_load_function(cqp_module source,
                                            const cqp_load_options *options,
                                            cqp_module *out,
                                            cqp_buffer *bytecode);

/* Read the remaining named value arguments of a loaded entry, in argument
 * order. Qudit slots and values folded by the loader are absent. Set out->size
 * and release out->storage with cqp_buffer_free on success. */
CQP_API cqp_status cqp_module_loaded_arguments(cqp_module loaded,
                                               cqp_loaded_argument_table *out);

/* Check a borrowed calibration module as a named callee on clock_ghz.
 * An invalid definition returns CQP_ERR_INVALID_VALUE with its diagnostic. */
CQP_API cqp_status cqp_check_calibration_definition(
    const cqp_load_definition *definition, double clock_ghz);

/* Describe arguments and line state for a named calibration call. Optional
 * qudit line flags follow argument order. The UTF-8 JSON result records values
 * as [name, type, length kind], qudit line flags, coupling positions, readout
 * count, returned readout indices and named length defaults. Release the
 * result with cqp_buffer_free. */
CQP_API cqp_status cqp_calibration_definition_signature(
    const cqp_load_definition *definition, const cqp_load_qudit_lines *lines,
    size_t line_count, cqp_buffer *out);

/* Initialize out->size. The distinct call names are in first occurrence
 * order. Release the storage with cqp_buffer_free. */
CQP_API cqp_status cqp_module_held_calls(cqp_module source,
                                         cqp_held_call_table *out);

/* Read the wire signatures and policies of classical callables in source
 * declaration order. Source need not be scheduled or bound. Initialize
 * out->size and release out->storage with cqp_buffer_free. Rows, spelling
 * bytes, and descriptor spans are owned by that buffer. */
CQP_API cqp_status cqp_module_classical_declarations(
    cqp_module source, cqp_classical_declaration_table *out);

/* Initialize out->size. Link names are sorted by id and point into storage.
 * Release the storage with cqp_buffer_free. */
CQP_API cqp_status cqp_module_link_names(cqp_module source,
                                         cqp_link_name_table *out);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_LOAD_H */
