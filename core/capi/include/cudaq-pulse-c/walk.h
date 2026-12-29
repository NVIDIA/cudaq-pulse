// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_C_WALK_H
#define CUDAQ_PULSE_C_WALK_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CQP_INDEX_NONE SIZE_MAX

#define CQP_EVENT_FLAT UINT8_C(0)
#define CQP_EVENT_LOOPS UINT8_C(1)
#define CQP_EVENT_CALLS UINT8_C(2)
#define CQP_EVENT_TIMED_NODE UINT8_C(0)
#define CQP_EVENT_LOOP_NODE UINT8_C(1)
#define CQP_EVENT_CALL_NODE UINT8_C(2)

typedef struct {
  size_t begin;
  size_t count;
} cqp_walk_range;

typedef struct {
  const char *bytes;
  size_t byte_count;
  const size_t *offsets;
  size_t count;
} cqp_walk_strings;

typedef struct {
  size_t name;
  size_t begin;
  size_t end;
} cqp_event_definition;

typedef struct {
  size_t size;
  /* Free storage with cqp_buffer_free. All views point inside storage. */
  cqp_buffer storage;
  cqp_walk_strings strings;
  uint8_t layout;
  size_t count;
  size_t root_end;
  const uint8_t *nodes;
  const size_t *subtree_ends;
  const size_t *names;
  const int64_t *lines;
  const int64_t *qudits;
  const int64_t *starts;
  const int64_t *durations;
  /* Bit 0 means qudit is present, bit 1 start, bit 2 duration. */
  const uint8_t *present;
  const int64_t *trips;
  /* Offset arrays have count + 1 elements. */
  const size_t *shift_offsets;
  const int64_t *shifts;
  const uint8_t *shift_present;
  const size_t *call_line_offsets;
  const int64_t *call_lines;
  const cqp_event_definition *definitions;
  size_t definition_count;
  cqp_span_i64 qudits_by_line;
} cqp_event_table;

typedef struct {
  int64_t trips;
  int64_t shift;
  uint8_t has_shift;
} cqp_acquisition_round;

typedef struct {
  /* The physical qudit, or -1 if unbound. */
  int64_t qudit;
  int64_t end;
  cqp_walk_range rounds;
} cqp_acquisition_window;

typedef struct {
  size_t size;
  /* Free storage with cqp_buffer_free. All views point inside storage. */
  cqp_buffer storage;
  const cqp_acquisition_window *windows;
  size_t window_count;
  const cqp_acquisition_round *rounds;
  size_t round_count;
} cqp_acquisition_window_table;

#define CQP_SITE_TIMED UINT8_C(0)
#define CQP_SITE_SYNC UINT8_C(1)
#define CQP_SITE_BARRIER UINT8_C(2)
#define CQP_SITE_LOOP UINT8_C(3)
#define CQP_SITE_BRANCH UINT8_C(4)
#define CQP_SITE_MOVE UINT8_C(5)

#define CQP_SITE_DRIVE_LINE UINT8_C(0)
#define CQP_SITE_READOUT_LINE UINT8_C(1)
#define CQP_SITE_COUPLING_LINE UINT8_C(2)
#define CQP_SITE_MOVE_LINE UINT8_C(3)

typedef struct {
  /* CQP_SITE_DRIVE_LINE, CQP_SITE_READOUT_LINE, or CQP_SITE_COUPLING_LINE. */
  uint8_t role;
  /* The acquisition's ordinal among named lines reaching the same carrier. */
  int64_t place;
  /* Range in the table's qudits column. An unbound carrier is -1. */
  cqp_walk_range qudits;
} cqp_program_line;

typedef struct {
  size_t size;
  /* Free storage with cqp_buffer_free. All views point inside storage. */
  cqp_buffer storage;
  const cqp_program_line *lines;
  size_t line_count;
  cqp_span_i64 qudits;
} cqp_program_line_table;

typedef struct {
  uint8_t role;
  /* Qudit, or -1 for an unbound qudit. A move line holds its own index. */
  int64_t carrier;
} cqp_site_line;

typedef struct {
  uint8_t kind;
  /* Bit 0: site. Bit 1: start. Bit 2: duration. Bit 3: variable duration. */
  uint8_t flags;
  size_t operation;
  int64_t site;
  int64_t line;
  int64_t tone;
  int64_t start;
  int64_t duration;
  int64_t trips;
  /* Body starts at the next row. For a branch, the second arm starts at
   * body_end. For every other kind, body_end equals subtree_end. */
  size_t body_end;
  size_t subtree_end;
  cqp_walk_range shifts;
  /* A sync's line indices, a move's carried qudits, or a coupling drive
   * or readout's carrier IDs. */
  cqp_walk_range operands;
  cqp_walk_range from_sites;
  cqp_walk_range to_sites;
} cqp_site_row;

typedef struct {
  size_t size;
  /* Free storage with cqp_buffer_free. All views point inside storage. */
  cqp_buffer storage;
  cqp_walk_strings strings;
  const cqp_site_line *lines;
  size_t line_count;
  const cqp_site_row *rows;
  size_t row_count;
  cqp_span_i64 shifts;
  const uint8_t *shift_present;
  cqp_span_i64 operands;
} cqp_site_table;

typedef struct {
  size_t size;
  cqp_site_table sites;
  /* One entry per site. NaN denotes an absent or unresolved tone amount.
   * The column shares sites.storage, which the caller frees once. */
  const double *tone_amounts;
} cqp_site_tone_table;

typedef struct {
  size_t role;
  int64_t qudit;
  int64_t latest_end;
} cqp_timed_line;

typedef struct {
  size_t kind;
  int64_t site;
  int64_t line_or_link;
  size_t function;
  int64_t lowest;
  int64_t highest;
  int64_t trips;
  int64_t first_start;
  cqp_walk_range held;
  cqp_walk_range free;
  cqp_walk_range moved;
} cqp_timing_break;

typedef struct {
  int64_t trips;
  int64_t stated_period;
  int64_t first_start;
  int64_t repeated_period;
  int64_t span;
  int64_t parent;
  size_t source;
  int64_t source_line;
} cqp_loop_timing;

typedef struct {
  size_t function;
  int64_t calls;
  int64_t cycles;
} cqp_reserved_time;

typedef struct {
  size_t size;
  cqp_buffer storage;
  cqp_walk_strings strings;
  const cqp_timed_line *lines;
  size_t line_count;
  const cqp_timing_break *breaks;
  size_t break_count;
  const cqp_loop_timing *loops;
  size_t loop_count;
  const cqp_reserved_time *reserved;
  size_t reserved_count;
  cqp_span_i64 line_lists;
} cqp_timing_table;

#define CQP_CLASSICAL_REPORT_TAKEN 1U
#define CQP_CLASSICAL_REPORT_FIRST_USE 2U
#define CQP_CLASSICAL_REPORT_DEADLINE 4U
#define CQP_CLASSICAL_REPORT_CONTROLLER 8U
#define CQP_CLASSICAL_REPORT_EXPOSED 16U

typedef struct {
  size_t function;
  size_t link_name;
  uint32_t dispatch_key;
  uint8_t present;
  int64_t link;
  int64_t segment;
  int64_t submit;
  int64_t submit_duration;
  int64_t due;
  int64_t taken;
  int64_t first_use;
  int64_t deadline;
  int64_t controller;
  int64_t exposed;
  cqp_walk_range iteration;
} cqp_classical_report_row;

typedef struct {
  size_t size;
  cqp_buffer storage;
  cqp_walk_strings strings;
  const cqp_classical_report_row *calls;
  size_t count;
  cqp_span_i64 iterations;
} cqp_classical_report;

typedef struct {
  size_t kind;
  int64_t line_or_link;
  int64_t start;
  int64_t lowest;
  int64_t highest;
  int64_t previous;
} cqp_segment;

typedef struct {
  size_t size;
  cqp_buffer storage;
  cqp_walk_strings strings;
  const cqp_segment *segments;
  size_t count;
} cqp_segment_table;

typedef struct {
  size_t role;
  int64_t qudit;
  int64_t slot;
} cqp_detail_line;

typedef struct {
  int64_t branch;
  int arm;
  cqp_walk_range readouts;
  cqp_walk_range answers;
  size_t test;
  int32_t expression;
  int64_t answer_result;
  /* begin == CQP_INDEX_NONE denotes absent measurements. */
  cqp_walk_range measurements;
} cqp_detail_condition;

typedef struct {
  size_t operation;
  cqp_walk_range numbers;
  cqp_walk_range children;
} cqp_waveform_node;

typedef struct {
  int64_t measurement;
  int64_t offset;
  int64_t duration;
  /* Bit 0 means offset is present, bit 1 duration. */
  uint8_t present;
  size_t weights;
  /* Flat groups of three discriminator coefficients. */
  cqp_walk_range levels;
} cqp_detail_acquisition;

typedef struct {
  uint8_t kind;
  size_t type;
  size_t operation;
  double number;
  int64_t event;
  int64_t result;
  size_t name;
  cqp_walk_range operands;
} cqp_detail_expression;

#define CQP_EXPRESSION_NUMBER 0
#define CQP_EXPRESSION_CONSTANT 1
#define CQP_EXPRESSION_UNKNOWN 2
#define CQP_EXPRESSION_READOUT 3
#define CQP_EXPRESSION_ANSWER 4
#define CQP_EXPRESSION_OPERATION 5

typedef struct {
  uint64_t sequence;
  size_t operation;
  int32_t expression;
  int64_t start;
  int has_start;
  cqp_walk_range conditions;
} cqp_detail_tone_state_update;

typedef struct {
  int64_t node;
  int64_t operand;
  int32_t expression;
} cqp_detail_waveform_operand;

typedef struct {
  int64_t tone;
  cqp_walk_range updates;
  double phase_offset;
  cqp_walk_range waveform;
  int32_t length;
  int64_t min_cycles;
  int64_t max_cycles;
  /* Bit 0 means phase offset is present, bit 1 min, bit 2 max. */
  uint8_t present;
  /* begin == CQP_INDEX_NONE denotes absent submission operands. */
  cqp_walk_range submit_operands;
} cqp_detail_runtime_value;

typedef struct {
  int64_t line;
  double frequency_hz;
  double phase;
  int64_t tone;
  cqp_walk_range updates;
} cqp_detail_tone;

typedef struct {
  /* Index in the event columns. Its body occupies the next body_count rows. */
  size_t event;
  int64_t trips;
  int64_t first_iteration;
  size_t body_count;
} cqp_detail_loop;

typedef struct {
  size_t size;
  cqp_buffer storage;
  cqp_walk_strings strings;
  double clock_ghz;
  const cqp_detail_line *lines;
  size_t line_count;

  /* Each event column has count entries. Event indices are preserved
   * across all kinds, including sync, submit and answer. */
  size_t count;
  const size_t *kinds;
  const int64_t *event_lines;
  const int64_t *qudits;
  const int64_t *starts;
  const int64_t *durations;
  const int64_t *ends;
  /* Bit 0 means start is present, bit 1 duration, bit 2 end. */
  const uint8_t *present;
  const size_t *waveform_indices;
  const cqp_walk_range *iterations;
  /* Unknown real values are NaN. */
  const double *frequencies_hz;
  const double *phases;
  const cqp_walk_range *conditions;
  const cqp_walk_range *joined;
  const cqp_walk_range *refs;
  const size_t *callees;
  const size_t *wait_modes;
  const double *timeouts;
  const size_t *tone_state_changes;
  const int32_t *tone_state_values;
  const int64_t *segments;
  const int32_t *runtime_indices;
  const cqp_walk_range *acquisitions_by_event;
  const int64_t *operation_ids;

  /* Waveform ranges address waveform_nodes. Each tree is in postorder,
   * with its root last. Child indices are relative to its tree. */
  const cqp_walk_range *waveforms;
  size_t waveform_count;
  const cqp_waveform_node *waveform_nodes;
  size_t waveform_node_count;
  const cqp_detail_acquisition *acquisitions;
  size_t acquisition_count;
  const cqp_detail_condition *condition_rows;
  size_t condition_count;
  const cqp_detail_expression *expressions;
  size_t expression_count;
  const cqp_detail_runtime_value *runtime_values;
  size_t runtime_value_count;
  const cqp_detail_tone_state_update *tone_state_updates;
  size_t tone_state_update_count;
  const cqp_detail_waveform_operand *waveform_operands;
  size_t waveform_operand_count;
  const cqp_detail_tone *final_tone_states;
  size_t final_tone_state_count;
  const cqp_detail_tone *runtime_tones;
  size_t runtime_tone_count;

  /* The row ranges use their corresponding table, or these shared arrays
   * for waveform numbers, event indices and expression operands. */
  cqp_span_i64 integers;
  const int32_t *expression_indices;
  size_t expression_index_count;
  cqp_span_f64 numbers;
  const cqp_detail_loop *loops;
  size_t loop_count;
} cqp_detail_table;

#define CQP_DETAIL_SEGMENTS UINT32_C(1)
/* Keep loops in the detail walk, matching format /2 iteration coordinates. */
#define CQP_DETAIL_ROLLED_LOOPS 2U
/* Keep loops as the controller's instruction check sees them. Populates
 * the loop column and omits waveform and acquisition payloads. */
#define CQP_DETAIL_INSTRUCTIONS 4U

typedef struct {
  int64_t tone;
  double detuning_hz;
  /* -1 if no absolute phase change precedes the cut. */
  int64_t last_set_phase_cycles;
} cqp_window_tone;

typedef struct {
  size_t size;
  size_t count;
  const cqp_window_tone *tones;
  cqp_buffer storage;
} cqp_window_tone_table;

/* The latest end in a concrete schedule, measured in program cycles. */
CQP_API cqp_status cqp_module_duration_cycles(cqp_module module, int64_t *out);

/* Set out->size to the size of the corresponding struct. Returned tables
 * own their storage and can outlive the module. All starts and lengths use
 * program cycles. String offsets point at NUL-terminated UTF-8 strings. */
CQP_API cqp_status cqp_module_events(cqp_module module, int64_t inline_limit,
                                     cqp_event_table *out);
/* Read allocation-order drive, readout, and coupling lines, including unused
 * lines and every carrier of a broadcast drive. */
CQP_API cqp_status cqp_module_lines(cqp_module module,
                                    cqp_program_line_table *out);
/* Count root event rows without allocating a table. Each timed row in a
 * loop counts once per trip, with saturation at SIZE_MAX. For retained
 * calls, sets *available to zero and leaves *out at zero. Otherwise
 * sets *available to one. */
CQP_API cqp_status cqp_module_root_event_count(cqp_module module, size_t *out,
                                               uint8_t *available);
/* Read each scheduled window once. Its end is in the first round of its
 * surrounding loops. The rounds are ordered from the outermost loop in. */
CQP_API cqp_status cqp_module_acquisition_windows(
    cqp_module module, cqp_acquisition_window_table *out);
/* Read tone detunings and their last set_phase before start_cycles. Initialize
 * out->size and release the returned storage with cqp_buffer_free. */
CQP_API cqp_status cqp_module_window_tones(cqp_module module,
                                           int64_t start_cycles,
                                           cqp_window_tone_table *out);
/* Read source sites with loops retained and both arms of branches distinct. */
CQP_API cqp_status cqp_module_site_tree(cqp_module module, cqp_site_table *out);
/* Read scheduled sites and the known phase or frequency change of each tone. */
CQP_API cqp_status cqp_module_site_tree_with_tones(cqp_module module,
                                                   cqp_site_tone_table *out);
CQP_API cqp_status cqp_module_detail(cqp_module module, uint32_t flags,
                                     cqp_detail_table *out);
/* Read the detail projection in a controller's cycles. The JSON includes
 * global line and event indices, pulse waveforms, and probe windows with
 * integration weights. Free the returned storage with cqp_buffer_free. */
CQP_API cqp_status cqp_module_controller_detail(cqp_module module,
                                                int64_t controller_index,
                                                cqp_buffer *out);
CQP_API cqp_status cqp_module_timing(cqp_module module, cqp_timing_table *out);
/* Read each scheduled classical submit, once per enclosing loop iteration.
 * The depletion span is in ns indexed by physical qudit. A missing entry is
 * zero. Row timing is in program cycles. Optional numeric fields are marked
 * in present. An unnamed link uses CQP_INDEX_NONE. */
CQP_API cqp_status cqp_module_classical_report(cqp_module module,
                                               cqp_span_f64 depletion,
                                               cqp_classical_report *out);
CQP_API cqp_status cqp_module_segments(cqp_module module,
                                       cqp_segment_table *out);
/* The returned buffer contains consecutive int64_t places. */
CQP_API cqp_status cqp_module_line_places(cqp_module module, cqp_buffer *out);

#ifdef __cplusplus
}
#endif

#endif /* CUDAQ_PULSE_C_WALK_H */
