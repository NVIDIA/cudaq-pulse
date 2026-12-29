// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/classical.h"

#include "AbiSize.h"
#include "ClassicalCost.h"
#include "Status.h"
#include "cudaq-pulse/Runtime/WireFormat.h"

#include <bit>
#include <charconv>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <system_error>

namespace wire = cudaq_pulse::wire;
namespace capi = cudaq_pulse::capi;
namespace cost = cudaq_pulse::classical_cost;

namespace {

static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && sizeof(double) == 8);
static_assert(CQP_CLASSICAL_OP_COUNT == cost::numOperations);
static_assert(CQP_CLASSICAL_MAX_ARGS == wire::kMaxArgs);
static_assert(CQP_CLASSICAL_MAX_RESULTS == wire::kMaxResults);
static_assert(sizeof(cqp_wire_type) == sizeof(wire::TypeDesc));
static_assert(offsetof(cqp_wire_type, size_bytes) ==
              offsetof(wire::TypeDesc, sizeBytes));
static_assert(offsetof(cqp_wire_type, num_elements) ==
              offsetof(wire::TypeDesc, numElements));
static_assert(CQP_WIRE_UINT8 == wire::kUInt8 &&
              CQP_WIRE_INT32 == wire::kInt32 &&
              CQP_WIRE_INT64 == wire::kInt64 &&
              CQP_WIRE_FLOAT32 == wire::kFloat32 &&
              CQP_WIRE_FLOAT64 == wire::kFloat64 &&
              CQP_WIRE_ARRAY_UINT8 == wire::kArrayUInt8 &&
              CQP_WIRE_ARRAY_INT32 == wire::kArrayInt32 &&
              CQP_WIRE_ARRAY_FLOAT32 == wire::kArrayFloat32 &&
              CQP_WIRE_ARRAY_FLOAT64 == wire::kArrayFloat64 &&
              CQP_WIRE_BIT_PACKED == wire::kBitPacked);

template <typename T>
T &require(T *value, const char *name) {
  if (!value)
    throw std::invalid_argument(std::string(name) + " must be provided");
  return *value;
}

template <typename T>
std::span<const T> items(const T *data, size_t count, const char *name) {
  if (!count)
    return {};
  if (count > static_cast<size_t>(PTRDIFF_MAX) / sizeof(T))
    throw std::invalid_argument(std::string(name) + " is too large");
  return {&require(data, name), count};
}

template <size_t Minimum, typename T>
size_t prepare(T *out, const char *name) {
  auto &result = require(out, "out");
  const size_t size = result.size;
  if (size < Minimum)
    throw capi::AbiError(std::string(name) + " is too small");
  T empty{};
  empty.size = size;
  capi::storeSizedOutput<Minimum>(out, empty, size);
  return size;
}

struct FieldType {
  std::string_view spelling;
  uint8_t scalar;
  uint8_t array;
  uint8_t width;
};

constexpr FieldType types[] = {
    {"u8", wire::kUInt8, wire::kArrayUInt8, 1},
    {"i32", wire::kInt32, wire::kArrayInt32, 4},
    {"i64", wire::kInt64, 0, 8},
    {"f32", wire::kFloat32, wire::kArrayFloat32, 4},
    {"f64", wire::kFloat64, wire::kArrayFloat64, 8},
};

uint32_t countOf(std::string_view text) {
  if (text.empty())
    throw std::invalid_argument("a wire descriptor needs an element count");
  uint32_t count = 0;
  const char *end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, count);
  if (result.ec != std::errc{} || result.ptr != end || !count)
    throw std::invalid_argument(
        "a wire descriptor needs a positive element count");
  return count;
}

cqp_wire_type fieldType(uint8_t id, uint32_t elements, uint8_t width) {
  const uint64_t size = id == wire::kBitPacked
                            ? (static_cast<uint64_t>(elements) + 7) / 8
                            : static_cast<uint64_t>(elements) * width;
  if (size > UINT32_MAX)
    throw std::invalid_argument("wire field is too large");
  return {id, {}, static_cast<uint32_t>(size), elements};
}

cqp_wire_type describe(cqp_wire_descriptor info) {
  const auto bounded = items(info.data, info.size, "descriptor");
  if (bounded.empty())
    throw std::invalid_argument("wire descriptor must be provided");
  const std::string_view name(bounded.data(), bounded.size());
  if (name.starts_with("bits:"))
    return fieldType(wire::kBitPacked, countOf(name.substr(5)), 0);
  if (name.starts_with("levels:"))
    return fieldType(wire::kArrayUInt8, countOf(name.substr(7)), 1);
  if (name.starts_with("iq:")) {
    uint32_t points = countOf(name.substr(3));
    if (points > UINT32_MAX / 2)
      throw std::invalid_argument("wire IQ array is too large");
    return fieldType(wire::kArrayFloat32, points * 2, 4);
  }
  const size_t bracket = name.find('[');
  for (const auto &type : types) {
    if (name == type.spelling)
      return fieldType(type.scalar, 1, type.width);
    if (type.array && bracket != std::string_view::npos &&
        name.substr(0, bracket) == type.spelling && name.back() == ']')
      return fieldType(
          type.array,
          countOf(name.substr(bracket + 1, name.size() - bracket - 2)),
          type.width);
  }
  throw std::invalid_argument("unknown wire descriptor: " + std::string(name));
}

void validateField(const cqp_wire_type &actual) {
  const auto count = actual.num_elements;
  if (!count || actual.reserved[0] || actual.reserved[1] || actual.reserved[2])
    throw std::invalid_argument("invalid wire field descriptor");
  if (actual.type_id == wire::kBitPacked &&
      actual.size_bytes == fieldType(wire::kBitPacked, count, 0).size_bytes)
    return;
  for (const auto &type : types)
    if (((actual.type_id == type.scalar && count == 1) ||
         (type.array && actual.type_id == type.array)) &&
        actual.size_bytes ==
            fieldType(actual.type_id, count, type.width).size_bytes)
      return;
  throw std::invalid_argument("invalid wire field type or size");
}

std::span<const cqp_wire_type> fieldsOf(const cqp_classical_schema *schema,
                                        uint8_t part) {
  const auto &input = require(schema, "schema");
  if (input.size < CQP_ABI_SIZE_THROUGH(cqp_classical_schema, results) ||
      input.version != CQP_CLASSICAL_SCHEMA_VERSION)
    throw capi::AbiError("unsupported classical schema size or version");
  if (input.arg_count > wire::kMaxArgs ||
      input.result_count > wire::kMaxResults)
    throw std::invalid_argument("too many classical wire fields");
  if (part == CQP_WIRE_ARGUMENTS)
    return {input.args, input.arg_count};
  if (part == CQP_WIRE_RESULTS)
    return {input.results, input.result_count};
  throw std::invalid_argument("unknown wire payload part");
}

template <typename Field>
size_t validatePayload(std::span<const cqp_wire_type> types,
                       std::span<const Field> fields) {
  if (fields.size() != types.size())
    throw std::invalid_argument("wire field count does not match its schema");
  uint64_t bytes = 0;
  for (size_t i = 0; i < types.size(); ++i) {
    validateField(types[i]);
    if (!fields[i].data || fields[i].count != types[i].num_elements)
      throw std::invalid_argument(
          "wire field length does not match its schema");
    bytes += types[i].size_bytes;
  }
  if (bytes > UINT32_MAX)
    throw std::invalid_argument("wire payload is too large");
  return static_cast<size_t>(bytes);
}

template <typename Header>
cqp_buffer encode(Header header, const cqp_wire_packet &packet) {
  const auto payload = items(static_cast<const char *>(packet.payload),
                             packet.payload_size, "payload");
  if (payload.size() > UINT32_MAX || payload.size() > SIZE_MAX - sizeof(Header))
    throw std::invalid_argument("wire payload is too large");
  const size_t size = sizeof(Header) + payload.size();
  auto out = std::make_unique<char[]>(size);
  std::memcpy(out.get(), &header, sizeof(Header));
  if (!payload.empty())
    std::memcpy(out.get() + sizeof(Header), payload.data(), payload.size());
  return {out.release(), size};
}

template <typename Header>
Header headerOf(const void *slot, size_t size, uint32_t expectedMagic) {
  if (size < sizeof(Header))
    throw std::invalid_argument("wire slot has a truncated header");
  Header result;
  std::memcpy(&result, &require(static_cast<const char *>(slot), "slot"),
              sizeof(Header));
  if (result.magic != expectedMagic)
    throw std::invalid_argument("wire header has the wrong magic");
  return result;
}

void borrowPayload(cqp_wire_packet &result, const void *slot, size_t slotSize,
                   size_t length) {
  constexpr size_t headerSize = sizeof(wire::RequestHeader);
  if (length > slotSize - headerSize)
    throw std::invalid_argument("wire slot has a truncated payload");
  result.payload =
      length ? static_cast<const char *>(slot) + headerSize : nullptr;
  result.payload_size = length;
}

const cqp_wire_packet &packetOf(const cqp_wire_packet *packet) {
  const auto &input = require(packet, "packet");
  if (input.size < CQP_ABI_SIZE_THROUGH(cqp_wire_packet, payload_size))
    throw capi::AbiError("cqp_wire_packet is too small");
  if (input.payload_size > UINT32_MAX)
    throw std::invalid_argument("wire payload is too large");
  return input;
}

} // namespace

cqp_status cqp_evaluate_classical_cost(const cqp_classical_cost_input *input,
                                       cqp_classical_cost_metrics *out) {
  return capi::protect([&] {
    const auto &source = require(input, "input");
    if (source.size <
        CQP_ABI_SIZE_THROUGH(cqp_classical_cost_input, supports_loops))
      throw capi::AbiError("cqp_classical_cost_input is too small");
    if (source.has_loops > 1 || source.supports_loops > 1)
      throw std::invalid_argument("classical cost loop flags must be 0 or 1");

    cost::Metrics metrics{};
    switch (
        cost::evaluate({source.counts, source.cycles, source.iterations,
                        source.stored_ops, source.unrolled_ops, source.locals,
                        source.argument_bytes, source.result_bytes,
                        source.has_loops != 0, source.supports_loops != 0},
                       metrics)) {
    case cost::Status::InconsistentLoopCounts:
      throw std::invalid_argument("static function costs must include one add "
                                  "and branch for every loop iteration");
    case cost::Status::CycleOverflow:
      throw cudaq_pulse::Unsupported("controller usage count overflow");
    case cost::Status::Ok:
      break;
    }
    constexpr size_t minimum =
        CQP_ABI_SIZE_THROUGH(cqp_classical_cost_metrics, unrolled);
    const size_t size = prepare<minimum>(out, "cqp_classical_cost_metrics");
    const cqp_classical_cost_metrics result{
        size,
        metrics.operations,
        cost::low(metrics.stateBytes),
        cost::high(metrics.stateBytes),
        cost::low(metrics.cycles),
        cost::high(metrics.cycles),
        static_cast<uint8_t>(metrics.unrolled)};
    capi::storeSizedOutput<minimum>(out, result, size);
  });
}

cqp_status cqp_dispatch_key(const char *name, size_t name_size, uint32_t *out) {
  return capi::protect([&] {
    auto &key = require(out, "out");
    key = 0;
    const auto bytes = items(name, name_size, "name");
    if (bytes.empty())
      throw std::invalid_argument("a classical function name must be provided");
    key = wire::fnv1a32(std::string_view(bytes.data(), bytes.size()));
  });
}

cqp_status cqp_classical_schema_build(const cqp_wire_descriptor *args,
                                      size_t arg_count,
                                      const cqp_wire_descriptor *results,
                                      size_t result_count,
                                      cqp_classical_schema *out) {
  return capi::protect([&] {
    constexpr size_t minimum =
        CQP_ABI_SIZE_THROUGH(cqp_classical_schema, results);
    cqp_classical_schema schema{};
    schema.size = prepare<minimum>(out, "cqp_classical_schema");
    schema.version = CQP_CLASSICAL_SCHEMA_VERSION;
    if (arg_count > wire::kMaxArgs || result_count > wire::kMaxResults)
      throw std::invalid_argument("too many classical wire fields");
    auto arguments = items(args, arg_count, "arguments");
    auto responses = items(results, result_count, "results");
    schema.arg_count = static_cast<uint8_t>(arguments.size());
    schema.result_count = static_cast<uint8_t>(responses.size());
    for (size_t i = 0; i < arguments.size(); ++i)
      schema.args[i] = describe(arguments[i]);
    for (size_t i = 0; i < responses.size(); ++i)
      schema.results[i] = describe(responses[i]);
    capi::storeSizedOutput<minimum>(out, schema, schema.size);
  });
}

cqp_status cqp_wire_pack_payload(const cqp_classical_schema *schema,
                                 uint8_t part, const cqp_wire_value *fields,
                                 size_t field_count, cqp_buffer *out) {
  return capi::protect([&] {
    auto &buffer = require(out, "out");
    buffer = {};
    const auto types = fieldsOf(schema, part);
    const auto values = items(fields, field_count, "fields");
    const size_t size = validatePayload(types, values);
    if (!size)
      return;

    auto result = std::make_unique<char[]>(size);
    auto *next = reinterpret_cast<uint8_t *>(result.get());
    for (size_t i = 0; i < types.size(); ++i) {
      const auto &type = types[i];
      if (type.type_id == wire::kBitPacked) {
        const auto *bits = static_cast<const uint8_t *>(values[i].data);
        for (size_t bit = 0; bit < type.num_elements; ++bit)
          if (bits[bit])
            next[bit / 8] |= static_cast<uint8_t>(1U << (bit % 8));
      } else {
        std::memcpy(next, values[i].data, type.size_bytes);
      }
      next += type.size_bytes;
    }
    buffer = {result.release(), size};
  });
}

cqp_status cqp_wire_unpack_payload(const cqp_classical_schema *schema,
                                   uint8_t part, const void *payload,
                                   size_t payload_size,
                                   const cqp_wire_output *fields,
                                   size_t field_count) {
  return capi::protect([&] {
    const auto types = fieldsOf(schema, part);
    const auto output = items(fields, field_count, "fields");
    const size_t size = validatePayload(types, output);
    if (size != payload_size)
      throw std::invalid_argument(
          "payload length does not match its wire schema");
    if (!size)
      return;
    auto *next = &require(static_cast<const uint8_t *>(payload), "payload");
    for (size_t i = 0; i < types.size(); ++i) {
      const auto &type = types[i];
      if (type.type_id == wire::kBitPacked) {
        auto *bits = static_cast<uint8_t *>(output[i].data);
        for (size_t bit = 0; bit < type.num_elements; ++bit)
          bits[bit] = (next[bit / 8] >> (bit % 8)) & 1;
      } else {
        std::memcpy(output[i].data, next, type.size_bytes);
      }
      next += type.size_bytes;
    }
  });
}

cqp_status cqp_wire_encode_request(const cqp_wire_packet *packet,
                                   cqp_buffer *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    const auto &input = packetOf(packet);
    wire::RequestHeader header{wire::kRequestMagic, input.dispatch_key,
                               static_cast<uint32_t>(input.payload_size),
                               input.request_id, input.timestamp};
    result = encode(header, input);
  });
}

cqp_status cqp_wire_encode_response(const cqp_wire_packet *packet,
                                    cqp_buffer *out) {
  return capi::protect([&] {
    auto &result = require(out, "out");
    result = {};
    const auto &input = packetOf(packet);
    wire::ResponseHeader header{wire::kResponseMagic, input.status,
                                static_cast<uint32_t>(input.payload_size),
                                input.request_id, input.timestamp};
    result = encode(header, input);
  });
}

cqp_status cqp_wire_decode_request(const void *slot, size_t slot_size,
                                   const uint32_t *expected_key,
                                   cqp_wire_packet *out) {
  return capi::protect([&] {
    constexpr size_t minimum =
        CQP_ABI_SIZE_THROUGH(cqp_wire_packet, payload_size);
    cqp_wire_packet packet{};
    packet.size = prepare<minimum>(out, "cqp_wire_packet");
    const auto header =
        headerOf<wire::RequestHeader>(slot, slot_size, wire::kRequestMagic);
    if (expected_key && header.functionId != *expected_key)
      throw std::invalid_argument("request has the wrong dispatch key");
    packet.dispatch_key = header.functionId;
    packet.request_id = header.requestId;
    packet.timestamp = header.ptpTimestamp;
    borrowPayload(packet, slot, slot_size, header.argLen);
    capi::storeSizedOutput<minimum>(out, packet, packet.size);
  });
}

cqp_status cqp_wire_decode_response(const void *slot, size_t slot_size,
                                    cqp_wire_packet *out) {
  return capi::protect([&] {
    constexpr size_t minimum =
        CQP_ABI_SIZE_THROUGH(cqp_wire_packet, payload_size);
    cqp_wire_packet packet{};
    packet.size = prepare<minimum>(out, "cqp_wire_packet");
    const auto header =
        headerOf<wire::ResponseHeader>(slot, slot_size, wire::kResponseMagic);
    packet.status = header.status;
    packet.request_id = header.requestId;
    packet.timestamp = header.ptpTimestamp;
    borrowPayload(packet, slot, slot_size, header.resultLen);
    capi::storeSizedOutput<minimum>(out, packet, packet.size);
  });
}
