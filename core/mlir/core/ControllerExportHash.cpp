// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerExportValue.h"

#include <algorithm>
#include <array>
#include <bit>

namespace cudaq_pulse::controller_export {
namespace {

// RFC 7693 BLAKE2b. Format /2 fixes the unkeyed digest length at eight bytes.
constexpr std::array<uint64_t, 8> initialState = {
    0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1, 0x510e527fade682d1, 0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b, 0x5be0cd19137e2179};
constexpr std::array<std::array<uint8_t, 16>, 10> permutation = {{
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
}};

void mix(uint64_t &a, uint64_t &b, uint64_t &c, uint64_t &d, uint64_t x,
         uint64_t y) {
  a += b + x;
  d = std::rotr(d ^ a, 32);
  c += d;
  b = std::rotr(b ^ c, 24);
  a += b + y;
  d = std::rotr(d ^ a, 16);
  c += d;
  b = std::rotr(b ^ c, 63);
}

void block(std::array<uint64_t, 8> &state, std::string_view bytes,
           uint64_t count, bool last) {
  std::array<uint64_t, 16> words{};
  for (size_t i = 0; i < bytes.size(); ++i)
    words[i / 8] |= uint64_t(static_cast<unsigned char>(bytes[i]))
                    << (8 * (i % 8));
  std::array<uint64_t, 16> v;
  std::copy(state.begin(), state.end(), v.begin());
  std::copy(initialState.begin(), initialState.end(), v.begin() + 8);
  v[12] ^= count;
  if (last)
    v[14] = ~v[14];
  for (size_t round = 0; round < 12; ++round) {
    const auto &p = permutation[round % permutation.size()];
    mix(v[0], v[4], v[8], v[12], words[p[0]], words[p[1]]);
    mix(v[1], v[5], v[9], v[13], words[p[2]], words[p[3]]);
    mix(v[2], v[6], v[10], v[14], words[p[4]], words[p[5]]);
    mix(v[3], v[7], v[11], v[15], words[p[6]], words[p[7]]);
    mix(v[0], v[5], v[10], v[15], words[p[8]], words[p[9]]);
    mix(v[1], v[6], v[11], v[12], words[p[10]], words[p[11]]);
    mix(v[2], v[7], v[8], v[13], words[p[12]], words[p[13]]);
    mix(v[3], v[4], v[9], v[14], words[p[14]], words[p[15]]);
  }
  for (size_t i = 0; i < state.size(); ++i)
    state[i] ^= v[i] ^ v[i + 8];
}

} // namespace

std::string contentDigest(std::string_view value) {
  constexpr size_t blockBytes = 128;
  constexpr char digits[] = "0123456789abcdef";
  auto state = initialState;
  // Fanout 1, depth 1, no key and an eight-byte digest.
  state[0] ^= 0x01010008;
  uint64_t count = 0;
  while (value.size() > blockBytes) {
    count += blockBytes;
    block(state, value.substr(0, blockBytes), count, false);
    value.remove_prefix(blockBytes);
  }
  block(state, value, count + value.size(), true);
  std::string out;
  out.reserve(16);
  for (int i = 0; i < 8; ++i) {
    const auto byte = static_cast<uint8_t>(state[0] >> (i * 8));
    out += digits[byte >> 4];
    out += digits[byte & 15];
  }
  return out;
}

} // namespace cudaq_pulse::controller_export
