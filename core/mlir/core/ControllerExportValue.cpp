// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerExportValue.h"
#include "FloatChars.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Unicode.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace cudaq_pulse::controller_export {
namespace {

void hex(std::string &out, uint32_t value, size_t digits) {
  constexpr char alphabet[] = "0123456789abcdef";
  for (size_t shift = digits * 4; shift != 0;) {
    shift -= 4;
    out += alphabet[(value >> shift) & 15];
  }
}

uint32_t readUtf8(std::string_view text, size_t &offset) {
  const auto lead = static_cast<unsigned char>(text[offset++]);
  if (lead < 0x80)
    return lead;
  unsigned size;
  uint32_t codepoint;
  if (lead >= 0xc2 && lead <= 0xdf) {
    size = 2;
    codepoint = lead & 0x1f;
  } else if (lead >= 0xe0 && lead <= 0xef) {
    size = 3;
    codepoint = lead & 0x0f;
  } else if (lead >= 0xf0 && lead <= 0xf4) {
    size = 4;
    codepoint = lead & 0x07;
  } else {
    throw std::invalid_argument("invalid UTF-8 in controller export");
  }
  for (unsigned i = 1; i < size; ++i) {
    if (offset == text.size())
      throw std::invalid_argument("truncated UTF-8 in controller export");
    const auto trail = static_cast<unsigned char>(text[offset++]);
    if ((trail & 0xc0) != 0x80)
      throw std::invalid_argument("invalid UTF-8 in controller export");
    codepoint = (codepoint << 6) | (trail & 0x3f);
  }
  if ((size == 3 && codepoint < 0x800) || (size == 4 && codepoint < 0x10000) ||
      (codepoint >= 0xd800 && codepoint <= 0xdfff) || codepoint > 0x10ffff)
    throw std::invalid_argument("invalid UTF-8 in controller export");
  return codepoint;
}

bool pythonPrintable(uint32_t codepoint) {
  // Python excludes every space separator but ASCII space.
  return llvm::sys::unicode::isPrintable(static_cast<int>(codepoint)) &&
         codepoint != 0xa0 && codepoint != 0x1680 &&
         !(codepoint >= 0x2000 && codepoint <= 0x200a) && codepoint != 0x202f &&
         codepoint != 0x205f && codepoint != 0x3000;
}

void writeQuoted(std::string &out, std::string_view text, bool python) {
  char quote = python ? '\'' : '"';
  if (python && text.find('\'') != text.npos && text.find('"') == text.npos)
    quote = '"';
  out += quote;
  size_t offset = 0;
  while (offset < text.size()) {
    const size_t begin = offset;
    const uint32_t codepoint = readUtf8(text, offset);
    if (codepoint == static_cast<unsigned>(quote) || codepoint == '\\') {
      out += '\\';
      out += static_cast<char>(codepoint);
    } else if (codepoint == '\t') {
      out += "\\t";
    } else if (codepoint == '\n') {
      out += "\\n";
    } else if (codepoint == '\r') {
      out += "\\r";
    } else if (!python && codepoint == '\b') {
      out += "\\b";
    } else if (!python && codepoint == '\f') {
      out += "\\f";
    } else if (python ? pythonPrintable(codepoint)
                      : codepoint >= 0x20 && codepoint < 0x7f) {
      out.append(text.substr(begin, offset - begin));
    } else if (python && codepoint <= 0xff) {
      out += "\\x";
      hex(out, codepoint, 2);
    } else if (codepoint <= 0xffff) {
      out += "\\u";
      hex(out, codepoint, 4);
    } else if (python) {
      out += "\\U";
      hex(out, codepoint, 8);
    } else {
      const auto adjusted = codepoint - 0x10000;
      out += "\\u";
      hex(out, 0xd800 + (adjusted >> 10), 4);
      out += "\\u";
      hex(out, 0xdc00 + (adjusted & 0x3ff), 4);
    }
  }
  out += quote;
}

void writeValue(std::string &out, const Value &value, bool python) {
  const std::string_view separator = python ? ", " : ",";
  std::visit(
      [&](const auto &part) {
        using T = std::decay_t<decltype(part)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          out += python ? "None" : "null";
        } else if constexpr (std::is_same_v<T, bool>) {
          if (python)
            out += part ? "True" : "False";
          else
            out += part ? "true" : "false";
        } else if constexpr (std::is_same_v<T, int64_t>) {
          out += std::to_string(part);
        } else if constexpr (std::is_same_v<T, double>) {
          if (!python && !std::isfinite(part))
            throw std::invalid_argument(
                "nonfinite number in controller export");
          out += pythonFloat(part);
        } else if constexpr (std::is_same_v<T, std::string>) {
          writeQuoted(out, part, python);
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          out += '[';
          for (size_t i = 0; i < part.size(); ++i) {
            if (i != 0)
              out += separator;
            writeValue(out, part[i], python);
          }
          out += ']';
        } else {
          out += '{';
          bool first = true;
          auto field = [&](const auto &entry) {
            if (!first)
              out += separator;
            first = false;
            writeQuoted(out, entry.first, python);
            out += python ? ": " : ":";
            writeValue(out, entry.second, python);
          };
          if (python) {
            for (const auto &entry : part)
              field(entry);
          } else {
            llvm::SmallVector<const Value::Object::value_type *, 16> sorted;
            sorted.reserve(part.size());
            for (const auto &entry : part)
              sorted.push_back(&entry);
            std::sort(sorted.begin(), sorted.end(),
                      [](auto *a, auto *b) { return a->first < b->first; });
            for (const auto *entry : sorted)
              field(*entry);
          }
          out += '}';
        }
      },
      value.data);
}

} // namespace

const Value *Value::find(std::string_view key) const {
  if (const auto *object = std::get_if<Object>(&data))
    for (const auto &[name, value] : *object)
      if (name == key)
        return &value;
  return nullptr;
}

Value *Value::find(std::string_view key) {
  return const_cast<Value *>(std::as_const(*this).find(key));
}

void Value::set(std::string key, Value value) {
  if (auto *previous = find(key))
    *previous = std::move(value);
  else
    std::get<Object>(data).emplace_back(std::move(key), std::move(value));
}

std::string canonicalJson(const Value &value) {
  std::string out;
  writeValue(out, value, false);
  return out;
}

std::string pythonRepr(const Value &value) {
  std::string out;
  writeValue(out, value, true);
  return out;
}

std::string pythonFloat(double value) {
  if (std::isnan(value))
    return "nan";
  if (std::isinf(value))
    return std::signbit(value) ? "-inf" : "inf";
  if (value == 0.0)
    return std::signbit(value) ? "-0.0" : "0.0";

  char chars[32];
  const auto result =
      scientificChars(chars, chars + sizeof(chars), std::fabs(value));
  if (result.ec != std::errc())
    throw std::invalid_argument("could not format controller export float");
  const std::string_view scientific(chars, result.ptr - chars);
  const size_t marker = scientific.find('e');
  const size_t exponentStart = marker + 2;
  int exponent = 0;
  const auto read =
      std::from_chars(chars + exponentStart, result.ptr, exponent);
  if (read.ec != std::errc())
    throw std::invalid_argument("could not format controller export exponent");
  if (scientific[marker + 1] == '-')
    exponent = -exponent;

  std::string out = std::signbit(value) ? "-" : "";
  if (exponent < -4 || exponent >= 16) {
    out += scientific;
    return out;
  }
  std::string digits(scientific.substr(0, marker));
  if (const auto point = digits.find('.'); point != digits.npos)
    digits.erase(point, 1);
  const int point = exponent + 1;
  if (point <= 0) {
    out += "0.";
    out.append(-point, '0');
    out += digits;
  } else if (static_cast<size_t>(point) >= digits.size()) {
    out += digits;
    out.append(point - digits.size(), '0');
    out += ".0";
  } else {
    out.append(digits, 0, point);
    out += '.';
    out.append(digits, point);
  }
  return out;
}

} // namespace cudaq_pulse::controller_export
