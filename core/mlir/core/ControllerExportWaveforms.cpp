// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ControllerExportWaveforms.h"

#include "CheckedArithmetic.h"
#include "FloatChars.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"
#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace cudaq_pulse::controller_export {
namespace {

struct Shape {
  std::string_view name;
  int32_t envelope;
  bool differentiable;
  std::initializer_list<std::string_view> parameters;
};

const Shape *findShape(std::string_view name) {
  static const Shape shapes[] = {
      {"square", 1, true, {"duration", "amplitude", "amplitude_imag"}},
      {"gaussian", 2, true, {"duration", "amplitude", "sigma"}},
      {"drag", 3, false, {"duration", "amplitude", "sigma", "beta"}},
      {"cosine", 4, true, {"duration", "amplitude"}},
      {"tanh_ramp", 5, true, {"duration", "amplitude", "sigma"}},
      {"gaussian_square",
       6,
       true,
       {"duration", "amplitude", "sigma", "risefall"}},
      {"custom", 0, false, {"duration"}},
      {"scale", 0, false, {"factor"}},
  };
  for (const Shape &shape : shapes)
    if (shape.name == name)
      return &shape;
  return nullptr;
}

const std::string &stringField(const Value &item, std::string_view name) {
  if (const auto *value = item.find(name))
    return std::get<std::string>(value->data);
  throw std::invalid_argument("controller export record is missing a name");
}

Value::Array &arrayField(Value &item, std::string_view name) {
  if (auto *value = item.find(name))
    return std::get<Value::Array>(value->data);
  throw std::invalid_argument("controller export record is missing an array");
}

const Value::Array &arrayOrEmpty(const Value &item, std::string_view name) {
  static const Value::Array empty;
  if (const auto *value = item.find(name))
    return std::get<Value::Array>(value->data);
  return empty;
}

const Value::Object &objectOrEmpty(const Value &item, std::string_view name) {
  static const Value::Object empty;
  if (const auto *value = item.find(name))
    return std::get<Value::Object>(value->data);
  return empty;
}

std::optional<double> number(const Value &value) {
  if (const auto *real = std::get_if<double>(&value.data))
    return *real;
  if (const auto *whole = std::get_if<int64_t>(&value.data))
    return static_cast<double>(*whole);
  return std::nullopt;
}

Value numbers(const std::vector<double> &values) {
  Value::Array array;
  array.reserve(values.size());
  for (double value : values) {
    if (std::isnan(value))
      array.emplace_back();
    else
      array.emplace_back(value);
  }
  return array;
}

Value treeAt(std::span<const ControllerWaveformNode> nodes, size_t index) {
  const auto &[name, values, children] = nodes[index];
  const size_t colon = name.find(':');
  const std::string shape = name.substr(0, colon);
  Value::Object node = {{"shape", shape}};
  if (colon != name.npos && colon + 1 < name.size())
    node.emplace_back("name", name.substr(colon + 1));
  if (shape == "custom_samples") {
    node.emplace_back("samples", numbers(values));
  } else if (const Shape *info = findShape(shape);
             info && info->parameters.size() == values.size()) {
    Value::Object params;
    size_t i = 0;
    for (const auto param : info->parameters) {
      double value = values[i++];
      params.emplace_back(param, std::isnan(value) ? Value() : Value(value));
    }
    node.emplace_back("params", std::move(params));
  } else if (!values.empty()) {
    node.emplace_back("values", numbers(values));
  }
  if (!children.empty()) {
    Value::Array operands;
    operands.reserve(children.size());
    for (int64_t child : children) {
      if (child < 0 || static_cast<size_t>(child) >= index)
        throw std::invalid_argument(
            "controller waveform is not a postorder tree");
      operands.push_back(treeAt(nodes, child));
    }
    node.emplace_back("of", std::move(operands));
  }
  return node;
}

std::string tuple(const std::vector<std::string> &values) {
  std::string out = "(";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i != 0)
      out += ", ";
    out += values[i];
  }
  if (values.size() == 1)
    out += ',';
  out += ')';
  return out;
}

std::string nameRepr(const Value &tree) {
  if (const auto *name = tree.find("name"))
    return pythonRepr(*name);
  return "None";
}

double roundedSample(double value) {
  char buffer[32];
  const auto text = decimalChars(buffer, buffer + sizeof(buffer), value,
                                 std::chars_format::fixed, 12);
  double rounded = 0.0;
  if (text.ec != std::errc() ||
      llvm::StringRef(buffer, text.ptr - buffer).getAsDouble(rounded))
    throw std::invalid_argument("cannot round a controller waveform sample");
  return rounded;
}

std::optional<std::string> shapeKey(const Value &tree, bool scaled = true) {
  if (std::holds_alternative<std::monostate>(tree.data))
    return std::nullopt;
  const auto &name = stringField(tree, "shape");
  const auto shape = pythonRepr(Value(name));
  const auto &children = arrayOrEmpty(tree, "of");
  const auto &params = objectOrEmpty(tree, "params");
  const auto &samples = arrayOrEmpty(tree, "samples");
  const auto &values = arrayOrEmpty(tree, "values");
  if (scaled && (name == "scale" || name == "neg"))
    return shapeKey(children.at(0));
  if (scaled && name == "custom_samples") {
    double peak = 0.0;
    for (const auto &sample : samples)
      peak = std::max(peak, std::abs(number(sample).value()));
    if (peak == 0.0)
      peak = 1.0;
    std::vector<std::string> normalized;
    normalized.reserve(samples.size());
    for (const auto &sample : samples)
      normalized.push_back(
          pythonFloat(roundedSample(number(sample).value() / peak)));
    return tuple({shape, tuple(normalized)});
  }
  if (scaled && tree.find("params")) {
    std::vector<std::string> kept;
    const Shape *info = findShape(name);
    const bool amplitude = info && info->envelope > 0;
    for (const auto &[key, value] : params) {
      if (amplitude && (key == "amplitude" || key == "amplitude_imag"))
        continue;
      if (!number(value))
        return std::nullopt;
      kept.push_back(tuple({pythonRepr(Value(key)), pythonRepr(value)}));
    }
    return tuple({shape, nameRepr(tree), tuple(kept)});
  }

  std::vector<std::string> operands;
  for (const auto &child : children) {
    auto key = shapeKey(child, scaled && name == "mul");
    if (!key)
      return std::nullopt;
    operands.push_back(std::move(*key));
  }
  std::vector<std::string> names;
  std::vector<std::string> parameters;
  if (!scaled) {
    for (const auto &[key, value] : params) {
      if (!number(value))
        return std::nullopt;
      names.push_back(pythonRepr(Value(key)));
      parameters.push_back(pythonRepr(value));
    }
  }
  for (const auto &value : values) {
    if (!scaled && !number(value))
      return std::nullopt;
    parameters.push_back(pythonRepr(value));
  }
  if (scaled)
    return tuple({shape, tuple(parameters), tuple(operands)});
  for (const auto &sample : samples) {
    if (!number(sample))
      return std::nullopt;
    parameters.push_back(pythonRepr(sample));
  }
  return tuple({shape, nameRepr(tree), tuple(names), tuple(parameters),
                tuple(operands)});
}

using Samples = std::pair<std::vector<double>, std::vector<double>>;

Samples constant(size_t count, double re, double im) {
  return {std::vector<double>(count, re), std::vector<double>(count, im)};
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void multiply(Samples &lhs, const Samples &rhs) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  auto &[re, im] = lhs;
  for (size_t i = 0; i < re.size(); ++i) {
    // Match the separate floating-point operations in the reference writer.
    const double real = re[i] * rhs.first[i] - im[i] * rhs.second[i];
    im[i] = re[i] * rhs.second[i] + im[i] * rhs.first[i];
    re[i] = real;
  }
}

std::optional<double> parameter(const Value &node, std::string_view name) {
  const auto *params = node.find("params");
  const auto *value = params ? params->find(name) : nullptr;
  return value ? number(*value) : std::nullopt;
}

// Match the reference writer's complex arithmetic through scale and neg.
std::optional<std::pair<double, double>> amplitude(const Value &node) {
  if (std::holds_alternative<std::monostate>(node.data))
    return std::nullopt;
  const auto &shape = stringField(node, "shape");
  if (shape == "neg" || shape == "scale") {
    const auto &children = arrayOrEmpty(node, "of");
    if (children.empty())
      return std::nullopt;
    auto inner = amplitude(children.front());
    if (!inner)
      return std::nullopt;
    auto [re, im] = *inner;
    if (shape == "neg")
      return std::pair(-re, -im);
    auto scale = parameter(node, "factor");
    if (!scale)
      return std::nullopt;
    return std::pair(re * *scale - im * 0.0, re * 0.0 + im * *scale);
  }
  if (shape == "custom_samples") {
    const auto &samples = arrayOrEmpty(node, "samples");
    if (samples.empty())
      return std::nullopt;
    auto peak = number(samples.front());
    for (const auto &sample : samples) {
      auto value = number(sample);
      if (value && peak && std::abs(*value) > std::abs(*peak))
        peak = value;
    }
    if (peak)
      return std::pair(*peak, 0.0);
    return std::nullopt;
  }
  const auto *info = findShape(shape);
  if (!info || info->envelope == 0)
    return std::nullopt;
  const auto *params = node.find("params");
  if (!params)
    return std::nullopt;
  const auto *real = params->find("amplitude");
  const auto *imaginary = params->find("amplitude_imag");
  const auto re = real ? number(*real) : std::nullopt;
  const auto im = imaginary ? number(*imaginary) : std::optional(0.0);
  if (!re || !im)
    return std::nullopt;
  return std::pair(*re, *im);
}

class Sampler {
public:
  Sampler(int64_t duration, size_t count, double rate, int64_t offset = 0,
          double at = 0.0)
      : duration(duration), count(count), rate(rate), offset(offset), at(at) {}

  Samples evaluate(const Value &node, bool derivative = false) const {
    const auto &shape = stringField(node, "shape");
    const auto &children = arrayOrEmpty(node, "of");
    if (shape == "derivative" && !derivative)
      return evaluate(children.at(0), true);
    if (shape == "neg" || shape == "scale") {
      const auto scale = shape == "neg" ? std::optional<double>(-1.0)
                                        : parameter(node, "factor");
      if (scale) {
        auto wave = evaluate(children.at(0), derivative);
        for (double &value : wave.first)
          value *= *scale;
        for (double &value : wave.second)
          value *= *scale;
        return wave;
      }
    }
    if (shape == "add" || shape == "sub") {
      auto wave = evaluate(children.at(0), derivative);
      auto other = evaluate(children.at(1), derivative);
      const auto sign = shape == "add" ? 1.0 : -1.0;
      for (size_t i = 0; i < count; ++i) {
        wave.first[i] += sign * other.first[i];
        wave.second[i] += sign * other.second[i];
      }
      return wave;
    }
    if (shape == "mul") {
      if (!derivative) {
        auto wave = evaluate(children.at(0));
        multiply(wave, evaluate(children.at(1)));
        return wave;
      }
      const size_t factor =
          stringField(children.at(0), "shape") == "square" ? 0 : 1;
      if (stringField(children.at(factor), "shape") == "square") {
        auto wave = evaluate(children[factor]);
        multiply(wave, evaluate(children[1 - factor], true));
        return wave;
      }
    }
    if (shape == "square" && derivative)
      return constant(count, 0.0, 0.0);
    if (shape == "custom_samples" && !derivative) {
      std::vector<double> params(kWaveformHeader);
      params[1] = static_cast<double>(std::max(duration, int64_t(1)));
      for (const auto &value : arrayOrEmpty(node, "samples"))
        params.push_back(number(value).value());
      return envelope(7, params);
    }
    if (const Shape *info = findShape(shape);
        info && info->envelope != 0 && (!derivative || info->differentiable)) {
      const bool numeric = std::all_of(
          info->parameters.begin(), info->parameters.end(),
          [&](auto key) { return parameter(node, key).has_value(); });
      if (numeric) {
        const double amplitude = parameter(node, "amplitude").value();
        if (shape == "square")
          return constant(count, amplitude,
                          parameter(node, "amplitude_imag").value());
        const std::array<double, kWaveformHeader> params = {
            0.0,
            parameter(node, "duration").value(),
            amplitude,
            0.0,
            parameter(node, "sigma").value_or(0.0),
            parameter(node, "beta").value_or(0.0),
            parameter(node, "risefall").value_or(0.0),
            0.0,
            0.0,
            0.0};
        return envelope(info->envelope | (derivative ? kDerivativeFlag : 0),
                        params);
      }
    }
    if (derivative)
      throw std::invalid_argument("cannot sample the derivative of a " +
                                  pythonRepr(Value(shape)) + " waveform");
    throw std::invalid_argument("cannot sample a " + pythonRepr(Value(shape)) +
                                " waveform without numeric parameters");
  }

private:
  Samples envelope(int32_t kind, std::span<const double> params) const {
    auto parts = constant(count, 0.0, 0.0);
    for (size_t k = 0; k < count; ++k)
      if (evaluateEnvelope(kind, params.data(), kWaveformHeader, params.size(),
                           (static_cast<double>(offset + k) + at) / rate,
                           parts.first[k], parts.second[k]))
        throw std::invalid_argument("unknown envelope kind");
    return parts;
  }

  int64_t duration;
  size_t count;
  double rate;
  int64_t offset;
  double at;
};

std::string shortFloat(double value) {
  char text[32];
  const auto written = decimalChars(text, text + sizeof(text), value,
                                    std::chars_format::general, 6);
  if (written.ec != std::errc())
    throw std::invalid_argument("could not format controller sample count");
  return std::string(text, written.ptr);
}

template <typename Array, typename Visit>
void played(Array &events, Visit &visit) {
  for (auto &event : events) {
    const auto &kind = stringField(event, "kind");
    if (kind == "loop") {
      if constexpr (std::is_const_v<Array>)
        played(arrayOrEmpty(event, "body"), visit);
      else
        played(arrayField(event, "body"), visit);
    } else if (kind == "play" || kind == "readout") {
      visit(event);
    }
  }
}

void applyRuntime(Value &tree, const Value::Array &runtime, bool compact) {
  for (const auto &item : runtime) {
    auto *node = &tree;
    for (const auto &step : arrayOrEmpty(item, "path")) {
      const auto index = std::get<int64_t>(step.data);
      node = &arrayField(*node, "of").at(index);
    }
    for (const auto &[name, expression] : objectOrEmpty(item, "params")) {
      auto *params = node->find("params");
      if (compact && params && params->find(name)) {
        params->set(name, expression);
      } else {
        auto *values = node->find("runtime");
        if (!values) {
          node->set("runtime", Value::Object{});
          values = node->find("runtime");
        }
        values->set(name, expression);
      }
    }
  }
}

} // namespace

Value waveformTree(std::span<const ControllerWaveformNode> nodes) {
  return nodes.empty() ? Value() : treeAt(nodes, nodes.size() - 1);
}

Value waveformAmplitude(const Value &tree) {
  if (auto value = amplitude(tree))
    return Value::Object{{"re", Value(value->first)},
                         {"im", Value(value->second)}};
  return {};
}

void attachWaveformRuntime(Value &tree, const Value::Array &runtime) {
  applyRuntime(tree, runtime, false);
}

std::string waveformParameterName(std::string_view name, size_t count,
                                  int64_t operand) {
  const auto shape = name.substr(0, name.find(':'));
  if (const auto *info = findShape(shape);
      info && info->parameters.size() == count && operand >= 0 &&
      static_cast<size_t>(operand) < count)
    return std::string(info->parameters.begin()[operand]);
  return std::to_string(operand);
}

std::optional<SampleRatio> controllerSampleRatio(double sample, double clock) {
  if (!(sample > 0 && clock > 0) || !std::isfinite(sample) ||
      !std::isfinite(clock))
    return std::nullopt;
  const double ratio = sample / clock;
  double error = std::numeric_limits<double>::infinity();
  SampleRatio best{};
  for (int64_t den = 1; den <= 10000; ++den) {
    const double num = std::round(ratio * static_cast<double>(den));
    if (!(num > 0 && num < 0x1p63))
      continue;
    const double difference =
        std::abs((num / static_cast<double>(den)) * clock - sample);
    if (difference < error) {
      error = difference;
      best = {static_cast<int64_t>(num), den};
      if (difference == 0)
        break;
    }
  }
  if (error > 1e-9 * sample)
    return std::nullopt;
  return best;
}

static std::pair<int64_t, double> sampleGrid(int64_t duration,
                                             SampleRatio ratio) {
  if (duration < 0 || ratio.numerator < 1 || ratio.denominator < 1)
    throw std::invalid_argument(
        "duration and sample rate must define a valid envelope");
  const int64_t factor = std::gcd(ratio.numerator, ratio.denominator);
  const int64_t per = ratio.numerator / factor;
  const int64_t over = ratio.denominator / factor;
  const double rate = static_cast<double>(per) / static_cast<double>(over);
  if (duration % over != 0)
    throw std::invalid_argument(
        std::to_string(duration) + " cycles at " + shortFloat(rate) +
        " samples per cycle is " +
        shortFloat(static_cast<double>(duration) * rate) +
        " samples, not a whole number");
  const auto count = checkedMul(duration / over, per);
  if (!count ||
      static_cast<uint64_t>(*count) > std::vector<double>().max_size())
    throw std::overflow_error("controller waveform sample count is too large");
  return {*count, rate};
}

Value sampleWaveform(const Value &waveform, int64_t duration, SampleRatio ratio,
                     double at) {
  const auto [count, rate] = sampleGrid(duration, ratio);
  if (!(0.0 <= at && at < 1.0))
    throw std::invalid_argument("at must be at least 0 and less than 1");
  const auto [re, im] =
      Sampler(duration, count, rate, 0, at).evaluate(waveform);
  Value::Object samples;
  samples.reserve(2);
  samples.emplace_back("re", numbers(re));
  samples.emplace_back("im", numbers(im));
  return samples;
}

std::optional<SlewEnvelope> waveformSlew(const Value &waveform,
                                         int64_t duration, SampleRatio ratio,
                                         bool recordChanges) {
  try {
    const auto [count, rate] = sampleGrid(duration, ratio);
    if (count == 0 || std::holds_alternative<std::monostate>(waveform.data))
      return std::nullopt;
    SlewEnvelope envelope;
    constexpr int64_t batchSize = 4096;
    for (int64_t offset = 0; offset < count;) {
      const auto size = std::min(batchSize, count - offset);
      const auto [real, imag] =
          Sampler(duration, size, rate, offset).evaluate(waveform);
      for (size_t i = 0; i < real.size(); ++i) {
        const std::complex<double> sample(real[i], imag[i]);
        if (!std::isfinite(sample.real()) || !std::isfinite(sample.imag()))
          return std::nullopt;
        if (offset == 0 && i == 0)
          envelope.first = sample;
        else {
          const double change = std::abs(sample - envelope.last);
          envelope.largestChange = std::max(envelope.largestChange, change);
          if (recordChanges)
            envelope.changes.push_back(change);
        }
        envelope.last = sample;
      }
      offset += size;
    }
    return envelope;
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
}

static std::optional<double> waveformSpan(const Value &waveform) {
  if (auto duration = parameter(waveform, "duration"))
    return *duration;
  if (stringField(waveform, "shape") == "custom_samples")
    return static_cast<double>(
        std::max<size_t>(1, arrayOrEmpty(waveform, "samples").size()));
  for (const Value &child : arrayOrEmpty(waveform, "of"))
    if (auto duration = waveformSpan(child))
      return *duration;
  return std::nullopt;
}

std::optional<double> waveformPeak(const Value &waveform) {
  if (std::holds_alternative<std::monostate>(waveform.data))
    return std::nullopt;
  try {
    const auto span = waveformSpan(waveform);
    if (!span || !std::isfinite(*span) || *span < 0.0 || *span >= 0x1p60)
      return std::nullopt;
    const auto cycles = static_cast<int64_t>(std::ceil(*span));
    if (stringField(waveform, "shape") == "square") {
      const auto real = parameter(waveform, "amplitude");
      const auto imag = parameter(waveform, "amplitude_imag");
      if (real && imag)
        return cycles ? std::hypot(*real, *imag) : 0.0;
    }
    const auto count = checkedMul(cycles, int64_t{8});
    if (!count)
      return std::nullopt;
    double peak = 0.0;
    constexpr int64_t batchSize = 4096;
    for (int64_t offset = 0; offset < *count;) {
      const auto size = std::min(batchSize, *count - offset);
      const auto [real, imag] =
          Sampler(cycles, size, 8.0, offset).evaluate(waveform);
      for (size_t i = 0; i < real.size(); ++i) {
        const double magnitude = std::hypot(real[i], imag[i]);
        if (!std::isfinite(magnitude))
          return std::nullopt;
        peak = std::max(peak, magnitude);
      }
      offset += size;
    }
    return peak;
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
}

void sampleFlatEvents(Value::Array &events, SampleRatio ratio) {
  std::map<std::pair<std::string, int64_t>, Value> sampled;
  for (auto &event : events) {
    const auto *tree = event.find("waveform");
    const auto *duration =
        std::get_if<int64_t>(&event.find("duration_cycles")->data);
    if (!tree || !duration ||
        std::holds_alternative<std::monostate>(tree->data))
      continue;
    auto key = std::pair(pythonRepr(*tree), *duration);
    try {
      auto found = sampled.find(key);
      if (found == sampled.end())
        found = sampled
                    .try_emplace(std::move(key),
                                 sampleWaveform(*tree, *duration, ratio))
                    .first;
      event.set("samples", found->second);
    } catch (const std::invalid_argument &error) {
      throw std::invalid_argument(
          "event " +
          std::to_string(std::get<int64_t>(event.find("index")->data)) + " (" +
          stringField(event, "kind") + "): " + error.what());
    }
  }
}

int64_t WaveformTable::add(std::span<const ControllerWaveformNode> nodes) {
  return add(waveformTree(nodes));
}

int64_t WaveformTable::add(Value tree) {
  auto representation = pythonRepr(tree);
  const auto [it, fresh] = indices.try_emplace(representation, entries.size());
  if (fresh)
    entries.push_back({std::move(tree), std::move(representation)});
  return it->second;
}

void WaveformTable::inlineRuntimeOperands(Value::Array &events) {
  bool hasRuntime = false;
  auto check = [&](const Value &event) {
    hasRuntime |= event.find("runtime") != nullptr;
  };
  played(events, check);
  if (!hasRuntime)
    return;
  WaveformTable merged;
  std::vector<std::optional<int64_t>> copied(entries.size());
  auto visit = [&](Value &event) {
    auto *waveform = event.find("waveform");
    const auto id = std::get<int64_t>(waveform->data);
    if (const auto *runtime = event.find("runtime")) {
      auto tree = entries.at(id).tree;
      if (!std::holds_alternative<std::monostate>(tree.data))
        applyRuntime(tree, std::get<Value::Array>(runtime->data), true);
      auto &fields = std::get<Value::Object>(event.data);
      std::erase_if(fields,
                    [](const auto &field) { return field.first == "runtime"; });
      event.set("waveform", Value(merged.add(std::move(tree))));
    } else {
      auto &index = copied.at(id);
      if (!index)
        index = merged.add(entries[id].tree);
      *waveform = Value(*index);
    }
  };
  played(events, visit);
  *this = std::move(merged);
}

Value::Array WaveformTable::identified() const {
  Value::Array out;
  out.reserve(entries.size());
  for (const auto &[tree, representation] : entries) {
    const auto *fields = std::get_if<Value::Object>(&tree.data);
    if (!fields) {
      out.emplace_back();
      continue;
    }
    Value::Object identified = {{"id", contentDigest(representation)}};
    identified.insert(identified.end(), fields->begin(), fields->end());
    if (auto shape = shapeKey(tree))
      identified.emplace_back("shape_id", contentDigest(*shape));
    out.emplace_back(std::move(identified));
  }
  return out;
}

Value::Array WaveformTable::samples(const Value::Array &events,
                                    SampleRatio ratio) const {
  std::vector<Value *> latest(entries.size(), nullptr);
  std::map<std::pair<int64_t, int64_t>, Value> sampled;
  auto visit = [&](const Value &event) {
    const auto id = std::get<int64_t>(event.find("waveform")->data);
    const auto &tree = entries.at(id).tree;
    const auto *duration =
        std::get_if<int64_t>(&event.find("duration_cycles")->data);
    if (std::holds_alternative<std::monostate>(tree.data) || !duration)
      return;
    const auto key = std::make_pair(id, *duration);
    auto found = sampled.find(key);
    if (found == sampled.end()) {
      try {
        auto parts = sampleWaveform(tree, *duration, ratio);
        found = sampled.try_emplace(key, std::move(parts)).first;
      } catch (const std::invalid_argument &error) {
        throw std::invalid_argument("event of waveform (" +
                                    stringField(event, "kind") +
                                    "): " + error.what());
      }
    }
    latest.at(id) = &found->second;
  };
  played(events, visit);
  Value::Array out;
  out.reserve(latest.size());
  // Each output row consumes one waveform ID's selected sample value.
  for (auto *value : latest)
    out.push_back(value ? std::move(*value) : Value());
  return out;
}

} // namespace cudaq_pulse::controller_export
