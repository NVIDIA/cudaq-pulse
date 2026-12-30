// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// PulseToQOp conversion pass: lower a scheduled pulse program to the qop
// Hamiltonian/Lindblad construction for one time evolution.
//
// Drives are found by walking the program in execution order
// (Analysis/Execution.h), so retained loops and measurement-conditioned
// branches lower without unrolling the IR. A drive op that plays in every
// iteration of its loops with a fixed period and phase step becomes one
// pulse-train callback. A program that measures is lowered along one
// measurement-outcome path, given as the module attribute `pulse.path`
// (entries [readout index, iteration..., outcome], readouts numbered in
// walk order), over the window [qop.t_start, qop.t_end]: the window must
// end by the first measurement on the path that has no outcome, and the
// caller projects the state at each measurement between windows.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Dialect/QOp/QOpDialect.h.inc"
#include "cudaq-pulse/Dialect/QOp/QOpEnums.h.inc"
#define GET_ATTRDEF_CLASSES
#include "cudaq-pulse/Dialect/QOp/QOpAttrs.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/QOp/QOpTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/QOp/QOpOps.h.inc"

#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineGrid.h"
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIf.h"
#include "cudaq-pulse/Runtime/WaveformCallback.h"

#include "ReadoutPhotons.h"
#include "cudaq-pulse/Transforms/Passes.h"

#include <complex>
#include <map>
// The walk that reports the pulses on a coupling line, as pulse::coupled::
// (see Variant.h): run only for a module that holds one.
#undef PULSE_COUPLED
#define PULSE_COUPLED 2
#include "cudaq-pulse/Analysis/Execution.h"
#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
#undef PULSE_COUPLED
#define PULSE_COUPLED 0
#include "cudaq-pulse/Analysis/Variant.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <type_traits>
#include <variant>

using namespace mlir;

namespace {

using pulse::Affine;
using pulse::affineNumber;
using pulse::constantNumber;

/// A drive callback's kind and parameters. A parameter is affine in the
/// program's float arguments; a constant parameter has no argument terms.
struct WaveformCallbackData {
  int32_t kind;
  SmallVector<Affine> parameters;
};

/// The parameters of `callback` if none depends on the arguments.
static std::optional<SmallVector<double>>
constantParameters(const WaveformCallbackData &callback) {
  SmallVector<double> values;
  for (const Affine &parameter : callback.parameters) {
    if (!parameter.isConstant())
      return std::nullopt;
    values.push_back(parameter.constant);
  }
  return values;
}

/// The phase attributes that pulse-fold-phases leaves on a drive.
static double phaseOffsetOf(Operation *drive) {
  double offset = 0.0;
  for (StringRef name : {"phase_offset", "frame_phase_offset"})
    if (auto attribute = drive->getAttrOfType<FloatAttr>(name))
      offset += attribute.getValueAsDouble();
  return offset;
}

/// The parts of a drive occurrence's callback that vary between occurrences
/// of the same op.
struct DriveTiming {
  double startNs, durationNs;
  Affine phase, detuning;
};

/// In the qudit's frame a tone at w_tone drives a^dagger with
/// E(t) = envelope e^{-i theta(t)}, theta(t) = theta_0 + (w_tone - w_q) t:
/// the tone runs ahead of the frame at the detuning. theta_0 holds the
/// tone's frame phase, which shift_phase(theta) advances by theta, so a
/// shift_phase(theta) before a pulse is a virtual Z(theta) (McKay et al.,
/// PRA 96, 022330 (2017)): the pulse turns about an axis at -theta.
static DriveTiming driveTiming(const pulse::Occurrence &occurrence,
                               double clockGHz, double qubitFrequencyHz,
                               double phaseOffset) {
  const double scale = 1.0 / clockGHz;
  const double startNs = static_cast<double>(occurrence.startCycles) * scale;
  const pulse::ToneState &tone = occurrence.tone;
  const Affine qubitFrequency(qubitFrequencyHz);
  const Affine theta = tone.phase +
                       (tone.frequencyHz - tone.frameFrequencyHz) *
                           (2.0 * M_PI) * 1.0e-9 * (startNs - tone.timeNs) +
                       (tone.frameFrequencyHz - qubitFrequency) * (2.0 * M_PI) *
                           1.0e-9 * startNs +
                       Affine(phaseOffset);
  return {startNs, static_cast<double>(occurrence.durationCycles) * scale,
          -theta, (qubitFrequency - tone.frequencyHz) * (2.0 * M_PI) * 1.0e-9};
}

/// The callback of `waveform`, a built-in or custom_samples op, played with
/// `timing` and multiplied by `coefficient` times the real `factor`.
static std::optional<WaveformCallbackData>
leafCallback(Operation *waveform, const DriveTiming &timing, double clockGHz,
             double driveScale, int32_t quadrature,
             std::complex<double> coefficient, const Affine &factor = 1.0,
             bool derivative = false) {
  const double scale = 1.0 / clockGHz;
  const double gain = std::abs(coefficient) * driveScale;
  // Common layout: start, duration, real amplitude, imaginary amplitude,
  // sigma, beta, rise/fall, phase-at-start, quadrature, detuning (rad/ns),
  // followed by sample data. A complex coefficient advances the phase.
  WaveformCallbackData result{0,
                              {timing.startNs, timing.durationNs, 0.0, 0.0, 0.0,
                               0.0, 0.0, timing.phase + std::arg(coefficient),
                               static_cast<double>(quadrature),
                               timing.detuning}};
  auto scaled = [&](Value value) -> std::optional<Affine> {
    auto number = affineNumber(value);
    if (!number)
      return std::nullopt;
    auto product = number->times(factor);
    if (!product)
      return std::nullopt;
    return *product * gain;
  };
  auto set = [&](int32_t kind, Value amplitude, Value sigma = {},
                 Value beta = {}) -> bool {
    auto amplitudeValue = scaled(amplitude);
    if (!amplitudeValue)
      return false;
    result.kind = kind;
    result.parameters[2] = *amplitudeValue;
    if (sigma) {
      auto sigmaValue = affineNumber(sigma);
      if (!sigmaValue)
        return false;
      result.parameters[4] = *sigmaValue * scale;
    }
    if (beta) {
      auto betaValue = affineNumber(beta);
      if (!betaValue)
        return false;
      result.parameters[5] = *betaValue * scale;
    }
    return true;
  };

  if (auto op = dyn_cast<pulse::SquarePulseOp>(waveform)) {
    auto real = scaled(op.getAmpReal());
    auto imag = scaled(op.getAmpImag());
    if (!real || !imag)
      return std::nullopt;
    result.kind = 1;
    result.parameters[2] = *real;
    result.parameters[3] = *imag;
  } else if (auto op = dyn_cast<pulse::GaussianPulseOp>(waveform)) {
    if (!set(2, op.getAmplitude(), op.getSigma()))
      return std::nullopt;
  } else if (auto op = dyn_cast<pulse::DRAGPulseOp>(waveform)) {
    if (!set(3, op.getAmplitude(), op.getSigma(), op.getBeta()))
      return std::nullopt;
  } else if (auto op = dyn_cast<pulse::CosinePulseOp>(waveform)) {
    if (!set(4, op.getAmplitude()))
      return std::nullopt;
  } else if (auto op = dyn_cast<pulse::TanhRampOp>(waveform)) {
    if (!set(5, op.getAmplitude(), op.getSigma()))
      return std::nullopt;
  } else if (auto op = dyn_cast<pulse::GaussianSquarePulseOp>(waveform)) {
    if (!set(6, op.getAmplitude(), op.getSigma()))
      return std::nullopt;
    auto riseFall = constantNumber(op.getRisefall());
    if (!riseFall)
      return std::nullopt;
    result.parameters[6] = *riseFall * scale;
  } else if (auto op = dyn_cast<pulse::CustomSamplesOp>(waveform)) {
    result.kind = 7;
    for (Attribute sample : op.getSamples()) {
      auto value = dyn_cast<FloatAttr>(sample);
      if (!value)
        return std::nullopt;
      auto product = factor.times(value.getValueAsDouble());
      result.parameters.push_back(*product * gain);
    }
  } else {
    return std::nullopt;
  }
  if (derivative) {
    // The derivative per cycle: per nanosecond times the cycle's length.
    if (result.kind == 7)
      return std::nullopt;
    result.kind |= cudaq_pulse::kDerivativeFlag;
    result.parameters[2] = result.parameters[2] * scale;
    result.parameters[3] = result.parameters[3] * scale;
  }
  return result;
}

/// The complex envelope of `waveform` at `time` ns after it starts, before
/// the carrier and the drive scale are applied; with `derivative`, its time
/// derivative per cycle (pulse.derivative). Sampled waveforms take constant
/// parameters only.
static std::optional<std::complex<double>>
envelopeAt(Value waveform, double time, double durationNs, double clockGHz,
           bool derivative = false) {
  Operation *op = waveform.getDefiningOp();
  if (!op)
    return std::nullopt;
  auto binary = [&](Value lhs, Value rhs,
                    auto combine) -> std::optional<std::complex<double>> {
    auto left = envelopeAt(lhs, time, durationNs, clockGHz, derivative);
    auto right = envelopeAt(rhs, time, durationNs, clockGHz, derivative);
    if (!left || !right)
      return std::nullopt;
    return combine(*left, *right);
  };
  // The derivative of a sum, difference, multiple or negation is that of
  // its parts, as collectTerms takes it.
  if (auto add = dyn_cast<pulse::PulseAddOp>(op))
    return binary(add.getLhs(), add.getRhs(), std::plus<>());
  if (auto sub = dyn_cast<pulse::PulseSubOp>(op))
    return binary(sub.getLhs(), sub.getRhs(), std::minus<>());
  if (auto mul = dyn_cast<pulse::PulseMulOp>(op)) {
    // A product's derivative is not exact.
    if (derivative)
      return std::nullopt;
    return binary(mul.getLhs(), mul.getRhs(), std::multiplies<>());
  }
  if (auto neg = dyn_cast<pulse::PulseNegOp>(op)) {
    auto value =
        envelopeAt(neg.getPulse(), time, durationNs, clockGHz, derivative);
    return value ? std::optional(-*value) : std::nullopt;
  }
  if (auto scaled = dyn_cast<pulse::PulseScaleOp>(op)) {
    auto value =
        envelopeAt(scaled.getPulse(), time, durationNs, clockGHz, derivative);
    if (!value)
      return std::nullopt;
    if (auto parts = pulse::affineComplex(scaled.getScale())) {
      if (!parts->first.isConstant() || !parts->second.isConstant())
        return std::nullopt;
      return std::complex<double>(parts->first.constant,
                                  parts->second.constant) *
             *value;
    }
    auto factor = constantNumber(scaled.getScale());
    if (!factor)
      return std::nullopt;
    return *factor * *value;
  }
  if (auto taken = dyn_cast<pulse::PulseDerivativeOp>(op)) {
    if (derivative)
      return std::nullopt;
    return envelopeAt(taken.getPulse(), time, durationNs, clockGHz, true);
  }
  // The derivative of a constant is 0.
  if (derivative && isa<pulse::SquarePulseOp>(op))
    return std::complex<double>(0.0, 0.0);
  // With no carrier, the X and Y callbacks are half the envelope's real and
  // imaginary parts. A derivative is read from its waveform's callback.
  const DriveTiming local{0.0, durationNs, 0.0, 0.0};
  double parts[2];
  for (int32_t quadrature : {0, 1}) {
    auto callback = leafCallback(op, local, clockGHz, 1.0, quadrature, 1.0, 1.0,
                                 derivative);
    auto parameters = callback ? constantParameters(*callback) : std::nullopt;
    if (!parameters || cudaq_pulse::evaluateWaveform(
                           callback->kind, parameters->data(),
                           parameters->size(), time, parts[quadrature]))
      return std::nullopt;
  }
  return std::complex<double>(2.0 * parts[0], 2.0 * parts[1]);
}

/// A waveform as a linear combination of terms: built-in waveforms, and
/// products, which are sampled. A term's weight is a constant complex
/// coefficient times a real factor that may depend on the arguments.
struct WaveformTerm {
  Operation *waveform;
  std::complex<double> coefficient;
  Affine factor;
  /// The term is the time derivative of `waveform` (pulse.derivative).
  bool derivative = false;
};

static bool collectTerms(Value waveform, std::complex<double> coefficient,
                         const Affine &factor,
                         SmallVectorImpl<WaveformTerm> &terms,
                         bool derivative = false) {
  Operation *op = waveform.getDefiningOp();
  if (!op)
    return false;
  if (auto add = dyn_cast<pulse::PulseAddOp>(op))
    return collectTerms(add.getLhs(), coefficient, factor, terms, derivative) &&
           collectTerms(add.getRhs(), coefficient, factor, terms, derivative);
  if (auto sub = dyn_cast<pulse::PulseSubOp>(op))
    return collectTerms(sub.getLhs(), coefficient, factor, terms, derivative) &&
           collectTerms(sub.getRhs(), -coefficient, factor, terms, derivative);
  if (auto taken = dyn_cast<pulse::PulseDerivativeOp>(op)) {
    if (derivative)
      return false;
    return collectTerms(taken.getPulse(), coefficient, factor, terms, true);
  }
  if (auto neg = dyn_cast<pulse::PulseNegOp>(op))
    return collectTerms(neg.getPulse(), -coefficient, factor, terms,
                        derivative);
  if (auto scaled = dyn_cast<pulse::PulseScaleOp>(op)) {
    if (isa<ComplexType>(scaled.getScale().getType())) {
      // A complex factor re + i im: the waveform once times re, once times
      // i im, each a term like a real factor's.
      auto parts = pulse::affineComplex(scaled.getScale());
      if (!parts)
        return false;
      const std::pair<std::complex<double>, Affine> split[] = {
          {1.0, parts->first}, {std::complex<double>(0.0, 1.0), parts->second}};
      for (const auto &[unit, part] : split) {
        if (part.isConstant()) {
          if (part.constant != 0.0 &&
              !collectTerms(scaled.getPulse(),
                            coefficient * unit * part.constant, factor, terms,
                            derivative))
            return false;
          continue;
        }
        auto product = factor.times(part);
        if (!product || !collectTerms(scaled.getPulse(), coefficient * unit,
                                      *product, terms, derivative))
          return false;
      }
      return true;
    }
    auto scale = affineNumber(scaled.getScale());
    if (!scale)
      return false;
    if (scale->isConstant())
      return collectTerms(scaled.getPulse(), coefficient * scale->constant,
                          factor, terms, derivative);
    auto product = factor.times(*scale);
    return product && collectTerms(scaled.getPulse(), coefficient, *product,
                                   terms, derivative);
  }
  if (derivative) {
    // The derivative of a constant is 0: no term. A product's is not exact.
    if (isa<pulse::SquarePulseOp>(op))
      return true;
    if (isa<pulse::PulseMulOp>(op))
      return false;
  }
  terms.push_back({op, coefficient, factor, derivative});
  return true;
}

/// The callbacks of one drive occurrence for one quadrature: one per term
/// of its waveform. The control Hamiltonian is linear in the envelope, so a
/// sum of waveforms is exactly a sum of callbacks. A product is sampled once
/// per cycle of the line's controller (every `grid` program cycles) into
/// piecewise-constant samples, its real and imaginary parts as two callbacks.
static std::optional<SmallVector<WaveformCallbackData>>
getWaveformCallbacks(const pulse::Occurrence &occurrence, double clockGHz,
                     double qubitFrequencyHz, double driveScale,
                     int32_t quadrature, int64_t grid) {
  Operation *drive = occurrence.op;
  SmallVector<WaveformTerm> terms;
  if (!collectTerms(drive->getOperand(1), 1.0, 1.0, terms))
    return std::nullopt;
  const DriveTiming timing =
      driveTiming(occurrence, clockGHz, qubitFrequencyHz, phaseOffsetOf(drive));
  SmallVector<WaveformCallbackData> callbacks;
  for (const WaveformTerm &term : terms) {
    if (!isa<pulse::PulseMulOp>(term.waveform)) {
      auto callback =
          leafCallback(term.waveform, timing, clockGHz, driveScale, quadrature,
                       term.coefficient, term.factor, term.derivative);
      if (!callback)
        return std::nullopt;
      callbacks.push_back(std::move(*callback));
      continue;
    }
    const int64_t step =
        grid > 1 && occurrence.durationCycles % grid == 0 ? grid : 1;
    const auto count = occurrence.durationCycles / step;
    SmallVector<double> real, imaginary;
    for (int64_t k = 0; k < count; ++k) {
      auto value = envelopeAt(term.waveform->getResult(0),
                              (k + 0.5) * static_cast<double>(step) / clockGHz,
                              timing.durationNs, clockGHz);
      if (!value)
        return std::nullopt;
      real.push_back(value->real());
      imaginary.push_back(value->imag());
    }
    auto samples = [&](ArrayRef<double> values, double phase) {
      const double gain = std::abs(term.coefficient) * driveScale;
      WaveformCallbackData callback{
          7,
          {timing.startNs, timing.durationNs, 0.0, 0.0, 0.0, 0.0, 0.0,
           timing.phase + std::arg(term.coefficient) + phase,
           static_cast<double>(quadrature), timing.detuning}};
      for (double value : values)
        callback.parameters.push_back(term.factor * (value * gain));
      callbacks.push_back(std::move(callback));
    };
    samples(real, 0.0);
    if (llvm::any_of(imaginary, [](double v) { return v != 0.0; }))
      samples(imaginary, M_PI / 2.0);
  }
  return callbacks;
}

/// Leaf operators on qudit `target`: Pauli spin handlers for two levels,
/// otherwise d x d matrices built from the ladder operator a, with
/// X = a + a^dagger, Y = i (a^dagger - a), Z = 1 - 2 n. The number and
/// anharmonic operators are matrices at every d.
struct QuditSpectrum {
  ArrayRef<double> offsetsHz;
  ArrayRef<double> neighbours;
};

class QuditOperators {
public:
  /// `modeOf` maps each simulated qudit to its mode; empty, mode and qudit
  /// indices are the same.
  QuditOperators(OpBuilder &b, Location loc,
                 const DenseMap<int64_t, int64_t> &levels,
                 const DenseMap<int64_t, int64_t> &modeOf)
      : b(b), loc(loc), levels(levels), modeOf(modeOf) {}

  int64_t levelsOf(int64_t qudit) const {
    auto it = levels.find(qudit);
    return it == levels.end() ? 2 : it->second;
  }

  bool simulated(int64_t qudit) const {
    return modeOf.empty() || modeOf.count(qudit);
  }

  /// A qudit an operator acted on that is not simulated, if any.
  std::optional<int64_t> unsimulated() const { return outside; }

  bool hasSpectrum(int64_t qudit) const { return spectra.contains(qudit); }

  double ladderElement(int64_t qudit, int64_t upper) const {
    auto spectrum = spectra.find(qudit);
    return spectrum == spectra.end() ? std::sqrt(static_cast<double>(upper))
                                     : spectrum->second.neighbours[upper - 1];
  }

  /// The per-carrier offsets and normalized adjacent matrix elements use the
  /// same physical IDs and truncation as mode selection.
  LogicalResult addSpectra(ModuleOp module, SmallVectorImpl<Value> &products) {
    auto attr = module->getAttrOfType<DenseF64ArrayAttr>("pulse.qudit_spectra");
    if (!module->hasAttr("pulse.qudit_spectra"))
      return success();
    auto invalid = [&]() {
      return module.emitError("invalid pulse.qudit_spectra record");
    };
    if (!attr)
      return invalid();
    ArrayRef<double> records = attr.asArrayRef();
    while (!records.empty()) {
      constexpr double maxExactInteger = 9007199254740991.0;
      if (records.size() < 2 || !(records[0] >= 0) ||
          records[0] > maxExactInteger || std::floor(records[0]) != records[0])
        return invalid();
      int64_t qudit = static_cast<int64_t>(records[0]);
      int64_t levels = levelsOf(qudit);
      if (!simulated(qudit) || levels < 2 || records[1] != levels ||
          static_cast<uint64_t>(levels) > (records.size() - 1) / 2 ||
          spectra.count(qudit))
        return invalid();
      records = records.drop_front(2);
      auto offsets = records.take_front(levels);
      auto neighbours = records.slice(levels, levels - 1);
      records = records.drop_front(2 * levels - 1);
      if (llvm::any_of(offsets,
                       [](double value) { return !std::isfinite(value); }) ||
          llvm::any_of(neighbours,
                       [](double value) {
                         return !std::isfinite(value) || value < 0;
                       }) ||
          neighbours.front() != 1.0)
        return invalid();
      spectra.try_emplace(qudit, QuditSpectrum{offsets, neighbours});
      SmallVector<double> diagonal(2 * levels * levels, 0.0);
      for (auto [level, offset] : llvm::enumerate(offsets))
        diagonal[2 * level * (levels + 1)] = offset;
      products.push_back(
          matrixProduct({matrix(qudit, diagonal)}, 2.0 * M_PI * 1.0e-9));
    }
    return success();
  }

  Value leaf(int64_t qudit, StringRef kind, bool spectral = false) {
    auto handlerTy = qop::HandlerType::get(b.getContext());
    int64_t d = levelsOf(qudit);
    int64_t mode = qudit;
    if (!modeOf.empty()) {
      auto it = modeOf.find(qudit);
      if (it == modeOf.end()) {
        outside = qudit;
        mode = 0;
      } else {
        mode = it->second;
      }
    }
    auto parsed = qop::symbolizeHandlerKind(kind);
    // One transition's quadratures, "transition_x_<lower>_<upper>" (and
    // _y_): what a line that states its transition drives on a model that
    // drives that transition alone.
    if (kind.starts_with("transition_")) {
      SmallVector<StringRef, 4> parts;
      kind.split(parts, '_');
      int64_t lower = 0, upper = 1;
      parts[2].getAsInteger(10, lower);
      parts[3].getAsInteger(10, upper);
      SmallVector<double> data(2 * d * d, 0.0);
      auto set = [&](int64_t row, int64_t column, double re, double im) {
        data[2 * (column * d + row)] += re;
        data[2 * (column * d + row) + 1] += im;
      };
      const double weight = spectral && upper == lower + 1
                                ? ladderElement(qudit, upper) /
                                      std::sqrt(static_cast<double>(upper))
                                : 1.0;
      if (parts[1] == "x") {
        set(lower, upper, weight, 0.0);
        set(upper, lower, weight, 0.0);
      } else {
        set(upper, lower, 0.0, weight);
        set(lower, upper, 0.0, -weight);
      }
      auto type = RankedTensorType::get({d, d, 2}, b.getF64Type());
      auto tensor = arith::ConstantOp::create(
          b, loc, DenseFPElementsAttr::get(type, ArrayRef<double>(data)));
      return qop::MatrixLeafOp::create(b, loc, handlerTy,
                                       b.getDenseI64ArrayAttr({mode}), tensor,
                                       b.getDenseI64ArrayAttr({d}));
    }
    if (d == 2 && parsed) {
      auto target =
          arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(mode));
      return qop::SpinOp::create(
          b, loc, handlerTy, target,
          qop::HandlerKindAttr::get(b.getContext(), *parsed));
    }
    // Column-major, interleaved real and imaginary parts.
    SmallVector<double> data(2 * d * d, 0.0);
    auto set = [&](int64_t row, int64_t column, double re, double im) {
      data[2 * (column * d + row)] += re;
      data[2 * (column * d + row) + 1] += im;
    };
    for (int64_t n = 1; n < d; ++n) {
      double amplitude = spectral ? ladderElement(qudit, n)
                                  : std::sqrt(static_cast<double>(n));
      // a |n> = sqrt(n) |n-1>: entry (n-1, n); a^dagger: entry (n, n-1).
      if (kind == "spin_x") {
        set(n - 1, n, amplitude, 0.0);
        set(n, n - 1, amplitude, 0.0);
      } else if (kind == "spin_y") {
        set(n, n - 1, 0.0, amplitude);
        set(n - 1, n, 0.0, -amplitude);
      } else if (kind == "spin_lowering") {
        set(n - 1, n, amplitude, 0.0);
      } else if (kind == "spin_raising") {
        set(n, n - 1, amplitude, 0.0);
      }
    }
    for (int64_t n = 0; n < d; ++n) {
      double level = static_cast<double>(n);
      if (kind == "spin_z")
        set(n, n, 1.0 - 2.0 * level, 0.0);
      else if (kind == "spin_i")
        set(n, n, 1.0, 0.0);
      else if (kind == "number")
        set(n, n, level, 0.0);
      else if (kind == "anharmonic")
        set(n, n, level * (level - 1.0), 0.0);
    }
    auto type = RankedTensorType::get({d, d, 2}, b.getF64Type());
    auto tensor = arith::ConstantOp::create(
        b, loc, DenseFPElementsAttr::get(type, ArrayRef<double>(data)));
    return qop::MatrixLeafOp::create(b, loc, handlerTy,
                                     b.getDenseI64ArrayAttr({mode}), tensor,
                                     b.getDenseI64ArrayAttr({d}));
  }

  Value product(ArrayRef<std::pair<int64_t, StringRef>> factors, double re,
                double im = 0.0, bool spectral = false) {
    SmallVector<Value> leaves;
    for (auto [qudit, kind] : factors)
      leaves.push_back(leaf(qudit, kind, spectral));
    auto scalar = qop::ConstScalarOp::create(
        b, loc, qop::ScalarType::get(b.getContext()), b.getF64FloatAttr(re),
        b.getF64FloatAttr(im));
    return qop::MakeProductOp::create(
        b, loc, qop::ProductType::get(b.getContext()), scalar, leaves);
  }

  Value drive(int64_t qudit, StringRef kind, StringRef callbackName,
              const WaveformCallbackData &callback, bool spectral) {
    return timed({{qudit, kind}}, callbackName, callback, spectral);
  }

  /// A drive of transition (`lower`, `upper`) alone of `qudit`, a qudit with
  /// a carrier per transition: |lower><upper| + |upper><lower| (`y` false)
  /// or i (|upper><lower| - |lower><upper|) (`y` true), matrix element 1,
  /// as spin_x and spin_y are on two levels, with the coefficient of
  /// `callback`.
  Value driveTransition(int64_t qudit, int64_t lower, int64_t upper, bool y,
                        StringRef callbackName,
                        const WaveformCallbackData &callback, bool spectral) {
    Value scalar = callbackScalar(callbackName, callback);
    const int64_t d = levelsOf(qudit);
    int64_t mode = qudit;
    if (!modeOf.empty()) {
      auto it = modeOf.find(qudit);
      mode = it == modeOf.end() ? 0 : it->second;
      if (it == modeOf.end())
        outside = qudit;
    }
    // Column-major, interleaved real and imaginary parts, as leaf's.
    SmallVector<double> data(2 * d * d, 0.0);
    auto set = [&](int64_t row, int64_t column, double re, double im) {
      data[2 * (column * d + row)] = re;
      data[2 * (column * d + row) + 1] = im;
    };
    const double weight = spectral && upper == lower + 1
                              ? ladderElement(qudit, upper) /
                                    std::sqrt(static_cast<double>(upper))
                              : 1.0;
    if (y) {
      set(upper, lower, 0.0, weight);
      set(lower, upper, 0.0, -weight);
    } else {
      set(upper, lower, weight, 0.0);
      set(lower, upper, weight, 0.0);
    }
    auto type = RankedTensorType::get({d, d, 2}, b.getF64Type());
    auto tensor = arith::ConstantOp::create(
        b, loc, DenseFPElementsAttr::get(type, ArrayRef<double>(data)));
    Value leaf = qop::MatrixLeafOp::create(
        b, loc, qop::HandlerType::get(b.getContext()),
        b.getDenseI64ArrayAttr({mode}), tensor, b.getDenseI64ArrayAttr({d}));
    return qop::MakeProductOp::create(b, loc,
                                      qop::ProductType::get(b.getContext()),
                                      scalar, ValueRange{leaf});
  }

  /// The d x d matrix of `qudit` with the (row, column, value) `entries`,
  /// as a product with coefficient 1; nothing if an entry is outside it.
  std::optional<Value>
  entries(int64_t qudit,
          ArrayRef<std::tuple<int64_t, int64_t, double>> entries) {
    const int64_t d = levelsOf(qudit);
    int64_t mode = qudit;
    if (!modeOf.empty()) {
      auto it = modeOf.find(qudit);
      mode = it == modeOf.end() ? 0 : it->second;
      if (it == modeOf.end())
        outside = qudit;
    }
    // Column-major, interleaved real and imaginary parts, as leaf's.
    SmallVector<double> data(2 * d * d, 0.0);
    for (auto [row, column, value] : entries) {
      if (row < 0 || column < 0 || row >= d || column >= d)
        return std::nullopt;
      data[2 * (column * d + row)] += value;
    }
    auto type = RankedTensorType::get({d, d, 2}, b.getF64Type());
    auto tensor = arith::ConstantOp::create(
        b, loc, DenseFPElementsAttr::get(type, ArrayRef<double>(data)));
    Value leaf = qop::MatrixLeafOp::create(
        b, loc, qop::HandlerType::get(b.getContext()),
        b.getDenseI64ArrayAttr({mode}), tensor, b.getDenseI64ArrayAttr({d}));
    auto scalar = qop::ConstScalarOp::create(
        b, loc, qop::ScalarType::get(b.getContext()), b.getF64FloatAttr(1.0),
        b.getF64FloatAttr(0.0));
    return qop::MakeProductOp::create(b, loc,
                                      qop::ProductType::get(b.getContext()),
                                      scalar, ValueRange{leaf});
  }

  /// The product of `factors` with the time-dependent coefficient of
  /// `callback`.
  Value timed(ArrayRef<std::pair<int64_t, StringRef>> factors,
              StringRef callbackName, const WaveformCallbackData &callback,
              bool spectral = false) {
    Value scalar = callbackScalar(callbackName, callback);
    SmallVector<Value> leaves;
    for (auto [qudit, kind] : factors)
      leaves.push_back(leaf(qudit, kind, spectral));
    return qop::MakeProductOp::create(
        b, loc, qop::ProductType::get(b.getContext()), scalar, leaves);
  }

  /// The time-dependent coefficient of `callback`, named `callbackName`.
  Value callbackScalar(StringRef callbackName,
                       const WaveformCallbackData &callback) {
    auto scalar = qop::CallbackScalarOp::create(
        b, loc, qop::ScalarType::get(b.getContext()),
        FlatSymbolRefAttr::get(b.getContext(), callbackName));
    scalar->setAttr("cudm.callback_kind", b.getI32IntegerAttr(callback.kind));
    // A parameter that depends on the program's float arguments is its
    // constant part plus (slot, argument) pairs with their coefficients.
    SmallVector<double> constants, coefficients;
    SmallVector<int64_t> arguments;
    for (auto [slot, parameter] : llvm::enumerate(callback.parameters)) {
      constants.push_back(parameter.constant);
      for (auto [argument, coefficient] : parameter.coefficients()) {
        arguments.push_back(static_cast<int64_t>(slot));
        arguments.push_back(argument);
        coefficients.push_back(coefficient);
      }
    }
    scalar->setAttr("cudm.callback_params", b.getDenseF64ArrayAttr(constants));
    if (!arguments.empty()) {
      scalar->setAttr("cudm.callback_param_arguments",
                      b.getDenseI64ArrayAttr(arguments));
      scalar->setAttr("cudm.callback_param_coefficients",
                      b.getDenseF64ArrayAttr(coefficients));
    }
    return scalar;
  }

  /// The projector |level><level| of `ancilla` times the number operator
  /// of `qudit`, with the coefficient of `callback`, whose parameters are
  /// constants (a readout crosstalk term).
  Value projectedNumber(int64_t ancilla, int64_t level, int64_t qudit,
                        StringRef callbackName,
                        const WaveformCallbackData &callback) {
    auto scalar = qop::CallbackScalarOp::create(
        b, loc, qop::ScalarType::get(b.getContext()),
        FlatSymbolRefAttr::get(b.getContext(), callbackName));
    scalar->setAttr("cudm.callback_kind", b.getI32IntegerAttr(callback.kind));
    SmallVector<double> constants;
    for (const Affine &parameter : callback.parameters)
      constants.push_back(parameter.constant);
    scalar->setAttr("cudm.callback_params", b.getDenseF64ArrayAttr(constants));
    SmallVector<Value> leaves{projector(ancilla, level), leaf(qudit, "number")};
    return qop::MakeProductOp::create(
        b, loc, qop::ProductType::get(b.getContext()), scalar, leaves);
  }

  /// The constant `re` times |i><i| of `first` times |j><j| of `second`: a
  /// static term between named levels. Each level is below its qudit's
  /// level count.
  Value levelsProduct(int64_t first, int64_t i, int64_t second, int64_t j,
                      double re) {
    SmallVector<Value> leaves{projector(first, i), projector(second, j)};
    auto scalar = qop::ConstScalarOp::create(
        b, loc, qop::ScalarType::get(b.getContext()), b.getF64FloatAttr(re),
        b.getF64FloatAttr(0.0));
    return qop::MakeProductOp::create(
        b, loc, qop::ProductType::get(b.getContext()), scalar, leaves);
  }

  /// The projector |level><level| of `qudit`, as a d x d matrix like leaf's.
  Value projector(int64_t qudit, int64_t level) {
    const int64_t d = levelsOf(qudit);
    int64_t mode = qudit;
    if (!modeOf.empty()) {
      auto it = modeOf.find(qudit);
      mode = it == modeOf.end() ? 0 : it->second;
      if (it == modeOf.end())
        outside = qudit;
    }
    SmallVector<double> data(2 * d * d, 0.0);
    data[2 * (level * d + level)] = 1.0;
    auto type = RankedTensorType::get({d, d, 2}, b.getF64Type());
    auto tensor = arith::ConstantOp::create(
        b, loc, DenseFPElementsAttr::get(type, ArrayRef<double>(data)));
    return qop::MatrixLeafOp::create(
        b, loc, qop::HandlerType::get(b.getContext()),
        b.getDenseI64ArrayAttr({mode}), tensor, b.getDenseI64ArrayAttr({d}));
  }

  /// The d x d matrix `data` (column-major, real and imaginary parts
  /// interleaved, as `leaf` builds one) on the simulated qudit `qudit`.
  Value matrix(int64_t qudit, ArrayRef<double> data) {
    const int64_t d = levelsOf(qudit);
    int64_t mode = qudit;
    if (!modeOf.empty())
      mode = modeOf.lookup(qudit);
    auto type = RankedTensorType::get({d, d, 2}, b.getF64Type());
    auto tensor =
        arith::ConstantOp::create(b, loc, DenseFPElementsAttr::get(type, data));
    return qop::MatrixLeafOp::create(
        b, loc, qop::HandlerType::get(b.getContext()),
        b.getDenseI64ArrayAttr({mode}), tensor, b.getDenseI64ArrayAttr({d}));
  }

  /// The product of `leaves` with the constant `re`, or with the
  /// coefficient of `callback` (whose parameters are constants) when it
  /// is given.
  Value matrixProduct(ArrayRef<Value> leaves, double re,
                      const WaveformCallbackData *callback = nullptr,
                      StringRef callbackName = {}) {
    Value scalar;
    if (!callback) {
      scalar = qop::ConstScalarOp::create(
          b, loc, qop::ScalarType::get(b.getContext()), b.getF64FloatAttr(re),
          b.getF64FloatAttr(0.0));
    } else {
      auto timed = qop::CallbackScalarOp::create(
          b, loc, qop::ScalarType::get(b.getContext()),
          FlatSymbolRefAttr::get(b.getContext(), callbackName));
      timed->setAttr("cudm.callback_kind", b.getI32IntegerAttr(callback->kind));
      SmallVector<double> constants;
      for (const Affine &parameter : callback->parameters)
        constants.push_back(parameter.constant);
      timed->setAttr("cudm.callback_params", b.getDenseF64ArrayAttr(constants));
      scalar = timed;
    }
    return qop::MakeProductOp::create(b, loc,
                                      qop::ProductType::get(b.getContext()),
                                      scalar, SmallVector<Value>(leaves));
  }

private:
  OpBuilder &b;
  Location loc;
  const DenseMap<int64_t, int64_t> &levels;
  const DenseMap<int64_t, int64_t> &modeOf;
  DenseMap<int64_t, QuditSpectrum> spectra;
  std::optional<int64_t> outside;
};

/// The transition that drive `op` on qudit `qudit` (of `levels` simulated
/// levels) drives: the one its tone's `pulse.tone` names, else that of the
/// line's own tone: on a qudit with a carrier per transition, the
/// transition its line states (`lineTransition`, a named line's), else
/// (0, 1). A tone that names one drives only a qudit with a carrier per
/// transition (in `carriers`) that has its upper level. None, with an error
/// on `op` and its text as the module's `kInvalidValueAttr`, otherwise.
LLVM_ATTRIBUTE_NOINLINE static std::optional<std::pair<int64_t, int64_t>>
driveTransitionOf(Operation *op, int64_t qudit, pulse::ToneRoots &toneRoots,
                  const llvm::SmallDenseSet<int64_t, 4> &carriers,
                  int64_t levels, DenseI64ArrayAttr lineTransition) {
  Operation *root = toneRoots(op->getOperand(2));
  auto named =
      root ? root->getAttrOfType<DenseI64ArrayAttr>(pulse::kTransitionAttr)
           : DenseI64ArrayAttr();
  if (!named || named.size() != 2) {
    if (!lineTransition || lineTransition.size() != 2 || !carriers.count(qudit))
      return std::make_pair(int64_t(0), int64_t(1));
    named = lineTransition;
  }
  const int64_t lower = named[0], upper = named[1];
  if (upper < levels && carriers.count(qudit))
    return std::make_pair(lower, upper);
  std::string text = "the tone of transition (" + std::to_string(lower) + ", " +
                     std::to_string(upper) +
                     ") of a qudit with a carrier per transition drives "
                     "qudit " +
                     std::to_string(qudit);
  if (upper >= levels)
    text += ", simulated with " + std::to_string(levels) +
            " levels; simulate it with the levels of that transition";
  else
    text += ", which has a ladder in the system simulated; simulate the "
            "program with the system it was compiled for";
  op->emitError(text);
  // A value the simulation call gave (its levels or its quantum system):
  // for a caller that raises it as its own error.
  if (auto module = op->getParentOfType<ModuleOp>())
    module->setAttr(pulse::kInvalidValueAttr,
                    StringAttr::get(op->getContext(), text));
  return std::nullopt;
}

/// The collapse operators of the qudits that state their decay per
/// transition (module attribute `pulse.collapse_operators`): for each, the
/// qudit, its number of entries, then each entry's row, column and
/// amplitude, one matrix leaf on that qudit. Out of line, so that a program
/// without them lowers as before.
LLVM_ATTRIBUTE_NOINLINE static LogicalResult
appendStatedCollapseOperators(ModuleOp module, DenseF64ArrayAttr data,
                              QuditOperators &ops, OpBuilder &b, Location loc,
                              Type opTy, SmallVector<Value> &collapseOps) {
  ArrayRef<double> values = data.asArrayRef();
  size_t at = 0;
  while (at < values.size()) {
    if (at + 2 > values.size()) {
      module.emitError("pulse.collapse_operators ends inside an operator");
      return failure();
    }
    const auto qudit = static_cast<int64_t>(values[at]);
    const auto count = static_cast<int64_t>(values[at + 1]);
    at += 2;
    if (count < 1 || at + 3 * static_cast<size_t>(count) > values.size()) {
      module.emitError("pulse.collapse_operators ends inside an operator");
      return failure();
    }
    SmallVector<std::tuple<int64_t, int64_t, double>> entries;
    for (int64_t k = 0; k < count; ++k, at += 3)
      entries.emplace_back(static_cast<int64_t>(values[at]),
                           static_cast<int64_t>(values[at + 1]),
                           values[at + 2]);
    auto product = ops.entries(qudit, entries);
    if (!product) {
      module.emitError("pulse.collapse_operators gives qudit ")
          << qudit << " an entry outside its " << ops.levelsOf(qudit)
          << " levels";
      return failure();
    }
    collapseOps.push_back(
        qop::MakeSumOp::create(b, loc, opTy, ValueRange{*product}));
  }
  return success();
}

/// The terms of the couplings that state their own operator (module
/// attribute `pulse.operator_terms`, written beside the exchange couplings'
/// `pulse.coupling_pairs`): records of qudit a, qudit b, 0 for a static
/// term or 1 for one that turns, the quadrature, the rate in rad/ns, the
/// amplitude in rad/ns, the levels of a and of b, then the matrix of a and
/// the matrix of b (each as `QuditOperators::matrix` takes it). A static
/// term is amplitude X (x) Y; one that turns is amplitude / 2 times the
/// cosine (quadrature 0) or the sine (quadrature 1) of rate t, times X (x)
/// Y, as an exchange coupling of detuned qudits turns. Out of line, so
/// that a program without such a coupling lowers as before.
LLVM_ATTRIBUTE_NOINLINE static LogicalResult
appendOperatorTerms(ModuleOp module, DenseF64ArrayAttr terms,
                    QuditOperators &ops, SmallVectorImpl<Value> &products) {
  ArrayRef<double> values = terms.asArrayRef();
  auto integer = [](double value, int64_t &out) {
    if (!(value >= 0.0 && value < 9.0e15) || value != std::floor(value))
      return false;
    out = static_cast<int64_t>(value);
    return true;
  };
  size_t at = 0;
  int index = 0;
  while (at < values.size()) {
    int64_t a, qb, kind, da, db;
    if (values.size() - at < 8 || !integer(values[at], a) ||
        !integer(values[at + 1], qb) || !integer(values[at + 2], kind) ||
        kind > 1 || !integer(values[at + 6], da) ||
        !integer(values[at + 7], db)) {
      module.emitError("pulse.operator_terms has a malformed record at ") << at;
      return failure();
    }
    const double quadrature = values[at + 3];
    const double rate = values[at + 4];
    const double amplitude = values[at + 5];
    at += 8;
    const size_t sizeA = static_cast<size_t>(2 * da * da);
    const size_t sizeB = static_cast<size_t>(2 * db * db);
    if (!ops.simulated(a) || !ops.simulated(qb) || da != ops.levelsOf(a) ||
        db != ops.levelsOf(qb) || values.size() - at < sizeA + sizeB) {
      module.emitError("pulse.operator_terms names qudits ")
          << a << " and " << qb << " with " << da << " and " << db
          << " levels, which the simulation does not have";
      return failure();
    }
    SmallVector<Value, 2> leaves{
        ops.matrix(a, values.slice(at, sizeA)),
        ops.matrix(qb, values.slice(at + sizeA, sizeB))};
    at += sizeA + sizeB;
    if (kind == 0) {
      products.push_back(ops.matrixProduct(leaves, amplitude));
      continue;
    }
    // A square callback from t = 0 that never ends: (amplitude / 2)
    // cos(rate t), or sin(rate t) in quadrature 1.
    WaveformCallbackData callback{1,
                                  {0.0, std::numeric_limits<double>::max(),
                                   amplitude, 0.0, 0.0, 0.0, 0.0, 0.0,
                                   quadrature, rate}};
    products.push_back(
        ops.matrixProduct(leaves, 0.0, &callback,
                          "coupling_operator_" + std::to_string(index++)));
  }
  return success();
}

/// The records of `pulse.operator_terms` (see appendOperatorTerms) of the
/// coupling of qudits `a` and `c`, in either order: for each, its qudits as
/// the coupling names them, its quadrature and rate, and the matrices of
/// its two qudits. A pulse on the pair's coupling line scales each by the
/// change of the coupling's control (kMappedSamples, what 3), turning as
/// the record turns. Empty for a pair whose coupling states no operator.
struct OperatorRecord {
  int64_t a, b;
  double quadrature, rate;
  ArrayRef<double> matrixA, matrixB;
};
LLVM_ATTRIBUTE_NOINLINE static SmallVector<OperatorRecord>
operatorRecordsOf(ModuleOp module, int64_t a, int64_t c) {
  SmallVector<OperatorRecord> found;
  auto terms = module->getAttrOfType<DenseF64ArrayAttr>("pulse.operator_terms");
  if (!terms)
    return found;
  ArrayRef<double> values = terms.asArrayRef();
  size_t at = 0;
  // appendOperatorTerms has checked the records before this is asked.
  while (values.size() - at >= 8) {
    const auto qa = static_cast<int64_t>(values[at]);
    const auto qb = static_cast<int64_t>(values[at + 1]);
    const auto da = static_cast<size_t>(values[at + 6]);
    const auto db = static_cast<size_t>(values[at + 7]);
    const double quadrature = values[at + 3];
    const double rate = values[at + 4];
    at += 8;
    const size_t sizeA = 2 * da * da, sizeB = 2 * db * db;
    if (values.size() - at < sizeA + sizeB)
      break;
    if ((qa == a && qb == c) || (qa == c && qb == a))
      found.push_back({qa, qb, quadrature, rate, values.slice(at, sizeA),
                       values.slice(at + sizeA, sizeB)});
    at += sizeA + sizeB;
  }
  return found;
}

/// The readout crosstalk terms of the program's readouts on this path
/// (module attributes `pulse.crosstalk_pairs`, `pulse.crosstalk_chi_hz` and
/// `pulse.readout_resonators`): for each readout of a qudit z that an entry
/// names and each level k of z, |k><k|_z n_d times 2 pi chi_k n_k(t), with
/// n_k the photons of z's resonator (ReadoutPhotons.h) while the readout
/// plays and as it rings down. Out of line, so that a program without
/// readout crosstalk lowers as before.
LLVM_ATTRIBUTE_NOINLINE static LogicalResult
appendReadoutCrosstalk(ModuleOp module, func::FuncOp mainFunc,
                       DenseI64ArrayAttr pairs, const pulse::Path &path,
                       double clockGHz, std::optional<double> windowStart,
                       std::optional<double> windowEnd, QuditOperators &ops,
                       SmallVector<Value> &products) {
  auto chis =
      module->getAttrOfType<DenseF64ArrayAttr>("pulse.crosstalk_chi_hz");
  auto resonators =
      module->getAttrOfType<DenseF64ArrayAttr>("pulse.readout_resonators");
  if (!chis || !resonators || pairs.size() % 3 != 0 ||
      resonators.size() % 6 != 0) {
    module.emitError("pulse.crosstalk_pairs needs pulse.crosstalk_chi_hz and "
                     "pulse.readout_resonators");
    return failure();
  }
  // Each entry: the qudit read out, the qudit shifted, and the shift per
  // photon by the level of the qudit read out (a higher level takes the
  // last).
  struct Entry {
    int64_t readOut, shifted;
    ArrayRef<double> chiHz;
  };
  SmallVector<Entry> entries;
  size_t at = 0;
  for (size_t i = 0; i < pairs.size(); i += 3) {
    const int64_t count = pairs[i + 2];
    if (count < 1 || at + static_cast<size_t>(count) > chis.size()) {
      module.emitError("pulse.crosstalk_chi_hz is shorter than "
                       "pulse.crosstalk_pairs says");
      return failure();
    }
    entries.push_back(
        {pairs[i], pairs[i + 1], chis.asArrayRef().slice(at, count)});
    at += count;
  }
  // Each resonator: [qudit, chi Hz, linewidth Hz, f_r Hz, 1 if f_r is
  // given (else at the tone), photons at an envelope of 1].
  std::map<int64_t, cudaq_pulse::ReadoutResonator> byQudit;
  ArrayRef<double> r = resonators.asArrayRef();
  for (size_t i = 0; i < r.size(); i += 6)
    byQudit[static_cast<int64_t>(r[i])] = {r[i + 3], r[i + 4] == 0.0, r[i + 1],
                                           r[i + 2], r[i + 5]};

  pulse::AllocationTracer trace;
  SmallVector<std::pair<pulse::Occurrence, int64_t>> found;
  pulse::ExecutionWalker walker(clockGHz, path);
  walker.readoutTones = true;
  // The pulses that drive a resonator: each readout's, and each probe's
  // (an acquisition only listens).
  auto played = [&](const pulse::Occurrence &occurrence) {
    Operation *allocation = trace(occurrence.op->getOperand(0));
    const int64_t qudit = allocation ? pulse::quditOf(allocation) : -1;
    if (byQudit.count(qudit))
      found.push_back({occurrence, qudit});
  };
  walker.onReadout = [&](const pulse::Occurrence &occurrence,
                         const pulse::MeasurementKey &) {
    if (isa<pulse::ReadoutOp>(occurrence.op))
      played(occurrence);
    return false;
  };
  walker.onTimed = [&](const pulse::Occurrence &occurrence) {
    if (pulse::isOneOf<pulse::ProbeOp>(occurrence.op))
      played(occurrence);
  };
  if (!walker.run(mainFunc)) {
    if (walker.needsValues)
      pulse::markNeedsValues(walker.errorOp);
    walker.errorOp->emitError(walker.error);
    return failure();
  }

  const double stepNs = 1.0 / clockGHz;
  int index = 0;
  for (auto &[occurrence, readOut] : found) {
    Operation *readout = occurrence.op;
    const Value pulseOf = readout->getOperand(1);
    // Clang < 16 cannot capture a structured binding by name.
    const int64_t readQudit = readOut;
    if (!ops.simulated(readQudit) ||
        llvm::none_of(entries, [&](const Entry &entry) {
          return entry.readOut == readQudit && ops.simulated(entry.shifted);
        }))
      continue;
    // Only a readout whose photons can reach into the window: its
    // drive and the most its resonator rings down after.
    {
      const double startNs = occurrence.startCycles / clockGHz;
      const double mostNs =
          occurrence.durationCycles / clockGHz +
          cudaq_pulse::readoutRingDownSteps(byQudit[readOut], stepNs) * stepNs;
      if ((windowEnd && startNs >= *windowEnd) ||
          (windowStart && startNs + mostNs <= *windowStart))
        continue;
    }
    if (!occurrence.tone.frequencyHz.isConstant()) {
      pulse::markNeedsValues(readout);
      readout->emitError("readout crosstalk needs this readout's tone "
                         "frequency as a number where it plays; it depends "
                         "on the program's float arguments");
      return failure();
    }
    const double toneHz = occurrence.tone.frequencyHz.constant;
    const double startNs = occurrence.startCycles / clockGHz;
    const double durationNs = occurrence.durationCycles / clockGHz;
    std::vector<std::complex<double>> drive;
    for (int64_t k = 0; k < occurrence.durationCycles; ++k) {
      auto value =
          envelopeAt(pulseOf, (k + 0.5) * stepNs, durationNs, clockGHz);
      if (!value) {
        pulse::markNeedsValues(readout);
        readout->emitError("readout crosstalk needs this readout's envelope; "
                           "use built-in or custom_samples waveforms with "
                           "constant parameters");
        return failure();
      }
      drive.push_back(*value);
    }
    cudaq_pulse::ReadoutResonator resonator = byQudit[readOut];
    // A resonator without a stated frequency sits at the tone its line
    // started the program at, so that a later frequency change detunes it.
    if (resonator.atTone) {
      if (!occurrence.tone.frameFrequencyHz.isConstant()) {
        pulse::markNeedsValues(readout);
        readout->emitError(
            "readout crosstalk needs the frequency this readout's line starts "
            "the program at, where a resonator without a stated frequency_hz "
            "sits, as a number; it depends on the program's float arguments");
        return failure();
      }
      resonator.frequencyHz = occurrence.tone.frameFrequencyHz.constant;
      resonator.atTone = false;
    }
    // The photons by level of the qudit read out, worked out once.
    std::map<int64_t, std::vector<double>> photons;
    for (const Entry &entry : entries) {
      if (entry.readOut != readOut || !ops.simulated(entry.shifted))
        continue;
      for (int64_t level = 0; level < ops.levelsOf(readOut); ++level) {
        auto &levelPhotons = photons[level];
        if (levelPhotons.empty())
          levelPhotons = cudaq_pulse::readoutPhotons(
              resonator, static_cast<int>(level), toneHz, drive, stepNs);
        const double spanNs = static_cast<double>(levelPhotons.size()) * stepNs;
        if ((windowEnd && startNs >= *windowEnd) ||
            (windowStart && startNs + spanNs <= *windowStart))
          continue;
        const double chiHz =
            entry.chiHz[std::min<size_t>(level, entry.chiHz.size() - 1)];
        WaveformCallbackData callback{
            7, {startNs, spanNs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
        // A sampled callback's value is half its sample (WaveformCallback.h).
        for (double n : levelPhotons)
          callback.parameters.push_back(2.0 * (2.0 * M_PI * chiHz * 1.0e-9) *
                                        n);
        products.push_back(ops.projectedNumber(
            readOut, level, entry.shifted,
            "readout_crosstalk_" + std::to_string(index++), callback));
      }
    }
  }
  return success();
}

/// One callback for every occurrence of a drive op, when each occurrence
/// differs from the first only by a fixed start period and phase step per
/// enclosing loop and every iteration plays. `callback` is the first
/// occurrence's; the other occurrences of the same op can differ from it
/// only in their timing.
static std::optional<WaveformCallbackData>
pulseTrain(ArrayRef<pulse::Occurrence> occurrences,
           const WaveformCallbackData &callback, double clockGHz,
           double qubitFrequencyHz) {
  Operation *op = occurrences.front().op;
  auto loops = pulse::enclosingLoops(op);
  if (loops.empty())
    return std::nullopt;
  const size_t depth = loops.size();
  int64_t total = 1;
  SmallVector<int64_t> counts, strides(depth, 1);
  for (auto loop : loops) {
    counts.push_back(pulse::constantTripCount(loop).value_or(0));
    total *= counts.back();
  }
  if (static_cast<int64_t>(occurrences.size()) != total || total < 2)
    return std::nullopt;
  for (size_t level = depth - 1; level > 0; --level)
    strides[level - 1] = strides[level] * counts[level];

  // The occurrences must come in iteration order, one per iteration.
  const double offset = phaseOffsetOf(op);
  SmallVector<DriveTiming> timing;
  timing.reserve(occurrences.size());
  std::vector<int64_t> expected(depth, 0);
  for (const pulse::Occurrence &occurrence : occurrences) {
    if (occurrence.iteration != expected)
      return std::nullopt;
    timing.push_back(
        driveTiming(occurrence, clockGHz, qubitFrequencyHz, offset));
    for (size_t level = depth; level-- > 0;) {
      if (++expected[level] < counts[level])
        break;
      expected[level] = 0;
    }
  }

  const DriveTiming &base = timing.front();
  SmallVector<double> periods(depth, 0.0);
  SmallVector<Affine> steps(depth, 0.0);
  for (size_t level = 0; level < depth; ++level) {
    if (counts[level] < 2)
      continue;
    const DriveTiming &next = timing[strides[level]];
    periods[level] = next.startNs - base.startNs;
    steps[level] = next.phase - base.phase;
    if (periods[level] <= 0.0)
      return std::nullopt;
  }
  for (auto [occurrence, t] : llvm::zip(occurrences, timing)) {
    double start = base.startNs;
    Affine phase = base.phase;
    for (auto [k, period, step] :
         llvm::zip(occurrence.iteration, periods, steps)) {
      start += k * period;
      phase += step * static_cast<double>(k);
    }
    if (std::abs(t.startNs - start) > 1e-9 || !t.phase.near(phase, 1e-9) ||
        t.durationNs != base.durationNs || t.detuning != base.detuning)
      return std::nullopt;
  }
  const auto &first = callback.parameters;
  SmallVector<Affine> header(first.begin(),
                             first.begin() + cudaq_pulse::kWaveformHeader);
  // Square pulses that abut with a continuous carrier phase are one longer
  // square pulse; fold such innermost levels into the duration.
  size_t levels = loops.size();
  auto tolerance = [](double b) { return 1e-9 * std::max(1.0, std::abs(b)); };
  while (callback.kind == 1 && levels > 0) {
    size_t level = levels - 1;
    const double duration = header[1].constant;
    const Affine advance = header[9] * duration;
    if (counts[level] >= 2 &&
        (std::abs(periods[level] - duration) > tolerance(duration) ||
         !steps[level].near(advance, tolerance(advance.constant))))
      break;
    header[1] = header[1] * static_cast<double>(counts[level]);
    --levels;
  }
  if (levels == 0) {
    WaveformCallbackData square{callback.kind, header};
    square.parameters.append(first.begin() + cudaq_pulse::kWaveformHeader,
                             first.end());
    return square;
  }
  WaveformCallbackData train{callback.kind | cudaq_pulse::kTrainFlag, header};
  train.parameters.push_back(static_cast<double>(levels));
  for (size_t level = 0; level < levels; ++level) {
    train.parameters.push_back(periods[level]);
    train.parameters.push_back(static_cast<double>(counts[level]));
    train.parameters.push_back(steps[level]);
  }
  train.parameters.append(first.begin() + cudaq_pulse::kWaveformHeader,
                          first.end());
  return train;
}

/// The callback kind of a pulse on a coupling line as this pass writes it:
/// custom samples (kind 7) that are the pulse's amplitude, in the unit of
/// the control the line reaches, not yet a coefficient. After the header
/// come what the term is (0: the qudit's frequency shift on its number
/// operator, 1: half its anharmonicity shift on n (n - 1), 2: the change of
/// the pair's exchange, 3: the change of a term of the operator a pair's
/// coupling states, operatorRecordsOf), its sign, the number of the line's
/// qudits and
/// their indices, then the samples, one per program cycle. The quantum
/// system's tuning or control maps them (runtime/_coupled.py); no
/// evaluator knows the kind, so a term nobody mapped fails where it is
/// evaluated.
constexpr int32_t kMappedSamples = 7 | 0x400;

/// Each drive of `driveOrder` once for each qudit its line names, with the
/// place of the qudit among them: one qudit, or on a broadcast line each of
/// the line's. Not inlined, like memberQudit: the pass is then compiled as
/// it is without them.
LLVM_ATTRIBUTE_NOINLINE SmallVector<std::pair<Operation *, unsigned>>
drivenQudits(ArrayRef<Operation *> driveOrder, pulse::AllocationTracer &trace) {
  SmallVector<std::pair<Operation *, unsigned>> driven;
  driven.reserve(driveOrder.size());
  for (Operation *op : driveOrder) {
    Operation *allocation = trace(op->getOperand(0));
    unsigned reached = allocation ? allocation->getNumOperands() : 1;
    for (unsigned member = 0; member < reached; ++member)
      driven.push_back({op, member});
  }
  return driven;
}

/// The index of qudit `member` of the qudits the line `allocation` names
/// (a broadcast line names several), or -1.
LLVM_ATTRIBUTE_NOINLINE int64_t memberQudit(Operation *allocation,
                                            unsigned member) {
  auto alloc =
      allocation->getOperand(member).getDefiningOp<pulse::QuditAllocOp>();
  return alloc ? alloc.getQuditAttr().getInt() : -1;
}

struct PulseToQOpPass
    : public PassWrapper<PulseToQOpPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PulseToQOpPass)

  StringRef getArgument() const final { return "pulse-to-qop"; }
  StringRef getDescription() const final {
    return "Lower pulse dialect ops to qop Hamiltonian/Lindblad construction";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<qop::QOpDialect>();
    registry.insert<arith::ArithDialect>();
    registry.insert<func::FuncDialect>();
  }

  void runOnOperation() override {
    auto module = getOperation();
    // Asked once of the module (Variant.h). What a pulse on a coupling
    // line does is the quantum system's to say (its tunings and controls),
    // which this pass does not hold: it writes the pulse's samples as a
    // term for whoever asked with `pulse.simulate_coupling_lines` to map
    // (see kMappedSamples), and refuses a module nobody asked that of.
    if (pulse::saysCouplingLines(module)) [[unlikely]]
      if (pulse::holdsCouplingLine(module)) {
        auto asked =
            module->getAttrOfType<BoolAttr>("pulse.simulate_coupling_lines");
        if (!asked || !asked.getValue()) {
          module.emitError(pulse::kNoOperatorProgram);
          pulse::lastRefusal = pulse::Refusal::NotSimulated;
          return signalPassFailure();
        }
        return lower<true>(module);
      }
    lower<false>(module);
  }

  /// The lowering of `module`. `Coupled` is the lowering of a module that
  /// holds a coupling line: the same code, with the walk that reports the
  /// pulses on coupling lines and their terms compiled in. A module
  /// without one runs the other, which has neither.
  template <bool Coupled>
  void lower(ModuleOp module) {
    OpBuilder b(module.getContext());

    func::FuncOp mainFunc;
    module.walk([&](func::FuncOp fn) {
      if (fn.getName() == "main")
        mainFunc = fn;
    });
    if (!mainFunc) {
      module.emitError("no @main function found");
      return signalPassFailure();
    }
    // A loop that is left at run time is not walked yet.
    if (pulse::leaveIfVerified() &&
        failed(pulse::refuseLeaveIf(
            module, "the lowering to the simulator (pulse-to-qop)")))
        [[unlikely]]
      return signalPassFailure();

    const double clockGHz = pulse::clockGHz(module);

    const pulse::LineGrid lineGrid(module);
    // The simulated quantum system. Its frequencies are the qudits' own,
    // which differ from the tones the program was compiled at when it is
    // simulated on another system; a qudit it gives none for is at its drive
    // line's tone.
    auto system = module->getAttrOfType<pulse::QuantumSystemAttr>(
        pulse::kQuantumSystemAttr);
    auto field = [&](auto get) {
      return system ? get(system) : decltype(get(system))();
    };
    DenseMap<int64_t, double> quditFreqHz;
    if (auto frequencies =
            field([](auto qs) { return qs.getQuditFrequencyHz(); }))
      for (auto [index, frequency] : llvm::enumerate(frequencies.asArrayRef()))
        quditFreqHz[static_cast<int64_t>(index)] = frequency;
    DenseMap<int64_t, int64_t> levels;
    if (auto counts = field([](auto qs) { return qs.getLevelCounts(); }))
      for (auto [index, d] : llvm::enumerate(counts.asArrayRef()))
        levels[static_cast<int64_t>(index)] = d;
    // The simulated qudits, one mode each in this order. Without it every
    // qudit index up to the largest is a mode.
    SmallVector<int64_t> modes;
    DenseMap<int64_t, int64_t> modeOf;
    if (auto attr = module->getAttrOfType<DenseI64ArrayAttr>("pulse.modes")) {
      for (int64_t qudit : attr.asArrayRef()) {
        if (qudit < 0 || !modeOf.try_emplace(qudit, modes.size()).second) {
          module.emitError("pulse.modes must list distinct qudit indices");
          return signalPassFailure();
        }
        modes.push_back(qudit);
      }
      if (modes.empty()) {
        module.emitError("pulse.modes must list at least one qudit");
        return signalPassFailure();
      }
    }

    // Readouts are numbered in walk order for `pulse.path`.
    SmallVector<Operation *> readouts;
    Operation *notIq = nullptr;
    module.walk([&](Operation *op) {
      // A drive line nothing uses is dead, and standard passes erase it: its
      // frequency is not the qudit's.
      if (isa<pulse::GetDriveLineOp>(op) && !op->use_empty()) {
        if (int64_t qi = pulse::quditOf(op); qi >= 0)
          if (auto freqAttr = op->getAttrOfType<FloatAttr>("frequency_hz"))
            quditFreqHz.try_emplace(qi, freqAttr.getValueAsDouble());
      }
      if (auto readout = dyn_cast<pulse::ReadoutOp>(op)) {
        if (readout.getMode() != pulse::ReadoutMode::IQ && !notIq)
          notIq = op;
        readouts.push_back(op);
      }
      if (isa<pulse::AcquireOp>(op) ||
          op->getName().getStringRef() == "pulse.iq_acquire")
        readouts.push_back(op);
    });
    if (notIq) {
      notIq->emitError("readout mode ")
          << pulse::stringifyReadoutMode(
                 cast<pulse::ReadoutOp>(notIq).getMode())
          << " is not supported by the simulator yet; only iq is";
      return signalPassFailure();
    }
    const bool boundedClassical =
        module->hasAttr("pulse.bounded_classical_window");
    Operation *unanswered = nullptr;
    if (!boundedClassical)
      module.walk([&](Operation *op) {
        if (op->getName().getStringRef() == "classical.wait" &&
            !op->hasAttr("classical.answers")) {
          unanswered = op;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
    if (unanswered) {
      unanswered->emitError(
          "a program with classical calls evolves in intervals between their "
          "answers; lower it with each answer bound, as pulse.simulate() "
          "does");
      return signalPassFailure();
    }
    // Without its arguments, a variable wait stands at its lowest length. A
    // wait whose length is an answer takes it from the bound answer.
    Operation *unbound = nullptr;
    module.walk([&](pulse::WaitOp wait) {
      auto conversion =
          wait.getDuration().getDefiningOp<pulse::DurationFromIntOp>();
      IntegerAttr cycles;
      if (!wait->hasAttr("pulse.variable_wait") ||
          wait->hasAttr("classical.variable") ||
          (conversion &&
           matchPattern(conversion.getCycles(), m_Constant(&cycles))))
        return WalkResult::advance();
      unbound = wait;
      return WalkResult::interrupt();
    });
    if (unbound) {
      unbound->emitError("the length of this wait depends on the program's "
                         "float arguments; bind them (specialize the module) "
                         "before lowering it");
      return signalPassFailure();
    }
    pulse::Path path;
    auto pathAttr = module->getAttrOfType<ArrayAttr>("pulse.path");
    if (!readouts.empty() && !pathAttr) {
      readouts.front()->emitError(
          "a program that measures evolves in intervals between measurements; "
          "lower it along a measurement-outcome path (pulse.path), as "
          "pulse.simulate() does");
      return signalPassFailure();
    }
    if (pathAttr)
      for (Attribute entry : pathAttr) {
        auto values = dyn_cast<DenseI64ArrayAttr>(entry);
        if (!values || values.size() < 2 || values[0] < 0 ||
            values[0] >= static_cast<int64_t>(readouts.size())) {
          module.emitError("pulse.path entries are [readout, iteration..., "
                           "outcome] with a valid readout index");
          return signalPassFailure();
        }
        auto array = values.asArrayRef();
        path[{readouts[array.front()],
              std::vector<int64_t>(array.begin() + 1, array.end() - 1)}] =
            array.back();
      }

    std::optional<double> windowStart, windowEnd;
    if (auto attr = module->getAttrOfType<FloatAttr>("qop.t_start"))
      windowStart = attr.getValueAsDouble();
    if (auto attr = module->getAttrOfType<FloatAttr>("qop.t_end"))
      windowEnd = attr.getValueAsDouble();

    // Collect the drives played on this path, in execution order.
    int64_t endCycles = 0;
    std::map<pulse::MeasurementKey, double> measurementEndNs;
    SmallVector<Operation *> driveOrder;
    DenseMap<Operation *, SmallVector<pulse::Occurrence>> drives;
    // The drives at a coupling line's tone (a pump), with their tone's
    // frame as they start.
    std::conditional_t<Coupled, SmallVector<pulse::Occurrence>, std::monostate>
        pumped;
    pulse::ExecutionWalker walker(clockGHz, path);
    walker.onTimed = [&](const pulse::Occurrence &occurrence) {
      endCycles = std::max(endCycles,
                           occurrence.startCycles + occurrence.durationCycles);
    };
    walker.onDrive = [&](const pulse::Occurrence &occurrence) {
      double startNs = occurrence.startCycles / clockGHz;
      double endNs =
          (occurrence.startCycles + occurrence.durationCycles) / clockGHz;
      if ((windowEnd && startNs >= *windowEnd) ||
          (windowStart && endNs <= *windowStart))
        return;
      if constexpr (Coupled)
        if (isa<pulse::CouplingLineType>(
                occurrence.op->getOperand(0).getType())) {
          pumped.push_back(occurrence);
          return;
        }
      auto &list = drives[occurrence.op];
      if (list.empty())
        driveOrder.push_back(occurrence.op);
      list.push_back(occurrence);
    };
    if (boundedClassical)
      walker.onSubmit = [&](const pulse::Occurrence &occurrence) {
        if (!occurrence.op->hasAttr("classical.bound") &&
            (!windowEnd || occurrence.startCycles / clockGHz < *windowEnd)) {
          unanswered = occurrence.op;
          return true;
        }
        return false;
      };
    walker.onReadout = [&](const pulse::Occurrence &occurrence,
                           const pulse::MeasurementKey &key) {
      measurementEndNs[key] =
          (occurrence.startCycles + occurrence.durationCycles) / clockGHz;
      return false;
    };
    if (!walker.run(mainFunc)) {
      if (walker.needsValues)
        pulse::markNeedsValues(walker.errorOp);
      walker.errorOp->emitError(walker.error);
      // For a caller that raises the walk's failures as its own error.
      module->setAttr(
          pulse::kWalkFailureAttr,
          b.getStringAttr(pulse::walkFailure(walker.error, walker.errorOp)));
      return signalPassFailure();
    }
    if (unanswered) {
      unanswered->emitError("a classical call inside the CPU window needs "
                            "its answer bound");
      module->setAttr(pulse::kInvalidValueAttr,
                      b.getStringAttr("a classical call inside the CPU window "
                                      "needs its answer bound"));
      return signalPassFailure();
    }
    // The pulses on coupling lines of this path, from the walk that reports
    // them; they count for where the program ends.
    std::conditional_t<Coupled, SmallVector<pulse::coupled::Occurrence>,
                       std::monostate>
        couplingPulses;
    // The changes of the drive tones a coupling line's tone follows, by
    // qudit: when, and by how much (phase in rad, frequency in Hz).
    struct FollowedChange {
      double ns, phase, hz;
      bool known;
    };
    std::conditional_t<Coupled, std::map<int64_t, std::vector<FollowedChange>>,
                       std::monostate>
        followed;
    std::conditional_t<Coupled, pulse::coupled::ToneRoots, std::monostate>
        followRoots;
    // The refusal of a followed change its kept loop could not place.
    std::string unplaced;
    std::conditional_t<Coupled, llvm::SmallDenseSet<int64_t, 4>, std::monostate>
        followedSet;
    if constexpr (Coupled)
      module.walk([&](pulse::ToneOp tone) {
        if (auto said = tone->getAttrOfType<DenseI64ArrayAttr>(
                pulse::kCouplingToneAttr);
            said && said.size() == 4)
          for (unsigned k = 0; k < 2; ++k)
            if (said[2 * k + 1] != 0)
              followedSet.insert(said[2 * k]);
      });
    // The qudits whose drive tone `tone` is, that a coupling line's tone
    // follows (none for any other tone).
    auto followedQudits = [&](Value tone) {
      SmallVector<int64_t, 2> qudits;
      if constexpr (Coupled) {
        auto line = dyn_cast_or_null<pulse::GetDriveLineOp>(followRoots(tone));
        if (!line)
          return qudits;
        for (Value operand : line->getOperands())
          if (auto alloc = operand.getDefiningOp<pulse::QuditAllocOp>())
            if (followedSet.count(alloc.getQuditAttr().getInt()))
              qudits.push_back(alloc.getQuditAttr().getInt());
      }
      return qudits;
    };
    if constexpr (Coupled) {
      pulse::coupled::Path taken;
      for (const auto &[key, outcome] : path)
        taken[{key.readout, key.iteration}] = outcome;
      pulse::coupled::ExecutionWalker second(clockGHz, taken);
      second.onTimed = [&](const pulse::coupled::Occurrence &occurrence) {
        endCycles = std::max(endCycles, occurrence.startCycles +
                                            occurrence.durationCycles);
      };
      second.onCouplingDrive = [&](const pulse::coupled::Occurrence &o) {
        double startNs = o.startCycles / clockGHz;
        double endNs = (o.startCycles + o.durationCycles) / clockGHz;
        if ((windowEnd && startNs >= *windowEnd) ||
            (windowStart && endNs <= *windowStart))
          return;
        couplingPulses.push_back(o);
      };
      // The changes of the drive tones of the qudits a coupling line's tone
      // follows (pulse.coupling_tone), with the time each is made: the
      // pump's phase and frequency at each of its pulses count them.
      // A change counts from where the program places it (its scheduled
      // time): a phase change as a frequency change, which its own tone
      // gains phase from there.
      second.onToneChange = [&](Operation *op, double madeNs,
                                const pulse::Affine &value) {
        bool phase = isa<pulse::ShiftPhaseOp>(op);
        if (!phase && !isa<pulse::ShiftFrequencyOp>(op))
          return;
        for (int64_t q : followedQudits(op->getOperand(0))) {
          // A change the rounds of its kept loop cannot place at one time
          // each: what turns a pump would be a guess.
          if (auto why = op->getAttrOfType<StringAttr>(pulse::kUnplacedAttr);
              why && unplaced.empty())
            unplaced = "a phase or frequency change of the drive tone of "
                       "qudit " +
                       std::to_string(q) + ", which a coupling line's tone " +
                       "follows, is made " + why.getValue().str() +
                       "; sync its line with the coupling line just before "
                       "it, or write the loop out (unroll_threshold)";
          followed[q].push_back({madeNs, phase ? value.constant : 0.0,
                                 phase ? 0.0 : value.constant,
                                 value.isConstant()});
        }
      };
      second.onDrive = [&](const pulse::coupled::Occurrence &o) {
        // A phase change folded into a drive (pulse-fold-phases leaves those
        // of a followed tone in place): made where the drive starts.
        if (auto folded = o.op->getAttrOfType<FloatAttr>("frame_phase_offset"))
          for (int64_t q : followedQudits(o.op->getOperand(2)))
            followed[q].push_back({o.startCycles / clockGHz,
                                   folded.getValueAsDouble(), 0.0, true});
      };
      if (!second.run(mainFunc)) {
        second.errorOp->emitError(second.error);
        return signalPassFailure();
      }
      if (!unplaced.empty()) {
        mainFunc->emitError(unplaced);
        // For a caller that raises it as a CompilationError.
        module->setAttr(pulse::kRefusalAttr,
                        StringAttr::get(module.getContext(), unplaced));
        return signalPassFailure();
      }
    }
    // A branch on a measurement without an outcome is skipped: that is only
    // right if the measurement completes no earlier than the window ends.
    for (const auto &key : walker.undecided) {
      double endNs = measurementEndNs[key];
      if (!windowEnd || endNs < *windowEnd) {
        key.readout->emitError("no outcome on pulse.path for this measurement, "
                               "which completes at ")
            << endNs << " ns, before the evolution window ends";
        return signalPassFailure();
      }
    }

    // Carry the scheduled pulse interval into the evolution lowering. Pulse
    // time is expressed in virtual clock units; cuDensityMat callbacks and
    // integrators use nanoseconds.
    if (endCycles > 0) {
      const double endNs = static_cast<double>(endCycles) / clockGHz;
      if (!module->hasAttr("qop.t_start"))
        module->setAttr("qop.t_start", b.getF64FloatAttr(0.0));
      if (!module->hasAttr("qop.t_end"))
        module->setAttr("qop.t_end", b.getF64FloatAttr(endNs));
      if (!module->hasAttr("qop.step_count"))
        module->setAttr("qop.step_count",
                        b.getI64IntegerAttr(std::max<int64_t>(100, endCycles)));
      if (!module->hasAttr("qop.integrator"))
        module->setAttr("qop.integrator", b.getStringAttr("rk4"));
    }

    // The source program is replaced by the operator construction.
    auto &block = mainFunc.getBody().front();
    Operation *returnOp = block.getTerminator();
    SmallVector<Operation *> sourceOps;
    for (Operation &op : block.without_terminator())
      sourceOps.push_back(&op);
    b.setInsertionPoint(returnOp);
    auto loc = returnOp->getLoc();
    QuditOperators ops(b, loc, levels, modeOf);

    auto opTy = qop::OpType::get(b.getContext());
    auto superOpTy = qop::SuperOpType::get(b.getContext());

    SmallVector<Value> allProducts;
    SmallVector<Value> spectralOffsets;
    if (failed(ops.addSpectra(module, spectralOffsets)))
      return signalPassFailure();

    // Evolution uses one rotating frame per qubit. Bare qubit frequencies are
    // therefore removed from H; tone detuning is encoded in each drive
    // callback below. This avoids a numerically stiff multi-GHz lab-frame ODE.
    auto appendInteractions =
        [&](StringRef pairAttrName, StringRef strengthAttrName,
            function_ref<void(int64_t, int64_t, double)> append)
        -> LogicalResult {
      auto pairs = module->getAttrOfType<DenseI64ArrayAttr>(pairAttrName);
      auto strengths =
          module->getAttrOfType<DenseF64ArrayAttr>(strengthAttrName);
      if (!pairs && !strengths)
        return success();
      if (!pairs || !strengths || pairs.size() != 2 * strengths.size()) {
        module.emitError("interaction pair and strength metadata disagree for ")
            << pairAttrName;
        return failure();
      }
      for (auto [index, strength] : llvm::enumerate(strengths.asArrayRef())) {
        int64_t first = pairs[2 * index];
        int64_t second = pairs[2 * index + 1];
        if (first < 0 || second < 0 || first == second ||
            !quditFreqHz.count(first) || !quditFreqHz.count(second)) {
          module.emitError("interaction references an inactive qubit in ")
              << pairAttrName;
          return failure();
        }
        if (!ops.simulated(first) || !ops.simulated(second))
          continue;
        append(first, second, strength * 2.0 * M_PI * 1.0e-9);
      }
      return success();
    };
    // An exchange coupling g (a^dagger b + a b^dagger) between qudits whose
    // frames rotate at w_a and w_b turns at w_a - w_b in those frames:
    //   g (e^{i D t} a^dagger b + h.c.)
    //     = g/2 [cos(D t) (X X + Y Y) + sin(D t) (Y X - X Y)],
    // with D = w_a - w_b. The counter-rotating terms a b and a^dagger
    // b^dagger turn at w_a + w_b and are dropped.
    int couplingIdx = 0;
    auto exchange = [&](int64_t a, int64_t b, double g) {
      const double detuning =
          (quditFreqHz[a] - quditFreqHz[b]) * 2.0 * M_PI * 1.0e-9;
      if (detuning == 0.0) {
        allProducts.push_back(
            ops.product({{a, "spin_x"}, {b, "spin_x"}}, g / 2, 0.0, true));
        allProducts.push_back(
            ops.product({{a, "spin_y"}, {b, "spin_y"}}, g / 2, 0.0, true));
        return;
      }
      // A square callback from t = 0 that never ends is
      // (amplitude / 2) cos(D t), or sin(D t) in the Y quadrature.
      auto rotating = [&](double amplitude, int32_t quadrature) {
        return WaveformCallbackData{
            1,
            {0.0, std::numeric_limits<double>::max(), amplitude, 0.0, 0.0, 0.0,
             0.0, 0.0, static_cast<double>(quadrature), detuning}};
      };
      const std::string name = "coupling_" + std::to_string(couplingIdx++);
      const std::pair<int64_t, StringRef> terms[][2] = {
          {{a, "spin_x"}, {b, "spin_x"}},
          {{a, "spin_y"}, {b, "spin_y"}},
          {{a, "spin_y"}, {b, "spin_x"}},
          {{a, "spin_x"}, {b, "spin_y"}}};
      const double amplitudes[] = {g, g, g, -g};
      for (auto [index, factors] : llvm::enumerate(terms))
        allProducts.push_back(
            ops.timed(factors, name + "_" + std::to_string(index),
                      rotating(amplitudes[index], index / 2), true));
    };
    if (failed(appendInteractions("pulse.coupling_pairs",
                                  "pulse.coupling_strength_hz", exchange)))
      return signalPassFailure();

    // Custom coupling operators are independent of the model's exchange.
    if (auto terms =
            module->getAttrOfType<DenseF64ArrayAttr>("pulse.operator_terms"))
      if (failed(appendOperatorTerms(module, terms, ops, allProducts)))
        return signalPassFailure();

    // The static terms of the quantum system, each between simulated
    // qudits. A zz term of rate zeta, E11 - E10 - E01 + E00 = zeta, is
    // zeta n_a n_b, which leaves the frequencies with the other qudit in |0>
    // unchanged.
    if (auto terms = field([](auto qs) { return qs.getStaticTerms(); })) {
      for (Attribute entry : terms) {
        auto term = cast<pulse::StaticTermAttr>(entry);
        ArrayRef<int64_t> qudits = term.getQudits();
        if (!llvm::all_of(
                qudits, [&](int64_t q) { return quditFreqHz.count(q) != 0; })) {
          module.emitError("static term ")
              << term << " names a qudit the program does not use";
          return signalPassFailure();
        }
        if (!llvm::all_of(qudits, [&](int64_t q) { return ops.simulated(q); }))
          continue;
        const double rate =
            term.getRateHz().convertToDouble() * 2.0 * M_PI * 1.0e-9;
        ArrayRef<int64_t> levels = term.getLevels();
        switch (term.getKind()) {
        case pulse::StaticTermKind::ZZ:
          if (levels.empty()) {
            allProducts.push_back(ops.product(
                {{qudits[0], "number"}, {qudits[1], "number"}}, rate));
            break;
          }
          // Between named levels: rate |i><i| (x) |j><j|, of levels each
          // qudit is simulated with.
          for (auto [qudit, level] : llvm::zip_equal(qudits, levels))
            if (level >= ops.levelsOf(qudit)) {
              module.emitError("static term ")
                  << term << " names level " << level << " of qudit " << qudit
                  << ", which is simulated with " << ops.levelsOf(qudit)
                  << " levels";
              return signalPassFailure();
            }
          allProducts.push_back(ops.levelsProduct(qudits[0], levels[0],
                                                  qudits[1], levels[1], rate));
          break;
        }
      }
    }

    // Readout crosstalk, only for a module that declares some (the
    // simulator writes an empty list for none).
    if (auto pairs =
            module->getAttrOfType<DenseI64ArrayAttr>("pulse.crosstalk_pairs");
        pairs && !pairs.empty())
      if (failed(appendReadoutCrosstalk(module, mainFunc, pairs, path, clockGHz,
                                        windowStart, windowEnd, ops,
                                        allProducts)))
        return signalPassFailure();

    llvm::append_range(allProducts, spectralOffsets);

    // A multilevel transmon's anharmonicity, (alpha / 2) n (n - 1). A NaN
    // one is a qudit with no ladder, a carrier per transition: each level at
    // 0 Hz rotating with its carriers, so no static term. A spectrum record
    // supplies the entire diagonal for its carrier.
    llvm::SmallDenseSet<int64_t, 4> carriers;
    if (auto anharmonicity =
            field([](auto qs) { return qs.getAnharmonicityHz(); }))
      for (auto [index, alpha] : llvm::enumerate(anharmonicity.asArrayRef())) {
        if (std::isnan(alpha))
          carriers.insert(static_cast<int64_t>(index));
        else if (alpha != 0.0 && ops.levelsOf(index) > 2 &&
                 ops.simulated(index) && !ops.hasSpectrum(index))
          allProducts.push_back(
              ops.product({{static_cast<int64_t>(index), "anharmonic"}},
                          0.5 * alpha * 2.0 * M_PI * 1.0e-9));
      }
    // The transition each drive's tone is of, where a qudit has a carrier
    // per transition or a tone says its transition.
    const bool transitionTones = module->hasAttr(pulse::kTransitionTonesAttr);
    pulse::ToneRoots toneRoots;

    // Each pulse on a coupling line as terms whose callback holds the
    // pulse's amplitude at every cycle, unmapped.
    if constexpr (Coupled) {
      pulse::coupled::AllocationTracer lines;
      int index = 0;
      for (const pulse::coupled::Occurrence &o : couplingPulses) {
        Operation *allocation = lines(o.op->getOperand(0));
        if (!allocation || !isa<pulse::GetCouplingLineOp>(allocation)) {
          o.op->emitError("the coupling line of this pulse is not known");
          return signalPassFailure();
        }
        auto qudits = pulse::coupled::couplingQudits(allocation);
        if (llvm::is_contained(qudits, -1) || qudits.size() > 2) {
          o.op->emitError(
              "a pulse on the coupling line of a qudit that is not bound, or "
              "of three or more qudits, is not simulated");
          return signalPassFailure();
        }
        const double startNs = o.startCycles / clockGHz;
        const double durationNs = o.durationCycles / clockGHz;
        SmallVector<double> samples;
        for (int64_t k = 0; k < o.durationCycles; ++k) {
          auto value = envelopeAt(o.op->getOperand(1), (k + 0.5) / clockGHz,
                                  durationNs, clockGHz);
          if (!value) {
            o.op->emitError(
                "the waveform of a pulse on a coupling line is simulated "
                "from its values: give the kernel's float arguments");
            return signalPassFailure();
          }
          samples.push_back(value->real());
        }
        // (what, sign, the line's qudits) and then the samples.
        auto unmapped = [&](double what, double sign, double phase,
                            int32_t quadrature, double detuning) {
          WaveformCallbackData callback{
              kMappedSamples,
              {startNs, durationNs, 0.0, 0.0, 0.0, 0.0, 0.0, phase,
               static_cast<double>(quadrature), detuning}};
          callback.parameters.push_back(what);
          callback.parameters.push_back(sign);
          callback.parameters.push_back(static_cast<double>(qudits.size()));
          for (int64_t qudit : qudits)
            callback.parameters.push_back(static_cast<double>(qudit));
          for (double sample : samples)
            callback.parameters.push_back(sample);
          return callback;
        };
        const std::string name = "coupling_drive_" + std::to_string(index++);
        if (qudits.size() == 1) {
          int64_t q = qudits[0];
          if (!ops.simulated(q))
            continue;
          allProducts.push_back(ops.timed({{q, "number"}}, name + "_f",
                                          unmapped(0.0, 1.0, 0.0, 0, 0.0)));
          if (ops.levelsOf(q) > 2)
            allProducts.push_back(ops.timed({{q, "anharmonic"}}, name + "_a",
                                            unmapped(1.0, 1.0, 0.0, 0, 0.0)));
          continue;
        }
        int64_t a = qudits[0], c = qudits[1];
        if (!ops.simulated(a) || !ops.simulated(c))
          continue;
        // A coupling that states its own operator: the change of its control
        // on each of the operator's terms, turning as the term turns
        // (runtime/_operator_terms.py writes them for this simulation).
        if (SmallVector<OperatorRecord> records =
                operatorRecordsOf(module, a, c);
            !records.empty()) {
          for (auto [term, record] : llvm::enumerate(records)) {
            SmallVector<Value, 2> leaves{ops.matrix(record.a, record.matrixA),
                                         ops.matrix(record.b, record.matrixB)};
            WaveformCallbackData callback =
                unmapped(3.0, 1.0, record.rate * startNs,
                         static_cast<int32_t>(record.quadrature), record.rate);
            allProducts.push_back(ops.matrixProduct(
                leaves, 0.0, &callback, name + "_" + std::to_string(term)));
          }
          continue;
        }
        if (!quditFreqHz.count(a) || !quditFreqHz.count(c)) {
          o.op->emitError("a pulse on a coupling line reaches a qudit the "
                          "simulated system gives no frequency for");
          return signalPassFailure();
        }
        // The change of the exchange turns at the qudits' detuning, as the
        // static exchange does (see `exchange` above).
        const double detuning =
            (quditFreqHz[a] - quditFreqHz[c]) * 2.0 * M_PI * 1.0e-9;
        const std::pair<int64_t, StringRef> terms[][2] = {
            {{a, "spin_x"}, {c, "spin_x"}},
            {{a, "spin_y"}, {c, "spin_y"}},
            {{a, "spin_y"}, {c, "spin_x"}},
            {{a, "spin_x"}, {c, "spin_y"}}};
        const double signs[] = {1.0, 1.0, 1.0, -1.0};
        for (auto [term, factors] : llvm::enumerate(terms)) {
          if (detuning == 0.0 && term >= 2)
            break;
          allProducts.push_back(
              ops.timed(factors, name + "_" + std::to_string(term),
                        unmapped(2.0, signs[term], detuning * startNs,
                                 static_cast<int32_t>(term / 2), detuning)));
        }
      }
    }

    // Each drive at a coupling line's tone as the terms a pulse at
    // baseband on that line takes, unmapped, with the tone's frequency and
    // phase and the complex samples (what 4 and 5 of kMappedSamples:
    // exec/CAT-step5.INTERFACE.md).
    if constexpr (Coupled) {
      pulse::coupled::AllocationTracer lines;
      int index = 0;
      for (const pulse::Occurrence &o : pumped) {
        Operation *allocation = lines(o.op->getOperand(0));
        if (!allocation || !isa<pulse::GetCouplingLineOp>(allocation)) {
          o.op->emitError("the coupling line of this pulse is not known");
          return signalPassFailure();
        }
        auto qudits = pulse::coupled::couplingQudits(allocation);
        if (qudits.size() != 2 || llvm::is_contained(qudits, -1)) {
          o.op->emitError("a drive at a coupling line's tone plays on the "
                          "line of two bound qudits");
          return signalPassFailure();
        }
        int64_t a = qudits[0], c = qudits[1];
        if (!ops.simulated(a) || !ops.simulated(c))
          continue;
        const pulse::ToneState &tone = o.tone;
        if (!tone.frequencyHz.isConstant() ||
            !tone.frameFrequencyHz.isConstant() || !tone.phase.isConstant()) {
          o.op->emitError("the tone of a drive on a coupling line is simulated "
                          "from its values: give the kernel's float arguments");
          return signalPassFailure();
        }
        const double startNs = o.startCycles / clockGHz;
        const double durationNs = o.durationCycles / clockGHz;
        SmallVector<double> samples;
        for (int64_t k = 0; k < o.durationCycles; ++k) {
          auto value = envelopeAt(o.op->getOperand(1), (k + 0.5) / clockGHz,
                                  durationNs, clockGHz);
          if (!value) {
            o.op->emitError(
                "the waveform of a pulse on a coupling line is simulated "
                "from its values: give the kernel's float arguments");
            return signalPassFailure();
          }
          samples.push_back(value->real());
          samples.push_back(value->imag());
        }
        // The tone's phase at the pulse's start, in the lab: its frame phase,
        // what it gained off its frame frequency since its last change, and
        // its frame frequency's turn since t = 0 (driveTiming, without the
        // qudit's frame), with a folded phase change.
        double toneHz = tone.frequencyHz.constant;
        const double frameHz = tone.frameFrequencyHz.constant;
        double phase = tone.phase.constant +
                       (toneHz - frameHz) * (2.0 * M_PI) * 1.0e-9 *
                           (startNs - tone.timeNs) +
                       frameHz * (2.0 * M_PI) * 1.0e-9 * startNs +
                       phaseOffsetOf(o.op);
        // Following: each change of a followed drive tone made by the pulse's
        // start turns the pump by its scale times the change (a change of
        // frequency also by the phase it gained since); one made while the
        // pulse plays is refused.
        if (Operation *pump = followRoots(o.op->getOperand(2));
            pump && isa<pulse::ToneOp>(pump)) {
          DenseI64ArrayAttr said =
              pump->getAttrOfType<DenseI64ArrayAttr>(pulse::kCouplingToneAttr);
          const double endNs = startNs + durationNs;
          for (unsigned k = 0; said && said.size() == 4 && k < 2; ++k) {
            const double scale = static_cast<double>(said[2 * k + 1]);
            auto changes = followed.find(said[2 * k]);
            if (scale == 0.0 || changes == followed.end())
              continue;
            for (const FollowedChange &change : changes->second) {
              if (change.ns > startNs + 1e-9) {
                if (change.ns < endNs - 1e-9) {
                  char at[96];
                  std::snprintf(at, sizeof at,
                                "%g ns, while the drive at %g-%g ns", change.ns,
                                startNs, endNs);
                  std::string text =
                      "a phase or frequency change of the drive tone of "
                      "qudit " +
                      std::to_string(said[2 * k]) + " is made at " + at +
                      " at the tone of the coupling line of qudits " +
                      std::to_string(said[0]) + " and " +
                      std::to_string(said[2]) +
                      ", which follows it, plays; make it before or after "
                      "that drive";
                  o.op->emitError(text);
                  // For a caller that raises it as a CompilationError.
                  module->setAttr(pulse::kRefusalAttr,
                                  StringAttr::get(module.getContext(), text));
                  return signalPassFailure();
                }
                continue;
              }
              if (!change.known) {
                o.op->emitError("a change of a drive tone a coupling line's "
                                "tone follows is simulated from its value: "
                                "give the kernel's float arguments");
                return signalPassFailure();
              }
              phase +=
                  scale * (change.phase + change.hz * (2.0 * M_PI) * 1.0e-9 *
                                              (startNs - change.ns));
              toneHz += scale * change.hz;
            }
          }
        }
        auto unmapped = [&](double what, double sign, double rate,
                            int32_t quadrature) {
          WaveformCallbackData callback{
              kMappedSamples,
              {startNs, durationNs, 0.0, 0.0, 0.0, 0.0, 0.0, rate * startNs,
               static_cast<double>(quadrature), rate}};
          llvm::append_range(
              callback.parameters,
              ArrayRef<double>{what, sign, 2.0, static_cast<double>(a),
                               static_cast<double>(c),
                               toneHz * (2.0 * M_PI) * 1.0e-9, phase});
          llvm::append_range(callback.parameters, samples);
          return callback;
        };
        const std::string name = "coupling_tone_" + std::to_string(index++);
        if (SmallVector<OperatorRecord> records =
                operatorRecordsOf(module, a, c);
            !records.empty()) {
          for (auto [term, record] : llvm::enumerate(records)) {
            SmallVector<Value, 2> leaves{ops.matrix(record.a, record.matrixA),
                                         ops.matrix(record.b, record.matrixB)};
            WaveformCallbackData callback = unmapped(
                4.0, 1.0, record.rate, static_cast<int32_t>(record.quadrature));
            allProducts.push_back(ops.matrixProduct(
                leaves, 0.0, &callback, name + "_" + std::to_string(term)));
          }
          continue;
        }
        if (!quditFreqHz.count(a) || !quditFreqHz.count(c)) {
          o.op->emitError("a pulse on a coupling line reaches a qudit the "
                          "simulated system gives no frequency for");
          return signalPassFailure();
        }
        // The exchange, as a pulse at baseband on its line takes it.
        const double detuning =
            (quditFreqHz[a] - quditFreqHz[c]) * 2.0 * M_PI * 1.0e-9;
        const std::pair<int64_t, StringRef> terms[][2] = {
            {{a, "spin_x"}, {c, "spin_x"}},
            {{a, "spin_y"}, {c, "spin_y"}},
            {{a, "spin_y"}, {c, "spin_x"}},
            {{a, "spin_x"}, {c, "spin_y"}}};
        const double signs[] = {1.0, 1.0, 1.0, -1.0};
        for (auto [term, factors] : llvm::enumerate(terms))
          allProducts.push_back(
              ops.timed(factors, name + "_" + std::to_string(term),
                        unmapped(5.0, signs[term], detuning,
                                 static_cast<int32_t>(term / 2))));
      }
    }

    // 2. Time-dependent drive terms
    int driveIdx = 0;
    pulse::AllocationTracer trace;
    // A drive on a broadcast line drives each qudit its line names, with
    // that qudit's own frequency and amplitude scale.
    for (const std::pair<Operation *, unsigned> &target :
         drivenQudits(driveOrder, trace)) {
      Operation *op = target.first;
      auto &occurrences = drives[op];
      auto *allocation = trace(op->getOperand(0));
      int64_t qubitIdx = allocation ? pulse::quditOf(allocation) : -1;
      if (target.second)
        qubitIdx = memberQudit(allocation, target.second);
      if (qubitIdx < 0) {
        op->emitError("cannot determine the qudit of this drive; the line "
                      "must come from a pulse.get_drive_line of a "
                      "pulse.qudit_alloc");
        return signalPassFailure();
      }
      if (!ops.simulated(qubitIdx)) {
        op->emitError("drive on qudit ")
            << qubitIdx << ", which is not one of pulse.modes";
        return signalPassFailure();
      }

      auto qubitFrequency = quditFreqHz.find(qubitIdx);
      if (qubitFrequency == quditFreqHz.end()) {
        op->emitError("cannot determine the physical qubit frequency for "
                      "rotating-frame lowering");
        return signalPassFailure();
      }
      double driveScale = 1.0;
      if (auto scales =
              field([](auto qs) { return qs.getDriveScaleRadPerNs(); })) {
        if (qubitIdx < 0 || static_cast<size_t>(qubitIdx) >= scales.size() ||
            scales.asArrayRef()[qubitIdx] <= 0.0) {
          op->emitError("drive amplitude scale is missing or non-positive");
          return signalPassFailure();
        }
        driveScale = scales.asArrayRef()[qubitIdx];
      }
      // (lower, upper) of the transition a qudit with a carrier per
      // transition is driven on; none for a qudit with a ladder.
      std::optional<std::pair<int64_t, int64_t>> transition;
      if (transitionTones || (!carriers.empty() && carriers.count(qubitIdx))) {
        transition = driveTransitionOf(
            op, qubitIdx, toneRoots, carriers, ops.levelsOf(qubitIdx),
            allocation
                ? allocation->getAttrOfType<DenseI64ArrayAttr>("transition")
                : DenseI64ArrayAttr());
        if (!transition)
          return signalPassFailure();
        if (!carriers.count(qubitIdx))
          transition.reset();
      }
      // A line that states its transition or its own Rabi scale: the Rabi
      // rate of its transition at amplitude 1, which the drive operator
      // a + a^dagger reaches through its adjacent element; a carrier's
      // transition, and one a model drives alone, through element 1.
      bool weightIsolatedTransition = true;
      if (allocation) {
        int64_t lower = 0, upper = 1;
        if (auto transition =
                allocation->getAttrOfType<DenseI64ArrayAttr>("transition")) {
          lower = transition[0];
          upper = transition[1];
          if (ops.levelsOf(qubitIdx) <= upper) {
            op->emitError("the drive line drives transition (")
                << lower << ", " << upper << ") of qudit " << qubitIdx
                << ", which is simulated with " << ops.levelsOf(qubitIdx)
                << " levels; simulate it with levels of at least " << upper + 1;
            return signalPassFailure();
          }
        }
        if (auto own = allocation->getAttrOfType<FloatAttr>(
                "drive_scale_rad_per_ns")) {
          if (upper - lower != 1) {
            op->emitError("the drive line states a Rabi scale for transition (")
                << lower << ", " << upper
                << "), whose levels are not adjacent: the simulated drive, "
                   "a + a^dagger, does not reach it";
            return signalPassFailure();
          }
          if (allocation->hasAttr("drives_one_transition") ||
              carriers.count(qubitIdx)) {
            driveScale = own.getValueAsDouble();
            weightIsolatedTransition = false;
          } else {
            const double element = ops.ladderElement(qubitIdx, upper);
            driveScale = own.getValueAsDouble() / element;
            if (!std::isfinite(driveScale)) {
              op->emitError("the drive line states a Rabi scale for a "
                            "transition with no usable drive operator element");
              return signalPassFailure();
            }
          }
        }
      }
      // On a model that drives a line's transition alone, the drive is that
      // transition's quadratures in place of the qudit's own operator.
      std::string oneTransition[2];
      if (allocation && allocation->hasAttr("drives_one_transition"))
        if (auto transition =
                allocation->getAttrOfType<DenseI64ArrayAttr>("transition"))
          for (int k = 0; k < 2; ++k)
            oneTransition[k] = std::string("transition_") + (k ? "y_" : "x_") +
                               std::to_string(transition[0]) + "_" +
                               std::to_string(transition[1]);

      const int64_t grid =
          lineGrid.enabled() ? lineGrid.of(op->getOperand(0), trace) : 1;
      static constexpr llvm::StringLiteral quadratures[] = {"spin_x", "spin_y"};
      for (auto [quadrature, kind] : llvm::enumerate(quadratures)) {
        // Clang < 16 cannot capture a structured binding by name.
        auto lower = [&clockGHz, &qubitFrequency, &driveScale,
                      &quadrature = quadrature,
                      &grid](const pulse::Occurrence &occurrence) {
          return getWaveformCallbacks(occurrence, clockGHz,
                                      qubitFrequency->second, driveScale,
                                      static_cast<int32_t>(quadrature), grid);
        };
        auto first = lower(occurrences.front());
        if (!first) {
          pulse::markNeedsValues(op);
          op->emitError(
              "waveform cannot be lowered to a cuDensityMat callback; "
              "schedule the program, use built-in or custom_samples "
              "waveforms and their arithmetic, and keep float arguments "
              "affine (products of two arguments, and arguments in sampled "
              "waveform products, need the arguments bound)");
          return signalPassFailure();
        }
        // Each term of the waveform becomes one pulse train if every term
        // can; otherwise every occurrence is lowered on its own.
        SmallVector<WaveformCallbackData> callbacks;
        for (const WaveformCallbackData &term : *first) {
          auto train =
              pulseTrain(occurrences, term, clockGHz, qubitFrequency->second);
          if (!train)
            break;
          callbacks.push_back(std::move(*train));
        }
        if (callbacks.size() != first->size()) {
          callbacks = std::move(*first);
          for (const pulse::Occurrence &occurrence :
               llvm::drop_begin(occurrences)) {
            auto more = lower(occurrence);
            if (!more) {
              op->emitError("waveform cannot be lowered to a cuDensityMat "
                            "callback");
              return signalPassFailure();
            }
            llvm::append_range(callbacks, *more);
          }
        }
        for (auto [index, callback] : llvm::enumerate(callbacks)) {
          std::string name = "drive_envelope_" + std::to_string(driveIdx) +
                             (callbacks.size() > 1 ? "_" + std::to_string(index)
                                                   : std::string()) +
                             (quadrature ? "_y" : "_x");
          allProducts.push_back(
              transition ? ops.driveTransition(qubitIdx, transition->first,
                                               transition->second,
                                               quadrature != 0, name, callback,
                                               weightIsolatedTransition)
                         : ops.drive(qubitIdx,
                                     oneTransition[quadrature].empty()
                                         ? StringRef(kind)
                                         : StringRef(oneTransition[quadrature]),
                                     name, callback,
                                     oneTransition[quadrature].empty() ||
                                         weightIsolatedTransition));
        }
      }
      driveIdx++;
    }

    // 3. Assemble Hamiltonian: qop.make_sum
    Value hamiltonian;
    if (!allProducts.empty()) {
      hamiltonian = qop::MakeSumOp::create(b, loc, opTy, allProducts);
    } else {
      // Trivial Hamiltonian: identity
      int64_t first = modes.empty() ? 0 : modes.front();
      hamiltonian = qop::MakeSumOp::create(
          b, loc, opTy, ValueRange{ops.product({{first, "spin_i"}}, 0.0)});
    }

    // 4. Dissipators from module attributes (T1, T2)
    SmallVector<Value> collapseOps;

    DenseF64ArrayAttr t1Ns = field([](auto qs) { return qs.getT1Ns(); });
    DenseF64ArrayAttr t2Ns = field([](auto qs) { return qs.getT2Ns(); });
    // A qudit with thermal excited-state population p relaxes down at
    // (1 - p) / T1 and up at p / T1 (detailed balance): populations relax
    // to p at the measured rate 1 / T1.
    auto thermal =
        module->getAttrOfType<DenseF64ArrayAttr>("pulse.thermal_populations");
    if (t1Ns) {
      for (int64_t qi = 0; qi < (int64_t)t1Ns.size(); qi++) {
        double t1 = t1Ns[qi];
        if (t1 > 0 && ops.simulated(qi)) {
          double gamma = 1.0 / t1;
          double p =
              thermal && qi < (int64_t)thermal.size() ? thermal[qi] : 0.0;
          auto lowering = ops.product({{qi, "spin_lowering"}},
                                      std::sqrt((1.0 - p) * gamma), 0.0, true);
          collapseOps.push_back(
              qop::MakeSumOp::create(b, loc, opTy, ValueRange{lowering}));
          if (p > 0) {
            auto raising = ops.product({{qi, "spin_raising"}},
                                       std::sqrt(p * gamma), 0.0, true);
            collapseOps.push_back(
                qop::MakeSumOp::create(b, loc, opTy, ValueRange{raising}));
          }
        }
      }
    }

    if (t2Ns) {
      for (int64_t qi = 0; qi < (int64_t)t2Ns.size(); qi++) {
        double t2 = t2Ns[qi];
        double t1 = t1Ns && qi < (int64_t)t1Ns.size() ? t1Ns[qi] : 0.0;
        double gammaPhi = 0.0;
        if (t2 > 0) {
          gammaPhi = 1.0 / t2;
          if (t1 > 0)
            gammaPhi -= 1.0 / (2.0 * t1);
          if (gammaPhi < 0)
            gammaPhi = 0;
        }
        if (gammaPhi > 0 && ops.simulated(qi)) {
          // Off-diagonal elements between levels j and k decay at
          // gammaPhi (j - k)^2; for a qubit sqrt(gammaPhi / 2) Z is the same.
          auto dephase =
              ops.levelsOf(qi) == 2
                  ? ops.product({{qi, "spin_z"}}, std::sqrt(gammaPhi / 2.0))
                  : ops.product({{qi, "number"}}, std::sqrt(2.0 * gammaPhi));
          collapseOps.push_back(
              qop::MakeSumOp::create(b, loc, opTy, ValueRange{dephase}));
        }
      }
    }
    if (auto stated = module->getAttrOfType<DenseF64ArrayAttr>(
            "pulse.collapse_operators"))
      if (failed(appendStatedCollapseOperators(module, stated, ops, b, loc,
                                               opTy, collapseOps)))
        return signalPassFailure();

    // 5. Construct Lindblad super-operator and evolve the state under it
    auto lindblad =
        qop::LindbladOp::create(b, loc, superOpTy, hamiltonian, collapseOps);
    qop::EvolveOp::create(b, loc, lindblad);
    if (auto qudit = ops.unsimulated()) {
      module.emitError("an operator acts on qudit ")
          << *qudit << ", which is not one of pulse.modes";
      return signalPassFailure();
    }

    if (!modes.empty()) {
      SmallVector<int64_t> extents;
      for (int64_t qudit : modes)
        extents.push_back(ops.levelsOf(qudit));
      module->setAttr("qop.mode_extents", b.getDenseI64ArrayAttr(extents));
    } else if (!levels.empty()) {
      int64_t modes = 0;
      if (auto attr = module->getAttrOfType<IntegerAttr>("qop.qudit_count"))
        modes = attr.getInt();
      else if (auto attr =
                   module->getAttrOfType<IntegerAttr>("pulse.qudit_count"))
        modes = attr.getInt();
      for (auto [qudit, d] : levels)
        modes = std::max(modes, qudit + 1);
      SmallVector<int64_t> extents;
      for (int64_t qudit = 0; qudit < modes; ++qudit)
        extents.push_back(ops.levelsOf(qudit));
      module->setAttr("qop.mode_extents", b.getDenseI64ArrayAttr(extents));
    }

    // The QOp graph above is self-contained. Consume the source Pulse
    // program, regions included, so the next conversion stage receives only
    // QOp plus standard dialect ops.
    for (Operation *op : llvm::reverse(sourceOps)) {
      op->dropAllUses();
      op->dropAllReferences();
    }
    for (Operation *op : llvm::reverse(sourceOps))
      op->erase();
    // Classical calls are answered before lowering (bound along the path);
    // their declarations and link parameters have no QOp counterpart.
    for (Operation &op : llvm::make_early_inc_range(*module.getBody()))
      if (op.getDialect() && op.getDialect()->getNamespace() == "classical")
        op.erase();
    module->removeAttr("classical.links");
  }
};

} // namespace

namespace pulse {

std::unique_ptr<mlir::Pass> createPulseToQOpPass() {
  return std::make_unique<PulseToQOpPass>();
}

std::optional<std::vector<std::complex<double>>>
sampleEnvelope(mlir::Value waveform, int64_t cycles, double clockGHz) {
  const double stepNs = 1.0 / clockGHz;
  const double durationNs = static_cast<double>(cycles) * stepNs;
  std::vector<std::complex<double>> samples;
  samples.reserve(static_cast<size_t>(std::max<int64_t>(cycles, 0)));
  for (int64_t k = 0; k < cycles; ++k) {
    auto value = envelopeAt(waveform, (k + 0.5) * stepNs, durationNs, clockGHz);
    if (!value)
      return std::nullopt;
    samples.push_back(*value);
  }
  return samples;
}

} // namespace pulse
