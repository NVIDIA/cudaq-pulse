// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "cudaq-pulse-c/load.h"

#include "AbiSize.h"
#include "CalibrationDefinitionsCore.h"
#include "Contexts.h"
#include "Handle.h"
#include "Loader.h"
#include "Module.h"
#include "Status.h"
#include "llvm/Support/JSON.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

using namespace cudaq_pulse;

namespace {

template <typename T>
std::span<const T> input(const T *data, size_t count, const char *name) {
  if (!count)
    return {};
  if (!data)
    throw std::invalid_argument(std::string("load: ") + name +
                                " must be provided");
  if (count > static_cast<size_t>(PTRDIFF_MAX) / sizeof(T))
    throw std::invalid_argument(std::string("load: ") + name + " is too large");
  return {data, count};
}

std::string text(const char *data, size_t size, const char *name) {
  const auto bytes = input(data, size, name);
  if (bytes.empty())
    return {};
  if (bytes.size() > std::string{}.max_size())
    throw std::invalid_argument(std::string("load: ") + name + " is too large");
  return {bytes.data(), bytes.size()};
}

std::string text(const cqp_load_text &value, const char *name) {
  capi::checkTextLayout(value, name);
  return text(value.data, value.length, name);
}

template <typename T>
void validateOptions(const T &options, size_t minimum, const char *name) {
  if (options.size < minimum)
    throw capi::AbiError(std::string(name) + " is too small");
  if (options.version != CQP_LOAD_OPTIONS_VERSION)
    throw capi::AbiError(std::string(name) + " has an unsupported version");
}

struct Reading {
  std::string entry;
  DefinitionTexts definitions;
  std::vector<std::pair<bool, bool>> lines;
};

Reading readingOptions(const cqp_read_options *options) {
  Reading result;
  if (!options)
    return result;
  validateOptions(*options, CQP_ABI_SIZE_THROUGH(cqp_read_options, line_count),
                  "cqp_read_options");
  result.entry = text(options->entry, "entry");
  for (const auto &definition :
       input(options->definitions, options->definition_count, "definitions")) {
    capi::checkFixedLayout(definition, "load definition");
    if (!result.definitions
             .emplace(text(definition.name, "definition name"),
                      text(definition.module, "definition module"))
             .second)
      throw std::invalid_argument("load: duplicate definition name");
  }
  const auto lines = input(options->lines, options->line_count, "qudit lines");
  result.lines.reserve(lines.size());
  for (const auto &line : lines) {
    capi::checkFixedLayout(line, "load qudit line");
    if (line.drive > 1 || line.readout > 1)
      throw std::invalid_argument("load: qudit line flags must be 0 or 1");
    result.lines.emplace_back(line.drive != 0, line.readout != 0);
  }
  return result;
}

struct ForeignModule {
  std::shared_ptr<mlir::MLIRContext> context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};

ForeignModule readWithContext(std::shared_ptr<mlir::MLIRContext> context,
                              const std::string &data, bool verify) {
  auto parse = [&] {
    auto program = loader::read(context.get(), data, verify);
    return ForeignModule{context, std::move(program)};
  };
  try {
    return parse();
  } catch (const NeedsSimulationDialect &) {
    context = SimulationContextPool::acquire(0);
  } catch (const NeedsRegisteredApart &) {
    context = SharedContextPool::acquireForLoad(true);
  }
  try {
    return parse();
  } catch (const NeedsSimulationDialect &) {
    context = SimulationContextPool::acquire(0);
  }
  return parse();
}

ForeignModule readForeign(const std::string &data, const Reading &options) {
  const bool resolve = !options.definitions.empty();
  const bool coupled = data.find("coupling_line") != std::string::npos ||
                       data.find("move_line") != std::string::npos;
  auto load = [&](bool requireCoupled) {
    auto program = readWithContext(
        SharedContextPool::acquireForLoad(requireCoupled), data, !resolve);
    if (resolve && !resolveDefinitionsIn(*program.module, options.definitions,
                                         options.entry, options.lines,
                                         /*keepParsed=*/true))
      loader::verify(*program.module);
    return program;
  };
  try {
    return load(coupled);
  } catch (const NeedsRegisteredApart &) {
    // A resolved definition can require dialects absent from the source.
    return load(true);
  }
}

loader::GivenValue argument(const cqp_load_value &value) {
  loader::GivenValue result;
  switch (value.kind) {
  case CQP_LOAD_FLOAT:
    result.number = value.floating;
    break;
  case CQP_LOAD_INTEGER:
    result.integer = true;
    result.whole = value.integer;
    result.number = static_cast<double>(value.integer);
    break;
  case CQP_LOAD_WAVEFORM: {
    result.listed = true;
    const auto count = capi::spanCount(value.samples, "waveform samples");
    const auto samples = capi::inputSpan(value.samples.data, count, "samples");
    if (!samples.empty())
      result.samples.assign(samples.begin(), samples.end());
    break;
  }
  default:
    throw std::invalid_argument("load: unknown value kind");
  }
  return result;
}

loader::LoadFunctionInputs functionOptions(const cqp_load_options &options) {
  validateOptions(options,
                  CQP_ABI_SIZE_THROUGH(cqp_load_options, link_id_count),
                  "cqp_load_options");
  if (options.flags & ~CQP_LOAD_COPY_CALLED_FUNCTIONS)
    throw std::invalid_argument("load: unknown load flags");
  loader::LoadFunctionInputs result;
  result.entry = text(options.entry, "entry");
  result.schedule = text(options.schedule, "schedule");
  result.clockGHz = options.clock_ghz;
  result.qudits = options.qudit_count;
  result.copyCalledFunctions =
      (options.flags & CQP_LOAD_COPY_CALLED_FUNCTIONS) != 0;
  for (const auto &value :
       input(options.values, options.value_count, "values")) {
    capi::checkFixedLayout(value, "load value");
    if (!result.values.emplace(text(value.name, "value name"), argument(value))
             .second)
      throw std::invalid_argument("load: duplicate value name");
  }
  for (const auto &latency :
       input(options.latencies, options.latency_count, "latencies")) {
    capi::checkFixedLayout(latency, "load latency");
    if (!result.latencies
             .emplace(text(latency.name, "latency name"),
                      std::array{latency.minimum_ns, latency.nominal_ns,
                                 latency.maximum_ns})
             .second)
      throw std::invalid_argument("load: duplicate latency name");
  }
  for (const auto &key : input(options.dispatch_keys,
                               options.dispatch_key_count, "dispatch keys")) {
    capi::checkFixedLayout(key, "load dispatch key");
    if (!result.dispatchKeys
             .emplace(text(key.name, "dispatch key name"), key.key)
             .second)
      throw std::invalid_argument("load: duplicate dispatch key name");
  }
  for (const auto &link :
       input(options.link_ids, options.link_id_count, "link ids")) {
    capi::checkFixedLayout(link, "load link ID");
    if (!result.linkIds.emplace(link.written_id, link.device_id).second)
      throw std::invalid_argument("load: duplicate written link id");
  }
  return result;
}

cqp_module_s &getSource(cqp_module source) {
  if (!source)
    throw std::invalid_argument("load: the source module must be provided");
  return *source;
}

std::unique_ptr<cqp_module_s> moduleHandle(ForeignModule held,
                                           size_t readBytes) {
  DecodedModule decoded;
  decoded.module = std::move(held.module);
  // The loader can retain classical expressions and loops from the input.
  decoded.runTime = true;
  decoded.loops = true;
  auto result =
      std::make_unique<cqp_module_s>(held.context, std::move(decoded));
  result->readBytes = readBytes;
  return result;
}

std::unique_ptr<char[]> ownedBytes(const std::string &bytes) {
  if (bytes.empty())
    return {};
  auto owner = std::make_unique<char[]>(bytes.size());
  std::memcpy(owner.get(), bytes.data(), bytes.size());
  return owner;
}

template <size_t Minimum, typename Table>
void prepareNames(Table *out) {
  if (!out)
    throw std::invalid_argument("load: out must be provided");
  const size_t size = out->size;
  if (size < Minimum)
    throw capi::AbiError("load: name result table is too small");
  Table empty{};
  empty.size = size;
  capi::storeSizedOutput<Minimum>(out, empty, size);
}

template <typename Table, typename Source, typename Name, typename Entry>
void packNames(Table &out, const Source &source, Name name, Entry entry) {
  if (source.empty())
    return;
  using Row = decltype(entry(*source.begin(), cqp_load_text{}));
  if (source.size() > SIZE_MAX / sizeof(Row))
    throw std::length_error("load: name result table is too large");
  const size_t recordBytes = source.size() * sizeof(Row);
  size_t totalBytes = recordBytes;
  for (const auto &item : source) {
    const size_t length = name(item).size();
    if (length >= SIZE_MAX - totalBytes)
      throw std::length_error("load: name result table is too large");
    totalBytes += length + 1;
  }
  auto storage = std::make_unique<char[]>(totalBytes);
  char *nextName = storage.get() + recordBytes;
  char *nextEntry = storage.get();
  for (const auto &item : source) {
    const std::string &spelling = name(item);
    std::memcpy(nextName, spelling.c_str(), spelling.size() + 1);
    const Row row =
        entry(item, {sizeof(cqp_load_text), nextName, spelling.size()});
    std::memcpy(nextEntry, &row, sizeof(row));
    nextEntry += sizeof(row);
    nextName += spelling.size() + 1;
  }
  out.names = reinterpret_cast<const Row *>(storage.get());
  out.count = source.size();
  out.storage = {storage.release(), totalBytes};
}

size_t addTableSize(size_t used, size_t added) {
  if (added > SIZE_MAX - used)
    throw std::length_error("load: classical declaration table is too large");
  return used + added;
}

void packClassicalDeclarations(
    cqp_classical_declaration_table &out,
    const std::vector<loader::LoadedCallable> &source) {
  if (source.empty())
    return;
  if (source.size() > SIZE_MAX / sizeof(cqp_classical_declaration))
    throw std::length_error("load: classical declaration table is too large");
  const size_t rowBytes = source.size() * sizeof(cqp_classical_declaration);
  size_t descriptorCount = 0;
  size_t textBytes = 0;
  auto countText = [&](const std::string &spelling) {
    textBytes = addTableSize(addTableSize(textBytes, spelling.size()), 1);
  };
  for (const auto &item : source) {
    countText(item.name);
    countText(item.mode);
    countText(item.submit);
    for (const auto *fields : {&item.arguments, &item.results}) {
      descriptorCount = addTableSize(descriptorCount, fields->size());
      for (const auto &field : *fields)
        countText(field);
    }
  }
  if (descriptorCount > SIZE_MAX / sizeof(cqp_load_text))
    throw std::length_error("load: classical declaration table is too large");
  const size_t descriptorBytes = descriptorCount * sizeof(cqp_load_text);
  const size_t totalBytes =
      addTableSize(addTableSize(rowBytes, descriptorBytes), textBytes);
  auto storage = std::make_unique<char[]>(totalBytes);
  char *nextRow = storage.get();
  char *nextDescriptor = nextRow + rowBytes;
  char *nextText = nextDescriptor + descriptorBytes;
  auto writeText = [&](const std::string &spelling) -> cqp_load_text {
    const cqp_load_text view{sizeof(cqp_load_text), nextText, spelling.size()};
    std::memcpy(nextText, spelling.c_str(), spelling.size() + 1);
    nextText += spelling.size() + 1;
    return view;
  };
  auto writeDescriptors =
      [&](const std::vector<std::string> &fields) -> cqp_load_text_span {
    if (fields.empty())
      return {sizeof(cqp_load_text_span), nullptr, 0};
    const auto view = reinterpret_cast<const cqp_load_text *>(nextDescriptor);
    for (const auto &field : fields) {
      const auto spelling = writeText(field);
      std::memcpy(nextDescriptor, &spelling, sizeof(spelling));
      nextDescriptor += sizeof(spelling);
    }
    return {sizeof(cqp_load_text_span), view, fields.size()};
  };
  for (const auto &item : source) {
    const cqp_classical_declaration row{
        writeText(item.name), writeDescriptors(item.arguments),
        writeDescriptors(item.results), writeText(item.mode),
        writeText(item.submit)};
    std::memcpy(nextRow, &row, sizeof(row));
    nextRow += sizeof(row);
  }
  out.declarations =
      reinterpret_cast<const cqp_classical_declaration *>(storage.get());
  out.count = source.size();
  out.storage = {storage.release(), totalBytes};
}

struct LoadedArgument {
  std::string name;
  uint32_t kind;
};

std::vector<LoadedArgument> loadedArguments(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main || main.isExternal())
    throw std::invalid_argument("load: expected a loaded main function body");

  auto names = module->getAttrOfType<mlir::ArrayAttr>("pulse.param_names");
  const size_t count = names ? names.size() : 0;
  std::vector<LoadedArgument> arguments;
  for (mlir::Type type : main.getArgumentTypes()) {
    if (mlir::isa<pulse::QuditType>(type))
      continue;
    uint32_t kind = CQP_LOAD_FLOAT;
    if (mlir::isa<pulse::WaveformType>(type))
      kind = CQP_LOAD_WAVEFORM;
    else if (!type.isF64())
      throw std::invalid_argument("load: unexpected remaining argument type");
    if (arguments.size() == count)
      throw std::invalid_argument("load: a remaining argument has no name");
    auto name = mlir::dyn_cast<mlir::StringAttr>(names[arguments.size()]);
    if (!name || name.getValue().empty())
      throw std::invalid_argument("load: expected a nonempty argument name");
    arguments.push_back({name.getValue().str(), kind});
  }
  if (arguments.size() != count)
    throw std::invalid_argument("load: a name has no remaining argument");
  return arguments;
}

} // namespace

cqp_status cqp_module_read(const void *data, size_t byte_count,
                           const cqp_read_options *options, cqp_module *out) {
  return capi::protect([&] {
    if (!out)
      throw std::invalid_argument("load: out must be provided");
    *out = nullptr;
    auto dataBytes =
        text(static_cast<const char *>(data), byte_count, "module");
    auto reading = readingOptions(options);
    registerContextForkHandlers();
    auto held = moduleHandle(readForeign(dataBytes, reading), byte_count);
    *out = held.release();
  });
}

cqp_status cqp_module_resolve_definitions(cqp_module module,
                                          const cqp_read_options *options) {
  return capi::protect([&] {
    auto &handle = getSource(module);
    if (!options)
      throw std::invalid_argument("definition options must be provided");
    auto reading = readingOptions(options);
    if (!reading.entry.empty() && reading.entry != "main")
      throw std::invalid_argument("a packed module's entry is main");
    auto pending =
        std::make_shared<cqp_pending_definitions>(cqp_pending_definitions{
            std::move(reading.definitions), std::move(reading.lines)});
    std::lock_guard guard(handle.mutex);
    if (!handle.decoded.kernelCalls)
      throw std::invalid_argument(
          "the module has no unresolved definition calls");
    handle.pendingDefinitions = std::move(pending);
  });
}

cqp_status cqp_module_swap_definitions(cqp_module source,
                                       const cqp_read_options *replacement,
                                       double clock_ghz, cqp_module *out) {
  return capi::protect([&] {
    if (!out)
      throw std::invalid_argument("load: out must be provided");
    *out = nullptr;
    if (!replacement)
      throw std::invalid_argument("load: replacement options must be provided");
    if (!std::isfinite(clock_ghz) || clock_ghz <= 0)
      throw std::invalid_argument(
          "load: calibration clock must be finite and positive");
    const auto reading = readingOptions(replacement);
    if (reading.entry.empty())
      throw std::invalid_argument("load: replacement entry is required");
    auto &handle = getSource(source);
    auto held = [&] {
      std::lock_guard guard(handle.mutex);
      return ForeignModule{handle.context, mlir::OwningOpRef<mlir::ModuleOp>(
                                               handle.decoded.module->clone())};
    }();
    SharedContextPool::charge(held.context.get(),
                              static_cast<int64_t>(handle.readBytes / 8));
    if (!swapDefinitionsIn(*held.module, reading.definitions, reading.entry,
                           reading.lines, clock_ghz))
      throw std::invalid_argument("load: no calls use these definitions");
    *out = moduleHandle(std::move(held), handle.readBytes).release();
  });
}

cqp_status cqp_module_load_function(cqp_module source,
                                    const cqp_load_options *options,
                                    cqp_module *out, cqp_buffer *bytecode) {
  return capi::protect([&] {
    if (out)
      *out = nullptr;
    if (bytecode)
      *bytecode = {};
    if (!out && !bytecode)
      throw std::invalid_argument(
          "load: a module or bytecode output is required");
    if (!options)
      throw std::invalid_argument("load: function options must be provided");
    auto request = functionOptions(*options);
    auto &handle = getSource(source);
    auto context = handle.context;
    SharedContextPool::charge(context.get(),
                              static_cast<int64_t>(handle.readBytes / 8));
    auto held = [&] {
      std::lock_guard guard(handle.mutex);
      auto loaded = loader::function(*handle.decoded.module, request);
      return ForeignModule{std::move(context), std::move(loaded)};
    }();

    std::string bytes;
    if (bytecode) {
      const bool coupled = pulse::holdsCouplingLines(*held.context) ||
                           held.context->getLoadedDialect("complex") != nullptr;
      bytes = writeModuleBytecode(
          *held.module, coupled ? kCoupledBytecodeProducer : kBytecodeProducer);
    }
    auto owned = ownedBytes(bytes);
    auto loaded =
        out ? moduleHandle(std::move(held), handle.readBytes) : nullptr;
    if (out)
      *out = loaded.release();
    if (bytecode)
      *bytecode = {owned.release(), bytes.size()};
  });
}

cqp_status cqp_module_loaded_arguments(cqp_module loaded,
                                       cqp_loaded_argument_table *out) {
  return capi::protect([&] {
    prepareNames<CQP_ABI_SIZE_THROUGH(cqp_loaded_argument_table, storage)>(out);
    auto &handle = getSource(loaded);
    auto arguments = [&] {
      std::lock_guard guard(handle.mutex);
      return loadedArguments(*handle.decoded.module);
    }();
    packNames(
        *out, arguments,
        [](const LoadedArgument &arg) -> const std::string & {
          return arg.name;
        },
        [](const LoadedArgument &arg, cqp_load_text name) {
          return cqp_loaded_argument{name, arg.kind};
        });
  });
}

cqp_status
cqp_check_calibration_definition(const cqp_load_definition *definition,
                                 double clock_ghz) {
  return capi::protect([&] {
    if (!definition)
      throw std::invalid_argument("calibration definition must be provided");
    capi::checkFixedLayout(*definition, "calibration definition");
    if (!std::isfinite(clock_ghz) || clock_ghz <= 0)
      throw std::invalid_argument(
          "calibration clock must be finite and positive");
    auto name = text(definition->name, "definition name");
    auto source = text(definition->module, "definition module");
    auto checked =
        definitions::check({{std::move(name), std::move(source)}}, clock_ghz);
    const auto &why = checked.begin()->second;
    if (!why.empty())
      throw std::invalid_argument(why);
  });
}

cqp_status
cqp_calibration_definition_signature(const cqp_load_definition *definition,
                                     const cqp_load_qudit_lines *lines,
                                     size_t line_count, cqp_buffer *out) {
  return capi::protect([&] {
    if (!out)
      throw std::invalid_argument(
          "definition signature output must be provided");
    *out = {};
    if (!definition)
      throw std::invalid_argument("calibration definition must be provided");
    capi::checkFixedLayout(*definition, "calibration definition");
    auto given = input(lines, line_count, "qudit lines");
    std::vector<std::pair<bool, bool>> flags;
    flags.reserve(given.size());
    for (const auto &line : given) {
      capi::checkFixedLayout(line, "load qudit line");
      if (line.drive > 1 || line.readout > 1)
        throw std::invalid_argument("qudit line flags must be 0 or 1");
      flags.emplace_back(line.drive != 0, line.readout != 0);
    }
    const auto signature = definitions::signature(
        text(definition->name, "definition name"),
        text(definition->module, "definition module"), flags);
    llvm::json::Array values, qudits, coupling, returned;
    for (const auto &[name, type, length] : signature.values)
      values.emplace_back(llvm::json::Array{name, type, length});
    for (const auto &[drive, readout] : signature.qudits)
      qudits.emplace_back(llvm::json::Array{drive, readout});
    for (const auto &line : signature.coupling) {
      llvm::json::Array positions;
      for (int64_t qudit : line)
        positions.emplace_back(qudit);
      coupling.emplace_back(std::move(positions));
    }
    for (int64_t index : signature.returned)
      returned.emplace_back(index);
    llvm::json::Object defaults;
    for (const auto &[name, cycles] : signature.lengthDefaults)
      defaults[name] = cycles;
    const auto json = llvm::json::Value(
        llvm::json::Object{{"values", std::move(values)},
                           {"qudits", std::move(qudits)},
                           {"coupling", std::move(coupling)},
                           {"readouts", signature.readouts},
                           {"returned", std::move(returned)},
                           {"defaults", std::move(defaults)}});
    std::string bytes;
    llvm::raw_string_ostream stream(bytes);
    stream << json;
    auto owned = ownedBytes(bytes);
    *out = {owned.release(), bytes.size()};
  });
}

cqp_status cqp_module_held_calls(cqp_module source, cqp_held_call_table *out) {
  return capi::protect([&] {
    prepareNames<CQP_ABI_SIZE_THROUGH(cqp_held_call_table, storage)>(out);
    auto &handle = getSource(source);
    auto names = [&] {
      std::lock_guard guard(handle.mutex);
      return loader::heldCalls(*handle.decoded.module);
    }();
    packNames(
        *out, names,
        [](const std::string &name) -> const std::string & { return name; },
        [](const std::string &, cqp_load_text text) { return text; });
  });
}

cqp_status
cqp_module_classical_declarations(cqp_module source,
                                  cqp_classical_declaration_table *out) {
  return capi::protect([&] {
    prepareNames<CQP_ABI_SIZE_THROUGH(cqp_classical_declaration_table,
                                      storage)>(out);
    auto &handle = getSource(source);
    auto declarations = [&] {
      std::lock_guard guard(handle.mutex);
      return loader::callableData(*handle.decoded.module);
    }();
    packClassicalDeclarations(*out, declarations);
  });
}

cqp_status cqp_module_link_names(cqp_module source, cqp_link_name_table *out) {
  return capi::protect([&] {
    prepareNames<CQP_ABI_SIZE_THROUGH(cqp_link_name_table, storage)>(out);
    auto &handle = getSource(source);
    auto names = [&] {
      std::lock_guard guard(handle.mutex);
      return loader::linkNameData(*handle.decoded.module);
    }();
    packNames(
        *out, names,
        [](const auto &item) -> const std::string & { return item.second; },
        [](const auto &item, cqp_load_text text) {
          return cqp_loaded_link_name{item.first, text};
        });
  });
}
