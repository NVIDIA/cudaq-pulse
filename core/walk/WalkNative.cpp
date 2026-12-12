//===- WalkNative.cpp - The native module of the walk ---------------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// _walk_native: the native code that reads a scheduled program for a
// backend. It is an extension module of its own, which Python loads when a
// program first imports it, so that `import cudaq_pulse` and the main
// extension (_cudaq_pulse_native) are what they are without it.
//
// The main extension holds its MLIR statically and exports nothing but its
// init function, so this module cannot call into it. read() copies a
// module of the main extension as the main extension copies one for a
// lowering: the module's bytecode (PulseModule.serialize()), read into a
// context of this module's own that has the dialects of the main
// extension's shared context. The Program it returns keeps that copy, so
// that every later reading of the program reads it without reading the
// module again. A module that holds a coupling line is read into a context
// that registers their ops (cudaq-pulse/Dialect/Pulse/CouplingLines.h), as
// the main extension reads a pickled one: its bytecode says so.
//
//===----------------------------------------------------------------------===//

#include "ContextDialects.h"
#include "ProgramTree.h"

#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"

#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace nb = nanobind;

namespace {

/// A context that programs are read into, and the lock that every use of
/// it and of the modules in it holds. Each thread reads into a context of
/// its own (`readingContext`); a Program keeps the context its module is
/// in, so a context is freed once the thread has moved on to a new one and
/// the last program read into it is freed. A program may be read on any
/// thread: the lock is what makes that safe.
///
/// Nothing waits for the lock while it holds it, nor while it holds Python
/// (the GIL, or its thread state where there is no GIL): see Held. A
/// program freed while the lock is taken, which Python may do in the middle
/// of a reading (a collection of garbage), does not wait either: its module
/// waits in `unfreed` for the next holder of the lock to free it.
struct Context {
  /// `coupled`: the context registers the ops of coupling lines.
  explicit Context(bool coupled)
      : context(cudaq_pulse::sharedContextDialects(),
                mlir::MLIRContext::Threading::DISABLED) {
    context.loadAllAvailableDialects();
    if (coupled)
      pulse::registerCouplingLines(context);
  }

  /// Frees the modules of programs freed while the lock was taken. The
  /// lock is held.
  void freeUnfreed() {
    std::vector<mlir::OwningOpRef<mlir::ModuleOp>> freeing;
    {
      std::lock_guard<std::mutex> guard(unfreedLock);
      freeing.swap(unfreed);
    }
  }

  mlir::MLIRContext context;
  std::mutex lock;
  // Freed before the context, in which they live.
  std::mutex unfreedLock;
  std::vector<mlir::OwningOpRef<mlir::ModuleOp>> unfreed;
  // Touched only by the thread that reads into the context.
  int reads = 0;
  size_t words = 0;
};

/// The context whose lock this thread holds through Held, if any.
thread_local const Context *holding = nullptr;

/// The lock of `context`, held. A thread that holds Python (`python`)
/// lets go of it while it waits, so that the thread that holds the lock
/// can go on.
class Held {
public:
  Held(Context &context, bool python) : held(context.lock, std::try_to_lock) {
    if (!held.owns_lock()) {
      if (python) {
        nb::gil_scoped_release release;
        held.lock();
      } else {
        held.lock();
      }
    }
    holding = &context;
    context.freeUnfreed();
  }
  ~Held() { holding = nullptr; }
  Held(const Held &) = delete;

private:
  std::unique_lock<std::mutex> held;
};

/// The context this thread reads `bytes` of bytecode into. As the main
/// extension's copies for a lowering (cudaq_pulse::copyForLowering), the
/// thread replaces it once it has read 256 modules or 2^20 words of them
/// (bytes / 8) into it, so that what the modules uniqued in it is freed
/// with the programs read into it. A module that holds a coupling line
/// (`coupled`) is read into a context that registers their ops, which the
/// thread keeps apart.
std::shared_ptr<Context> readingContext(size_t bytes, bool coupled) {
  constexpr int kMostReads = 256;
  constexpr size_t kMostWords = size_t(1) << 20;
  thread_local std::shared_ptr<Context> plain, withCouplingLines;
  std::shared_ptr<Context> &current = coupled ? withCouplingLines : plain;
  if (!current || current->reads >= kMostReads || current->words >= kMostWords)
    current = std::make_shared<Context>(coupled);
  ++current->reads;
  current->words += bytes / 8;
  return current;
}

/// A scheduled program as read(): a copy of a PulseModule's scheduled
/// module, made once, which every reading of the program reads. It is a
/// copy: a change to the PulseModule after read() is not in it.
class Program {
public:
  Program(std::shared_ptr<Context> context,
          mlir::OwningOpRef<mlir::ModuleOp> module)
      : context(std::move(context)), module(std::move(module)) {}
  Program(Program &&) = default;
  Program(const Program &) = delete;
  ~Program() {
    if (!context)
      return;
    std::unique_lock<std::mutex> held(context->lock, std::defer_lock);
    if (holding != context.get() && held.try_lock()) {
      module = nullptr;
      context->freeUnfreed();
      return;
    }
    std::lock_guard<std::mutex> guard(context->unfreedLock);
    context->unfreed.push_back(std::move(module));
  }

  /// The program as one tree: cudaq_pulse::programTree(), with `values`
  /// bound to the main function's arguments.
  nb::object tree(const std::vector<double> &values) {
    Held held(*context, /*python=*/true);
    PyObject *tree = cudaq_pulse::programTree(*module, /*calls=*/true, values);
    if (!tree)
      throw nb::python_error();
    return nb::steal(tree);
  }

private:
  // Freed after the module, which lives in it.
  std::shared_ptr<Context> context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};

/// `module`, a PulseModule of the main extension, read once.
Program readProgram(nb::handle module) {
  nb::object type =
      nb::module_::import_("cudaq_pulse._native._cudaq_pulse_native")
          .attr("PulseModule");
  int isModule = PyObject_IsInstance(module.ptr(), type.ptr());
  if (isModule < 0)
    throw nb::python_error();
  if (!isModule)
    throw nb::type_error("read() reads a PulseModule");
  // (module bytecode, source bytecode, ...): what pickling writes.
  nb::object state = module.attr("serialize")();
  nb::bytes bytes = nb::cast<nb::bytes>(state[0]);
  std::shared_ptr<Context> context = readingContext(
      bytes.size(), cudaq_pulse::writtenWithCouplingLines(
                        std::string_view(bytes.c_str(), bytes.size())));
  mlir::OwningOpRef<mlir::ModuleOp> read;
  std::string failure;
  {
    nb::gil_scoped_release release;
    Held held(*context, /*python=*/false);
    mlir::ScopedDiagnosticHandler diagnostics(
        &context->context, [&](mlir::Diagnostic &diagnostic) {
          failure += diagnostic.str();
          return mlir::success();
        });
    // The module was verified where it was made.
    mlir::ParserConfig config(&context->context, /*verifyAfterParse=*/false);
    read = mlir::parseSourceString<mlir::ModuleOp>(
        llvm::StringRef(bytes.c_str(), bytes.size()), config);
  }
  if (!read) {
    // A program that takes an expectation holds the simulation dialect,
    // which no backend runs and this module's contexts do not load:
    // refused by name, as the main extension refuses its copy.
    cudaq_pulse::requireSimulationDialect(
        llvm::StringRef(bytes.c_str(), bytes.size()), &context->context);
    throw std::runtime_error("read: cannot read the module: " + failure);
  }
  return Program(std::move(context), std::move(read));
}

} // namespace

NB_MODULE(_walk_native, m) {
  nb::class_<Program>(m, "Program",
                      "A scheduled program, read once from a PulseModule: a "
                      "copy, which a later change to the PulseModule does "
                      "not change")
      .def("tree", &Program::tree, nb::arg("values") = std::vector<double>(),
           "The program as one tree, (lines, nodes, definitions): "
           "site_tree() with every submission, answer and call, and each "
           "called function's nodes once; each tone change with its amount, "
           "the main function's float arguments taken as *values*");
  m.def("read", &readProgram, nb::arg("module"),
        "The scheduled program of a PulseModule, read once for every "
        "reading of it");
}
