// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "ModuleLoader.h"
#include <initializer_list>
#include <stdexcept>
#include <utility>

namespace cudaq_pulse::loader {
namespace {
// The GIL is released while native loading runs.
struct Released {
  PyThreadState *state = PyEval_SaveThread();
  ~Released() { PyEval_RestoreThread(state); }
};

/// A reference this scope owns.
struct Owned {
  PyObject *object;
  explicit Owned(PyObject *object) : object(object) {}
  ~Owned() { Py_XDECREF(object); }
  Owned(const Owned &) = delete;
  Owned &operator=(const Owned &) = delete;
  PyObject *release() {
    PyObject *given = object;
    object = nullptr;
    return given;
  }
};

[[noreturn]] void wrongArgument(const char *what) {
  PyErr_Clear();
  throw std::invalid_argument(std::string("load: ") + what);
}

llvm::StringRef bytesOf(PyObject *module) {
  char *data = nullptr;
  Py_ssize_t size = 0;
  if (PyBytes_AsStringAndSize(module, &data, &size))
    wrongArgument("the module is given as bytes");
  return {data, static_cast<size_t>(size)};
}

std::string textOf(PyObject *text) {
  Py_ssize_t size = 0;
  const char *data = PyUnicode_AsUTF8AndSize(text, &size);
  if (!data)
    wrongArgument("a name is given as str");
  return std::string(data, static_cast<size_t>(size));
}

int64_t integerOf(PyObject *value) {
  long long number = PyLong_AsLongLong(value);
  if (number == -1 && PyErr_Occurred())
    wrongArgument("a key or a link id is given as int");
  return number;
}

double numberOf(PyObject *value) {
  double number = PyFloat_AsDouble(value);
  if (number == -1.0 && PyErr_Occurred())
    wrongArgument("a latency is given as a number");
  return number;
}

/// Calls `each(key, value)` (borrowed) for the items of the dict `table`.
template <typename Fn>
void forItems(PyObject *table, Fn &&each) {
  if (!PyDict_Check(table))
    wrongArgument("latencies, keys and devices are given as dicts");
  Py_ssize_t position = 0;
  PyObject *key = nullptr, *value = nullptr;
  while (PyDict_Next(table, &position, &key, &value))
    each(key, value);
}

PyObject *textObject(const std::string &text) {
  return PyUnicode_FromStringAndSize(text.data(),
                                     static_cast<Py_ssize_t>(text.size()));
}

PyObject *textList(const std::vector<std::string> &texts) {
  Owned list(PyList_New(static_cast<Py_ssize_t>(texts.size())));
  if (!list.object)
    return nullptr;
  for (size_t i = 0; i < texts.size(); ++i) {
    PyObject *text = textObject(texts[i]);
    if (!text)
      return nullptr;
    PyList_SetItem(list.object, static_cast<Py_ssize_t>(i), text);
  }
  return list.release();
}

PyObject *optionalNumber(const std::optional<double> &value) {
  if (value)
    return PyFloat_FromDouble(*value);
  Py_INCREF(Py_None);
  return Py_None;
}

PyObject *optionalInteger(const std::optional<int64_t> &value) {
  if (value)
    return PyLong_FromLongLong(*value);
  Py_INCREF(Py_None);
  return Py_None;
}

/// A new tuple of `items`, which it takes; null when any is null.
PyObject *tupleOf(std::initializer_list<PyObject *> items) {
  Owned tuple(PyTuple_New(static_cast<Py_ssize_t>(items.size())));
  bool complete = tuple.object != nullptr;
  for (PyObject *item : items)
    complete = complete && item;
  Py_ssize_t index = 0;
  for (PyObject *item : items) {
    if (complete)
      PyTuple_SetItem(tuple.object, index++, item);
    else
      Py_XDECREF(item);
  }
  return complete ? tuple.release() : nullptr;
}

} // namespace

mlir::OwningOpRef<mlir::ModuleOp> read(mlir::MLIRContext *ctx, PyObject *module,
                                       bool verify) {
  // The binding's argument remains live throughout this synchronous load;
  // releasing the GIL does not let a thread modify its immutable bytes.
  llvm::StringRef text = bytesOf(module);
  Released released;
  return read(ctx, text, verify);
}

PyObject *callables(mlir::ModuleOp module) {
  auto rows = callableData(module);
  Owned list(PyList_New(static_cast<Py_ssize_t>(rows.size())));
  if (!list.object)
    return nullptr;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto &[name, key, device, args, results, latency, mode, submit,
                 timeout, deadline, reaction] = rows[i];
    PyObject *row =
        tupleOf({textObject(name), PyLong_FromLongLong(key),
                 PyLong_FromLongLong(device), textList(args), textList(results),
                 tupleOf({PyFloat_FromDouble(latency[0]),
                          PyFloat_FromDouble(latency[1]),
                          PyFloat_FromDouble(latency[2])}),
                 textObject(mode), textObject(submit), optionalNumber(timeout),
                 optionalNumber(deadline), optionalNumber(reaction)});
    if (!row)
      return nullptr;
    PyList_SetItem(list.object, static_cast<Py_ssize_t>(i), row);
  }
  return list.release();
}

PyObject *linkNames(mlir::ModuleOp module) {
  auto names = linkNameData(module);
  Owned table(PyDict_New());
  if (!table.object)
    return nullptr;
  for (const auto &[link, name] : names) {
    Owned key(PyLong_FromLongLong(link)), value(textObject(name));
    if (!key.object || !value.object ||
        PyDict_SetItem(table.object, key.object, value.object))
      return nullptr;
  }
  return table.release();
}

PyObject *submissions(mlir::MLIRContext *ctx, PyObject *module) {
  llvm::StringRef text = bytesOf(module);
  std::vector<LoadedSubmission> rows;
  {
    Released released;
    rows = submissionData(ctx, text);
  }
  Owned list(PyList_New(static_cast<Py_ssize_t>(rows.size())));
  if (!list.object)
    return nullptr;
  for (size_t i = 0; i < rows.size(); ++i) {
    const auto &[name, written, needed, words, indirect] = rows[i];
    Owned sent(PyList_New(static_cast<Py_ssize_t>(words.size())));
    if (!sent.object)
      return nullptr;
    for (size_t at = 0; at < words.size(); ++at) {
      PyObject *word = optionalInteger(words[at]);
      if (!word)
        return nullptr;
      PyList_SetItem(sent.object, static_cast<Py_ssize_t>(at), word);
    }
    PyObject *row = tupleOf({textObject(name), PyLong_FromLongLong(written),
                             PyLong_FromLongLong(needed), sent.release(),
                             PyBool_FromLong(indirect ? 1 : 0)});
    if (!row)
      return nullptr;
    PyList_SetItem(list.object, static_cast<Py_ssize_t>(i), row);
  }
  return list.release();
}

/// The name `entry` gives: it is the name, or (name, policy) for a function
/// its caller schedules by `schedule`, or (name, policy or "", values) for
/// one given the values of its value arguments by name, each an int or a
/// float; a fourth item true makes a copy of each called function a call
/// gives its written lengths too (`copies`, Loader::retimeCalled).
std::string entryOf(PyObject *entry, std::string &schedule, GivenValues &given,
                    bool &copies) {
  Py_ssize_t size = 0;
  if (const char *data = PyUnicode_AsUTF8AndSize(entry, &size))
    return std::string(data, static_cast<size_t>(size));
  if (!PyTuple_Check(entry) || PyTuple_Size(entry) < 2 ||
      PyTuple_Size(entry) > 4)
    wrongArgument("a name is given as str");
  PyErr_Clear();
  schedule = textOf(PyTuple_GetItem(entry, 1));
  if (PyTuple_Size(entry) == 4)
    copies = PyObject_IsTrue(PyTuple_GetItem(entry, 3)) == 1;
  if (PyTuple_Size(entry) >= 3)
    forItems(PyTuple_GetItem(entry, 2), [&](PyObject *key, PyObject *value) {
      GivenValue &number = given[textOf(key)];
      if (PyTuple_Check(value)) {
        // A waveform value: its samples, as the frontend checked them.
        number.listed = true;
        Py_ssize_t count = PyTuple_Size(value);
        number.samples.reserve(static_cast<size_t>(count));
        for (Py_ssize_t i = 0; i < count; ++i) {
          number.samples.push_back(PyFloat_AsDouble(PyTuple_GetItem(value, i)));
          if (number.samples.back() == -1.0 && PyErr_Occurred())
            wrongArgument("a waveform value is a tuple of floats");
        }
        return;
      }
      number.integer = PyLong_Check(value);
      if (number.integer) {
        number.whole = PyLong_AsLongLong(value);
        if (number.whole == -1 && PyErr_Occurred())
          wrongArgument("a value given as an int fits in 64 bits");
        number.number = static_cast<double>(number.whole);
      } else {
        number.number = PyFloat_AsDouble(value);
        if (number.number == -1.0 && PyErr_Occurred())
          wrongArgument("a value is given as an int or a float");
      }
    });
  return textOf(PyTuple_GetItem(entry, 0));
}

mlir::OwningOpRef<mlir::ModuleOp>
function(mlir::OwningOpRef<mlir::ModuleOp> module, PyObject *entry,
         double clockGHz, int64_t qudits, PyObject *latencies, PyObject *keys,
         PyObject *devices) {
  LoadFunctionInputs input;
  input.clockGHz = clockGHz;
  input.qudits = qudits;
  input.entry =
      entryOf(entry, input.schedule, input.values, input.copyCalledFunctions);
  forItems(latencies, [&](PyObject *key, PyObject *value) {
    std::array<double, 3> latency{};
    for (Py_ssize_t i = 0; i < 3; ++i) {
      Owned item(PySequence_GetItem(value, i));
      if (!item.object)
        wrongArgument("a latency is given as (min, nominal, max)");
      latency[static_cast<size_t>(i)] = numberOf(item.object);
    }
    input.latencies[textOf(key)] = latency;
  });
  forItems(keys, [&](PyObject *key, PyObject *value) {
    input.dispatchKeys[textOf(key)] = integerOf(value);
  });
  forItems(devices, [&](PyObject *key, PyObject *value) {
    input.linkIds[integerOf(key)] = integerOf(value);
  });
  Released released;
  return function(std::move(module), input);
}

} // namespace cudaq_pulse::loader
