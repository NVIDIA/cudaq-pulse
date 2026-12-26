// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ControllerExportValue.h"

namespace controller_export_objects {

using Value = cudaq_pulse::controller_export::Value;

inline Value fromPython(nb::handle object) {
  PyObject *held = object.ptr();
  if (object.is_none())
    return {};
  if (PyBool_Check(held))
    return Value(held == Py_True);
  if (PyLong_Check(held)) {
    auto value = PyLong_AsLongLong(held);
    if (value == -1 && PyErr_Occurred())
      throw nb::python_error();
    return Value(static_cast<int64_t>(value));
  }
  if (PyFloat_Check(held)) {
    const auto value = PyFloat_AsDouble(held);
    if (value == -1.0 && PyErr_Occurred())
      throw nb::python_error();
    return Value(value);
  }
  if (PyUnicode_Check(held))
    return Value(nb::cast<std::string>(object));
  if (PyDict_Check(held)) {
    Value::Object fields;
    Py_ssize_t position = 0;
    PyObject *name, *value;
    while (PyDict_Next(held, &position, &name, &value))
      fields.emplace_back(nb::cast<std::string>(nb::handle(name)),
                          fromPython(nb::handle(value)));
    return fields;
  }
  if (PyList_Check(held) || PyTuple_Check(held)) {
    Value::Array values;
    for (nb::handle value : object)
      values.push_back(fromPython(value));
    return values;
  }
  throw std::invalid_argument("unsupported controller export metadata value");
}

inline nb::object toPython(const Value &value) {
  return std::visit(
      [](const auto &part) -> nb::object {
        using T = std::decay_t<decltype(part)>;
        if constexpr (std::is_same_v<T, std::monostate>) {
          return nb::none();
        } else if constexpr (std::is_same_v<T, Value::Array>) {
          nb::object values = nb::steal(PyList_New(part.size()));
          if (!values.is_valid())
            throw nb::python_error();
          for (size_t i = 0; i < part.size(); ++i) {
            auto converted = toPython(part[i]);
            if (PyList_SetItem(values.ptr(), static_cast<Py_ssize_t>(i),
                               converted.release().ptr()) != 0)
              throw nb::python_error();
          }
          return values;
        } else if constexpr (std::is_same_v<T, Value::Object>) {
          nb::dict fields;
          for (const auto &[name, item] : part)
            fields[nb::str(name.data(), name.size())] = toPython(item);
          return fields;
        } else {
          return nb::cast(part);
        }
      },
      value.data);
}

} // namespace controller_export_objects
