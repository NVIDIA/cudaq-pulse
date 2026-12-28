// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "CalibrationDefinitions.h"
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
namespace cudaq_pulse {
namespace {

nb::tuple
definitionSignatureObject(const LoadedDefinitionSignature &signature) {
  nb::list values, qudits, coupling, returned;
  for (const auto &[name, type, length] : signature.values)
    values.append(nb::make_tuple(name, type, length));
  for (const auto &[drive, readout] : signature.qudits)
    qudits.append(nb::make_tuple(drive, readout));
  for (const auto &line : signature.coupling) {
    nb::list quditsOnLine;
    for (int64_t qudit : line)
      quditsOnLine.append(qudit);
    coupling.append(quditsOnLine);
  }
  for (int64_t result : signature.returned)
    returned.append(result);
  return nb::make_tuple(values, qudits, coupling, signature.readouts, returned);
}

} // namespace

void registerCalibrationDefinitions(nb::module_ &m) {
  m.def(
      "check_definitions",
      [](const DefinitionTexts &given, double clockGHz) {
        nb::gil_scoped_release release;
        return definitions::check(given, clockGHz);
      },
      nb::arg("definitions"), nb::arg("clock_ghz"),
      "Per definition of a system file's calibrations, by name, why the "
      "callee step does not take it, or an empty string");
  m.def(
      "definition_of_kernel",
      [](const std::string &text, const std::string &name,
         const std::vector<int64_t> &returned, const std::string &timed,
         const std::vector<int64_t> &lengths,
         const std::map<std::string, int64_t> &defaults) {
        nb::gil_scoped_release release;
        return definitions::ofKernel(text, name, returned, timed, lengths,
                                     defaults);
      },
      nb::arg("module"), nb::arg("name"), nb::arg("returned"),
      nb::arg("timed") = "", nb::arg("lengths") = std::vector<int64_t>(),
      nb::arg("defaults") = std::map<std::string, int64_t>(),
      "The text of the definition `name` a kernel's module with runtime "
      "qudits makes, returning the measurements of the readouts numbered "
      "`returned`; with `timed`, the kernel's module at its lengths, the "
      "arguments numbered `lengths` are i64 lengths, timed as there");
  m.def(
      "definition_signature",
      [](const std::string &name, const std::string &text,
         const std::vector<std::pair<bool, bool>> &lines) {
        return definitionSignatureObject(
            definitions::signature(name, text, lines));
      },
      nb::arg("name"), nb::arg("text"), nb::arg("lines"),
      "What a kernel's call of the definition `name` passes and takes: its "
      "values (name, type, whether it sets a length), per qudit whether it "
      "passes its drive and its readout line, its coupling lines, its "
      "readouts and the readout of each measurement it returns");
  m.def(
      "resolve_definitions",
      [](nb::bytes module, const DefinitionTexts &given,
         const std::string &entry,
         const std::vector<std::pair<bool, bool>> &lines) {
        std::string text(module.c_str(), module.size());
        std::string out;
        {
          nb::gil_scoped_release release;
          out = definitions::resolve(text, given, entry, lines);
        }
        return nb::bytes(out.data(), out.size());
      },
      nb::arg("module"), nb::arg("definitions"), nb::arg("entry") = "",
      nb::arg("lines") = std::vector<std::pair<bool, bool>>(),
      "The module with the callee of each definition it calls by name and "
      "does not hold; empty for a module that calls none");
}

} // namespace cudaq_pulse
