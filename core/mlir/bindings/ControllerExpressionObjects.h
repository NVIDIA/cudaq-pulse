// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

/// Expression `root` as the export gives it, without a call per term:
/// `leaf(index)` writes what is no term, `reference(n)` a use of named
/// term n, and `node(e, of, table)` term `e` over the written operands
/// `of`, the root with the `table` of the named terms when there are any.
LLVM_ATTRIBUTE_NOINLINE nb::object writeControllerExpression(
    const ControllerExpressions &walk, int32_t root,
    llvm::function_ref<nb::object(int32_t)> leaf,
    llvm::function_ref<nb::object(int)> reference,
    llvm::function_ref<nb::object(const ControllerExpressions::Expression &,
                                  nb::handle, nb::handle)>
        node) {
  using Expression = ControllerExpressions::Expression;
  const auto &expressions = walk.expressions;
  if (expressions[root].kind != Expression::Op)
    return leaf(root);
  llvm::SmallVector<int32_t, 8> named;
  walk.namedTerms(root, named);
  ControllerExpressions::Places names;
  for (size_t n = 0; n < named.size(); ++n)
    names[named[n]] = static_cast<int32_t>(n);
  auto list = [](size_t size) {
    PyObject *made = PyList_New(static_cast<Py_ssize_t>(size));
    if (!made)
      throw nb::python_error();
    return nb::steal(made);
  };
  auto set = [](nb::handle to, size_t at, nb::object value) {
    if (PyList_SetItem(to.ptr(), static_cast<Py_ssize_t>(at),
                       value.release().ptr()) != 0)
      throw nb::python_error();
  };
  // The terms being written, innermost last: each with its operands
  // written so far.
  struct Open {
    int32_t index;
    nb::object of;
    size_t next;
  };
  auto tree = [&](int32_t top, nb::handle table) -> nb::object {
    llvm::SmallVector<Open, 8> open;
    open.push_back({top, list(expressions[top].of.size()), 0});
    for (;;) {
      Open &last = open.back();
      const Expression &e = expressions[last.index];
      if (last.next < e.of.size()) {
        int32_t operand = e.of[last.next];
        if (expressions[operand].kind != Expression::Op)
          set(last.of, last.next++, leaf(operand));
        else if (auto found = names.find(operand); found != names.end())
          set(last.of, last.next++, reference(found->second));
        else
          open.push_back({operand, list(expressions[operand].of.size()), 0});
        continue;
      }
      nb::object out =
          node(e, last.of, open.size() == 1 ? table : nb::handle());
      open.pop_back();
      if (open.empty())
        return out;
      Open &over = open.back();
      set(over.of, over.next++, std::move(out));
    }
  };
  if (named.empty())
    return tree(root, nb::handle());
  nb::object table = list(named.size());
  for (size_t n = 0; n < named.size(); ++n)
    set(table, n, tree(named[n], nb::handle()));
  return tree(root, table);
}
