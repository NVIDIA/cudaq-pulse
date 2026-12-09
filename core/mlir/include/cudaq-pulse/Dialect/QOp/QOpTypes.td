// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_QOP_TYPES
#define CUDAQ_PULSE_DIALECT_QOP_TYPES

include "cudaq-pulse/Dialect/QOp/QOpDialect.td"
include "mlir/IR/AttrTypeBase.td"

class QOpType<string name, string typeMnemonic, list<Trait> traits = [],
              string baseCppClass = "mlir::Type">
    : TypeDef<QOpDialect, name, traits, baseCppClass> {
  let mnemonic = typeMnemonic;
}

def QOP_ScalarType : QOpType<"Scalar", "scalar"> {
  let summary = "Scalar coefficient (constant or time/parameter-dependent)";
  let description = [{
    The coefficient of a product: a constant complex number
    (`qop.const_scalar`) or a function of time, a drive's envelope
    (`qop.callback_scalar`).
  }];
  let genStorageClass = 0;
}

def QOP_HandlerType : QOpType<"Handler", "handler"> {
  let summary = "Leaf operator acting on specific degrees of freedom";
  let description = [{
    An operator on one mode or a few: a spin operator of a qubit
    (`qop.spin`), a dense matrix on modes of any number of levels
    (`qop.matrix_leaf`), or a bosonic or fermionic operator.
  }];
  let genStorageClass = 0;
}

def QOP_ProductType : QOpType<"Product", "product"> {
  let summary = "Tensor product of handlers with a scalar coefficient";
  let description = [{
    A coefficient times the tensor product of handlers, from
    `qop.make_product`: one term of an operator.
  }];
  let genStorageClass = 0;
}

def QOP_OpType : QOpType<"Op", "op"> {
  let summary = "Sum of products -- the general quantum operator";
  let description = [{
    A sum of products, from `qop.make_sum`: a Hamiltonian, a collapse
    operator or an observable.
  }];
  let genStorageClass = 0;
}

def QOP_SuperOpType : QOpType<"SuperOp", "super_op"> {
  let summary = "Super-operator for density matrix evolution";
  let description = [{
    A map of density matrices, such as the Lindblad generator
    `qop.lindblad` builds, which `qop.evolve` evolves the state under.
  }];
  let genStorageClass = 0;
}

#endif // CUDAQ_PULSE_DIALECT_QOP_TYPES
