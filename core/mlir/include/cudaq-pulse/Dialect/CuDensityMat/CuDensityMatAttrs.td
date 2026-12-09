// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_CUDENSITYMAT_ATTRS
#define CUDAQ_PULSE_DIALECT_CUDENSITYMAT_ATTRS

include "cudaq-pulse/Dialect/CuDensityMat/CuDensityMatDialect.td"
include "mlir/IR/EnumAttr.td"

def CUDM_StatePurity : I32EnumAttr<"StatePurity",
    "Quantum state purity",
    [
      I32EnumAttrCase<"Pure", 0, "pure">,
      I32EnumAttrCase<"Mixed", 1, "mixed">
    ]> {
  let cppNamespace = "::cudm";
  let genSpecializedAttr = 0;
}
def CUDM_StatePurityAttr : EnumAttr<CuDensityMatDialect, CUDM_StatePurity, "purity"> {
  let description = [{
    The `purity` of `cudm.create_state`, `#cudm<purity pure>` for a state
    vector or `#cudm<purity mixed>` for a density matrix. `qop-to-cudm`
    makes mixed states for a program with dissipation, pure ones otherwise.
  }];
}

def CUDM_ComputeType : I32EnumAttr<"ComputeType",
    "Floating-point compute precision; the runtime computes in complex128 only",
    [
      I32EnumAttrCase<"F64", 16, "f64">
    ]> {
  let cppNamespace = "::cudm";
  let genSpecializedAttr = 0;
}
def CUDM_ComputeTypeAttr : EnumAttr<CuDensityMatDialect, CUDM_ComputeType, "compute_type"> {
  let description = [{
    `#cudm<compute_type f64>`: complex numbers of two f64 parts, the one
    precision the runtime computes in.
  }];
}

def CUDM_Sparsity : I32EnumAttr<"Sparsity",
    "Elementary operator sparsity pattern",
    [
      I32EnumAttrCase<"None", 0, "none">,
      I32EnumAttrCase<"Multidiagonal", 1, "multidiagonal">
    ]> {
  let cppNamespace = "::cudm";
  let genSpecializedAttr = 0;
}
def CUDM_SparsityAttr : EnumAttr<CuDensityMatDialect, CUDM_Sparsity, "sparsity"> {
  let description = [{
    The `sparsity` of `cudm.create_elementary_op`: `#cudm<sparsity none>`
    for a dense matrix, `#cudm<sparsity multidiagonal>` for an operator on
    one mode stored by the diagonals its `diagonal_offsets` name.
  }];
}

def CUDM_IntegratorKind : I32EnumAttr<"IntegratorKind",
    "Time-integration strategy",
    [
      I32EnumAttrCase<"RungeKutta1", 2, "rk1">,
      I32EnumAttrCase<"RungeKutta2", 3, "rk2">,
      I32EnumAttrCase<"RungeKutta4", 4, "rk4">,
      I32EnumAttrCase<"Magnus", 5, "magnus">,
      I32EnumAttrCase<"CrankNicolson", 6, "crank_nicolson">
    ]> {
  let cppNamespace = "::cudm";
  let genSpecializedAttr = 0;
}
def CUDM_IntegratorKindAttr : EnumAttr<CuDensityMatDialect, CUDM_IntegratorKind, "integrator"> {
  let description = [{
    `#cudm<integrator rk4>` and the others: Runge-Kutta of order 1, 2 or 4,
    Magnus or Crank-Nicolson, each in the `step_count` equal steps of
    `cudm.evolve`. `qop-to-cudm` takes it from the module's
    `qop.integrator`.
  }];
}

#endif // CUDAQ_PULSE_DIALECT_CUDENSITYMAT_ATTRS
