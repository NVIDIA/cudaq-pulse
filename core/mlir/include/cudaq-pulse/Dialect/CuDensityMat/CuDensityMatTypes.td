// -*- tablegen -*-
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUDAQ_PULSE_DIALECT_CUDENSITYMAT_TYPES
#define CUDAQ_PULSE_DIALECT_CUDENSITYMAT_TYPES

include "cudaq-pulse/Dialect/CuDensityMat/CuDensityMatDialect.td"
include "mlir/IR/AttrTypeBase.td"

class CuDensityMatType<string name, string typeMnemonic,
                       list<Trait> traits = [],
                       string baseCppClass = "mlir::Type">
    : TypeDef<CuDensityMatDialect, name, traits, baseCppClass> {
  let mnemonic = typeMnemonic;
  let genStorageClass = 0;
}

def CUDM_HandleType : CuDensityMatType<"Handle", "handle"> {
  let summary = "cuDensityMat library context handle";
  let description = [{
    The library context, from `cudm.init_handle`: every other object is
    made on it, and `cudm.destroy_handle` releases it last.
  }];
}

def CUDM_WorkspaceType : CuDensityMatType<"Workspace", "workspace"> {
  let summary = "Workspace buffer descriptor";
  let description = [{
    The scratch memory of operator actions and evolution, from
    `cudm.create_workspace`.
  }];
}

def CUDM_StateType : CuDensityMatType<"State", "state"> {
  let summary = "Quantum state (pure or mixed, optionally batched)";
  let description = [{
    A state vector or density matrix over modes of given extents, from
    `cudm.create_state`; `cudm.evolve` writes one and returns it.
  }];
}

def CUDM_ElementaryOpType : CuDensityMatType<"ElementaryOp", "elementary_op"> {
  let summary = "Elementary tensor operator acting on specific modes";
  let description = [{
    A dense or multi-diagonal operator on one mode or a few, from
    `cudm.create_elementary_op`, that products in an operator term use.
  }];
}

def CUDM_MatrixOpType : CuDensityMatType<"MatrixOp", "matrix_op"> {
  let summary = "Full matrix operator acting on all modes";
  let description = [{
    An operator on every mode at once. Reserved: no op makes one yet.
  }];
}

def CUDM_OpTermType : CuDensityMatType<"OpTerm", "op_term"> {
  let summary = "Operator term: sum of products of elementary/matrix operators";
  let description = [{
    A sum of weighted products of elementary operators, each on the ket or
    bra side of its modes, from `cudm.create_op_term` and
    `cudm.append_elementary_product`.
  }];
}

def CUDM_OperatorType : CuDensityMatType<"Operator", "operator"> {
  let summary = "Composite operator / super-operator";
  let description = [{
    The super-operator a state evolves under: weighted operator terms, from
    `cudm.create_operator` and `cudm.operator_append_term`.
  }];
}

def CUDM_OpActionType : CuDensityMatType<"OpAction", "op_action"> {
  let summary = "Aggregate operator action for coupled ODE systems";
  let description = [{
    Reserved: no op makes one yet.
  }];
}

def CUDM_ExpectationType : CuDensityMatType<"Expectation", "expectation"> {
  let summary = "Expectation value computation handle";
  let description = [{
    The object `cudm.create_expectation` makes for
    `cudm.expectation_compute`. The execution lowering does not use it yet.
  }];
}

def CUDM_SpectrumType : CuDensityMatType<"Spectrum", "spectrum"> {
  let summary = "Operator eigenspectrum computation handle";
  let description = [{
    Reserved: no op makes one yet.
  }];
}

def CUDM_DecoherenceModelType
    : CuDensityMatType<"DecoherenceModel", "decoherence_model"> {
  let summary = "T1/T2 decoherence parameters per qubit mode";
  let description = [{
    What the reserved `cudm.apply_decoherence` takes. The execution
    lowering puts decoherence in the Lindblad operator instead.
  }];
}

def CUDM_TrajectoryResultType
    : CuDensityMatType<"TrajectoryResult", "trajectory_result"> {
  let summary = "Ensemble results from the SSE quantum trajectory solver";
  let description = [{
    What the reserved `cudm.sse_evolve` gives.
  }];
}

#endif // CUDAQ_PULSE_DIALECT_CUDENSITYMAT_TYPES
