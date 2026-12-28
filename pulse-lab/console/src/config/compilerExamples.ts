import type { SourceLanguage, CompileTarget } from "../stores/compilerStore";

export interface CompilerExample {
  id: string;
  label: string;
  description: string;
  languages: Partial<Record<SourceLanguage, string>>;
}

export const COMPILE_TARGETS: Array<{
  id: CompileTarget;
  label: string;
  description: string;
  monacoLang: string;
}> = [
  { id: "quake", label: "Quake IR", description: "Gate-level MLIR (Quake dialect)", monacoLang: "plaintext" },
  { id: "qir", label: "QIR (LLVM IR)", description: "Quantum Intermediate Representation", monacoLang: "plaintext" },
  { id: "pulse", label: "Pulse IR", description: "Pulse-lowered MLIR (pulse dialect)", monacoLang: "plaintext" },
];

export const SOURCE_LANGUAGES: Array<{
  id: SourceLanguage;
  label: string;
  monacoLang: string;
}> = [
  { id: "cpp", label: "C++ (CUDA-Q)", monacoLang: "cpp" },
  { id: "python", label: "Python (CUDA-Q)", monacoLang: "python" },
  { id: "mlir", label: "Quake MLIR", monacoLang: "plaintext" },
];

export const COMPILER_EXAMPLES: CompilerExample[] = [
  {
    id: "bell_state",
    label: "Bell State",
    description: "H(q0), CNOT(q0,q1) -- two-qubit entanglement",
    languages: {
      cpp: `#include <cudaq.h>

struct bell_state {
  void operator()() __qpu__ {
    cudaq::qubit q0, q1;
    h(q0);
    cx(q0, q1);
    mz(q0, q1);
  }
};`,
      python: `import cudaq

@cudaq.kernel
def bell_state():
    q0 = cudaq.qubit()
    q1 = cudaq.qubit()
    h(q0)
    cx(q0, q1)
    mz(q0, q1)`,
      mlir: `module {
  func.func @bell_state_kernel() attributes {"cudaq-kernel"} {
    %q0 = quake.alloca !quake.ref
    %q1 = quake.alloca !quake.ref
    quake.h %q0 : (!quake.ref) -> ()
    quake.x [%q0] %q1 : (!quake.ref, !quake.ref) -> ()
    return
  }
}`,
    },
  },
  {
    id: "x_gate",
    label: "X Gate",
    description: "Single-qubit X gate (pi rotation)",
    languages: {
      cpp: `#include <cudaq.h>

struct x_gate {
  void operator()() __qpu__ {
    cudaq::qubit q;
    x(q);
    mz(q);
  }
};`,
      python: `import cudaq

@cudaq.kernel
def x_gate():
    q = cudaq.qubit()
    x(q)
    mz(q)`,
      mlir: `module {
  func.func @x_gate_kernel() attributes {"cudaq-kernel"} {
    %q0 = quake.alloca !quake.ref
    quake.x %q0 : (!quake.ref) -> ()
    return
  }
}`,
    },
  },
  {
    id: "ghz3",
    label: "GHZ-3",
    description: "3-qubit GHZ state with cascading entanglement",
    languages: {
      cpp: `#include <cudaq.h>

struct ghz3 {
  void operator()() __qpu__ {
    cudaq::qvector q(3);
    h(q[0]);
    cx(q[0], q[1]);
    cx(q[1], q[2]);
    mz(q);
  }
};`,
      python: `import cudaq

@cudaq.kernel
def ghz3():
    q = cudaq.qvector(3)
    h(q[0])
    cx(q[0], q[1])
    cx(q[1], q[2])
    mz(q)`,
      mlir: `module {
  func.func @ghz3_kernel() attributes {"cudaq-kernel"} {
    %q0 = quake.alloca !quake.ref
    %q1 = quake.alloca !quake.ref
    %q2 = quake.alloca !quake.ref
    quake.h %q0 : (!quake.ref) -> ()
    quake.x [%q0] %q1 : (!quake.ref, !quake.ref) -> ()
    quake.x [%q1] %q2 : (!quake.ref, !quake.ref) -> ()
    return
  }
}`,
    },
  },
  {
    id: "ramsey",
    label: "Ramsey",
    description: "SX - delay - SX - measure (T2* experiment)",
    languages: {
      cpp: `#include <cudaq.h>

struct ramsey {
  void operator()() __qpu__ {
    cudaq::qubit q;
    sx(q);
    sx(q);
    mz(q);
  }
};`,
      python: `import cudaq

@cudaq.kernel
def ramsey():
    q = cudaq.qubit()
    sx(q)
    sx(q)
    mz(q)`,
      mlir: `module {
  func.func @ramsey_kernel() attributes {"cudaq-kernel"} {
    %q0 = quake.alloca !quake.ref
    quake.sx %q0 : (!quake.ref) -> ()
    quake.sx %q0 : (!quake.ref) -> ()
    %result = quake.mz %q0 name "q0" : (!quake.ref) -> !quake.measure
    return
  }
}`,
    },
  },
  {
    id: "rabi",
    label: "Rabi Oscillation",
    description: "Parameterized X rotation for Rabi amplitude sweep",
    languages: {
      cpp: `#include <cudaq.h>

struct rabi {
  void operator()(double theta) __qpu__ {
    cudaq::qubit q;
    rx(theta, q);
    mz(q);
  }
};`,
      python: `import cudaq

@cudaq.kernel
def rabi(theta: float):
    q = cudaq.qubit()
    rx(theta, q)
    mz(q)`,
      mlir: `module {
  func.func @rabi_kernel(%theta : f64) attributes {"cudaq-kernel"} {
    %q0 = quake.alloca !quake.ref
    quake.rx (%theta) %q0 : (f64, !quake.ref) -> ()
    %result = quake.mz %q0 name "q0" : (!quake.ref) -> !quake.measure
    return
  }
}`,
    },
  },
];

export function getExample(id: string): CompilerExample | undefined {
  return COMPILER_EXAMPLES.find((e) => e.id === id);
}

export function getExampleSource(id: string, lang: SourceLanguage): string {
  const ex = getExample(id);
  if (!ex) return "";
  return ex.languages[lang] ?? ex.languages.mlir ?? "";
}
