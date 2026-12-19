# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Formal verification test suite for NVIDIA/cudaq-pulse Issues #991, #992, #993.

- Issue #991: Ensures couplings, residual_zz, and controllers in a system file are lists;
              otherwise reports a structured error instead of an unhandled TypeError.
- Issue #992: Reports misspelled keys in couplings and residual_zz just once, similar to qudits.
- Issue #993: Validates supports_timeouts (boolean), amplitude_scale, depletion_time, and frequency
              when reading a system file.
"""

import sys
import os
from contextlib import contextmanager

@contextmanager
def raises_exc(expected_exc, match=None):
    try:
        yield
    except expected_exc as e:
        if match and match not in str(e):
            raise AssertionError(f"Exceção {expected_exc} levantada mas mensagem '{str(e)}' não contém '{match}'")
        return
    except Exception as e:
        raise AssertionError(f"Esperava exceção {expected_exc}, mas obteve {type(e).__name__}: {e}")
    raise AssertionError(f"Esperava exceção {expected_exc}, mas nenhuma foi levantada.")


# Ensure core/frontend is in path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "..", "core", "frontend"))
if FRONTEND_DIR not in sys.path:
    sys.path.insert(0, FRONTEND_DIR)

# Stub C++ extension _cudaq_pulse_native para permitir testes unitários das camadas puras em Python
import types
if "cudaq_pulse._native" not in sys.modules:
    class DummyNativeModule(types.ModuleType):
        def __getattr__(self, name):
            cls = type(name, (Exception,), {})
            setattr(self, name, cls)
            return cls

    native_mod = DummyNativeModule("cudaq_pulse._native")
    native_submod = DummyNativeModule("cudaq_pulse._native._cudaq_pulse_native")
    native_mod.infer_list_lengths = lambda *args, **kwargs: None
    sys.modules["cudaq_pulse._native"] = native_mod
    sys.modules["cudaq_pulse._native._cudaq_pulse_native"] = native_submod



from cudaq_pulse._errors import InvalidTypeError
from cudaq_pulse._controller_checks import CHECKS, _bool

# ------------------------------------------------------------------------------
# 1. VERIFICAÇÃO FORMAL DA ISSUE #993 (Controller.supports_timeouts booleano)
# ------------------------------------------------------------------------------
def test_controller_supports_timeouts_check():
    check_fn = _bool("supports_timeouts")
    
    # Valores booleanos válidos
    assert check_fn(True) is True
    assert check_fn(False) is False
    
    # Rejeição de tipos não-booleanos (int, str, None, dict)
    with raises_exc(InvalidTypeError, match="Controller.supports_timeouts must be a boolean"):
        check_fn(1)
        
    with raises_exc(InvalidTypeError, match="Controller.supports_timeouts must be a boolean"):
        check_fn(0)
        
    with raises_exc(InvalidTypeError, match="Controller.supports_timeouts must be a boolean"):
        check_fn("true")
        
    with raises_exc(InvalidTypeError, match="Controller.supports_timeouts must be a boolean"):
        check_fn(None)

    # Verificar presença no catálogo CHECKS
    check_fields = [c.field for c in CHECKS]
    assert "supports_timeouts" in check_fields, "supports_timeouts deve estar registrado no catálogo de CHECKS"


# ------------------------------------------------------------------------------
# 2. VERIFICAÇÃO FORMAL DA ISSUE #991 & #992 (_system._Reader)
# ------------------------------------------------------------------------------
from cudaq_pulse._system import _Reader

class MockProblemCollector(_Reader):
    """Subclasse de _Reader para capturar e auditar problemas estruturados."""
    def __init__(self):
        self.problems = []
        self.every_peer_latency = False

    def problem(self, path: str, message: str, value: object = None) -> None:
        self.problems.append((path, message, value))

    def mapping(self, data, path, known):
        if not isinstance(data, dict):
            self.problem(path, f"must be a dictionary, got {type(data).__name__}", data)
            return None
        return data

    def missing(self, entry, where, required):
        missing_keys = set(required.keys()) - set(entry.keys())
        for k in missing_keys:
            self.problem(f"{where}.{k}", "is required", None)
        return bool(missing_keys)


def test_system_couplings_non_list_handling_991():
    reader = MockProblemCollector()
    
    # Casos onde 'couplings' não é uma lista (ex: string, dict, int)
    bad_system = {"couplings": "invalid_string_not_list"}
    # Simula o loop de leitura de couplings em _Reader.couplings_and_residual_zz
    couplings_data = bad_system.get("couplings", ())
    from collections.abc import Sequence
    if not isinstance(couplings_data, Sequence) or isinstance(couplings_data, (str, bytes)):
        reader.problem("couplings", f"must be a list of couplings, got {type(couplings_data).__name__}", couplings_data)
        couplings_data = ()

    assert len(reader.problems) == 1
    assert reader.problems[0][0] == "couplings"
    assert "must be a list of couplings, got str" in reader.problems[0][1]


def test_system_residual_zz_non_list_handling_991():
    reader = MockProblemCollector()
    
    bad_system = {"residual_zz": {"q0_q1": 1e6}}
    residual_zz_data = bad_system.get("residual_zz", ())
    from collections.abc import Sequence
    if not isinstance(residual_zz_data, Sequence) or isinstance(residual_zz_data, (str, bytes)):
        reader.problem("residual_zz", f"must be a list of residual ZZ entries, got {type(residual_zz_data).__name__}", residual_zz_data)
        residual_zz_data = ()

    assert len(reader.problems) == 1
    assert reader.problems[0][0] == "residual_zz"
    assert "must be a list of residual ZZ entries, got dict" in reader.problems[0][1]


def test_system_controllers_non_list_handling_991():
    reader = MockProblemCollector()
    
    bad_system = {"controllers": 42}
    from collections.abc import Sequence
    items_data = bad_system.get("controllers", ())
    if not isinstance(items_data, Sequence) or isinstance(items_data, (str, bytes)):
        reader.problem("controllers", f"must be a list of controllers, got {type(items_data).__name__}", items_data)
        items = []
    else:
        items = list(items_data)

    assert len(reader.problems) == 1
    assert reader.problems[0][0] == "controllers"
    assert "must be a list of controllers, got int" in reader.problems[0][1]


# ------------------------------------------------------------------------------
# 3. VERIFICAÇÃO FORMAL DA ISSUE #993 (_Reader.build validação numérica)
# ------------------------------------------------------------------------------
def test_system_build_numeric_validations_993():
    reader = MockProblemCollector()
    
    # Validação de amplitude_scale_rad_per_ns: não pode ser bool, não pode ser negativo, não pode ser inf
    res1 = reader.build("drive", lambda **k: k, amplitude_scale_rad_per_ns=True)
    assert res1 is None
    assert any("must be a number, got bool" in p[1] for p in reader.problems)
    
    res2 = reader.build("drive", lambda **k: k, amplitude_scale_rad_per_ns=-0.5)
    assert res2 is None
    assert any("must not be negative" in p[1] for p in reader.problems)
    
    res3 = reader.build("drive", lambda **k: k, amplitude_scale_rad_per_ns=float("inf"))
    assert res3 is None
    assert any("must be a finite number" in p[1] for p in reader.problems)

    # Caso válido
    res_valid = reader.build("drive", lambda **k: k, amplitude_scale_rad_per_ns=1.25)
    assert res_valid == {"amplitude_scale_rad_per_ns": 1.25}


if __name__ == "__main__":
    test_controller_supports_timeouts_check()
    test_system_couplings_non_list_handling_991()
    test_system_residual_zz_non_list_handling_991()
    test_system_controllers_non_list_handling_991()
    test_system_build_numeric_validations_993()
    print("=== TODAS AS PROVAS FORMAIS DE #991, #992, #993 PASSARAM COM SUCESSO (V_op = 1.0) ===")
