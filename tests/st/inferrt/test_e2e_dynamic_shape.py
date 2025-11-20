#!/usr/bin/env python3
"""
tests/st/inferrt/test_e2e_dynamic_shape.py

Test dynamic shape support: StableHLO -> Linalg -> Execution
"""
import pytest

from mopt.passmanager import PassManager
from mopt import ir


def test_dynamic_shape_add():
    """Test element-wise addition with dynamic shapes"""

    stablehlo_mlir = """
module {
  func.func @add_dynamic(%arg0: tensor<?x?xf16>, %arg1: tensor<?x?xf16>) -> tensor<?x?xf16> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<?x?xf16>
    return %0 : tensor<?x?xf16>
  }
}
"""

    print("\n" + "="*60)
    print("Dynamic Shape Test: ?x?xf16")
    print("="*60 + "\n")

    ctx = ir.Context()
    module = ir.Module.parse(stablehlo_mlir, ctx)

    with module.context:
        pm = PassManager.parse(
            "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
        )
        pm.run(module.operation)

    linalg_mlir = str(module)

    assert '?' in linalg_mlir or 'tensor<?x?x' in linalg_mlir
    print("[OK] Dynamic dimensions preserved")

    assert 'hacc.entry' in linalg_mlir
    assert 'hacc.function_kind' in linalg_mlir
    print("[OK] hacc annotations present")

    with open("/tmp/linalg_dynamic.mlir", 'w') as f:
        f.write(linalg_mlir)
    print(f"[OK] Output saved to: /tmp/linalg_dynamic.mlir\n")

    print("Sample output (first 30 lines):")
    print("-" * 60)
    for i, line in enumerate(linalg_mlir.split('\n')[:30], 1):
        print(f"{i:3}: {line}")
    print("-" * 60)


if __name__ == "__main__":
    test_dynamic_shape_add()
