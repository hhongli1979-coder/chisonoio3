#!/usr/bin/env python3
"""
tests/st/inferrt/test_e2e_basic_add.py

Test basic element-wise addition: StableHLO -> Linalg -> Execution
"""
import pytest
import tempfile

from mopt.passmanager import PassManager
from mopt import ir


class TestBasicE2EAdd:
    """End-to-end test for basic addition operation"""

    @pytest.fixture
    def stablehlo_add_mlir(self):
        """StableHLO MLIR for element-wise addition (static shape)"""
        return """
module {
  func.func @add_kernel(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}
"""

    def test_stablehlo_to_linalg_conversion(self, stablehlo_add_mlir):
        """Step 1: Convert StableHLO to Linalg"""
        ctx = ir.Context()
        module = ir.Module.parse(stablehlo_add_mlir, ctx)

        with module.context:
            pm = PassManager.parse("builtin.module(convert-stablehlo-to-linalg)")
            pm.run(module.operation)

        linalg_mlir = str(module)

        assert 'linalg.generic' in linalg_mlir or 'linalg.map' in linalg_mlir
        assert 'arith.addf' in linalg_mlir
        print("[OK] StableHLO -> Linalg conversion successful")

        return linalg_mlir

    def test_annotate_linalg_for_hacc(self, stablehlo_add_mlir):
        """Step 2: Add hacc annotations"""
        ctx = ir.Context()
        module = ir.Module.parse(stablehlo_add_mlir, ctx)

        with module.context:
            pm = PassManager.parse(
                "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
            )
            pm.run(module.operation)

        annotated_mlir = str(module)

        assert 'hacc.entry' in annotated_mlir
        assert 'hacc.function_kind' in annotated_mlir
        print("[OK] hacc annotation successful")

        with tempfile.NamedTemporaryFile(mode='w', suffix='.mlir', delete=False) as f:
            f.write(annotated_mlir)
            print(f"  Annotated MLIR saved to: {f.name}")

        return annotated_mlir


def test_standalone_execution():
    """Standalone test that can be run directly"""
    print("\n" + "="*60)
    print("E2E Test: StableHLO -> Linalg -> BiSheng IR")
    print("="*60 + "\n")

    stablehlo_mlir = """
module {
  func.func @add_kernel(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>) -> tensor<4x8xf32> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4x8xf32>
    return %0 : tensor<4x8xf32>
  }
}
"""

    print("Step 1: Parsing StableHLO MLIR...")
    ctx = ir.Context()
    module = ir.Module.parse(stablehlo_mlir, ctx)
    print("[OK] StableHLO MLIR parsed\n")

    print("Step 2: Running conversion passes...")
    with module.context:
        pm = PassManager.parse(
            "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
        )
        pm.run(module.operation)
    print("[OK] Passes completed\n")

    linalg_mlir = str(module)

    print("Step 3: Verifying output...")
    checks = [
        ('linalg.generic' in linalg_mlir or 'linalg.map' in linalg_mlir, "Linalg ops generated"),
        ('hacc.entry' in linalg_mlir, "hacc.entry attribute present"),
        ('hacc.function_kind' in linalg_mlir, "hacc.function_kind attribute present"),
        ('arith.addf' in linalg_mlir, "Arithmetic operation present"),
    ]

    for check, description in checks:
        status = "[OK]" if check else "[FAIL]"
        print(f"  {status} {description}")
        assert check, f"Failed: {description}"

    print("\n" + "="*60)
    print("All checks passed!")
    print("="*60 + "\n")

    output_file = "/tmp/linalg_annotated.mlir"
    with open(output_file, 'w') as f:
        f.write(linalg_mlir)
    print(f"Output MLIR saved to: {output_file}\n")

    print("Sample output (first 30 lines):")
    print("-" * 60)
    for i, line in enumerate(linalg_mlir.split('\n')[:30], 1):
        print(f"{i:3}: {line}")
    print("-" * 60)


if __name__ == "__main__":
    test_standalone_execution()
