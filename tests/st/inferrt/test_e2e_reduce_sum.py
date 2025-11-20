#!/usr/bin/env python3
"""
tests/st/inferrt/test_e2e_reduce_sum.py

Test Reduce operations: StableHLO reduce -> Linalg reduce -> Execution
"""
import pytest

from mopt.passmanager import PassManager
from mopt import ir


class TestReduceOperations:
    """End-to-end tests for Reduce operations"""

    @pytest.fixture
    def stablehlo_reduce_sum_mlir(self):
        """StableHLO MLIR: Reduce Sum (along last axis)"""
        return """
module {
  func.func @reduce_sum(%arg0: tensor<4x8xf32>) -> tensor<4xf32> {
    %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
      %2 = stablehlo.add %arg1, %arg2 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
    }
    return %1 : tensor<4xf32>
  }
}
"""

    @pytest.fixture
    def stablehlo_reduce_max_mlir(self):
        """StableHLO MLIR: Reduce Max (along first axis)"""
        return """
module {
  func.func @reduce_max(%arg0: tensor<8x16xf32>) -> tensor<16xf32> {
    %0 = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [0] : (tensor<8x16xf32>, tensor<f32>) -> tensor<16xf32>
     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
      %2 = stablehlo.maximum %arg1, %arg2 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
    }
    return %1 : tensor<16xf32>
  }
}
"""

    def test_reduce_sum_conversion(self, stablehlo_reduce_sum_mlir):
        """Test Reduce Sum conversion to Linalg"""
        ctx = ir.Context()
        module = ir.Module.parse(stablehlo_reduce_sum_mlir, ctx)

        with module.context:
            pm = PassManager.parse(
                "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
            )
            pm.run(module.operation)

        linalg_mlir = str(module)

        assert 'linalg.reduce' in linalg_mlir or 'linalg.generic' in linalg_mlir
        assert 'hacc.entry' in linalg_mlir
        assert 'hacc.function_kind' in linalg_mlir
        print("[OK] Reduce Sum conversion successful")

        with open("/tmp/linalg_reduce_sum.mlir", 'w') as f:
            f.write(linalg_mlir)
        print(f"[OK] Output saved to: /tmp/linalg_reduce_sum.mlir")

        return linalg_mlir

    def test_reduce_max_conversion(self, stablehlo_reduce_max_mlir):
        """Test Reduce Max conversion to Linalg"""
        ctx = ir.Context()
        module = ir.Module.parse(stablehlo_reduce_max_mlir, ctx)

        with module.context:
            pm = PassManager.parse(
                "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
            )
            pm.run(module.operation)

        linalg_mlir = str(module)

        assert 'linalg.reduce' in linalg_mlir or 'linalg.generic' in linalg_mlir
        assert 'hacc.entry' in linalg_mlir
        print("[OK] Reduce Max conversion successful")

        return linalg_mlir

    def test_multi_dim_reduce(self):
        """Test multi-dimensional Reduce (along multiple axes)"""
        stablehlo_mlir = """
module {
  func.func @reduce_multi_dim(%arg0: tensor<4x8x16xf32>) -> tensor<4xf32> {
    %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [1, 2] : (tensor<4x8x16xf32>, tensor<f32>) -> tensor<4xf32>
     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
      %2 = stablehlo.add %arg1, %arg2 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
    }
    return %1 : tensor<4xf32>
  }
}
"""

        ctx = ir.Context()
        module = ir.Module.parse(stablehlo_mlir, ctx)

        with module.context:
            pm = PassManager.parse(
                "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
            )
            pm.run(module.operation)

        linalg_mlir = str(module)

        assert 'linalg.reduce' in linalg_mlir or 'linalg.generic' in linalg_mlir
        assert 'hacc.entry' in linalg_mlir
        print("[OK] Multi-dim Reduce conversion successful")

        with open("/tmp/linalg_reduce_multi_dim.mlir", 'w') as f:
            f.write(linalg_mlir)
        print(f"[OK] Output saved to: /tmp/linalg_reduce_multi_dim.mlir")


def test_standalone_reduce_sum():
    """Standalone Reduce Sum test"""
    print("\n" + "="*60)
    print("Reduce Sum E2E Test")
    print("="*60 + "\n")

    stablehlo_mlir = """
module {
  func.func @reduce_sum(%arg0: tensor<4x8xf32>) -> tensor<4xf32> {
    %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
      %2 = stablehlo.add %arg1, %arg2 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
    }
    return %1 : tensor<4xf32>
  }
}
"""

    print("Step 1: Parsing StableHLO Reduce MLIR...")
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
        ('linalg.reduce' in linalg_mlir or 'linalg.generic' in linalg_mlir, "Linalg reduce ops generated"),
        ('hacc.entry' in linalg_mlir, "hacc.entry attribute present"),
        ('hacc.function_kind' in linalg_mlir, "hacc.function_kind attribute present"),
        ('arith.addf' in linalg_mlir or 'arith.add' in linalg_mlir, "Add operation present"),
    ]

    for check, description in checks:
        status = "[OK]" if check else "[FAIL]"
        print(f"  {status} {description}")
        assert check, f"Failed: {description}"

    print("\n" + "="*60)
    print("Reduce Sum test passed!")
    print("="*60 + "\n")

    output_file = "/tmp/linalg_reduce_sum.mlir"
    with open(output_file, 'w') as f:
        f.write(linalg_mlir)
    print(f"Output MLIR saved to: {output_file}\n")

    print("Sample output (first 40 lines):")
    print("-" * 60)
    for i, line in enumerate(linalg_mlir.split('\n')[:40], 1):
        print(f"{i:3}: {line}")
    print("-" * 60)


def test_standalone_reduce_mean():
    """Standalone Reduce Mean test (via Sum + Divide)"""
    print("\n" + "="*60)
    print("Reduce Mean E2E Test (via Sum + Divide)")
    print("="*60 + "\n")

    stablehlo_mlir = """
module {
  func.func @reduce_mean(%arg0: tensor<4x8xf32>) -> tensor<4xf32> {
    %0 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %1 = stablehlo.reduce(%arg0 init: %0) across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
     reducer(%arg1: tensor<f32>, %arg2: tensor<f32>)  {
      %2 = stablehlo.add %arg1, %arg2 : tensor<f32>
      stablehlo.return %2 : tensor<f32>
    }
    %divisor = stablehlo.constant dense<8.000000e+00> : tensor<4xf32>
    %mean = stablehlo.divide %1, %divisor : tensor<4xf32>
    return %mean : tensor<4xf32>
  }
}
"""

    print("Step 1: Parsing StableHLO Reduce Mean MLIR...")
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
        ('linalg.' in linalg_mlir, "Linalg ops generated"),
        ('hacc.entry' in linalg_mlir, "hacc.entry attribute present"),
        ('hacc.function_kind' in linalg_mlir, "hacc.function_kind attribute present"),
        ('arith.divf' in linalg_mlir or 'arith.div' in linalg_mlir, "Divide operation present"),
    ]

    for check, description in checks:
        status = "[OK]" if check else "[FAIL]"
        print(f"  {status} {description}")
        assert check, f"Failed: {description}"

    print("\n" + "="*60)
    print("Reduce Mean test passed!")
    print("="*60 + "\n")

    output_file = "/tmp/linalg_reduce_mean.mlir"
    with open(output_file, 'w') as f:
        f.write(linalg_mlir)
    print(f"Output MLIR saved to: {output_file}\n")


if __name__ == "__main__":
    test_standalone_reduce_sum()
    print("\n" + "="*60 + "\n")
    test_standalone_reduce_mean()
