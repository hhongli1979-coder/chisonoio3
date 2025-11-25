#!/usr/bin/env python3
"""
tests/st/inferrt/ops/test_op_linalg_call_e2e.py

Test linalg_call operator via torch.compile integration.
"""
import pytest
import torch
from mopt.passmanager import PassManager
from mopt import ir
from tests.mark_utils import arg_mark


def generate_linalg_mlir_for_add():
    """Generate Linalg MLIR with hacc annotations for add operation"""
    stablehlo = """
module {
  func.func @add_kernel(%arg0: tensor<?x?xf16>, %arg1: tensor<?x?xf16>) -> tensor<?x?xf16> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<?x?xf16>
    return %0 : tensor<?x?xf16>
  }
}
"""

    ctx = ir.Context()
    module = ir.Module.parse(stablehlo, ctx)

    with module.context:
        pm = PassManager.parse(
            "builtin.module(convert-stablehlo-to-linalg,annotate-linalg-for-hacc)"
        )
        pm.run(module.operation)

    return str(module)


def test_mlir_generation():
    """Test MLIR generation for OpLinalgCall"""

    print("\n" + "="*60)
    print("OpLinalgCall MLIR Generation Test")
    print("="*60 + "\n")

    print("Step 1: Generating Linalg MLIR with hacc annotations...")
    mlir_text = generate_linalg_mlir_for_add()
    print(f"[OK] Generated MLIR ({len(mlir_text)} bytes)\n")

    print("Step 2: Verifying MLIR content...")
    checks = [
        ('hacc.entry' in mlir_text, "hacc.entry attribute present"),
        ('hacc.function_kind' in mlir_text, "hacc.function_kind attribute present"),
        ('linalg.' in mlir_text, "Linalg operations present"),
        ('tensor<?x?xf16>' in mlir_text, "Correct tensor shape"),
    ]

    for check, description in checks:
        status = "[OK]" if check else "[FAIL]"
        print(f"  {status} {description}")
        assert check, f"Failed: {description}"

    print("\n" + "="*60)
    print("OpLinalgCall MLIR generation test passed!")
    print("="*60 + "\n")

    print("Generated MLIR (first 30 lines):")
    print("-" * 60)
    for i, line in enumerate(mlir_text.split('\n')[:30], 1):
        print(f"{i:3}: {line}")
    print("-" * 60)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("shape", [
    (16, 32),      # Original shape
    (1, 1),        # Minimal shape
    (8, 8),        # Small square
    (16, 16),      # Medium square
    (32, 32),      # Large square
    (64, 64),      # Extra large square
    (128, 128),    # Very large square
    (1, 32),       # Single row
    (32, 1),       # Single column
    (1, 128),      # Long row vector
    (128, 1),      # Long column vector
    (64, 16),      # Wide rectangle
    (16, 64),      # Tall rectangle
    (128, 32),     # 4:1 aspect ratio
    (32, 128),     # 1:4 aspect ratio
    (256, 16),     # Very wide
    (16, 256),     # Very tall
    (512, 8),      # Extremely wide
    (8, 512),      # Extremely tall
    (2048, 4),     # Ultra wide
    (4, 2048),     # Ultra tall
])
def test_linalg_call_correctness(shape):
    """
    Feature: Test linalg_call via torch.compile
    Description: Use mrt_linalg namespace to invoke linalg_call through torch.compile
    Expectation: Output matches expected computation results
    """
    import torch_npu  # noqa: F401
    from mrt.torch import backend, register_linalg_op

    if not torch.npu.is_available():
        pytest.skip("Ascend NPU not available")

    # 1. Generate and register MLIR
    mlir_text = generate_linalg_mlir_for_add()
    register_linalg_op("linalg_add", mlir_text)

    # 2. Define custom op in mrt_linalg namespace
    @torch.library.custom_op("mrt_linalg::linalg_add", mutates_args=())
    def linalg_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Placeholder for linalg_call")

    @torch.library.register_fake("mrt_linalg::linalg_add")
    def _(x, y):
        return x

    # 3. Compile with mrt backend
    def add_fn(x, y):
        return torch.ops.mrt_linalg.linalg_add(x, y)

    add_compiled = torch.compile(add_fn, backend=backend)

    # 4. Test with parametrized shape
    x = torch.randn(*shape, dtype=torch.float16).npu()
    y = torch.randn(*shape, dtype=torch.float16).npu()

    result = add_compiled(x, y)
    expected = x + y

    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-3), \
        f"Shape {shape}: max_diff={torch.max(torch.abs(result - expected)).item()}"
    print(f"Shape {shape}: linalg_call via torch.compile passed.")


if __name__ == "__main__":
    test_mlir_generation()
    # Run with a single representative shape when running directly
    print("\nRunning linalg_call correctness test with shape (16, 32)...")
    test_linalg_call_correctness((16, 32))
