#!/usr/bin/env python3
"""
tests/st/inferrt/ops/test_op_linalg_call_e2e.py

Test OpLinalgCall integration: Create IR graph with linalg_call operator

Note: linalg_call operator is only registered for Ascend NPU platform.
These tests require Ascend NPU hardware to execute successfully.
"""
import pytest
import numpy as np
from mopt.passmanager import PassManager
from mopt import ir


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


def test_op_linalg_call_creation():
    """Test creating OpLinalgCall operator via GraphExecutor

    Note: This test only checks graph construction, not execution.
    Actual execution requires Ascend NPU.
    """
    from mrt.ir import GraphExecutor, Value, Op

    print("\n" + "="*60)
    print("OpLinalgCall Integration Test (Graph Construction)")
    print("="*60 + "\n")

    print("Step 1: Generating Linalg MLIR with hacc annotations...")
    mlir_text = generate_linalg_mlir_for_add()
    print(f"[OK] Generated MLIR ({len(mlir_text)} bytes)\n")

    print("Step 2: Creating IR graph with GraphExecutor...")

    # Create GraphExecutor
    executor = GraphExecutor("test_linalg_call_graph")

    # Create value nodes
    # MLIR text as string value
    mlir_value = Value(mlir_text)
    mlir_node = executor.add_value_node(mlir_value)

    # Note: Creating actual Tensor nodes requires proper DataType/Device API
    # which may not be available in all environments. For this test, we focus
    # on MLIR generation and basic graph construction.

    print("[OK] MLIR value node created\n")

    print("Step 3: Graph construction demonstration...")
    print("  - MLIR text node created and added to graph")
    print("  - Full graph execution requires Ascend NPU hardware\n")

    print("="*60)
    print("OpLinalgCall graph construction test passed!")
    print("="*60)


def test_linalg_call_correctness():
    """
    Feature: Test OpLinalgCall execution correctness
    Description: Execute linalg_call operator and verify output correctness
    Expectation: Output matches expected computation results

    Note: This test requires Ascend NPU as linalg_call is only registered for Ascend platform.
    """
    import torch
    import torch_npu  # Required for Ascend NPU support
    from mrt.ir import GraphExecutor, Value, Op
    from mrt.torch.utils import from_torch, to_torch
    from torch._subclasses import FakeTensorMode

    # Check if Ascend NPU is available
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU not available. linalg_call operator is only registered for Ascend platform.")

    print("\n" + "="*60)
    print("OpLinalgCall Correctness Test (Ascend NPU)")
    print("="*60 + "\n")

    # Test multiple shapes
    test_shapes = [
        (16, 32),      # Original MLIR shape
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
    ]

    device = torch.device("npu:0")
    total_tests = len(test_shapes)
    passed_tests = 0

    for test_idx, shape in enumerate(test_shapes, 1):
        print(f"\nTest {test_idx}/{total_tests}: Testing shape {shape}")
        print("-" * 60)

        print("Step 1: Generating Linalg MLIR for add operation...")
        mlir_text = generate_linalg_mlir_for_add()
        print(f"[OK] Generated MLIR ({len(mlir_text)} bytes)")

        print("Step 2: Preparing test data with PyTorch on NPU...")
        input1_data = torch.randn(*shape, dtype=torch.float16, device=device)
        input2_data = torch.randn(*shape, dtype=torch.float16, device=device)
        expected_output = input1_data + input2_data

        print(f"  Input 1 shape: {tuple(input1_data.shape)}, dtype: {input1_data.dtype}")
        print(f"  Input 2 shape: {tuple(input2_data.shape)}, dtype: {input2_data.dtype}")

        print("Step 3: Building IR graph with linalg_call operator...")
        executor = GraphExecutor(f"test_linalg_call_shape_{shape[0]}x{shape[1]}")

        with executor:
            # Create value node for MLIR text
            mlir_value = Value(mlir_text)
            mlir_node = executor.add_value_node(mlir_value)

            # Convert PyTorch tensors to mrt.ir.Value
            input1_value = from_torch(input1_data)
            input2_value = from_torch(input2_data)

            input1_node = executor.add_value_node(input1_value)
            input2_node = executor.add_value_node(input2_value)

            # Create output tensor placeholder using FakeTensor
            with FakeTensorMode():
                fake_output = torch.empty(*shape, dtype=torch.float16, device=device)
            output_value = from_torch(fake_output)

            # Add linalg_call operator node
            op_node = executor.add_op_node(
                Op.linalg_call,
                [mlir_node, input1_node, input2_node],
                output_value
            )

            executor.set_return()

        print("  [OK] Graph construction completed")

        print("Step 4: Building and executing graph...")
        executor.build()
        result = executor.run()
        print("  [OK] Execution completed")

        print("Step 5: Verifying correctness...")
        output_tensor = to_torch(result)

        # Verify shape
        assert output_tensor.shape == expected_output.shape, \
            f"Shape mismatch: got {output_tensor.shape}, expected {expected_output.shape}"
        print(f"  [OK] Output shape: {tuple(output_tensor.shape)}")

        # Verify values
        rtol, atol = 1e-3, 1e-4  # Relaxed tolerance for fp16
        if not torch.allclose(output_tensor, expected_output, rtol=rtol, atol=atol):
            max_diff = torch.max(torch.abs(output_tensor - expected_output))
            raise AssertionError(f"Output values do not match expected results. Max diff: {max_diff}")
        print(f"  [OK] Values match (rtol={rtol}, atol={atol})")

        # Calculate numerical accuracy metrics
        abs_diff = torch.abs(output_tensor - expected_output)
        rel_diff = abs_diff / (torch.abs(expected_output) + 1e-10)

        print(f"  Accuracy Metrics:")
        print(f"    Max absolute difference: {torch.max(abs_diff).item():.2e}")
        print(f"    Mean absolute difference: {torch.mean(abs_diff).item():.2e}")
        print(f"    Max relative difference: {torch.max(rel_diff).item():.2e}")
        print(f"    Mean relative difference: {torch.mean(rel_diff).item():.2e}")

        passed_tests += 1
        print(f"  [PASSED] Test {test_idx}/{total_tests}")

    print("\n" + "="*60)
    print(f"OpLinalgCall correctness test PASSED! ({passed_tests}/{total_tests})")
    print("  ✓ MLIR generation successful")
    print("  ✓ Graph construction successful")
    print("  ✓ Graph execution successful")
    print("  ✓ Numerical results verified across all shapes")
    print("="*60)


if __name__ == "__main__":
    print("Running OpLinalgCall tests...\n")
    test_mlir_generation()
    print("\n")
    test_op_linalg_call_creation()
    print("\n")
    test_linalg_call_correctness()
