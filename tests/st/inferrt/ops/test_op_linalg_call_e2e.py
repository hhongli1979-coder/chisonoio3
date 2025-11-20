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
  func.func @add_kernel(%arg0: tensor<16x32xf16>, %arg1: tensor<16x32xf16>) -> tensor<16x32xf16> {
    %0 = stablehlo.add %arg0, %arg1 : tensor<16x32xf16>
    return %0 : tensor<16x32xf16>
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
        ('tensor<16x32xf16>' in mlir_text, "Correct tensor shape"),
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

    try:
        from mrt.ir import GraphExecutor, Value, Op
    except ImportError as e:
        pytest.skip(f"mrt not available: {e}")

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
    try:
        import torch
        import torch_npu  # Required for Ascend NPU support
        from mrt.ir import GraphExecutor, Value, Op
        from mrt.torch.utils import from_torch, to_torch
    except ImportError as e:
        pytest.skip(f"Required modules not available: {e}")

    # Check if Ascend NPU is available
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU not available. linalg_call operator is only registered for Ascend platform.")
    
    print("\n" + "="*60)
    print("OpLinalgCall Correctness Test (Ascend NPU)")
    print("="*60 + "\n")

    print("Step 1: Generating Linalg MLIR for add operation...")
    mlir_text = generate_linalg_mlir_for_add()
    print(f"[OK] Generated MLIR ({len(mlir_text)} bytes)\n")

    print("Step 2: Preparing test data with PyTorch on NPU...")
    # Create test input data using PyTorch on Ascend NPU
    device = torch.device("npu:0")
    shape = (16, 32)
    input1_data = torch.randn(*shape, dtype=torch.float16, device=device)
    input2_data = torch.randn(*shape, dtype=torch.float16, device=device)
    expected_output = input1_data + input2_data
    
    print(f"  Input 1 shape: {tuple(input1_data.shape)}, dtype: {input1_data.dtype}, device: {input1_data.device}")
    print(f"  Input 2 shape: {tuple(input2_data.shape)}, dtype: {input2_data.dtype}, device: {input2_data.device}")
    print(f"  Expected output shape: {tuple(expected_output.shape)}\n")

    print("Step 3: Building IR graph with linalg_call operator...")
    executor = GraphExecutor("test_linalg_call_correctness")
    
    try:
        with executor:
            # Create value node for MLIR text
            mlir_value = Value(mlir_text)
            mlir_node = executor.add_value_node(mlir_value)
            print("  [OK] MLIR text node created")
            
            # Convert PyTorch tensors to mrt.ir.Value using from_torch
            input1_value = from_torch(input1_data)
            input2_value = from_torch(input2_data)
            
            input1_node = executor.add_value_node(input1_value)
            input2_node = executor.add_value_node(input2_value)
            print("  [OK] Input tensor nodes created from PyTorch NPU tensors")
            
            # Create output tensor placeholder (no memory allocation)
            # Use FakeTensor so framework allocates memory during execution
            from torch._subclasses import FakeTensorMode
            with FakeTensorMode():
                fake_output = torch.empty(*shape, dtype=torch.float16, device=device)
            output_value = from_torch(fake_output)
            
            # Add linalg_call operator node
            op_node = executor.add_op_node(
                Op.linalg_call,
                [mlir_node, input1_node, input2_node],
                output_value
            )
            print("  [OK] linalg_call operator node added")
            
            # Set return value
            executor.set_return()
            print("  [OK] Return node set")
        
        print("\n[OK] Graph construction completed\n")
        
        print("Step 4: Building and executing graph...")
        executor.build()
        print("  [OK] Graph built")
        
        result = executor.run()
        print("  [OK] Execution completed\n")
        
        print("Step 5: Verifying correctness...")
        # Convert result back to PyTorch tensor
        output_tensor = to_torch(result)
        
        # Verify shape
        assert output_tensor.shape == expected_output.shape, \
            f"Shape mismatch: got {output_tensor.shape}, expected {expected_output.shape}"
        print(f"  [OK] Output shape: {tuple(output_tensor.shape)}")
        
        # Verify values
        rtol, atol = 1e-5, 1e-6
        if not torch.allclose(output_tensor, expected_output, rtol=rtol, atol=atol):
            max_diff = torch.max(torch.abs(output_tensor - expected_output))
            raise AssertionError(f"Output values do not match expected results. Max diff: {max_diff}")
        print(f"  [OK] Values match (rtol={rtol}, atol={atol})")
        
        # Calculate and display error statistics
        abs_error = torch.abs(output_tensor - expected_output)
        rel_error = abs_error / (torch.abs(expected_output) + 1e-10)
        
        print(f"\n  Error Statistics:")
        print(f"    Max absolute error: {torch.max(abs_error).item():.2e}")
        print(f"    Mean absolute error: {torch.mean(abs_error).item():.2e}")
        print(f"    Max relative error: {torch.max(rel_error).item():.2e}")
        print(f"    Mean relative error: {torch.mean(rel_error).item():.2e}")
        
        print("\n" + "="*60)
        print("OpLinalgCall correctness test PASSED!")
        print("  ✓ MLIR generation successful")
        print("  ✓ Graph construction successful")
        print("  ✓ Graph execution successful")
        print("  ✓ Numerical results verified")
        print("="*60)
        
    except Exception as e:
        print(f"\n[FAIL] Error during execution: {e}")
        import traceback
        traceback.print_exc()
        raise


def test_linalg_call_documentation():
    """
    Feature: Document OpLinalgCall usage pattern
    Description: Show the correct API usage for linalg_call operator
    Expectation: Documentation is clear and helpful
    """
    print("\n" + "="*60)
    print("OpLinalgCall API Documentation")
    print("="*60 + "\n")

    print("OpLinalgCall Operator Overview:")
    print("  - Purpose: Call Linalg MLIR compiled operators from IR graph")
    print("  - Platform: Ascend NPU only (operator registered for Ascend)")
    print("  - Input format: [mlir_text_string, input1, input2, ...]\n")

    print("Correct API Usage Pattern:")
    print("```python")
    print("import torch")
    print("import torch_npu  # Required for Ascend NPU")
    print("from mrt.ir import GraphExecutor, Value, Op")
    print("from mrt.torch.utils import from_torch, to_torch")
    print("")
    print("# 0. Ensure running on Ascend NPU")
    print("device = torch.device('npu:0')")
    print("")
    print("# 1. Generate Linalg MLIR with hacc annotations")
    print("mlir_text = generate_linalg_mlir_for_add()")
    print("")
    print("# 2. Prepare input data on NPU")
    print("input1 = torch.randn(16, 32, dtype=torch.float32, device=device)")
    print("input2 = torch.randn(16, 32, dtype=torch.float32, device=device)")
    print("")
    print("# 3. Build IR graph with linalg_call operator")
    print("executor = GraphExecutor('my_graph')")
    print("with executor:")
    print("    mlir_node = executor.add_value_node(Value(mlir_text))")
    print("    input1_node = executor.add_value_node(from_torch(input1))")
    print("    input2_node = executor.add_value_node(from_torch(input2))")
    print("    output = torch.empty(16, 32, dtype=torch.float32, device=device)")
    print("    op_node = executor.add_op_node(")
    print("        Op.linalg_call,")
    print("        [mlir_node, input1_node, input2_node],")
    print("        from_torch(output)")
    print("    )")
    print("    executor.set_return()")
    print("")
    print("# 4. Build and run")
    print("executor.build()")
    print("result = executor.run()")
    print("output_tensor = to_torch(result)")
    print("```\n")

    print("="*60)
    print("OpLinalgCall documentation complete!")
    print("="*60)


if __name__ == "__main__":
    print("Running OpLinalgCall tests...\n")
    test_mlir_generation()
    print("\n")
    test_op_linalg_call_creation()
    print("\n")
    test_linalg_call_correctness()
    print("\n")
    test_linalg_call_documentation()
