#!/usr/bin/env python3
"""
Debug script for linalg_call operator registration issue
"""
import sys

print("="*60)
print("Debugging linalg_call Operator Registration")
print("="*60 + "\n")

# Step 1: Check if required modules are available
print("Step 1: Checking module availability...")
try:
    import torch
    print(f"  ✓ torch available: {torch.__version__}")
except ImportError as e:
    print(f"  ✗ torch not available: {e}")
    sys.exit(1)

try:
    import torch_npu
    print(f"  ✓ torch_npu available")
    npu_available = torch.npu.is_available()
    print(f"  ✓ NPU available: {npu_available}")
    if npu_available:
        print(f"    NPU device count: {torch.npu.device_count()}")
except ImportError as e:
    print(f"  ✗ torch_npu not available: {e}")
    print("  → linalg_call requires Ascend NPU")
    npu_available = False

try:
    from mrt.ir import GraphExecutor, Value, Op
    from mrt.torch.utils import from_torch, to_torch
    print(f"  ✓ mrt.ir available")
except ImportError as e:
    print(f"  ✗ mrt.ir not available: {e}")
    sys.exit(1)

# Step 2: Check if Op.linalg_call enum exists
print("\nStep 2: Checking if Op.linalg_call enum exists...")
try:
    linalg_call_op = Op.linalg_call
    print(f"  ✓ Op.linalg_call exists: {linalg_call_op}")
except AttributeError as e:
    print(f"  ✗ Op.linalg_call not found: {e}")
    print("  → The ops.list file may not include linalg_call")
    print("  → Or the Python binding was not recompiled")
    sys.exit(1)

# Step 3: Try to create a simple graph with linalg_call
print("\nStep 3: Testing linalg_call operator creation...")

if not npu_available:
    print("  ⚠ Skipping execution test (NPU not available)")
    print("  ℹ linalg_call operator is only registered for Ascend platform")
    print("\n" + "="*60)
    print("Diagnosis Complete")
    print("="*60)
    print("\nConclusion:")
    print("  - Op.linalg_call enum exists ✓")
    print("  - But NPU is not available ✗")
    print("  - linalg_call cannot be tested without Ascend hardware")
    sys.exit(0)

# Create a minimal test
try:
    device = torch.device("npu:0")
    
    # Create simple tensors on NPU
    input1 = torch.randn(2, 2, dtype=torch.float32, device=device)
    input2 = torch.randn(2, 2, dtype=torch.float32, device=device)
    output = torch.empty(2, 2, dtype=torch.float32, device=device)
    
    print(f"  ✓ Created test tensors on device: {device}")
    print(f"    Input1 device: {input1.device}")
    print(f"    Input2 device: {input2.device}")
    print(f"    Output device: {output.device}")
    
    # Create minimal MLIR text (placeholder)
    mlir_text = """
module {
  func.func @add_test(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> tensor<2x2xf32> 
    attributes {hacc.entry, hacc.function_kind = "kernel"} {
    return %arg0 : tensor<2x2xf32>
  }
}
"""
    
    # Try to build a graph
    executor = GraphExecutor("debug_test")
    
    with executor:
        mlir_node = executor.add_value_node(Value(mlir_text))
        input1_node = executor.add_value_node(from_torch(input1))
        input2_node = executor.add_value_node(from_torch(input2))
        output_value = from_torch(output)
        
        print("  ✓ Created value nodes")
        
        # This is where the error might occur
        op_node = executor.add_op_node(
            Op.linalg_call,
            [mlir_node, input1_node, input2_node],
            output_value
        )
        print("  ✓ Added linalg_call op node to graph")
        
        executor.set_return()
    
    print("  ✓ Graph construction completed")
    
    # Try to build
    print("\n  Building executor...")
    executor.build()
    print("  ✓ Executor built successfully!")
    
    print("\n" + "="*60)
    print("Diagnosis Complete - All checks passed!")
    print("="*60)
    
except Exception as e:
    print(f"\n  ✗ Error occurred: {e}")
    print(f"  Error type: {type(e).__name__}")
    
    import traceback
    print("\nFull traceback:")
    print("-"*60)
    traceback.print_exc()
    print("-"*60)
    
    print("\n" + "="*60)
    print("Diagnosis Complete - Error Found")
    print("="*60)
    
    if "Operator not registered" in str(e):
        print("\nPossible causes:")
        print("  1. The inferrt library was not recompiled after adding op_linalg_call.cc")
        print("  2. The op_linalg_call.cc is not being linked into the final library")
        print("  3. The device type detection is failing (output tensor not on NPU)")
        print("\nSuggested fixes:")
        print("  1. Rebuild inferrt:")
        print("     cd inferrt/build && rm -rf * && cmake .. && make -j")
        print("  2. Check if op_linalg_call.cc is compiled:")
        print("     nm inferrt/build/lib/lib*.so | grep -i linalg")
        print("  3. Verify output tensor device in the test")
    
    sys.exit(1)

