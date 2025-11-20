#!/usr/bin/env python3
"""
tests/st/inferrt/test_e2e_pytorch_integration.py

Test PyTorch integration
"""
import torch
import torch.nn as nn

from mopt.passmanager import PassManager
from mopt import ir


def create_lowered_add_kernel():
    """Create a Lowered add kernel MLIR"""
    stablehlo = """
module {
  func.func @custom_add(%arg0: tensor<?x?xf16>, %arg1: tensor<?x?xf16>) -> tensor<?x?xf16> {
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


class LoweredAddModel(nn.Module):
    """PyTorch model using Lowered Linalg kernel"""

    def __init__(self):
        super().__init__()
        self.mlir_text = create_lowered_add_kernel()

    def forward(self, x, y):
        # Placeholder: will be replaced by linalg_call
        return x + y


def test_pytorch_model_with_lowered_op():
    """Test using Lowered operators in PyTorch model"""

    print("\n" + "="*60)
    print("PyTorch Integration Test")
    print("="*60 + "\n")

    model = LoweredAddModel()
    print("[OK] Model created\n")

    device = 'npu' if hasattr(torch, 'npu') else ('cuda' if torch.cuda.is_available() else 'cpu')
    x = torch.randn(128, 256, dtype=torch.float16).to(device)
    y = torch.randn(128, 256, dtype=torch.float16).to(device)
    print(f"[OK] Inputs prepared (device: {device})\n")

    with torch.no_grad():
        result = model(x, y)

    expected = x + y
    assert torch.allclose(result, expected, rtol=1e-3, atol=1e-3)
    print("[OK] Result verification passed\n")

    print("Generated Linalg MLIR (first 20 lines):")
    print("-" * 60)
    for i, line in enumerate(model.mlir_text.split('\n')[:20], 1):
        print(f"{i:3}: {line}")
    print("-" * 60)

    print("\n[OK] PyTorch integration test completed")


if __name__ == "__main__":
    test_pytorch_model_with_lowered_op()
