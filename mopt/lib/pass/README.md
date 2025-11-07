# MRT Passes

This directory contains MLIR passes for the MRT (Machine Learning Runtime) dialect.

## ReshapeConversionPass

The `ReshapeConversionPass` converts reshape operations from other dialects (such as StableHLO) to the MRT dialect's reshape operation.

### Usage

```bash
mrt-opt input.mlir --convert-reshape-to-mrt
```

### What it does

- Converts `stablehlo.reshape` operations to `mrt.reshape`
- Converts generic `reshape` operations to `mrt.reshape`
- Preserves the input tensor and output shape information
- Maintains the same semantics as the original reshape operation

### Example

**Input:**
```mlir
func.func @test(%input: tensor<2x3x4xf32>) -> tensor<24xf32> {
  %0 = "stablehlo.reshape"(%input) : (tensor<2x3x4xf32>) -> tensor<24xf32>
  return %0 : tensor<24xf32>
}
```

**Output:**
```mlir
func.func @test(%input: tensor<2x3x4xf32>) -> tensor<24xf32> {
  %0 = mrt.reshape %input, %shape : (tensor<2x3x4xf32>, tensor<1xi64>) -> tensor<24xf32>
  return %0 : tensor<24xf32>
}
```
