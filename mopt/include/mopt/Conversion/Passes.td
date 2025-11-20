/**
 * Copyright 2025 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef MOPT_CONVERSION_PASSES
#define MOPT_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

//===----------------------------------------------------------------------===//
// StablehloToMrt conversion pass
//===----------------------------------------------------------------------===//

def ConvertStablehloToMRT : Pass<"convert-stablehlo-to-mrt", "::mlir::ModuleOp"> {
  let summary = "Convert StableHLO operations to MRT dialect operations";

  let description = [{
    This pass converts StableHLO dialect operations to the MRT dialect.
    It uses pattern rewriting to match StableHLO operations and
    replace them with equivalent MRT operations, including proper attribute
    mapping and type conversion.
  }];

  let constructor = "mlir::createConvertStablehloToMRTPass()";

  let dependentDialects = [
    "::mlir::stablehlo::StablehloDialect",
    "::mrt::MrtDialect",
    "::mlir::arith::ArithDialect"
  ];
}

//===----------------------------------------------------------------------===//
// StablehloToLinalg conversion pass
//===----------------------------------------------------------------------===//

def ConvertStablehloToLinalg : Pass<"convert-stablehlo-to-linalg", "::mlir::ModuleOp"> {
  let summary = "Convert StableHLO operations to Linalg dialect operations";

  let description = [{
    Convert StableHLO dialect to Linalg dialect using community-proven patterns.
    Supports element-wise ops, matmul, convolution, reduction, and broadcast.
  }];

  let constructor = "mlir::createConvertStablehloToLinalgPass()";

  let dependentDialects = [
    "::mlir::stablehlo::StablehloDialect",
    "::mlir::linalg::LinalgDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::tensor::TensorDialect",
    "::mlir::math::MathDialect"
  ];
}

//===----------------------------------------------------------------------===//
// AnnotateLinalgForHacc pass
//===----------------------------------------------------------------------===//

def AnnotateLinalgForHacc : Pass<"annotate-linalg-for-hacc", "::mlir::ModuleOp"> {
  let summary = "Annotate Linalg functions with hacc attributes";

  let description = [{
    This pass adds hacc.entry and hacc.function_kind attributes to functions
    containing Linalg operations, preparing them for BiSheng IR compilation.
    
    For each function containing Linalg operations:
    - Adds hacc.entry (UnitAttr) to mark it as an entry point
    - Adds hacc.function_kind = "#hacc.function_kind<HOST>" (StringAttr)
    
    Functions without Linalg operations are left unchanged.
    Already annotated functions are skipped to maintain idempotency.
  }];

  let constructor = "mlir::createAnnotateLinalgForHaccPass()";

  let dependentDialects = [
    "::mlir::func::FuncDialect",
    "::mlir::linalg::LinalgDialect"
  ];
}

#endif // MOPT_CONVERSION_PASSES

