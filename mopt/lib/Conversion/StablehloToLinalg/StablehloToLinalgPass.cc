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

// Wrapper for StableHLO's official Linalg conversion.
// Delegates to the upstream implementation without modification.

#include "mopt/Conversion/StablehloToLinalg/StablehloToLinalg.h"

// Use StableHLO's official Linalg conversion (already integrated via torch-mlir)
#include "stablehlo/conversions/linalg/transforms/Passes.h"
#include "stablehlo/dialect/StablehloOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"

using mlir::ModuleOp;
using mlir::OperationPass;
using mlir::Pass;
using mlir::PassWrapper;
using mlir::StringRef;

namespace {

// Wrapper Pass that delegates to StableHLO's official Linalg conversion
struct ConvertStablehloToLinalgPass : public PassWrapper<ConvertStablehloToLinalgPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertStablehloToLinalgPass)

  StringRef getArgument() const final { return "convert-stablehlo-to-linalg"; }

  StringRef getDescription() const final {
    return "Convert StableHLO operations to Linalg dialect operations";
  }

  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::stablehlo::StablehloDialect>();
    registry.insert<mlir::linalg::LinalgDialect>();
    registry.insert<mlir::arith::ArithDialect>();
    registry.insert<mlir::tensor::TensorDialect>();
    registry.insert<mlir::math::MathDialect>();
  }

  void runOnOperation() override {
    // Get the module operation
    ModuleOp module = getOperation();
    mlir::MLIRContext *context = &getContext();

    // Create a PassManager and add the official StableHLO to Linalg pass
    mlir::PassManager pm(context);
    pm.addPass(mlir::stablehlo::createStablehloLegalizeToLinalgPass());

    // Run the pass
    if (mlir::failed(pm.run(module))) {
      signalPassFailure();
    }
  }
};

}  // namespace

namespace mlir {

// Factory function
std::unique_ptr<Pass> createConvertStablehloToLinalgPass() {
  return std::make_unique<ConvertStablehloToLinalgPass>();
}

}  // namespace mlir
