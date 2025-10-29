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

#include "mlir/CAPI/IR.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Bindings/Python/PybindAdaptors.h"
#include "mlir/InitAllDialects.h"

#include "mopt/Dialect/Mrt/MrtDialect.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/VhloOps.h"

PYBIND11_MODULE(_mopt, m) {
  m.doc() = "mopt bindings with optional StableHLO support";

  m.def("register_dialect", [](py::object context) {
    // Validate input
    if (context.is_none()) {
      throw std::invalid_argument("Context cannot be None");
    }
    
    // Convert Python MLIR context to C++ MLIR context
    MlirContext mlirCtx;
    try {
      mlirCtx = mlirPythonCapsuleToContext(context.ptr());
    } catch (const std::exception& e) {
      throw std::runtime_error(
        std::string("Failed to extract MLIR context from Python object: ") + e.what()
      );
    }
    
    if (mlirContextIsNull(mlirCtx)) {
      throw std::runtime_error("Extracted MLIR context is null");
    }
    
    mlir::MLIRContext *cppContext = unwrap(mlirCtx);
    if (!cppContext) {
      throw std::runtime_error("Failed to unwrap MLIR context to C++ pointer");
    }

    // Create a dialect registry and register all dialects to it
    mlir::DialectRegistry registry;
    
    // Register all MLIR standard dialects (builtin, func, arith, tensor, etc.)
    mlir::registerAllDialects(registry);
    
    // Register the MRT dialect
    registry.insert<mrt::MrtDialect>();
    
    // Register StableHLO dialects
    registry.insert<mlir::stablehlo::StablehloDialect>();
    registry.insert<mlir::chlo::ChloDialect>();
    registry.insert<mlir::vhlo::VhloDialect>();
    
    // Apply the registry to the context
    cppContext->appendDialectRegistry(registry);
    
    // Explicitly load critical dialects to ensure they are immediately available
    cppContext->loadDialect<mlir::func::FuncDialect>();
    cppContext->loadDialect<mlir::arith::ArithDialect>();
    cppContext->loadDialect<mlir::tensor::TensorDialect>();
    cppContext->loadDialect<mrt::MrtDialect>();
    
    // Load StableHLO dialects
    cppContext->loadDialect<mlir::stablehlo::StablehloDialect>();
    cppContext->loadDialect<mlir::chlo::ChloDialect>();
    cppContext->loadDialect<mlir::vhlo::VhloDialect>();
  });
}
