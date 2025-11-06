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

PYBIND11_MODULE(_mopt, m) {
  m.doc() = "mopt python bindings";

  // Register MRT dialect and standard MLIR dialects
  // This is called from _site_initialize_0.py's context_init_hook
  m.def("register_mrt_dialect", [](MlirContext context) {
    mlir::MLIRContext *cppContext = unwrap(context);
    if (!cppContext) {
      throw std::runtime_error("Failed to unwrap MLIR context to C++ pointer");
    }

    // Create a dialect registry and register dialects
    mlir::DialectRegistry registry;

    // Register all MLIR standard dialects (builtin, func, arith, tensor, etc.)
    mlir::registerAllDialects(registry);

    // Register the MRT dialect
    registry.insert<mrt::MrtDialect>();

    // Apply the registry to the context
    cppContext->appendDialectRegistry(registry);

    // Explicitly load critical dialects to ensure they are immediately available
    cppContext->loadDialect<mlir::func::FuncDialect>();
    cppContext->loadDialect<mlir::arith::ArithDialect>();
    cppContext->loadDialect<mlir::tensor::TensorDialect>();
    cppContext->loadDialect<mrt::MrtDialect>();
  });
}
