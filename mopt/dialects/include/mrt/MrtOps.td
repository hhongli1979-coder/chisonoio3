//===-- MrtBase.td - Mrt dialect definitions ---------*------- tablegen -*-===//
//
// Copyright 2025 Huawei Technologies Co., Ltd
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Defines the Mrt dialect
//
//===----------------------------------------------------------------------===//

#ifndef MRT_DIALECT_MRT_OPS_TD_
#define MRT_DIALECT_MRT_OPS_TD_

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/FunctionInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// Mrt Dialect.
//===----------------------------------------------------------------------===//

def Mrt_Dialect : Dialect {
  let name = "mrt";
  let cppNamespace = "::mlir::mrt";
}

//===----------------------------------------------------------------------===//
// Mrt Dialect operations.
//===----------------------------------------------------------------------===//

class Mrt_Op<string mnemonic, list<Trait> traits = []> :
    Op<Mrt_Dialect, mnemonic, traits> {
}

// 约定：第二输入为 1D i64 tensor 表示目标形状。
def Mrt_ReshapeOp : Mrt_Op<"reshape"> {
  let summary = "tensor reshape operation";

  let arguments = (ins
    AnyTensor:$input,
    TensorOf<[I64]>:$shape
  );

  let results = (outs
    AnyTensor:$result
  );
}

#endif // MRT_DIALECT_MRT_OPS_TD_
