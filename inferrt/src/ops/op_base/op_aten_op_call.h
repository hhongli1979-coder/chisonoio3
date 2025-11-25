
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

#ifndef __OPS_OP_BASE_OP_ATEN_OP_CALL_H__
#define __OPS_OP_BASE_OP_ATEN_OP_CALL_H__

#include <string>
#include <vector>
#include <torch/torch.h>
#include "ops/op_register.h"

namespace mrt {
namespace ops {
class OpAtenOpCall : public Operator {
 public:
  OpAtenOpCall(const std::string &opName) : qualifiedOpName_(opName) {}
  ~OpAtenOpCall() override = default;

  void Init(const std::vector<const ir::Value *> &inputs, const ir::Value *output);
  
  OpsErrorCode CalcWorkspace(const std::vector<const ir::Value *> &input, const ir::Value *output,
                             size_t *workspaceSize);
  OpsErrorCode Launch(const std::vector<const ir::Value *> &input, void *workspace, size_t workspaceSize,
                      ir::Value *output, void *stream);
  OpsErrorCode InferShape(const std::vector<const ir::Value *> &input, ir::Value *output) override;

 protected:
  void ConvertInputsToStack(const std::vector<const ir::Value *> &inputs, torch::jit::Stack &stack);
  void ConvertStackToOutput(ir::Value *output, torch::jit::Stack &stack, void *stream);
  bool MatchArgs(const std::vector<const ir::Value *> &inputs, const std::shared_ptr<torch::jit::Operator> op);
  std::string GetOpsExpr(const std::vector<const ir::Value *> &inputs);
  std::string GetAvailableAtenOps();

  std::string qualifiedOpName_;
  torch::jit::Operation operation_ = nullptr;
};
}  // namespace ops
}  // namespace mrt

#endif  // __OPS_OP_BASE_OP_ATEN_OP_CALL_H__
