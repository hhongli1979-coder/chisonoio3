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

#include "ops/op_base/custom_operator.h"
#include "ops/custom_op_register.h"
#include <vector>

namespace mrt {
namespace ops {
// The first inputs is op name
constexpr size_t kInputIOpNameIndex = 0;
constexpr size_t kRealInputIndex = 1;

void CustomOperator::Init(const std::vector<ir::NodePtr> &inputs, const ir::ValuePtr &output) {
  CHECK_IF_NULL(inputs[kInputIOpNameIndex]);
  CHECK_IF_NULL(inputs[kInputIOpNameIndex]->output);
  opName_ = inputs[kInputIOpNameIndex]->output->ToString();
  operatorPtr_ = CreateCustomOperator(opName_);
  if (operatorPtr_ == nullptr) {
    LOG_EXCEPTION << "Create custom operator for: " << opName_ << " failed, please register it.";
  }
  operatorPtr_->Init(inputs, output);
  auto inputSize = inputs.size() - kRealInputIndex;
  input_.resize(inputSize, nullptr);
  for (size_t i = kRealInputIndex; i < inputs.size(); i++) {
    auto &inputNodePtr = inputs[i];
    input_[i - kRealInputIndex] = inputNodePtr != nullptr ? inputNodePtr->output.get() : nullptr;
  }
}

OpsErrorCode CustomOperator::CalcWorkspace(const std::vector<const ir::Value *> &input, const ir::Value *output,
                                           size_t *workspaceSize) {
  return operatorPtr_->CalcWorkspace(input_, output, workspaceSize);
}

OpsErrorCode CustomOperator::Launch(const std::vector<const ir::Value *> &input, void *workspace, size_t workspaceSize,
                                    ir::Value *output, void *stream) {
  return operatorPtr_->Launch(input_, workspace, workspaceSize, output, stream);
}
MRT_REG_OP(custom_call, CustomOperator, CPU);
MRT_REG_OP(custom_call, CustomOperator, Ascend);
}  // namespace ops
}  // namespace mrt
