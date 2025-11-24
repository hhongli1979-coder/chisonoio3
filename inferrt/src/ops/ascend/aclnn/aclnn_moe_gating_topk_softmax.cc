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

#include <vector>

#include "ops/ascend/aclnn/aclnn_moe_gating_topk_softmax.h"
#include "ops/ascend/aclnn/utils/opapi_utils.h"
#include "ops/op_register.h"

namespace mrt {
namespace ops {

OpsErrorCode AclnnMoeGatingTopKSoftmax::InferShape(const std::vector<const ir::Value *> &input, ir::Value *output) {
  const auto x_shape = input[kIndex0]->ToTensor()->Shape();
  auto k = input[kIndex2]->ToInt();
  std::vector<int64_t> output_shape = x_shape;
  output_shape[output_shape.size() - 1] = k;
  ir::VisitAllTensors(output, [&](const ir::TensorPtr &tensor) {
    tensor->Shape() = output_shape;
    tensor->Resize();
  });
  return SUCCESS;
}

OpsErrorCode AclnnMoeGatingTopKSoftmax::CalcWorkspace(const std::vector<const ir::Value *> &input,
                                                      const ir::Value *output, size_t *workspaceSize) {
  LOG_OUT << "Begin CalcWorkspace for op [moe_gating_top_k_softmax]";
  auto &output_tuple = output->ToTuple();
  executor_->GetWorkspaceSize(static_cast<uint64_t *>(workspaceSize), input[kIndex0]->ToTensor(),
                              input[kIndex1]->IsTensor() ? input[kIndex1]->ToTensor() : nullptr,
                              input[kIndex2]->ToInt(), (*output_tuple)[kIndex0]->ToTensor(),
                              (*output_tuple)[kIndex1]->ToTensor(), (*output_tuple)[kIndex2]->ToTensor());
  return SUCCESS;
}

OpsErrorCode AclnnMoeGatingTopKSoftmax::Launch(const std::vector<const ir::Value *> &input, void *workspace,
                                               size_t workspaceSize, ir::Value *output, void *stream) {
  LOG_OUT << "Begin Launch op [moe_gating_top_k_softmax]";
  auto &output_tuple = output->ToTuple();
  executor_->Launch(workspace, workspaceSize, stream, input[kIndex0]->ToTensor(),
                    input[kIndex1]->IsTensor() ? input[kIndex1]->ToTensor() : nullptr, input[kIndex2]->ToInt(),
                    (*output_tuple)[kIndex0]->ToTensor(), (*output_tuple)[kIndex1]->ToTensor(),
                    (*output_tuple)[kIndex2]->ToTensor());
  return SUCCESS;
}

MRT_REG_OP(moe_gating_top_k_softmax, AclnnMoeGatingTopKSoftmax, Ascend);
}  // namespace ops
}  // namespace mrt
