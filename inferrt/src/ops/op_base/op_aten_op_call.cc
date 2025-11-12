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

#include "ops/op_base/op_aten_op_call.h"
#include <sstream>

#ifdef ENABLE_TORCH_NPU
#include <torch_npu/csrc/core/npu/NPUStream.h>
#endif

#include "ops/utils/aten_convert.h"

namespace mrt {
namespace ops {
void OpAtenOpCall::ConvertInputsToStack(const std::vector<const ir::Value *> &inputs, torch::jit::Stack &stack) {
  for (auto value : inputs) {
    if (value->IsTensor()) {
      torch::jit::push(stack, ToAtenTensor(value));
    } else if (value->IsInt()) {
      torch::jit::push(stack, value->ToInt());
    } else if (value->IsBool()) {
      torch::jit::push(stack, value->ToBool());
    } else if (value->IsFloat()) {
      torch::jit::push(stack, value->ToFloat());
    } else if (value->IsDouble()) {
      torch::jit::push(stack, value->ToDouble());
    } else if (value->IsString()) {
      torch::jit::push(stack, value->ToString());
    } else if (value->IsNone()) {
      torch::jit::push(stack, torch::jit::IValue());
    } else if (value->IsTuple()) {
      auto &tuple = value->ToTuple();
      CHECK_IF_NULL(tuple);
      size_t size = tuple->Size();
      auto element = (*tuple)[0].get();
      if (element->IsTensor()) {
        std::vector<at::Tensor> vec;
        for (size_t i = 0; i < size; i++) {
          vec.push_back(ToAtenTensor((*tuple)[i].get()));
        }
        torch::jit::push(stack, torch::jit::IValue(vec));
      } else if (element->IsInt()) {
        std::vector<int64_t> vec;
        for (size_t i = 0; i < size; i++) {
          vec.push_back((*tuple)[i]->ToInt());
        }
        torch::jit::push(stack, torch::jit::IValue(vec));
      } else if (element->IsBool()) {
        std::vector<bool> vec;
        for (size_t i = 0; i < size; i++) {
          vec.push_back((*tuple)[i]->ToBool());
        }
        torch::jit::push(stack, torch::jit::IValue(vec));
      } else if (element->IsFloat()) {
        std::vector<float> vec;
        for (size_t i = 0; i < size; i++) {
          vec.push_back((*tuple)[i]->ToFloat());
        }
        torch::jit::push(stack, torch::jit::IValue(vec));
      } else if (element->IsDouble()) {
        std::vector<double> vec;
        for (size_t i = 0; i < size; i++) {
          vec.push_back((*tuple)[i]->ToDouble());
        }
        torch::jit::push(stack, torch::jit::IValue(vec));
      } else if (element->IsString()) {
        std::vector<std::string> vec;
        for (size_t i = 0; i < size; i++) {
          vec.push_back((*tuple)[i]->ToString());
        }
        torch::jit::push(stack, torch::jit::IValue(vec));
      } else if (element->IsNone()) {
        torch::jit::push(stack, torch::jit::IValue());
      }
    } else {
      LOG_EXCEPTION << "Unsupported type";
    }
  }
}

void OpAtenOpCall::ConvertStackToOutput(ir::Value *output, torch::jit::Stack &&stack, void *stream) {
  if (stack.empty()) {
    return;
  }
  if (stack.size() == 1) {
    if (ivalue.isTensor()) {
      at::Tensor out;
      torch::jit::pop(stack, out);
      if (!out.defined() || out.numel() == 0) {
        return;
      }
      if (!out.is_contiguous()) {
        out = out.contiguous();
      }
      // 获取storage并增加引用计数，确保在操作期间不会被释放
      auto storage = out.storage();
      auto data_ptr = storage.data_ptr();
      auto tensor = output->ToTensor();
      tensor->GetStorage()->SetAtenData(data_ptr.get());
      tensor->GetStorage()->SetAtenDeleter(data_ptr.get_deleter());
      tensor->GetStorage()->SetAtenContext(data_ptr.get_context());
      storage.set_data_ptr_noswap(c10::DataPtr(nullptr, nullptr, c10::detail::deleteNothing, storage->device()));
      return;
    }
  }
  // if (stack.size() == 1) {
  //   auto &ivalue = stack[0];
  //   if (ivalue.isNone()) {
  //     return;
  //   }
  //   if (ivalue.isTensor()) {
  //     at::Tensor out;
  //     torch::jit::pop(stack, out);
  //     UpdateOpOutput(output, out, stream);
  //     return;
  //   } else if (ivalue.isList()) {
  //     std::vector<at::Tensor> outs;
  //     torch::jit::pop(stack, outs);
  //     UpdateOpOutput(output, outs, stream);
  //     return;
  //   }
  // }
  // TODO: support tuple output
}

bool OpAtenOpCall::MatchArgs(const std::vector<const ir::Value *> &inputs,
                             const std::shared_ptr<torch::jit::Operator> op) {
  auto args = op->schema().arguments();
  // First input is op name
  if (args.size() != inputs.size() - 1) {
    return false;
  }
  for (size_t i = 0; i < args.size(); ++i) {
    auto argType = args[i].type()->kind();
    if (argType == c10::TypeKind::OptionalType) {
      continue;  // TODO
    }
    bool match = false;
    if (argType == c10::TypeKind::TensorType) {
      match = inputs[i + 1]->IsTensor();
    } else if (argType == c10::TypeKind::NumberType) {
      match = inputs[i + 1]->IsDouble() || inputs[i + 1]->IsInt() || inputs[i + 1]->IsFloat();
    } else if (argType == c10::TypeKind::IntType) {
      match = inputs[i + 1]->IsInt();
    } else if (argType == c10::TypeKind::BoolType) {
      match = inputs[i + 1]->IsBool();
    } else if (argType == c10::TypeKind::FloatType) {
      match = inputs[i + 1]->IsFloat();
    } else if (argType == c10::TypeKind::StringType) {
      match = inputs[i + 1]->IsString();
    } else if (argType == c10::TypeKind::TupleType) {
      match = inputs[i + 1]->IsTuple();
    } else if (argType == c10::TypeKind::ListType) {
      match = inputs[i + 1]->IsTuple();
    } else if (argType == c10::TypeKind::NoneType) {
      match = inputs[i + 1]->IsNone();
    }
    if (!match) {
      return false;
    }
  }
  return true;
}

std::string OpAtenOpCall::GetOpsExpr(const std::vector<const ir::Value *> &inputs) {
  std::string expr = qualifiedOpName_ + "(";
  for (size_t i = 1; i < inputs.size(); ++i) {
    if (inputs[i]->IsNone()) {
      expr += "None";
    } else if (inputs[i]->IsTensor()) {
      expr += "Tensor";
    } else if (inputs[i]->IsInt()) {
      expr += "int";
    } else if (inputs[i]->IsBool()) {
      expr += "bool";
    } else if (inputs[i]->IsFloat()) {
      expr += "float";
    } else if (inputs[i]->IsDouble()) {
      expr += "double";
    } else if (inputs[i]->IsString()) {
      expr += "string";
    } else if (inputs[i]->IsTuple()) {
      expr += "tuple[Tensor]";
    } else {
      expr += "unknown";
    }
    if (i < inputs.size() - 1) {
      expr += ", ";
    }
  }
  expr += ")";
  return expr;
}

std::string OpAtenOpCall::GetAvailableAtenOps() {
  auto ops = torch::jit::getAllOperatorsFor(torch::jit::Symbol::fromQualString(qualifiedOpName_));
  std::stringstream opsStr;
  for (auto op : ops) {
    opsStr << op->schema() << "\n";
  }
  return opsStr.str();
}

void OpAtenOpCall::Init(const std::vector<const ir::Value *> &inputs, const ir::Value *output) {
  auto ops = torch::jit::getAllOperatorsFor(torch::jit::Symbol::fromQualString(qualifiedOpName_));
  for (auto &op : ops) {
    if (MatchArgs(inputs, op)) {
      operation_ = op->getOperation();
      break;
    }
  }
  if (!operation_) {
    LOG_EXCEPTION << "Operator: " << GetOpsExpr(inputs) << " not found in torch plugin. The available operators are:\n"
                  << GetAvailableAtenOps();
  }
}

OpsErrorCode OpAtenOpCall::CalcWorkspace(const std::vector<const ir::Value *> &input, const ir::Value *output,
                                         size_t *workspaceSize) {
  return SUCCESS;
}

OpsErrorCode OpAtenOpCall::Launch(const std::vector<const ir::Value *> &input, void *workspace, size_t workspaceSize,
                                  ir::Value *output, void *stream) {
  torch::jit::Stack stack;
  // Inputs process, convert to aten tensor and push to stack.
  ConvertInputsToStack(input, stack);
  operation_(stack);
#ifdef ENABLE_TORCH_NPU
  (void)c10_npu::getCurrentNPUStream().stream(true);
#endif
  // Ouputs process. Convert aten tensor to ir::Value.
  ConvertStackToOutput(output, std::move(stack), stream);
  return SUCCESS;
}

OpsErrorCode OpAtenOpCall::InferShape(const std::vector<const ir::Value *> &input, ir::Value *output) {
  return SUCCESS;
}

}  // namespace ops
}  // namespace mrt