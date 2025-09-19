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

#include "ops/ascend/aclnn/utils/aclnn_hash.h"
#include "ops/ascend/aclnn/utils/aclnn_converter.h"

namespace mrt {
namespace ops {
constexpr size_t kSizeFive = 5;
void GatherHash(const ir::TensorPtr &tensor) {
  if (tensor == nullptr || tensor->Dtype().value == ir::DataType::Type::Unknown) {
    MemcpyToBuf("None", kSizeFive);
    return;
  }

  // shape
  const auto &shape = tensor->Shape();
  if (!shape.empty()) {
    MemcpyToBuf(shape.data(), tensor->Dim() * sizeof(int64_t));
  }

  // dtype
  auto dtype = tensor->Dtype().value;
  MemcpyToBuf(&dtype, sizeof(int8_t));

  // strides
  const auto &strides = tensor->Strides();
  if (!strides.empty()) {
    MemcpyToBuf(strides.data(), strides.size() * sizeof(int64_t));
  }

  // offset
  auto offset = tensor->StorageOffset();
  MemcpyToBuf(&offset, sizeof(int64_t));
}

void GatherHash(const ir::TuplePtr &tuple) {
  if (tuple->Size() == 0) {
    LOG_OUT << "tuple is empty";
    return;
  }
  auto firstElement = (*tuple)[kIndex0];
  // Not support tuple in tuple and the element type in the tuple must be the same.
  if (firstElement->IsTensor()) {
    std::vector<ir::TensorPtr> tensorList;
    TupleToTensorList(*tuple, &tensorList);
    GatherHash(tensorList);
  } else if (firstElement->IsInt()) {
    std::vector<int64_t> intList;
    TupleToIntList(*tuple, &intList);
    GatherHash(intList);
  } else if (firstElement->IsFloat()) {
    std::vector<float> floatList;
    TupleToFloatList(*tuple, &floatList);
    GatherHash(floatList);
  } else if (firstElement->IsBool()) {
    std::vector<uint8_t> boolList;
    TupleToBoolList(*tuple, &boolList);
    GatherHash(boolList);
  } else {
    LOG_EXCEPTION << "Invalid element type in tuple: " << tuple;
  }
}
}  // namespace ops
}  // namespace mrt
