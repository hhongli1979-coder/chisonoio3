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

#ifndef __OPS_UTILS_CUSTOM_ATEN_CONVERT_H__
#define __OPS_UTILS_CUSTOM_ATEN_CONVERT_H__

#include <torch/torch.h>
#include <tuple>
#include <vector>
#include <map>
#include <string>
#include <cstring>

#include "common/logger.h"
#include "ir/common/dtype.h"
#include "ir/value/value.h"
#ifdef ENABLE_TORCH_NPU
#include "acl/acl.h"
#include "torch_npu/csrc/aten/common/from_blob.h"
#endif
#include "include/securec.h"

namespace mrt {
namespace ops {
static const std::map<ir::DataType, at::ScalarType> kDataTypeToAtScalarTypeMap = {
  {ir::DataType::Type::Float16, at::kHalf},  {ir::DataType::Type::BFloat16, at::kBFloat16},
  {ir::DataType::Type::Float32, at::kFloat}, {ir::DataType::Type::Float64, at::kDouble},
  {ir::DataType::Type::Int8, at::kChar},     {ir::DataType::Type::Int16, at::kShort},
  {ir::DataType::Type::Int32, at::kInt},     {ir::DataType::Type::Int64, at::kLong},
  {ir::DataType::Type::UInt8, at::kByte},    {ir::DataType::Type::Bool, at::kBool},
};

at::ScalarType ToTorchDType(ir::DataType type) {
  auto iter = kDataTypeToAtScalarTypeMap.find(type);
  if (iter == kDataTypeToAtScalarTypeMap.end()) {
    LOG_EXCEPTION << "Unsupported ir::DataType " << type << " for conversion to at::ScalarType";
    return at::kFloat;
  }

  return iter->second;
}

inline at::Tensor ToAtenTensor(const ir::Value *value) {
  auto tensor = value->ToTensor();
  auto options = at::TensorOptions().dtype(ToTorchDType(tensor->Dtype()));
  auto device = tensor->GetDevice();
  switch (device.type) {
    case mrt::hardware::DeviceType::CPU:
      options = options.device(at::Device(at::kCPU, device.index));
      return at::from_blob(const_cast<void *>(tensor->DataPtr()), tensor->Shape(), options);
#ifdef ENABLE_TORCH_NPU
    case mrt::hardware::DeviceType::NPU:
      options = options.device(at::Device(at::kPrivateUse1, device.index));
      return at_npu::native::from_blob(const_cast<void *>(tensor->DataPtr()), tensor->Shape(), options);
#endif
    default:
      LOG_EXCEPTION << "Unsupported DeviceType " << GetDeviceNameByType(device.type) << " for conversion to at::Tensor";
  }
  return at::Tensor();
}

void MemcpyAtenToMrt(mrt::ir::TensorPtr dst, const at::Tensor &src, void *stream) {
  auto dataSize = dst->Numel() * dst->Dtype().GetSize();
  if (dataSize != src.nbytes()) {
    LOG_EXCEPTION << "The data size of aten tensor and mrt tensor should be equal, but got " << src.nbytes() << " and "
                  << dataSize;
  }
  auto device = dst->GetDevice();
  int ret;
  switch (device.type) {
    case mrt::hardware::DeviceType::CPU:
      ret = memcpy_s(dst->DataPtr(), dataSize, src.data_ptr(), dataSize);
      if (ret != EOK) {
        LOG_EXCEPTION << "Failed to copy data from aten tensor to mrt tensor. memcpy_s errorno: " << ret;
      }
      break;
#ifdef ENABLE_TORCH_NPU
    case mrt::hardware::DeviceType::NPU:
      ret = aclrtMemcpyAsync(dst->DataPtr(), dataSize, src.data_ptr(), dataSize, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
      if (ret != ACL_SUCCESS) {
        LOG_EXCEPTION << "Failed to copy data from aten tensor to mrt tensor. aclrtMemcpyAsync errorno: " << ret;
      }
      break;
#endif
    default:
      LOG_EXCEPTION << "Unsupported DeviceType " << GetDeviceNameByType(device.type) << " for memcpy";
  }
}

void UpdateOpOutput(ir::Value *output, const std::vector<at::Tensor> &res, void *stream) {
  CHECK_IF_FAIL(output->IsTuple());
  auto &tuple = output->ToTuple();
  size_t size = tuple->Size();
  if (res.size() != size) {
    LOG_EXCEPTION << "The output size should be equal to " << size << ", but got " << res.size();
  }
  for (size_t i = 0; i < size; ++i) {
    auto out = (*tuple)[i]->ToTensor();
    MemcpyAtenToMrt(out, res[i], stream);
  }
}

void UpdateOpOutput(ir::Value *output, const at::Tensor &res, void *stream) {
  CHECK_IF_FAIL(output->IsTensor());
  auto out = output->ToTensor();
  MemcpyAtenToMrt(out, res, stream);
}
}  // namespace ops
}  // namespace mrt
#endif  // __OPS_UTILS_CUSTOM_ATEN_CONVERT_H__
