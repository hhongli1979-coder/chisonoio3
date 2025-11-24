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
#ifdef ASCEND_CUSTOM_OP
#include "acl/acl.h"
#include "torch_npu/csrc/aten/common/from_blob.h"
#endif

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
#ifdef ASCEND_CUSTOM_OP
    case mrt::hardware::DeviceType::NPU:
      options = options.device(at::Device(at::kPrivateUse1, device.index));
      return at_npu::native::from_blob(const_cast<void *>(tensor->DataPtr()), tensor->Shape(), options);
#endif
    default:
      LOG_EXCEPTION << "Unsupported DeviceType " << GetDeviceNameByType(device.type) << " for conversion to at::Tensor";
  }
}

// Detail namespace containing specialized implementations
namespace detail {
// Primary template for unsupported types
template <typename T>
inline T ExtractValueImpl(const ir::Value *value) {
  LOG_EXCEPTION << "Unsupported type " << typeid(T).name() << " for conversion";
  return T();
}

// Specialized implementations for supported types
template <>
inline at::Tensor ExtractValueImpl<at::Tensor>(const ir::Value *value) {
  return ToAtenTensor(value);
}

template <>
inline int64_t ExtractValueImpl<int64_t>(const ir::Value *value) {
  return value->ToInt();
}

template <>
inline bool ExtractValueImpl<bool>(const ir::Value *value) {
  return value->ToBool();
}

template <>
inline std::string ExtractValueImpl<std::string>(const ir::Value *value) {
  return value->ToString();
}

template <>
inline float ExtractValueImpl<float>(const ir::Value *value) {
  return value->ToFloat();
}

template <>
inline double ExtractValueImpl<double>(const ir::Value *value) {
  return value->ToDouble();
}
}  // namespace detail

// Main ExtractValue function that handles const and reference removal
template <typename T>
inline T ExtractValue(const ir::Value *value) {
  // Remove const and reference qualifiers before dispatching to detail implementation
  using rawType = std::remove_const_t<std::remove_reference_t<T>>;
  return detail::ExtractValueImpl<rawType>(value);
}

void MemcpyAtenToMrt(void *dst, void *src, size_t dataSize, void *stream) {
  if (!dst || !src) {
    return;
  }
#ifdef ASCEND_CUSTOM_OP
  auto ret = aclrtMemcpyAsync(dst, dataSize, src, dataSize, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
  if (ret != ACL_SUCCESS) {
    LOG_EXCEPTION << "Failed to memcpy!";
  }
#else
  (void)std::memcpy(dst, src, dataSize);
#endif
}

template <typename Args, size_t... Is>
inline auto ConvertArgs(const std::vector<const ir::Value *> &args, std::index_sequence<Is...>) {
  return std::make_tuple(ExtractValue<std::tuple_element_t<Is, Args>>(args[Is])...);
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
    auto dataSize = out->Numel() * out->Dtype().GetSize();
    MemcpyAtenToMrt(out->DataPtr(), res[i].data_ptr(), dataSize, stream);
  }
}

void UpdateOpOutput(ir::ValuePtr output, const std::tuple<at::Tensor> &res, void *stream) {
  CHECK_IF_FAIL(output->IsTensor());
  auto out = output->ToTensor();
  auto dataSize = out->Numel() * out->Dtype().GetSize();
  MemcpyAtenToMrt(out->DataPtr(), std::get<0>(res).data_ptr(), dataSize, stream);
}

template <typename Tuple, size_t... Index>
void UpdateOpOutputHelper(ir::TuplePtr output, const Tuple &res, void *stream, std::index_sequence<Index...>) {
  (UpdateOpOutput((*output)[Index], std::get<Index>(res), stream), ...);
}

template <typename... T>
void UpdateOpOutput(ir::Value *output, const std::tuple<T...> &res, void *stream) {
  CHECK_IF_FAIL(output->IsTuple());
  auto &tuple = output->ToTuple();
  size_t size = tuple->Size();
  constexpr size_t tuple_size = sizeof...(T);
  if (tuple_size != size) {
    LOG_EXCEPTION << "The output size should be equal to " << tuple_size << ", but got " << size;
  }
  UpdateOpOutputHelper(tuple, res, stream, std::make_index_sequence<tuple_size>());
}

void UpdateOpOutput(ir::Value *output, const at::Tensor &res, void *stream) {
  CHECK_IF_FAIL(output->IsTensor());
  auto out = output->ToTensor();
  auto dataSize = out->Numel() * out->Dtype().GetSize();
  MemcpyAtenToMrt(out->DataPtr(), res.data_ptr(), dataSize, stream);
}
}  // namespace ops
}  // namespace mrt
#endif  // __OPS_UTILS_CUSTOM_ATEN_CONVERT_H__
