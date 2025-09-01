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

#ifndef __OPS_ASCEND_ACLNN_UTILS_ACLNN_EXECUTOR_H__
#define __OPS_ASCEND_ACLNN_UTILS_ACLNN_EXECUTOR_H__

#include <string>
#include <utility>
#include <memory>
#include <functional>

#include "ops/ascend/aclnn/utils/aclnn_converter.h"
#include "ops/ascend/aclnn/utils/aclnn_deleter.h"
#include "ops/ascend/aclnn/utils/aclnn_hash.h"

namespace mrt {
namespace ops {
inline constexpr const char *kNameGetWorkspaceSize = "GetWorkspaceSize";
using RunOpFunc = int (*)(void *, uint64_t, aclOpExecutor *, const aclrtStream);
class AclnnExecutor {
 public:
  explicit AclnnExecutor(const std::string &&opName) : opName_(std::move(opName)) {}
  ~AclnnExecutor() = default;

  template <typename OpClass, typename... Args>
  void GetWorkspaceSize(uint64_t *workspaceSize, const OpClass *op, const Args &...args) {
    // no cache
    if (capacity_ == 0) {
      GetWorkspaceSizeWithoutCache(workspaceSize, args...);
      return;
    }

    // TODO: with cache but op does not support

    // TODO: with cache and op support cache
    // hashId_ = CalcAclnnHash(opName_, args...);

    LOG_ERROR << "No cache";
  }

  template <typename... Args>
  void GetWorkspaceSizeWithoutCache(uint64_t *workspaceSize, const Args &...args) {
    static const auto getWorkspaceSizeApiName = opName_ + kNameGetWorkspaceSize;
    static const auto getWorkspaceSizeFuncPtr = GET_ACLNN_OP_FUNC(getWorkspaceSizeApiName);

    if (getWorkspaceSizeFuncPtr == nullptr) {
      LOG_EXCEPTION << "Api " << getWorkspaceSizeApiName << " is not in " << kNameOpApiLib;
    }

    auto convertedParams = converter_->Convert(args..., workspaceSize, &opExecutor_);
    static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(convertedParams, getWorkspaceSizeFuncPtr);
    CHECK_IF_NULL(getWorkspaceSizeFunc);
    auto ret = CallOpApiFunc(getWorkspaceSizeFunc, convertedParams);
    if (ret != 0) {
      LOG_EXCEPTION << "Call " << getWorkspaceSizeApiName << " failed";
    }
    // release the params
    deleter_->ReleaseConvertedParams(convertedParams);
  }

  template <typename... Args>
  void LaunchOpWithoutCache(void *workspace, size_t workspaceSize, void *stream, const Args &...args) {
    // convert args and generate aclOpExecutor
    static const auto getWorkspaceSizeApiName = opName_ + kNameGetWorkspaceSize;
    static const auto getWorkspaceSizeFuncPtr = GET_ACLNN_OP_FUNC(getWorkspaceSizeApiName);

    if (getWorkspaceSizeFuncPtr == nullptr) {
      LOG_EXCEPTION << "Api " << getWorkspaceSizeApiName << " is not in " << kNameOpApiLib;
    }
    uint64_t workspaceSizeTmp = 0;
    auto convertedParams = converter_->Convert(args..., &workspaceSizeTmp, &opExecutor_);
    static auto getWorkspaceSizeFunc = ConvertToOpApiFunc(convertedParams, getWorkspaceSizeFuncPtr);
    CHECK_IF_NULL(getWorkspaceSizeFunc);
    auto getWorkspaceSizeRet = CallOpApiFunc(getWorkspaceSizeFunc, convertedParams);
    if (getWorkspaceSizeRet != 0) {
      LOG_EXCEPTION << "Call " << getWorkspaceSizeApiName << " failed";
    }

    // run op
    static const auto opApiFuncPtr = GET_ACLNN_OP_FUNC(opName_);
    if (opApiFuncPtr == nullptr) {
      LOG_EXCEPTION << "Api " << opName_ << " is not in " << kNameOpApiLib;
    }
    auto opApiFunc = reinterpret_cast<RunOpFunc>(opApiFuncPtr);
    auto opApiFuncRet = opApiFunc(workspace, workspaceSize, opExecutor_, stream);
    if (opApiFuncRet != 0) {
      LOG_EXCEPTION << "Call " << opName_ << " failed";
    }

    // release params
    deleter_->ReleaseConvertedParams(convertedParams);
  }

 private:
  std::string opName_;
  static std::unique_ptr<AclnnConverter> converter_;
  static std::unique_ptr<AclnnDeleter> deleter_;
  aclOpExecutor *opExecutor_{nullptr};
  uint64_t hashId_{0};
  size_t capacity_{0};
};

}  // namespace ops
}  // namespace mrt
#endif  // __OPS_ASCEND_ACLNN_UTILS_ACLNN_EXECUTOR_H__
