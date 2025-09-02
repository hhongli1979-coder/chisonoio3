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

#ifndef INFERRT_SRC_HARDWARE_ASCEND_COLLECTIVE_ASCEND_COMMUNICATION_GROUP_H_
#define INFERRT_SRC_HARDWARE_ASCEND_COLLECTIVE_ASCEND_COMMUNICATION_GROUP_H_

#include <string>
#include <vector>
#include <memory>
#include "hccl/hccl.h"

namespace mrt {
namespace collective {

class AscendCommunicationGroup {
 public:
  explicit AscendCommunicationGroup(const std::string &name, const std::vector<uint32_t> &groupRanks,
                                    uint32_t groupRank, int64_t hcclComm);

  ~AscendCommunicationGroup() = default;

  const HcclComm &hccl_communicator() const;

  const std::string& group_name() const;
  const std::vector<uint32_t>& group_ranks() const;
  uint32_t group_rank() const;
  uint32_t group_size() const;

 private:
  std::string groupName;
  std::vector<uint32_t> groupRanks;
  uint32_t groupRank;
  HcclComm comm;
};

using AscendCommunicationGroupPtr = std::shared_ptr<AscendCommunicationGroup>;
}  // namespace collective
}  // namespace mrt

#endif  // INFERRT_SRC_HARDWARE_ASCEND_COLLECTIVE_ASCEND_COMMUNICATION_GROUP_H_
