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

#include "ascend_communication_group.h"
namespace mrt {
namespace collective {
AscendCommunicationGroup::AscendCommunicationGroup(const std::string &name, const std::vector<uint32_t> &groupRanks,
                                                   uint32_t groupRank, int64_t hcclComm)
    : groupName(name), groupRanks(groupRanks), groupRank(groupRank) {
  comm = reinterpret_cast<HcclComm>(static_cast<intptr_t>(hcclComm));
}

const HcclComm &AscendCommunicationGroup::hccl_communicator() const { return comm; }

const std::string &AscendCommunicationGroup::group_name() const { return groupName; }

const std::vector<uint32_t> &AscendCommunicationGroup::group_ranks() const { return groupRanks; }

uint32_t AscendCommunicationGroup::group_size() const { return static_cast<uint32_t>(groupRanks.size()); }

uint32_t AscendCommunicationGroup::group_rank() const { return static_cast<uint32_t>(groupRank); }

}  // namespace collective
}  // namespace mrt
