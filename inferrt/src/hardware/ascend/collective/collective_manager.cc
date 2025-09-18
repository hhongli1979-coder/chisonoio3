#include "hardware/ascend/collective/collective_manager.h"

namespace mrt {
namespace collective {

CollectiveManager::CollectiveManager()
    : globalRankId(0), localRankId(0), globalRankSize(0) {}

CollectiveManager::~CollectiveManager() {}

CollectiveManager &CollectiveManager::Instance() {
  static CollectiveManager instance;
  return instance;
}

bool CollectiveManager::CreateCommunicationGroup(const std::string &groupName,
                                                 const std::vector<uint32_t> &groupRanks, uint32_t groupRank,
                                                 int64_t hcclComm) {
  if (communicationGroups.find(groupName) != communicationGroups.end()) {
    return false;
  }
  communicationGroups[groupName] =
    std::make_shared<AscendCommunicationGroup>(groupName, groupRanks, groupRank, hcclComm);
  return true;
}

bool CollectiveManager::IsGroupExist(const std::string &groupName) { return communicationGroups.find(groupName) != communicationGroups.end(); }


uint32_t CollectiveManager::GetGroupRank(const std::string &groupName) {
  if (communicationGroups.find(groupName) == communicationGroups.end()) {
    LOG_ERROR  << "can not find group for given group name " << groupName;
    return false;
  }
  return communicationGroups[groupName]->group_rank();
}

uint32_t CollectiveManager::GetGroupSize(const std::string &groupName) {
  if (communicationGroups.find(groupName) == communicationGroups.end()) {
    LOG_ERROR  << "can not find group for given group name " << groupName;
    return false;
  }
  return communicationGroups[groupName]->group_size();
}

void CollectiveManager::SetGlobalRankId(uint32_t globalRankId) { this->globalRankId = globalRankId; }

void CollectiveManager::SetGlobalRankSize(uint32_t globalRankSize) { this->globalRankSize = globalRankSize; }

void CollectiveManager::SetLocalRankId(uint32_t localRankId) { this->localRankId = localRankId; }

uint32_t CollectiveManager::global_rank_id() const { return globalRankId; }

uint32_t CollectiveManager::local_rank_id() const { return localRankId; }

uint32_t CollectiveManager::global_rank_size() const { return globalRankSize; }

}  // namespace collective
}  // namespace mrt
