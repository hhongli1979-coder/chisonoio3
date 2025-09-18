#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include <sstream>

#include "hardware/ascend/collective/collective_manager.h"

namespace py = pybind11;
using namespace mrt::collective;

PYBIND11_MODULE(_mrt_collective, mod) {
  (void)py::class_<CollectiveManager>(mod, "CollectiveManager")
    .def_static("instance", &CollectiveManager::Instance, py::return_value_policy::reference)
    .def("create_communication_group", &CollectiveManager::CreateCommunicationGroup)
    .def("is_group_exist", &CollectiveManager::IsGroupExist)
    .def("get_group_rank", &CollectiveManager::GetGroupRank)
    .def("get_group_size", &CollectiveManager::GetGroupSize)
    .def("set_global_rank_id", &CollectiveManager::SetGlobalRankId)
    .def("set_local_rank_id", &CollectiveManager::SetLocalRankId)
    .def("set_global_rank_size", &CollectiveManager::SetGlobalRankSize)
    .def("global_rank_id", &CollectiveManager::global_rank_id)
    .def("local_rank_id", &CollectiveManager::local_rank_id)
    .def("global_rank_size", &CollectiveManager::global_rank_size);
}