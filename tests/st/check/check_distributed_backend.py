import os
from typing import List

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d
from torch._C._distributed_c10d import _resolve_process_group

from _mrt_collective import CollectiveManager
from mrt.torch import backend


BACKEND_HCCL = "hccl"
def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = os.getenv('MASTER_ADDR', 'localhost')
    os.environ['MASTER_PORT'] = os.getenv('MASTER_PORT', '6689')
    
    os.environ['WORLD_SIZE'] = str(world_size)
    os.environ['RANK'] = str(rank)
    os.environ['RANK_ID'] = str(rank)
    
    dist.init_process_group(
        BACKEND_HCCL,
        rank=rank,
        world_size=world_size,
        init_method='env://'
    )


def cleanup():
    dist.destroy_process_group()


def check_allgather_info(ptd, rank_size, local_output, *args):
    pg = _resolve_process_group(ptd)
    rank = dist.get_rank() if dist.is_initialized() else 0
    local_rank = int(os.getenv('LOCAL_RANK', "0"))
    world_size = dist.get_world_size()

    group_rank = dist.get_rank(pg)
    rank_list = dist.get_process_group_ranks(pg)
    group_size = dist.get_world_size(pg)

    hccl_comm_handle = pg._get_backend(torch.device('npu')).get_hccl_comm(rank)

    CollectiveManager.instance().set_global_rank_id(rank)
    CollectiveManager.instance().set_local_rank_id(local_rank)
    CollectiveManager.instance().set_global_rank_size(world_size)
    CollectiveManager.instance().create_communication_group(f"{ptd}", rank_list, group_rank, hccl_comm_handle)
    group_rank_id = CollectiveManager.instance().get_group_rank(f"{ptd}")
    group_rank_size = CollectiveManager.instance().get_group_size(f"{ptd}")

    assert CollectiveManager.instance().global_rank_id() == rank, f"got global_rank_id {CollectiveManager.instance().global_rank_id()}, but expected {rank}"
    assert CollectiveManager.instance().local_rank_id() == int(local_rank), f"got local_rank_id {CollectiveManager.instance().local_rank_id()}, but expected {local_rank}"
    assert CollectiveManager.instance().global_rank_size() == world_size, f"got global_rank_size {CollectiveManager.instance().global_rank_size()}, but expected {world_size}"
    assert group_rank_id == group_rank
    assert group_rank_size == group_size

    return args


def my_custom_backend(gm: torch.fx.GraphModule, example_inputs: List[torch.Tensor]):
    rank = dist.get_rank() if dist.is_initialized() else 0
    
    print(f"\n{'='*50}")
    print(f"Rank {rank}: 进入自定义后端")
    print(f"{'='*50}")
    
    # 1. 分析 FX 图
    print(f"\nRank {rank}: 原始 FX Graph:")
    print(f"{'-'*30}")
    print(gm.graph)

    nodes_to_process = []
    for node in gm.graph.nodes:
        if (hasattr(node, 'target') and 
            hasattr(node.target, '__name__') and 
            'all_gather_into_tensor' in node.target.__name__):
            nodes_to_process.append(node)
    
    for node in nodes_to_process:
        # extract allgather params (local_output, group_name, rank_size)
        if len(node.args) >= 3:
            local_output = node.args[0]
            rank_size_arg = node.args[1]
            ptd_arg = node.args[2]
            
            # insert print node before allgather node
            with gm.graph.inserting_before(node):
                print_node = gm.graph.call_function(
                    check_allgather_info, 
                    args=(ptd_arg, rank_size_arg, local_output)
                )
                
    gm.recompile()
    return gm.forward


class SimpleNetwork(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x, gathered, pg=None):
        local_output = x + 5
        # dist.all_gather(gathered, local_output, group=pg)
        dist.all_gather(gathered, local_output)
        return gathered


def train(rank, world_size):

    setup(rank, world_size)
    
    rank = dist.get_rank() if dist.is_initialized() else 0

    model = SimpleNetwork().npu()
    example_input = torch.tensor([1,2]).npu() * (rank+1) * 10

    # pg12 = dist.new_group(ranks=[1,2], backend=BACKEND_HCCL)
    # pg03 = dist.new_group(ranks=[0,3], backend=BACKEND_HCCL)
    # pg4567 = dist.new_group(ranks=[4,5,6,7], backend=BACKEND_HCCL)

    # ptd_arg = pg.group_name
    # print(f"rank {rank} group name is {ptd_arg}")
    # pg = _resolve_process_group(ptd_arg)

    # world_size = dist.get_world_size(pg)
    # gathered = [torch.zeros_like(example_input) for _ in range(world_size)]

    compiled_model = torch.compile(
        model,
        backend=backend,
        # backend=my_custom_backend,
        fullgraph=True,
    )
    world_size = dist.get_world_size()
    print(f"rank {rank} world size {world_size}")
    gathered = [torch.zeros_like(example_input) for _ in range(world_size)]
    output = compiled_model(example_input, gathered)

    # if rank in [1,2]:
    #     ptd_arg = pg12.group_name
    #     # world_size = dist.get_world_size(pg12)
    #     world_size = dist.get_world_size()
    #     print(f"rank {rank} group name is {ptd_arg}  world size {world_size}")

    #     gathered = [torch.zeros_like(example_input) for _ in range(world_size)]
    #     output = compiled_model(example_input, gathered, pg12)
    # if rank in [0,3]:
    #     ptd_arg = pg03.group_name
    #     # world_size = dist.get_world_size(pg03)
    #     world_size = dist.get_world_size()
    #     print(f"rank {rank} group name is {ptd_arg}  world size {world_size}")
    #     gathered = [torch.zeros_like(example_input) for _ in range(world_size)]
    #     output = compiled_model(example_input, gathered, pg03)
    # if rank in [4,5,6,7]:
    #     ptd_arg = pg4567.group_name
    #     # world_size = dist.get_world_size(pg4567)
    #     world_size = dist.get_world_size()
    #     print(f"rank {rank} group name is {ptd_arg} world size {world_size}")

    #     gathered = [torch.zeros_like(example_input) for _ in range(world_size)]
    #     output = compiled_model(example_input, gathered, pg4567)


    print(f"rank {rank} world size {world_size} output is {output}")
    dist.destroy_process_group()

if __name__ == "__main__":
    rank = int(os.getenv('RANK', '0'))
    world_size = int(os.getenv('WORLD_SIZE', '1'))
    local_rank = int(os.getenv('LOCAL_RANK', '0'))

    torch.npu.set_device(local_rank)
    train(rank, world_size)
