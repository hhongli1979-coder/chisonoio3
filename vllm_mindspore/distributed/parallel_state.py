import os

from typing import List, Optional, Union
from torch.distributed import Backend

import logging
logger = logging.getLogger(__name__)

def wrapper_group_coordinator_init(fun):
    def new_init(
        self,
        group_ranks: list[list[int]],
        local_rank: int,
        torch_distributed_backend: Union[str, Backend],
        use_device_communicator: bool,
        use_message_queue_broadcaster: bool = False,
        group_name: Optional[str] = None,
    ):
        used_mumin = os.environ.get("MUMIN_COLLOCATION", False)
        used_cpu_comm = os.environ.get("MUMIN_VLLM_CPU_COMM", False)
        if (used_mumin in ["True", "true", True]) or (used_cpu_comm in ["True", "true", True]):
            logger.info("!!! MuMIn activated Force backend= gloo !!!\n     LCCL not available (yet) for torch ProcessGroup")
            fun(self, group_ranks, local_rank, "gloo", use_device_communicator, use_message_queue_broadcaster, group_name)
        else:
            fun(self, group_ranks, local_rank, torch_distributed_backend, use_device_communicator, use_message_queue_broadcaster, group_name)
    return new_init
