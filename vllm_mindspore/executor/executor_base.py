import os
from typing import List

from vllm.model_executor.layers.sampler import SamplerOutput
from vllm.sequence import ExecuteModelRequest, SequenceStage

from vllm_mindspore.mumin.collocator import CollocatorMaster

import logging
logger = logging.getLogger(__name__)

def wrapper_distributed_executor_base_init(fun):
    def new_init(*arg, **kwarg):
        fun(*arg, **kwarg)
        # collocate model
        self=arg[0]
        self.collocator = None
        if os.environ.get("MUMIN_COLLOCATION", False) in ["true", "True", True]:
            self.collocator = CollocatorMaster()
    return new_init

def distributed_execute_model(
        self,
        execute_model_req: ExecuteModelRequest,
) -> List[SamplerOutput]:
    # TODO: unify into collective_rpc

    # MuMIn collocator management
    is_prefill = None
    if self.collocator is not None:
        seq_group_metadata_list = execute_model_req.seq_group_metadata_list
        is_prefill = bool(False)
        for seq_group in seq_group_metadata_list:
            for seqData in seq_group.seq_data.values():
                if seqData.stage == SequenceStage.PREFILL:
                    is_prefill = bool(True)
                    break
            if is_prefill:
                break
        if is_prefill:
            self.collocator.wait_prefill_ready()
        else:
            self.collocator.wait_decode_ready()

    if self.parallel_worker_tasks is None:
        self.parallel_worker_tasks = self._run_workers(
                "start_worker_execution_loop",
                async_run_tensor_parallel_workers_only=True)

    # Only the driver worker returns the sampling results.
    driver_outputs = self._driver_execute_model(execute_model_req)
    assert driver_outputs is not None

    # MuMIn collocator management

    if self.collocator is not None:
        if is_prefill:
            self.collocator.prefill_done()
        else:
            self.collocator.decode_done()
    return driver_outputs
