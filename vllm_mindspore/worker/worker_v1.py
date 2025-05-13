#!/usr/bin/env python3
# encoding: utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
import gc
from typing import Dict, List

import torch

from vllm.logger import init_logger
from vllm.v1.utils import bind_kv_cache
from vllm.v1.kv_cache_interface import FullAttentionSpec

from vllm_ascend.platform import NPUPlatform

logger = init_logger(__name__)

@torch.inference_mode()
def determine_available_memory(self) -> int:
    # kv_caches: Dict[str, torch.Tensor] = {}
    # kv_cache_spec = self.model_runner.get_kv_cache_spec()
    # for layer_name, layer_spec in kv_cache_spec.items():
    #     if isinstance(layer_spec, FullAttentionSpec):
    #         # Use an empty tensor instead of `None`` to force Dynamo to pass
    #         # it by reference, rather by specializing on the value ``None``.
    #         npu_k_cache = torch.zeros([0, 0, 0, 0],
    #                                     dtype=layer_spec.dtype,
    #                                     device=self.device)
    #         npu_v_cache = torch.zeros([0, 0, 0, 0],
    #                                     dtype=layer_spec.dtype,
    #                                     device=self.device)
    #         kv_caches[layer_name] = (npu_k_cache, npu_v_cache)
    #     else:
    #         raise NotImplementedError

    # runner_kv_caches: List[torch.Tensor] = []
    # bind_kv_cache(
    #     kv_caches,
    #     self.vllm_config.compilation_config.static_forward_context,
    #     runner_kv_caches)

    # Profile the memory usage of the model and get the maximum number of
    # cache blocks that can be allocated with the remaining free memory.
    NPUPlatform.empty_cache()

    # Execute a forward pass with dummy inputs to profile the memory usage
    # of the model.
    self.model_runner.profile_run()

    # Calculate the number of blocks that can be allocated with the
    # profiled peak memory.
    free_npu_memory, total_npu_memory = NPUPlatform.mem_get_info()
    # NOTE(woosuk): Here we assume that the other processes using the same
    # GPU did not change their memory usage during the profiling.
    peak_memory = self.init_npu_memory - free_npu_memory
    assert peak_memory > 0, (
        "Error in memory profiling. "
        f"Initial free memory {self.init_npu_memory}, current free memory"
        f" {free_npu_memory}. This happens when the NPU memory was "
        "not properly cleaned up before initializing the vLLM instance.")

    gc.collect()
    # TODO: don`t need impl this func after empty_cache in
    # Worker.determine_num_available_blocks() unified`
    NPUPlatform.empty_cache()
    usable_memory_size = total_npu_memory * self.cache_config.gpu_memory_utilization - peak_memory
    npu_kv_cache_bytes = max(usable_memory_size, 0)
    logger.info(
        f"Available memory: {usable_memory_size}, total memory: {total_npu_memory}"
    )
    return int(npu_kv_cache_bytes)
