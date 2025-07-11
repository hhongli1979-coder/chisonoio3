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
from vllm_ascend.ascend_config import get_ascend_config

logger = init_logger(__name__)

def determine_available_memory(self) -> int:
    # Profile the memory usage of the model and get the maximum number of
    # cache blocks that can be allocated with the remaining free memory.
    NPUPlatform.clear_npu_memory()

    # Execute a forward pass with dummy inputs to profile the memory usage
    # of the model.
    _, total_npu_memory = NPUPlatform.mem_get_info()
    self.model_runner.profile_run()

    # Calculate the number of blocks that can be allocated with the
    # profiled peak memory.
    free_npu_memory, _ = NPUPlatform.mem_get_info()
    # NOTE(woosuk): Here we assume that the other processes using the same
    # GPU did not change their memory usage during the profiling.
    assert self.init_npu_memory > free_npu_memory, (
        "Error in memory profiling. "
        f"Initial free memory {self.init_npu_memory}, current free memory"
        f" {free_npu_memory}. This happens when the NPU memory was "
        "not properly cleaned up before initializing the vLLM instance.")

    # Get the peak memory allocation recorded by torch
    peak_memory = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
    # TODO: don`t need impl this func after empty_cache in
    # Worker.determine_num_available_blocks() unified`
    NPUPlatform.empty_cache()
    torch_allocated_bytes = torch.cuda.memory_stats(
    )["allocated_bytes.all.current"]
    total_allocated_bytes = torch.cuda.mem_get_info(
    )[1] - torch.cuda.mem_get_info()[0]
    non_torch_allocations = total_allocated_bytes - torch_allocated_bytes
    if non_torch_allocations > 0:
        peak_memory += non_torch_allocations
    available_kv_cache_memory = int(
        total_npu_memory * self.cache_config.gpu_memory_utilization -
        peak_memory)
    available_kv_cache_memory = int(max(available_kv_cache_memory, 0))
    logger.info(
        f"Available memory: {available_kv_cache_memory}, total memory: {total_npu_memory}"
    )
    if get_ascend_config().torchair_graph_config.enabled:
        raise RuntimeError(
            "The torchair graph is enabled, but the vLLM does not support "
            "the torchair graph yet. Please disable the torchair graph in "
            "the vLLM configuration file.")

    return available_kv_cache_memory
