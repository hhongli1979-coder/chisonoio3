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
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

@torch.inference_mode()
def determine_available_memory(self) -> int:
    """Profiles the peak memory usage of the model to determine how much 
    memory can be used for KV cache without OOMs.

    The engine will first conduct a profiling of the existing memory usage.
    Then, it calculate the free memory that can be used for KV cache in
    bytes.

    .. tip::
        You may limit the usage of GPU memory
        by adjusting the `gpu_memory_utilization` parameter.
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    _, total_gpu_memory = torch.cuda.mem_get_info()
    # Execute a forward pass with dummy inputs to profile the memory usage
    # of the model.
    self.model_runner.profile_run()

    free_gpu_memory, _ = torch.cuda.mem_get_info()
    # NOTE(woosuk): Here we assume that the other processes using the same
    # GPU did not change their memory usage during the profiling.
    assert self.init_gpu_memory > free_gpu_memory, (
        "Error in memory profiling. "
        f"Initial free memory {self.init_gpu_memory}, current free memory"
        f" {free_gpu_memory}. This happens when the GPU memory was "
        "not properly cleaned up before initializing the vLLM instance.")

    # Get the peak memory allocation recorded by torch
    peak_memory = torch.cuda.memory_stats()["allocated_bytes.all.peak"]

    # Check for any memory left around that may have been allocated on the
    # gpu outside of `torch`. NCCL operations, for example, can use a few
    # GB during a forward pass
    torch.cuda.empty_cache()
    torch_allocated_bytes = torch.cuda.memory_stats(
    )["allocated_bytes.all.current"]
    total_allocated_bytes = torch.cuda.mem_get_info(
    )[1] - torch.cuda.mem_get_info()[0]
    non_torch_allocations = total_allocated_bytes - torch_allocated_bytes
    if non_torch_allocations > 0:
        peak_memory += non_torch_allocations
    available_kv_cache_memory = (
        total_gpu_memory * self.cache_config.gpu_memory_utilization -
        peak_memory)

    return int(available_kv_cache_memory)
