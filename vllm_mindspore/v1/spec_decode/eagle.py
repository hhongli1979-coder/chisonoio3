# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/v1/spec_decode/eagle.py
#
# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright 2024-2025 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
EAGLE (Extrapolation Algorithm for Greater Language-model Efficiency)
implementation for vLLM-MindSpore.

This module provides the EAGLE speculative decoding functionality,
adapted to work with MindSpore backend.
"""

from typing import Optional

import torch
from vllm.config import VllmConfig
from vllm.v1.spec_decode.eagle import (EAGLEModelRunner as VllmEAGLEModelRunner,
                                        EAGLEWorker as VllmEAGLEWorker)

from vllm_mindspore.v1.attention.backends.ms_attn import CommonAttentionMetadata


class EAGLEModelRunner(VllmEAGLEModelRunner):
    """
    EAGLE model runner for MindSpore backend.
    
    This class adapts the vLLM EAGLE model runner to work with MindSpore,
    handling the attention metadata and tensor operations specific to
    MindSpore.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        is_draft_model: bool = False,
    ):
        """Initialize the EAGLE model runner for MindSpore."""
        super().__init__(vllm_config, device, is_draft_model)
        # Additional MindSpore-specific initialization can be added here

    def _prepare_common_attention_metadata(
        self,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> CommonAttentionMetadata:
        """
        Prepare common attention metadata for MindSpore backend.
        
        This method adapts the attention metadata to MindSpore's tensor format.
        
        Args:
            query_start_loc: Starting location of each query sequence.
            seq_lens: Length of each sequence.
            
        Returns:
            CommonAttentionMetadata object compatible with MindSpore.
        """
        # Convert torch tensors to MindSpore if needed
        # For initial implementation, we keep the original logic
        # and rely on msadapter for tensor compatibility
        return CommonAttentionMetadata(
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
        )


class EAGLEWorker(VllmEAGLEWorker):
    """
    EAGLE worker for MindSpore backend.
    
    This class manages the EAGLE speculative decoding workflow,
    coordinating between the draft model and target model with
    MindSpore backend support.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
    ):
        """Initialize the EAGLE worker for MindSpore."""
        super().__init__(
            vllm_config,
            local_rank,
            rank,
            distributed_init_method,
        )
        # Additional MindSpore-specific initialization can be added here

    def get_model_runner_cls(self):
        """Return the EAGLE model runner class for MindSpore."""
        return EAGLEModelRunner


def get_eagle_model_runner(
    vllm_config: VllmConfig,
    device: torch.device,
    is_draft_model: bool = False,
) -> Optional[EAGLEModelRunner]:
    """
    Factory function to create an EAGLE model runner.
    
    Args:
        vllm_config: vLLM configuration object.
        device: Device to run the model on.
        is_draft_model: Whether this is a draft model or target model.
        
    Returns:
        EAGLEModelRunner instance if EAGLE is enabled, None otherwise.
    """
    if vllm_config.speculative_config is None:
        return None
    
    method = vllm_config.speculative_config.get("method", "")
    if method not in ("eagle", "eagle3"):
        return None
    
    return EAGLEModelRunner(vllm_config, device, is_draft_model)
