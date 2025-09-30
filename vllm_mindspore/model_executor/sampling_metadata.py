# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/vllm-project/vllm/blob/v0.8.3/vllm/model_executor/sampling_metadata.py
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
MindSpore Sampling Metadata Module

This module provides:
1. SamplingTensors: Core tensor structures for sampling operations
2. TensorConverter: Unified cross-framework tensor conversion utilities  
3. MindSporeSamplingMetadata: MindSpore-compatible metadata wrapper

Key design principles:
- Single responsibility: Each class has a clear, focused purpose
- Unified interfaces: All tensor conversion goes through TensorConverter
- Minimal dependencies: Avoid circular imports
"""

from array import array
from dataclasses import dataclass
from typing import Optional, Dict

import mindspore as ms
import torch
from mindspore import Tensor
from vllm.utils import is_pin_memory_available, make_tensor_with_pad

_SAMPLING_EPS = 1e-5


@dataclass
class SamplingTensors:
    """Tensors for sampling."""

    temperatures: Tensor
    top_ps: Tensor
    top_ks: Tensor
    min_ps: Tensor
    presence_penalties: Tensor
    frequency_penalties: Tensor
    repetition_penalties: Tensor
    prompt_tokens: Tensor
    output_tokens: Tensor

    @classmethod
    def from_lists(
        cls,
        temperatures: list[float],
        top_ps: list[float],
        top_ks: list[int],
        min_ps: list[float],
        presence_penalties: list[float],
        frequency_penalties: list[float],
        repetition_penalties: list[float],
        prompt_tokens: list[array],
        output_tokens: list[array],
        vocab_size: int,
        device,
        dtype,
    ) -> "SamplingTensors":
        # Note that the performance will be very bad without
        # pinned memory.
        pin_memory = is_pin_memory_available()

        do_penalties = prompt_tokens or output_tokens

        if do_penalties:
            prompt_t = make_tensor_with_pad(
                prompt_tokens,
                vocab_size,
                device="cpu",
                dtype=ms.int64,
                pin_memory=pin_memory,
            )
            output_t = make_tensor_with_pad(
                output_tokens,
                vocab_size,
                device="cpu",
                dtype=ms.int64,
                pin_memory=pin_memory,
            )
        else:
            empty_tensor = Tensor(0, dtype=ms.int64)
            prompt_t = empty_tensor
            output_t = empty_tensor

        temperatures_t = Tensor(
            temperatures,
            dtype=dtype,
        )
        top_ps_t = Tensor(
            top_ps,
            dtype=dtype,
        )
        min_ps_t = Tensor(
            min_ps,
            dtype=dtype,
        )
        presence_penalties_t = Tensor(
            presence_penalties,
            dtype=dtype,
        )
        frequency_penalties_t = Tensor(
            frequency_penalties,
            dtype=dtype,
        )
        repetition_penalties_t = Tensor(
            repetition_penalties,
            dtype=dtype,
        )
        top_ks_t = Tensor(
            top_ks,
            dtype=ms.int64,
        )
        # Because the memory is pinned, we can do non-blocking
        # transfer to device.

        # For MindSpore: MindSpore does not support to device now
        return cls(
            temperatures=temperatures_t,
            top_ps=top_ps_t,
            top_ks=top_ks_t,
            min_ps=min_ps_t,
            presence_penalties=presence_penalties_t,
            frequency_penalties=frequency_penalties_t,
            repetition_penalties=repetition_penalties_t,
            prompt_tokens=prompt_t,
            output_tokens=output_t,
        )


class TensorConverter:
    """Unified tensor conversion utilities for cross-framework compatibility."""

    _DTYPE_MAPPING = {
        torch.float32: ms.float32,
        torch.float16: ms.float16,
        torch.bfloat16: ms.bfloat16,
        torch.int32: ms.int32,
        torch.int64: ms.int64,
        torch.bool: ms.bool_,
        torch.uint8: ms.uint8,
    }

    @classmethod
    def ensure_mindspore_tensor(cls, tensor) -> ms.Tensor:
        """
        Unified tensor conversion entry point.
        
        Args:
            tensor: Input tensor (PyTorch, MindSpore, or other types)
            
        Returns:
            ms.Tensor: MindSpore tensor
        """
        if tensor is None:
            return None
            
        if isinstance(tensor, ms.Tensor):
            return tensor
            
        if isinstance(tensor, torch.Tensor):
            return cls.torch_to_mindspore(tensor)
            
        # Handle other types (lists, scalars, etc.)
        try:
            return ms.Tensor(tensor)
        except Exception:
            print(f"Warning: Failed to convert {type(tensor)} to MindSpore tensor, returning original")
            return tensor

    @classmethod
    def torch_to_mindspore(cls, tensor: torch.Tensor) -> ms.Tensor:
        """Convert PyTorch tensor to MindSpore tensor with robust error handling."""
        if tensor is None:
            return None

        if not isinstance(tensor, torch.Tensor):
            return tensor

        try:
            # Handle scalar tensors
            if tensor.numel() == 1:
                return ms.Tensor(tensor.item(), dtype=cls._convert_dtype(tensor.dtype))

            # Convert via numpy for efficiency
            if tensor.is_cuda:
                numpy_array = tensor.detach().cpu().numpy()
            else:
                numpy_array = tensor.detach().numpy()

            ms_tensor = ms.Tensor(numpy_array, dtype=cls._convert_dtype(tensor.dtype))
            return ms_tensor

        except Exception as e:
            # Robust fallback: convert via Python lists
            try:
                if tensor.is_cuda:
                    data = tensor.detach().cpu().tolist()
                else:
                    data = tensor.detach().tolist()
                return ms.Tensor(data, dtype=cls._convert_dtype(tensor.dtype))
            except:
                # Last resort: return original tensor and log warning
                print(f"Warning: Failed to convert tensor {tensor.shape} {tensor.dtype}, using original")
                return tensor

    @classmethod
    def _convert_dtype(cls, torch_dtype: torch.dtype) -> ms.dtype:
        """Convert PyTorch dtype to MindSpore dtype."""
        return cls._DTYPE_MAPPING.get(torch_dtype, ms.float32)

    @classmethod
    def convert_categorized_sample_indices(cls, categorized_indices: dict) -> dict:
        """Convert categorized sample indices from PyTorch to MindSpore."""
        converted_indices = {}
        for sampling_type, indices in categorized_indices.items():
            converted_indices[sampling_type] = TensorConverter.ensure_mindspore_tensor(indices)
        return converted_indices

    @classmethod
    def convert_batch_tensors(cls, *tensors):
        """
        Convert multiple tensors in batch for efficiency.

        Args:
            *tensors: Variable number of tensors to convert

        Returns:
            tuple: Converted MindSpore tensors
        """
        return tuple(TensorConverter.ensure_mindspore_tensor(tensor) for tensor in tensors)


# Enhanced MindSpore Sampling Metadata with proper attribute handling
class MindSporeSamplingMetadata:
    """MindSpore-compatible wrapper for SamplingMetadata with complete tensor conversion."""

    def __init__(self, original_metadata):
        self.original = original_metadata
        self._sampling_tensors = None
        self._converted_cache = {}

    @property
    def seq_groups(self):
        """Pass through sequence groups directly."""
        return self.original.seq_groups

    @property
    def selected_token_indices(self) -> Optional[ms.Tensor]:
        """Convert selected token indices to MindSpore tensor."""
        if 'selected_token_indices' not in self._converted_cache:
            original_indices = getattr(self.original, 'selected_token_indices', None)
            self._converted_cache['selected_token_indices'] = TensorConverter.ensure_mindspore_tensor(original_indices)
        return self._converted_cache['selected_token_indices']

    @property
    def categorized_sample_indices(self) -> dict:
        """Convert categorized sample indices to MindSpore tensors."""
        if 'categorized_sample_indices' not in self._converted_cache:
            original_indices = getattr(self.original, 'categorized_sample_indices', {})
            self._converted_cache['categorized_sample_indices'] = TensorConverter.convert_categorized_sample_indices(original_indices)
        return self._converted_cache['categorized_sample_indices']

    @property
    def num_prompts(self) -> int:
        """Pass through num_prompts."""
        return getattr(self.original, 'num_prompts', 0)

    @property
    def skip_sampler_cpu_output(self) -> bool:
        """Pass through skip_sampler_cpu_output."""
        return getattr(self.original, 'skip_sampler_cpu_output', False)

    @property
    def reuse_sampling_tensors(self) -> bool:
        """Pass through reuse_sampling_tensors."""
        return getattr(self.original, 'reuse_sampling_tensors', False)

    @property
    def sampling_tensors(self):
        """Get MindSpore-compatible sampling tensors."""
        if self._sampling_tensors is None:
            original_tensors = getattr(self.original, 'sampling_tensors', None)
            # Use SamplingTensors directly as it already supports MindSpore
            self._sampling_tensors = original_tensors
        return self._sampling_tensors

    # Pass-through all other attributes
    def __getattr__(self, name):
        return getattr(self.original, name)

    def __repr__(self) -> str:
        return f"MindSporeSamplingMetadata(original={self.original})"


# Convenience functions
def create_mindspore_sampling_metadata(original_metadata) -> MindSporeSamplingMetadata:
    """Create MindSpore-compatible sampling metadata from original."""
    if isinstance(original_metadata, MindSporeSamplingMetadata):
        return original_metadata
    return MindSporeSamplingMetadata(original_metadata)

