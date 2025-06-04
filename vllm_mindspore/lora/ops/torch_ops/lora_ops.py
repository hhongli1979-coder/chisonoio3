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
from mindspore import mint
import mindspore as ms

def einsum_ms(inputs, selected_loras):
    # mint.einsum("bi, boi -> bo", inputs, selected_loras)
    selected_loras = mint.transpose(selected_loras, 1, 2)
    outputs = mint.matmul(inputs.unsqueeze(1), selected_loras).squeeze(1)
    return outputs


def sgmv_expand(inputs: torch.Tensor,
                lora_b_weights: torch.Tensor,
                output_tensor: torch.Tensor,
                b_seq_start_loc: torch.Tensor,
                seq_len_tensor: torch.Tensor,
                lora_indices_tensor: torch.Tensor,
                batches: int,
                max_seq_length: int,
                token_nums: int,
                add_inputs: bool = False):
    exploded_indices = mint.repeat_interleave(lora_indices_tensor,
                                              seq_len_tensor)

    return bgmv_expand(inputs, lora_b_weights, output_tensor, exploded_indices,
                add_inputs)


def bgmv_expand(inputs: torch.Tensor,
                lora_b_weights: torch.Tensor,
                output_tensor: torch.Tensor,
                lora_indices_tensor: torch.Tensor,
                add_inputs: bool = True):
    selected_loras = lora_b_weights[lora_indices_tensor].astype(output_tensor.dtype)
    inputs = inputs.astype(output_tensor.dtype)
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(1)
    outputs = einsum_ms(inputs, selected_loras)
    limit = output_tensor.shape[0]
    out_type = output_tensor.dtype
    outputs = outputs.astype(ms.float32)
    output_tensor = output_tensor.astype(ms.float32)
    if outputs.shape[0] == 1 and output_tensor.shape[0] != 1:
        limit = 1
    if add_inputs:
        output_tensor[:, :outputs.shape[1]] += outputs[:limit, :]
    else:
        output_tensor[:, :outputs.shape[1]] = outputs[:limit, :]
    return output_tensor.astype(out_type)


def sgmv_shrink(
    inputs: torch.Tensor,
    lora_a_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    scaling: float,
):  
    exploded_indices = mint.repeat_interleave(lora_indices_tensor,
                                              seq_len_tensor)
    return bgmv_shrink(inputs, lora_a_weights, output_tensor, exploded_indices,
                scaling)


def bgmv_shrink(inputs: torch.Tensor,
                lora_b_weights: torch.Tensor,
                output_tensor: torch.Tensor,
                lora_indices_tensor: torch.Tensor,
                scaling: float = 1.0):
    selected_loras = lora_b_weights[lora_indices_tensor].astype(output_tensor.dtype)
    inputs = inputs.astype(output_tensor.dtype)
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(1)
    outputs = einsum_ms(inputs, selected_loras)
    out_type = output_tensor.dtype
    outputs = outputs.astype(ms.float32)
    output_tensor = output_tensor.astype(ms.float32)
    output_tensor[:, :outputs.shape[1]] = scaling * outputs[:]
    return output_tensor.astype(out_type)


def sgmv_expand_slice(inputs: torch.Tensor,
                      lora_b_weights: torch.Tensor,
                      output_tensor: torch.Tensor,
                      b_seq_start_loc: torch.Tensor,
                      seq_len_tensor: torch.Tensor,
                      lora_indices_tensor: torch.Tensor,
                      batches: int,
                      max_seq_length: int,
                      token_nums: int,
                      slice_offset: int,
                      slice_size: int,
                      add_inputs: bool = False):
    exploded_indices = mint.repeat_interleave(lora_indices_tensor,
                                               seq_len_tensor)

    return bgmv_expand_slice(inputs, lora_b_weights, output_tensor, exploded_indices,
                      slice_offset, slice_size, add_inputs)


def bgmv_expand_slice(inputs: torch.Tensor,
                      lora_b_weights: torch.Tensor,
                      output_tensor: torch.Tensor,
                      lora_indices_tensor: torch.Tensor,
                      slice_offset: int,
                      slice_size: int,
                      add_inputs: bool = True):
    selected_loras = lora_b_weights[lora_indices_tensor].astype(output_tensor.dtype)
    inputs = inputs.astype(output_tensor.dtype)
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(1)
    outputs = einsum_ms(inputs, selected_loras)
    out_type = output_tensor.dtype
    outputs = outputs.astype(ms.float32)
    output_tensor = output_tensor.astype(ms.float32)
    if add_inputs:
        output_tensor[:, slice_offset:slice_offset + slice_size] += outputs[:]
    else:
        output_tensor[:, slice_offset:slice_offset + slice_size] = outputs[:]
    return output_tensor.astype(out_type)