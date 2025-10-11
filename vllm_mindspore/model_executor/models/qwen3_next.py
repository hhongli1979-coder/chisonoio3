# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_moe.py
#
# Copyright 2025 Huawei Technologites Co., Ltd
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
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
"""Inference-only Qwen3MoE model compatible with HuggingFace weights."""
import collections
import numpy as np
from collections.abc import Iterable
from itertools import repeat
from typing import Any, Optional, Union

import mindspore as ms
from mindspore import nn, mint, ops, Tensor, Parameter
from mindspore import dtype as mstype
from mindspore.common.initializer import initializer, One
from transformers import PretrainedConfig
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.interfaces import HasInnerState
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import IntermediateTensors

from vllm_mindspore.model_executor.layers.layernorm import RMSNorm
from vllm_mindspore.model_executor.layers.linear import (
    ColumnParallelLinear, RowParallelLinear, QKVParallelLinear)
from vllm_mindspore.model_executor.layers.logits_processor import (
    LogitsProcessor)
from vllm_mindspore.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead, VocabParallelEmbedding)
from vllm_mindspore.model_executor.models.interfaces import SupportesMoeDpTp
from vllm_mindspore.model_executor.models.model_base import NativeModel
from vllm_mindspore.model_executor.models.mf_models.qwen3_next_cache import \
    Qwen3NextCacheManager, Qwen3NextCacheParams
from vllm_mindspore.model_executor.models.utils import (
    extract_layer_index,  make_empty_intermediate_tensors_factory,
    make_layers, maybe_prefix)
from vllm_mindspore.model_executor.models.qwen3_moe import Qwen3MoeAttention, \
    Qwen3MoeSparseMoeBlock, Qwen3MoeMLP, Qwen3MoeModel
from vllm_mindspore.model_executor.utils import get_model_context

from vllm_mindspore.model_executor.models.triton_kernels import fused_gdn_gating, \
    fused_sigmoid_gating_delta_rule_update_npu, fused_recurrent_gated_delta_rule_fwd

logger = init_logger(__name__)


FusedRMSNormGated = None
causal_conv1d_fn = None
causal_conv1d_update = None
chunk_gated_delta_rule = None
fused_recurrent_gated_delta_rule = None

class Conv1d(nn.Cell):
    r"""Applies a 1D convolution over an input signal composed of several input
    planes.

    In the simplest case, the output value of the layer with input size
    :math:`(N, C_{\text{in}}, L)` and output :math:`(N, C_{\text{out}}, L_{\text{out}})` can be
    precisely described as:

    .. math::
        \text{out}(N_i, C_{\text{out}_j}) = \text{bias}(C_{\text{out}_j}) +
        \sum_{k = 0}^{C_{in} - 1} \text{weight}(C_{\text{out}_j}, k)
        \star \text{input}(N_i, k)

    where :math:`\star` is the valid `cross-correlation`_ operator,
    :math:`N` is a batch size, :math:`C` denotes a number of channels,
    :math:`L` is a length of signal sequence.
    """
    __constants__ = ['stride', 'padding', 'dilation', 'groups',
                     'padding_mode', 'output_padding', 'in_channels',
                     'out_channels', 'kernel_size']
    __annotations__ = {'bias': Optional[Tensor]}

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode='zeros',
        dtype=None
    ) -> None:
        super().__init__()
        def _ntuple(n):
            def parse(x):
                if isinstance(x, collections.abc.Iterable):
                    return tuple(x)
                return tuple(repeat(x, n))

            return parse

        _single = _ntuple(1)

        def _reverse_repeat_tuple(t, n):
            r"""Reverse the order of `t` and repeat each element for `n` times.

            This can be used to translate padding arg used by Conv and Pooling modules
            to the ones used by `F.pad`.
            """
            return tuple(x for x in reversed(t) for _ in range(n))

        kernel_size = _single(kernel_size)
        stride = _single(stride)
        padding = padding if isinstance(padding, str) else _single(padding)
        dilation = _single(dilation)
        output_padding = _single(0)
        if groups <= 0:
            raise ValueError('groups must be a positive integer')
        if in_channels % groups != 0:
            raise ValueError('in_channels must be divisible by groups')
        if out_channels % groups != 0:
            raise ValueError('out_channels must be divisible by groups')
        valid_padding_strings = {'same', 'valid'}
        if isinstance(padding, str):
            if padding not in valid_padding_strings:
                raise ValueError(
                    f"Invalid padding string {padding!r}, should be one of {valid_padding_strings}")
            if padding == 'same' and any(s != 1 for s in stride):
                raise ValueError("padding='same' is not supported for strided convolutions")

        valid_padding_modes = {'zeros', 'reflect', 'replicate', 'circular'}
        if padding_mode not in valid_padding_modes:
            raise ValueError(f"padding_mode must be one of {valid_padding_modes}, but got padding_mode='{padding_mode}'")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.output_padding = output_padding
        self.groups = groups
        self.padding_mode = padding_mode
        if isinstance(self.padding, str):
            self._reversed_padding_repeated_twice = [0, 0] * len(kernel_size)
            if padding == 'same':
                for d, k, i in zip(dilation, kernel_size,
                                   range(len(kernel_size) - 1, -1, -1)):
                    total_padding = d * (k - 1)
                    left_pad = total_padding // 2
                    self._reversed_padding_repeated_twice[2 * i] = left_pad
                    self._reversed_padding_repeated_twice[2 * i + 1] = (
                        total_padding - left_pad)
        else:
            self._reversed_padding_repeated_twice = _reverse_repeat_tuple(self.padding, 2)
        self.weight = Parameter(mint.empty(
            (out_channels, in_channels // groups, *kernel_size), dtype=dtype))

        self.bias = None
        if bias:
            self.bias = Parameter(mint.empty(out_channels, dtype=dtype))

        pad_mode = 'valid'
        pad = padding
        if isinstance(padding, tuple):
            if padding[0] != 0:
                pad_mode = 'pad'
            pad = (0, 0, padding[0], padding[0])
        elif isinstance(padding, int):
            if padding != 0:
                pad_mode = 'pad'
            pad = (0, 0) + (padding,) * 2
        if not isinstance(padding, (int, tuple)):
            pad_mode = padding
            pad = (0,) * 4

        if self.padding_mode != 'zeros':
            pad_mode = 'valid'
            pad = (0,) * 4
        self.conv2d = ops.Conv2D(out_channel=self.out_channels,
                                kernel_size=(1,) + self.kernel_size,
                                mode=1,
                                pad_mode=pad_mode,
                                pad=pad,
                                stride=(1,) + self.stride,
                                dilation=(1,) + self.dilation,
                                group=self.groups)

    def construct(self, input):
        if self.padding_mode != 'zeros':
            input = mint.nn.functional.pad(input, self._reversed_padding_repeated_twice, mode=self.padding_mode)
        input = input.expand_dims(2)
        output = self.conv2d(input, self.weight.expand_dims(2))

        if self.bias is not None:
            output = ops.bias_add(output, self.bias)

        output = output.squeeze(2)
        return output

class Qwen3NextRMSNorm(RMSNorm):
    def __init__(
            self,
            hidden_size: int,
            eps: float = 1e-6,
    ):
        super().__init__(
            hidden_size=hidden_size,
            eps=eps,
        )
        self.cast = ops.Cast()

    def construct(self, x, residual: Optional[Tensor] = None):
        """Forward of RMSNormGated."""
        original_type = x.dtype
        x = self.cast(x, mstype.float32)
        weight = 1.0 + self.weight.astype(mstype.float32)
        if residual is not None:
            residual = self.cast(residual, mstype.float32)
            output, _, residual = self.add_rms_norm(x, residual, weight, self.eps)
            return self.cast(output, original_type), self.cast(residual, original_type)
        output = self.rms_norm(x, weight)[0]
        return self.cast(output, original_type)

class RMSNormGated(RMSNorm):
    def __init__(
            self,
            hidden_size: int,
            eps: float = 1e-6,
    ):
        super().__init__(
            hidden_size=hidden_size,
            eps=eps,
        )

    def construct(self, x, gate=None):
        """Forward of RMSNormGated."""
        output = self.rms_norm(x, self.weight)[0]
        output = output * mint.nn.functional.silu(gate)
        return output

def mint_causal_conv1d_update(
        hidden_states,
        conv_state,
        weight,
        bias=None,
        activation=None,
):
    """
    MindSpore mint implementation of mint_causal_conv1d_update function.
    """
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]

    hidden_states_new = mint.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    # ops.assign(conv_state, hidden_states_new[:, :, -state_len:])
    conv_state = hidden_states_new[:, :, -state_len:]
    # Use MindSpore's ops.conv1d function
    # weight needs to be expanded for grouped convolution
    weight_expanded = weight.unsqueeze(1)  # Shape: (hidden_size, 1, kernel_size)

    out = ops.conv1d(hidden_states_new, weight_expanded, bias, groups=hidden_size, padding=0, stride=1)

    # Apply SiLU activation and extract last seq_len outputs
    out = mint.nn.functional.silu(out[:, :, -seq_len:])
    out = out.to(hidden_states.dtype)
    return out, conv_state


def mint_chunk_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        chunk_size=64,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
):
    """
    MindSpore mint implementation of torch_chunk_gated_delta_rule function.
    """
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = mint.nn.functional.normalize(query, p=2.0, dim=-1)
        key = mint.nn.functional.normalize(key, p=2.0, dim=-1)

    # Convert tensors to float32 and transpose
    query = mint.transpose(query, 1, 2).to(ms.float32)
    key = mint.transpose(key, 1, 2).to(ms.float32)
    value = mint.transpose(value, 1, 2).to(ms.float32)
    beta = mint.transpose(beta, 1, 2).to(ms.float32)
    g = mint.transpose(g, 1, 2).to(ms.float32)

    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - num_heads % chunk_size) % chunk_size

    # Padding operations - MindSpore pad format: flattened tuple for all dimensions
    # For query/key/value: pad num_heads dimension (dim=2), format: (dim0_left, dim0_right, dim1_left, dim1_right, dim2_left, dim2_right, dim3_left, dim3_right)
    query = mint.nn.functional.pad(query, (0, 0, 0, pad_size))
    key = mint.nn.functional.pad(key, (0, 0, 0, pad_size))
    value = mint.nn.functional.pad(value, (0, 0, 0, pad_size))
    beta = mint.nn.functional.pad(beta, (0, pad_size))
    g = mint.nn.functional.pad(g, (0, pad_size))

    tot_heads = num_heads + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    # reshape to chunks
    query = query.reshape(query.shape[0], query.shape[1], -1, chunk_size, query.shape[-1])
    key = key.reshape(key.shape[0], key.shape[1], -1, chunk_size, key.shape[-1])
    value = value.reshape(value.shape[0], value.shape[1], -1, chunk_size, value.shape[-1])
    k_beta = k_beta.reshape(k_beta.shape[0], k_beta.shape[1], -1, chunk_size, k_beta.shape[-1])
    v_beta = v_beta.reshape(v_beta.shape[0], v_beta.shape[1], -1, chunk_size, v_beta.shape[-1])
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)

    # Create upper triangular mask
    mask = mint.triu(mint.ones((chunk_size, chunk_size)), diagonal=0).astype(ms.bool_)

    # Chunk decay
    g = ops.cumsum(g, axis=-1)
    g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)
    decay_mask = ops.exp(mint.tril(g_diff)).astype(ms.float32)
    decay_mask = mint.tril(decay_mask)

    # Attention computation
    key_T = mint.transpose(key, -1, -2)
    attn_base = mint.matmul(k_beta, key_T) * decay_mask
    attn = -attn_base.masked_fill(mask, 0)

    # Sequential attention update
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn_update = mint.sum(row.unsqueeze(-1) * sub, dim=-2)
        attn[..., i, :i] = row + attn_update

    # Add identity matrix
    eye = mint.eye(chunk_size, dtype=attn.dtype)
    attn = attn + eye

    value = mint.matmul(attn, v_beta)
    g_exp = ops.exp(g).unsqueeze(-1)
    k_cumdecay = mint.matmul(attn, k_beta * g_exp)

    # Initialize recurrent state
    if initial_state is None:
        last_recurrent_state = mint.zeros((batch_size, sequence_length, k_head_dim, v_head_dim))
        last_recurrent_state = last_recurrent_state.to(value.dtype)
    else:
        last_recurrent_state = initial_state.astype(value.dtype)

    core_attn_out = mint.zeros_like(value)
    mask = mint.triu(mint.ones((chunk_size, chunk_size)), diagonal=1).astype(ms.bool_)

    # Process each chunk
    for i in range(0, tot_heads // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]

        # Attention within chunk
        q_k_T = mint.matmul(q_i, mint.transpose(k_i, -1, -2))
        attn = (q_k_T * decay_mask[:, :, i]).masked_fill_(mask, 0)

        # Cross-chunk interaction
        v_prime = mint.matmul(k_cumdecay[:, :, i], last_recurrent_state)
        v_new = v_i - v_prime

        g_exp_chunk = ops.exp(g[:, :, i, :, None])
        attn_inter = mint.matmul(q_i * g_exp_chunk, last_recurrent_state)
        core_attn_out[:, :, i] = attn_inter + mint.matmul(attn, v_new)

        # Update recurrent state
        g_last_exp = ops.exp(g[:, :, i, -1, None, None])
        g_diff_exp = ops.exp(g[:, :, i, -1, None] - g[:, :, i])
        k_weighted = k_i * g_diff_exp[..., None]
        k_weighted_T = mint.transpose(k_weighted, -1, -2)
        state_update = mint.matmul(k_weighted_T, v_new)
        last_recurrent_state = last_recurrent_state * g_last_exp + state_update

    if not output_final_state:
        last_recurrent_state = None

    # Reshape and slice output
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :num_heads]
    core_attn_out = mint.transpose(core_attn_out, 1, 2).to(initial_dtype)

    return core_attn_out, last_recurrent_state


def mint_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g,
        beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = mint.nn.functional.normalize(query, p=2.0, dim=-1)
        key = mint.nn.functional.normalize(key, p=2.0, dim=-1)

    # (b, s, h, d) -> (b, h, s, d)? Torch code performs transpose(1,2) but uses (b, s, h, d) afterwards.
    # Their inputs to this function are (b, h, s, d) so transpose(1,2) yields (b, s, h, d).
    # We mirror that behavior: always end up with (b, s, h, d)
    query = (mint.transpose(query, 1, 2)).astype(ms.float32)
    key = (mint.transpose(key, 1, 2)).astype(ms.float32)
    value = (mint.transpose(value, 1, 2)).astype(ms.float32)
    beta = (mint.transpose(beta, 1, 2)).astype(ms.float32)
    g = (mint.transpose(g, 1, 2)).astype(ms.float32)

    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]

    scale = 1.0 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out_list = []  # per-head outputs of shape (b, s, v)
    if initial_state is None:
        last_recurrent_state = mint.zeros((batch_size, sequence_length, k_head_dim, v_head_dim), dtype=value.dtype)
    else:
        last_recurrent_state = initial_state.astype(value.dtype)

    for i in range(num_heads):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = mint.unsqueeze(mint.unsqueeze(mint.exp(g[:, :, i]), -1), -1)
        beta_t = mint.unsqueeze(beta[:, :, i], -1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = mint.sum(last_recurrent_state * mint.unsqueeze(k_t, -1), dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + mint.unsqueeze(k_t, -1) * mint.unsqueeze(delta, -2)
        out_t = mint.sum(last_recurrent_state * mint.unsqueeze(q_t, -1), dim=-2)
        core_attn_out_list.append(out_t)

    core_attn_out = mint.stack(core_attn_out_list, dim=2)  # (b, s, h, v)
    core_attn_out = mint.transpose(core_attn_out, 1, 2)  # match torch: (b, h, s, v)

    if not output_final_state:
        last_recurrent_state = None

    # cast back to input dtype
    core_attn_out = core_attn_out.astype(initial_dtype)
    return core_attn_out, last_recurrent_state


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """
    Tunes out the hidden states for padding tokens, see https://github.com/state-spaces/mamba/issues/66
    """
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)

    return hidden_states


class GDNAttention(nn.Cell):
    def __init__(self,
        config: PretrainedConfig,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act
        self.layer_norm_epsilon = config.rms_norm_eps
        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.conv1d = Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            dtype=get_current_vllm_config().model_config.dtype
        )

        # projection of the input hidden states
        projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
        projection_size_ba = self.num_v_heads * 2
        self.in_proj_qkvz = ColumnParallelLinear(
            self.hidden_size,
            projection_size_qkvz,
            gather_output=True,
            bias=False,
            prefix=f"{prefix}.in_proj_qkvz",
            return_bias=False,
        )
        self.in_proj_ba = ColumnParallelLinear(
            self.hidden_size,
            projection_size_ba,
            gather_output=True,
            bias=False,
            prefix=f"{prefix}.in_proj_ba",
            return_bias=False,
        )

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = Parameter(initializer(One(), (self.num_v_heads,)), name='dt_bias')

        A = Tensor(np.random.uniform(0, 16, (self.num_v_heads,)), dtype=mstype.float32)
        self.A_log = Parameter(ops.log(A), name='A_log')

        if FusedRMSNormGated is None:
            self.norm = RMSNormGated(hidden_size=self.head_v_dim, eps=self.layer_norm_epsilon)
        else:
            # FusedRMSNormGated is available but not implemented in this branch
            raise NotImplementedError("Support for FusedRMSNormGated is not implemented.")

        self.out_proj = RowParallelLinear(self.value_dim,
                                          self.hidden_size,
                                          input_is_parallel=False,
                                          bias=False,
                                          prefix=f"{prefix}.out_proj",
                                          return_bias=False)

        self.causal_conv1d_fn = causal_conv1d_fn
        self.causal_conv1d_update = causal_conv1d_update or mint_causal_conv1d_update
        self.chunk_gated_delta_rule = chunk_gated_delta_rule or mint_chunk_gated_delta_rule
        self.recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule or mint_recurrent_gated_delta_rule

    def fix_query_key_value_ordering(self, mixed_qkvz, mixed_ba):
        """
        Derives `query`, `key` and `value` tensors from `mixed_qkvz` and `mixed_ba`.
        """
        # qkvz_dim = (2 * self.key_dim + 2 * self.value_dim)    # // self.tp.size
        # ba_dim = 2 * self.num_v_heads                         # // self.tp.size
        #
        # mixed_qkvz, mixed_ba = mint.split(mixed_qkvzba, [qkvz_dim, ba_dim], dim=-1)
        new_tensor_shape_qkvz = mixed_qkvz.shape[:-1] + (
            self.num_k_heads,                                 # // self.tp.size,
            2 * self.head_k_dim + 2 * self.head_v_dim * self.num_v_heads // self.num_k_heads,
        )
        new_tensor_shape_ba = mixed_ba.shape[:-1] + (self.num_k_heads,    # // self.tp.size,
                                                     2 * self.num_v_heads // self.num_k_heads)

        mixed_qkvz = mixed_qkvz.reshape(*new_tensor_shape_qkvz)
        mixed_ba = mixed_ba.reshape(*new_tensor_shape_ba)
        split_arg_list_qkvz = [
            self.head_k_dim,
            self.head_k_dim,
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
            (self.num_v_heads // self.num_k_heads * self.head_v_dim),
        ]
        split_arg_list_ba = [self.num_v_heads // self.num_k_heads, self.num_v_heads // self.num_k_heads]
        query, key, value, z = mint.split(mixed_qkvz, split_arg_list_qkvz, dim=3)
        b, a = mint.split(mixed_ba, split_arg_list_ba, dim=3)
        # [b, sq, ng, np/ng * hn] -> [b, sq, np, hn]
        value = value.reshape(value.shape[0], value.shape[1], -1, self.head_v_dim)
        z = z.reshape(z.shape[0], z.shape[1], -1, self.head_v_dim)
        b = b.reshape(b.shape[0], b.shape[1], self.num_v_heads)          # // self.tp.size)
        a = a.reshape(a.shape[0], a.shape[1], self.num_v_heads)          # // self.tp.size)
        return query, key, value, z, b, a

    def pack_to_bsh(self, hidden_states, seq_lengths):
        batch_size = seq_lengths.shape[0]
        max_seq_len = seq_lengths.max()
        output = mint.zeros((batch_size, max_seq_len, self.hidden_size), dtype=hidden_states.dtype)

        token_idx = 0
        for batch_idx in range(batch_size):
            seq_len = seq_lengths[batch_idx]
            output[batch_idx, -seq_len:, :] = hidden_states[token_idx:token_idx + seq_len, :]
            token_idx += seq_len
        return output

    def pack_to_th(self, core_attn_out, seq_lengths):
        output_hiden_states = []
        batch_size = seq_lengths.shape[0]
        for batch_idx in range(batch_size):
            # left_padding to adapt conv_state cache. [seq_len, num_heads, hidden_size]
            hiden_states = core_attn_out[batch_idx, -seq_lengths[batch_idx]:, :]  # [seq_len, hidden_size]
            output_hiden_states.append(hiden_states)

        core_attn_out_th = mint.cat(output_hiden_states, dim=0)  # [total_tokens, heads, head_dim]
        return core_attn_out_th

    def construct(
            self,
            hidden_states,
            cache_params=None,
            has_previous_state=True,
            cache_position=None,
            attention_mask=None,
            batch_valid_length=None
    ):
        hidden_states = self.pack_to_bsh(hidden_states, batch_valid_length) \
            if get_model_context("is_prefill") else hidden_states.unsqueeze(1)
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

        # Set up dimensions for reshapes later
        batch_size, seq_len, _ = hidden_states.shape

        use_precomputed_states = (
                cache_params is not None
                and has_previous_state
                and seq_len == 1
        )

        projected_states_qkvz = self.in_proj_qkvz(hidden_states)
        projected_states_ba = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self.fix_query_key_value_ordering(projected_states_qkvz, projected_states_ba)
        query, key, value = (x.reshape(x.shape[0], x.shape[1], -1) for x in (query, key, value))

        mixed_qkv = mint.cat((query, key, value), dim=-1)
        mixed_qkv = mixed_qkv.transpose(1, 2)

        if use_precomputed_states:
            # getting projected states from cache
            conv_state = cache_params.conv_state[cache_params.state_indices_tensor].transpose(1, 2)
            # 2. Convolution sequence transformation
            # NOTE: the conv state is updated in `causal_conv1d_update`
            mixed_qkv, conv_state = self.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        else:
            conv_state =  mint.nn.functional.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=None,
                )
            else:
                mixed_qkv = ops.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        if cache_params is not None:
            cache_params.conv_state[cache_params.state_indices_tensor] = conv_state.transpose(1, 2)
        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = mint.split(
            mixed_qkv,
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )
        query = query.reshape(query.shape[0], query.shape[1], -1, self.head_k_dim)
        key = key.reshape(key.shape[0], key.shape[1], -1, self.head_k_dim)
        value = value.reshape(value.shape[0], value.shape[1], -1, self.head_v_dim)

        beta = mint.sigmoid(b)
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        # g = -self.A_log.float().exp() * mint.nn.functional.softplus(a + self.dt_bias)
        g = fused_gdn_gating(self.A_log * 1.0, a, self.dt_bias * 1.0)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if not use_precomputed_states:
            # beta = mint.sigmoid(b)
            # g = fused_gdn_gating(self.A_log * 1.0, a, self.dt_bias * 1.0)
            # if self.num_v_heads // self.num_k_heads > 1:
            #     query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            #     key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        else:
            recurrent_state = cache_params.temporal_state[cache_params.state_indices_tensor]
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )
            # ToDo: the precision of fused triton-ascend kernel is not right.
            # core_attn_out, last_recurrent_state = fused_recurrent_gated_delta_rule_fwd(
            #     query.contiguous(),
            #     key.contiguous(),
            #     value.contiguous(),
            #     g.contiguous(),
            #     beta=beta.contiguous(),
            #     initial_state=cache_params.temporal_state,
            #     inplace_final_state=False,
            #     # ssm_state_indices=cache_params.state_indices_tensor,
            #     use_qk_l2norm_in_kernel=True,
            # )

            # ToDo: the precision of fused triton-ascend kernel is not right.
            # print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaa, cache_params.temporal_state", cache_params.temporal_state)
            # a = a.reshape(a.shape[0] * a.shape[1], self.num_v_heads)
            # b = b.reshape(b.shape[0] * b.shape[1], self.num_v_heads)
            # core_attn_out, last_recurrent_state = fused_sigmoid_gating_delta_rule_update_npu(
            #     self.A_log * 1.0,
            #     a.contiguous(),
            #     self.dt_bias * 1.0,
            #     1.0,
            #     20.0,
            #     query.contiguous(),
            #     key.contiguous(),
            #     value.contiguous(),
            #     b.contiguous(),
            #     cache_params.temporal_state * 1.0,
            #     cache_params.state_indices_tensor,
            #     use_qk_l2norm_in_kernel=True,
            # )


        # Update cache
        if cache_params is not None:
            cache_params.temporal_state[cache_params.state_indices_tensor] = last_recurrent_state

        z_shape_og = z.shape
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1)

        output = self.out_proj(core_attn_out)
        output = self.pack_to_th(output, batch_valid_length) \
            if get_model_context("is_prefill") else output.squeeze(1)
        return output

class Qwen3NextAttention(Qwen3MoeAttention):
    def __init__(
            self,
            config: PretrainedConfig,
            cache_config: Optional[CacheConfig] = None,
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
    ) -> None:
        super().__init__(config, cache_config, quant_config, prefix)
        self.q_size = self.num_heads * self.head_dim * 2

        self.qkv_proj = QKVParallelLinear(self.hidden_size,
                                          self.head_dim,
                                          self.total_num_heads * 2,
                                          self.total_num_kv_heads,
                                          bias=self.qkv_bias,
                                          quant_config=quant_config,
                                          prefix=f"{prefix}.qkv_proj")

        self.q_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3NextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def construct(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
    ) -> Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        q = q.reshape(*q.shape[:-1], self.num_heads, -1)
        q, g = mint.chunk(q, 2, dim=-1)
        q = q.reshape(*hidden_states.shape[:-1], -1)
        g = g.reshape(*hidden_states.shape[:-1], -1)

        # Add qk-norm
        q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim,
                           self.head_dim)
        q_by_head = self.q_norm(q_by_head)
        q = q_by_head.view(q.shape)

        k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim,
                           self.head_dim)
        k_by_head = self.k_norm(k_by_head)
        k = k_by_head.view(k.shape)
        q, k = self.rotary_emb(positions, q, k, batch_valid_length)
        attn_output = self.attn(q, k, v, key_cache, value_cache, slot_mapping,
                                attn_mask, batch_valid_length, q_seq_lens,
                                block_tables)

        attn_output = attn_output.reshape(*attn_output.shape[:-1], -1).contiguous()
        attn_output = attn_output * mint.sigmoid(g)
        output, _ = self.o_proj(attn_output)
        return output

class Qwen3NextDecoderLayer(nn.Cell):

    def __init__(
        self,
        config: PretrainedConfig,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_type = config.layer_types[extract_layer_index(prefix)]

        if self.layer_type == "linear_attention":
            self.linear_attn = GDNAttention(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.linear_attn"
            )
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=f"{prefix}.self_attn",
            )

        # `mlp_only_layers` in the config.
        layer_idx = extract_layer_index(prefix)
        mlp_only_layers = ([] if not hasattr(config, "mlp_only_layers") else
                           config.mlp_only_layers)

        if (layer_idx not in mlp_only_layers) and (
                config.num_experts > 0 and
            (layer_idx + 1) % config.decoder_sparse_step == 0):
            self.mlp = Qwen3MoeSparseMoeBlock(config=config,
                                              quant_config=quant_config,
                                              prefix=f"{prefix}.mlp")
        else:
            self.mlp = Qwen3MoeMLP(hidden_size=config.hidden_size,
                                   intermediate_size=config.intermediate_size,
                                   hidden_act=config.hidden_act,
                                   quant_config=quant_config,
                                   prefix=f"{prefix}.mlp")
        self.input_layernorm = Qwen3NextRMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3NextRMSNorm(config.hidden_size,
                                                         eps=config.rms_norm_eps)

    def construct(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
        residual: Optional[Tensor],
        dp_pad_index: Optional[bool] = None,
        dp_unpad_index: Optional[Tensor] = None,
        dp_pad_index_with_offset: Optional[Tensor] = None,
        dp_unpad_index_total_with_offset: Optional[Tensor] = None,
        cache_params: Optional[Qwen3NextCacheParams] = None,
    ) -> Tensor:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states,
                cache_params=cache_params,
                cache_position=positions,
                batch_valid_length=batch_valid_length
            )
        elif self.layer_type == "full_attention":
            hidden_states = self.self_attn(positions, hidden_states, key_cache,
                                           value_cache, slot_mapping, attn_mask,
                                           batch_valid_length, q_seq_lens,
                                           block_tables)
        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)

        hidden_states = self.mlp(hidden_states, dp_pad_index, dp_unpad_index,
                                 dp_pad_index_with_offset,
                                 dp_unpad_index_total_with_offset)
        return hidden_states, residual


class Qwen3NextModel(Qwen3MoeModel, nn.Cell):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Cell.__init__(self)

        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens")
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Qwen3NextDecoderLayer(config=config,
                                                 cache_config=cache_config,
                                                 quant_config=quant_config,
                                                 prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = Qwen3NextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], config.hidden_size))

    def construct(
        self,
        input_ids: Tensor,
        positions: Tensor,
        key_caches: list[Tensor],
        value_caches: list[Tensor],
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[Tensor] = None,
        dp_pad_index: Optional[Tensor] = None,
        dp_unpad_index: Optional[Tensor] = None,
        dp_pad_index_total_with_offset: Optional[Tensor] = None,
        dp_unpad_index_total_with_offset: Optional[Tensor] = None,
        cache_params: Optional[Qwen3NextCacheParams] = None,
    ) -> Union[Tensor, IntermediateTensors]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.get_input_embeddings(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            cache_param = cache_params.at_layer_idx(i) \
                if cache_params is not None else cache_params
            hidden_states, residual = layer(
                positions, hidden_states, key_caches[i - self.start_layer],
                value_caches[i - self.start_layer], slot_mapping, attn_mask,
                batch_valid_length, q_seq_lens, block_tables, residual,
                dp_pad_index, dp_unpad_index, dp_pad_index_total_with_offset,
                dp_unpad_index_total_with_offset, cache_param)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors({
                "hidden_states": hidden_states,
                "residual": residual
            })
        hidden_states, _ = self.norm(hidden_states, residual)

        return hidden_states


class Qwen3NextForCausalLM(NativeModel, SupportesMoeDpTp, HasInnerState):
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = Qwen3NextModel(vllm_config=vllm_config,
                                    prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(config.vocab_size,
                                      config.hidden_size,
                                      quant_config=quant_config)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

        self.common_preprocess(vllm_config, prefix)
        self.qwen3_next_cache = Qwen3NextCacheManager(vllm_config,
                                                      self.num_layers)

    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(self,
                input_ids: Tensor,
                positions: Tensor,
                intermediate_tensors: Optional[IntermediateTensors] = None,
                inputs_embeds: Optional[Tensor] = None,
                **kwargs) -> Union[Tensor, IntermediateTensors]:
        cache_params = self.qwen3_next_cache.current_run_tensors(**kwargs)
        cache_params = cache_params if cache_params.conv_state is not None else None
        hidden_states = self.exec_model(input_ids, positions,
                                        intermediate_tensors, inputs_embeds,
                                        cache_params=cache_params)
        return hidden_states

    def compute_logits(
        self,
        hidden_states: Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[Tensor]:
        logits = self.logits_processor(self.lm_head, hidden_states,
                                       sampling_metadata)
        return logits

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        params_dict = self.get_params_dict()
        return self.model.load_weights(weights, params_dict)
