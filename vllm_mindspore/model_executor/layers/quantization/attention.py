# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/model_executor/layers/quantization/kv_cache.py
#
#
# Copyright 2025 Huawei Technologies Co., Ltd.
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

from typing import Optional, Tuple

import mindspore as ms
import numpy as np
from mindspore import Parameter, Tensor, dtype, ops, mint
from mindspore.ops.operations._infer_ops import QuantV2

from vllm.attention.backends.abstract import AttentionType
from vllm.config import CacheConfig, get_current_vllm_config

from vllm_mindspore.model_executor.layers.quantization.base_config import (
    QuantizationConfig)
from vllm_mindspore.model_executor.utils import (get_model_context,
                                                 set_weight_attrs)
from vllm_mindspore.attention.layer import BaseKVCacheMethod, QUANT_TYPE, \
                                            OUT_DATA_TYPE, MASK_TYPE, \
                                            CALC_TYPE

from mindspore.ops.operations._infer_ops import QuantV2
import numpy as np

class KVCacheFAQuantMethod(BaseKVCacheMethod):

    def __init__(self, quant_config: QuantizationConfig = None):
        self.quant_config = quant_config
        self.quant = QuantV2()

    def create_weights(self,
                       layer: ms.nn.Cell,
                       num_heads: int,
                       head_size: int,
                       scale: float,
                       num_kv_heads: Optional[int] = None,
                       cache_config: CacheConfig = None,
                       prefix: str = "",
                       attn_type: str = AttentionType.DECODER,
                       **extra_weight_attrs):
        """
        create_weights for no quant attention layer.
        """
        super().create_weights(layer, num_heads, head_size, scale,
                               num_kv_heads, cache_config, prefix,
                               attn_type, **extra_weight_attrs)
        q_scale = Parameter(mint.zeros((self.num_heads,), dtype=dtype.bfloat16),
                                         name="q_scale",
                                         requires_grad=False)
        self.q_offset = mint.zeros((self.num_heads * self.head_size), dtype=dtype.bfloat16)
        k_scale = Parameter(mint.zeros((self.num_kv_heads,), dtype=dtype.bfloat16),
                                         name="k_scale",
                                         requires_grad=False)
        self.k_offset = mint.zeros((self.num_kv_heads * self.head_size), dtype=dtype.bfloat16)
        v_scale = Parameter(mint.zeros((self.num_kv_heads,), dtype=dtype.bfloat16),
                                         name="v_scale",
                                         requires_grad=False)
        self.v_offset = mint.zeros((self.num_kv_heads * self.head_size), dtype=dtype.bfloat16)
        self.pa_qk_scale = mint.zeros((self.num_heads,), dtype=dtype.float32)
        self.pa_v_scale = mint.zeros((self.num_heads,), dtype=dtype.float32)
        set_weight_attrs(q_scale, {"output_dim": 0})
        set_weight_attrs(k_scale, {"output_dim": 0})
        set_weight_attrs(v_scale, {"output_dim": 0})
        set_weight_attrs(q_scale, extra_weight_attrs)
        set_weight_attrs(k_scale, extra_weight_attrs)
        set_weight_attrs(v_scale, extra_weight_attrs)
        layer.insert_param_to_cell("q_scale", q_scale)
        layer.insert_param_to_cell("k_scale", k_scale)
        layer.insert_param_to_cell("v_scale", v_scale)

        self.is_eager_mode = (
            get_current_vllm_config().model_config.enforce_eager)

    def apply(
        self,
        layer: ms.nn.Cell,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
        q_seq_lens_cpu: Tensor,
        batch_valid_length_cpu: Tensor
    ) -> Tensor:
        if self.is_eager_mode:
            # ensure that the input tensors of reshape_and_cache is continuous
            key = key.contiguous()
            value = value.contiguous()
        q_scale = layer.q_scale
        k_scale = layer.k_scale
        v_scale = layer.v_scale
        quant_key = self.quant(key, k_scale, self.k_offset, False,
                             "ROUND", dtype.int8)
        quant_value = self.quant(value,v_scale, self.v_offset, False,
                               "ROUND", dtype.int8)
        cache_out = self.reshape_and_cache(quant_key, quant_value, key_cache, value_cache,
                                           slot_mapping)
        query = ops.depend(query, cache_out)
        if get_model_context("is_prefill"):
            output = self._run_prefill_forward(query, key, value, attn_mask,
                                               batch_valid_length,
                                               batch_valid_length)
        else:
            output = self._run_decode_forward(query, key_cache, value_cache,
                                              block_tables, q_scale, k_scale, v_scale,
                                              batch_valid_length,
                                              attn_mask, q_seq_lens,
                                              q_seq_lens_cpu, batch_valid_length_cpu)
        return output

    def _run_prefill_forward(self, query: Tensor, key: Tensor, value: Tensor,
                             attn_mask: Tensor, actual_seq_qlen: Tuple[int],
                             actual_seq_kvlen: Tuple[int]) -> Tensor:
        """Prefill with FlashAttention.

        Args:
            query: shape = [1, num_tokens, hidden_size]
            key: shape = [1, num_tokens, hidden_size]
            value: shape = [1, num_tokens, hidden_size]
            actual_seq_qlen: shape = [batch_size, ]
            actual_seq_kvlen: shape = [batch_size, ]

        NOTE: Currently `PyNative` mode does not support operations in "TH"
              form, so it will be converted to "BSH" form.
        """
        _, _, _, output = self.flash_attention(query, key, value, None, None,
                                               None, attn_mask, None,
                                               actual_seq_qlen,
                                               actual_seq_kvlen)
        return output

    def _run_decode_forward(self, query: Tensor, key_cache: Tensor,
                            value_cache: Tensor, block_tables: Tensor,
                            q_scale: Tensor, k_scale: Tensor, v_scale: Tensor,
                            batch_valid_length: Tensor, attn_mask: Tensor,
                            q_seq_lens: Tensor, q_seq_lens_cpu: Tensor,
                            batch_valid_length_cpu: Tensor) -> Tensor:
        """Decode with PagedAttention.

        Args:
            query: Its shape is [batch_size, 1, hidden_size].
            key_cache: Its shape is
                [num_block, block_size, kv_heads_per_partition, head_size].
            value_cache: Its shape is
                [num_block, block_size, kv_heads_per_partition, head_size].
            block_tables: Its shape is [block_size, num_block].
            context_lens: Its shape is [batch_size, ].
        """
        if get_model_context("is_chunked"):
            query = query.reshape(-1, self.num_heads, self.head_size)
            key_cache = ops.cast(key_cache, ms.bfloat16) / k_scale.reshape(self.num_kv_heads, self.head_size)
            value_cache = ops.cast(value_cache, ms.bfloat16) / v_scale.reshape(self.num_kv_heads, self.head_size)
            output = self.ms_custom_ops.paged_attention(query, key_cache, value_cache, block_tables,
                                                        batch_valid_length_cpu, attn_mask, None, None,
                                                        None, None, None,
                                                        None, None, None, q_seq_lens_cpu, self.num_heads,
                                                        self.scale, self.num_kv_heads, mask_type=MASK_TYPE["spec"],
                                                        quant_type=QUANT_TYPE["unquant"],
                                                        out_data_type=OUT_DATA_TYPE["bfloat16"],
                                                        calc_type=CALC_TYPE["spec"])
        else:
            query = self.quant(query, q_scale, self.q_offset, False, "ROUND", dtype.int8)
            query = query.reshape(-1, self.num_heads, self.head_size)
            output = self.ms_custom_ops.paged_attention(query, key_cache, value_cache, block_tables,
                                                        batch_valid_length_cpu, None, None, self.pa_qk_scale,
                                                        None, self.pa_v_scale, None,
                                                        None, None, None, None, self.num_heads,
                                                        self.scale, self.num_kv_heads,
                                                        quant_type=QUANT_TYPE["qkv_online"],
                                                        out_data_type=OUT_DATA_TYPE["bfloat16"])
        output = output.reshape(-1, self.hidden_size_per_partition)
        return output

    def process_weights_after_loading(self, layer: ms.nn.Cell) -> None:
        print("process_weights_after_loading:123")
        q_scale = layer.q_scale.asnumpy()
        k_scale = layer.k_scale.asnumpy()
        v_scale = layer.v_scale.asnumpy()
        layer.q_scale = ms.from_numpy(np.repeat(1/q_scale, self.head_size))
        layer.k_scale = ms.from_numpy(np.repeat(1/k_scale, self.head_size))
        layer.v_scale = ms.from_numpy(np.repeat(1/v_scale, self.head_size))
        gqa_size = self.num_heads // self.num_kv_heads
        k_scale = np.repeat(k_scale, gqa_size, axis=0)
        v_scale = np.repeat(v_scale, gqa_size, axis=0)
        qk_scale = q_scale * k_scale
        self.pa_qk_scale = ms.from_numpy(qk_scale).astype(ms.float32)
        self.pa_v_scale = ms.from_numpy(v_scale).astype(ms.float32)
