# SPDX-License-Identifier: Apache-2.0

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

from collections.abc import Iterable

import numpy as np
from mindformers.models.llama import LlamaConfig as LlamaConfig_MF
from mindspore import Tensor
from mindspore.nn.utils import no_init_parameters
# yapf conflict with isort
# yapf: disable
from research.qwen3.infer.qwen3 import ParallelQwen3ForCausalLM
# yapf: enable
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.logger import init_logger

from vllm_mindspore.model_executor.layers.sampler import get_sampler
from vllm_mindspore.model_executor.models.mf_models.mf_model_base import (
    MfModelBase)
from vllm_mindspore.model_executor.models.mf_models.qwen3_weight_processor import (  # noqa: E501
    Qwen3WeightProcessor)
from vllm_mindspore.model_executor.models.model_base import AttentionWrapper


import mindspore as ms
from vllm.distributed.parallel_state import (
    get_dp_group, get_tensor_model_parallel_world_size)

logger = init_logger(__name__)

def _get_padding_index(q_seq_len):
    dp_size = get_dp_group().world_size
    tp_size = get_tensor_model_parallel_world_size()
    if dp_size == 1:
        return None, None, None, None
    tokens_len_per_dp = q_seq_len.sum().reshape(-1)
    tokens_len_per_dp = get_dp_group().all_gather(tokens_len_per_dp)
    tokens_len_per_dp = tokens_len_per_dp.asnumpy()
    padding_size = (tokens_len_per_dp.max() + tp_size - 1) // tp_size * tp_size

    dp_rank_id = get_dp_group().rank_in_group
    attn_padding_idx = None
    attn_unpadding_idx = None
    ffn_padding_idx = None
    ffn_unpadding_idx = None
    last_arange_index = 0

    for dp_rank, tokens_length in enumerate(tokens_len_per_dp):
        arange_data = np.arange(0, int(tokens_length), dtype=np.int32)
        if dp_rank == dp_rank_id:
            ffn_unpadding_idx = arange_data
            pad = np.zeros(padding_size - arange_data.shape[0], dtype=np.int32)
            attn_padding_idx = np.concatenate((arange_data, pad), axis=0)
        if dp_rank == 0:
            attn_unpadding_idx = arange_data
            last_arange_index = arange_data[-1]
            pad = np.zeros(padding_size - attn_unpadding_idx.shape[0],
                           dtype=np.int32)
            ffn_padding_idx = np.concatenate((attn_unpadding_idx, pad), axis=0)
        else:
            attn_offset_idx = arange_data + padding_size * dp_rank
            attn_unpadding_idx = np.concatenate(
                (attn_unpadding_idx, attn_offset_idx), axis=0)
            ffn_offset_idx = arange_data + last_arange_index + 1
            last_arange_index = ffn_offset_idx[-1]
            pad = np.zeros(padding_size - ffn_offset_idx.shape[0],
                           dtype=np.int32)
            ffn_padding_idx = np.concatenate(
                (ffn_padding_idx, ffn_offset_idx, pad), axis=0)
    return ms.from_numpy(attn_padding_idx), ms.from_numpy(attn_unpadding_idx), \
           ms.from_numpy(ffn_padding_idx), ms.from_numpy(ffn_unpadding_idx)


class Qwen3MoeForCausalLM(MfModelBase):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.mf_kvcaches_init = False

        self.sampler = get_sampler()
        self.set_modules({"model": self.network})

        self.kv_caches = [
            AttentionWrapper() for i in range(self.mf_model_config.num_layers)
        ]
        compilation_config = get_current_vllm_config().compilation_config

        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        for i in range(self.mf_model_config.num_layers):
            compilation_config.static_forward_context[str(
                i)] = self.kv_caches[i]

        self.set_flags = False

    def prepare_inputs(self, input_ids, positions):
        model_inputs, is_prefill = super().prepare_inputs(input_ids, positions)

        (attn_padding_idx, attn_unpadding_idx, ffn_padding_idx,
         ffn_unpadding_idx) = _get_padding_index(model_inputs["q_seq_lens"])
        model_inputs["attn_padding_idx"] = attn_padding_idx
        model_inputs["attn_unpadding_idx"] = attn_unpadding_idx
        model_inputs["ffn_padding_idx"] = ffn_padding_idx
        model_inputs["ffn_unpadding_idx"] = ffn_unpadding_idx

        return model_inputs, is_prefill

    def _generate_model_config(self):
        self.mf_config.load_checkpoint = self.get_model_path()
        self.mf_model_config = LlamaConfig_MF(
            **self.mf_config.model.model_config)
        if self.mf_config.moe_config:
            self.mf_model_config.moe_config = self.mf_config.moe_config
        self.mf_model_config.return_hidden_states = True

        # qwen qkv concat will support in next version
        self.mf_model_config.qkv_concat = True
        self.mf_model_config.npu_mem_size = -1
        self.mf_config.model.model_config.qkv_concat = True

    def _create_network(self):
        # Initial network
        with no_init_parameters():  # Delay initialization
            network = ParallelQwen3ForCausalLM(self.mf_model_config)
        return network, network.lm_head

    def load_weights(self, weights: Iterable[tuple[str, Tensor]]) -> set[str]:
        weight_processor = Qwen3WeightProcessor(self.mf_config, self.network,
                                                False)
        weight_processor.load_safetensors_shard(self.mf_config.load_checkpoint)

        return None
