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

from typing import Iterable, List, Optional, Set, Tuple, Union

import torch
import numpy as np

from vllm.attention.backends.abstract import AttentionType
from vllm.sequence import IntermediateTensors
from vllm.model_executor.sampling_metadata import SamplingMetadata

from vllm.config import VllmConfig
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.attention import AttentionMetadata

import vllm.envs as envs
from vllm.attention.layer import Attention
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.attention import AttentionMetadata
from vllm.forward_context import ForwardContext, get_forward_context

from mindspore import Tensor, JitConfig
import mindspore as ms

from mindformers.models.llama import LlamaConfig as LlamaConfig_MF
from research.qwen2_5.infer.qwen2_5 import (
    ParallelQwenForCausalLM as ParallelQwenForCausalLM_MF,
)

from vllm_mindspore.model_executor.layers.sampler import get_sampler
from vllm_mindspore.model_executor.models.mf_models.mf_model_base import MfModelBase, _batch_seq
from vllm_mindspore.utils import calc_block_num

from vllm_mindspore.model_executor.models.mf_models.qwen2_infer_parallelism import Qwen2InferParallelism
from vllm_mindspore.model_executor.models.mf_models.attention_mask import LowerTriangularMask


logger = init_logger(__name__)


class Fake_Attention(Attention):
    def __init__(self, mf_model_config):
        self.kv_cache = [
            torch.tensor([]) for _ in range(get_current_vllm_config(
            ).parallel_config.pipeline_parallel_size)
        ]
        self.attn_type = AttentionType.DECODER
        self.num_kv_heads=mf_model_config.n_kv_heads,
        self.head_size=mf_model_config.hidden_size // mf_model_config.num_heads,
        self.dtype=mf_model_config.compute_dtype
        self.num_kv_heads = self.num_kv_heads[0]  # somethings wrong, can be deleted
        self.num_kv_heads = self.num_kv_heads // get_tensor_model_parallel_world_size()
        self.head_size = self.head_size[0] # somethings wrong, can be deleted


class Qwen2ForCausalLM(MfModelBase):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super(Qwen2ForCausalLM, self).__init__(vllm_config=vllm_config, prefix=prefix)

        self.mf_model_config = LlamaConfig_MF(**self.mf_config.model.model_config)
        # Cannot get num_gpu_blocks from cache config now, calculate one first.
        # self.mf_model_config.num_blocks = calc_block_num(
        #     self.cache_config, self.model_config, self.parallel_config
        # )
        self.mf_model_config.num_blocks = 2500 # temporaty set to 1024, because not support profiling run
        self.mf_model_config.block_size = self.cache_config.block_size
        if self.mf_config.moe_config:
            self.mf_model_config.moe_config = self.mf_config.moe_config
        self.mf_model_config.return_hidden_states = True

        # qwen qkv concat will support in next version
        self.mf_model_config.qkv_concat = False
        self.mf_config.model.model_config.qkv_concat = False
        # Initial network
        self.network = ParallelQwenForCausalLM_MF(self.mf_model_config)
        self.network._jit_config_dict = JitConfig(
            jit_level="O0", infer_boost="on"
        ).jit_config_dict

        self.mf_config.load_checkpoint = self.get_model_path()

        self.mf_kvcaches_init = False

        self.sampler = get_sampler()
        self.set_modules({"model": self.network})

        self.kv_caches = [Fake_Attention(self.mf_model_config) for i in range(self.mf_model_config.num_layers)]
        compilation_config = get_current_vllm_config().compilation_config

        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        for i in range(self.mf_model_config.num_layers):
            compilation_config.static_forward_context[str(i)] = self.kv_caches[i]

        self.casual_mask = LowerTriangularMask(mf_model_config=self.mf_model_config)

        # self.prefill_mask = Tensor(np.triu(np.ones(shape=(128, 128), dtype=np.float16), k=1), dtype=ms.bfloat16)

        # self.decode_mask = Tensor(np.triu(np.ones(shape=(self.mf_model_config.seq_length,
        #                                                  self.mf_model_config.seq_length), dtype=np.int8), k=1),
        #                           dtype=ms.bfloat16)

        # self.hard_mask = Tensor([0], dtype=ms.bfloat16).reshape(1, 1)

        # self.gather = ms.ops.Gather()
        self.set_flags = False

    # def update_mf_kvcaches(self):
    #     if self.mf_kvcaches_init:
    #         return

    #     forward_context = get_forward_context()
    #     for i in range(self.mf_model_config.num_layers):
    #         k_cache = self.kv_caches[i].kv_cache[forward_context.virtual_engine][0]
    #         v_cache = self.kv_caches[i].kv_cache[forward_context.virtual_engine][1]
    #         mf_k_cache, mf_v_cache = self.network.kvcache(i)
    #         mf_k_cache.set_device_address(
    #             k_cache._data_ptr(), k_cache.shape, k_cache.dtype
    #         )
    #         mf_v_cache.set_device_address(
    #             v_cache._data_ptr(), v_cache.shape, v_cache.dtype
    #         )
    #     self.mf_kvcaches_init = True

    def gen_attention_mask(self, is_prefill, position_ids, query_lens):
        if is_prefill:
            attention_mask = self.prefill_mask
        else:
            if max(query_lens) > 1:
                attention_mask = self.gather(self.decode_mask, position_ids, 0)
            else:
                attention_mask = self.hard_mask
        return attention_mask

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        kv_caches: List[Tensor],
        attn_metadata: AttentionMetadata,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[Tensor] = None,
    ) -> Union[Tensor, IntermediateTensors]:
        attn_metadata = get_forward_context().attn_metadata
        if attn_metadata is None:
            return Tensor(np.zeros((len(input_ids), self.mf_model_config.hidden_size)),\
                          dtype=self.mf_model_config.compute_dtype)

        self.update_mf_kvcaches()

        if envs.VLLM_USE_V1:
            if attn_metadata.max_context_lens == 0:
                is_prefill = True
            else:
                is_prefill = False
            q_seq_lens = attn_metadata.q_seq_lens
            # query_lens = q_seq_lens.tolist()
            # attention_mask = self.gen_attention_mask(is_prefill, position_ids, query_lens)
            attention_mask = self.casual_mask.gen_attention_mask(is_prefill, positions, q_seq_lens)

            model_inputs = {}
            model_inputs["input_ids"] = _batch_seq(input_ids, is_prefill)
            # batch_valid_length for mindformers model must be a MindSpore Tensor,
            # therefore we can not use tensor.unsqueeze(0) to add a batch dimension
            model_inputs["batch_valid_length"] = ms.mint.reshape(attn_metadata.seq_lens, (1, -1))
            model_inputs["block_tables"] = attn_metadata.block_tables

            model_inputs["slot_mapping"] = attn_metadata.slot_mapping
            model_inputs["position_ids"] = positions.to(ms.int32)
            model_inputs["q_seq_lens"] = q_seq_lens
            model_inputs["attention_mask"] = attention_mask
        else:
            query_lens = attn_metadata.query_lens
            kv_cache_lens = attn_metadata.seq_lens_tensor.asnumpy() - query_lens   
            if attn_metadata.num_decode_tokens == 0 and kv_cache_lens.max() == 0:
                is_prefill = True
            else:
                is_prefill = False

            q_seq_lens = ms.Tensor(query_lens, dtype=ms.int32)
            position_ids = ms.Tensor(positions, dtype=ms.int32)
            attention_mask = self.casual_mask.gen_attention_mask(is_prefill, position_ids, query_lens)

            model_inputs = {}
            model_inputs["input_ids"] = _batch_seq(input_ids, is_prefill)
            model_inputs["batch_valid_length"] = ms.Tensor.from_numpy(np.expand_dims(
                attn_metadata.seq_lens_tensor.asnumpy(), 0))
            model_inputs["block_tables"] = attn_metadata.block_tables
            model_inputs["slot_mapping"] = attn_metadata.slot_mapping
            model_inputs["position_ids"] = position_ids
            model_inputs["q_seq_lens"] = q_seq_lens
            model_inputs["attention_mask"] = attention_mask

        if is_prefill:
            self.network.phase = "prefill"
            if not self.set_flags:
                self.network.add_flags_custom(is_first_iteration=True)
            hidden_states = self.network(**model_inputs)
            self.network.phase = "increment"
            if not self.set_flags:
                self.network.add_flags_custom(is_first_iteration=False)
                self.set_flags = True
        else:
            hidden_states = self.network(**model_inputs)

        return hidden_states

    def compute_logits(
        self,
        hidden_states: Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[Tensor]:
        if sampling_metadata is not None:
            selected_token_indices = sampling_metadata.selected_token_indices
            if selected_token_indices is not None and selected_token_indices.numel() <= 0:
                logits = ms.mint.zeros((0, self.mf_model_config.vocab_size),
                                        dtype=self.mf_model_config.compute_dtype)
            else:
                hidden_states = hidden_states.index_select(0, selected_token_indices)
                logits = self.network.lm_head(hidden_states)
                logits = logits.reshape(-1, logits.shape[-1])
        else:
            logits = self.network.lm_head(hidden_states)
            logits = logits.reshape(-1, logits.shape[-1])
        return logits

    def load_weights(self, weights: Iterable[Tuple[str, Tensor]]) -> Set[str]:
        model_parallelism = Qwen2InferParallelism(self.mf_config, self.network, False)
        model_parallelism.infer_convert_and_parallelism(self.mf_config.load_checkpoint)

        self.network.set_dynamic_inputs()
        dynamic_hidden_states = ms.Tensor(shape=[None, None], dtype=self.mf_model_config.compute_dtype)
        self.network.lm_head.set_inputs(dynamic_hidden_states)
        return None
