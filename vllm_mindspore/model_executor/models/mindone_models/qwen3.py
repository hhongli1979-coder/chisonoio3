# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py
#
# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright 2024 The Qwen team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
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
# ============================================================================
from typing import TYPE_CHECKING, Optional, Union

if TYPE_CHECKING:
    from transformers import Qwen3Config

import mindspore as ms
from mindone.transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention, Qwen3MLP, Qwen3PreTrainedModel, Qwen3RMSNorm)
from mindspore import Tensor, mint, nn
from mindspore.common import dtype as mstype
from vllm.attention.backends.abstract import AttentionType
from vllm.config import VllmConfig
from vllm.model_executor.layers.sampler import get_sampler
from vllm.sequence import IntermediateTensors

from vllm_mindspore.attention import Attention
from vllm_mindspore.model_executor.layers.rotary_embedding import get_rope
from vllm_mindspore.model_executor.models.mindone_models.base import (
    MindONEModelBase)
from vllm_mindspore.model_executor.models.mindone_models.utils import (
    enable_dynamic_shape)
from vllm_mindspore.model_executor.utils import set_model_context


class vLLMQwen3Attention(Qwen3Attention):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=self.config.max_position_embeddings,
            base=self.config.rope_theta,
            rope_scaling=self.config.rope_scaling,
            dtype=mstype.bfloat16,
        )
        self.attn = Attention(
            self.config.num_attention_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.config.num_key_value_heads,
            prefix=f"model.layers.{self.layer_idx}.self_attn.attn",
            attn_type=AttentionType.DECODER,
        )
        self.attn_mask = mint.triu(
            mint.ones(size=(128, 128), dtype=mstype.bfloat16), 1)
        self.hard_mask = Tensor([0], dtype=mstype.bfloat16).reshape(1, 1)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=self.config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=self.config.rms_norm_eps)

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
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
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
        attn_output = self.attn(
            q,
            k,
            v,
            key_cache,
            value_cache,
            slot_mapping,
            attn_mask,
            batch_valid_length,
            q_seq_lens,
            block_tables,
        )
        output = self.o_proj(attn_output)
        return output


class vLLMQwen3DecoderLayer(nn.Cell):

    def __init__(self, config: "Qwen3Config", layer_idx: int):
        super().__init__()
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size,
                                            eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size,
                                                     eps=config.rms_norm_eps)

        self.self_attn = vLLMQwen3Attention(config, layer_idx)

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
    ) -> tuple[Tensor, Tensor]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn(
            positions,
            hidden_states,
            key_cache,
            value_cache,
            slot_mapping,
            attn_mask,
            batch_valid_length,
            q_seq_lens,
            block_tables,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class vLLMQwen3Model(Qwen3PreTrainedModel):

    def __init__(self, config: "Qwen3Config"):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size,
                                         config.hidden_size,
                                         padding_idx=self.padding_idx)
        self.layers = nn.CellList([
            vLLMQwen3DecoderLayer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self._attn_implementation = config._attn_implementation
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def construct(
        self,
        input_ids: Optional[Tensor],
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
    ) -> Union[Tensor, IntermediateTensors]:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = inputs_embeds

        for i in range(len(self.layers)):
            hidden_states = self.layers[i](
                positions,
                hidden_states,
                key_caches[i],
                value_caches[i],
                slot_mapping,
                attn_mask,
                batch_valid_length,
                q_seq_lens,
                block_tables,
            )

        hidden_states = self.norm(hidden_states)
        return hidden_states

    def load_weights(self, *args, **kwargs):
        pass


class vLLMQwen3ForCausalLM(Qwen3PreTrainedModel):

    def __init__(self, config):
        super().__init__(config)
        self.model = vLLMQwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Dense(config.hidden_size,
                                config.vocab_size,
                                has_bias=False)

        # Initialize weights and apply final processing
        self.post_init()


class Qwen3ForCausalLM(MindONEModelBase):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        # create model
        qwen3_mindone = vLLMQwen3ForCausalLM.from_pretrained(
            vllm_config.model_config.model, mindspore_dtype=mstype.bfloat16)
        self.model, self.lm_head = qwen3_mindone.model, qwen3_mindone.lm_head

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config
        self.config = config
        self.lora_config = lora_config
        self.quant_config = quant_config
        self.sampler = get_sampler()

        self.common_preprocess(vllm_config, prefix)

    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(self,
                input_ids: Tensor,
                positions: Tensor,
                intermediate_tensors: IntermediateTensors = None,
                inputs_embeds: Tensor = None,
                **kwargs) -> Union[Tensor, IntermediateTensors]:
        ori_model_inputs, is_prefill = self.prepare_base_inputs(
            input_ids, positions)
        is_prefill = bool(is_prefill)

        model_inputs = (\
            ori_model_inputs["input_ids"],
            ori_model_inputs["position_ids"],
            ori_model_inputs["key_cache"],
            ori_model_inputs["value_cache"],
            ori_model_inputs["slot_mapping"],
            ori_model_inputs["attention_mask"],
            ori_model_inputs["batch_valid_length"],
            ori_model_inputs["q_seq_lens"],
            ori_model_inputs["block_tables"],
            intermediate_tensors,
            inputs_embeds,
        )

        # for dummy_attention_metadata
        if is_prefill and not self.set_flags:  # type: ignore
            self.set_flags = True

        # eager mode
        if self.is_eager_mode:
            set_model_context("is_prefill", is_prefill)
            model_output = self.model(*model_inputs)
            return model_output

        # graph mode
        if is_prefill:
            self.model.phase = "prefill"
            if self.prefill_graph is None:
                set_model_context("is_prefill", True)
                self.model._set_jit_graph_name("prefill")
                enable_dynamic_shape(self.model, *model_inputs)
                self.prefill_graph = ms.jit(function=self.model,
                                            jit_level="O0")
            model_output = self.prefill_graph(*model_inputs)
        else:
            self.model.phase = "increment"
            if self.decode_graph is None:
                set_model_context("is_prefill", False)
                self.model._set_jit_graph_name("decode")
                enable_dynamic_shape(self.model, *model_inputs)
                self.decode_graph = ms.jit(function=self.model, jit_level="O0")
            model_output = self.decode_graph(*model_inputs)

        return model_output
