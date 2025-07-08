# SPDX-License-Identifier: Apache-2.0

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
from collections.abc import Iterable
from typing import (TYPE_CHECKING, Dict, Iterable, List, Optional, Set, Tuple,
                    Union)
from typing import Any, Optional, Union, Dict, Tuple, List

if TYPE_CHECKING:
    from transformers import DeepseekV3Config
else:
    DeepseekV3Config = None

import math
import numpy as np
import mindspore as ms
from mindspore import Tensor, nn, Parameter, mint, ops
from mindspore import Tensor, nn, mutable
from mindspore.common import dtype as mstype

from transformers import PretrainedConfig
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.distributed import (get_pp_group, get_tensor_model_parallel_world_size,
                              get_dp_group, get_ep_group)
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import IntermediateTensors

from vllm_mindspore.attention import Attention
from vllm_mindspore.model_executor.layers.activation import SiluAndMul
from vllm_mindspore.model_executor.layers.fused_moe import FusedMoE
from vllm_mindspore.model_executor.layers.layernorm import RMSNorm
from vllm_mindspore.model_executor.layers.linear import (
    MergedColumnParallelLinear, QKVParallelLinear, ReplicatedLinear,
    ColumnParallelLinear, RowParallelLinear)
from vllm_mindspore.model_executor.layers.logits_processor import (
    LogitsProcessor)
from vllm_mindspore.model_executor.layers.rotary_embedding import get_rope
from vllm_mindspore.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead, VocabParallelEmbedding)
from vllm_mindspore.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_mindspore.model_executor.models.utils import (
    extract_layer_index, is_pp_missing_parameter,
    make_empty_intermediate_tensors_factory, make_layers, maybe_prefix)
from vllm_mindspore.model_executor.models.model_base import NativeModel
from vllm_mindspore.model_executor.layers.sampler import (SamplerOutput,
                                                          get_sampler)
from vllm_mindspore.utils import STR_DTYPE_TO_MS_DTYPE

logger = init_logger(__name__)


class DeepseekV3MLP(nn.Cell):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj")
        self.down_proj = RowParallelLinear(intermediate_size,
                                           hidden_size,
                                           bias=False,
                                           quant_config=quant_config,
                                           reduce_results=reduce_results,
                                           prefix=f"{prefix}.down_proj")
        if hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {hidden_act}. "
                             "Only silu is supported for now.")
        self.act_fn = SiluAndMul()

    def construct(self, x, dp_pad_index, dp_unpad_index, dp_pad_index_with_offset,
                  dp_unpad_index_total_with_offset):
        # zhq: TODO
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class DeepseekV3MoE(nn.Cell):
    r"""
    This is an implementation of self-attention mechanism in DeepSeek-V3.

    Args:
        - **config** (Config): Model config of DeepSeek-V3.

    Inputs:
        - **x** (Tensor): Should be `[batch, seq_length, hidden_size]`. Float tensor.

    Outputs:
        - **output** (Tensor): The output of this layer after mapping. The shape is `[batch, seq_length, hidden_size]`.
    """

    def __init__(self, config, quant_config, prefix):
        super(DeepseekV3MoE, self).__init__()
        self.config = config
        self.quant_config = quant_config
        self.prefix = prefix

        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = config.routed_scaling_factor

        # zhq: ep_group needed
        self.ep_group = get_ep_group().device_group
        self.ep_rank = self.ep_group.rank()
        self.ep_size = self.ep_group.size()

        self.n_routed_experts: int = config.n_routed_experts
        self.n_shared_experts: int = config.n_shared_experts

        """zhq: needed?
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported activation: {config.hidden_act}. "
                             "Only silu is supported for now.")
        """



        self.gate = ReplicatedLinear(config.hidden_size,
                                     config.n_routed_experts,
                                     bias=False,
                                     quant_config=None,
                                     prefix=f"{prefix}.gate")
        self.gate.e_score_correction_bias = 0.1 # zhq: TODO

        # Load balancing settings. zhq: needed?
        logger.warning(
            config
        )

        parallel_config = get_current_vllm_config().parallel_config
        parallel_config.num_redundant_experts = 0

        logger.warning(
            parallel_config
        )

        self.n_redundant_experts = parallel_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = (self.n_logical_experts +
                                   self.n_redundant_experts)
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size

        self.physical_expert_start = (self.ep_rank *
                                      self.n_local_physical_experts)
        self.physical_expert_end = (self.physical_expert_start +
                                    self.n_local_physical_experts)

        self.experts = FusedMoE(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            topk_group=config.topk_group,
            prefix=f"{prefix}.experts",
            scoring_func=config.scoring_func,
            e_score_correction_bias=self.gate.e_score_correction_bias,
            num_redundant_experts=self.n_redundant_experts)

        if config.n_shared_experts is not None:
            intermediate_size = (config.moe_intermediate_size *
                                 config.n_shared_experts)

            self.shared_experts = DeepseekV3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=self.experts.must_reduce_shared_expert_outputs(
                ),
                prefix=f"{prefix}.shared_experts",
            )


    def construct(self, hidden_states: Tensor, dp_pad_index, dp_unpad_index,
                  dp_pad_index_with_offset, dp_unpad_index_total_with_offset) -> Tensor:
        # NOTE: hidden_states can have either 1D or 2D shape.
        orig_shape = hidden_states.shape
        hidden_dim = hidden_states.shape[-1]
        hidden_states = hidden_states.view(-1, hidden_dim)
        if self.n_shared_experts is not None:
            shared_output = self.shared_experts(hidden_states,
                                                dp_pad_index,
                                                dp_unpad_index,
                                                dp_pad_index_with_offset,
                                                dp_unpad_index_total_with_offset
                                                )
        router_logits, _ = self.gate(hidden_states)
        final_hidden_states = self.experts(hidden_states=hidden_states,
                                           router_logits=router_logits,
                                           dp_pad_index=dp_pad_index,
                                           dp_unpad_index=dp_unpad_index,
                                           dp_pad_index_with_offset=dp_pad_index_with_offset,
                                           dp_unpad_index_total_with_offset=dp_unpad_index_total_with_offset)
        if shared_output is not None:
            if hidden_states.dtype != torch.float16:
                final_hidden_states = final_hidden_states + shared_output
            else:
                # Fix FP16 overflow
                # See DeepseekV3DecoderLayer for more details.
                final_hidden_states = final_hidden_states + shared_output \
                    * (1. / self.routed_scaling_factor)

        if self.tp_size > 1:
            final_hidden_states = (
                self.experts.maybe_all_reduce_tensor_model_parallel(
                    final_hidden_states))

        return final_hidden_states.view(num_tokens, hidden_dim)


class DeepseekV3Attention(nn.Cell):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        rope_theta: float = 10000,
        rope_scaling: Optional[dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        head_dim: Optional[int] = None,
        kv_lora_rank: int =512,
        q_lora_rank: int =1536,
        qk_rope_head_dim: int =64,
        v_head_dim: int =128,
        qk_nope_head_dim: int =128,
        rms_norm_eps: float = 1e-06,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0

        self.head_dim = head_dim or (hidden_size // self.total_num_heads)
        self.kv_lora_rank = kv_lora_rank         # 512
        self.q_lora_rank = q_lora_rank           # 1536
        self.qk_rope_head_dim = qk_rope_head_dim # 64
        self.qk_nope_head_dim = qk_nope_head_dim # 128
        self.v_head_dim = v_head_dim             # 128
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim # 192 = 128 + 64

        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.rotary_emb = get_rope(
            qk_rope_head_dim,            # 64
            rotary_dim=qk_rope_head_dim, # 64
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )

        input_layout = "TH"
        scale = 1. / math.sqrt(self.q_head_dim)
        pre_tokens = 2147483647
        next_tokens = 2147483647

        self.reshape_and_cache = ops.auto_generate.ReshapeAndCache()
        self.flash_attention = ops.operations.nn_ops.FlashAttentionScore(head_num=num_heads,
                                                   scale_value=scale,
                                                   pre_tokens=pre_tokens,
                                                   next_tokens=next_tokens,
                                                   input_layout=input_layout)
        self.paged_attention = ops.auto_generate.PagedAttention(head_num=self.num_heads,
                                              scale_value=scale,
                                              kv_head_num=1,
                                              mla_v_dim=self.kv_lora_rank)

        self.q_a_proj = ReplicatedLinear(
            self.hidden_size,  # 7168
            self.q_lora_rank,  # 1536
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.q_a_proj"
        )

        self.q_a_layernorm = RMSNorm(self.q_lora_rank, rms_norm_eps)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,  # 1536
            self.total_num_heads * self.q_head_dim,  # 128 * 192
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.q_b_proj"
        )

        # 1. kv_a_proj_with_mqa: kv latent vector; 2. kv_a_layernorm: latent vector of kv normalization
        self.kv_a_proj_with_mqa = ReplicatedLinear(
            self.hidden_size, # 7168
            self.kv_lora_rank + self.qk_rope_head_dim, # 576 = 512 + 64
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.kv_a_proj_with_mqa"
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, rms_norm_eps)
        self.kv_b_proj_k = ColumnParallelLinear(
            self.kv_lora_rank, # 512
            self.total_num_heads * self.qk_nope_head_dim, # 128 * 128
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.kv_b_proj_k"
        )

        self.kv_b_proj_v = ColumnParallelLinear(
            self.kv_lora_rank, # 512
            self.total_num_heads * self.v_head_dim,  # 128 * 128
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.kv_b_proj_v"
        )

        self.o_proj = RowParallelLinear(self.total_num_heads * self.v_head_dim,
                                        hidden_size,
                                        bias=False,
                                        quant_config=quant_config,
                                        prefix=f"{prefix}.o_proj")

        self.reshape = ops.Reshape()
        self.tile_kv = ops.Tile()
        self.dim_slice_4d = ops.Slice()
        self.kpe_concat = ops.Concat(1)
        self.pe_concat = ops.Concat(2)
        self.qabsorb_k_matmul = ops.BatchMatMul()
        self.outabsorb_v_matmul = ops.BatchMatMul(transpose_b=True)

    def construct(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        key_cache: Tensor,
        is_prefill: bool,
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
    ) -> Tensor:
        # calculate q
        q = self.q_a_proj(hidden_states) # (t, 7168) -> (t, 1536)
        norm_q = self.q_a_layernorm(q)
        q = self.q_b_proj(norm_q)        # (t, 1536) -> (t, head * 192)
        q = self.reshape(q, (-1, self.num_heads, self.q_head_dim)) # (t, 1536) -> (t, head, 192)

        # calculate k(v)
        latent_kv_all = self.kv_a_proj_with_mqa(hidden_states) # (t, 7168) -> (t, 576)
        latent_kv, k_pe = mint.split(latent_kv_all, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)  # (t, 576) -> (t, 512), (t, 64)
        i_kv = self.kv_a_layernorm(latent_kv)

        # q， k rope
        q_nope, q_pe = mint.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1) # (t, head, 192) -> (t, head, 128), (t, head, 64)
        q_pe = self.reshape(q_pe, (-1, self.num_heads * self.qk_rope_head_dim))  # (t, head, 64)  -> (t, head * 64)
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe, batch_valid_length, is_prefill)
        q_pe = self.reshape(q_pe, (-1, self.num_heads, self.qk_rope_head_dim))   # (t, head * 64) -> (t, head, 64)

        # k reshape_and_cache
        key_states_cache = mint.cat((i_kv, k_pe), 1) # (t, 512) (t, 64) -> (t, 576)
        key_states_cache = key_states_cache.contiguous() # for pynaitve key_states_cache need contiguous
        key_out = self.reshape_and_cache(key_states_cache, None, key_cache, None, slot_mapping)
        q_nope = ops.depend(q_nope, key_out)

        if is_prefill:
            # q
            query_states = mint.cat((q_nope, q_pe), 2) # (t, head, 128), (t, head, 64) -> (t, head, 192)

            # k
            k_pe = self.reshape(k_pe, (-1, 1, self.qk_rope_head_dim)) # (t, 1, 64)
            k_pe = self.tile_kv(k_pe, (1, self.num_heads, 1))     # (t, head, 64)
            o_k_nope = self.kv_b_proj_k(i_kv) # (t, 512) (512, head * 128) -> (t, head * 128)
            k_nope = self.reshape(o_k_nope, (-1, self.num_heads, self.qk_nope_head_dim))
            key_states = self.pe_concat((k_nope, k_pe))   # (t, head, 128), (t, head, 64) -> (t, head, 192)

            # v
            o_v = self.kv_b_proj_v(i_kv) # (t, 512) (512, head * 128) -> (t, head * 128)
            value_states = self.reshape(o_v, (-1, self.num_heads, self.v_head_dim)) # (t, head, 128)
            # It's not necessary. Just fa is not support k != v. V just (t, head, 128)
            value_states = self.pe_concat((value_states, k_pe)) # (t, head, 128), (t, head, 64) -> (t, head, 192)

            # attention
            query_states = self.reshape(query_states, (-1, self.num_heads * self.q_head_dim))
            key_states = self.reshape(key_states, (-1, self.num_heads * self.q_head_dim))
            value_states = self.reshape(value_states, (-1, self.num_heads * self.q_head_dim))
            _, _, _, context_layer = self.flash_attention(query_states, key_states, value_states, None, None, None, attn_mask,
                                                          None, actual_seq_qlen=batch_valid_length,
                                                          actual_seq_kvlen=batch_valid_length) # (t, head, 128)
            context_layer = context_layer.view(-1, self.num_heads, self.q_head_dim)
            context_layer = self.dim_slice_4d(context_layer, (0, 0, 0), (-1, self.num_heads, self.v_head_dim)) # slice 192->128
        else:
            # q,  k_absorb
            q_absorb = self.kv_b_proj_k.weight.view(self.num_heads, self.qk_nope_head_dim, self.kv_lora_rank)
            q_nope = self.qabsorb_k_matmul(q_nope.transpose(1, 0, 2), q_absorb).transpose(1, 0, 2) #  (head, t, 128) (head, 128, 512) -> (head, t, 512) -> (t, head, 512)
            query_states = self.pe_concat((q_nope, q_pe)) # (t, head, 512) (t, head, 64) -> (t, head, 576)
            query_states = self.reshape(query_states, (-1, self.n_local_heads * (self.kv_lora_rank + self.qk_rope_head_dim))) # 2维

            # attention
            context_layer = self.paged_attention(query_states, key_cache, key_cache, block_tables, batch_valid_length,
                                                 None, None, attn_mask, q_seq_lens) # will slice out -> 512
            context_layer = context_layer.view(-1, self.num_heads, self.kv_lora_rank) # (t, head, 512)

            # out, v_absorb
            out_absorb = self.kv_b_proj_v.weight.view(self.num_heads, self.v_head_dim, self.kv_lora_rank)
            context_layer = self.outabsorb_v_matmul(context_layer.transpose(1, 0, 2), out_absorb).transpose(1, 0, 2) # (head, t, 512) (head, 128, 512) -> (head, t, 128) ->(t, head, 128)

        attn_out = context_layer.view(-1, self.num_heads * self.v_head_dim) # (t, head, 128)
        output, _ = self.o_proj(attn_out) # wo (t, head, 128) (head*128, 7168) -> (t, 7168)
        return output

class DeepseekV3DecoderLayer(nn.Cell):

    def __init__(
        self,
        config: DeepseekV3Config,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings",
                                          8192)
        layer_idx = int(prefix.split(sep='.')[-1])
        self.layer_idx = layer_idx
        self.self_attn = DeepseekV3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            head_dim=None,
            kv_lora_rank=config.kv_lora_rank,
            q_lora_rank=config.q_lora_rank if hasattr(config, "q_lora_rank") else None,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            rms_norm_eps=config.rms_norm_eps,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )

        if (config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0):
            self.mlp = DeepseekV3MoE(
                config=config,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        else:
            self.mlp = DeepseekV3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.mlp",
            )
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps)
        self.routed_scaling_factor = config.routed_scaling_factor


    def construct(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        key_cache: Tensor,
        is_prefill: bool,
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
    ) -> Tensor:

        # Self Attention
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states, key_cache,
                                       is_prefill, slot_mapping,
                                       attn_mask, batch_valid_length,
                                       q_seq_lens, block_tables)
        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states, residual)
        hidden_states = self.mlp(hidden_states, dp_pad_index, dp_unpad_index,
                                 dp_pad_index_with_offset, dp_unpad_index_total_with_offset)
        return hidden_states, residual


class DeepseekV3Model(nn.Cell):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.config = config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens")

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekV3DecoderLayer(
                config=config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], config.hidden_size))

    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.embed_tokens(input_ids)

    def construct(
        self,
        input_ids: Tensor,
        positions: Tensor,
        key_caches: List[Tensor],
        is_prefill: bool,
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[Tensor] = None,
        dp_pad_index = None,
        dp_unpad_index: Optional[Tensor] = None,
        dp_pad_index_total_with_offset: Optional[Tensor] = None,
        dp_unpad_index_total_with_offset: Optional[Tensor] = None,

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
            hidden_states, residual = layer(positions, hidden_states,
                                            key_caches[i - self.start_layer],
                                            is_prefill, slot_mapping,
                                            attn_mask, batch_valid_length,
                                            q_seq_lens, block_tables, residual,
                                            dp_pad_index, dp_unpad_index,
                                            dp_pad_index_total_with_offset,
                                            dp_unpad_index_total_with_offset)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors({
                "hidden_states": hidden_states,
                "residual": residual
            })
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, Tensor]],
                     params_dict: Dict[str, Parameter]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        # zhq: needed?
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts,
            num_redundant_experts=self.num_redundant_experts)

        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            if "kv_b_proj" in name and name not in params_dict:
                k_name = name.replace("kv_b_proj", "kv_b_proj_k")
                v_name = name.replace("kv_b_proj", "kv_b_proj_v")

                loaded_weight = loaded_weight.reshape(self.config.num_attention_heads, self.config.qk_nope_head_dim + self.config.v_head_dim, -1)
                k_weight = loaded_weight[:, :self.config.qk_nope_head_dim, :].reshape(self.config.num_attention_heads * self.config.qk_nope_head_dim, -1)
                v_weight = loaded_weight[:, self.config.qk_nope_head_dim:, :].reshape(self.config.num_attention_heads * self.config.qk_nope_head_dim, -1)

                k_param = params_dict[k_name]
                v_param = params_dict[v_name]
                k_param.weight_loader(k_param, k_weight)
                v_param.weight_loader(v_param, v_weight)
                loaded_params.add(k_name)
                loaded_params.add(v_name)
                continue

            # TODO
            # spec_layer = get_spec_layer_idx_from_weight_name(self.config, name)
            # if spec_layer is not None:
            #     continue  # skip spec decode layers for main model

            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if (("mlp.experts." in name) and name not in params_dict):
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if is_pp_missing_parameter(name, self):
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    # Anyway, this is an expert weight and should not be
                    # attempted to load as other weights later
                    is_expert_weight = True

                    # Do not modify `name` since the loop may continue here
                    # Instead, create a new variable
                    name_mapped = name.replace(weight_name, param_name)

                    if is_pp_missing_parameter(name_mapped, self):
                        continue

                    param = params_dict[name_mapped]
                    weight_loader = param.weight_loader

                    success = weight_loader(param,
                                            loaded_weight,
                                            name_mapped,
                                            shard_id=shard_id,
                                            expert_id=expert_id,
                                            return_success=True)
                    if success:
                        name = name_mapped
                        break
                else:
                    if is_expert_weight:
                        # We've checked that this is an expert weight
                        # However it's not mapped locally to this rank
                        # So we simply skip it
                        continue

                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue

                    # Remapping the name of FP8 kv-scale.
                    # zhq: needed?
                    # name = maybe_remap_kv_scale_name(name, params_dict)
                    if name is None:
                        continue

                    if is_pp_missing_parameter(name, self):
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params

class DeepseekV3ForCausalLM(NativeModel, SupportsPP):
    packed_modules_mapping = {}
    fall_back_to_pt_during_load = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.model = DeepseekV3Model(vllm_config=vllm_config,
                                     prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(config.vocab_size,
                                      config.hidden_size,
                                      quant_config=quant_config)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)
        self.expert_weights = []

        self.sampler = get_sampler()

        self.common_preprocess(vllm_config, use_mla=True, prefix=prefix)

        self.dp_pad_input = False

        self.enable_expert_parallel = False  # zhq: TODO
        # if get_dp_group().world_size > 1 and not self.parallel_config.enable_expert_parallel:

        if get_dp_group().world_size > 1 and not self.enable_expert_parallel:
            self.dp_pad_input = True
            self.dp_group = get_dp_group().device_group._name
            self.dp_world_size = get_dp_group().world_size
            self.dp_rank = get_dp_group().rank_in_group


    def get_input_embeddings(self, input_ids: Tensor) -> Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[Tensor] = None,
        **kwargs
    ) -> Union[Tensor, IntermediateTensors]:
        hidden_states = self.exec_model(input_ids, positions, intermediate_tensors,
                                        inputs_embeds)
        return hidden_states

    def sample(self, logits: Tensor,
               sampling_metadata: SamplingMetadata) -> Optional[SamplerOutput]:
        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def compute_logits(
        self,
        hidden_states: Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[Tensor]:
        logits = self.logits_processor(self.lm_head, hidden_states,
                                       sampling_metadata)
        return logits

    def load_weights(self, weights: Iterable[tuple[str,Tensor]]) -> set[str]:
        params_dict = self.get_params_dict()
        return self.model.load_weights(weights, params_dict)

    def exec_model(self,
                   input_ids: Tensor,
                   positions: Tensor,
                   intermediate_tensors: IntermediateTensors = None,
                   inputs_embeds: Tensor = None,
                   **kwargs):
        model_inputs, is_prefill = self.prepare_inputs(input_ids, positions,
                                                       intermediate_tensors,
                                                       inputs_embeds, use_mla=True)

        if self.prev_prefill != is_prefill and self.is_graph_mode:
            self.set_model_inputs(input_ids, positions, intermediate_tensors,
                                  inputs_embeds, is_prefill)
        self.prev_prefill = is_prefill

        # for dummy_attention_metadata
        if is_prefill and not self.set_flags:
            self.set_flags = True

        if self.run_model is None:
            self.run_model = ms.jit(
                function=self.model,  # type: ignore[attr-defined]
                jit_level='O0'
            ) if self.is_graph_mode else self.model  # type: ignore[attr-defined]

        if self.dp_pad_input:
            # if dp and not ep, should pad input to gather.
            token_num_total = mint.empty((self.dp_world_size, 1), dtype=ms.int32)
            send_tensor = ms.Tensor([[input_ids.shape[0]]], dtype=ms.int32)
            mint.distributed.all_gather_into_tensor(token_num_total, send_tensor,
                                                    group=self.dp_group)
            token_num_total = token_num_total.reshape(-1)
            # tokens_cumulative = mint.cumsum(token_num_total, dim=0)
            # start = 0 if self.dp_rank == 0 else tokens_cumulative[self.dp_rank - 1].item()
            # end = tokens_cumulative[self.dp_rank].item()
            # end2 = tokens_cumulative[-1].item() - end
            # dp_pad_index = ms.Tensor([0, 0, start, end2], dtype=ms.int32)
            token_num_total = token_num_total.asnumpy()
            token_num_total_cumsum = np.cumsum(token_num_total)
            max_token_num = token_num_total.max()
            total_pad_num = max_token_num - token_num_total
            this_pad_num = total_pad_num[self.dp_rank]

            dp_unpad_index = ms.Tensor(np.arange(token_num_total[self.dp_rank]), dtype=ms.int32)
            dp_pad_index = ms.Tensor(np.pad(dp_unpad_index, (0, this_pad_num)), dtype=ms.int32)

            # dp_pad_index_total_with_offset = [np.pad(np.arange(token_num_total[rank]), (0, total_pad_num[rank]))
            #                                   for rank in range(self.dp_world_size)]
            dp_pad_index_total_with_offset = [np.pad(np.arange(0 if rank == 0 else token_num_total_cumsum[rank - 1],
                                                               token_num_total_cumsum[rank]), (0, total_pad_num[rank]))
                                                               for rank in range(self.dp_world_size)]

            dp_pad_index_total_with_offset = np.concatenate(dp_pad_index_total_with_offset, axis=0)
            dp_pad_index_total_with_offset = ms.Tensor(dp_pad_index_total_with_offset, dtype=mstype.int32)


            dp_unpad_index_total_with_offset = [np.arange(token_num_total[rank]) + rank * max_token_num
                                                for rank in range(self.dp_world_size)]
            dp_unpad_index_total_with_offset = np.concatenate(dp_unpad_index_total_with_offset, axis=0)
            dp_unpad_index_total_with_offset = ms.Tensor(dp_unpad_index_total_with_offset, dtype=mstype.int32)


        model_output = self.run_model(  # type: ignore[misc]
            input_ids=model_inputs["input_ids"],
            positions=model_inputs["position_ids"],
            key_caches=model_inputs["key_cache"],
            is_prefill=is_prefill,
            slot_mapping=model_inputs["slot_mapping"],
            attn_mask=model_inputs["attention_mask"],
            batch_valid_length=model_inputs["batch_valid_length"],
            q_seq_lens=model_inputs["q_seq_lens"],
            block_tables=model_inputs["block_tables"],
            intermediate_tensors=model_inputs["intermediate_tensors"],
            inputs_embeds=model_inputs["inputs_embeds"],
            dp_pad_index=dp_pad_index if self.dp_pad_input else None,
            dp_unpad_index=dp_unpad_index if self.dp_pad_input else None,
            dp_pad_index_total_with_offset=dp_pad_index_total_with_offset if self.dp_pad_input else None,
            dp_unpad_index_total_with_offset=dp_unpad_index_total_with_offset if self.dp_pad_input else None
        )

        return model_output


    def set_model_inputs(self, input_ids, position_ids, intermediate_tensors,
                         inputs_embeds, is_prefill):
        if input_ids is None:
            dyn_input_ids = None
        else:
            dyn_input_ids = ms.Tensor(shape=[None] * input_ids.ndim,
                                      dtype=mstype.int32)

        if position_ids is None:
            dyn_position_ids = None
        else:
            dyn_position_ids = ms.Tensor(shape=[None] * position_ids.ndim,
                                         dtype=mstype.int32)

        if inputs_embeds is None:
            dyn_inputs_embeds = None
        else:
            dyn_inputs_embeds = ms.Tensor(shape=[None] * inputs_embeds.ndim,
                                          dtype=inputs_embeds.dtype)

        if intermediate_tensors is None:
            dyn_intermediate_tensors = None
        else:
            dyn_intermediate_tensors = ms.Tensor(
                shape=[None] * intermediate_tensors.ndim,
                dtype=intermediate_tensors.dtype)

        block_size = self.cache_config.block_size
        num_kv_heads = self.model_config.get_num_kv_heads(self.parallel_config)
        head_size = self.model_config.get_head_size()
        kv_cache_shape = (None, block_size, num_kv_heads, head_size)

        kv_cache_dtype = self.model_config.dtype if self.cache_config.cache_dtype == "auto" \
            else self.cache_config.cache_dtype
        if kv_cache_dtype in STR_DTYPE_TO_MS_DTYPE:
            kv_cache_dtype = STR_DTYPE_TO_MS_DTYPE[kv_cache_dtype]

        num_layers = self.model_config.get_num_layers(self.parallel_config)

        dyn_key_cache = Tensor(shape=kv_cache_shape, dtype=kv_cache_dtype)
        dyn_key_caches = mutable([dyn_key_cache for _ in range(num_layers)])

        dyn_slot_mapping = Tensor(shape=[None], dtype=mstype.int32)
        dynamic_attention_mask = Tensor(shape=[None, None],
                                        dtype=self.model_config.dtype)
        dyn_batch_valid_length = Tensor(shape=[None], dtype=mstype.int32)
        dyn_q_seq_lens = Tensor(shape=[None], dtype=mstype.int32)
        dyn_block_tables = Tensor(shape=[None, None], dtype=mstype.int32)
        dyn_dp_pad_index = Tensor(shape=[None], dtype=mstype.int32) if self.dp_pad_input else None
        dyn_dp_unpad_index = Tensor(shape=[None], dtype=mstype.int32) if self.dp_pad_input else None
        dyn_dp_pad_index_with_offset = Tensor(shape=[None], dtype=mstype.int32) if self.dp_pad_input else None
        dp_unpad_index_total_with_offset = Tensor(shape=[None], dtype=mstype.int32) if self.dp_pad_input else None


        self.model.set_inputs(
            dyn_input_ids,
            dyn_position_ids,
            dyn_key_caches,  # type: ignore[attr-defined]
            is_prefill,
            dyn_slot_mapping,
            dynamic_attention_mask,
            dyn_batch_valid_length,
            dyn_q_seq_lens,
            dyn_block_tables,
            dyn_intermediate_tensors,
            dyn_inputs_embeds,
            dyn_dp_pad_index,
            dyn_dp_unpad_index,
            dyn_dp_pad_index_with_offset,
            dp_unpad_index_total_with_offset)

        dynamic_hidden_states = Tensor(shape=[None, None],
                                       dtype=self.model_config.dtype)
        self.lm_head.set_inputs(
            dynamic_hidden_states)  # type: ignore[attr-defined]