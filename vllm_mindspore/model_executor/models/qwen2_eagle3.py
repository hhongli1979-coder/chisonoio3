#!/usr/bin/env python3
# encoding: utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
# Copyright 2024 The vLLM team.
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
from typing import (TYPE_CHECKING, Dict, Iterable, List, Optional, Set, Tuple,
                    Union)

if TYPE_CHECKING:
    from transformers import Qwen2Config
else:
    Qwen2Config = None
import pprint
from datetime import datetime

import mindspore as ms
import numpy as np
import vllm.envs as envs
from mindspore import Parameter, Tensor, jit, mint, mutable, nn, ops
from mindspore.common import dtype as mstype
from vllm.attention.backends.abstract import AttentionType
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
from vllm.distributed.parallel_state import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.sequence import IntermediateTensors

from vllm_mindspore.attention import Attention
from vllm_mindspore.model_executor.layers.layernorm import RMSNorm
from vllm_mindspore.model_executor.layers.linear import (
    MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear)
from vllm_mindspore.model_executor.layers.logits_processor import \
    LogitsProcessor
from vllm_mindspore.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
from vllm_mindspore.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead, VocabParallelEmbedding)
from vllm_mindspore.model_executor.model_loader.weight_utils import \
    default_weight_loader
from vllm_mindspore.model_executor.models.attention_mask import \
    LowerTriangularMask
from vllm_mindspore.model_executor.models.model_base import (AttentionWrapper,
                                                             MsModelBase,
                                                             NativeModel)
from vllm_mindspore.model_executor.models.qwen2 import Qwen2Attention, Qwen2MLP
from vllm_mindspore.model_executor.models.utils import (
    PPMissingLayer, make_empty_intermediate_tensors_factory, make_layers,
    maybe_prefix)
from vllm_mindspore.utils import FORMAT_TYPE, STR_DTYPE_TO_MS_DTYPE, is_310p
from vllm_mindspore.v1.attention.backends.ms_attn import MsAttentionMetadata
from vllm_mindspore.model_executor.utils import set_model_context

class Qwen2DecoderLayer(nn.Cell):
    def __init__(
        self,
        config: Qwen2Config,
        prefix: str = "",
        params_dtype: Optional["mstype.Type"] = mstype.float16,
        cache_config: Optional[CacheConfig] = None,
        quant_config: Optional[QuantizationConfig] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.total_num_heads
        self.total_num_kv_heads = config.num_key_value_heads
        rope_theta = getattr(config, "rope_theta", 1000000)
        rope_scaling = getattr(config, "rope_scaling", None)

        # By default, Qwen2 uses causal attention as it is a decoder-only model.
        # You can override the HF config with `is_causal=False` to enable
        # bidirectional attention, which is used in some embedding models
        # (e.g. Alibaba-NLP/gte-Qwen2-7B-instruct)
        if getattr(config, "is_causal", True):
            attn_type = AttentionType.DECODER
        else:
            attn_type = AttentionType.ENCODER_ONLY

        self.self_attn = Qwen2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rope_theta=rope_theta,
            cache_config=cache_config,
            quant_config=quant_config,
            rope_scaling=rope_scaling,
            prefix=f"{prefix}.self_attn",
        )
        self.self_attn.qkv_proj = QKVParallelLinear(
            hidden_size=2 * self.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn.qkv_proj",
        )
        self.mlp = Qwen2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size,
                                       eps=config.rms_norm_eps,
                                       params_dtype=params_dtype,)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,
                                                eps=config.rms_norm_eps,
                                                params_dtype=params_dtype,)
        self.hidden_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, params_dtype=params_dtype)

    def construct(
        self,
        positions: Tensor,
        embeds: Tensor,
        hidden_states: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
        residual: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        # Self Attention
        residual = hidden_states
        embeds = self.input_layernorm(embeds)
        hidden_states = self.hidden_norm(hidden_states)

        hidden_states = ms.mint.cat([embeds, hidden_states], -1)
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
        # Fully Connected
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

class Qwen2Model(nn.Cell):

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id=0, prefix: str = ""):
        super().__init__()
        config = vllm_config.speculative_config.draft_model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size
        self.embed_tokens = VocabParallelEmbedding(
            self.config.vocab_size,
            self.config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.start_layer, self.end_layer = get_pp_indices(
            config.num_hidden_layers, get_pp_group().rank_in_group, get_pp_group().world_size
        )

        self.layers = nn.CellList([
            Qwen2DecoderLayer(
                self.config,
                prefix=maybe_prefix(prefix, f"layers.{start_layer_id}"),
            ) for i in range(self.config.num_hidden_layers)
        ])
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], config.hidden_size))

        self.fc = mint.nn.Linear(self.config.hidden_size * 3, self.config.hidden_size, dtype=mstype.float16, bias=False)
        self.norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
            params_dtype=mstype.float16
        )
        self.draft_id_to_target_id = Parameter(
            mint.zeros((self.config.draft_vocab_size),
                        dtype=mstype.int64),
            requires_grad=False,
        )

    def construct(
        self,
        input_ids: Optional[Tensor],
        positions: Tensor,
        target_hidden_states: Tensor,
        key_caches: List[Tensor],
        value_caches: List[Tensor],
        slot_mapping: Tensor,
        attn_mask: Tensor,
        batch_valid_length: Tensor,
        q_seq_lens: Tensor,
        block_tables: Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[Tensor] = None,
    ) -> Union[Tensor, IntermediateTensors]:
        input_embeds = self.embed_tokens(input_ids)
        hidden_states = target_hidden_states
        residual = None
        hidden_states, residual = self.layers[0](
            positions,
            input_embeds,
            hidden_states,
            key_caches[0],
            value_caches[0],
            slot_mapping,
            attn_mask,
            batch_valid_length,
            q_seq_lens,
            block_tables,
            residual,
        )

        hidden_states, hidden_prenorm = self.norm(hidden_states, residual)
        return hidden_states, hidden_prenorm

    def load_weights(self, weights: Iterable[Tuple[str,Tensor]], params_dict: Dict[str, Parameter]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

        loaded_params: Set[str] = set()
        loaded_params.add("model.embed_tokens.weight")
        for name, loaded_weight in weights:
            if "t2d" in name:
                continue
            if "d2t" in name:
                name = name.replace("d2t", "draft_id_to_target_id")
                loaded_weight = ms.Tensor(loaded_weight[:], dtype=mstype.int64)
                self.draft_id_to_target_id.set_data(loaded_weight)
                loaded_params.add("model.draft_id_to_target_id")
            elif "lm_head" not in name:
                name = "model." + self.convert_weight_name(name)
            if 'midlayer.' in name:
                name = name.replace('midlayer.', 'layers.0.')

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(name)
                    break
            else:
                if name in params_dict:
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                    weight_loader(param, loaded_weight)
                    loaded_params.add(name)

        def adjust_weight(params_dict):
            if not is_310p():
                return

            target_keywords = [
                "qkv_proj.weight",
                "o_proj.weight",
                "gate_up_proj.weight",
                "down_proj.weight",
                "lm_head.weight",
            ]

            for name, param in params_dict.items():
                if any(name.endswith(keyword) for keyword in target_keywords):
                    cast_weight = ops.auto_generate.format_cast(
                        param, FORMAT_TYPE['nz'])
                    ms.runtime.synchronize()
                    param.set_data(cast_weight)

        if is_310p():
            ms.runtime.synchronize()
            adjust_weight(params_dict)
            ms.runtime.synchronize()
        return loaded_params

    def convert_weight_name(self, weight_name: str):
        """replace weight name"""
        weight_name = weight_name.replace('attention.wq.', 'self_attn.q_proj.')
        weight_name = weight_name.replace('attention.wk.', 'self_attn.k_proj.')
        weight_name = weight_name.replace('attention.wv.', 'self_attn.v_proj.')
        weight_name = weight_name.replace('attention.wo.', 'self_attn.o_proj.')

        weight_name = weight_name.replace('feed_forward.w1.', 'mlp.gate_proj.')
        weight_name = weight_name.replace('feed_forward.w2.', 'mlp.down_proj.')
        weight_name = weight_name.replace('feed_forward.w3.', 'mlp.up_proj.')
        weight_name = weight_name.replace('.attention_norm.', '.input_layernorm.')
        weight_name = weight_name.replace('.ffn_norm.', '.post_attention_layernorm.')
        weight_name = weight_name.replace('model.norm_out.weight', 'model.norm.weight')
        return weight_name

class Eagle3Qwen2ForCausalLM(MsModelBase):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    # LoRA specific attributes
    supported_lora_modules = [
        "qkv_proj",
        "o_proj",
        "gate_up_proj",
        "down_proj",
    ]
    embedding_modules = {}
    embedding_padding_modules = []
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "", start_layer_id: int = 0):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.quant_config = vllm_config.quant_config

        self.is_graph_mode = bool(not vllm_config.model_config.enforce_eager)

        config = vllm_config.speculative_config.draft_model_config.hf_config

        self.config = config
        self.target_config =  vllm_config.model_config.hf_config
        self.model_config = vllm_config.speculative_config.draft_model_config
        self.start_layer_id = start_layer_id
        self.model = Qwen2Model(vllm_config=vllm_config,
                                start_layer_id=start_layer_id,
                                prefix="model")
        self.run_model = None
        self.is_eager_mode = vllm_config.model_config.enforce_eager
        self.prefill_graph = None
        self.decode_graph = None

        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)

        self.mstype = vllm_config.model_config.dtype
        self.casual_mask = LowerTriangularMask(dtype=self.mstype,
                                               max_model_len=self.model_config.max_model_len)
        self.kv_caches = [
            AttentionWrapper() for i in range(self.config.num_hidden_layers)
        ]

        self.draft_id_to_target_id = Parameter(
            mint.zeros((config.draft_vocab_size),
                        dtype=mstype.int64),
            requires_grad=False,
        )
        compilation_config = vllm_config.compilation_config

        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        for i in range(config.num_hidden_layers):
            compilation_config.static_forward_context[str(self.target_config.num_hidden_layers + i)] = self.kv_caches[i]

        self.lm_head = ParallelLMHead(config.draft_vocab_size,
                                              config.hidden_size,
                                              params_dtype=mstype.float16,
                                              org_num_embeddings=config.draft_vocab_size,
                                              padding_size=2,
                                              prefix=maybe_prefix(prefix, "lm_head"))
        logit_scale = getattr(self.config, "logit_scale", 1.0)
        self.logits_processor = LogitsProcessor(config.draft_vocab_size, scale=logit_scale)
        self.set_modules({"model": self.model, "lm_head": self.lm_head})

    def get_kvcache(self):
        key_cache = []
        value_cache = []
        forward_context = get_forward_context()
        for i in range(self.config.num_hidden_layers):
            k_cache = self.kv_caches[i].kv_cache[  # type: ignore[attr-defined]
                forward_context.virtual_engine][0]
            v_cache = self.kv_caches[i].kv_cache[  # type: ignore[attr-defined]
                forward_context.virtual_engine][1]
            key_cache.append(k_cache)
            value_cache.append(v_cache)

        return mutable(key_cache), mutable(value_cache)

    @property
    def ready_model(self) -> nn.Cell:
        if self.model is None:
            raise RuntimeError("Model not initialized")
        return self.model

    @property
    def ready_lm_head(self) -> nn.Cell:
        if self.lm_head is None:
            raise RuntimeError("lm head not initialized")
        return self.lm_head

    def set_model_inputs(self, input_ids, position_ids, target_hidden_states, intermediate_tensors,
                         inputs_embeds):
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
        if target_hidden_states is None:
            dyn_target_hidden_states = None
        else:
            dyn_target_hidden_states = Tensor(shape=[None, None], dtype=self.mstype)
        block_size = self.cache_config.block_size
        num_kv_heads = self.model_config.get_num_kv_heads(self.parallel_config)
        head_size = self.model_config.get_head_size()
        kv_cache_shape = (None, block_size, num_kv_heads * head_size) if is_310p() \
            else (None, block_size, num_kv_heads, head_size)

        kv_cache_dtype = self.model_config.dtype if self.cache_config.cache_dtype == "auto" \
            else self.cache_config.cache_dtype
        if kv_cache_dtype in STR_DTYPE_TO_MS_DTYPE:
            kv_cache_dtype = STR_DTYPE_TO_MS_DTYPE[kv_cache_dtype]

        num_layers = 1
        # self.model_config.get_num_layers(self.parallel_config)

        dyn_key_cache = Tensor(shape=kv_cache_shape, dtype=kv_cache_dtype)
        dyn_value_cache = Tensor(shape=kv_cache_shape, dtype=kv_cache_dtype)
        dyn_key_caches = mutable([dyn_key_cache for _ in range(num_layers)])
        dyn_value_caches = mutable(
            [dyn_value_cache for _ in range(num_layers)])

        dyn_slot_mapping = Tensor(shape=[None], dtype=mstype.int32)
        dynamic_attention_mask = Tensor(shape=[None, None],
                                        dtype=self.model_config.dtype)
        dyn_batch_valid_length = Tensor(shape=[None], dtype=mstype.int32)
        dyn_block_tables = Tensor(shape=[None, None], dtype=mstype.int32)
        dyn_q_seq_lens = Tensor(shape=[None], dtype=mstype.int32)
        self.ready_model.set_inputs(
            dyn_input_ids,
            dyn_position_ids,
            dyn_target_hidden_states,
            dyn_key_caches,  # type: ignore[attr-defined]
            dyn_value_caches,
            dyn_slot_mapping,
            dynamic_attention_mask,
            dyn_batch_valid_length,
            dyn_q_seq_lens,
            dyn_block_tables,
            dyn_intermediate_tensors,
            dyn_inputs_embeds)

        dynamic_hidden_states = Tensor(shape=[None, None],
                                       dtype=self.model_config.dtype)
        self.ready_lm_head.set_inputs(
            dynamic_hidden_states)  # type: ignore[attr-defined]


    def prepare_base_inputs(self, input_ids, positions):
        attn_metadata = get_forward_context().attn_metadata
        # 0.9.1 attn_metadata[layer_name], don't have layer_name here
        # so we just take one by default
        if isinstance(attn_metadata, dict) and '28' in attn_metadata:
            attn_metadata = attn_metadata['28']
        if attn_metadata is None:
            attn_metadata = self._dummy_attention_metadata(
                input_ids, positions)
        key_cache, value_cache = self.get_kvcache()
        if not envs.VLLM_USE_V1:
            # V0
            seq_lens = attn_metadata.seq_lens
            max_query_len = attn_metadata.max_query_len
            # When Mutli-Step is enabled with Chunked-Prefill, prefills and
            # decodes are scheduled together. In the first step, all the
            # prefills turn into decodes and max_query_len will be 1.
            if self.is_multi_step_chunked_prefill and max_query_len == 1:
                query_lens = [1] * len(seq_lens)
            else:
                query_lens = attn_metadata.query_lens

            seq_lens_np = np.array(seq_lens, dtype=np.int32)
            query_lens_np = np.array(query_lens, dtype=np.int32)
            kv_cache_lens = seq_lens_np - query_lens_np
            if attn_metadata.num_decode_tokens == 0 and kv_cache_lens.max(
            ) == 0:
                is_prefill = True
            else:
                is_prefill = False
        else:
            # V1
            is_prefill = attn_metadata.max_context_lens == 0
            query_lens_np = attn_metadata.q_seq_lens_np
            seq_lens_np = attn_metadata.seq_lens_np

        if input_ids is not None:
            input_ids = input_ids.astype(ms.int32)
        q_seq_lens = ms.Tensor(query_lens_np, dtype=ms.int32)
        position_ids = ms.Tensor(positions, dtype=ms.int32)
        attention_mask = self.casual_mask.gen_attention_mask(
            is_prefill, position_ids, query_lens_np, seq_lens_np)

        model_inputs = {}
        model_inputs["input_ids"] = input_ids
        model_inputs["batch_valid_length"] = ms.from_numpy(seq_lens_np)
        model_inputs["block_tables"] = attn_metadata.block_tables + 0
        model_inputs["slot_mapping"] = attn_metadata.slot_mapping + 0
        model_inputs["position_ids"] = position_ids
        model_inputs["q_seq_lens"] = q_seq_lens
        model_inputs["attention_mask"] = attention_mask
        model_inputs["key_cache"] = key_cache
        model_inputs["value_cache"] = value_cache

        return model_inputs, is_prefill

    def prepare_inputs(self, input_ids, positions, target_hidden_states, intermediate_tensors,
                       inputs_embeds):
        model_inputs, is_prefill = self.prepare_base_inputs(
            input_ids, positions)

        new_model_inputs = {}
        new_model_inputs["input_ids"] = model_inputs["input_ids"]
        new_model_inputs["batch_valid_length"] = model_inputs[
            "batch_valid_length"]
        new_model_inputs["block_tables"] = model_inputs["block_tables"]
        new_model_inputs["slot_mapping"] = model_inputs["slot_mapping"]
        new_model_inputs["positions"] = model_inputs["position_ids"]
        new_model_inputs["q_seq_lens"] = model_inputs["q_seq_lens"]
        new_model_inputs["attn_mask"] = model_inputs["attention_mask"]
        new_model_inputs["key_caches"] = model_inputs["key_cache"]
        new_model_inputs["value_caches"] = model_inputs["value_cache"]
        new_model_inputs["target_hidden_states"] = target_hidden_states
        # for multimodal model
        new_model_inputs["intermediate_tensors"] = intermediate_tensors
        new_model_inputs["inputs_embeds"] = inputs_embeds
        # print("-" * 60)
        # print(f"attn_mask:", new_model_inputs["attn_mask"].shape)
        # print("-" * 60)
        # print("input_ids:", new_model_inputs["input_ids"])
        # print("-" * 60)
        # print("batch_valid_length:", new_model_inputs["batch_valid_length"])
        # print("-" * 60)
        # print("slot_mapping:", new_model_inputs["slot_mapping"].dtype)
        # print("-" * 60)
        # print("positions:", new_model_inputs["positions"])
        # print("-" * 60)
        # print("q_seq_lens:", new_model_inputs["q_seq_lens"])
        # print("-" * 60)
        # print("target_hidden_states:", new_model_inputs["target_hidden_states"])
        return new_model_inputs, is_prefill

    def exec_model(self,
                   input_ids: Tensor,
                   positions: Tensor,
                   target_hidden_states: Tensor,
                   intermediate_tensors: IntermediateTensors = None,
                   inputs_embeds: Tensor = None,
                   **kwargs):
        model_inputs, is_prefill = self.prepare_inputs(input_ids, positions, target_hidden_states,
                                                       intermediate_tensors,
                                                       inputs_embeds)
        # for dummy_attention_metadata
        if is_prefill and not self.set_flags:
            self.set_flags = True

        # eager mode
        if self.is_eager_mode:
            set_model_context("is_prefill", is_prefill)
            model_output = self.model(**model_inputs)
            return model_output

        # graph mode
        if is_prefill:
            self.model.phase = "prefill"
            if self.prefill_graph is None:
                set_model_context("is_prefill", True)
                self.model._set_jit_graph_name("prefill")
                self.set_model_inputs(input_ids, positions, target_hidden_states,
                                      intermediate_tensors, inputs_embeds)
                self.prefill_graph = ms.jit(function=self.model,
                                            jit_level="O0")
            model_output = self.prefill_graph(**model_inputs)
        else:
            self.model.phase = "increment"
            if self.decode_graph is None:
                set_model_context("is_prefill", False)
                self.model._set_jit_graph_name("decode")
                self.set_model_inputs(input_ids, positions, target_hidden_states,
                                      intermediate_tensors, inputs_embeds)
                self.decode_graph = ms.jit(function=self.model, jit_level="O0")
            model_output = self.decode_graph(**model_inputs)

        return model_output

    def forward(
        self,
        input_ids: Tensor,
        positions: Tensor,
        target_hidden_states: Tensor,
        intermediate_tensors: IntermediateTensors = None,
        inputs_embeds: Tensor = None,
        **kwargs
    ) -> Union[Tensor, IntermediateTensors]:
        return self.exec_model(input_ids, positions, target_hidden_states,
                                        intermediate_tensors, inputs_embeds)

    def _dummy_attention_metadata(self, input_ids: Tensor, positions: Tensor):
        if input_ids is not None:
            input_len = input_ids.shape[0]
        elif positions is not None:
            # input_ids is None in multi modal model with v1 arch
            input_len = positions.shape[-1]

        max_seq_len = ms.Tensor(input_len, dtype=ms.int32)
        seq_lengths = ms.Tensor([input_len], dtype=ms.int32)
        q_seq_lens_np = np.array([input_len], dtype=np.int32)
        seq_lens_np = np.array([input_len], dtype=np.int32)
        context_lens_tensor = ms.Tensor([0], dtype=ms.int32)

        block_tables = ms.Tensor([[0]], dtype=ms.int32)
        slot_mapping = [-1 for _ in range(input_len)]
        slot_mapping = ms.Tensor(slot_mapping, dtype=ms.int32)
        return MsAttentionMetadata(
            max_seq_len=max_seq_len,
            seq_lens=seq_lengths,
            seq_lens_np=seq_lens_np,
            block_tables=block_tables,
            slot_mapping=slot_mapping,
            q_seq_lens_np=q_seq_lens_np,
            context_lens=context_lens_tensor,
            # To enforce prefill and decode are both complied in warmup process.
            # So set max_context_lens to 0 for prefill and 1 for decode.
            max_context_lens=0 if not self.set_flags else 1,
            query_start_loc=None,
            num_prompt_tokens=seq_lengths)

    def load_weights(self, weights: Iterable[Tuple[str, Tensor]]) -> Set[str]:
        params_dict = self.get_params_dict()
        return self.model.load_weights(weights, params_dict)

    def sample(
        self, logits: Tensor, sampling_metadata: SamplingMetadata
    ) -> Optional[SamplerOutput]:
        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def compute_logits(
        self,
        hidden_states: Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[Tensor]:
        logits = self.logits_processor(self.lm_head, hidden_states, sampling_metadata)
        base = ms.mint.arange(self.config.draft_vocab_size)
        targets = base + self.model.draft_id_to_target_id
        logits_new = logits.new_full((
            logits.shape[0],
            self.config.vocab_size,
        ), float('-inf'))
        logits_new[:, targets] = logits
        return logits_new

    def combine_hidden_states(
        self,
        hidden_states: Tensor,
    ) -> Tensor:
        # combine multiple auxiliary hidden states returned by eagle3
        return self.model.fc(hidden_states)
