# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The Qwen team.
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
"""Inference-only Qwen3-Omni-Moe model (thinker part)."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import partial
from typing import Any

import vllm_mindspore

import math
import numpy as np
# import torch
from mindspore import Parameter, Tensor, mint, nn
import mindspore.mint.nn.functional as F
import mindspore as ms
from mindspore import ops
from mindspore.ops.operations.nn_ops import FlashAttentionScore
import ms_custom_ops
# from packaging.version import Version
# from transformers import PretrainedConfig
from transformers import __version__ as TRANSFORMERS_VERSION
# from transformers.feature_extraction_utils import BatchFeature

# from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
#     Qwen3OmniMoeConfig,
#     Qwen3OmniMoeThinkerConfig,
# )
# from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
#     Qwen3OmniMoeAudioEncoder,
# )
# from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import (
#     Qwen3OmniMoeProcessor,
# )
# from transformers.models.whisper import WhisperFeatureExtractor

# from vllm.config import VllmConfig
# from vllm.distributed import get_pp_group, \
#     get_tensor_model_parallel_world_size, get_tensor_model_parallel_rank
# from vllm.distributed import utils as dist_utils
from vllm.logger import init_logger
# from vllm.model_executor import SamplingMetadata
# from vllm_mindspore.model_executor.layers.layernorm import RMSNorm
from vllm_mindspore.model_executor.layers.linear import (ColumnParallelLinear,
                                            #    MergedColumnParallelLinear,
                                            #    QKVParallelLinear,
                                               RowParallelLinear)
# from vllm_mindspore.model_executor.layers.activation import SiluAndMul
from vllm_mindspore.model_executor.model_loader.weight_utils import default_weight_loader
# from vllm.model_executor.models.module_mapping import MultiModelKeys
# from vllm.multimodal import MULTIMODAL_REGISTRY
# from vllm.multimodal.inputs import MultiModalKwargs
# from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
# from vllm.multimodal.processing import (
#     BaseMultiModalProcessor,
#     PlaceholderFeaturesInfo,
#     PromptReplacement,
#     PromptUpdate,
# )
# from vllm.sequence import IntermediateTensors
# from vllm.transformers_utils.config import uses_mrope
# from vllm.model_executor.models.utils import init_vllm_registered_model
from vllm.config import get_current_vllm_config
# from vllm.multimodal.processing import (BaseMultiModalProcessor,
#                                         BaseProcessingInfo, PromptReplacement,
#                                         PromptUpdate, PromptUpdateDetails)
# from vllm.multimodal.profiling import BaseDummyInputsBuilder
# from vllm.transformers_utils.tokenizer import decode_tokens, encode_tokens

# from vllm_mindspore.model_executor.models.interfaces import (
#     MultiModalEmbeddings,
#     SupportsLoRA,
#     SupportsMultiModal,
# )
# from vllm_mindspore.model_executor.models.utils import (WeightsMapper,
#     maybe_prefix, merge_multimodal_embeddings)
# from vllm_mindspore.model_executor.models.model_base import NativeModel, \
#     AttentionWrapper
# from vllm_mindspore.model_executor.models.attention_mask import \
#     MultiModalLowerTriangularMask
from vllm_mindspore.model_executor.models.qwen2_5_vl import (
    # _qwen2vl_field_config,
    Qwen2_5_VisionAttention,
    Qwen2_5_VisionRotaryEmbedding,
    # Qwen2_5_VLProcessingInfo,
)
# from vllm_mindspore.model_executor.models.qwen2_audio import (
#     Qwen2AudioProcessingInfo,
#     Qwen2AudioInputs,
# )
# from vllm_mindspore.utils import is_310p
# from vllm_mindspore.model_executor.layers.logits_processor import (
#     LogitsProcessor)
# from vllm_mindspore.model_executor.layers.vocab_parallel_embedding import (
#     ParallelLMHead)
# from vllm_mindspore.model_executor.models.qwen3_moe import Qwen3MoeForCausalLM, Qwen3MoeModel
# from vllm_mindspore.model_executor.models.vision import get_llm_pos_ids_for_vision
# from vllm_mindspore.model_executor.models.qwen2_5_omni_thinker import (
#     Qwen2_5OmniConditionalGenerationMixin,
#     Qwen2_5OmniThinkerDummyInputsBuilder,
#     Qwen2_5OmniThinkerMultiModalProcessor,
#     Qwen2_5OmniThinkerProcessingInfo,
# )

from mindspore.common.api import _pynative_executor
_pynative_executor.set_enable_grad(False)

logger = init_logger(__name__)


_ACTIVATION_REGISTRY = {"gelu_pytorch_tanh": mint.nn.GELU(approximate="tanh")}

class Qwen3_VisionAttention(Qwen2_5_VisionAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.flash_attention_score = FlashAttentionScore(head_num=self.num_attention_heads_per_partition,
                                                         scale_value=1 / math.sqrt(self.hidden_size_per_attention_head),
                                                         input_layout="TH")
    def construct(
            self,
            x: Tensor,
            batch_valid_length: Tensor,
            position_embeddings: tuple[ms.Tensor, ms.Tensor],
            q_seq_lens: Tensor
    ) -> Tensor:
        seq_length = x.shape[0]
        qkv, _ = self.qkv(x)
        q, k, v = mint.split(
            qkv, (self.num_attention_heads_per_partition * self.head_dim,
                  self.num_attention_heads_per_partition * self.head_dim,
                  self.num_attention_heads_per_partition * self.head_dim), -1)

        # q/k reshape to BSND
        q = q.reshape(1, seq_length, self.num_attention_heads_per_partition,
                      self.hidden_size_per_attention_head)
        k = k.reshape(1, seq_length, self.num_attention_heads_per_partition,
                      self.hidden_size_per_attention_head)

        cos, sin = position_embeddings
        origin_dtype = q.dtype
        q, k = ms_custom_ops.apply_rotary_pos_emb_ext(q.astype(ms.float32),
                                                      k.astype(ms.float32),
                                                      cos, sin, "BSND", "half")

        # q/k reshape to TH
        q = q.astype(origin_dtype)
        k = k.astype(origin_dtype)
        q = q.reshape(seq_length, self.num_attention_heads_per_partition * self.hidden_size_per_attention_head)
        k = k.reshape(seq_length, self.num_attention_heads_per_partition * self.hidden_size_per_attention_head)
        v = v.reshape(seq_length, self.num_attention_heads_per_partition * self.hidden_size_per_attention_head)

        _, _, _, context_layer = self.flash_attention_score(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            None,
            batch_valid_length,
            q_seq_lens,
        )
        output, _ = self.proj(context_layer)
        return output

class Qwen3_VisionPatchEmbed(nn.Cell):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.hidden_size = hidden_size
        # self.dtype = get_current_vllm_config().model_config.dtype
        self.dtype = ms.bfloat16

        # Use Dense layer instead of Conv3d for MindSpore compatibility
        self.proj = ms.nn.Dense(temporal_patch_size * patch_size * patch_size * in_channels,
                                hidden_size,
                                has_bias=True,
                                dtype=self.dtype)

    def construct(self, x: ms.Tensor) -> ms.Tensor:
        x = self.proj(x)
        return x


class Qwen3_VisionMLP(nn.Cell):
    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        bias: bool = False,
        act_fn: Callable[[ms.Tensor], ms.Tensor] = F.silu,
        quant_config=None,
        prefix: str = "",
    ):
        super().__init__()
        self.linear_fc1 = ColumnParallelLinear(
            in_features,
            hidden_features,
            bias=bias,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.linear_fc1",
            params_dtype=ms.bfloat16
        )
        self.linear_fc2 = RowParallelLinear(
            hidden_features,
            in_features,
            bias=bias,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.linear_fc2",
            params_dtype=ms.bfloat16
        )
        self.act_fn = act_fn

    def forward(self, x: ms.Tensor):
        mlp_output = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return mlp_output


class Qwen3_VisionBlock(nn.Cell):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        act_fn: Callable[[ms.Tensor], ms.Tensor] = F.silu,
        norm_layer: Callable[[int], nn.Cell] | None = None,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(mint.nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        self.attn = Qwen3_VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.mlp = Qwen3_VisionMLP(
            dim,
            mlp_hidden_dim,
            act_fn=act_fn,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

    def construct(
        self,
        x: ms.Tensor,
        batch_valid_length: ms.Tensor,
        position_embeddings: ms.Tensor,
        q_seq_lens: list[int] | None = None,  # Only used for xFormers
    ) -> ms.Tensor:
        x = x + self.attn(
            self.norm1(x),
            batch_valid_length,
            position_embeddings,
            q_seq_lens
        )

        x = x + self.mlp(self.norm2(x))
        return x


class Qwen3_VisionPatchMerger(nn.Cell):
    def __init__(
        self,
        d_model: int,
        context_dim: int,
        norm_layer: Callable[[int], nn.Cell] | None = None,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)

        self.use_postshuffle_norm = use_postshuffle_norm
        if self.use_postshuffle_norm:
            context_dim = self.hidden_size

        if norm_layer is None:
            norm_layer = partial(mint.nn.LayerNorm, eps=1e-6)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.ln_q = norm_layer(
            self.hidden_size if use_postshuffle_norm else context_dim
        )
        self.mlp = nn.CellList(
            [
                ColumnParallelLinear(
                    self.hidden_size,
                    self.hidden_size,
                    bias=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp.0",
                    params_dtype=ms.bfloat16
                ),
                nn.GELU(),
                RowParallelLinear(
                    self.hidden_size,
                    d_model,
                    bias=True,
                    quant_config=quant_config,
                    prefix=f"{prefix}.mlp.2",
                    params_dtype=ms.bfloat16
                ),
            ]
        )

    def construct(self, x: ms.Tensor) -> ms.Tensor:
        if self.use_postshuffle_norm:
            x = self.ln_q(x.view(-1, self.hidden_size))
        else:
            x = self.ln_q(x).view(-1, self.hidden_size)

        mlp_fc1, mlp_act, mlp_fc2 = self.mlp
        x_parallel, _ = mlp_fc1(x)
        x_parallel = mlp_act(x_parallel)
        out, _ = mlp_fc2(x_parallel)
        return out


class Qwen3Omni_VisionTransformer(nn.Cell):
    def __init__(
        self,
        vision_config,
        norm_eps: float = 1e-6,
        quant_config=None,
        prefix: str = "",
        attn_backend_override=None,
    ) -> None:
        super().__init__()
        self.vision_config = vision_config
        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.image_size = vision_config.image_size
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.temporal_patch_size = vision_config.temporal_patch_size
        self.num_grid_per_side = self.image_size // self.patch_size
        self.apply_vit_abs_pos_embed = vision_config.apply_vit_abs_pos_embed
        self.deepstack_visual_indexes = vision_config.deepstack_visual_indexes
        # self.dtype = get_current_vllm_config().model_config.dtype
        self.dtype = ms.bfloat16

        self.patch_embed = Qwen3_VisionPatchEmbed(
            patch_size=self.patch_size,
            temporal_patch_size=self.temporal_patch_size,
            in_channels=vision_config.in_channels,
            hidden_size=self.hidden_size,
        )

        # vit pos embeding, TODO: spatial_patch_size vs patch_size
        if self.apply_vit_abs_pos_embed:
            self.pos_embed = mint.nn.Embedding(self.num_grid_per_side**2, self.hidden_size, dtype=self.dtype)
        else:
            self.pos_embed = Parameter(
                mint.empty([1, self.num_grid_per_side**2, self.hidden_size], dtype=self.dtype)
            )

        norm_layer = partial(mint.nn.LayerNorm, eps=norm_eps)
        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = Qwen2_5_VisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.CellList(
            [
                Qwen3_VisionBlock(
                    dim=self.hidden_size,
                    num_heads=self.num_heads,
                    mlp_hidden_dim=vision_config.intermediate_size,
                    act_fn=_ACTIVATION_REGISTRY[vision_config.hidden_act],
                    norm_layer=norm_layer,
                    quant_config=quant_config,
                    prefix=f"{prefix}.blocks.{layer_idx}",
                )
                for layer_idx in range(vision_config.depth)
            ]
        )
        self.merger = Qwen3_VisionPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=self.hidden_size,
            norm_layer=norm_layer,
            spatial_merge_size=self.spatial_merge_size,
            quant_config=quant_config,
            prefix=f"{prefix}.merger",
        )
        if self.deepstack_visual_indexes is not None:
            self.merger_list = nn.CellList(
                [
                    Qwen3_VisionPatchMerger(
                        d_model=vision_config.out_hidden_size,
                        context_dim=self.hidden_size,
                        spatial_merge_size=self.spatial_merge_size,
                        use_postshuffle_norm=True,
                        norm_layer=norm_layer,
                        quant_config=quant_config,
                        prefix=f"{prefix}.merger_list.{layer_idx}",
                    )
                    for layer_idx in range(len(self.deepstack_visual_indexes))
                ]
            )

    # @property
    # def dtype(self) -> ms.dtype:
    #     return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> str:
        return "Ascend"  # MindSpore device representation


    def fast_pos_embed_interpolate(self, grid_thw: list[list[int]]) -> ms.Tensor:
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        for t, h, w in grid_thw:
            h_idxs = mint.linspace(
                0, num_grid_per_side - 1, h, dtype=ms.float32
            )
            w_idxs = mint.linspace(
                0, num_grid_per_side - 1, w, dtype=ms.float32
            )

            h_floor = h_idxs.astype(ms.int64)
            w_floor = w_idxs.astype(ms.int64)
            h_ceil = mint.clamp(h_floor + 1, 0, num_grid_per_side - 1)
            w_ceil = mint.clamp(w_floor + 1, 0, num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = mint.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = mint.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = mint.meshgrid(h_ceil, w_ceil, indexing="ij")
            h_floor_grid_idx = h_floor_grid * num_grid_per_side
            h_ceil_grid_idx = h_ceil_grid * num_grid_per_side

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - dw_grid + w11

            idx00 = h_floor_grid_idx + w_floor_grid
            idx01 = h_floor_grid_idx + w_ceil_grid
            idx10 = h_ceil_grid_idx + w_floor_grid
            idx11 = h_ceil_grid_idx + w_ceil_grid

            indices = mint.stack([idx00, idx01, idx10, idx11], dim=0).reshape(4, -1)
            weights = mint.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.astype(self.dtype)

            embeds = self.pos_embed(indices)
            weighted_embeds = embeds * weights
            p0, p1, p2, p3 = weighted_embeds.unbind(dim=0)
            combined = p0 + p1 + p2 + p3

            combined = combined.view(h * w, hidden_dim)
            repeated = combined.unsqueeze(0).expand(t, -1, -1)
            repeated = repeated.view(
                t, h // m_size, m_size, w // m_size, m_size, hidden_dim
            )
            repeated = repeated.permute(0, 1, 3, 2, 4, 5).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return mint.cat(outputs, dim=0)

    def construct(
        self,
        x: ms.Tensor,
        batch_valid_length: ms.Tensor,
        q_seq_lens: ms.Tensor,
        rotary_pos_emb: ms.Tensor,
        pos_embeds: ms.Tensor,
    ) -> ms.Tensor:
        hidden_states = x.astype(self.dtype)
        hidden_states = self.patch_embed(hidden_states)

        if self.apply_vit_abs_pos_embed:
            hidden_states = hidden_states + pos_embeds
        # rotary_pos_emb = self.rot_pos_emb(grid_thw)

        # hidden_states = hidden_states.unsqueeze(1)
        seq_len, _ = x.shape
        rotary_pos_emb = rotary_pos_emb.astype(hidden_states.dtype)
        rotary_pos_emb = rotary_pos_emb.reshape(1, seq_len, 1, -1)
        emb = mint.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        position_embeddings = (mint.cos(emb), mint.sin(emb))

        hidden_states_list = []
        deepstack_visual_indexes = self.deepstack_visual_indexes

        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                batch_valid_length,
                position_embeddings,
                q_seq_lens
            )
            if (
                deepstack_visual_indexes is not None
                and layer_num in deepstack_visual_indexes
            ):
                hidden_states_list.append(hidden_states)

        hidden_states = self.merger(hidden_states)

        # processing deepstack
        if deepstack_visual_indexes is not None:
            processed_hidden_states_list = [hidden_states]
            for idx, x in enumerate(hidden_states_list):
                x = self.merger_list[idx](x)
                processed_hidden_states_list.append(x)
            # we cat the original visual features and deepstack features
            # along the feature dim
            hidden_states = mint.cat(
                processed_hidden_states_list, dim=1
            )  # [seq_len, hidden_size * (1 + depth_of_deepstack)]

        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, Tensor]],
                     params_dict: dict[str, Parameter]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("attn.qkv.", "attn.q.", "q"),
            ("attn.qkv.", "attn.k.", "k"),
            ("attn.qkv.", "attn.v.", "v"),
        ]
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if name in params_dict:
                    param = params_dict[name]
                    if "patch_embed.proj.weight" in name:
                        loaded_weight = loaded_weight[:]
                        loaded_weight = loaded_weight.reshape(loaded_weight.shape[0],
                                                              -1)
                        param.set_data(ms.Tensor(loaded_weight, dtype=param.dtype))
                    else:
                        weight_loader = getattr(param, "weight_loader",
                                                default_weight_loader)
                        weight_loader(param, loaded_weight)
        return loaded_params

    def rot_pos_emb(self, grid_thw: ms.Tensor) -> ms.Tensor:
        spatial_merge_size = vision_config.spatial_merge_size
        pos_ids = []
        for t, h, w in grid_thw:
            t, h, w = int(t.item()), int(h.item()), int(w.item())
            hpos_ids = mint.arange(h).unsqueeze(1).expand((-1, w))
            wpos_ids = mint.arange(w).unsqueeze(0).expand((h, -1))

            hpos_ids = hpos_ids.reshape(
                h // spatial_merge_size,
                spatial_merge_size,
                w // spatial_merge_size,
                spatial_merge_size,
            ).permute(0, 2, 1, 3).flatten()
            wpos_ids = wpos_ids.reshape(
                h // spatial_merge_size,
                spatial_merge_size,
                w // spatial_merge_size,
                spatial_merge_size,
            ).permute(0, 2, 1, 3).flatten()
            pos_ids.append(
                mint.tile(mint.stack([hpos_ids, wpos_ids], dim=-1), (t, 1)))
        pos_ids = mint.cat(pos_ids, dim=0)
        max_grid_size = int(grid_thw[:, 1:].max().item())
        rotary_pos_emb_full =self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb
    

from dataclasses import dataclass
@dataclass
class VisionConfig:
    patch_size: int
    temporal_patch_size: int
    in_channels: int
    depth: int
    hidden_size: int
    num_heads: int
    out_hidden_size: int
    intermediate_size: int
    rms_norm_eps: float
    spatial_merge_size: int
    attention_bias: bool
    hidden_act: str
    image_size: int
    apply_vit_abs_pos_embed: bool
    deepstack_visual_indexes: list[int] | None

vision_config = VisionConfig(
    patch_size=16,
    temporal_patch_size=2,
    in_channels=3,
    depth=27,
    hidden_size=1152,
    num_heads=16,
    out_hidden_size=2048,
    intermediate_size=3072,
    rms_norm_eps=1e-5,
    spatial_merge_size=2,
    attention_bias=False,
    hidden_act="gelu_pytorch_tanh",
    image_size=768,
    apply_vit_abs_pos_embed=True,
    deepstack_visual_indexes=[8, 16, 24],
)

network = Qwen3Omni_VisionTransformer(vision_config)

import os

# os.environ["MS_DISABLE_INTERNAL_KERNELS_LIST"] = "FlashAttentionScore"

dyn_x = ms.Tensor(shape=[None, None], dtype=ms.bfloat16) # 1932 * 1092
dyn_batch_valid_length = ms.Tensor(shape=[None], dtype=ms.int32)
dyn_q_seq_lens = ms.Tensor(shape=[None], dtype=ms.int32)
dyn_rotary_pos_emb = ms.Tensor(shape=[None, None], dtype=ms.float32)
dyn_pos_emb = ms.Tensor(shape=[None, None], dtype=ms.bfloat16)

network.set_inputs(dyn_x, dyn_batch_valid_length, dyn_q_seq_lens,
                   dyn_rotary_pos_emb, dyn_pos_emb)
network_graph = ms.jit(network, jit_level='O0')

x = ms.Tensor(shape=[(1920 / 16) * (1088 / 16), 2 * 3 * 16 * 16], dtype=ms.bfloat16) # 1932 * 1092 
grid_thw = ms.Tensor(shape=[1, 3], dtype=ms.int64)
grid_thw[0, 0] = 1
grid_thw[0, 1] = 120
grid_thw[0, 2] = 68

grid_thw_1 = grid_thw.index_select(1, ms.Tensor([1])).reshape(-1)
grid_thw_2 = grid_thw.index_select(1, ms.Tensor([2])).reshape(-1)
grid_thw_0 = grid_thw.index_select(1, ms.Tensor([0])).reshape(-1)
batch_valid_length = mint.repeat_interleave(grid_thw_1 * grid_thw_2, grid_thw_0).astype(ms.int32)

rotary_pos_emb = network.rot_pos_emb(grid_thw)
pos_emb = network.fast_pos_embed_interpolate(grid_thw.tolist())

output = network_graph(x, batch_valid_length,
                       batch_valid_length, rotary_pos_emb, pos_emb)

print(output.shape)
