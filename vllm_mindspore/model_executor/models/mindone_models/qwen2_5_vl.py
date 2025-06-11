# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py
#
# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright 2025 The vLLM team.
# Copyright 2025 The Qwen Team.
# Copyright 2025 The HuggingFace Inc. team.
# All rights reserved.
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
# isort: skip_file
"""Inference-only Qwen2.5-VL model compatible with HuggingFace weights."""

from collections.abc import Iterable, Mapping

# yapf:disable
from functools import cached_property, partial
from typing import Any, Optional, Union

import mindspore
import numpy as np
from mindone.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel)
from mindone.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration as MindONE_Qwen2_5_VLForConditionalGeneration)  # noqa: E501
from mindone.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLPreTrainedModel)
from mindspore import Tensor, mint, nn, ops
from mindspore.common.api import _pynative_executor
from vllm.config import VllmConfig
from vllm.model_executor.layers.sampler import SamplerOutput, get_sampler
from vllm.model_executor.sampling_metadata import SamplingMetadata
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalKwargs
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import uses_mrope

from vllm_mindspore.model_executor.models.attention_mask import (
    MultiModalLowerTriangularMask)
from vllm_mindspore.model_executor.models.interfaces import (
    MultiModalEmbeddings, SupportsMultiModal)
from vllm_mindspore.model_executor.models.mindone_models.qwen2 import (
    MindONEModelBase)
from vllm_mindspore.model_executor.models.mindone_models.qwen2 import (
    Qwen2ForCausalLM as vLLM_Qwen2ForCausalLM)
from vllm_mindspore.model_executor.models.mindone_models.qwen2 import (
    vLLMQwen2Model)
from vllm_mindspore.model_executor.models.mindone_models.utils import (
    enable_dynamic_shape)
from vllm_mindspore.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLConfig, Qwen2_5_VLDummyInputsBuilder)
from vllm_mindspore.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration as vLLM_Qwen2_5_VLForConditionalGeneration)  # noqa: E501
from vllm_mindspore.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLImageEmbeddingInputs, Qwen2_5_VLImageInputs,
    Qwen2_5_VLImagePixelInputs)
from vllm_mindspore.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLMultiModalProcessor as vLLM_Qwen2_5_VLMultiModalProcessor)
from vllm_mindspore.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLProcessingInfo, Qwen2_5_VLVideoEmbeddingInputs,
    Qwen2_5_VLVideoInputs, Qwen2_5_VLVideoPixelInputs)
from vllm_mindspore.model_executor.models.utils import (
    maybe_prefix, merge_multimodal_embeddings)
from vllm_mindspore.model_executor.utils import set_model_context
# yapf:enable


class Qwen2ForCausalLM(vLLM_Qwen2ForCausalLM):
    # rewrite __init__
    def __init__(self,
                 mindone_model: nn.Cell,
                 vllm_config: VllmConfig,
                 prefix: str = ""):
        MindONEModelBase.__init__(self, vllm_config=vllm_config, prefix=prefix)

        # create model
        self.model, self.lm_head = mindone_model.model, mindone_model.lm_head

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config
        self.config = config
        self.lora_config = lora_config
        self.quant_config = quant_config
        self.sampler = get_sampler()

        self.common_preprocess(vllm_config, prefix)
        self.casual_mask = MultiModalLowerTriangularMask(
            dtype=vllm_config.model_config.dtype,
            max_model_len=vllm_config.model_config.max_model_len)


class Qwen2_5_VLMultiModalProcessor(vLLM_Qwen2_5_VLMultiModalProcessor):
    # === Multi-Model Processor === #
    def _get_prompt_replacements(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargs,
    ) -> list[PromptReplacement]:
        hf_processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        image_processor = self.info.get_image_processor(
            **hf_processor_mm_kwargs)
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        placeholder = {
            "image": vocab[hf_processor.image_token],
            "video": vocab[hf_processor.video_token],
        }

        merge_length = image_processor.merge_size**2

        def get_replacement_qwen2vl(item_idx: int, modality: str):
            grid_thw = out_mm_kwargs[f"{modality}_grid_thw"][item_idx]
            assert isinstance(grid_thw, (mindspore.Tensor, np.ndarray))

            if isinstance(grid_thw, np.ndarray):
                num_tokens = int(np.prod(grid_thw)) // merge_length
            else:
                num_tokens = int(grid_thw.prod()) // merge_length

            return [placeholder[modality]] * num_tokens

        return [
            PromptReplacement(
                modality=modality,
                target=[placeholder[modality]],
                replacement=partial(get_replacement_qwen2vl,
                                    modality=modality),
            ) for modality in ("image", "video")
        ]


class NEW_MindONE_Qwen2_5_VLForConditionalGeneration(
        MindONE_Qwen2_5_VLForConditionalGeneration):
    # === Multi-Model Model === #
    # replace qwen2 model to vLLM (with PA)
    def __init__(self, config):
        Qwen2_5_VLPreTrainedModel.__init__(self, config)

        self.visual = Qwen2_5_VisionTransformerPretrainedModel(
            config.vision_config)
        self.model = vLLMQwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = mint.nn.Linear(config.hidden_size,
                                      config.vocab_size,
                                      bias=False)
        self.rope_deltas = None  # cache rope_deltas here

        # Initialize weights and apply final processing
        self.post_init()


@MULTIMODAL_REGISTRY.register_processor(
    Qwen2_5_VLMultiModalProcessor,
    info=Qwen2_5_VLProcessingInfo,
    dummy_inputs=Qwen2_5_VLDummyInputsBuilder,
)
class Qwen2_5_VLForConditionalGeneration(MindONEModelBase, SupportsMultiModal):

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config: Qwen2_5_VLConfig = vllm_config.model_config.hf_config
        multimodal_config = vllm_config.model_config.multimodal_config

        self.config = config
        self.multimodal_config = multimodal_config

        mindone_model = NEW_MindONE_Qwen2_5_VLForConditionalGeneration.from_pretrained(  # noqa: E501
            vllm_config.model_config.model,
            mindspore_dtype=mindspore.bfloat16)

        self.visual = mindone_model.visual
        self.language_model = Qwen2ForCausalLM(
            mindone_model, vllm_config, maybe_prefix(prefix, "language_model"))

        self.set_modules({
            "visual": self.visual,
            "language_model": self.language_model
        })

        self.casual_mask = self.language_model.casual_mask
        self.kv_caches = self.language_model.kv_caches
        self.is_eager_mode = vllm_config.model_config.enforce_eager
        self.prefill_graph = None
        self.decode_graph = None

    @cached_property
    def sampler(self):
        if hasattr(self.language_model, "sampler"):
            return self.language_model.sampler

        return get_sampler()

    def _validate_and_reshape_mm_tensor(self, mm_input: object,
                                        name: str) -> mindspore.Tensor:
        if not isinstance(mm_input, (mindspore.Tensor, list)):
            raise ValueError(f"Incorrect type of {name}. "
                             f"Got type: {type(mm_input)}")
        if isinstance(mm_input, mindspore.Tensor):
            if mm_input.ndim == 2:
                return mm_input
            if mm_input.ndim != 3:
                raise ValueError(f"{name} should be 2D or batched 3D tensor. "
                                 f"Got ndim: {mm_input.ndim} "
                                 f"(shape={mm_input.shape})")
            return ops.concat(list(mm_input))
        else:
            return ops.concat(mm_input)

    def _parse_and_validate_image_input(
            self, **kwargs: object) -> Optional[Qwen2_5_VLImageInputs]:
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)

        if pixel_values is None and image_embeds is None:
            return None

        if pixel_values is not None:
            pixel_values = self._validate_and_reshape_mm_tensor(
                pixel_values, "image pixel values")
            image_grid_thw = self._validate_and_reshape_mm_tensor(
                image_grid_thw, "image grid_thw")

            if not isinstance(pixel_values, (mindspore.Tensor, list)):
                raise ValueError("Incorrect type of image pixel values. "
                                 f"Got type: {type(pixel_values)}")

            return Qwen2_5_VLImagePixelInputs(
                type="pixel_values",
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )

        if image_embeds is not None:
            image_embeds = self._validate_and_reshape_mm_tensor(
                image_embeds, "image embeds")
            image_grid_thw = self._validate_and_reshape_mm_tensor(
                image_grid_thw, "image grid_thw")

            if not isinstance(image_embeds, mindspore.Tensor):
                raise ValueError("Incorrect type of image embeddings. "
                                 f"Got type: {type(image_embeds)}")
            return Qwen2_5_VLImageEmbeddingInputs(
                type="image_embeds",
                image_embeds=image_embeds,
                image_grid_thw=image_grid_thw,
            )

        return None

    def _parse_and_validate_video_input(
            self, **kwargs: object) -> Optional[Qwen2_5_VLVideoInputs]:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_embeds = kwargs.pop("video_embeds", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        second_per_grid_ts = kwargs.pop("second_per_grid_ts", None)

        if pixel_values_videos is None and video_embeds is None:
            return None

        if pixel_values_videos is not None:
            pixel_values_videos = self._validate_and_reshape_mm_tensor(
                pixel_values_videos, "video pixel values")
            video_grid_thw = self._validate_and_reshape_mm_tensor(
                video_grid_thw, "video grid_thw")

            return Qwen2_5_VLVideoPixelInputs(
                type="pixel_values_videos",
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
            )

        if video_embeds is not None:
            video_embeds = self._validate_and_reshape_mm_tensor(
                video_embeds, "video embeds")
            video_grid_thw = self._validate_and_reshape_mm_tensor(
                video_grid_thw, "video grid_thw")

            if not isinstance(video_embeds, mindspore.Tensor):
                raise ValueError("Incorrect type of video embeddings. "
                                 f"Got type: {type(video_embeds)}")
            return Qwen2_5_VLVideoEmbeddingInputs(
                type="video_embeds",
                video_embeds=video_embeds,
                video_grid_thw=video_grid_thw,
            )

        return None

    def _process_image_input(
            self, image_input: Qwen2_5_VLImageInputs
    ) -> tuple[mindspore.Tensor, ...]:

        grid_thw = image_input["image_grid_thw"]
        assert grid_thw.ndim == 2
        # grid_thw_list = grid_thw.tolist()

        if image_input["type"] == "image_embeds":
            image_embeds = image_input["image_embeds"].type(self.visual.dtype)
        else:
            pixel_values = image_input["pixel_values"].type(self.visual.dtype)
            image_embeds = self.visual(pixel_values, grid_thw=grid_thw)

        # Split concatenated embeddings for each image item.
        merge_size = self.visual.spatial_merge_size
        sizes = grid_thw.prod(-1) // merge_size // merge_size

        return image_embeds.split(sizes.tolist())

    def _process_video_input(
            self, video_input: Qwen2_5_VLVideoInputs
    ) -> tuple[mindspore.Tensor, ...]:

        grid_thw = video_input["video_grid_thw"]
        assert grid_thw.ndim == 2
        # grid_thw_list = grid_thw.tolist()

        if video_input["type"] == "video_embeds":
            video_embeds = video_input["video_embeds"].type(self.visual.dtype)
        else:
            pixel_values_videos = video_input["pixel_values_videos"].type(
                self.visual.dtype)
            video_embeds = self.visual(pixel_values_videos, grid_thw=grid_thw)

        # Split concatenated embeddings for each video item.
        merge_size = self.visual.spatial_merge_size
        sizes = grid_thw.prod(-1) // merge_size // merge_size

        return video_embeds.split(sizes.tolist())

    _parse_and_validate_multimodal_inputs = (
        vLLM_Qwen2_5_VLForConditionalGeneration.
        _parse_and_validate_multimodal_inputs)
    get_multimodal_embeddings = (
        vLLM_Qwen2_5_VLForConditionalGeneration.get_multimodal_embeddings)

    def get_input_embeddings(
        self,
        input_ids: mindspore.Tensor,
        multimodal_embeddings: Optional[MultiModalEmbeddings] = None,
    ) -> mindspore.Tensor:
        inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        if multimodal_embeddings is not None:
            inputs_embeds = merge_multimodal_embeddings(
                input_ids,
                inputs_embeds,
                multimodal_embeddings,
                [self.config.image_token_id, self.config.video_token_id],
            )
        return inputs_embeds

    def get_input_embeddings_v0(
        self,
        input_ids: mindspore.Tensor,
        image_input: Optional[Qwen2_5_VLImageInputs] = None,
        video_input: Optional[Qwen2_5_VLVideoInputs] = None,
    ) -> mindspore.Tensor:
        inputs_embeds = self.get_input_embeddings(input_ids)
        if image_input is not None:
            image_embeds = self._process_image_input(image_input)
            inputs_embeds = merge_multimodal_embeddings(
                input_ids,
                inputs_embeds,
                image_embeds,
                placeholder_token_id=self.config.image_token_id,
            )

        if video_input is not None:
            video_embeds = self._process_video_input(video_input)
            inputs_embeds = merge_multimodal_embeddings(
                input_ids,
                inputs_embeds,
                video_embeds,
                placeholder_token_id=self.config.video_token_id,
            )
        return inputs_embeds

    def run_language_model(
        self,
        input_ids: Tensor,
        positions: Tensor,
        intermediate_tensors: IntermediateTensors = None,
        inputs_embeds: Tensor = None,
    ):
        ori_model_inputs, is_prefill = self.prepare_base_inputs(
            input_ids, positions)
        is_prefill = bool(is_prefill)
        if inputs_embeds is None:
            inputs_embeds = self.language_model.model.embed_tokens(input_ids)
        input_ids = None

        # keep position.ndim to 2, for work on mindspore dynamic shape
        if positions.ndim == 1:
            positions = positions[None]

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
            hidden_states = self.language_model.model(*model_inputs)
            return hidden_states

        # graph mode
        if is_prefill:
            self.language_model.model.phase = "prefill"
            if self.prefill_graph is None:
                set_model_context("is_prefill", True)
                self.language_model.model._set_jit_graph_name("prefill")
                enable_dynamic_shape(self.language_model.model, *model_inputs)
                self.prefill_graph = mindspore.jit(
                    function=self.language_model.model, jit_level="O0")
            hidden_states = self.prefill_graph(*model_inputs)
        else:
            self.language_model.model.phase = "increment"
            if self.decode_graph is None:
                set_model_context("is_prefill", False)
                self.language_model.model._set_jit_graph_name("decode")
                enable_dynamic_shape(self.language_model.model, *model_inputs)
                self.decode_graph = mindspore.jit(
                    function=self.language_model.model, jit_level="O0")
            hidden_states = self.decode_graph(*model_inputs)

        return hidden_states

    def forward(
        self,
        input_ids: mindspore.Tensor,
        positions: mindspore.Tensor,
        intermediate_tensors: Optional[IntermediateTensors] = None,
        inputs_embeds: Optional[mindspore.Tensor] = None,
        **kwargs: object,
    ) -> Union[mindspore.Tensor, IntermediateTensors]:
        """Run forward pass for Qwen2.5-VL.

        Args:
            input_ids: Flattened (concatenated) input_ids corresponding to a
                batch.
            positions: Flattened (concatenated) position ids corresponding to a
                batch.
                **NOTE**: If mrope is enabled (default setting for Qwen2.5-VL
                opensource models), the shape will be `(3, seq_len)`,
                otherwise it will be `(seq_len,).
            pixel_values: Pixel values to be fed to a model.
                `None` if no images are passed.
            image_grid_thw: Tensor `(n_images, 3)` of image 3D grid in LLM.
                `None` if no images are passed.
            pixel_values_videos: Pixel values of videos to be fed to a model.
                `None` if no videos are passed.
            video_grid_thw: Tensor `(n_videos, 3)` of video 3D grid in LLM.
                `None` if no videos are passed.
            second_per_grid_ts: Tensor `(num_videos)` of video time interval (
                in seconds) for each grid along the temporal dimension in the
                3D position IDs. `None` if no videos are passed.
        """

        if intermediate_tensors is not None:
            inputs_embeds = None

        # NOTE: In v1, inputs_embeds is always generated at model runner from
        # `get_multimodal_embeddings` and `get_input_embeddings`, this
        # condition is only for v0 compatibility.
        elif inputs_embeds is None:
            image_input = self._parse_and_validate_image_input(**kwargs)
            video_input = self._parse_and_validate_video_input(**kwargs)

            if image_input is None and video_input is None:
                inputs_embeds = None
            else:
                if uses_mrope(self.config):
                    assert positions.ndim == 2 and positions.size(0) == 3, (
                        "multimodal section rotary embedding requires "
                        f"(3, seq_len) positions, but got {positions.size()}")
                inputs_embeds = self.get_input_embeddings_v0(
                    input_ids,
                    image_input=image_input,
                    video_input=video_input)
                input_ids = None

        hidden_states = self.run_language_model(input_ids, positions,
                                                intermediate_tensors,
                                                inputs_embeds)

        return hidden_states

    def compute_logits(
        self,
        hidden_states: mindspore.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[mindspore.Tensor]:
        return self.language_model.compute_logits(hidden_states,
                                                  sampling_metadata)

    def sample(
        self,
        logits: mindspore.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> Optional[SamplerOutput]:
        next_token = self.language_model.sample(logits, sampling_metadata)
        _pynative_executor.sync()
        return next_token

    def load_weights(self, weights: Iterable[tuple[str, mindspore.Tensor]]):
        self.language_model.load_weights()
