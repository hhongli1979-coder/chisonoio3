# SPDX-License-Identifier: Apache-2.0

# Communication functions are adapted from
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/entrypoints/chat_utils.py
#
# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright 2024-2025 The vLLM team.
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

from typing import Optional

def _placeholder_str(self, modality, current_count: int) -> Optional[str]:
    # TODO: Let user specify how to insert image tokens into prompt
    # (similar to chat template)
    hf_config = self._model_config.hf_config
    model_type = hf_config.model_type

    if modality in ("image", "image_embeds"):
        if model_type == "chatglm":
            return "<|begin_of_image|><|endoftext|><|end_of_image|>"
        if model_type in ("phi3_v", "phi4mm"):
            return f"<|image_{current_count}|>"
        if model_type in ("minicpmo", "minicpmv"):
            return "(<image>./</image>)"
        if model_type in ("blip-2", "florence2", "fuyu", "paligemma",
                            "pixtral", "mistral3"):
            # These models do not use image tokens in the prompt
            return None
        if model_type == "qwen":
            return f"Picture {current_count}: <img></img>"
        if model_type.startswith("llava"):
            return self._cached_token_str(self._tokenizer,
                                            hf_config.image_token_index)

        if model_type in ("aya_vision", "chameleon", "deepseek_vl_v2",
                            "internvl_chat", "ovis", "skywork_chat",
                            "NVLM_D", "h2ovl_chat", "idefics3", "smolvlm"):
            return "<image>"
        if model_type in ("mllama", "llama4"):
            return "<|image|>"
        if model_type in ("qwen2_vl", "qwen2_5_vl"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if model_type == "qwen2_5_omni":
            return "<|vision_start|><|IMAGE|><|vision_end|>"
        if model_type == "molmo":
            return ""
        if model_type == "aria":
            return "<|fim_prefix|><|img|><|fim_suffix|>"
        if model_type == "gemma3":
            return "<start_of_image>"
        if model_type == "kimi_vl":
            return "<|media_start|>image<|media_content|><|media_pad|><|media_end|>" # noqa: E501
        if model_type in ["qwen3_omni_moe", "qwen3_vl"]:
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if model_type == "glm4v":
            return "<|begin_of_image|><|image|><|end_of_image|>"

        raise TypeError(f"Unknown {modality} model type: {model_type}")
    elif modality == "audio":
        if model_type in ("ultravox", "granite_speech"):
            return "<|audio|>"
        if model_type == "phi4mm":
            return f"<|audio_{current_count}|>"
        if model_type in ("qwen2_audio", "qwen2_5_omni"):
            return (f"Audio {current_count}: "
                    f"<|audio_bos|><|AUDIO|><|audio_eos|>")
        if model_type == "minicpmo":
            return "(<audio>./</audio>)"
        if model_type == "qwen3_omni_moe":
            return "<|audio_start|><|audio_pad|><|audio_end|>"
        raise TypeError(f"Unknown model type: {model_type}")
    elif modality == "video":
        if model_type == "internvl_chat":
            return "<video>"
        if model_type in ("qwen2_vl", "qwen2_5_vl"):
            return "<|vision_start|><|video_pad|><|vision_end|>"
        if model_type == "qwen2_5_omni":
            return "<|vision_start|><|VIDEO|><|vision_end|>"
        if model_type in ("minicpmo", "minicpmv"):
            return "(<video>./</video>)"
        if model_type.startswith("llava"):
            return self._cached_token_str(self._tokenizer,
                                            hf_config.video_token_index)
        if model_type in ["qwen3_omni_moe", "qwen3_vl"]:
            return "<|vision_start|><|video_pad|><|vision_end|>"
        if model_type == "glm4v":
            return "<|begin_of_video|><|video|><|end_of_video|>"
        raise TypeError(f"Unknown {modality} model type: {model_type}")
    else:
        raise TypeError(f"Unknown modality: {modality}")
