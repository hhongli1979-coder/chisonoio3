# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/vllm-project/vllm-ascend/blob/v0.7.3/vllm_ascend/lora/punica_wrapper/punica_npu.py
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

# isort: skip_file
"""Punica wrapper for NPU."""
from typing import Callable, Optional

from mindspore import mint, nn, Parameter, ops, dtype
from mindspore.common import dtype as mstype
from mindspore.common.initializer import initializer
from mindspore.ops.auto_generate import grouped_matmul_v4, GroupedMatmul
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
import vllm.envs as envs
from vllm_mindspore.lora.ops.torch_ops.lora_ops import (
    bgmv_expand, bgmv_expand_slice, bgmv_shrink, sgmv_expand,
    sgmv_expand_slice, sgmv_shrink, einsum_ms)
from vllm_mindspore.model_executor.utils import get_model_context, set_model_context


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase, nn.Cell):
    """
    PunicaWrapperAtlas is designed to manage and provide metadata for the punica
    kernel. The main function is to maintain the state information for
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    def __init__(self, max_num_batched_tokens, max_batches, device, **kwargs):
        nn.Cell.__init__(self)
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches,
                                   device)
        self.max_loras = kwargs["max_loras"]
        self.gmm = GroupedMatmul(split_item=3, group_type=0)
        self.group_list = Parameter(initializer("ones", self.max_loras, dtype.int64), name="group_list")
        self.lora_indices = Parameter(initializer("ones", self.max_loras, dtype.int64), name="lora_indices")

    def sgmv_shrink(self,
                    inputs,
                    lora_a_weights,
                    group_list,
                    scaling,
                    ):
        outputs = grouped_matmul_v4([inputs], [lora_a_weights],
                                    group_list=group_list,
                                    split_item=3,
                                    group_type=0,
                                    group_list_type=1)[0]
        return outputs

    def bgmv_shrink(self,
                    inputs,
                    lora_a_weights,
                    lora_indices_tensor,
                    scaling=1.0):
        selected_loras = lora_a_weights[lora_indices_tensor]
        inputs = inputs.astype(lora_a_weights[0].dtype)
        outputs = ops.matmul(inputs.unsqueeze(1), selected_loras).squeeze(1)
        return outputs

    def sgmv_expand_slice(self,
                    inputs,
                    lora_b_weights,
                    group_list
                    ):
        outputs = grouped_matmul_v4([inputs], [lora_b_weights],
                                    group_list=group_list,
                                    split_item=3,
                                    group_type=0,
                                    group_list_type=1)[0]
        return outputs

    def bgmv_expand_slice(self,
                    inputs,
                    lora_b_weights,
                    lora_indices_tensor):
        selected_loras = lora_b_weights[lora_indices_tensor]
        inputs = inputs.astype(lora_b_weights[0].dtype)
        outputs = ops.matmul(inputs.unsqueeze(1), selected_loras).squeeze(1)
        return outputs

    def update_metadata(
            self,
            mapping: "LoRAMapping",
            lora_index_to_id: list[Optional[int]],
            max_loras: int,
            vocab_size: int,
            extra_vocab_size: int,
            long_lora_context: Optional["LongContextLoRAContext"] = None,
            **kwargs):
        self._update_base_metadata(mapping, lora_index_to_id, max_loras,
                                   vocab_size, extra_vocab_size,
                                   long_lora_context)
        self._update_prefill_metadata(self.token_lora_indices)
        if mapping.is_prefill:
            # Update metadata required for prefill-related operators.
            self.is_prefill = True
        else:
            self.is_prefill = False
        _, seq_len, lora_indices, _, _, _ = self.prefill_metadata
        new_tensor = ops.zeros(self.max_loras, dtype=self.group_list.dtype)
        new_tensor[lora_indices] = seq_len
        self.group_list.set_data(new_tensor.astype(dtype.int64))
        set_model_context("no_lora", self.no_lora)

    def add_lora_embedding(self,
                           y,
                           x,
                           lora_b_stacked,
                           add_inputs=True,
                           **kwargs) -> None:
        """
        Applies lora  specifically for VocabParallelEmbeddingWithLoRA.

        Semantics:
            y += x @ lora_b_stacked

        Args:
            y (ms.Tensor): Output tensor.
            x (ms.Tensor): Input tensor.
            lora_b_stacked (ms.Tensor): lora_b's weights.
            add_inputs (bool): Default to True.
        """
        # No LoRA request, so return directly
        if self.no_lora:
            return
        # Embedding layer only need expand op
        expand_fun: Callable = (self._expand_prefill
                                if self.is_prefill else self._expand_decode)
        expand_fun(y, x, lora_b_stacked, add_inputs)

    def add_lora_logits(self,
                        y,
                        x,
                        lora_a_stacked,
                        lora_b_stacked,
                        scale,
                        *,
                        buffer=None,
                        **kwargs) -> None:
        """
        Applies lora  specifically for LogitsProcessorWithLoRA.

        Semantics:
            buffer = (x @ lora_a_stacked) * scale
            y += buffer @ lora_b_stacked

        Args:
            y (ms.Tensor): Output tensor.
            x (ms.Tensor): Input tensor.
            lora_a_stacked (ms.Tensor): lora_a's weights.
            lora_b_stacked (ms.Tensor):lora_b's weights.
            scale (float): Scaling factor.
            buffer (Optional[ms.Tensor]):Default to None.
        """
        # No LoRA request, so return directly
        if self.no_lora:
            return
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.shape[-1]
        if buffer is None:
            # We set the buffer to be float32 by default, consistent with the
            # triton op
            buffer = ops.zeros((x.shape[0], r), dtype=mstype.float32)
        # LogitsProcessorWithLoRA always using bgmv.
        bgmv_shrink(x, lora_a_stacked, buffer, self.sampler_indices, scale)
        bgmv_expand(buffer,
                    lora_b_stacked,
                    y,
                    self.sampler_indices,
                    add_inputs=True)
        y.view_as(y_org)

    def construct(self,
                  y,
                  x,
                  lora_a_stacked,
                  lora_b_stacked,
                  lora_bias_stacked,
                  scale,
                  **kwargs):
        if get_model_context("no_lora"):
            return y
        x = x.reshape(-1, x.shape[-1])
        orign_shape = y.shape
        y = y.reshape(-1, y.shape[-1])
        if lora_bias_stacked is not None:
            selected_loras_bias = lora_bias_stacked[self.token_lora_indices]
            y = ops.add(y, selected_loras_bias)
        if not envs.VLLM_USE_V1:
            shrink_outputs = self.sgmv_shrink(x, lora_a_stacked, self.group_list, scale)
            expand_outputs = self.sgmv_expand_slice(shrink_outputs, lora_b_stacked, self.group_list)
        else:
            if get_model_context("is_prefill"):
                shrink_outputs = self.sgmv_shrink(x, lora_a_stacked, self.group_list, scale)
                expand_outputs = self.sgmv_expand_slice(shrink_outputs, lora_b_stacked, self.group_list)
            else:
                shrink_outputs = self.bgmv_shrink(x, lora_a_stacked, self.token_lora_indices, scale)
                expand_outputs = self.bgmv_expand_slice(shrink_outputs, lora_b_stacked, self.token_lora_indices)
        outputs = ops.add(y, expand_outputs)
        outputs = outputs.reshape(orign_shape)
        return outputs
