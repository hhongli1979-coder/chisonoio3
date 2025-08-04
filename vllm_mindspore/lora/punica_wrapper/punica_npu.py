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
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

from vllm_mindspore.lora.ops.torch_ops.lora_ops import (
    bgmv_expand, bgmv_expand_slice, bgmv_shrink, sgmv_expand,
    sgmv_expand_slice, sgmv_shrink, sort_lora_by_token_count)
from vllm_mindspore.model_executor.utils import get_model_context


# The platforms that are compatible with the PyTorch-native implementation can
# inherit this class
class PunicaWrapperNPU(PunicaWrapperBase, nn.Cell):
    """
    PunicaWrapperNPU is designed to manage and provide metadata for the punica 
    kernel. The main function is to maintain the state information for 
    Multi-LoRA, and to provide the interface for the pytorch punica ops.
    """

    def __init__(self, max_num_batched_tokens, max_batches, device, **kwargs):
        nn.Cell.__init__(self)
        PunicaWrapperBase.__init__(self, max_num_batched_tokens, max_batches,
                                   device)
        self.max_loras = kwargs["max_loras"]
        self.group_list = Parameter(initializer("ones", self.max_loras, dtype.int64), name="group_list")
        self.lora_indices = Parameter(initializer("ones", self.max_loras, dtype.int64), name="lora_indices")

    def _shrink_prefill(
        self,
        x,
        w_t_all,
        scale,
    ):
        return sgmv_shrink(  # type: ignore
            x,
            w_t_all,
            self.group_list,
            *self.prefill_metadata,
            scale,
        )

    def _shrink_decode(
        self,
        x,
        w_t_all,
        scale,
    ):
        return bgmv_shrink(x, w_t_all, self.token_lora_indices, scale)

    def _expand_prefill(
        self,
        y,
        x,
        w_t_all,
        add_inputs,
    ):
        sgmv_expand(  # type: ignore
            x,
            w_t_all,
            y,
            *self.prefill_metadata,
            add_inputs,
        )

    def _expand_decode(
        self,
        y,
        x,
        w_t_all,
        add_inputs,
    ):
        bgmv_expand(x, w_t_all, y, self.token_lora_indices, add_inputs)

    def _expand_slice_prefill(
        self,
        y,
        x,
        w_t_all,
        y_offset,
        y_slice_size,
        add_inputs,
    ):
        return sgmv_expand_slice(  # type: ignore
            x,
            w_t_all,
            y,
            self.group_list,
            *self.prefill_metadata,
            y_offset,
            y_slice_size,
            add_inputs,
        )

    def _expand_slice_decode(
        self,
        y,
        x,
        w_t_all,
        y_offset,
        y_slice_size,
        add_inputs,
    ):
        return bgmv_expand_slice(x, w_t_all, y, self.token_lora_indices, y_offset,
                          y_slice_size, add_inputs)

    def _apply_expand(
        self,
        y,
        x,
        w_t_all,
        y_offset,
        y_slice_size,
        add_inputs,
    ):
        """
        Perform the ` y[:,y_offset:y_offset+y_slice_size]+=x@w_t_all` 
        computation, which is suitable for the
        GEMM of lora'b.
        """

        expand_slice_fun: Callable = (self._expand_slice_prefill
                                      if get_model_context("is_prefill") else
                                      self._expand_slice_decode)
        return self._expand_slice_prefill(y, x, w_t_all, y_offset, y_slice_size, add_inputs)

    def _apply_shrink(self, x, w_t_all, scale):
        """
        Perform the ` y+=x@w_t_all` computation, which is suitable for the
        GEMM of lora'a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
        """
        # y_org = y
        # y = y.view(-1, y.shape[-1])
        shrink_fun: Callable = (self._shrink_prefill
                                if get_model_context("is_prefill") else self._shrink_decode)
        # y =  shrink_fun(x, w_t_all, scale)
        return self._shrink_prefill(x, w_t_all, scale)

    def _apply_bias(
        self,
        indices,
        output,
        output_slices: tuple[int, ...],
        lora_bias_stacked,
    ):
        """Applies bias to output

        Input shapes:
            lora_bias_stacked:      3 element tuple of (num_loras, output_dim)
            indices:           (batch_size)
            output:            (batch_size, q_slice_size + 2*kv_slice_size)
            output_slices:     n-1 element tuple of (slice_size...),
                            where n is number of slices
        """
        org_output = output
        output = output.view(-1, output.shape[-1])
        indices = indices.view(-1)

        bias = lora_bias_stacked.view(-1, lora_bias_stacked.shape[-1])
        bias = bias[indices]
        bias[indices == -1] = 0
        output = ops.add(output, bias)
        return output.view_as(org_output)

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
        if mapping.is_prefill:
            # Update metadata required for prefill-related operators.
            self._update_prefill_metadata(self.token_lora_indices)
            self.is_prefill = True
        else:
            self.is_prefill = False
        _, seq_len, lora_indices, _, _, _ = self.prefill_metadata
        sorted_ids, sorted_counts = sort_lora_by_token_count(
                lora_indices, seq_len)
        group_list = sorted_counts
        if len(group_list) < self.max_loras:
            new_tensor = mint.zeros(self.max_loras,
                                        dtype=group_list.dtype)
            new_tensor[:group_list.size(0)] = group_list
            group_list = new_tensor
        self.group_list.set_data(group_list.astype(dtype.int64))
        # if len(lora_indices) > self.max_loras:
        #     self.group_list.set_data(seq_len[:self.max_loras].astype(dtype.int64))
        #     self.lora_indices.set_data(lora_indices[:self.max_loras].astype(dtype.int64))
        # elif len(lora_indices) < self.max_loras:
        #     pad_len = int(self.max_loras - len(lora_indices))
        #     lora_indices = ops.pad(lora_indices, (0, pad_len), mode='constant', value=0)
        #     seq_len = ops.pad(seq_len, (0, pad_len), mode='constant', value=0)
        #     self.group_list.set_data(seq_len.astype(dtype.int64))
        #     self.lora_indices.set_data(lora_indices.astype(dtype.int64))
        # else:
        #     self.group_list.set_data(seq_len.astype(dtype.int64))
        #     self.lora_indices.set_data(lora_indices.astype(dtype.int64))


    def add_shrink(self, x, lora_a_stacked, scale, **kwargs):
        """
        Performs GEMM  for multiple slices of lora_a.
        When `is_prefill is` true, it indicates that it is currently the
        prefill stage, and the `_shrink_prefill` function should be called.
        Otherwise, it is the decode stage, and the _shrink_decode function
        should be called.
            
        Semantics:
        for i in range(len(lora_a_stacked)):
            y[i] += (x @ lora_a_stacked[i]) * scale
        
        Args:
            y (Union[Tuple[ms.Tensor, ...], ms.Tensor]): Output tensors
            x (ms.Tensor): Input tensor
            lora_a_stacked (Tuple[ms.Tensor, ...]): lora_a's weights
            scale (float): Scaling factor for the operation
        """

        x = x.view(-1, x.shape[-1])
        # TODO fuse these kernels
        # for slice_idx in range(len(lora_a_stacked)):
        y = self._apply_shrink(x, lora_a_stacked,
                           scale)
        return y

    def add_expand(self,
                   y,
                   x,
                   lora_b_stacked,
                   lora_bias_stacked,
                   output_slices,
                   offset_start=0,
                   add_inputs=True,
                   **kwargs) -> None:
        """
        Performs GEMM and bias addition for multiple slices of lora_b.
      
        Semantics:
            for i in range(len(lora_b_stacked)):
                slice = output_slices[i]
                y[:, offset:offset+slice] += x[i] @ lora_b_stacked[i] + 
                    lora_bias_stacked[i] 
                offset += slice
            
        Args:
            y (ms.Tensor): Output tensor.
            x (Union[Tuple[ms.Tensor, ...], ms.Tensor]): Input tensors
            lora_b_stacked (Tuple[ms.Tensor, ...]): lora_b's weight
            lora_bias_stacked (Optional[Tuple[ms.Tensor, ...]]): 
                bias's weight
            output_slices (Tuple[int, ...]): Every slice's size
            add_inputs (bool):  Defaults to True.
        """
        y_org = y
        y = y.view(-1, y.shape[-1])
        offset_left = offset_start
        if lora_bias_stacked is not None:
            y = self._apply_bias(self.token_lora_indices, y, output_slices,
                              lora_bias_stacked)
        y = self._apply_expand(
            y,
            x,
            lora_b_stacked,
            offset_left,
            output_slices,
            add_inputs=add_inputs,
        )
        return y.view_as(y_org)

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
        #No LoRA request, so return directly
        if self.no_lora:
            return
        # Embedding layer only need expand op
        expand_fun: Callable = (self._expand_prefill
                                if self.is_prefill else self._expand_decode)
        return expand_fun(y, x, lora_b_stacked, add_inputs)

    def add_lora_linear(self,
                        y,
                        x,
                        lora_a_stacked,
                        lora_b_stacked,
                        lora_bias_stacked,
                        scale,
                        output_slices,
                        *,
                        buffer=None,
                        **kwargs) -> None:
        """
        Applicable to linear-related lora. 

        Semantics:
            for i in range(len(lora_a_stacked)):
                y[i] += (
                    x[i].unsqueeze(0)
                    @ lora_a_stacked[indices[i], layer_idx, :, :]
                    @ lora_b_stacked[indices[i], layer_idx, :, :]
                    * scale
                    ).squeeze(0)+lora_bias_stacked[i]

        Args:
            y (ms.Tensor): Output tensor. Will be changed in-place.
            x (ms.Tensor): Input tensor
            lora_a_stacked (Tuple[ms.Tensor, ...]): lora_a's weight.
            lora_b_stacked (Tuple[ms.Tensor, ...]): lora_b's weight.
            lora_bias_stacked (Optional[Tuple[ms.Tensor, ...]]): lora's bias.
            scale (float): Scaling factor.
            output_slices (Tuple[int, ...]): Every slice's size.
            buffer (Optional[Tuple[ms.Tensor, ...]]): Defaults to None.
        """
        #No LoRA request, so return directly
        if self.no_lora:
            return
        x = x.reshape(-1, x.shape[-1])
        # assert len(lora_a_stacked) == len(lora_b_stacked) == len(output_slices)
        if lora_bias_stacked is not None:
            y = self._apply_bias(self.token_lora_indices, y, output_slices,
                                 lora_bias_stacked)

        buffer = self.add_shrink(x, lora_a_stacked, scale, **kwargs)
        y = self.add_expand(y,
                        buffer,
                        lora_b_stacked,
                        None,
                        output_slices,
                        add_inputs=True,
                        **kwargs)
        return y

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
        #No LoRA request, so return directly
        if self.no_lora:
            return
        y_org = y
        y = y.view(-1, y.shape[-1])
        x = x.view(-1, x.shape[-1])
        r = lora_b_stacked.shape[-1]
        if buffer is None:
            # We set the buffer to be float32 by default, consistent with the
            # triton op
            buffer = mint.zeros((x.shape[0], r), dtype=mstype.float32)
        # LogitsProcessorWithLoRA always using bgmv.
        bgmv_shrink(x, lora_a_stacked, buffer, self.sampler_indices, scale)
        bgmv_expand(buffer,
                    lora_b_stacked,
                    y,
                    self.sampler_indices,
                    add_inputs=True)
        y.view_as(y_org)

    def construct(self, *args, **kwargs):
        return self.add_lora_linear(*args, **kwargs)
