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
from typing import List, Optional, Tuple
import numpy as np
import weakref

import torch
import mindspore as ms
from mindspore import Tensor

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.distributed.parallel_state import get_pp_group
from vllm.forward_context import set_forward_context
from vllm.sequence import IntermediateTensors
from vllm.model_executor.layers.fused_moe import FusedMoE
from vllm.attention.layer import Attention

from vllm_mindspore.v1.attention.backends.flash_attn import FlashAttentionMetadata

#################33
from mindspore import mutable
from vllm_mindspore.utils import get_valid_dtype
# from vllm_mindspore.utils import is_use_mla

from vllm.attention import AttentionType
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheSpec
from vllm.v1.utils import bind_kv_cache
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
from vllm.logger import logger
from vllm.distributed.parallel_state import get_pp_group
from vllm.utils import cdiv
from vllm.logger import init_logger
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
from vllm.sampling_params import SamplingType
from vllm.distributed.kv_transfer import (get_kv_transfer_group,
                                          has_kv_transfer_group)
###################
import vllm_ascend.envs as envs_ascend
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, ProfileExecuteDuration, maybe_converting_weight_acl_format


logger = init_logger(__name__)


@torch.inference_mode()
def _dummy_run(
    self,
    num_tokens: int = None,
) -> torch.Tensor:
    if num_tokens is None:
        num_tokens = self.max_num_tokens
    model = self.model
    if self.is_multimodal_model:
        input_ids = None
        inputs_embeds = self.inputs_embeds[:num_tokens]
    else:
        input_ids = self.input_ids[:num_tokens]
        inputs_embeds = None

    if self.uses_mrope:
        positions = self.mrope_positions[:, :num_tokens]
    else:
        positions_np = self.positions_np[:num_tokens]
        positions = torch.from_numpy(positions_np)

    if get_pp_group().is_first_rank:
        intermediate_tensors = None
    else:
        if self.intermediate_tensors is None:
            self.intermediate_tensors = (
                self.model.make_empty_intermediate_tensors(
                    batch_size=self.max_num_tokens,
                    dtype=self.model_config.dtype,
                    device=self.device))
        intermediate_tensors = IntermediateTensors({
            k: v[:num_tokens]
            for k, v in self.intermediate_tensors.items()
        })

    with set_forward_context(None, self.vllm_config):
        hidden_states = model(input_ids=input_ids,
                                positions=positions,
                                intermediate_tensors=intermediate_tensors,
                                inputs_embeds=inputs_embeds)
    return hidden_states


def _process_reqs(
    self,
    scheduler_output: "SchedulerOutput",
    intermediate_tensors: Optional[IntermediateTensors] = None,
) -> torch.Tensor:
    total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
    assert total_num_scheduled_tokens > 0
    num_reqs = self.input_batch.num_reqs
    assert num_reqs > 0

    num_input_tokens = total_num_scheduled_tokens

    modified_batch = self.attn_metadata_builder.reorder_batch(
        self.input_batch, scheduler_output)
    if modified_batch:
        self.input_batch.refresh_sampling_metadata()

    # OPTIMIZATION: Start copying the block table first.
    # This way, we can overlap the copy with the following CPU operations.
    self.input_batch.block_table.commit(num_reqs)

    # Get the number of scheduled tokens for each request.
    # TODO: The Python loop can be slow. Optimize.
    num_scheduled_tokens = np.empty(num_reqs, dtype=np.int32)
    num_valid_tokens = np.empty(num_reqs, dtype=np.int32)
    max_num_scheduled_tokens = 0
    for i, req_id in enumerate(self.input_batch.req_ids):
        num_tokens = scheduler_output.num_scheduled_tokens[req_id]
        num_scheduled_tokens[i] = num_tokens
        num_valid_tokens[i] = num_tokens - \
            len(scheduler_output.scheduled_spec_decode_tokens.get(req_id, []))
        max_num_scheduled_tokens = max(max_num_scheduled_tokens,
                                        num_tokens)

    # Hot-Swap lora model
    if self.lora_config:
        self.set_active_loras(self.input_batch, num_scheduled_tokens)

    # Prepare positions
    req_indices = np.repeat(self.arange_np[:num_reqs],
                            num_scheduled_tokens)
    cu_num_tokens = np.cumsum(num_scheduled_tokens)
    cumsums_offsets = np.repeat(cu_num_tokens - num_scheduled_tokens,
                                num_scheduled_tokens)
    sample_indices = cu_num_tokens - 1
    sample_indices = torch.tensor(sample_indices, device=self.device)

    arange = self.arange_np[:total_num_scheduled_tokens] - cumsums_offsets

    positions_np = self.positions_np[:total_num_scheduled_tokens]
    np.add(self.input_batch.num_computed_tokens_cpu[req_indices],
            arange,
            out=positions_np)

    if self.uses_mrope:
        self._calc_mrope_positions(scheduler_output)

    if self.uses_mrope:
        # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
        self.mrope_positions[:, :total_num_scheduled_tokens].copy_(
            self.mrope_positions_cpu[:, :total_num_scheduled_tokens],
            non_blocking=True)

    self.positions[:total_num_scheduled_tokens] = torch.from_numpy(positions_np)
    positions = self.positions[:total_num_scheduled_tokens]
    # self.positions[:total_num_scheduled_tokens].copy_(
    #     self.positions_cpu[:total_num_scheduled_tokens], non_blocking=True)
    # positions = self.positions[:num_input_tokens]


    # Get token indices.
    # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    # -> [0, 1, M, M + 1, M + 2, M + 3, M + 4, 2 * M, 2 * M + 1, 2 * M + 2]
    # where M is the max_model_len.
    token_indices = (positions_np +
                     req_indices * self.input_batch.token_ids_cpu.shape[1])

    self.input_ids[:total_num_scheduled_tokens] = torch.from_numpy(
        np.take(self.input_batch.token_ids_cpu.ravel(),
                token_indices,
                0)
    )

    # Calculate the slot mapping.
    # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    # -> [0, 0, K, K, K + 1, K + 1, K + 2, 2 * K, 2 * K, 2 * K + 1]
    # where K is the max_num_blocks_per_req and the block size is 2.
    # NOTE(woosuk): We can't simply use `token_indices // block_size` here
    # because M (max_model_len) is not necessarily divisible by block_size.
    block_table_indices = (req_indices * self.max_num_blocks_per_req +
                           positions_np // self.block_size)


    block_numbers = self.input_batch.block_table[0].block_table_np.ravel()[block_table_indices]
    block_offsets = positions_np % self.block_size
    np.add(block_numbers * self.block_size,
            block_offsets,
            out=self.slot_mapping_np[:total_num_scheduled_tokens])

    # # Prepare the attention metadata.
    self.query_start_loc_np[0] = 0
    self.query_start_loc_np[1:num_reqs + 1] = cu_num_tokens

    self.seq_lens_np[:num_reqs] = (
        self.input_batch.num_computed_tokens_cpu[:num_reqs] +
        num_scheduled_tokens)

    attn_metadata = self.attn_metadata_builder.build(
        num_reqs=num_reqs,
        num_actual_tokens=total_num_scheduled_tokens,
        max_query_len=max_num_scheduled_tokens,
        common_prefix_len=0,
    )

    input_ids = self.input_ids[:total_num_scheduled_tokens]
    attn_metadata.num_input_tokens = total_num_scheduled_tokens

    if self.is_multimodal_model:
        # Run the multimodal encoder if any.
        self._execute_mm_encoder(scheduler_output)
        mm_embeds = self._gather_mm_embeddings(scheduler_output)
    else:
        mm_embeds = []

    if self.is_multimodal_model:
        # NOTE(woosuk): To unify token ids and soft tokens (vision
        # embeddings), we always use embeddings (rather than token ids)
        # as input to the multimodal model, even when the input is text.
        input_ids = self.input_ids[:num_input_tokens]
        if mm_embeds:
            inputs_embeds = self.model.get_input_embeddings(
                input_ids, mm_embeds)
        else:
            inputs_embeds = self.model.get_input_embeddings(input_ids)
        # TODO(woosuk): Avoid the copy. Optimize.
        self.inputs_embeds[:num_input_tokens].copy_(inputs_embeds)
        inputs_embeds = self.inputs_embeds[:num_input_tokens]
        input_ids = None
    else:
        # For text-only models, we use token ids as input.
        # While it is possible to use embeddings as input just like the
        # multimodal models, it is not desirable for performance since
        # then the embedding layer is not included in the CUDA graph.
        input_ids = self.input_ids[:num_input_tokens]
        inputs_embeds = None
    if self.uses_mrope:
        positions = self.mrope_positions[:, :num_input_tokens]
    else:
        positions = self.positions[:num_input_tokens]

    # Run forward pass
        with set_forward_context(attn_metadata,
                                 self.vllm_config,
                                 num_tokens=num_input_tokens):
            with ProfileExecuteDuration().capture_async("forward"):
                self.maybe_setup_kv_connector(scheduler_output)
                model_kwargs = {}
                if self.torchair_graph_enabled:
                    model_kwargs["kv_caches"] = self.kv_caches
                    model_kwargs["attn_metadata"] = attn_metadata
                if self.torchair_graph_enabled:
                    raise RuntimeError("vllm-mindspore does not support ")
                else:
                    assert self.model is not None
                    maybe_converting_weight_acl_format(self.model,
                                                       ACL_FORMAT_FRACTAL_ND)

                    hidden_states = self.model(
                        input_ids=input_ids,
                        positions=positions,
                        intermediate_tensors=intermediate_tensors,
                        inputs_embeds=inputs_embeds,
                        **model_kwargs,
                    )


    self.maybe_wait_for_kv_save()
    finished_sending, finished_recving = self.get_finished_kv_transfer(
        scheduler_output)

    use_spec_decode = len(
            scheduler_output.scheduled_spec_decode_tokens) > 0
    if not use_spec_decode:
        # NOTE(woosuk): Due to chunked prefills, the batch may contain
        # partial requests. While we should not sample any token
        # from these partial requests, we do so for simplicity.
        # We will ignore the sampled tokens from the partial requests.
        # TODO: Support prompt logprobs.
        spec_decode_metadata = None
    else:
        # Get the number of draft tokens for each request.
        # Iterate over the dictionary rather than all requests since not all
        # requests have draft tokens.
        num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
        for req_id, draft_token_ids in (
                scheduler_output.scheduled_spec_decode_tokens.items()):
            req_idx = self.input_batch.req_id_to_index[req_id]
            num_draft_tokens[req_idx] = len(draft_token_ids)

        spec_decode_metadata = self._calc_spec_decode_metadata(
            num_draft_tokens, cu_num_tokens)
        sample_indices = spec_decode_metadata.logits_indices
    
    aux_hidden_states = None
    if self.use_aux_hidden_state_outputs:
        hidden_states, aux_hidden_states = hidden_states

    return (attn_metadata, hidden_states, spec_decode_metadata, positions,
                total_num_scheduled_tokens, sample_indices, aux_hidden_states,
                num_scheduled_tokens, finished_sending, finished_recving)


def create_block(shape, dtype, name=None, device=None):
    from mindspore import mint
    blocks = mint.empty(shape, dtype=dtype, device=device)
    return blocks


def initialize_kv_cache(self, kv_cache_config) -> None:
    import math
    from vllm_ascend.worker.npu_input_batch import InputBatch
    """
    Initialize KV cache based on `kv_cache_config`.
    Args:
        kv_cache_config: Configuration for the KV cache, including the KV 
        cache size of each layer
    """
    self.kv_cache_config = kv_cache_config
    kv_caches: Dict[str, torch.Tensor] = {}

    def align_memory(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
        data_ptr = tensor.data_ptr()
        aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
        offset = (aligned_addr - data_ptr) // tensor.element_size()
        
        return tensor[int(offset):]

    self.input_batch = InputBatch(
        max_num_reqs=self.max_num_reqs,
        max_model_len=self.model_config.max_model_len,
        max_num_batched_tokens=self.max_num_tokens,
        device=self.device,
        pin_memory=True,
        vocab_size=self.model_config.get_vocab_size(),
        block_sizes=[self.cache_config.block_size],
        is_spec_decode=bool(self.vllm_config.speculative_config),
    )

    kv_cache_sizes = {}
    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
        assert len(kv_cache_tensor.shared_by) == 1, (
            "KV cache tensor shared by multiple layers is not supported in "
            "NPU.")
        kv_cache_sizes[
            kv_cache_tensor.shared_by[0]] = kv_cache_tensor.size

    for kv_cache_group in kv_cache_config.kv_cache_groups:
        kv_cache_spec = kv_cache_group.kv_cache_spec
        for layer_name in kv_cache_group.layer_names:
            tensor_size = kv_cache_sizes[layer_name]
            assert tensor_size % kv_cache_spec.page_size_bytes == 0
            num_blocks = tensor_size // kv_cache_spec.page_size_bytes
            # `num_blocks` is the number of blocks the model runner can use.
            # `kv_cache_config.num_blocks` is the number of blocks that
            # KVCacheManager may allocate.
            # Since different GPUs may have different number of layers and
            # different memory capacities, `num_blocks` can be different on
            # different GPUs, and `kv_cache_config.num_blocks` is set to
            # the min of all `num_blocks`. Verify it here.
            assert num_blocks >= kv_cache_config.num_blocks
            alignment = 2 * 1024 * 1024
            if isinstance(kv_cache_spec, FullAttentionSpec):
                if self.vllm_config.additional_config.get(
                            "kv_cache_dtype", None) == 'int8':
                        kv_cache_shape = self.attn_backend.get_bsh_kv_cache_shape(
                            num_blocks, kv_cache_spec.block_size,
                            kv_cache_spec.num_kv_heads,
                            kv_cache_spec.head_size)
                else:
                    kv_cache_shape = self.attn_backend.get_kv_cache_shape(
                        num_blocks, kv_cache_spec.block_size, kv_cache_spec.num_kv_heads,
                        kv_cache_spec.head_size)
                dtype = kv_cache_spec.dtype
                dtype = get_valid_dtype(dtype)
                current_cache = []
                device_type = "CPU" if self.device.type == "cpu" else "Ascend"
                if self.model_config.is_deepseek_mla:
                    raise NotImplementedError(
                        "Deepseek MLA is not supported in vllm-mindspore")
                else:
                    for i in range(kv_cache_shape[0]):
                        cache_shape = kv_cache_shape[1:]
                        if self.vllm_config.kv_transfer_config is None:
                            cache_blocks = create_block(
                                cache_shape, dtype, device=device_type
                            )
                        else:
                            cache_size = math.prod(cache_shape)
                            cache_size_aligned = cache_size + alignment
                            cache_blocks = create_block(
                                cache_size_aligned, dtype, device=device_type
                            )
                            cache_blocks = align_memory(
                                    cache_blocks,
                                    alignment)[:cache_size].contiguous().view(cache_shape)
                        current_cache.append(cache_blocks)
                    kv_caches[layer_name] = tuple(current_cache)
            else:
                raise NotImplementedError

    bind_kv_cache(
        kv_caches,
        self.vllm_config.compilation_config.static_forward_context,
        self.kv_caches)
    
    if has_kv_transfer_group():
        get_kv_transfer_group().register_kv_caches(kv_caches)
