
from typing import Dict, Tuple, List
import gc
import numpy as np
import torch

from mindspore import mutable
import mindspore as ms
from vllm_mindspore.v1.attention.backends.flash_attn import (FlashAttentionMetadata,
                                                             FlashAttentionBackend,
                                                             MLABackend)
from vllm_mindspore.utils import get_valid_dtype
# from vllm_mindspore.utils import is_use_mla

from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.utils import bind_kv_cache
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
from vllm.logger import logger
from vllm.distributed.parallel_state import get_pp_group
from vllm.utils import cdiv
from vllm.logger import init_logger
from vllm.v1.worker.gpu_input_batch import CachedRequestState
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding
from vllm.sampling_params import SamplingType


logger = init_logger(__name__)
def _prepare_inputs(
    self,
    scheduler_output: "SchedulerOutput",
) -> Tuple[FlashAttentionMetadata, torch.Tensor]:
    total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
    assert total_num_scheduled_tokens > 0
    num_reqs = self.input_batch.num_reqs
    assert num_reqs > 0

    # OPTIMIZATION: Start copying the block table first.
    # This way, we can overlap the copy with the following CPU operations.
    self.input_batch.block_table.commit(num_reqs)
    context_lens = ms.Tensor(self.input_batch.num_computed_tokens_cpu[:num_reqs], dtype=torch.int32)
    context_lens.move_to("Ascend", blocking=False)
    # Get the number of scheduled tokens for each request.
    # TODO: The Python loop can be slow. Optimize.
    num_scheduled_tokens = np.empty(num_reqs, dtype=np.int32)
    max_num_scheduled_tokens = 0
    for i, req_id in enumerate(self.input_batch.req_ids):
        num_tokens = scheduler_output.num_scheduled_tokens[req_id]
        num_scheduled_tokens[i] = num_tokens
        max_num_scheduled_tokens = max(max_num_scheduled_tokens,
                                        num_tokens)

    # non_blocking send q_seq_lens to device
    q_seq_lens = ms.Tensor(num_scheduled_tokens, dtype=ms.int32)
    q_seq_lens.move_to("Ascend", blocking=False)

    # Get request indices.
    # E.g., [2, 5, 3] -> [0, 0, 1, 1, 1, 1, 1, 2, 2, 2]
    req_indices = np.repeat(self.arange_np[:num_reqs],
                            num_scheduled_tokens)

    # Get batched arange.
    # E.g., [2, 5, 3] -> [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    # Equivalent to but faster than:
    # np.concatenate([np.arange(n) for n in num_scheduled_tokens])
    # Step 1. [2, 5, 3] -> [2, 7, 10]
    cu_num_tokens = np.cumsum(num_scheduled_tokens)
    # Step 2. [2, 7, 10] -> [0, 0, 2, 2, 2, 2, 2, 7, 7, 7]
    cumsums_offsets = np.repeat(cu_num_tokens - num_scheduled_tokens,
                                num_scheduled_tokens)
    # Step 3. [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    arange = self.arange_np[:total_num_scheduled_tokens] - cumsums_offsets

    # Get positions.
    positions_np = self.positions_np[:total_num_scheduled_tokens]
    np.add(self.input_batch.num_computed_tokens_cpu[req_indices],
            arange,
            out=positions_np)
    self.positions_cpu[:total_num_scheduled_tokens] = torch.from_numpy(positions_np)

    # Get token indices.
    # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    # -> [0, 1, M, M + 1, M + 2, M + 3, M + 4, 2 * M, 2 * M + 1, 2 * M + 2]
    # where M is the max_model_len.
    token_indices = (positions_np +
                        req_indices * self.input_batch.token_ids_cpu.shape[1])

    # NOTE(woosuk): We use torch.index_select instead of np.take here
    # because torch.index_select is much faster than np.take for large
    # tensors.
    self.input_ids_cpu[:total_num_scheduled_tokens] = \
        torch.index_select(self.input_batch.token_ids_cpu_tensor.flatten(),
                           0,
                           torch.from_numpy(token_indices))

    # Calculate the slot mapping.
    # E.g., [0, 1, 0, 1, 2, 3, 4, 0, 1, 2]
    # -> [0, 0, K, K, K + 1, K + 1, K + 2, 2 * K, 2 * K, 2 * K + 1]
    # where K is the max_num_blocks_per_req and the block size is 2.
    # NOTE(woosuk): We can't simply use `token_indices // block_size` here
    # because M (max_model_len) is not necessarily divisible by block_size.
    block_table_indices = (req_indices * self.max_num_blocks_per_req +
                           positions_np // self.block_size)
    # NOTE(woosuk): We use torch.index_select instead of np.take here
    # because torch.index_select is much faster than np.take for large
    # tensors.
    block_table_cpu = self.input_batch.block_table.get_cpu_tensor()
    block_numbers = block_table_cpu.flatten().numpy()[block_table_indices]
    block_offsets = positions_np % self.block_size
    np.add(block_numbers * self.block_size,
            block_offsets,
            out=self.slot_mapping_np[:total_num_scheduled_tokens])
    # TODO:
    # self.slot_mapping_cpu[:total_num_scheduled_tokens] = \
    #     torch.from_numpy(self.slot_mapping_np[:total_num_scheduled_tokens])

    # non_blocking send q_seq_lens to device
    # TODO:
    # slot_mapping = self.slot_mapping_cpu[:total_num_scheduled_tokens].to(torch.int32)
    slot_mapping = ms.Tensor(self.slot_mapping_np[:total_num_scheduled_tokens], dtype=ms.int32)
    slot_mapping.move_to("Ascend", blocking=False)

    # # Prepare the attention metadata.
    self.query_start_loc_np[0] = 0
    self.query_start_loc_np[1:num_reqs + 1] = cu_num_tokens
    query_start_loc = ms.Tensor(self.query_start_loc_np[:num_reqs + 1], dtype=ms.int32)
    query_start_loc.move_to("Ascend", blocking=False)
    # TODO:
    # self.query_start_loc_cpu[1:num_reqs + 1] = \
    #     torch.from_numpy(self.query_start_loc_np[1:num_reqs + 1])

    self.seq_lens_np[:num_reqs] = (
        self.input_batch.num_computed_tokens_cpu[:num_reqs] +
        num_scheduled_tokens)
    max_seq_len = self.seq_lens_np[:num_reqs].max()
    # TODO:
    seq_lens_np = self.seq_lens_np[:num_reqs]
    seq_lens = ms.Tensor(seq_lens_np, dtype=ms.int32)
    seq_lens.move_to("Ascend", blocking=False)
    # self.seq_lens_cpu[:num_reqs] = torch.from_numpy(self.seq_lens_np[:num_reqs])

    # Copy the tensors to the GPU.
    self.input_ids[:total_num_scheduled_tokens] = \
        self.input_ids_cpu[:total_num_scheduled_tokens]

    # Common case (1D positions)
    self.positions[:total_num_scheduled_tokens] = \
        self.positions_cpu[:total_num_scheduled_tokens]

    # TODO:
    # query_start_loc = self.query_start_loc_cpu[:num_reqs + 1]

    # seq_lens = self.seq_lens_cpu[:num_reqs]

    max_context_lens = self.input_batch.num_computed_tokens_cpu[:num_reqs].max()

    attn_metadata = FlashAttentionMetadata(
        seq_lens=seq_lens,
        seq_lens_np=seq_lens_np,
        block_tables=(self.input_batch.block_table.get_device_tensor()[:num_reqs]),
        slot_mapping=slot_mapping,
        q_seq_lens=q_seq_lens,
        max_seq_len=max_seq_len,
        context_lens=context_lens,
        max_context_lens=max_context_lens,
    )

    use_spec_decode = len(
        scheduler_output.scheduled_spec_decode_tokens) > 0
    if use_spec_decode:
        logits_indices = self._calc_spec_decode_metadata(
            scheduler_output, cu_num_tokens)
    else:
        # NOTE(woosuk): Due to chunked prefills, the batch may contain
        # partial requests. While we should not sample any token
        # from these partial requests, we do so for simplicity.
        # We will ignore the sampled tokens from the partial requests.
        # TODO: Support prompt logprobs.
        logits_indices = query_start_loc[1:] - 1

    # Hot-Swap lora model
    if self.lora_config:
        self.set_active_loras(self.input_batch, num_scheduled_tokens)

    return attn_metadata, logits_indices


def create_block(shape, dtype, name=None, device=None):
    from mindspore import mint
    blocks = mint.empty(shape, dtype=dtype, device=device)
    return blocks

def initialize_kv_cache(self, kv_cache_config) -> None:
    """
    Initialize KV cache based on `kv_cache_config`.
    Args:
        kv_cache_config: Configuration for the KV cache, including the KV 
        cache size of each layer
    """
    if len(kv_cache_config.groups) > 1:
        raise NotImplementedError(
            "Hybrid models with more than one KV cache type are not "
            "supported yet.")

    kv_caches: Dict[str, torch.Tensor] = {}

    # backend = MLABackend if is_use_mla(self.model_config) else FlashAttentionBackend
    backend = FlashAttentionBackend

    for layer_name, layer_spec in kv_cache_config.kv_cache_spec.items():
        tensor_config = kv_cache_config.tensors[layer_name]
        assert tensor_config.size % layer_spec.page_size_bytes == 0
        num_blocks = tensor_config.size // layer_spec.page_size_bytes
        if isinstance(layer_spec, FullAttentionSpec):
            kv_cache_shape = backend.get_kv_cache_shape(
                num_blocks, layer_spec.block_size, layer_spec.num_kv_heads,
                layer_spec.head_size)
            dtype = layer_spec.dtype
            dtype = get_valid_dtype(dtype)
            current_cache = []
            device_type = "CPU" if self.device.type == "cpu" else "Ascend"
            for i in range(kv_cache_shape[0]):
                cache_blocks = create_block(
                    kv_cache_shape[1:], dtype, device=device_type
                )
                current_cache.append(mutable(cache_blocks))
            kv_caches[layer_name] = mutable(tuple(current_cache))
        else:
            raise NotImplementedError

    bind_kv_cache(
        kv_caches,
        self.vllm_config.compilation_config.static_forward_context,
        self.kv_caches)


def profile_run(self) -> None:
    # use an empty tensor instead of `None`` to force Dynamo to pass
    # it by reference, rather by specializing on the value `None`.
    # the `dtype` argument does not matter, and we use `float32` as
    # a placeholder (it has wide hardware support).
    # it is important to create tensors inside the loop, rather than
    # multiplying the list, to avoid Dynamo from treating them as
    # tensor aliasing.
    dummy_kv_caches = [
        torch.tensor((), dtype=torch.float32, device=self.device)
        for _ in range(self.num_attn_layers)
    ]

    # Profile with multimodal encoder & encoder cache.
    # TODO: handle encoder-decoder models once we support them.
    if (self.is_multimodal_model and self.max_num_encoder_input_tokens > 0
            and self.encoder_cache_size > 0):

        # NOTE: Currently model is profiled with a single non-text
        # modality with the max possible input tokens even when
        # it supports multiple.
        max_tokens_by_modality_dict = MULTIMODAL_REGISTRY.get_max_tokens_per_item_by_nonzero_modality(  # noqa: E501
            self.model_config)
        dummy_data_modality, max_tokens_per_mm_item = max(
            max_tokens_by_modality_dict.items(), key=lambda item: item[1])

        # Check how many items of this modality can be supported by
        # the encoder budget.
        encoder_budget = min(self.max_num_encoder_input_tokens,
                                self.encoder_cache_size)

        max_num_mm_items_encoder_budget = cdiv(encoder_budget,
                                                max_tokens_per_mm_item)

        # Check how many items of this modality can be supported by
        # the decoder budget.
        max_mm_items_per_req = self.mm_registry.get_mm_limits_per_prompt(
            self.model_config)[dummy_data_modality]

        # NOTE: We do not consider max_num_batched_tokens on purpose
        # because the multimodal embeddings can be generated in advance
        # and chunked prefilled.
        max_num_mm_items_decoder_budget = self.max_num_reqs * \
            max_mm_items_per_req

        max_num_mm_items = min(max_num_mm_items_encoder_budget,
                                max_num_mm_items_decoder_budget)

        logger.info(
            "Encoder cache will be initialized with a budget of %s tokens,"
            " and profiled with %s %s items of the maximum feature size.",
            encoder_budget, max_num_mm_items, dummy_data_modality)

        # Create dummy batch of multimodal inputs.
        dummy_request_data = self.input_registry.dummy_data_for_profiling(
            model_config=self.model_config,
            seq_len=self.max_num_tokens,
            mm_registry=self.mm_registry,
        )
        dummy_mm_data = dummy_request_data.multi_modal_data

        # Dummy data definition in V0 may contain multiple multimodal items
        # (e.g, multiple images) for a single request, therefore here we
        # always replicate first item by max_num_mm_items times since in V1
        # they are scheduled to be processed separately.

        # Case when models have a merged processor, their dummy data is
        # already batched `MultiModalKwargs`, therefore we take the first
        # `MultiModalKwargsItem` from the desired modality to profile on.
        if isinstance(dummy_mm_data, MultiModalKwargs):
            dummy_mm_item = dummy_mm_data.get_item(
                modality=dummy_data_modality, item_index=0)
            dummy_mm_kwargs = MultiModalKwargs.from_items([dummy_mm_item])

        # Case when models have dummy data explicitly defined as
        # `MultiModalDataDict`, so they need to be processed through input
        # mapper.
        # TODO (ywang96): deprecate this path once merged processor is
        # supported on all models.
        else:
            mm_kwargs_list = self.mm_input_mapper_profiling.process_inputs(
                mm_data=dummy_mm_data,
                mm_hashes=None,
                mm_processor_kwargs=None,
                precomputed_mm_inputs=None)
            dummy_mm_kwargs = mm_kwargs_list[0]

        batched_dummy_mm_inputs = MultiModalKwargs.batch(
            [dummy_mm_kwargs] * max_num_mm_items)
        batched_dummy_mm_inputs = MultiModalKwargs.as_kwargs(
            batched_dummy_mm_inputs, device=self.device)

        # Run multimodal encoder.
        dummy_encoder_outputs = self.model.get_multimodal_embeddings(
            **batched_dummy_mm_inputs)
        assert len(dummy_encoder_outputs) == max_num_mm_items, (
            "Expected dimension 0 of encoder outputs to match the number "
            f"of multimodal data items: {max_num_mm_items}, got "
            f"{len(dummy_encoder_outputs)=} instead. This is most likely "
            "due to the 'get_multimodal_embeddings' method of the model "
            "not implemented correctly.")

        # Cache the dummy encoder outputs.
        self.encoder_cache["tmp"] = dict(enumerate(dummy_encoder_outputs))

    # For profile, have maximum num_reqs and that collectively have
    # maximum num_tokens.
    num_reqs = self.scheduler_config.max_num_seqs
    num_tokens = self.max_num_tokens
    min_tokens_per_req: int = num_tokens // num_reqs

    num_scheduled_tokens_list: List[int] = [min_tokens_per_req] * num_reqs
    num_scheduled_tokens_list[-1] += num_tokens % num_reqs
    assert sum(num_scheduled_tokens_list) == num_tokens
    assert len(num_scheduled_tokens_list) == num_reqs

    num_scheduled_tokens: np.ndarray = np.array(num_scheduled_tokens_list,
                                                dtype=np.int32)
    logit_indices = np.cumsum(num_scheduled_tokens) - 1
    logit_indices = torch.from_numpy(logit_indices)

    with self.maybe_profile_with_lora(self.lora_config,
                                        num_scheduled_tokens):
        # Trigger compilation for general shape.
        hidden_states = self._dummy_run(self.max_num_tokens,
                                        dummy_kv_caches)
        if get_pp_group().is_last_rank:
            hidden_states = hidden_states[logit_indices]
            logits = self.model.compute_logits(hidden_states, None)
            # TODO(woosuk): Consider the memory usage of the sampler.
        else:
            logits = None
        torch.cuda.synchronize()
        del hidden_states, logits
        self.encoder_cache.clear()
    gc.collect()


def _update_states(self, scheduler_output: "SchedulerOutput") -> None:
    """Update the cached states and the persistent batch with the scheduler
    output.

    The updated states are used by the `_prepare_inputs` function to create
    the input GPU tensors for the model.

    The SamplingMetadata is updated and copied to the GPU if there is a
    new/resumed/paused/finished request in the batch.
    """
    # Remove finished requests from the cached states.
    for req_id in scheduler_output.finished_req_ids:
        self.requests.pop(req_id, None)
        self.encoder_cache.pop(req_id, None)
    # Remove the finished requests from the persistent batch.
    # NOTE(woosuk): There could be an edge case where finished_req_ids and
    # scheduled_req_ids overlap. This happens when a request is aborted and
    # then resubmitted with the same ID. In this case, we treat them as two
    # distinct requests - clearing the cached states for the first request
    # and handling the second as a new request.
    removed_req_indices: List[int] = []
    for req_id in scheduler_output.finished_req_ids:
        req_index = self.input_batch.remove_request(req_id)
        if req_index is not None:
            removed_req_indices.append(req_index)

    # Free the cached encoder outputs.
    for req_id, input_id in scheduler_output.free_encoder_input_ids:
        encoder_outputs = self.encoder_cache.get(req_id)
        if encoder_outputs is not None:
            encoder_outputs.pop(input_id, None)
            if not encoder_outputs:
                self.encoder_cache.pop(req_id, None)

    # Remove the unscheduled requests from the persistent batch.
    # NOTE(woosuk): The unscheduled requests are either preempted requests
    # or running requests that are not scheduled in this step. We remove
    # them from the persistent batch but keep their cached states since
    # they will be scheduled again sometime in the future.
    scheduled_req_ids = scheduler_output.num_scheduled_tokens.keys()
    cached_req_ids = self.input_batch.req_id_to_index.keys()
    unscheduled_req_ids = cached_req_ids - scheduled_req_ids
    # NOTE(woosuk): The persistent batch optimization assumes that
    # consecutive batches contain mostly the same requests. If batches
    # have low request overlap (e.g., alternating between two distinct
    # sets of requests), this optimization becomes very inefficient.
    for req_id in unscheduled_req_ids:
        req_index = self.input_batch.remove_request(req_id)
        assert req_index is not None
        removed_req_indices.append(req_index)

    req_ids_to_add: List[str] = []
    # Add new requests to the cached states.
    for new_req_data in scheduler_output.scheduled_new_reqs:
        req_id = new_req_data.req_id
        sampling_params = new_req_data.sampling_params
        if sampling_params.sampling_type == SamplingType.RANDOM_SEED:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(sampling_params.seed)
        else:
            generator = None

        self.requests[req_id] = CachedRequestState(
            req_id=req_id,
            prompt_token_ids=new_req_data.prompt_token_ids,
            prompt=new_req_data.prompt,
            mm_inputs=new_req_data.mm_inputs,
            mm_positions=new_req_data.mm_positions,
            sampling_params=sampling_params,
            generator=generator,
            block_ids=new_req_data.block_ids,
            num_computed_tokens=new_req_data.num_computed_tokens,
            output_token_ids=[],
            lora_request=new_req_data.lora_request,
        )

        # Only relevant for models using M-RoPE (e.g, Qwen2-VL)
        if self.uses_mrope:
            image_grid_thw = []
            video_grid_thw = []
            second_per_grid_ts = []
            for mm_input in self.requests[req_id].mm_inputs:
                if mm_input.get("image_grid_thw") is not None:
                    image_grid_thw.extend(
                        mm_input["image_grid_thw"].tolist())
                if mm_input.get("video_grid_thw") is not None:
                    video_grid_thw.extend(
                        mm_input["video_grid_thw"].tolist())
                if mm_input.get("second_per_grid_ts") is not None:
                    second_per_grid_ts.extend(
                        mm_input["second_per_grid_ts"])

            hf_config = self.model_config.hf_config

            self.requests[req_id].mrope_positions, \
                self.requests[req_id].mrope_position_delta = \
                MRotaryEmbedding.get_input_positions_tensor(
                    self.requests[req_id].prompt_token_ids,
                    hf_config=hf_config,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    second_per_grid_ts=second_per_grid_ts,
                )

        req_ids_to_add.append(req_id)

    # Update the states of the running/resumed requests.
    for req_data in scheduler_output.scheduled_cached_reqs:
        req_id = req_data.req_id
        req_state = self.requests[req_id]

        # Update the cached states.
        num_computed_tokens = req_data.num_computed_tokens
        req_state.num_computed_tokens = num_computed_tokens
        # Add the sampled token(s) from the previous step (if any).
        # This doesn't include "unverified" tokens like spec decode tokens.
        num_new_tokens = (num_computed_tokens +
                            len(req_data.new_token_ids) -
                            req_state.num_tokens)
        if num_new_tokens == 1:
            # Avoid slicing list in most common case.
            req_state.output_token_ids.append(req_data.new_token_ids[-1])
        elif num_new_tokens > 0:
            req_state.output_token_ids.extend(
                req_data.new_token_ids[-num_new_tokens:])
        # Update the block IDs.
        if not req_data.resumed_from_preemption:
            # Append the new blocks to the existing block IDs.
            req_state.block_ids.extend(req_data.new_block_ids)
        else:
            # The request is resumed from preemption.
            # Replace the existing block IDs with the new ones.
            req_state.block_ids = req_data.new_block_ids

        req_index = self.input_batch.req_id_to_index.get(req_id)
        if req_index is None:
            # The request is not in the persistent batch.
            # The request was either preempted and resumed later, or was not
            # scheduled in the previous step and needs to be added again.
            req_ids_to_add.append(req_id)
            continue

        # Update the persistent batch.
        self.input_batch.num_computed_tokens_cpu[req_index] = (
            num_computed_tokens)
        start_index = (len(req_state.block_ids) -
                        len(req_data.new_block_ids))
        self.input_batch.block_table.append_row(req_index, start_index,
                                                req_data.new_block_ids)
        # Add new_token_ids to token_ids_cpu.
        start_token_index = num_computed_tokens
        end_token_index = num_computed_tokens + len(req_data.new_token_ids)
        self.input_batch.token_ids_cpu[
            req_index,
            start_token_index:end_token_index] = req_data.new_token_ids
        #######################################################
        self.input_batch.token_ids_cpu_tensor[
            req_index,
            start_token_index:end_token_index] = torch.from_numpy(
                self.input_batch.token_ids_cpu[
                    req_index,
                    start_token_index:end_token_index])
        #######################################
        self.input_batch.num_tokens_no_spec[req_index] = end_token_index
        # Add spec_token_ids to token_ids_cpu.
        spec_token_ids = scheduler_output.scheduled_spec_decode_tokens.get(
            req_id, ())
        if spec_token_ids:
            start_index = end_token_index
            end_token_index += len(spec_token_ids)
            self.input_batch.token_ids_cpu[
                req_index, start_index:end_token_index] = spec_token_ids
        # NOTE(woosuk): `num_tokens` here may include spec decode tokens.
        self.input_batch.num_tokens[req_index] = end_token_index

    # Check if the batch has changed. If not, we can skip copying the
    # sampling metadata from CPU to GPU.
    batch_changed = len(removed_req_indices) > 0 or len(req_ids_to_add) > 0

    # Add the new or resumed requests to the persistent batch.
    # The smaller empty indices are filled first.
    removed_req_indices = sorted(removed_req_indices, reverse=True)
    for req_id in req_ids_to_add:
        req_state = self.requests[req_id]
        if removed_req_indices:
            # Fill the empty index.
            req_index = removed_req_indices.pop()
        else:
            # Append to the end.
            req_index = None
        self.input_batch.add_request(req_state, req_index)

    # Condense the batched states if there are empty indices.
    if removed_req_indices:
        self.input_batch.condense(removed_req_indices)

    if batch_changed:
        self.input_batch.refresh_sampling_metadata()
