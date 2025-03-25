
from typing import Dict, Tuple, List
import gc
import numpy as np
import torch

from mindspore import mutable

from vllm_mindspore.v1.attention.backends.flash_attn import (FlashAttentionMetadata,
                                                             FlashAttentionBackend)
from vllm_mindspore.utils import get_valid_dtype
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.utils import bind_kv_cache
from vllm.multimodal import MULTIMODAL_REGISTRY, MultiModalKwargs
from vllm.logger import logger
from vllm.distributed.parallel_state import get_pp_group
from vllm.utils import cdiv
from vllm.logger import init_logger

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

    # Get the number of scheduled tokens for each request.
    # TODO: The Python loop can be slow. Optimize.
    num_scheduled_tokens = np.empty(num_reqs, dtype=np.int32)
    max_num_scheduled_tokens = 0
    for i, req_id in enumerate(self.input_batch.req_ids):
        num_tokens = scheduler_output.num_scheduled_tokens[req_id]
        num_scheduled_tokens[i] = num_tokens
        max_num_scheduled_tokens = max(max_num_scheduled_tokens,
                                        num_tokens)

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
    block_numbers = block_table_cpu.flatten()[block_table_indices].numpy()
    block_offsets = positions_np % self.block_size
    np.add(block_numbers * self.block_size,
            block_offsets,
            out=self.slot_mapping_np[:total_num_scheduled_tokens])
    self.slot_mapping_cpu[:total_num_scheduled_tokens] = \
        torch.from_numpy(self.slot_mapping_np[:total_num_scheduled_tokens])
    # Prepare the attention metadata.
    self.query_start_loc_np[0] = 0
    self.query_start_loc_np[1:num_reqs + 1] = cu_num_tokens
    self.query_start_loc_cpu[1:num_reqs + 1] = \
        torch.from_numpy(self.query_start_loc_np[1:num_reqs + 1])

    self.seq_lens_np[:num_reqs] = (
        self.input_batch.num_computed_tokens_cpu[:num_reqs] +
        num_scheduled_tokens)
    max_seq_len = self.seq_lens_np[:num_reqs].max()
    self.seq_lens_cpu[:num_reqs] = torch.from_numpy(self.seq_lens_np[:num_reqs])

    # Copy the tensors to the GPU.
    self.input_ids[:total_num_scheduled_tokens].copy_(
        self.input_ids_cpu[:total_num_scheduled_tokens])

    # Common case (1D positions)
    self.positions[:total_num_scheduled_tokens].copy_(
        self.positions_cpu[:total_num_scheduled_tokens])
    query_start_loc = self.query_start_loc_cpu[:num_reqs + 1].to(
        self.device, non_blocking=True)
    seq_lens = self.seq_lens_cpu[:num_reqs]

    slot_mapping = self.slot_mapping_cpu[:total_num_scheduled_tokens].long()

    q_seq_lens = torch.Tensor(num_scheduled_tokens).to(torch.int32)

    context_lens = torch.Tensor(self.input_batch.num_computed_tokens_cpu[:num_reqs]).to(torch.int32)

    max_context_lens = self.input_batch.num_computed_tokens_cpu[:num_reqs].max()

    attn_metadata = FlashAttentionMetadata(
        seq_lens=seq_lens,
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
    import mindspore.dtype as mstype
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

    for layer_name, layer_spec in kv_cache_config.kv_cache_spec.items():
        tensor_config = kv_cache_config.tensors[layer_name]
        assert tensor_config.size % layer_spec.page_size_bytes == 0
        num_blocks = tensor_config.size // layer_spec.page_size_bytes
        if isinstance(layer_spec, FullAttentionSpec):
            kv_cache_shape = FlashAttentionBackend.get_kv_cache_shape(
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