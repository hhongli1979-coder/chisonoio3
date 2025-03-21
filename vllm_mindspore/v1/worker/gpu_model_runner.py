
from typing import Dict, Tuple
import numpy as np
import torch

from mindspore import mutable

from vllm_mindspore.v1.attention.backends.flash_attn import (FlashAttentionMetadata,
                                                             FlashAttentionBackend)
from vllm_mindspore.utils import get_valid_dtype
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.utils import bind_kv_cache
if TYPE_CHECKING:
    from vllm.v1.core.scheduler_output import SchedulerOutput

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
    import mindspore import dtype as mstype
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
