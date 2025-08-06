from abc import ABC, abstractmethod
from collections import defaultdict
from typing import Callable

from vllm.utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheSpec,
                                        SlidingWindowSpec)
from vllm.v1.request import Request
from vllm.v1.core.single_type_kv_cache_manager import (SingleTypeKVCacheManager,
                                                        FullAttentionManager,
                                                        SlidingWindowManager)
from vllm_mindspore.v1.kv_cache_interface import MLAQuantFullAttentionSpec

@classmethod
def find_longest_cache_hit(
    cls,
    block_hashes: list[BlockHash],
    max_length: int,
    kv_cache_group_ids: list[int],
    block_pool: BlockPool,
    kv_cache_spec: KVCacheSpec,
    use_eagle: bool,
) -> tuple[list[KVCacheBlock], ...]:
    assert isinstance(kv_cache_spec, (FullAttentionSpec, MLAQuantFullAttentionSpec)), (
        "FullAttentionManager can only be used for full attention or mla quant full attention groups")
    computed_blocks: tuple[list[KVCacheBlock], ...] = tuple(
        [] for _ in range(len(kv_cache_group_ids)))
    max_num_blocks = max_length // kv_cache_spec.block_size
    for i, block_hash in zip(range(max_num_blocks), block_hashes):
        # block_hashes is a chain of block hashes. If a block hash is not
        # in the cached_block_hash_to_id, the following block hashes are
        # not computed yet for sure.
        if cached_block := block_pool.get_cached_block(
                block_hash, kv_cache_group_ids):
            for computed, cached in zip(computed_blocks, cached_block):
                computed.append(cached)
        else:
            break
    if use_eagle and computed_blocks[0]:
        for computed in computed_blocks:
            computed.pop()
    return computed_blocks



spec_manager_map: dict[type[KVCacheSpec], type[SingleTypeKVCacheManager]] = {
    FullAttentionSpec: FullAttentionManager,
    MLAQuantFullAttentionSpec: FullAttentionManager,
    SlidingWindowSpec: SlidingWindowManager,
}