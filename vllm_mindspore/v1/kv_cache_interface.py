from vllm.config import VllmConfig
from vllm.utils import cdiv
from vllm.v1.kv_cache_interface import AttentionSpec

class MLAQuantFullAttentionSpec(AttentionSpec):

    @property
    def type_id(self) -> str:
        return f"mla_quant_full_attention_{self.block_size}_{self.page_size_bytes}"

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        max_model_len = vllm_config.model_config.max_model_len
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes

    @property
    def page_size_bytes(self) -> int:
        # For MLA we only store a single latent vector
        coef = 1 if self.use_mla else 2
        assert self.head_size == 576
        ctkv_nope_dim = 512
        qk_rope_dim = 64
        return coef * self.block_size * self.num_kv_heads * (ctkv_nope_dim  + qk_rope_dim * 2)
