from typing import List
from vllm.lora.request import LoRARequest
from vllm_mindspore.utils import is_mindformers_model_backend
from mindformers.parallel_core.inference.lora.models import load_lora_ckpt

def _load_adapter_ms(self, lora_request: LoRARequest):
    supported_lora_modules = (
        self._adapter_manager.supported_lora_modules)
    packed_modules_mapping = (
        self._adapter_manager.packed_modules_mapping)
    expected_lora_modules: List[str] = []
    for module in supported_lora_modules:
        if module in packed_modules_mapping:
            expected_lora_modules.extend(
                packed_modules_mapping[module])
    else:
        expected_lora_modules.append(module)

    expected_lora_modules = list(set(expected_lora_modules))
    lora = load_lora_ckpt(lora_request, 
                        self.lora_config, 
                        self.vocab_size, 
                        expected_lora_modules, 
                        self.max_position_embeddings, 
                        self.embedding_modules, 
                        self.embedding_padding_modules)
    return lora

if not is_mindformers_model_backend():
    from vllm.lora.worker_manager import WorkerLoRAManager
    _load_adapter_ms = WorkerLoRAManager._load_adapter