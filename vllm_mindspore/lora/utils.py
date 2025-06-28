from vllm.lora.utils import get_supported_lora_modules
from vllm_mindspore.utils import is_mindformers_model_backend
from mindformers.parallel_core.inference.lora.lora_utils import get_mf_supported_lora_modules

if is_mindformers_model_backend():
    get_supported_lora_modules_ms = get_mf_supported_lora_modules
else:
    get_supported_lora_modules_ms = get_supported_lora_modules