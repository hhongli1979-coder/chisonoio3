from vllm.lora.models import LoRAModelManager, LoRAModel
from vllm_mindspore.utils import is_mindformers_model_backend
from mindformers.parallel_core.inference.lora.models import LoRAModel as MFLoRAModel
from mindformers.parallel_core.inference.lora.models import vLLMLoRAModelManager

if is_mindformers_model_backend():
    LoRAModel_ms = MFLoRAModel
    LoRAModelManager_ms = vLLMLoRAModelManager
else:
    LoRAModel_ms = LoRAModel
    LoRAModelManager_ms = LoRAModelManager