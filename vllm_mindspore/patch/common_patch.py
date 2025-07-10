#!/usr/bin/env python3
# isort:skip_file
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
import sys

def apply_patch_for_common():
    from vllm_mindspore.platforms.ascend import AscendPlatform

    ascend_platform = AscendPlatform()

    import vllm.config

    vllm.config.current_platform = ascend_platform

    import vllm.platforms

    vllm.platforms.current_platform = ascend_platform

    import vllm.utils

    vllm.utils.current_platform = ascend_platform

    import vllm.attention.selector

    vllm.attention.selector.current_platform = ascend_platform

    import vllm.engine.arg_utils
    from vllm_mindspore.engine.arg_utils import _is_v1_supported_oracle

    vllm.engine.arg_utils.EngineArgs._is_v1_supported_oracle = _is_v1_supported_oracle

    from vllm_mindspore.utils import (
        make_tensor_with_pad,
        async_tensor_h2d,
        ascend_is_initialized,
        ms_memory_profiling,
    )

    vllm.utils.make_tensor_with_pad = make_tensor_with_pad
    vllm.utils.async_tensor_h2d = async_tensor_h2d
    vllm.utils.cuda_is_initialized = ascend_is_initialized
    vllm.utils.memory_profiling = ms_memory_profiling

    # for lora
    import vllm.lora.utils

    from vllm_mindspore.model_executor.layers.linear import LinearBase
    from vllm_mindspore.lora.utils import _all_lora_classes

    vllm.lora.utils._all_lora_classes = _all_lora_classes
    vllm.lora.utils.LinearBase = LinearBase

    import vllm.lora.models
    from vllm_mindspore.lora.models import register_module, from_local_checkpoint, from_lora_tensors

    vllm.lora.models.LoRAModelManager.register_module = register_module
    vllm.lora.models.LoRAModel.from_local_checkpoint = from_local_checkpoint
    vllm.lora.models.LoRAModel.from_lora_tensors = from_lora_tensors

    from vllm_mindspore.lora.layers import (ColumnParallelLinearWithLoRA,
                                            MergedColumnParallelLinearWithLoRA,
                                            MergedQKVParallelLinearWithLoRA,
                                            QKVParallelLinearWithLoRA,
                                            RowParallelLinearWithLoRA)

    import vllm.lora.layers

    vllm.lora.layers.ColumnParallelLinearWithLoRA = ColumnParallelLinearWithLoRA
    vllm.lora.layers.MergedColumnParallelLinearWithLoRA = MergedColumnParallelLinearWithLoRA
    vllm.lora.layers.MergedQKVParallelLinearWithLoRA = MergedQKVParallelLinearWithLoRA
    vllm.lora.layers.QKVParallelLinearWithLoRA = QKVParallelLinearWithLoRA
    vllm.lora.layers.RowParallelLinearWithLoRA = RowParallelLinearWithLoRA

    # for model_executor
    import vllm.executor

    from vllm_mindspore.model_executor.models.registry import (
        MindSporeModelRegistry,
        _SUBPROCESS_COMMAND,
    )

    vllm.config.ModelRegistry = MindSporeModelRegistry

    import vllm.model_executor

    vllm.model_executor.models.ModelRegistry = MindSporeModelRegistry
    vllm.model_executor.models.registry._SUBPROCESS_COMMAND = _SUBPROCESS_COMMAND

    from vllm_mindspore.model_executor.model_loader.utils import get_ms_model_architecture

    # To patching the get_model_architecture, should import it first.
    from vllm.model_executor.model_loader import get_model_architecture

    vllm.model_executor.model_loader.get_model_architecture = get_ms_model_architecture
    vllm.model_executor.model_loader.utils.get_model_architecture = (
        get_ms_model_architecture)
    vllm.model_executor.model_loader.loader.get_model_architecture = (
        get_ms_model_architecture)

    from vllm_mindspore.model_executor.sampling_metadata import SamplingTensors

    vllm.model_executor.sampling_metadata.async_tensor_h2d = async_tensor_h2d
    vllm.model_executor.sampling_metadata.SamplingTensors.from_lists = SamplingTensors.from_lists

    from vllm_mindspore.model_executor.model_loader.weight_utils import (
        safetensors_weights_iterator, )

    vllm.model_executor.model_loader.loader.safetensors_weights_iterator = (
        safetensors_weights_iterator)

    from vllm_mindspore.executor.multiproc_worker_utils import (
        get_mp_context as ms_get_mp_context,
        terminate_worker as ms_terminate_worker,
    )

    # To patching the get_mp_context, should import it first.
    from vllm.executor.multiproc_worker_utils import get_mp_context

    vllm.executor.multiproc_worker_utils.get_mp_context = ms_get_mp_context

    import vllm.executor.multiproc_worker_utils

    vllm.executor.multiproc_worker_utils.ProcessWorkerWrapper.terminate_worker = ms_terminate_worker

    from vllm_mindspore.executor.ray_gpu_executor import (
        ms_init_workers_ray,
        initialize_ray_cluster,
    )

    from vllm.executor.ray_distributed_executor import RayDistributedExecutor

    RayDistributedExecutor._init_workers_ray = ms_init_workers_ray

    vllm.executor.ray_distributed_executor.initialize_ray_cluster = initialize_ray_cluster
    vllm.executor.ray_utils.initialize_ray_cluster = initialize_ray_cluster

    import vllm.engine.llm_engine
    import vllm.engine.async_llm_engine

    vllm.engine.llm_engine.initialize_ray_cluster = initialize_ray_cluster
    vllm.engine.async_llm_engine.initialize_ray_cluster = initialize_ray_cluster

    # for config
    from vllm_mindspore.config import _verify_quantization, _verify_args, vllm_config_post_init, \
        model_post_init, _get_and_verify_dtype, stateless_init_dp_group, has_unfinished_dp

    vllm.config.ModelConfig._verify_quantization = _verify_quantization
    vllm.config.VllmConfig.__post_init__ = vllm_config_post_init
    vllm.config.SchedulerConfig._verify_args = _verify_args
    vllm.config.CompilationConfig.model_post_init = model_post_init
    vllm.config._get_and_verify_dtype = _get_and_verify_dtype
    vllm.config.ParallelConfig.stateless_init_dp_group = stateless_init_dp_group
    vllm.config.ParallelConfig.has_unfinished_dp = has_unfinished_dp

    # for multi-model
    from vllm_mindspore.inputs.registry import call_hf_processor
    from vllm.inputs.registry import InputProcessingContext
    InputProcessingContext.call_hf_processor = call_hf_processor

    from vllm_mindspore.multimodal.inputs import as_kwargs, from_items, MultiModalFieldElem
    from vllm.multimodal.inputs import MultiModalKwargs
    MultiModalKwargs.as_kwargs = as_kwargs
    MultiModalKwargs.from_items = from_items
    vllm.multimodal.inputs.MultiModalFieldElem = MultiModalFieldElem

    from vllm_mindspore.model_executor.layers.rotary_embedding import InferMRotaryEmbedding  # type: ignore[attr-defined]
    vllm.model_executor.layers.rotary_embedding.MRotaryEmbedding = InferMRotaryEmbedding

    # for common enhance
    from vllm_mindspore.engine.multiprocessing.engine import cleanup
    import vllm.engine.multiprocessing.engine
    vllm.engine.multiprocessing.engine.MQLLMEngine.cleanup = cleanup

    # for function call
    from vllm.entrypoints.openai.serving_chat import OpenAIServingChat
    from vllm_mindspore.entrypoints.openai.serving_chat import chat_completion_stream_generator
    OpenAIServingChat.chat_completion_stream_generator = chat_completion_stream_generator

    from vllm_mindspore.entrypoints.openai.tool_parsers import deepseekv3_tool_parser
    sys.modules[
        'vllm.entrypoints.openai.tool_parsers.deepseekv3_tool_parser'] = deepseekv3_tool_parser
