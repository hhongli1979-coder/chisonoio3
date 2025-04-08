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

from vllm_mindspore.scripts import env_setup

env_setup()

# ================ For vllm ================

import vllm.config
import vllm.utils

from vllm_mindspore.utils import (
    direct_register_custom_op,
    make_tensor_with_pad,
    async_tensor_h2d,
    get_dtype_size,
    ascend_is_initialized,
)

vllm.utils.direct_register_custom_op = direct_register_custom_op
vllm.utils.make_tensor_with_pad = make_tensor_with_pad
vllm.utils.async_tensor_h2d = async_tensor_h2d
vllm.utils.get_dtype_size = get_dtype_size
vllm.utils.cuda_is_initialized = ascend_is_initialized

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
    get_ms_model_architecture
)
vllm.model_executor.model_loader.loader.get_model_architecture = (
    get_ms_model_architecture
)

from vllm_mindspore.model_executor.sampling_metadata import (
    SequenceGroupToSample,
    SamplingMetadataCache,
    SamplingMetadata,
)

vllm.model_executor.SamplingMetadataCache = SamplingMetadataCache
vllm.model_executor.SamplingMetadata = SamplingMetadata
vllm.model_executor.sampling_metadata.SequenceGroupToSample = SequenceGroupToSample
vllm.model_executor.sampling_metadata.SamplingMetadataCache = SamplingMetadataCache
vllm.model_executor.sampling_metadata.SamplingMetadata = SamplingMetadata

from vllm_mindspore.model_executor.model_loader.weight_utils import (
    safetensors_weights_iterator,
)

vllm.model_executor.model_loader.loader.safetensors_weights_iterator = (
    safetensors_weights_iterator
)

from vllm_mindspore.distributed.parallel_state import (
    init_model_parallel_group,
    init_group_coordinator,
)

vllm.distributed.parallel_state.init_model_parallel_group = init_model_parallel_group
vllm.distributed.parallel_state.GroupCoordinator.__init__ = init_group_coordinator

from vllm_mindspore.executor.multiproc_worker_utils import (
    get_mp_context as ms_get_mp_context,
)

# To patching the get_mp_context, should import it first.
from vllm.executor.multiproc_worker_utils import get_mp_context

vllm.executor.multiproc_worker_utils.get_mp_context = ms_get_mp_context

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


from .config import _verify_quantization, _verify_args, vllm_config_post_init

vllm.config.ModelConfig._verify_quantization = _verify_quantization
vllm.config.SchedulerConfig._verify_args = _verify_args
vllm.config.VllmConfig.__post_init__ = vllm_config_post_init

# ================ For vllm-ascend ================
from vllm_mindspore.platforms.ascend import get_attn_backend_cls

import vllm.platforms

vllm.platforms.current_platform.get_attn_backend_cls = get_attn_backend_cls

from vllm_mindspore.worker.cache_engine import (
    ms_allocate_kv_cache,
    ms_swap_in,
    ms_swap_out,
)

from vllm_ascend.worker.worker import CacheEngine

CacheEngine._allocate_kv_cache = ms_allocate_kv_cache
CacheEngine.swap_in = ms_swap_in
CacheEngine.swap_out = ms_swap_out

from vllm_mindspore.worker.worker import _warm_up_model

from vllm_mindspore.worker.profile import (
    wrapper_worker_init,
    wrapper_worker_init_device,
)

from vllm_ascend.worker.worker import NPUWorker

NPUWorker._warm_up_model = _warm_up_model
NPUWorker.__init__ = wrapper_worker_init(NPUWorker.__init__)
NPUWorker.init_device = wrapper_worker_init_device(NPUWorker.init_device)

from vllm_mindspore.worker.model_runner import profile_run
from vllm_ascend.worker.model_runner import NPUModelRunner

NPUModelRunner.profile_run = profile_run

# ================ End ================

# ============ For v1 start ===========
from vllm_mindspore.config import _get_and_verify_dtype
vllm.config._get_and_verify_dtype = _get_and_verify_dtype

from vllm_mindspore.worker.model_runner_v1 import _dummy_run, _process_reqs
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
NPUModelRunner._dummy_run = _dummy_run
NPUModelRunner._process_reqs = _process_reqs

#from vllm.v1.worker.gpu_model_runner import GPUModelRunner
#NPUModelRunner.execute_model = GPUModelRunner.execute_model

from vllm_mindspore.worker.model_runner_v1 import _prepare_inputs, _update_states, initialize_kv_cache, get_kv_cache_spec
NPUModelRunner._prepare_inputs = _prepare_inputs
NPUModelRunner._update_states = _update_states
NPUModelRunner.initialize_kv_cache = initialize_kv_cache
NPUModelRunner.get_kv_cache_spec = get_kv_cache_spec

from vllm_mindspore.worker.worker_v1 import determine_available_memory
NPUWorker.determine_available_memory = determine_available_memory

# ============ For v1 end ===========

from .utils import check_ready

check_ready()
