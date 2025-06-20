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
from .utils import update_modules

def apply_patch_for_v1():
    import vllm.v1.engine.core
    from vllm_mindspore.v1.engine.core import shutdown
    vllm.v1.engine.core.DPEngineCoreProc.shutdown = shutdown

    from vllm_mindspore.executor.multiproc_worker_utils import (
    get_mp_context as ms_get_mp_context,
    )
    import vllm.v1.executor.multiproc_executor
    vllm.v1.executor.multiproc_executor.get_mp_context = ms_get_mp_context
    import vllm.v1.utils
    vllm.v1.utils.get_mp_context = ms_get_mp_context

    from vllm_mindspore.v1.sample import rejection_sampler
    update_modules("vllm.v1.sample.rejection_sampler", rejection_sampler)

    from vllm_mindspore.v1.spec_decode import eagle
    update_modules("vllm.v1.spec_decode.eagle", eagle)

    from vllm_mindspore.v1.attention.backends import ms_attn
    update_modules("vllm.v1.attention.backends.flash_attn", ms_attn)

    import vllm.v1.worker.gpu_model_runner
    from vllm_mindspore.v1.worker.gpu_model_runner import _prepare_inputs
    vllm.v1.worker.gpu_model_runner.GPUModelRunner._prepare_inputs = _prepare_inputs

    from vllm_mindspore.v1.worker.gpu_model_runner import _calc_mrope_positions
    vllm.v1.worker.gpu_model_runner.GPUModelRunner._calc_mrope_positions = _calc_mrope_positions

    from vllm_mindspore.v1.worker.gpu_model_runner import _update_states
    vllm.v1.worker.gpu_model_runner.GPUModelRunner._update_states = _update_states

    from vllm_mindspore.v1.worker.gpu_model_runner import initialize_kv_cache, get_kv_cache_spec
    vllm.v1.worker.gpu_model_runner.GPUModelRunner.initialize_kv_cache = initialize_kv_cache
    vllm.v1.worker.gpu_model_runner.GPUModelRunner.get_kv_cache_spec = get_kv_cache_spec

    from vllm_mindspore.v1.worker.gpu_model_runner import wrapper_gpu_model_runner_execute_model
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    vllm.v1.worker.gpu_model_runner.GPUModelRunner.execute_model = \
        wrapper_gpu_model_runner_execute_model(GPUModelRunner.execute_model)

    import vllm.v1.worker.block_table
    from vllm_mindspore.v1.worker.block_table import BlockTable
    vllm.v1.worker.block_table.BlockTable = BlockTable
    vllm.v1.worker.gpu_input_batch.BlockTable = BlockTable

    import vllm.v1.worker.gpu_input_batch
    from vllm_mindspore.v1.worker.gpu_input_batch import _make_sampling_metadata, _make_prompt_token_ids_tensor

    vllm.v1.worker.gpu_input_batch.InputBatch._make_sampling_metadata = _make_sampling_metadata
    vllm.v1.worker.gpu_model_runner.InputBatch._make_sampling_metadata = _make_sampling_metadata
    vllm.v1.worker.gpu_input_batch.InputBatch._make_prompt_token_ids_tensor = _make_prompt_token_ids_tensor
    vllm.v1.worker.gpu_model_runner.InputBatch._make_prompt_token_ids_tensor = _make_prompt_token_ids_tensor

    from vllm.v1.worker.gpu_worker import Worker
    from vllm_mindspore.v1.worker.gpu_worker import init_device

    from vllm_mindspore.worker.profile import (
        wrapper_worker_init,
        wrapper_worker_init_device,
    )
    Worker.__init__ = wrapper_worker_init(Worker.__init__)
    Worker.init_device = wrapper_worker_init_device(init_device)

    import vllm.v1.utils
    from vllm_mindspore.v1.utils import copy_slice

    vllm.v1.utils.copy_slice = copy_slice
    vllm.v1.worker.gpu_input_batch.copy_slice = copy_slice

    from vllm_mindspore.v1.sample.ops.penalties import _convert_to_tensors
    import vllm.v1.sample.ops.penalties

    vllm.v1.sample.ops.penalties._convert_to_tensors = _convert_to_tensors
    import vllm.model_executor.layers.utils
    from vllm_mindspore.model_executor.layers.utils import apply_penalties

    vllm.model_executor.layers.utils.apply_penalties = apply_penalties
    vllm.v1.sample.ops.penalties.apply_penalties = apply_penalties


    from vllm_mindspore.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p, random_sample, \
        apply_top_k_only, topk_topp_sampler_forward_native

    import vllm.v1.sample.ops.topk_topp_sampler
    from vllm.v1.sample.ops.topk_topp_sampler import TopKTopPSampler

    TopKTopPSampler.forward_native = topk_topp_sampler_forward_native
    vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p = apply_top_k_top_p
    vllm.v1.sample.ops.topk_topp_sampler.random_sample = random_sample
    vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_only = apply_top_k_only
    from vllm_mindspore.v1.sample.sampler import apply_temperature
    import vllm.v1.sample.sampler

    vllm.v1.sample.sampler.Sampler.apply_temperature = apply_temperature

    from vllm_mindspore.distributed.shm_broadcast import initialize_ShmRingBuffer
    from vllm.distributed.device_communicators.shm_broadcast import ShmRingBuffer

    ShmRingBuffer.__init__ = initialize_ShmRingBuffer

    from vllm_mindspore.v1.worker.gpu_worker import compile_or_warm_up_model
    from vllm.v1.worker.gpu_worker import Worker

    Worker.compile_or_warm_up_model = compile_or_warm_up_model

    from vllm_mindspore.v1.core.sched.scheduler import update_from_output
    from vllm.v1.core.sched.scheduler import Scheduler
    Scheduler.update_from_output = update_from_output

    from vllm_mindspore.v1.executor.multiproc_executor import executor_ensure_worker_termination
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor
    MultiprocExecutor._ensure_worker_termination = executor_ensure_worker_termination
