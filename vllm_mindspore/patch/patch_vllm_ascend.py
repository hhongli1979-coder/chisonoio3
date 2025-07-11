import sys
import warnings
import types

fake_mod = types.ModuleType("torch_npu.npu.streams")
fake_mod.Event = type("Event", (), {})
sys.modules.update({"torch_npu.npu.streams": fake_mod})

import torchair
if not hasattr(torchair, "scope"):
    class _FakeScope:
        npu_stream_switch = lambda *a, **kw: None
        npu_wait_tensor = lambda *a, **kw: None
    torchair.scope = _FakeScope
    sys.modules["torchair.scope"] = torchair.scope

import torch
import torch.ops.other
torch.ops.other.finfo_dtype[torch.float8_e4m3fn] = torch.ops.other.finfo_dtype[torch.float16]


import vllm.platforms
from vllm_ascend.platform import NPUPlatform
from vllm_mindspore.platforms.ascend import AscendPlatform
NPUPlatform.get_attn_backend_cls = AscendPlatform.get_attn_backend_cls
vllm.platforms._current_platform = NPUPlatform()

import importlib
import vllm.attention.selector
importlib.reload(vllm.attention.selector)

if "vllm" in sys.modules:
    # Check models variable in sub process, cannot raise here.
    warnings.warn(
        "vllm import before vllm_mindspore, vllm_mindspore cannot worker right!"
    )

# 1. set env before import mindspore.
from vllm_mindspore.scripts import env_setup
env_setup()

# 2. update the log configuration ahead of other modifications.
import vllm_mindspore.logger
# ================ For vllm ================

import vllm.engine.arg_utils
from vllm_mindspore.engine.arg_utils import _is_v1_supported_oracle
vllm.engine.arg_utils.EngineArgs._is_v1_supported_oracle = _is_v1_supported_oracle

import vllm.v1.engine.core
from vllm_mindspore.v1.engine.core import (
    _init_data_parallel,
    shutdown,
)
vllm.v1.engine.core.DPEngineCoreProc._init_data_parallel = _init_data_parallel
vllm.v1.engine.core.DPEngineCoreProc.shutdown = shutdown

from vllm_mindspore.utils import (
    direct_register_custom_op,
    make_tensor_with_pad,
    async_tensor_h2d,
    get_dtype_size,
    ascend_device_count_stateless,
    ascend_is_initialized,
)

vllm.utils.direct_register_custom_op = direct_register_custom_op
vllm.utils.make_tensor_with_pad = make_tensor_with_pad
vllm.utils.async_tensor_h2d = async_tensor_h2d
vllm.utils.get_dtype_size = get_dtype_size
vllm.utils.cuda_device_count_stateless = ascend_device_count_stateless
vllm.utils.cuda_is_initialized = ascend_is_initialized
vllm.config.cuda_device_count_stateless = ascend_device_count_stateless

import vllm.executor

vllm.executor.cuda_device_count_stateless = ascend_device_count_stateless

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
vllm.model_executor.model_loader.default_loader.get_model_architecture = (
    get_ms_model_architecture
)

from vllm_mindspore.model_executor.sampling_metadata import (
    SequenceGroupToSample,
    SamplingMetadataCache,
    SamplingMetadata,
    SamplingTensors
)

vllm.model_executor.SamplingMetadataCache = SamplingMetadataCache
vllm.model_executor.SamplingMetadata = SamplingMetadata
vllm.model_executor.sampling_metadata.SequenceGroupToSample = SequenceGroupToSample
vllm.model_executor.sampling_metadata.SamplingMetadataCache = SamplingMetadataCache
vllm.model_executor.sampling_metadata.SamplingMetadata = SamplingMetadata
vllm.model_executor.sampling_metadata.SamplingTensors = SamplingTensors

from vllm_mindspore.model_executor.model_loader.weight_utils import (
    safetensors_weights_iterator,
)

vllm.model_executor.model_loader.default_loader.safetensors_weights_iterator = (
    safetensors_weights_iterator
)

from vllm_mindspore.executor.multiproc_worker_utils import (
    get_mp_context as ms_get_mp_context,
    terminate_worker as ms_terminate_worker,
)

# To patching the get_mp_context, should import it first.
from vllm.executor.multiproc_worker_utils import get_mp_context

vllm.executor.multiproc_worker_utils.get_mp_context = ms_get_mp_context

import vllm.executor.multiproc_worker_utils

vllm.executor.multiproc_worker_utils.ProcessWorkerWrapper.terminate_worker = ms_terminate_worker

import vllm.v1.executor.multiproc_executor
vllm.v1.executor.multiproc_executor.get_mp_context = ms_get_mp_context
import vllm.v1.utils
vllm.v1.utils.get_mp_context = ms_get_mp_context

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


from vllm_mindspore.config import _verify_quantization, _verify_args, vllm_config_post_init, model_post_init, \
    _get_and_verify_dtype, stateless_init_dp_group, has_unfinished_dp

vllm.config.ModelConfig._verify_quantization = _verify_quantization
vllm.config.VllmConfig.__post_init__ = vllm_config_post_init
vllm.config.SchedulerConfig._verify_args = _verify_args
vllm.config.CompilationConfig.model_post_init = model_post_init
vllm.config._get_and_verify_dtype = _get_and_verify_dtype
vllm.config.ParallelConfig.stateless_init_dp_group = stateless_init_dp_group
vllm.config.ParallelConfig.has_unfinished_dp = has_unfinished_dp

from vllm_mindspore.utils import update_modules
from vllm_mindspore.attention.backends import ms_attn
update_modules("vllm.attention.backends.flash_attn", ms_attn)

from vllm_mindspore.worker.spec_decode_worker import (
    spec_decode_worker_init,
    _run_no_spec,
    _verify_tokens,
    _create_output,
    _merge_outputs,
)
from vllm.spec_decode.spec_decode_worker import SpecDecodeWorker
SpecDecodeWorker.__init__ = spec_decode_worker_init
SpecDecodeWorker._verify_tokens = _verify_tokens
SpecDecodeWorker._run_no_spec = _run_no_spec

from vllm.model_executor.layers.spec_decode_base_sampler import SpecDecodeBaseSampler
SpecDecodeBaseSampler._create_output = _create_output

from vllm.spec_decode.top1_proposer import Top1Proposer
Top1Proposer._merge_outputs = _merge_outputs

from vllm_mindspore.model_executor.layers.rejection_sampler import _smallest_positive_value, _multinomial
from vllm.model_executor.layers.rejection_sampler import RejectionSampler
RejectionSampler._smallest_positive_value = _smallest_positive_value
RejectionSampler._smallest_positive_value.__set_name__(RejectionSampler, '_smallest_positive_value')
vllm.model_executor.layers.rejection_sampler._multinomial = _multinomial

from vllm_mindspore.v1.sample import rejection_sampler
update_modules("vllm.v1.sample.rejection_sampler", rejection_sampler)

from vllm_mindspore.v1.spec_decode import eagle
update_modules("vllm.v1.spec_decode.eagle", eagle)

from vllm_mindspore.v1.attention.backends import flash_attn
import vllm.v1.attention.backends
sys.modules['vllm.v1.attention.backends.flash_attn'] = flash_attn
import vllm.v1.attention.backends.flash_attn

import vllm.v1.worker.gpu_model_runner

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

# ============ For 0.9.0 start ===========
import importlib
memory_mod = importlib.import_module("torch.cuda.memory")
if not hasattr(memory_mod, "NPUPluggableAllocator"):
    memory_mod.NPUPluggableAllocator = memory_mod.CUDAPluggableAllocator
sys.modules["torch_npu.op_plugin"] = types.ModuleType("torch_npu.op_plugin")
sys.modules["torch_npu.op_plugin.atb"] = types.ModuleType("torch_npu.op_plugin.atb")
fake_mod = types.ModuleType("torch_npu.op_plugin.atb._atb_ops")
fake_mod._register_atb_extensions = lambda *a, **kw: None
sys.modules["torch_npu.op_plugin.atb._atb_ops"] = fake_mod
fake_mod = types.ModuleType("torchair._contrib")
sys.modules["torchair._contrib"] = fake_mod
fake_mod = types.ModuleType("torchair._contrib.custom_torch_ops")
sys.modules["torchair._contrib.custom_torch_ops"] = fake_mod
import torch
if not hasattr(torch, "Tag"):
    class _FakeTag:
        needs_fixed_stride_order = "needs_fixed_stride_order"
    torch.Tag = _FakeTag
if not hasattr(torch._dynamo, "cache_size"):
    class CacheSize:
        def __init__(self):
            self.config = types.SimpleNamespace(cache_size_limit=0)
    sys.modules["torch._dynamo.cache_size"] = CacheSize
    torch._dynamo.cache_size = CacheSize()
if not hasattr(torch, "_logging"):
    class FakeLogging:
        @staticmethod
        def set_logs(*args, **kwargs): ...
    torch._logging = FakeLogging()
fake_fused_moe = types.ModuleType("vllm.model_executor.layers.fused_moe.fused_moe")
fake_fused_moe.direct_register_custom_op = lambda *a, **kw: None
fake_fused_moe.grouped_topk = lambda *a, **kw: None
sys.modules["vllm.model_executor.layers.fused_moe.fused_moe"] = fake_fused_moe
import vllm_ascend.ops
vllm_ascend.ops.register_dummy_fusion_op = lambda *a, **kw: None

if "torch_npu.npu" not in sys.modules:
    fake_npu_mod = types.ModuleType("torch_npu.npu")
    sys.modules["torch_npu.npu"] = fake_npu_mod
else:
    fake_npu_mod = sys.modules["torch_npu.npu"]

# Add a fake _lazy_init method to torch_npu.npu
fake_npu_mod._lazy_init = lambda *args, **kwargs: None

if "torch_npu._C" not in sys.modules:
    fake_c_mod = types.ModuleType("torch_npu._C")
    sys.modules["torch_npu._C"] = fake_c_mod
else:
    fake_c_mod = sys.modules["torch_npu._C"]

# Add a fake _npu_get_soc_version method to torch_npu._C
fake_c_mod._npu_get_soc_version = lambda *args, **kwargs: None
# ============ For 0.9.0 end ===========

# ================ For vllm-ascend ================
fake_mod = types.ModuleType("vllm_ascend.vllm_ascend_C")
fake_mod.init_module = fake_mod.python_create_and_map = fake_mod.python_unmap_and_release = lambda *a, **kw: None
sys.modules.update({"vllm_ascend.vllm_ascend_C": fake_mod})

# ================ End ================

# ============ For v1 start ===========
from vllm_mindspore.config import _get_and_verify_dtype
vllm.config._get_and_verify_dtype = _get_and_verify_dtype

from vllm_mindspore.worker.model_runner_v1 import _dummy_run, _process_reqs
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
# NPUModelRunner._dummy_run = _dummy_run
NPUModelRunner._process_reqs = _process_reqs

from vllm_mindspore.worker.worker_v1 import determine_available_memory
from vllm_ascend.worker.worker_v1 import NPUWorker
NPUWorker.determine_available_memory = determine_available_memory

from vllm_mindspore.worker.model_runner_v1 import initialize_kv_cache
NPUModelRunner.initialize_kv_cache = initialize_kv_cache

from vllm_mindspore.v1.worker.gpu_worker import compile_or_warm_up_model
from vllm_ascend.worker.worker_v1 import NPUWorker
NPUWorker.compile_or_warm_up_model = compile_or_warm_up_model
# ============ For v1 end ===========