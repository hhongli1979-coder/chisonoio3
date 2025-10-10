# SPDX-License-Identifier: Apache-2.0

# Adapted from
# https://github.com/vllm-project/vllm/blob/main/tests/v1/core/
# test_scheduler.py
#
# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright 2024-2025 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Test v1 Scheduler."""
import os
from typing import Optional
import pytest
from unittest.mock import patch

import vllm_mindspore
import mindspore as ms

from vllm.config import (CacheConfig, KVTransferConfig, ModelConfig,
                         SchedulerConfig, SpeculativeConfig, VllmConfig)
from vllm.multimodal.inputs import MultiModalKwargs, PlaceholderRange
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (FullAttentionSpec, KVCacheConfig,
                                        KVCacheGroupSpec, KVCacheTensor)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager
from vllm import LLM, SamplingParams

from vllm_mindspore.v1.core.sched.scheduler import EnhancedScheduler

from tests.st.python.utils.cases_parallel import cleanup_subprocesses

EOS_TOKEN_ID = 151645
MODEL_PATH = "/home/workspace/mindspore_dataset/weight/Qwen3-0.6B"


def teardown_function():
    cleanup_subprocesses()


def create_scheduler(
    model: str = MODEL_PATH,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    enable_chunked_prefill: bool = True,
    enable_prefix_caching: bool = True,
    long_prefill_token_threshold: int = 0,
    disable_chunked_mm_input: bool = False,
    num_blocks: int = 10000,
    block_size: int = 16,
    max_model_len: Optional[int] = None,
):
    if max_model_len is None:
        max_model_len = max_num_batched_tokens
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=long_prefill_token_threshold,
        disable_chunked_mm_input=disable_chunked_mm_input,
        enable_chunked_prefill=enable_chunked_prefill,
    )
    model_config = ModelConfig(
        model=model,
        task="auto",
        tokenizer=model,
        tokenizer_mode="auto",
        trust_remote_code=True,
        dtype="float16",
        seed=42,
    )
    # Cache config, optionally force APC
    kwargs_cache = ({} if enable_prefix_caching is None else {
        'enable_prefix_caching': enable_prefix_caching
    })
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        swap_space=0,
        cache_dtype="auto",
        **kwargs_cache,
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,  # A large number of blocks to hold all requests
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(['layer'],
                             FullAttentionSpec(block_size, 1, 1, ms.float32,
                                               False))
        ],
    )
    cache_config.num_gpu_blocks = num_blocks
    return EnhancedScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        log_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def create_requests(num_requests: int,
                    num_tokens: int = 10,
                    mm_positions: Optional[list[PlaceholderRange]] = None,
                    max_tokens: int = 16,
                    stop_token_ids: Optional[list[int]] = None,
                    prompt_logprobs: Optional[int] = None):
    sampling_params = SamplingParams(ignore_eos=False,
                                     max_tokens=max_tokens,
                                     stop_token_ids=stop_token_ids,
                                     prompt_logprobs=prompt_logprobs)
    requests = []
    for i in range(num_requests):
        if mm_positions is not None:
            mm_position = mm_positions[i]
            mm_inputs = [MultiModalKwargs({})] * len(mm_position)
        else:
            mm_position = None
            mm_inputs = None
        request = Request(
            request_id=f"{i}",
            prompt_token_ids=[i] * num_tokens,
            sampling_params=sampling_params,
            multi_modal_inputs=mm_inputs,
            multi_modal_placeholders=mm_position,
            multi_modal_hashes=None,
            eos_token_id=EOS_TOKEN_ID,
        )
        requests.append(request)
    return requests


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_default_schedule():
    scheduler = create_scheduler(max_num_batched_tokens=1024,
                                 enable_prefix_caching=True,
                                 enable_chunked_prefill=True)
    # 15 * 1000 > 1024
    requests = create_requests(num_requests=15, num_tokens=100)
    for request in requests:
        scheduler.add_request(request)

    # Test initial scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 11
    assert len(output.scheduled_cached_reqs) == 0
    assert len(output.finished_req_ids) == 0

    # Verify part requests are scheduled.
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert (num_tokens == len(requests[int(req_id)].prompt_token_ids)
                or num_tokens == 24)

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == 4
    assert len(scheduler.running) == 11
    for i, request in enumerate(requests):
        if i < len(scheduler.running):
            assert scheduler.running[i] == request
        else:
            assert request in scheduler.waiting

    # second scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 4
    assert len(output.scheduled_cached_reqs) == 1
    assert len(output.finished_req_ids) == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 15


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_enhanced_schedule():
    scheduler = create_scheduler(max_num_batched_tokens=1024,
                                 enable_prefix_caching=False,
                                 enable_chunked_prefill=False)
    # 15 * 1000 > 1024
    requests = create_requests(num_requests=15, num_tokens=100)
    for request in requests:
        scheduler.add_request(request)

    # Test initial scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 10
    assert len(output.scheduled_cached_reqs) == 0
    assert len(output.finished_req_ids) == 0

    # Verify part requests are scheduled.
    for req_id, num_tokens in output.num_scheduled_tokens.items():
        assert num_tokens == len(requests[int(req_id)].prompt_token_ids)

    # Verify requests moved from waiting to running
    assert len(scheduler.waiting) == 5
    assert len(scheduler.running) == 10
    for i, request in enumerate(requests):
        if i < len(scheduler.running):
            assert scheduler.running[i] == request
        else:
            assert request in scheduler.waiting

    # second scheduling
    output = scheduler.schedule()
    assert len(output.scheduled_new_reqs) == 5
    assert len(output.scheduled_cached_reqs) == 0
    assert len(output.finished_req_ids) == 0
    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 15


env_vars = {
    "ASCEND_CUSTOM_PATH": os.path.expandvars("$ASCEND_HOME_PATH/../"),
    "VLLM_MS_MODEL_BACKEND": "Native",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "MS_ALLOC_CONF": "enable_vmm:True",
    "LCCL_DETERMINISTIC": "1",
    "HCCL_DETERMINISTIC": "true",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ATB_LLM_LCOC_ENABLE": "0",
    "VLLM_USE_V1": "1",
}


@patch.dict(os.environ, env_vars)
@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
def test_enhanced_schedule_end_to_end():
    # Create a sampling params object.
    sampling_params = SamplingParams(temperature=0.0, max_tokens=4, top_k=1)

    # Create an LLM.
    llm = LLM(model=MODEL_PATH,
              gpu_memory_utilization=0.9,
              tensor_parallel_size=1,
              max_num_seqs=10,
              max_num_batched_tokens=128,
              max_model_len=256,
              enable_prefix_caching=False,
              enable_chunked_prefill=False)

    # long request will be ignored.
    prompts1 = [
        "<|im_start|>user\n请你按照指定的情感分类标准，将提供的文本准确归类到中性、"
        "负面或正面三个类别中的某一类。在进行分类前，可先结合文本所表达的态度、语气及"
        "情感倾向进行简要分析：若文本仅客观陈述事实、未明显流露积极或消极倾向，则归为中性；"
        "若文本包含肯定、喜爱、满意等积极情绪及正向评价，归为正面；若文本带有否定、不满、厌恶"
        "等消极情绪及负面评价，归为负面。本次需要分类的文本内容为：我认为这次假期还可以。"
        "请先简要说明分类依据（如文本中关键表述所传递的情感强度、是否存在明确的正负向倾向等），"
        "再给出最终的情感分类结果。\n情感：<|im_end|>\n"
    ]
    outputs = llm.generate(prompts1, sampling_params)
    finish_reason = outputs[0].outputs[0].finish_reason
    assert finish_reason == "length"

    # norm requests will be scheduled.
    prompts2 = [
        "<|im_start|>user\n将文本分类为中性、负面或正面。 "
        "\n文本：我认为这次假期还可以。 \n情感：<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ] * 5
    outputs = llm.generate(prompts2, sampling_params)
    except_list = ['情感：中性']
    for _, output in enumerate(outputs):
        generated_text = output.outputs[0].text
        assert generated_text == except_list[
            0], f"Expected: {except_list[0]}, but got: {generated_text}"
