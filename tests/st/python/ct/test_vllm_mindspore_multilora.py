# SPDX-License-Identifier: Apache-2.0

# Copyright 2025 Huawei Technologies Co., Ltd.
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

import os
import json
import time
import requests
import pytest
from unittest.mock import patch
import vllm_mindspore
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from tests.st.python.utils.common_utils import (teardown_function,
                                                setup_function, MODEL_PATH)
from tests.st.python.utils.serve_utils import (start_vllm_server,
                                               get_key_counter_from_log,
                                               stop_vllm_server, save_output,
                                               run_service_accuracy,
                                               process_request, check_hit)

# def env
env_vars = {
    "VLLM_MS_MODEL_BACKEND": "Native",
    "LCCL_DETERMINISTIC": "1",
    "HCCL_DETERMINISTIC": "true",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ATB_LLM_LCOC_ENABLE": "0",
}

QWEN_7B_MODEL = MODEL_PATH["Qwen2.5-7B-Instruct"]
QWEN_32B_MODEL = MODEL_PATH["Qwen2.5-32B-Instruct"]
LORA_PATH = MODEL_PATH["Qwen2.5-7B-Lora-Law"]
QWEN_7B_LORA_LAW = MODEL_PATH["Qwen2.5-7B-Lora-Law"]
QWEN_7B_LORA_MEDICAL = MODEL_PATH["Qwen2.5-7B-Lora-Medical"]
"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_offline_multilora_002():
    """
    Test Summary:
        离线native qwen模型默认架构启动,
        不设置--enable-lora, 传入LoRARequest
    Expected Result:
        报错合理
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law
    """
    model = QWEN_7B_MODEL
    prompts = ["Hello,", "你好,"]
    sampling_params = SamplingParams(temperature=0.0,
                                     top_p=0.95,
                                     top_k=3,
                                     repetition_penalty=2.0)
    llm = LLM(model=model, tensor_parallel_size=1)
    with pytest.raises(ValueError) as err:
        llm.generate(prompts,
                     sampling_params,
                     lora_request=LoRARequest("lora1", 1, QWEN_7B_LORA_LAW))
    assert "LoRA is not enabled!" in str(err.value)


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_offline_multilora_003():
    """
    Test Summary:
        离线native qwen模型默认架构启动,
        设置enable-lora, LoRARequest不同的lora传入重复的lora id
    Expected Result:
        不报错
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law, Qwen2.5-7B-Lora-Medical
    """
    model = QWEN_7B_MODEL
    prompts = ["Hello,", "你好,"]
    sampling_params = SamplingParams(temperature=0.0,
                                     top_p=0.95,
                                     top_k=3,
                                     repetition_penalty=2.0)
    llm = LLM(model=model,
              max_lora_rank=64,
              max_loras=1,
              enable_lora=True,
              tensor_parallel_size=4)
    outputs = llm.generate(prompts,
                           sampling_params,
                           lora_request=[
                               LoRARequest("lora1", 1, QWEN_7B_LORA_LAW),
                               LoRARequest("lora2", 1, QWEN_7B_LORA_MEDICAL)
                           ])
    for i, output in enumerate(outputs):
        prompt = output.prompt
        save_output(["test_vllm_ms_offline_multilora_003", output])
        assert prompt == prompts[i]
        assert output.finished is True


"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_offline_multilora_004():
    """
    Test Summary:
        离线native qwen模型默认架构启动,
        设置enable-lora, LoRARequest相同的lora传入不同的lora id
    Expected Result:
        不报错
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law, Qwen2.5-7B-Lora-Medical
    """
    model = QWEN_7B_MODEL
    prompts = ["Hello,", "你好,"]
    sampling_params = SamplingParams(temperature=0.0,
                                     top_p=0.95,
                                     top_k=3,
                                     repetition_penalty=2.0)
    llm = LLM(model=model,
              max_lora_rank=64,
              max_loras=1,
              enable_lora=True,
              max_model_len=1024,
              max_num_batched_tokens=1024)
    outputs = llm.generate(prompts,
                           sampling_params,
                           lora_request=[
                               LoRARequest("lora1", 1, QWEN_7B_LORA_LAW),
                               LoRARequest("lora1", 2, QWEN_7B_LORA_MEDICAL)
                           ])
    for i, output in enumerate(outputs):
        prompt = output.prompt
        save_output(["test_vllm_ms_offline_multilora_004", output])
        assert prompt == prompts[i]
        assert output.finished is True


"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_offline_multilora_005():
    """
    Test Summary:
        离线native qwen模型默认架构启动,
        设置enable-lora, LoRARequest传入错误的lora_path
    Expected Result:
        报错合理
    Model Info:
        Qwen2.5-7B-Instruct
    """
    model = QWEN_7B_MODEL
    prompts = ["Hello,", "你好,"]
    lora_path = "/path/to/error/lora"
    sampling_params = SamplingParams(temperature=0.0,
                                     top_p=0.95,
                                     top_k=3,
                                     repetition_penalty=2.0)
    llm = LLM(model=model,
              max_lora_rank=64,
              max_loras=1,
              enable_lora=True,
              max_model_len=1024,
              max_num_batched_tokens=1024,
              tensor_parallel_size=1)
    with pytest.raises(ValueError,
                       match="No adapter found for /path/to/error/lora"):
        llm.generate(prompts,
                     sampling_params,
                     lora_request=LoRARequest("lora1", 1, lora_path))


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_001():
    """
    Test Summary:
        在线native qwen模型默认架构启动,
        正确设置--enable-lora --lora-modules
    Expected Result:
        推理正常
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law
    """
    model = QWEN_7B_MODEL
    log_name = "test_vllm_ms_server_multilora_001.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        extra_params=f'--enable-lora --max_lora_rank=64 --max_loras=1 '
        f'--max_model_len=1024 --max_num_batched_tokens=1024 '
        f'--lora-modules lora1="{QWEN_7B_LORA_LAW}"')
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {"model": model, "prompt": ["你好"], "top_k": 1, "top_p": 0.95}
    json_data = json.dumps(data)
    response = requests.post(url,
                             data=json_data,
                             headers={'Content-Type': 'application/json'})
    save_output(["test_vllm_ms_server_multilora_001", str(response.json())])
    stop_vllm_server(process)
    assert response.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_002():
    """
    Test Summary:
        在线native qwen模型默认架构启动,
        不设置--enable-lora, 设置--lora-modules {name}={path}
    Expected Result:
        报错合理
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law
    """
    model = QWEN_7B_MODEL
    log_name = "test_vllm_ms_server_multilora_002.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        normal_case=False,
        extra_params='--max_lora_rank=64 --max_loras=1 --max_model_len=1024'
        '--max_num_batched_tokens=1024 '
        '--lora-modules lora1="{QWEN_7B_LORA_LAW}"')
    stop_vllm_server(process)
    result = get_key_counter_from_log(log_name,
                                      "ValueError: LoRA is not enabled")
    assert result >= 1


"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_003():
    """
    Test Summary:
        在线native qwen模型默认架构启动, 设置--enable-lora,
        设置--lora-modules {name}={path}的path为不存在路径
    Expected Result:
        报错合理
    Model Info:
        Qwen2.5-7B-Instruct
    """
    model = QWEN_7B_MODEL
    log_name = "test_vllm_ms_server_multilora_003.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        normal_case=False,
        extra_params='--max_lora_rank=64 --max_loras=1 --max_model_len=1024 '
        '--enable-lora --max_num_batched_tokens=1024 '
        '--lora-modules lora1="/path/to/error/lora"')
    stop_vllm_server(process)
    result = get_key_counter_from_log(log_name,
                                      "ValueError: Loading lora lora1 failed")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_004():
    """
    Test Summary:
        在线native qwen模型默认架构启动,
        设置--enable-lora, 重复设置--lora-modules {name}={path}的name为同一个
    Expected Result:
        报错合理
    Model Info:
        Qwen2.5-7B-Instruct
    """
    model = QWEN_7B_MODEL
    path = QWEN_7B_LORA_LAW
    path2 = QWEN_7B_LORA_MEDICAL
    log_name = "test_vllm_ms_server_multilora_004.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        normal_case=False,
        extra_params=f'--max_lora_rank=64 --max_loras=1 --max_model_len=1024 '
        f'--enable-lora --max_num_batched_tokens=1024 '
        f'--lora-modules lora1="{path}" lora1="{path2}" ')
    stop_vllm_server(process)
    result = get_key_counter_from_log(
        log_name,
        "ValueError: The lora adapter 'lora1' has already been loaded")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_005():
    """
    Test Summary:
        在线native qwen模型默认架构启动,
        设置--enable-lora, 重复设置--lora-modules {name}={path}的path为同一个
    Expected Result:
        正常推理
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law
    """
    model = QWEN_7B_MODEL
    path = QWEN_7B_LORA_LAW
    log_name = "test_vllm_ms_server_multilora_005.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        extra_params=f'--max_lora_rank=64 --max_loras=2 --max_model_len=1024 '
        f'--enable-lora --max_num_batched_tokens=1024 '
        f'--lora-modules lora1="{path}" lora2="{path}" ')
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/'
    else:
        url = 'http://localhost:8000/'
    response = process_request("lora1", url, 2, 2, "prompt")
    response = process_request("lora2", url, 2, 2, "prompt")
    stop_vllm_server(process)
    for r in response:
        assert r not in ['404', '400', '500']
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1
    assert get_key_counter_from_log(log_name, path)


"""
@pytest.mark.level2
"""


@pytest.mark.level0
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_007():
    """
    Test Summary:
        在线native qwen模型默认架构启动, multilora+APC+CP特性耦合
    Expected Result:
        推理正常, util校验精度
    Model Info:
        Qwen2.5-7B-Instruct
    """
    model = QWEN_7B_MODEL
    log_name = "test_vllm_ms_server_multilora_007.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        extra_params=f'--tensor_parallel_size=4 --enable-lora '
        f'--max_lora_rank=64 --max_model_len=4096 '
        f'--lora-modules lora1={LORA_PATH} '
        f'--enable-prefix-caching --block_size=16 '
        f'--enable-chunked-prefill --max_num_seqs 16 '
        f'--max-num-batched-tokens 32')
    test_results = run_service_accuracy("lora1",
                                        batches=[3],
                                        seq_lengths=[100],
                                        formats=["prompt"],
                                        languages=["chinese"],
                                        concurrency_levels=[3],
                                        model_max_token=3276800,
                                        skip_mixed=True)
    time.sleep(10)
    stop_vllm_server(process)
    assert test_results.get("failure") == 0
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1
    assert check_hit(log_name)


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_offline_multilora_v1_001():
    """
    Test Summary:
        离线native qwen模型默认架构启动, 开启enable_lora,
        传入正确的LoRARequest
    Expected Result:
        正常
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law, Qwen2.5-7B-Lora-Medical
    """
    model = QWEN_7B_MODEL
    prompts = ["Hello,", "你好,"]
    sampling_params = SamplingParams(temperature=0.0,
                                     top_p=0.95,
                                     top_k=3,
                                     repetition_penalty=2.0)
    llm = LLM(model=model,
              max_lora_rank=64,
              max_loras=2,
              enable_lora=True,
              max_model_len=1024,
              max_num_batched_tokens=1024)
    outputs = llm.generate(prompts,
                           sampling_params,
                           lora_request=[
                               LoRARequest("lora1", 1, QWEN_7B_LORA_LAW),
                               LoRARequest("lora2", 2, QWEN_7B_LORA_MEDICAL)
                           ])
    for i, output in enumerate(outputs):
        prompt = output.prompt
        save_output(["test_vllm_ms_offline_multilora_v1_001", output])
        assert prompt == prompts[i]
        assert output.finished is True


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_multilora_v1_001():
    """
    Test Summary:
        在线native qwen模型默认架构启动,　设置enable-lora,
        设置lora-modules lora1=xxx lora2=xxx,
        混合发送基础模型、lora1、lora2的请求
    Expected Result:
        请求发送正常, 推理正常
    Model Info:
        Qwen2.5-7B-Instruct, Qwen2.5-7B-Lora-Law, Qwen2.5-7B-Lora-Medical
    """
    model = QWEN_7B_MODEL
    log_name = "test_vllm_ms_server_multilora_006.log"
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        extra_params=f'--enable-lora --max_lora_rank=64 --max_model_len=4096 '
        f'--lora-modules lora1={QWEN_7B_LORA_LAW} '
        f'lora2={QWEN_7B_LORA_MEDICAL}')
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/'
    else:
        url = 'http://localhost:8000/'
    response = []
    response.append(process_request(model, url, 2, 2, "prompt"))
    response.append(process_request("lora1", url, 2, 2, "prompt"))
    response.append(process_request("lora2", url, 2, 2, "prompt"))
    stop_vllm_server(process)
    for r in response:
        assert r not in ['404', '400', '500']
        save_output(["test_vllm_ms_server_multilora_v1_001", r])
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1
    """
    assert get_key_counter_from_log(log_name, "lora1") > 5
    assert get_key_counter_from_log(log_name, "lora2") > 5
    """
