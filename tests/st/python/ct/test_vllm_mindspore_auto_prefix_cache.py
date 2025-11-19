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
import pytest
import time
import json
import requests
import regex as re
from unittest.mock import patch
import vllm_mindspore
import mindspore as ms
from vllm import LLM, SamplingParams

from tests.st.python.utils.common_utils import (teardown_function,
                                                setup_function, MODEL_PATH)

from tests.st.python.utils.serve_utils import (start_vllm_server,
                                               get_key_counter_from_log,
                                               stop_vllm_server, save_output,
                                               run_service_accuracy)

# def env
env_vars = {
    "VLLM_MS_MODEL_BACKEND": "Native",
    "LCCL_DETERMINISTIC": "1",
    "HCCL_DETERMINISTIC": "true",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ATB_LLM_LCOC_ENABLE": "0",
}

QWEN_7B_MODEL = MODEL_PATH["Qwen2.5-7B-Instruct"]


def check_hit(log_name):
    dirname, _ = os.path.split(os.path.abspath(__file__))
    log_path = os.path.join(dirname, '..', log_name)
    is_hit = False
    rates = []
    with open(log_path) as f:
        log_lines = f.readlines()
    for line in log_lines:
        match = re.search(r'Prefix cache hit rate: (GPU: ){0,1}(\d+\.\d{1,})%',
                          line)
        if match:
            rates.append(float(match.group(2)))
    save_output(["Prefix cache hit rate: GPU: ", rates])
    if rates:
        if rates[-1] > 0:
            is_hit = True
    else:
        raise ValueError("未匹配到prefix cache！")
    return is_hit


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_offline_apc_001():
    """
    Test Summary:
        离线native qwen模型使用默认方式启动, 连续发送两条请求
    Expected Result:
        推理正常, 首token时长优化
    Model Info:
        Qwen2.5-7B-Instruct
    """
    model = QWEN_7B_MODEL
    prompts = [
        "HelloHelloHelloHelloHelloHelloHelloHelloHelloHelloHello",
        "你好你好你好你好你好你好你好你好你好你好你好你好你好你好你好"
    ] * 1000
    sampling_params = SamplingParams(temperature=0.0, top_p=0.95, max_tokens=1)
    llm = LLM(model=model, block_size=16)
    llm.generate("warm up" * 32, sampling_params)
    times = []
    for _ in range(2):
        ms.runtime.synchronize()
        start_time = time.time()
        outputs = llm.generate(prompts, sampling_params)
        ms.runtime.synchronize()
        end_time = time.time()
        times.append(end_time - start_time)
    for output in outputs:
        save_output(["test_vllm_ms_offline_apc_001", output])
        assert output.finished


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_apc_002():
    """
    Test Summary:
        在线native qwen模型使用默认方式启动, 发送多batch
    Expected Result:
        推理正常, Prefix cache成功命中
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_ms_server_apc_002.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(model,
                                log_name,
                                extra_params='--block_size=16')
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {
        "model": model,
        "prompt": ["这是一篇新闻: 买商品、购服务，随着生产生活秩序恢复，"
                   "消费市场逐渐升温。物价水平怎么样？"] * 100,
        "top_k": 1
    }
    json_data = json.dumps(data)
    repeat_time = 2
    for _ in range(repeat_time):
        response = requests.post(url,
                                 data=json_data,
                                 headers={'Content-Type': 'application/json'})
    time.sleep(30)
    stop_vllm_server(process)
    save_output(["test_vllm_ms_server_apc_002", str(response.json())])
    assert response.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1
    assert check_hit(log_name)


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_apc_003():
    """
    Test Summary:
        在线native qwen模型使用默认方式启动, 使用util校验精度
    Expected Result:
        推理正常, Prefix cache成功命中
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_ms_server_apc_003.log"
    model = QWEN_7B_MODEL
    stop_vllm_server()
    process = start_vllm_server(
        model,
        log_name,
        start_mode='serve',
        extra_params='--tensor_parallel_size=4 --block_size=16')
    test_results = run_service_accuracy(model,
                                        batches=[3],
                                        seq_lengths=[1000],
                                        concurrency_levels=[3],
                                        model_max_token=3276800)
    time.sleep(10)
    stop_vllm_server(process)
    assert test_results.get("failure") < 3
    assert check_hit(log_name)
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_ms_server_apc_004():
    """
    Test Summary:
        在线native qwen模型使用默认方式启动, 关闭APC特性, 连续发送两条请求
    Expected Result:
        推理正常, Prefix cache无命中
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_ms_server_apc_004.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(model,
                                log_name,
                                start_mode='serve',
                                extra_params='--no-enable-prefix-caching '
                                '--block_size=16')
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {
        "model": model,
        "prompt": ["这是一篇新闻: 买商品、购服务，随着生产生活秩序恢复，"
                   "消费市场逐渐升温。物价水平怎么样？"],
        "top_k": 1
    }
    json_data = json.dumps(data)
    repeat_time = 2
    for _ in range(repeat_time):
        response = requests.post(url,
                                 data=json_data,
                                 headers={'Content-Type': 'application/json'})
    time.sleep(30)
    save_output(["test_vllm_ms_server_apc_004", str(response.json())])
    assert response.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1
    assert not check_hit(log_name)
    stop_vllm_server(process)
