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
import pytest
import os
import sys
import json
import List
import requests
from unittest.mock import patch
from tests.st.python.utils.common_utils import (teardown_function,
                                                setup_function, MODEL_PATH)
from tests.st.python.utils.serve_utils import (start_vllm_server,
                                               get_key_counter_from_log,
                                               stop_vllm_server, save_output)

import vllm_mindspore
import mindspore as ms
from mindspore import mint
from vllm_mindspore.sequence import SequenceData, SequenceGroupMetadata
from vllm.model_executor.layers.sampler import Sampler
from vllm import LLM, SamplingParams
from vllm.model_executor.sampling_metadata import SamplingMetadata
from openai import OpenAI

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


class MockLogitsSampler(Sampler):

    def __init__(self, fake_logits):
        super().__init__()
        self.fake_logits = fake_logits

    def forward(self, *args, **kwargs):
        return super().forward(*args, **kwargs)


def get_sampling_result(sampling_params: List[SamplingParams]):
    device = 'cuda'
    vocab_size = 8
    seq_group_metadata_list: List[SequenceGroupMetadata] = []
    seq_lens: List[int] = []
    for i in range(6):
        seq_group_metadata_list.append(
            SequenceGroupMetadata(
                request_id=f"test_{i}",
                is_prompt=True,
                seq_data={0: SequenceData.from_seqs([1, 2, 3])},
                sampling_params=sampling_params[i],
                block_tables={0: [1]},
            ))
        seq_lens.append(seq_group_metadata_list[-1].seq_data[0].get_len())

    sampling_metadata = SamplingMetadata.prepare(seq_group_metadata_list,
                                                 seq_lens,
                                                 query_lens=seq_lens,
                                                 device=device,
                                                 pin_memory=False)
    fake_logits = mint.full((6, vocab_size), 0.01, dtype=ms.float16)
    fake_logits[:, 1] = 0.12
    fake_logits[:, 5] = 0.11
    fake_logits[:, 3] = 0.95
    fake_logits[0, 4] = 0.90
    fake_logits[2, 4] = 0.90
    fake_logits[3, 4] = 0.90
    fake_logits[5, 4] = 0.90
    fake_logits[0, 6] = 0.95
    fake_logits[2, 6] = 0.95
    sampler = MockLogitsSampler(fake_logits)
    sampler_output = sampler(logits=fake_logits,
                             sampling_metadata=sampling_metadata)
    generated_tokens = []
    for output in sampler_output:
        generated_tokens.append(output.samples[0].output_token)
    return generated_tokens


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_001():
    """
    Test Summary:
        离线ms场景使用最简配置，prompts传入字符串，
        sampling_params为None
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    prompts = "Today is"
    sampling_params = None
    llm = LLM(model=QWEN_7B_MODEL)
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        save_output(["test_vllm_offline_001", output])
        assert prompt == prompts
        assert output.finished


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_002():
    """
    Test Summary:
        离线ms场景sampling_params配置支持的4个后处理参数
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    prompts = "Today is"
    sampling_params = SamplingParams(n=3,
                                     top_k=3,
                                     top_p=0.5,
                                     temperature=2.0,
                                     repetition_penalty=2.0)
    llm = LLM(model=QWEN_7B_MODEL)
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        prompt = output.prompt
        save_output(["test_vllm_offline_002", output])
        assert prompt == prompts
        assert output.finished
        assert len(output.outputs) == 3


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_003():
    """
    Test Summary:
        离线ms场景llm.generate的promtps是空字符串
    Expected Result:
        运行报错 ValueError
    Model Info:
        Qwen2.5-7B-Instruct
    """
    prompts = ""
    sampling_params = SamplingParams(top_k=1)
    llm = LLM(model=QWEN_7B_MODEL)
    with pytest.raises(ValueError) as err:
        llm.generate(prompts, sampling_params)
    assert "The decoder prompt cannot be empty" in str(err.value)
    prompts = ["", "Today is", "Llama is"]
    with pytest.raises(ValueError) as err:
        llm.generate(prompts, sampling_params)
    assert "The decoder prompt cannot be empty" in str(err.value)


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_004():
    """
    Test Summary:
        离线ms场景llm.generate的promtps 是list(str)
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    prompts = ["I am", "Today is", "I love Beijing, because"]
    sampling_params = SamplingParams(temperature=0.0, logprobs=4)
    llm = LLM(model=QWEN_7B_MODEL)
    outputs = llm.generate(prompts, sampling_params)
    for output in outputs:
        save_output(["test_vllm_offline_004", output])
        assert output.finished
        for i in range(len(output.outputs[0].token_ids)):
            assert len(output.outputs[0].logprobs[i]) >= 4
    assert outputs[2].outputs[0].text == \
           " it is a city with a long history. " + \
           "Which of the following options correctly expresses"


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_005():
    """
    Test Summary:
        离线ms场景llm.generate的promtps 是None,prompt_token_ids为有效列表的情况
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    prompts = None
    sampling_params = None
    llm = LLM(model=QWEN_7B_MODEL)
    prompt_token_ids = [15364, 374]
    outputs = llm.generate(prompts=prompts,
                           sampling_params=sampling_params,
                           prompt_token_ids=prompt_token_ids)
    for output in outputs:
        save_output(["test_vllm_offline_005", output])
        assert output.finished


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_001():
    """
    Test Summary:
        ms服务化+请求接口,使用最简配置，prompts传入字符串
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_server_001.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(model, log_name)
    openai_api_key = "EMPTY"
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        openai_api_base = f'http://localhost:{serve_port}/v1'
    else:
        openai_api_base = "http://localhost:8000/v1"
    client = OpenAI(api_key=openai_api_key, base_url=openai_api_base)
    completion = client.completions.create(model=model, prompt="Today is")
    save_output(["test_vllm_server_001", completion])
    stop_vllm_server(process)
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_002():
    """
    Test Summary:
        ms服务化+请求接口,测试prompts为字符串列表
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_server_002.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(model, log_name)
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {
        "model": model,
        "prompt": ["I am", "Today is", "Llama is"],
        "top_k": 1
    }
    json_data = json.dumps(data)
    response = requests.post(url,
                             data=json_data,
                             headers={'Content-Type': 'application/json'})
    stop_vllm_server(process)
    save_output(["test_vllm_server_002", str(response.json())])
    assert response.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.allcards
@patch.dict(os.environ, env_vars)
def test_vllm_server_003():
    """
    Test Summary:
        ms服务化+请求接口,后处理参数组合测试,测试repetition_penalty
        temperature、top_k、top_p使用默认值
        repetition_penalty配置为0.5 ，1.5，  2，  2.5
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-32B-Instruct
    """
    log_name = "test_vllm_server_003.log"
    model = QWEN_32B_MODEL
    extra_params = "--tensor_parallel_size=8"
    process = start_vllm_server(model, log_name, extra_params=extra_params)
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {
        "model": model,
        "prompt": ["I am", "Today is", "Llama is"],
        "repetition_penalty": 0.5
    }
    json_data = json.dumps(data)
    response1 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["repetition_penalty"] = 1.5
    json_data = json.dumps(data)
    response2 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["repetition_penalty"] = 2
    json_data = json.dumps(data)
    response3 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["repetition_penalty"] = 2.5
    json_data = json.dumps(data)
    response4 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data = {
        "model": model,
        "prompt": "I love Beijing, because",
        "temperature": 0
    }
    json_data = json.dumps(data)
    response5 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    stop_vllm_server(process)
    save_output([
        "test_vllm_server_003",
        str(response1.json()),
        str(response2.json()),
        str(response3.json()),
        str(response4.json()),
        str(response5.json())
    ])
    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response3.status_code == 200
    assert response4.status_code == 200
    assert response5.json()["choices"][0]["text"] == \
           " it is the capital of China. " \
           "Which of the following options correctly expresses this sentence"
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_004():
    """
    Test Summary:
        ms服务化+请求接口,后处理参数组合测试,测试temperature
        repetition_penalty、top_k、top_p使用默认值
        temperature配置为0， 0.0001，  0.001， 2
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_server_004.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(model, log_name)
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {"model": model, "prompt": [15364, 374], "temperature": 0}
    json_data = json.dumps(data)
    response1 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["temperature"] = 0.0001
    json_data = json.dumps(data)
    response2 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["temperature"] = 0.001
    json_data = json.dumps(data)
    response3 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["temperature"] = 2
    json_data = json.dumps(data)
    response4 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})

    stop_vllm_server(process)
    save_output([
        "test_vllm_server_004",
        str(response1.json()),
        str(response2.json()),
        str(response3.json()),
        str(response4.json())
    ])
    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response3.status_code == 200
    assert response4.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_005():
    """
    Test Summary:
        ms服务化+请求接口,后处理参数组合测试,测试top_k
        repetition_penalty、temperature、top_p使用默认值
        topk覆盖0，最大int，词表长度， 词表长度-1
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_server_005.log"
    model = QWEN_7B_MODEL
    with open(os.path.join(model, "tokenizer.json")) as f:
        tokens = json.load(f)
    vocab_len = len(tokens['model']['vocab'])
    process = start_vllm_server(model, log_name)
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {"model": model, "prompt": [[15364, 374], [15364, 374]], "top_k": 0}

    json_data = json.dumps(data)
    response1 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["top_k"] = sys.maxsize
    json_data = json.dumps(data)
    response2 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["top_k"] = vocab_len
    json_data = json.dumps(data)
    response3 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["top_k"] = vocab_len - 1
    json_data = json.dumps(data)
    response4 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})

    stop_vllm_server(process)
    save_output([
        "test_vllm_server_005",
        str(response1.json()),
        str(response2.json()),
        str(response3.json()),
        str(response4.json())
    ])
    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response3.status_code == 200
    assert response4.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_006():
    """
    Test Summary:
        ms服务化+请求接口,后处理参数组合测试,测试top_p
        repetition_penalty、temperature、top_k使用默认值
        top_p覆盖0， 0.3， 0.5， 0.8
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_server_006.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(model, log_name)
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {"model": model, "prompt": "I am", "top_p": 0}
    json_data = json.dumps(data)
    response1 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["top_p"] = 0.3
    json_data = json.dumps(data)
    response2 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["top_p"] = 0.5
    json_data = json.dumps(data)
    response3 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data["top_p"] = 0.8
    json_data = json.dumps(data)
    response4 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})

    stop_vllm_server(process)
    save_output([
        "test_vllm_server_006",
        str(response1.json()),
        str(response2.json()),
        str(response3.json()),
        str(response4.json())
    ])
    assert response1.status_code == 400
    assert response2.status_code == 200
    assert response3.status_code == 200
    assert response4.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_007():
    """
    Test Summary:
        ms服务化+请求接口,后处理参数组合测试,其他组合场景
        repetition_penalty=1.5 temperature=0.001 top_k=5 top_p=0.5
        repetition_penalty=1 temperature=2 top_k=vocabSize-1 top_p=1
        repetition_penalty=2 temperature=0.001 top_k=1 top_p=1
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_server_007.log"
    model = QWEN_7B_MODEL
    with open(os.path.join(model, "tokenizer.json")) as f:
        tokens = json.load(f)
    vocab_len = len(tokens['model']['vocab'])
    process = start_vllm_server(model, log_name)
    serve_port = os.getenv("TEST_SERVE_PORT", None)
    if serve_port:
        url = f'http://localhost:{serve_port}/v1/completions'
    else:
        url = 'http://localhost:8000/v1/completions'
    data = {
        "model": model,
        "prompt": "I am",
        "repetition_penalty": 1.5,
        "temperature": 0.001,
        "top_k": 5,
        "top_p": 0.5
    }
    json_data = json.dumps(data)
    response1 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data = {
        "model": model,
        "prompt": "I am",
        "repetition_penalty": 1,
        "temperature": 2,
        "top_k": vocab_len - 1,
        "top_p": 1
    }
    json_data = json.dumps(data)
    response2 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    data = {
        "model": model,
        "prompt": "I am",
        "repetition_penalty": 2,
        "temperature": 0.001,
        "top_k": 1,
        "top_p": 1
    }
    json_data = json.dumps(data)
    response3 = requests.post(url,
                              data=json_data,
                              headers={'Content-Type': 'application/json'})
    stop_vllm_server(process)
    save_output([
        "test_vllm_server_007",
        str(response1.json()),
        str(response2.json()),
        str(response3.json())
    ])
    assert response1.status_code == 200
    assert response2.status_code == 200
    assert response3.status_code == 200
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1


"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_server_008():
    """
    Test Summary:
        后处理构造单独测试
        batch 1: topk=1,
        batch 2: topp>0.9,topk=2,0.9以上的只有1个
        batch 3: temprerature=0
        batch 4: topk=1,
        batch 5: topp>0.9,topk=2,0.9以上的只有1个
        batch 6: temprerature=0
    Expected Result:
        运行成功，推理结果正常
    """
    sampling_params_0 = SamplingParams(top_k=1)
    sampling_params_1 = SamplingParams(top_p=0.91, top_k=2)
    sampling_params_2 = SamplingParams(temperature=0)
    sampling_params_3 = SamplingParams(top_k=1)
    sampling_params_4 = SamplingParams(top_p=0.91, top_k=2)
    sampling_params_5 = SamplingParams(temperature=0)
    tokens1 = get_sampling_result([
        sampling_params_0, sampling_params_1, sampling_params_2,
        sampling_params_3, sampling_params_4, sampling_params_5
    ])
    assert tokens1[0] in (3, 6)
    assert tokens1[1] in (1, 3)
    assert tokens1[2] == 3
    assert tokens1[3] == 3
    assert tokens1[4] in (1, 3)
    assert tokens1[3] == 3


"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_err_001():
    """
    Test Summary:
        ms离线场景SamplingParams的参数值异常
    Expected Result:
        报ValueError,并校验对应报错信息
    """
    with pytest.raises(ValueError) as err:
        SamplingParams(top_k=-5)
    assert "top_k must be 0 (disable), or at least 1, got -5." in str(
        err.value)
    with pytest.raises(ValueError) as err:
        SamplingParams(top_p=0)
    assert "top_p must be in (0, 1], got 0." in str(err.value)
    with pytest.raises(ValueError) as err:
        SamplingParams(temperature=-1)
    assert "temperature must be non-negative, got -1." in str(err.value)
    with pytest.raises(ValueError) as err:
        SamplingParams(repetition_penalty=-2.0)
    assert "repetition_penalty must be greater than zero, got -2.0." in str(
        err.value)
    SamplingParams(top_k=sys.maxsize)


"""
@pytest.mark.level3
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_offline_err_002():
    """
    Test Summary:
        离线场景LLM接口的参数值异常
    Expected Result:
        报ValueError/TypeError,并校验对应报错信息
    Model Info:
        Qwen2.5-7B-Instruct
    """
    with pytest.raises(TypeError) as err:
        LLM(model=1)
    assert "expected str, bytes or os.PathLike object, not int" in str(
        err.value)
    with pytest.raises(Exception) as err:
        LLM(model="/home/workspace/large_model_ckpt/qwen2_5/Qwen2.5-7B")
    assert "Repo id must be in the form 'repo_name' or " \
           "'namespace/repo_name'" in str(err.value) or \
           "Invalid repository ID or local directory " \
           "specified" in str(err.value)
    llm = LLM(model=QWEN_7B_MODEL)
    with pytest.raises(TypeError) as err:
        llm.generate(1, None)
    assert "object of type 'int' has no len()" in str(err.value)
    with pytest.raises(ValueError) as err:
        llm.generate("i am", sampling_params=1)
    assert "Either SamplingParams or PoolingParams must be " \
           "provided." in str(err.value) or \
           "V1 does not yet support Pooling models." in str(err.value)
