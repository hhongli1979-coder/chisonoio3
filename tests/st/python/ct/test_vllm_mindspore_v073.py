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
from unittest.mock import patch
from tests.st.python.utils.common_utils import (teardown_function,
                                                setup_function, MODEL_PATH,
                                                start_vllm_server,
                                                get_key_counter_from_log,
                                                stop_vllm_server, save_output,
                                                send_and_get_request)

# def env
env_vars = {
    "VLLM_MS_MODEL_BACKEND": "Native",
    "LCCL_DETERMINISTIC": "1",
    "HCCL_DETERMINISTIC": "true",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ATB_LLM_LCOC_ENABLE": "0",
}

QWEN_7B_MODEL = MODEL_PATH["Qwen2.5-7B-Instruct"]
"""
@pytest.mark.level1
"""


@pytest.mark.level0
@pytest.mark.platform_arm_ascend910b_training
@pytest.mark.env_onecard
@patch.dict(os.environ, env_vars)
def test_vllm_model_alias_ms_server_001():
    """
    Test Summary:
        Natve模型运行vllm服务化场景，
        模型路径配置为/home/path,served-model-name
        配置 name1 name2 name2(name2有重复）...name8 ....(覆盖个数8个）
        发送请求使用模型名称name2
        发送请求使用模型名称name8
    Expected Result:
        运行成功，推理结果正常
    Model Info:
        Qwen2.5-7B-Instruct
    """
    log_name = "test_vllm_v073_ms_server_001.log"
    model = QWEN_7B_MODEL
    process = start_vllm_server(
        model,
        log_name,
        extra_params="--served-model-name qwen1 qwen2 qwen2 qwen3 qwen4 "
        "qwen5 qwen6 qwen7 qwen8")
    data = {
        "model": model,
        "prompt": "I am",
        "max_tokens": 100,
        "temperature": 0
    }
    response = send_and_get_request(data)
    data["model"] = "qwen2"
    response1 = send_and_get_request(data)
    data["model"] = "qwen8"
    response2 = send_and_get_request(data)
    stop_vllm_server(process)
    assert response.status_code == 404, response.text
    assert response1.status_code == 200, response1.text
    assert response2.status_code == 200, response2.text
    assert response1.json()["choices"][0]["text"] == \
           response2.json()["choices"][0]["text"]
    save_output([
        log_name,
        str(response.json()),
        str(response1.json()),
        str(response2.json())
    ])
    result = get_key_counter_from_log(log_name,
                                      "Run with native model backend")
    assert result >= 1
