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
"""
This Python file imports PD-disaggregation-related packages.
If patch or other dependencies are required, put under try/except blocks.
We generally do not error message since packages below might not always be necessary.
"""

# DLLM package is required
try:
    from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

    KVConnectorFactory.register_connector(
        "DLLMDsConnector",
        "dllm.dkvc.v1.dllm_ds_connector",
        "DLLMDsConnector")
    print("Registered DLLMDsConnector into KVConnectorFactory")
except Exception as e:
    pass