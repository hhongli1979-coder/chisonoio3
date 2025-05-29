#!/usr/bin/env python3
# encoding: utf-8
# Copyright 2025 Huawei Technologies Co., Ltd
# Copyright 2024 The vLLM team.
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
# ============================================================================
"""unit test mf qwen v1 pd disaggregation."""
import pytest
import os
import unittest
from multiprocessing import Event, Process, Value
from unittest.mock import patch, MagicMock, call
from . import set_env

env_manager = set_env.EnvVarManager()
# def env
env_vars = {
    "ASCEND_CUSTOM_PATH": os.path.expandvars("$ASCEND_HOME_PATH/../"),
    "MS_ENABLE_LCCL": "off",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "MS_ALLOC_CONF": "enable_vmm:True",
    "LCCL_DETERMINISTIC": "1",
    "HCCL_DETERMINISTIC": "true",
    "ATB_MATMUL_SHUFFLE_K_ENABLE": "0",
    "ATB_LLM_LCOC_ENABLE": "0",
    "MINDFORMERS_MODEL_CONFIG": "./config/predict_qwen2_5_7b_instruct.yaml",
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python",
    "vLLM_MODEL_BACKEND": "MindFormers",
    "vLLM_MODEL_MEMORY_USE_GB": "20",
    "ASCEND_TOTAL_MEMORY_GB": "29",
    "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "VLLM_USE_V1": "1",
    "VLLM_LOGGING_LEVEL": "DEBUG",
}
# set env
env_manager.setup_ai_environment(env_vars)
import vllm_mindspore
import torch
from vllm import LLM, SamplingParams
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.shared_storage_connector import (
    SharedStorageConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.engine.arg_utils import EngineArgs
from vllm.usage.usage_lib import UsageContext


class TestMfQwen_pd_v1_ut(unittest.TestCase):
    """
    Unit Test the send / recv trigger in V1 PD disaggregation with MF Qwen.
    In this unit test, we care about the number of times that self.connector.save_to_layer and self.connector.wait_for_layer_load are triggered.

    Now in V1, PD disaggreagation is done with KV transfer between prefill and decode node with a connector.
    The actual send and recv actions are triggered and done in self.connector.save_to_layer and self.connector.wait_for_layer_load respectively.
    The LLM output here is not important since it relies on the accuracy of the connector transfer more; which is from other dependencies.

    We only want to ensure that save_to_layer and wait_for_layer_load are called，
    and with correct number of times during the entire inferencing process.
    """

    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        self.model = "/home/workspace/mindspore_dataset/weight/Qwen2.5-7B-Instruct"

        # Initialize shared counters once for the whole test instance
        # Below Value creates a shared integer that properly shared and can be accessed across processes with thread-safe updates

        # We interested in number of times that self.connector.save_to_layer is called in prefill node
        self.shared_save_count = Value("i", 0)

        # We interested in number of times that self.connector.wait_for_layer_load is called in decode node
        self.shared_wait_count = Value("i", 0)

    def setUp(self):
        """
        patching before testing.
        """

        print("setUP", flush=True)

        ##  Create a mock connector with specific method handling
        # dummy config; mock connector does nothing with the config here.
        dummy_vllm_config = EngineArgs(model=self.model).create_engine_config(usage_context=UsageContext.LLM_CLASS)
        dummy_kv_transfer_config = KVTransferConfig.from_cli(
            '{"kv_connector": "dummy", "kv_role": "kv_consumer", "kv_rank": 0, "kv_parallel_size": 2, "kv_connector_extra_config": {}}'
        )
        dummy_vllm_config.kv_transfer_config = dummy_kv_transfer_config
        dummy_role = KVConnectorRole.WORKER

        print(f"dummy_vllm_config: {dummy_vllm_config}", flush=True)

        self.mock_connector = self.MockConnector(
            dummy_vllm_config,
            dummy_role,
            self.shared_save_count,
            self.shared_wait_count,
        )

        # Setup patching to make MockConnector replaces the dllm connector
        self.factory_patch = patch(
            "vllm.vllm.distributed.kv_transfer.kv_connector.factory.KVConnectorFactory.create_connector_v1",
            return_value=self.mock_connector,
        )
        self.group_patch = patch(
            "vllm.distributed.kv_transfer.get_kv_transfer_group",
            return_value=self.mock_connector,
        )

        # Setup patching to bypass connector related checking to always return True
        def true_wrapper(func_name):
            """Always returns True after logging calls"""

            def wrapper(*args, **kwargs):
                print(f"Patched {func_name} called", flush=True)
                return True

            return wrapper

        self.has_group_patch = patch(
            "vllm.distributed.kv_transfer.has_kv_transfer_group",
            side_effect=true_wrapper("has_kv_transfer_group"),
        )
        self.has_group_patch2 = patch(
            "vllm.distributed.kv_transfer.kv_transfer_state.has_kv_transfer_group",
            side_effect=true_wrapper(".kv_transfer_state.has_kv_transfer_group"),
        )
        self.v1_check_patch = patch(
            "vllm.distributed.kv_transfer.is_v1_kv_transfer_group",
            side_effect=true_wrapper("is_v1_kv_transfer_group"),
        )
        self.v1_check_patch2 = patch(
            "vllm.distributed.kv_transfer.kv_transfer_state.is_v1_kv_transfer_group",
            side_effect=true_wrapper(".kv_transfer_state.is_v1_kv_transfer_group"),
        )
        # note that under current setting, relevant checking always return True too without above patching.
        # the above patch to return True might not work well inside LLM workers during inferencing;
        # above is an attempt to keep everything related returns true even in unexpected bahaviour;
        # if the MockConnector is somehow not a KVConnectorBase_V1 instance,
        # is_v1_kv_transfer_group MUST return False if the patch does not work
        # and the self.connector methods we interested will not be triggered.
        # We may delete above patching in the future.

        # Start all patches
        self.factory_patch.start()
        self.group_patch.start()
        self.has_group_patch.start()
        self.has_group_patch2.start()
        self.v1_check_patch.start()
        self.v1_check_patch2.start()

    def run_pd(
        self,
        kv_role: str,
        prefill_done: Event,
        decode_done: Event,
        shared_save_count: Value,
        shared_wait_count: Value,
    ):
        """
        run a full process of prefill / decode node based on the kv_role given
        """

        # read begining values
        with shared_save_count.get_lock():
            ori_save = shared_save_count.value
        with shared_wait_count.get_lock():
            ori_wait = shared_wait_count.value

        print(f"Initial counts in {kv_role} - save_kv_layer: {ori_save}, wait_for_layer_load: {ori_wait}", flush=True)
        assert (
            ori_save == ori_wait == 0
        ), "shared_save_count and shared_wait_count should both be 0 at the beginning"

        # Sample prompts.
        prompts = [
            "I love Beijing, because",
        ]

        # Different params to create an LLM instance of prefill (kv_producer) or decode (kv_consumer)
        if kv_role == "kv_producer":
            print("kv_producer init", flush=True)
            ktc = KVTransferConfig.from_cli(
                '{"kv_connector": "MockConnector", "kv_role": "'
                + kv_role
                + '", "kv_rank": 0, "kv_parallel_size": 2, "kv_connector_extra_config": {"device_ids": [0, 1]}}'
            )
            sampling_params = SamplingParams(
                temperature=0.0, max_tokens=1, top_k=1
            )  # max_tokens=1 as a prefill-only request
        elif kv_role == "kv_consumer":
            print("kv_consumer init", flush=True)
            ktc = KVTransferConfig.from_cli(
                '{"kv_connector": "MockConnector", "kv_role": "'
                + kv_role
                + '", "kv_rank": 1, "kv_parallel_size": 2, "kv_connector_extra_config": {"device_ids": [2, 3]}}'
            )
            sampling_params = SamplingParams(temperature=0.0, max_tokens=10, top_k=1)
        else:
            assert (
                False
            ), f"Invalid kv_role value: {kv_role}. Must be 'kv_producer' or 'kv_consumer'"

        # Create an LLM.
        llm = LLM(model=self.model, gpu_memory_utilization=0.9, tensor_parallel_size=2, kv_transfer_config=ktc)
        print(f"Finish creating an LLM of {kv_role}.", flush=True)

        # Prefill generate
        if kv_role == "kv_producer":
            print("Start generate in prefill node.", flush=True)
            outputs = llm.generate(prompts, sampling_params)
            print("Prefill generate finished.", flush=True)

            # Display output (expect to have only 1 token)
            for output in outputs:
                prompt = output.prompt
                generated_text = output.outputs[0].text
                print(f"Prompt: {prompt!r}, Generated text: {generated_text!r}", flush=True)

            # At end of prefill process, print final count values
            with shared_save_count.get_lock():
                prefill_save = shared_save_count.value
            with shared_wait_count.get_lock():
                prefill_wait = shared_wait_count.value

            print(f"Prefill node final counts - save_kv_layer: {prefill_save}, wait_for_layer_load: {prefill_wait}", flush=True)

            prefill_done.set()

            # To keep the prefill node running in case the decode node is not done;
            # otherwise, the script might exit prematurely, causing unexpected behaviour.
            decode_done.wait()
            print("Decode done; Prefill node should terminate now.", flush=True)

        # Decode generate
        elif kv_role == "kv_consumer":
            # Wait for the producer (prefill) to start the pipe
            print("Waiting for prefill node to finish...", flush=True)
            prefill_done.wait()
            print("Prefill done.", flush=True)

            # Get count values right after prefill done
            with shared_save_count.get_lock():
                prefill_save = shared_save_count.value
            with shared_wait_count.get_lock():
                prefill_wait = shared_wait_count.value
            print(f"Read prefill counts in decode process - save_kv_layer: {prefill_save}, wait_for_layer_load: {prefill_wait}", flush=True)

            # Start decode
            print("Start generate in decode node.", flush=True)
            outputs = llm.generate(prompts, sampling_params)
            for output in outputs:
                prompt = output.prompt
                generated_text = output.outputs[0].text
                print(f"Prompt: {prompt!r}, Generated text (decode): {generated_text!r}", flush=True)

            # At end of decode process, read final values
            with shared_save_count.get_lock():
                decode_save = shared_save_count.value
            with shared_wait_count.get_lock():
                decode_wait = shared_wait_count.value

            print(f"Decode node final counts - save_kv_layer: {decode_save}, wait_for_layer_load: {decode_wait}", flush=True)

            # prefill_save and decode_wait are our interested values for this test
            with shared_save_count.get_lock():
                shared_save_count.value = prefill_save
            with shared_wait_count.get_lock():
                shared_wait_count.value = decode_wait

            print(f"Reset shared final counts to - save_kv_layer: {prefill_save}, wait_for_layer_load: {decode_wait}", flush=True)

            decode_done.set()

    @pytest.mark.level0
    @pytest.mark.platform_arm_ascend910b_training
    @pytest.mark.env_single
    def test_mf_qwen_7b_pd_v1_ut(self):
        """
        main process of the unit test
        """
        prefill_done = Event()
        decode_done = Event()

        prefill_process = Process(
            target=self.run_pd,
            args=(
                "kv_producer",
                prefill_done,
                decode_done,
                self.shared_save_count,
                self.shared_wait_count,
            ),
        )

        decode_process = Process(
            target=self.run_pd,
            args=(
                "kv_consumer",
                prefill_done,
                decode_done,
                self.shared_save_count,
                self.shared_wait_count,
            ),
        )

        # Start prefill node
        prefill_process.start()

        # Start decode node
        decode_process.start()

        # Terminate the nodes when decode is finished
        decode_process.join()
        print("Decode process finished.")

        prefill_process.terminate()
        print("Prefill process terminated.")

        decode_process.terminate()
        print("Decode process terminated.")

        # Check if the counts match
        with self.shared_save_count.get_lock():
            prefill_save = self.shared_save_count.value
        with self.shared_wait_count.get_lock():
            decode_wait = self.shared_wait_count.value
        print(f"Final value counts for testing - save_kv_layer: {prefill_save}, wait_for_layer_load: {decode_wait}")

        assert prefill_save == 28
        # 28 * 1 (number of layers of qwen2.5 7b model * time of sending kv (save 1 time for 1 token))
        print(f"Success: save_kv_layer count == {prefill_save}; test passed.")
        assert decode_wait == 252
        # 28 * 9 (number of layers of qwen2.5 7b model * time of receiving kv (wait 9 times for remaining 9 tokens))
        print(f"Success: wait_for_layer_load count == {decode_wait}; test passed.")

        # unset env
        env_manager.unset_all()

    def tearDown(self):
        # Stop all patches
        self.factory_patch.stop()
        self.group_patch.stop()
        self.has_group_patch.stop()
        self.has_group_patch2.stop()
        self.v1_check_patch.stop()
        self.v1_check_patch2.stop()

    class MockConnector(SharedStorageConnector):
        """
        This is a mock connector to replace actual connector (eg dllm connector)
        As we need other dependencies for thoes connectors to actually transfer kv.
        SharedStorageConnector is a sample connector in vllm repo that can help testing pd disaggregation.
        However since its send function (save_kv_layer) does not suit vllm-mindspore,
        Also we want to count the number of times of send / recv,
        So we use this MockConnector, inherited SharedStorageConnector such that it is a KVConnectorBase_V1 instance
        While we can do modification on certain functions and do counting.
        """

        def __init__(
            self,
            vllm_config: "VllmConfig",
            role: KVConnectorRole,
            shared_save_count: Value,
            shared_wait_count: Value,
        ):
            # Track calls to these methods
            print("MockConnector init as subclass of SharedStorageConnector.", flush=True)
            super().__init__(vllm_config=vllm_config, role=role)
            self.save_kv_layer_count = 0
            self.wait_for_layer_load_count = 0
            self.shared_save_count = shared_save_count
            self.shared_wait_count = shared_wait_count

        def save_kv_layer(
            self,
            layer_name: str,
            kv_layer: torch.Tensor,
            attn_metadata: "AttentionMetadata",
            **kwargs,
        ) -> None:
            self.save_kv_layer_count += 1

            # update the shared variable
            with self.shared_save_count.get_lock():
                # if condition to avoid accidental re-count
                if self.shared_save_count.value < self.save_kv_layer_count:
                    self.shared_save_count.value = self.save_kv_layer_count
            print(f"self.save_kv_layer_count: {self.save_kv_layer_count}.", flush=True)
            print(f"shared_save_count: {self.shared_save_count.value}.", flush=True)

        def wait_for_layer_load(self, layer_name: str) -> None:
            self.wait_for_layer_load_count += 1
            # update the shared variable
            with self.shared_wait_count.get_lock():
                # if condition to avoid accidental re-count
                if self.shared_wait_count.value < self.wait_for_layer_load_count:
                    self.shared_wait_count.value = self.wait_for_layer_load_count
            print(f"self.wait_for_layer_load_count: {self.wait_for_layer_load_count}.", flush=True)
            print(f"self.shared_wait_count: {self.shared_wait_count.value}.", flush=True)

        def get_num_new_matched_tokens(
            self,
            request: "Request",
            num_computed_tokens: int,
        ) -> int:
            num_new_matched_tokens = super().get_num_new_matched_tokens(request, num_computed_tokens)
            print(f"num_new_matched_tokens: {num_new_matched_tokens}", flush=True)
            return num_new_matched_tokens
