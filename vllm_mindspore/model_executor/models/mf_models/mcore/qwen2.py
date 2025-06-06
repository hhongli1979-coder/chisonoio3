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

from typing import Iterable, Tuple

from mindformers.models.qwen2.configuration_qwen2 import Qwen2Config
from mindformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM as ParallelQwenForCausalLM_MF
from mindspore import Tensor
from mindspore.nn.utils import no_init_parameters
from vllm import envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.logger import init_logger

from vllm_mindspore.model_executor.layers.sampler import get_sampler
from vllm_mindspore.model_executor.models.mf_models.mcore.config import gen_model_config
from vllm_mindspore.model_executor.models.mf_models.mf_model_base import MfModelBase
from vllm_mindspore.model_executor.models.model_base import Fake_Attention, Fake_Attention_V1


logger = init_logger(__name__)


class Qwen2ForCausalLM(MfModelBase):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super(Qwen2ForCausalLM, self).__init__(vllm_config=vllm_config, prefix=prefix)
        self.mf_kvcaches_init = False

        self.sampler = get_sampler()
        self.set_modules({"model": self.network})

        if envs.VLLM_USE_V1:
            self.kv_caches = [Fake_Attention_V1() for i in range(self.mf_model_config.num_hidden_layers)]
        else:
            self.kv_caches = [Fake_Attention() for i in range(self.mf_model_config.num_hidden_layers)]
        compilation_config = get_current_vllm_config().compilation_config

        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        for i in range(self.mf_model_config.num_hidden_layers):
            compilation_config.static_forward_context[str(i)] = self.kv_caches[i]

        self.set_flags = False

    def _generate_model_config(self):
        self.mf_model_config = gen_model_config(self.mf_config, Qwen2Config)
        logger.debug("=====mf_model_config====\n", self.mf_model_config)

    def _create_network(self):
        # Initial network
        with no_init_parameters():  # Delay initialization
            network = ParallelQwenForCausalLM_MF(self.mf_model_config)
        return network, network.model.output_layer

    def load_weights(self, weights: Iterable[Tuple[str, Tensor]]):
        self.network.load_weights(self.mf_config)
        self.network.set_dynamic_inputs()
        return None
