# SPDX-License-Identifier: Apache-2.0

# Functions are adapted from
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/v1/engine/core.py
#
# Copyright 2025 Huawei Technologies Co., Ltd.
# Copyright 2025 The vLLM team.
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

from typing import Optional

from vllm.lora.request import LoRARequest
from vllm.sampling_params import SamplingParams


def v1_process_validate_sampling_params(
    self,
    params: SamplingParams,
    lora_request: Optional[LoRARequest],
) -> None:

    model_config = self.vllm_config.model_config
    vocab_size = model_config.get_vocab_size()
    if params.top_k > vocab_size:
        raise ValueError(
            f"top_k cannot be greater than vocabulary size({vocab_size}), "
            f"but got {params.top_k}.")
    scheduler_config = self.vllm_config.scheduler_config
    max_num_seqs = scheduler_config.max_num_seqs
    if params.n > max_num_seqs:
        raise ValueError(f"SchedulerConfig.n cannot be greater than "
                         f"max_num_seqs({max_num_seqs}), but got {params.n}.")

    self._validate_structured_output(params)
    self._validate_logit_bias(params)

    if params.allowed_token_ids is None:
        return
    if not params.allowed_token_ids:
        raise ValueError("allowed_token_ids is not None and empty!")
    tokenizer = self.tokenizer.get_lora_tokenizer(lora_request)
    vocab_size = len(tokenizer)
    if not all(0 <= tid < vocab_size for tid in params.allowed_token_ids):
        raise ValueError("allowed_token_ids contains out-of-vocab token id!")
