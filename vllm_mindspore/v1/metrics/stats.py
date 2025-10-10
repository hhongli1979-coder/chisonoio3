# SPDX-License-Identifier: Apache-2.0

# Functions are adapted from
# https://github.com/vllm-project/vllm/blob/v0.9.1/vllm/v1/metrics/stats.py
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

from vllm.v1.engine import EngineCoreOutput
from vllm.v1.metrics.stats import LoRAStats, RequestStateStats


# Refer to vllm/v1/metrics/stats.py
# This patch function can be removed in vLLM 0.11
def update_from_output(self, output: "EngineCoreOutput",
                       engine_core_timestamp: float, is_prefilling: bool,
                       prompt_len: int, req_stats: RequestStateStats,
                       lora_stats: Optional[LoRAStats]):
    num_new_generation_tokens = len(output.new_token_ids)

    self.num_generation_tokens += num_new_generation_tokens
    if is_prefilling:
        # When a new request be ignored or abort, new token=0,
        # 'assert num_new_generation_tokens > 0' is removed in 0.11
        self.num_prompt_tokens += prompt_len

        first_token_latency = self._time_since(req_stats.arrival_time)
        self.time_to_first_tokens_iter.append(first_token_latency)

    req_stats.num_generation_tokens += num_new_generation_tokens

    # Process request-level engine core events
    if output.events is not None:
        self.update_from_events(output.request_id, output.events,
                                is_prefilling, req_stats, lora_stats)

    # Process the batch-level "new tokens" engine core event
    if is_prefilling:
        req_stats.first_token_ts = engine_core_timestamp
    else:
        tpot = engine_core_timestamp - req_stats.last_token_ts
        self.time_per_output_tokens_iter.append(tpot)

    req_stats.last_token_ts = engine_core_timestamp
