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

import multiprocessing
import queue
import threading
from typing import Union

from vllm.config import VllmConfig
from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequestType
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.abstract import Executor

from vllm_mindspore.config import stateless_destroy_socket_process_group


def shutdown(self):
    super(self.__class__, self).shutdown()
    if dp_group := getattr(self, "dp_group", None):
        # vllm-mindspore: Close vllm-mindspore's socket dp group.
        stateless_destroy_socket_process_group(dp_group)


def init_engine_core(
    self,
    vllm_config: VllmConfig,
    on_head_node: bool,
    handshake_address: str,
    executor_class: type[Executor],
    log_stats: bool,
    engine_index: int = 0,
):
    # vLLM-MindSpore Plugin: When communicating between processes, it is
    # necessary to use a inter-process safe queue.
    self.input_queue = multiprocessing.Queue()
    self.output_queue = queue.Queue[Union[tuple[int, EngineCoreOutputs],
                                          bytes]]()
    executor_fail_callback = lambda: self.input_queue.put_nowait(
        (EngineCoreRequestType.EXECUTOR_FAILED, b''))

    self.engine_index = engine_index
    identity = self.engine_index.to_bytes(length=2, byteorder="little")
    self.engines_running = False

    with self._perform_handshake(handshake_address, identity, on_head_node,
                                 vllm_config) as addresses:
        self.client_count = len(addresses.outputs)

        # Set up data parallel environment.
        self.has_coordinator = addresses.coordinator_output is not None
        self._init_data_parallel(vllm_config)

        super(EngineCoreProc, self).__init__(vllm_config, executor_class,
                                             log_stats, executor_fail_callback)

    self.step_fn = (self.step if self.batch_queue is None else
                    self.step_with_batch_queue)

    # vLLM-MindSpore Plugin: Call process_input_sockets through thread may
    # become too slow when main process is under high load. Change it to a new
    # sub-process to speed up message processing.
    multiprocessing.Process(target=self.process_input_sockets,
                            args=(addresses.inputs,
                                  addresses.coordinator_input, identity),
                            daemon=True).start()

    # Background Threads and Queues for IO. These enable us to
    # overlap ZMQ socket IO with GPU since they release the GIL,
    # and to overlap some serialization/deserialization with the
    # model forward pass.
    # Threads handle Socket <-> Queues and core_busy_loop uses Queue.
    self.output_thread = threading.Thread(target=self.process_output_sockets,
                                          args=(addresses.outputs,
                                                addresses.coordinator_output,
                                                self.engine_index),
                                          daemon=True)
    self.output_thread.start()
