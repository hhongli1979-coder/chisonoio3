# Copyright 2025 Huawei Technologies Co., Ltd.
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
#
# Adapted from vllm-project/vllm/executor/mp_distributed_executor.py

import contextlib
import os
import time
from multiprocessing.process import BaseProcess
from typing import List

import psutil
from vllm.logger import init_logger

logger = init_logger(__name__)

TIMEOUT_S = 4
INTERVAL_S = 0.1


def _wait_for_terminate(proc_list: List[BaseProcess], timeout_s: int):
    try:
        start_time = time.time()
        while time.time() - start_time < timeout_s:
            if all(not proc.is_alive() for proc in proc_list):
                logger.debug(
                    "Wait total %f seconds to terminate workers processes.",
                    (time.time() - start_time))
                return True
            time.sleep(INTERVAL_S)

        return False
    except Exception:
        return all(not proc.is_alive() for proc in proc_list)


def mp_distributed_executor_shutdown(self):
    """
    Clean all processes when shutdown.

    In V0 the processes like:

        Main process (driver worker)
                     ├── driver worker resource tracker process
                     ├── driver worker forkserver
                     │   ├── driver worker sub-forkserver
                     │   ├── ...
                     │   └── driver worker fsub-forkserver
                     ├── mindspore distributed scheduler process
                     ├── Worker 1
                     │   ├── Worker 1 resource tracker process
                     │   └── Worker 1 forkserver 
                     │       ├── Worker 1 sub-forkserver
                     │       ├── ...
                     │       └── Worker 1 sub-forkserver
                     ├── ...
                     └── Worker N
                         └── ...

    To make sure all processes clean up:
    1. Call workers(not driver worker) to terminate.
    2. Terminate forksever processes and their sub-processes of driver worker.
    3. Terminate the distributed scheduler process
    """

    worker_monitor = getattr(self, "worker_monitor", None)
    if worker_monitor is None:
        return

    worker_monitor.close()

    # Wait enough time to make sure terminating all workers.
    worker_procs = [worker.process for worker in worker_monitor.workers]
    if not _wait_for_terminate(worker_procs, TIMEOUT_S):
        for proc in worker_procs:
            if not proc.is_alive():
                continue
            logger.debug(
                "Wait %d second, but the %d process is still alive, try to kill it!",
                TIMEOUT_S, proc.pid)
            proc.kill()

    try:
        cur_proc = psutil.Process(os.getpid())
    except psutil.NoSuchProcess:
        logger.debug("Cannot get current pid")
        return
    proc_children = cur_proc.children()

    # Get scheduler process and other non-worker child processes.
    scheduler_script_name = "scheduler_init"
    scheduler_procs = []
    other_procs = []
    for proc_child in proc_children:
        if not proc_child.is_running() or any(proc_child == worker_proc.pid
                                              for worker_proc in worker_procs):
            continue

        if any(scheduler_script_name in arg for arg in proc_child.cmdline()):
            scheduler_procs.append(proc_child)
            continue

        other_procs.append(proc_child)

    # Send terminate to all non-worker child processes first.
    for proc in other_procs:
        sub_procs = proc.children(recursive=True)
        with contextlib.suppress(ProcessLookupError):
            for sub_proc in sub_procs:
                sub_proc.terminate()
            proc.terminate()

    # Finally send terminate to scheduler process.
    if len(scheduler_procs) != 1:
        logger.debug(
            "The num of MindSpore distributed scheduler process wrong, got %d",
            len(scheduler_procs))

    for proc in scheduler_procs:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
