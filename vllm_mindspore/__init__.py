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
"""Main entry point for monkey patching vllm."""

# type: ignore
# isort:skip_file

import sys
import warnings
from .patch.common_patch import apply_patch_for_common
from .patch.v1_patch import apply_patch_for_v1
from .patch.v0_patch import apply_patch_for_v0


def enable_vllm_mindspore():
    if "vllm" in sys.modules:
        # Check models variable in sub process, cannot raise here.
        warnings.warn(
            "vllm import before vllm_mindspore, vllm_mindspore cannot worker right!"
        )

    # set env before import mindspore.
    from vllm_mindspore.scripts import env_setup
    env_setup()

    # update the log configuration ahead of other modifications.
    import vllm_mindspore.logger

    # enable common patch
    apply_patch_for_common()

    # enable V0 patch
    apply_patch_for_v0()

    # enable V1 patch
    apply_patch_for_v1()

    # check ready
    from .utils import check_ready
    check_ready()


# Please do not import MindSpore and vLLM before executor enable_vllm_mindspore. 
enable_vllm_mindspore()
