# Copyright 2024 The vLLM team.
# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://wwww.apache.org/licenses/LICENSE-2.0
#
# Unless required by application law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""test demo for st."""
import pytest
import os
# import git
import shutil


class TestGoldenStick:
    """
    Test demo for GoldenStick
    """

    def setup_class(self):
        current_dir = os.path.abspath(__file__ + "/..")
        repo_url = "https://gitee.com/mindspore/mindformers.git"
        branch = "dev"
        repo_dir = os.path.join(current_dir, "mindformers")
        # git.Repo.clone_from(repo_url, repo_dir, branch=branch)
        os.environ["PYTHONPATH"] = repo_dir + ":" + os.environ["PYTHONPATH"]

    @pytest.mark.level0
    @pytest.mark.platform_arm_ascend910b_training
    @pytest.mark.env_single
    def test_gs(self):
        """test gs"""
        raise ValueError(f"PYTHONPATH: {os.environ['PYTHONPATH']}")
        from mindspore_gs.ptq import PTQConfig
        a = PTQConfig()
        assert a.group_size == 0

    def teardown_class(self):
        current_dir = os.path.abspath(__file__ + "/..")
        repo_dir = os.path.join(current_dir, "mindformers")
        shutil.rmtree(repo_dir)
