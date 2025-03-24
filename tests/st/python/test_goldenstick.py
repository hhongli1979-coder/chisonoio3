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
import set_env


class TestGoldenStick:
    """
    Test Demo for ST.
    """
    @pytest.mark.level0
    @pytest.mark.platform_arm_ascend910b_training
    @pytest.mark.env_single
    def test_aaa(self):
        """
        test case aaa
        """
        import os
        for k, v in os.environ.items():
            print(f"{k} = {v}")
        assert True == False
        from mindspore_gs.ptq import PTQConfig
        a = PTQConfig()
        assert a.group_size == 0
