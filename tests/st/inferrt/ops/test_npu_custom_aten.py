# Copyright 2025 Huawei Technologies Co., Ltd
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

import os
import torch
from mrt.torch import backend
from mrt.ops import load_aten_op
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_ascend_custom_aten_ldexp():
    """
    Feature: Test npu custom aten ldexp
    Description: Test npu aten ldexp with float32 inputs
    Expectation: The result is correct
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    code_file = os.path.join(script_dir, "aten_custom_ldexp.cc")
    op_name = "ldexp"
    func_name = "aten_ldexp"
    load_aten_op(code_file, op_name, func_name, backend="Ascend")

    def aten_ldexp_op(x, y):
        return torch.ops.mrt.ldexp(x, y)

    compiled_net = torch.compile(aten_ldexp_op, backend=backend)
    x = torch.randn(2, 3).npu()
    y = torch.randn(2, 3).npu()
    out = compiled_net(x, y)
    expected = torch.ldexp(x, y)
    assert torch.allclose(out, expected)
