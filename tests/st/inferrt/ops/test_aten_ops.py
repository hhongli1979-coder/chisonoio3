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

import pytest
import numpy as np
import torch
from mrt.torch import backend
from tests.mark_utils import arg_mark

@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_aten_ldexp():
    """
    Feature: Check aten ldexp op launch
    Description: Check aten ldexp op launch
    Expectation: The result is correct
    """
    def aten_ldexp(x, y):
        return torch.ops.aten.ldexp(x, y)

    ldexp_compiled = torch.compile(aten_ldexp, backend=backend)
    x = torch.randn([2, 16], dtype=torch.float32).npu()
    y = torch.randn([2, 16], dtype=torch.float32).npu()
    z = ldexp_compiled(x, y)
    expected = torch.ops.aten.ldexp(x, y)
    assert torch.allclose(z, expected)

@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_masked_fill():
    """
    Feature: Check aten masked_fill op launch
    Description: Check aten masked_fill op launch
    Expectation: The result is correct
    """
    def masked_fill(x, mask, value):
        return torch.ops.aten.masked_fill(x, mask, value)

    masked_fill_compiled = torch.compile(masked_fill, backend=backend)
    x = torch.randn([2, 16], dtype=torch.float32).npu()
    mask = torch.randint(0, 2, [2, 16], dtype=torch.bool).npu()
    value = 0.0
    z = masked_fill_compiled(x, mask, value)
    expected = torch.ops.aten.masked_fill(x, mask, value)
    assert torch.allclose(z, expected)

@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_copy():
    """
    Feature: Check aten copy op launch
    Description: Check aten copy op launch
    Expectation: The result is correct
    """
    def copy(dst, src):
        return torch.ops.aten.copy_(dst, src)

    copy_compiled = torch.compile(copy, backend=backend)
    src = torch.randn([2, 16], dtype=torch.float32).npu()
    dst_compiled = torch.zeros_like(src)
    copy_compiled(dst_compiled, src)
    dst_expected = torch.zeros_like(src)
    torch.ops.aten.copy_(dst_expected, src)
    assert torch.allclose(dst_compiled, dst_expected)

@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
def test_sum():
    """
    Feature: Check aten sum op launch
    Description: Check aten sum op launch
    Expectation: The result is correct
    """
    def sum(x, dim):
        return torch.ops.aten.sum(x, dim=dim)

    sum_compiled = torch.compile(sum, backend=backend)
    x = torch.randn([2, 16], dtype=torch.float32).npu()
    z = sum_compiled(x, dim=0)
    expected = torch.ops.aten.sum(x, dim=0)
    assert torch.allclose(z, expected)
