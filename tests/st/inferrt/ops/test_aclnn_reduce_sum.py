import pytest
import numpy as np
import torch

from tests.mark_utils import arg_mark
from tests.ops_utils import AssertRtolEqual
from mrt.torch import backend


def op_func(self_tensor):
    return self_tensor.sum()


def get_op_func_compiled():
    def custom_op_func(self_tensor):
        return self_tensor.sum()
    return torch.compile(custom_op_func, backend=backend)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("pipeline", (True, False))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [[10, 20], [30, 50, 60]])
def test_reduce_sum(pipeline, monkeypatch, dtype, shape):
    """
    Feature: Test aclnn reduce_sum
    Description: Test aclnn reduce_sum with fp16/bf16 inputs
    Expectation: The result is correct
    """
    if pipeline:
        monkeypatch.setenv("MRT_ENABLE_PIPELINE", "on")
    self_tensor = torch.rand(shape, dtype=dtype)
    self_tensor_npu = self_tensor.npu()

    cpu_output0 = op_func(self_tensor)
    op_func_compiled = get_op_func_compiled()
    npu_output = op_func_compiled(self_tensor_npu)
    npu_output0 = npu_output.detach().npu()
    AssertRtolEqual(cpu_output0, npu_output0)
