import pytest
import numpy as np
import torch

from tests.mark_utils import arg_mark
from tests.ops_utils import AssertRtolEqual
from mrt.torch import backend


def op_func(self_tensor, mask, value):
     return self_tensor.masked_fill_(mask, value)

def get_op_func_compiled():
    def custom_op_func(self_tensor, mask, value):
        return self_tensor(mask, value)
    return torch.compile(custom_op_func, backend=backend)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("pipeline", (True, False))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("shape", [[10, 20], [5, 6, 8]])
def test_rms_norm(pipeline, monkeypatch, dtype, shape):
    """
    Feature: Test aclnn rms_norm
    Description: Test aclnn rms_norm with fp32 inputs
    Expectation: The result is correct
    """
    if pipeline:
        monkeypatch.setenv("MRT_ENABLE_PIPELINE", "on")
    self_tensor = torch.rand(shape, dtype=dtype)
    mask = torch.randint(shape, dtype=torch.bool)
    value = np.random.random()

    self_tensor_npu =  self_tensor.npu()
    mask_npu = mask.npu()

    cpu_output0 = op_func(self_tensor, mask, value)
    op_func_compiled = get_op_func_compiled()
    npu_output = op_func_compiled(self_tensor_npu, mask_npu, value)
    npu_output0 = self_tensor_npu.detach().cpu()
    AssertRtolEqual(cpu_output0, npu_output0)

