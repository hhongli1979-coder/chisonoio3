import pytest
import numpy as np
import torch

from tests.mark_utils import arg_mark
from tests.ops_utils import AssertRtolEqual
from mrt.torch import backend


def op_func(input_tensor, dtype):
    return input_tensor.to(dtype)

def long_op_func(input_tensor):
    return input_tensor.long()

def get_op_func_compiled():
    def custom_op_func(input_tensor, dtype):
        return input_tensor.to(dtype)
    return torch.compile(custom_op_func, backend=backend)

def get_long_op_func_compiled():
    def custom_op_func(input_tensor):
        return input_tensor.long()
    return torch.compile(custom_op_func, backend=backend)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("pipeline", (True, False))
@pytest.mark.paramerize("dtype", [torch.int32, torch.bfloat16, torch.float16])
@pytest.mark.paramerize("shape", [[10, 20, 30], [2, 8, 16]])
def test_tensor_to_method(pipeline, monkeypatch, dtype, shape):
    """
    Feature: Test torch.to()
    Description: Test torch.to() with fp32 inputs
    Expectation: The result is correct
    """
    if pipeline:
        monkeypatch.setenv("MRT_ENABLE_PIPELINE", "on")
    
    data = torch.rand(shape, dtype=torch.float32)
    data_npu =  data.npu()

    cpu_output0 = op_func(data, dtype)
    op_func_compiled = get_op_func_compiled()
    npu_output = op_func_compiled(data_npu, dtype)
    npu_output0 = npu_output.detach().cpu()
    AssertRtolEqual(cpu_output0, npu_output0)


@arg_mark(plat_marks=["platform_ascend"], level_mark="level0", card_mark="onecard", essential_mark="essential")
@pytest.mark.parametrize("pipeline", (True, False))
@pytest.mark.paramerize("dtype", [torch.int32, torch.int16, torch.int8, torch.bfloat16, torch.float16])
@pytest.mark.paramerize("shape", [[10, 20, 30], [2, 8, 16]])
def test_tensor_long_method(pipeline, monkeypatch, dtype, shape):
    """
    Feature: Test torch.long()
    Description: Test torch.long() with fp32 inputs
    Expectation: The result is correct
    """
    if pipeline:
        monkeypatch.setenv("MRT_ENABLE_PIPELINE", "on")
    
    data = torch.rand(shape, dtype=dtype)
    data_npu =  data.npu()

    cpu_output0 = long_op_func(data)
    op_func_compiled = get_long_op_func_compiled()
    npu_output = op_func_compiled(data_npu)
    npu_output0 = npu_output.detach().cpu()
    AssertRtolEqual(cpu_output0, npu_output0)
