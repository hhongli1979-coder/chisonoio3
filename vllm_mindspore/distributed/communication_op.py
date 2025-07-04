#!/usr/bin/env python3
# Copyright 2025 Huawei Technologies Co., Ltd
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
# ============================================================================

# 该文件实现底层通信接口， 要求动静统一， 最后才可以在网络中入图。
# 不要去照搬mindspeed的， 因为训练当中包含太多的特性， 推理只需要非常简单的通信，可以提升性能。

from typing import Any, Dict, Optional, Union

from mindspore import Tensor, nn, ops, mint
from mindspore.communication import get_rank, get_group_size, GlobalComm
from mindspore.communication.comm_func import (all_reduce, broadcast, all_gather_into_tensor,
                                               reduce_scatter_tensor, scatter_tensor)
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
    get_tp_group, get_world_group)


def tensor_model_parallel_all_reduce(input_: Tensor) -> Tensor:
    if get_tensor_model_parallel_world_size() == 1:
        return input_
    """All-reduce the input tensor across model parallel group."""
    output, _ = all_reduce(input_, group=get_tp_group())
    return output

def tensor_world_parallel_all_reduce(input_: Tensor) -> Tensor:
    world_size = get_group_size()
    if world_size == 1:
        return input_
    """All-reduce the input tensor across world parallel group."""
    output, _ = all_reduce(input_, group=get_world_group())
    return output

def tensor_model_parallel_all_gather(input_: Tensor, axis=-1) -> Tensor:
    if get_tensor_model_parallel_world_size() == 1:
        return input_
    """All-gather the input tensor across model parallel group."""
    input_ = input_ if axis == 0 else mint.transpose(input_, 0, -1)
    output = all_gather_into_tensor(input_, group=get_tp_group())
    output = input_ if axis == 0 else mint.transpose(output, 0, -1)
    return output

def tensor_world_parallel_all_gather(input_: Tensor, axis=-1) -> Tensor:
    if get_group_size() == 1:
        return input_
    """All-gather the input tensor across world parallel group."""
    input_ = input_ if axis == 0 else mint.transpose(input_, 0, -1)
    output = all_gather_into_tensor(input_, group=get_world_group())
    output = input_ if axis == 0 else mint.transpose(output, 0, -1)
    return output

def tensor_model_parallel_reduce_scatter(input_: Tensor) -> Tensor:
    if get_tensor_model_parallel_world_size() == 1:
        return input_
    """Reduce-scatter the input tensor across model parallel group."""
    output = reduce_scatter_tensor(input_, group=get_tp_group())
    return output

def tensor_world_parallel_reduce_scatter(input_: Tensor) -> Tensor:
    if get_tensor_model_parallel_world_size() == 1:
        return input_
    """Reduce-scatter the input tensor across world parallel group."""
    output = scatter_tensor(input_, group=get_world_group())
    return output

def tensor_model_parallel_scatter(input_: Tensor) -> Tensor:
    if get_tensor_model_parallel_world_size() == 1:
        return input_
    """Scatter the input tensor across model parallel group."""
    output = scatter_tensor(input_, group=get_tp_group())
    return output

def tensor_world_parallel_scatter(input_: Tensor) -> Tensor:
    if get_tensor_model_parallel_world_size() == 1:
        return input_
    """Scatter the input tensor across world parallel group."""
    output = scatter_tensor(input_, group=get_world_group())
    return output

def broadcast_tensor(tensor, src: int = 0):
    # broadcast tensor to the world group
    return broadcast(tensor, src, group=get_world_group())


def broadcast_tensor_dict(tensor_dict: Optional[Dict[Any, Union[Tensor,
                                                                Any]]] = None,
                          src: int = 0):
    ...
    # if not torch.distributed.is_initialized():
    #     return tensor_dict
    # return get_tp_group().broadcast_tensor_dict(tensor_dict, src)


# ToDo: Remove
class ReduceFromModelParallelRegion(nn.Cell):
    "All reduce the input from the model parallel region."

    def __init__(self):
        super().__init__()
        self.world_size = get_tensor_model_parallel_world_size()
        if self.world_size > 1:
            self.tp_group = get_tp_group().device_group._name
            self.all_reduce = ops.AllReduce(group=self.tp_group)

    def construct(self, input_):
        if self.world_size == 1:
            return input_
        output = self.all_reduce(input_)
        return output


class AllGatherFromModelParallelRegion(nn.Cell):
    """
    Gather the input from world parallel region and concatenate, simultaneously perform
    transpose operation on input.
    """

    def __init__(self):
        super().__init__()
        self.world_size = get_tensor_model_parallel_world_size()
        if self.world_size > 1:
            self.tp_group = get_tp_group().device_group._name
            self.all_gather_into_tensor = ops.AllGather(group=self.tp_group)

    def construct(self, input_, axis=-1):
        # Size and dimension.
        if self.world_size == 1:
            return input_
        input_ = input_ if axis == 0 else ops.swapaxes(input_, 0, -1)
        output = self.all_gather_into_tensor(input_)
        output = input_ if axis == 0 else ops.swapaxes(output, 0, -1)
        return output

class ReduceScatterToModelParallelRegion(nn.Cell):
    "Reduce scatter the input from the world parallel region."

    def __init__(self):
        super().__init__()
        self.world_size = get_tensor_model_parallel_world_size()
        if self.world_size > 1:
            self.tp_group = get_tp_group().device_group._name
            self.reduce_scatter_tensor = ops.ReduceScatter(group=self.world_group)

    def construct(self, input_):
        if self.world_size == 1:
            return input_
        output = self.reduce_scatter_tensor(input_)
        return output

class ScatterToModelParallelRegion(nn.Cell):
    "Split the input and keep only the corresponding chuck to the rank in world parallel region."

    def __init__(self, axis=-1):
        super().__init__()
        self.world_size = get_tensor_model_parallel_world_size()
        if self.world_size > 1:
            self.rank = get_rank()
            self.split = ops.Split(axis=axis, output_num=self.world_size)

    def construct(self, input_):
        if self.world_size == 1:
            return input_
        tensor_tuple = self.split(input_)
        output = tensor_tuple[self.rank]
        return output

class AttentionReduceScatter(nn.Cell):
    r"""
    This is an implementation of self-attention mechanism in DeepSeek-V3.

    Args:
        - **config** (Config): Model config of DeepSeek-V3.

    Inputs:
        - **x** (Tensor): Should be `[batch, seq_length, hidden_size]`. Float tensor.

    Outputs:
        - **output** (Tensor): The output of this layer after mapping. The shape is `[batch, seq_length, hidden_size]`.
    """

    def __init__(self, config):
        super(AttentionReduceScatter, self).__init__()
        self.config = config
        self.compute_dtype = config.compute_dtype
        self.hidden_size = config.hidden_size
        self.model_parallel = config.parallel_config.model_parallel
        self.moe_config = config.moe_config
        self.is_first_iteration = True
        self.reduce_scatter_to_tp_region = ReduceScatterToModelParallelRegion()
        self.scatter_to_tp_region = ScatterToModelParallelRegion(axis=0)
        self.reshape = ops.Reshape()

    def padding_with_idx(self, hidden_state, x, attn_padding_idx):
        hidden_state = ops.gather(hidden_state, attn_padding_idx, 0)
        x = ops.gather(x, attn_padding_idx, 0)
        return hidden_state, x

    def construct(self, hidden_state, x):
        hidden_state = self.reduce_scatter_to_tp_region(hidden_state)
        x = self.scatter_to_tp_region(x)
        return hidden_state, x

class AllGatherFromWorldParallelRegion(nn.Cell):
    "Gather the input from world parallel region and concatinate."

    def __init__(self):
        super().__init__()
        self.world_size = get_group_size()
        if self.world_size > 1:
            self.world_group = GlobalComm.WORLD_COMM_GROUP
            self.all_gather_into_tensor = ops.AllGather(group=self.world_group)

    def construct(self, input_, axis=-1):
        if self.world_size == 1:
            return input_
        input_ = input_ if axis == 0 else ops.swapaxes(input_, 0, -1)
        output = self.all_gather_into_tensor(input_)
        output = input_ if axis == 0 else ops.swapaxes(output, 0, -1)
        return output

class ReduceFromWorldParallelRegion(nn.Cell):
    "All reduce the input from the world parallel region."

    def __init__(self):
        super().__init__()
        self.world_size = get_group_size()
        if self.world_size > 1:
            self.world_group = GlobalComm.WORLD_COMM_GROUP
            self.all_reduce = ops.AllReduce(group=self.world_group)

    def construct(self, input_):
        if self.world_size == 1:
            return input_
        output = self.all_reduce(input_)
        return output

class ReduceScatterToWorldParallelRegion(nn.Cell):
    "Reduce scatter the input from the world parallel region."

    def __init__(self):
        super().__init__()
        self.world_size = get_group_size()
        if self.world_size > 1:
            self.world_group = GlobalComm.WORLD_COMM_GROUP
            self.reduce_scatter_tensor = ops.ReduceScatter(group=self.world_group)

    def construct(self, input_):
        if self.world_size == 1:
            return input_
        output = self.reduce_scatter_tensor(input_)
        return output

class ScatterToWorldParallelRegion(nn.Cell):
    "Split the input and keep only the corresponding chuck to the rank in world parallel region."

    def __init__(self, axis=-1):
        super().__init__()
        self.world_size = get_group_size()
        if self.world_size > 1:
            self.rank = get_rank()
            self.split = ops.Split(axis=axis, output_num=self.world_size)

    def construct(self, input_):
        if self.world_size == 1:
            return input_
        tensor_tuple = self.split(input_)
        output = tensor_tuple[self.rank]
        return output