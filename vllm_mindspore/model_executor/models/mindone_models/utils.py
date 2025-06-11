import inspect
from collections import OrderedDict

import mindspore as ms
from mindspore import mutable, nn
import numpy as np

from vllm_mindspore.v1.attention.backends.ms_attn import MsAttentionMetadata

def get_tensor_dynamic_input(tensors):
    if tensors is None:
        return None
    elif isinstance(tensors, ms.Tensor):
        return ms.Tensor(shape=[None for _ in range(tensors.ndim)],
                                dtype=tensors.dtype)
    elif isinstance(tensors, (list, tuple)):
        return mutable([get_tensor_dynamic_input(t) for t in tensors])
    elif isinstance(tensors, (int, float, bool)):
        return mutable(tensors)
    else:
        raise ValueError


def enable_dynamic_shape(cell: nn.Cell, *cell_inputs, **kwargs):

    assert isinstance(cell, nn.Cell)

    fn_parameters = OrderedDict([
        (k, v)
        for k, v in inspect.signature(cell.construct).parameters.items()
    ])
    dynamic_inputs = []

    assert len(cell_inputs) + len(kwargs) <= len(fn_parameters)

    for i, (k, v) in enumerate(fn_parameters.items()):
        if k in kwargs:
            dynamic_input = get_tensor_dynamic_input(kwargs[k])
            dynamic_inputs.append(dynamic_input)
            continue

        if i < len(cell_inputs):
            dynamic_input = get_tensor_dynamic_input(cell_inputs[i])
            dynamic_inputs.append(dynamic_input)
        else:
            assert not isinstance(v, inspect.Parameter.empty)
            dynamic_input = get_tensor_dynamic_input(cell_inputs[i])
            dynamic_inputs.append(dynamic_input)

    cell.set_inputs(*dynamic_inputs)

def dummy_attention_metadata(input_ids: ms.Tensor, positions: ms.Tensor, is_prefill: bool) -> MsAttentionMetadata:
    if input_ids is not None:
        input_len = input_ids.shape[0]
    else:
        input_len = positions.shape[1]
    
    max_seq_len = ms.Tensor(input_len, dtype=ms.int32)
    seq_lengths = ms.Tensor([input_len], dtype=ms.int32)
    q_seq_lens_np = np.array([input_len], dtype=np.int32)
    seq_lens_np = np.array([input_len], dtype=np.int32)

    block_tables = ms.Tensor([[0]], dtype=ms.int32)
    slot_mapping = [-1 for _ in range(input_len)]
    slot_mapping = ms.Tensor(slot_mapping, dtype=ms.int32)
    return MsAttentionMetadata(
        max_seq_len=max_seq_len,
        seq_lens=seq_lengths,
        seq_lens_np=seq_lens_np,
        block_tables=block_tables,
        slot_mapping=slot_mapping,
        q_seq_lens_np=q_seq_lens_np,
        context_lens=0,
        # To enforce prefill and decode are both complied in warmup process.
        # So set max_context_lens to 0 for prefill and 1 for decode.
        max_context_lens=0 if is_prefill else 1,
        query_start_loc = None
    )