import numpy as np
import torch
import os
from typing import Optional, Mapping, List
from vllm.sequence import SequenceGroup, Sequence
from vllm import SamplingParams
from vllm.lora.request import LoRARequest
from vllm.pooling_params import PoolingParams
from vllm.prompt_adapter.request import PromptAdapterRequest
from torch import _tensor
from mindspore.common._stub_tensor import StubTensor

import logging
logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s [%(filename)s:%(lineno)d] - %(message)s')

logger = logging.getLogger()
original_init = SequenceGroup.__init__

def stub_tensor_numel(self):
    from functools import reduce
    shape = self.shape
    return reduce((lambda x, y: x * y), shape) if shape else 1

def patched_init(
    self,
    request_id: str,
    seqs: List[Sequence],
    arrival_time: float,
    sampling_params: Optional[SamplingParams] = None,
    lora_request: Optional[LoRARequest] = None,
    pooling_params: Optional[PoolingParams] = None,
    pooled_data: Optional[torch.Tensor] = None,
    encoder_seq: Optional[Sequence] = None,
    trace_headers: Optional[Mapping[str, str]] = None,
    prompt_adapter_request: Optional[PromptAdapterRequest] = None,
    priority: int = 0,
    draft_size: int = 1,
) -> None:
    original_init(
        self, request_id, seqs, arrival_time, sampling_params,
        lora_request, pooling_params, pooled_data, encoder_seq,
        trace_headers, prompt_adapter_request, priority, draft_size
    )
    self.chunk_sizes = get_optimize_chunks(len(self.first_seq.prompt_token_ids))
    self.chunk_index = 0
    logger.info(f'Prompt length:{len(self.first_seq.prompt_token_ids)}')
    logger.info(f'Optimized chunk sizes:{self.chunk_sizes}')

def calculate_layer_time(params, q, pre_kv_len):
    k1, k2, k3, k4 = params
    len_kv = q + pre_kv_len
    return k1 + k2*q + k3*q*len_kv + k4*len_kv

def optimize_chunks(params, seq_len, chunk_num):
    avg_len = seq_len / chunk_num
    target_time = np.mean([
        calculate_layer_time(params, avg_len, i*avg_len)
        for i in range(chunk_num)
    ])
    chunks = []
    remaining = seq_len
    pre_kv = 0
    for _ in range(chunk_num - 1):
        try:
            q = solve_for_q(params, target_time, pre_kv)
            q = max(32, min(q, remaining))
            q = int(round(q / 32) * 32)
            chunks.append(q)
            remaining -= q
            pre_kv += q
        except:
            chunks.append(remaining)
            break
    chunks.append(remaining)
    for _ in range(5):
        times = [calculate_layer_time(params, q, sum(chunks[:i])) 
                for i, q in enumerate(chunks)]
        max_idx = np.argmax(times)
        min_idx = np.argmin(times)
        if max_idx == min_idx:
            break
        delta = 32 
        if chunks[max_idx] <= delta:
            break
        new_chunks = chunks.copy()
        new_chunks[max_idx] -= delta
        new_chunks[min_idx] += delta
        if sum(new_chunks) == seq_len and all(q > 0 for q in new_chunks):
            chunks = new_chunks
    return chunks

def solve_for_q( params, target_time, pre_kv_len):
    k1, k2, k3, k4 = params
    a = k3
    b = k2 + k3*pre_kv_len + k4
    c = k1 + k4*pre_kv_len - target_time
    discriminant = b**2 - 4*a*c
    if discriminant < 0:
        raise ValueError("No real solution")
    q = max((-b + np.sqrt(discriminant))/(2*a),
            (-b - np.sqrt(discriminant))/(2*a))
    return max(0, q)

def get_optimize_chunks(length):
    params = [ 3.18223033e+02, -3.59852154e-01, 1.15576435e-04, -2.09428155e-02]
    chunk_num = (length-1) // 2048 + 1
    return [length] if chunk_num == 1 else optimize_chunks(params, length, chunk_num)

def get_next_chunk_size(self) -> Optional[int]:
    chunk_size = self.chunk_sizes[self.chunk_index]
    self.chunk_index += 1
    return chunk_size

def apply_sequence_patch():
    _tensor.stub_tensor_numel=stub_tensor_numel
    setattr(StubTensor, 'numel', stub_tensor_numel)
    if 'ADAPTIVE_CHUNK' in os.environ and os.environ['ADAPTIVE_CHUNK'] == '1':
        SequenceGroup.__init__ = patched_init
        SequenceGroup.get_next_chunk_size = get_next_chunk_size

