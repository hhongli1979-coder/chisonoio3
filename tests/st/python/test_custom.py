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
import mindspore as ms
from vllm_mindspore import npu_ops
import numpy as np
from mindspore import Tensor

def testcase():
    ms.context.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    in_block_tables = Tensor(np.load("data/block_tables.npy").astype(np.int32))
    in_input_positions = Tensor(np.load("data/input_positions.npy").astype(np.int32))
    in_input_tokens = Tensor(np.load("data/input_tokens.npy").astype(np.int32))
    in_sampled_token_ids = Tensor(np.load("data/sampled_token_ids.npy").astype(np.int32))
    in_seq_lens_tensor = Tensor(np.load("data/seq_lens_tensor.npy").astype(np.int32))
    in_slot_mapping = Tensor(np.load("data/slot_mapping.npy").astype(np.int32))
    num_seqs = 256
    num_queries = 256
    block_size = 32
    # block_tables_stride = 4
    npu_ops.adv_step_flash(num_seqs=num_seqs,
                           num_queries=num_queries,
                           block_size=block_size,
                           input_tokens=in_input_tokens,
                           sampled_token_ids=in_sampled_token_ids,
                           input_positions=in_input_positions,
                           seq_lens=in_seq_lens_tensor,
                           slot_mapping=in_slot_mapping,
                           block_tables=in_block_tables)

    out_block_tables = np.load("data/o_block_tables.npy").astype(np.int32)
    out_input_positions = np.load("data/o_input_positions.npy").astype(np.int32)
    out_input_tokens = np.load("data/o_input_tokens.npy").astype(np.int32)
    out_sampled_token_ids = np.load("data/o_sampled_token_ids.npy").astype(np.int32)
    out_seq_lens_tensor = np.load("data/o_seq_lens_tensor.npy").astype(np.int32)
    out_slot_mapping = np.load("data/o_slot_mapping.npy").astype(np.int32)
    assert np.allclose(in_block_tables, out_block_tables, 1e-3, 1e-3)
    assert np.allclose(in_input_positions, out_input_positions, 1e-3, 1e-3)
    assert np.allclose(in_input_tokens, out_input_tokens, 1e-3, 1e-3)
    assert np.allclose(in_sampled_token_ids, out_sampled_token_ids, 1e-3, 1e-3)
    assert np.allclose(in_seq_lens_tensor, out_seq_lens_tensor, 1e-3, 1e-3)
    assert np.allclose(in_slot_mapping, out_slot_mapping, 1e-3, 1e-3)
    print("passed.")

def testcase2():
    ms.context.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend")
    in_block_tables = Tensor(np.load("data/block_tables.npy"))
    in_input_positions = Tensor(np.load("data/input_positions.npy"))
    in_input_tokens = Tensor(np.load("data/input_tokens.npy"))
    in_sampled_token_ids = Tensor(np.load("data/sampled_token_ids.npy"))
    in_seq_lens_tensor = Tensor(np.load("data/seq_lens_tensor.npy"))
    in_slot_mapping = Tensor(np.load("data/slot_mapping.npy"))
    num_seqs = 256
    num_queries = 256
    block_size = 32

    origin_dtype_dict = {}
    def convert_to_int32(name, tensor):
        print(f"{name} dtype: {tensor.dtype}, shape {tensor.shape}", flush=True)
        if tensor.dtype != ms.int32:
            origin_dtype_dict[name] = tensor.dtype
            tensor = tensor.to(ms.int32)
        return tensor
    def create_empty_int32(name, tensor):
        if tensor.dtype != ms.int32:
            origin_dtype_dict[name] = tensor.dtype
            tensor = ms.mint.empty(tensor.shape, dtype=ms.int32)
        return tensor
    def revert_dtype(name, tensor, assign_to=None):
        if name in origin_dtype_dict:
            tensor = tensor.to(origin_dtype_dict[name])
            if assign_to is not None:
                assign_to.assign_value(tensor)
        return tensor

    tmp_sampled_token_ids = convert_to_int32("sampled_token_ids", in_sampled_token_ids) # input
    tmp_block_tables = convert_to_int32("block_tables", in_block_tables) # input
    in_seq_lens_tensor = convert_to_int32("seq_lens_tensor", in_seq_lens_tensor) # input&output (inplace)
    in_slot_mapping = create_empty_int32("slot_mapping", in_slot_mapping) # output
    in_input_tokens = create_empty_int32("input_tokens", in_input_tokens) # output
    in_input_positions = create_empty_int32("input_positions", in_input_positions) # output

    npu_ops.adv_step_flash(num_seqs=num_seqs,
                            num_queries=num_queries,
                            block_size=block_size,
                            input_tokens=in_input_tokens,
                            sampled_token_ids=tmp_sampled_token_ids,
                            input_positions=in_input_positions,
                            seq_lens=in_seq_lens_tensor,
                            slot_mapping=in_slot_mapping,
                            block_tables=tmp_block_tables)

    in_seq_lens_tensor = revert_dtype("seq_lens_tensor", in_seq_lens_tensor)
    in_slot_mapping = revert_dtype("slot_mapping", in_slot_mapping)
    # need to update the model input tensor
    revert_dtype("input_tokens", in_input_tokens, assign_to=in_input_tokens)
    revert_dtype("input_positions", in_input_positions, assign_to=in_input_positions)

    out_block_tables = np.load("data/o_block_tables.npy")
    out_input_positions = np.load("data/o_input_positions.npy")
    out_input_tokens = np.load("data/o_input_tokens.npy")
    out_sampled_token_ids = np.load("data/o_sampled_token_ids.npy")
    out_seq_lens_tensor = np.load("data/o_seq_lens_tensor.npy")
    out_slot_mapping = np.load("data/o_slot_mapping.npy")
    assert np.allclose(in_block_tables, out_block_tables, 1e-3, 1e-3)
    assert np.allclose(in_input_positions, out_input_positions, 1e-3, 1e-3)
    assert np.allclose(in_input_tokens, out_input_tokens, 1e-3, 1e-3)
    assert np.allclose(in_sampled_token_ids, out_sampled_token_ids, 1e-3, 1e-3)
    assert np.allclose(in_seq_lens_tensor, out_seq_lens_tensor, 1e-3, 1e-3)
    assert np.allclose(in_slot_mapping, out_slot_mapping, 1e-3, 1e-3)
    print("passed.")


if __name__ == "__main__":
    testcase2()
