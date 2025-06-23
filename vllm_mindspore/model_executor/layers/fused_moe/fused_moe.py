from typing import Optional

from mindspore import Tensor, mint
from mindspore.ops.auto_generate import FusedAddTopKDiv
import mindspore as ms
from vllm.distributed.parallel_state import get_tp_group

def fused_topk(
    hidden_states: Tensor,
    gating_output: Tensor,
    topk: int,
    renormalize: bool,
    indices_type = None,
) -> tuple[Tensor, Tensor]:
    assert hidden_states.shape[0] == gating_output.shape[0], (
        "Number of tokens mismatch")
    score = mint.softmax(gating_output, dim=-1)
    topk_weights, topk_ids = mint.topk(
        score,
        k=topk,
        dim=-1
    )
    if renormalize:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    if indices_type is not None:
        topk_ids = topk_ids.to(indices_type)
    return topk_weights.to(ms.float32), topk_ids.to(ms.int32)
    

def grouped_topk(
    hidden_states: Tensor,
    gating_output: Tensor,
    topk: int,
    renormalize: bool,
    num_expert_group: int = 0,
    topk_group: int = 0,
    scoring_func: str = "softmax",
    e_score_correction_bias: Optional[Tensor] = None
) -> tuple[Tensor, Tensor]:
    fused_add_topk_div = FusedAddTopKDiv()
    assert hidden_states.shape[0] == gating_output.shape[0], (
        "Number of tokens mismatch")
    scoring_type = 0  # sigmoid
    topk_in_group = 2
    topk_weights, topk_ids = fused_add_topk_div(
                                gating_output,
                                e_score_correction_bias,
                                num_expert_group,
                                topk_group,
                                topk,
                                topk_in_group,
                                scoring_type,
                                renormalize)

    return topk_weights.to(ms.float32), topk_ids.to(ms.int32)


def fused_experts(hidden_states: Tensor,
                  w1: Tensor,
                  w2: Tensor,
                  topk_weights: Tensor,
                  topk_ids: Tensor,
                  inplace: bool = False,
                  activation: str = "silu",
                  apply_router_weight_on_input: bool = False,
                  use_fp8_w8a8: bool = False,
                  use_int8_w8a8: bool = False,
                  use_int8_w8a16: bool = False,
                  use_int4_w4a16: bool = False,
                  per_channel_quant: bool = False,
                  global_num_experts: int = -1,
                  expert_map: Optional[Tensor] = None,
                  w1_scale: Optional[Tensor] = None,
                  w2_scale: Optional[Tensor] = None,
                  w1_zp: Optional[Tensor] = None,
                  w2_zp: Optional[Tensor] = None,
                  a1_scale: Optional[Tensor] = None,
                  a2_scale: Optional[Tensor] = None,
                  block_shape: Optional[list[int]] = None,
                  allow_deep_gemm: bool = False) -> Tensor:
    use_ep = False
    if expert_map is not None:
        use_ep = True

    if use_ep:
        _run_ep_moe(hidden_states, w1, w2, topk_ids, topk_weights, activation)
    else:
        _run_tp_moe(hidden_states, w1, w2, topk_ids, topk_weights, activation)

def _run_activation(x, activation):
    if activation == "silu":
        return mint.silu(x)
    elif activation == "gelu":
        return mint.gelu(x)
    else:
        raise ValueError(f"Unsupported activation function: {activation}")


def _run_ep_moe(hidden_states,
                w1,
                w2,
                group_list,
                group_logits,
                activation):
    hidden_states = mint.group_matmul(hidden_states, w1, group_list)
    hidden_states = _run_activation(hidden_states, activation)
    hidden_states = mint.group_matmul(hidden_states, w2, group_list)
    hidden_states = mint.mul(hidden_states, group_logits)
    return hidden_states


def _run_tp_moe(hidden_states,
                w1,
                w2,
                group_list,
                group_logits,
                activation):
    hidden_states = mint.group_matmul(hidden_states, w1, group_list)
    hidden_states = _run_activation(hidden_states, activation)
    hidden_states = mint.group_matmul(hidden_states, w2, group_list)
    hidden_states = mint.all_reduce(hidden_states, get_tp_group())
    hidden_states = mint.mul(hidden_states, group_logits)
    return hidden_states
