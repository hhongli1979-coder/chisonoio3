from typing import Optional

from mindspore import Tensor, mint, ops
from mindspore.ops.auto_generate import FusedAddTopKDiv
import mindspore as ms
from vllm.distributed.parallel_state import get_ep_group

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


def _ep_dispatch(x, topk_ids):
    return mint.distributed.all_to_all(x, topk_ids)

def _ep_combine(x, topk_ids):
    return mint.distributed.all_to_all(x, topk_ids)

def fused_experts(hidden_states: Tensor,
                  w1: Tensor,
                  w2: Tensor,
                  topk_weights: Tensor,
                  topk_ids: Tensor,
                  activation: str = "silu",
                  global_num_experts: int = -1,
                  apply_router_weight_on_input: bool = False,
                  expert_map: Optional[Tensor] = None) -> Tensor:

    use_ep = False
    if expert_map is not None:
        use_ep = True

    if use_ep:
        hidden_states = _ep_dispatch(hidden_states, topk_ids)
        hidden_states = _run_ep_moe(hidden_states, w1, w2, topk_ids, topk_weights, activation)
        hidden_states = _ep_combine(hidden_states, topk_ids)
        if apply_router_weight_on_input:
            hidden_states = mint.mul(hidden_states, topk_weights)
        hidden_states = hidden_states.sum(-1)
    else:
        hidden_states =_run_tp_moe(hidden_states, w1, w2, topk_ids, topk_weights, activation)
        if apply_router_weight_on_input:
            hidden_states = mint.mul(hidden_states, topk_weights)

    return hidden_states

def _run_activation(x, activation):
    if activation == "silu":
        return mint.silu(x)
    elif activation == "gelu":
        return mint.gelu(x)
    else:
        raise ValueError(f"Unsupported activation function: {activation}")


group_matmul_ops = ops.auto_generate.GroupedMatmulV4()

def _run_group_matmul(hidden_states, weight, group_list):
    return group_matmul_ops([hidden_states], [weight], group_list,
                            None, None, None, None, None, None,
                            group_list, split_item=3, group_type=0, group_list_type=1)

def _run_ep_moe(hidden_states,
                w1,
                w2,
                group_list,
                group_logits,
                activation):
    hidden_states = _run_group_matmul(hidden_states, w1, group_list)
    hidden_states = _run_activation(hidden_states, activation)
    hidden_states = _run_group_matmul(hidden_states, w2, group_list)
    return hidden_states


def _run_tp_moe(hidden_states,
                w1,
                w2,
                group_list,
                group_logits,
                activation):
    # hidden_states = mint.group_matmul(hidden_states, w1, group_list)
    hidden_states = _run_group_matmul([hidden_states], [w1], group_list)
    hidden_states = _run_activation(hidden_states, activation)
    hidden_states = _run_group_matmul(hidden_states, w2, group_list)
    hidden_states = mint.distributed.all_reduce(hidden_states, get_ep_group())
    return hidden_states
