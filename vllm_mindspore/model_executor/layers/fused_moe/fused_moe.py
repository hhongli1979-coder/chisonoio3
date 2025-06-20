from typing import Optional

from mindspore import Tensor
from mindspore.ops.auto_generate import FusedAddTopKDiv
import mindspore as ms
def fused_topk(
    hidden_states: Tensor,
    gating_output: Tensor,
    topk: int,
    renormalize: bool,
    indices_type = None,
) -> tuple[Tensor, Tensor, Tensor]:
    assert hidden_states.shape[0] == gating_output.shape[0], (
        "Number of tokens mismatch")
    fused_add_topk_div = FusedAddTopKDiv()
    e_score_correction_bias = 0
    num_expert_group = 0
    topk_group = 0
    scoring_type = 0 # softmax
    group_max_topk = 2
    topk_weights, topk_ids = fused_add_topk_div(
                                gating_output,
                                e_score_correction_bias,
                                num_expert_group,
                                topk_group,
                                topk,
                                group_max_topk,
                                scoring_type,
                                renormalize)
    if indices_type is not None:
        topk_ids = topk_ids.to(indices_type)
    return topk_weights, topk_ids
    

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
    group_max_topk = 2
    topk_weights, topk_ids = fused_add_topk_div(
                                gating_output,
                                e_score_correction_bias,
                                num_expert_group,
                                topk_group,
                                topk,
                                group_max_topk,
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
    ...