from typing import Optional

from mindspore import Tensor, mint, ops, nn
from mindspore.ops.auto_generate import (GroupedMatmulV4,
                                         FusedAddTopKDiv,
                                         MoeInitRoutingV2,
                                         MoeTokenUnpermute)
import mindspore as ms
from vllm.distributed.parallel_state import get_ep_group, get_dp_group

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

    return topk_weights, topk_ids


class FusedExperts(nn.Cell):
    def __init__(self):
        super().__init__()
        self.group_matmul_ops = GroupedMatmulV4()
        self.moe_init_routing_op = MoeInitRoutingV2()
        self.moe_token_unpermute = MoeTokenUnpermute()

    def construct(self, 
                  hidden_states: Tensor,
                  w1: Tensor,
                  w2: Tensor,
                  topk_weights: Tensor,
                  topk_ids: Tensor,
                  activation: str = "silu",
                  global_num_experts: int = -1,
                  apply_router_weight_on_input: bool = False,
                  expert_map: Optional[Tensor] = None,
                  tp_size: int = 1,
                  ep_size: int = 0) -> Tensor:

        if tp_size >= 1:
            # no ep, pure tp
            if ep_size == 1:
                hidden_states = self._run_tp_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                                            activation, global_num_experts,
                                            apply_router_weight_on_input)
            # ep_size > 1 : pure ep or tp + ep
            else:
                # pure ep
                if tp_size == 1:
                    hidden_states = self._run_ep_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                                                activation, global_num_experts,
                                                apply_router_weight_on_input)
                # tp_size > 1 : tp + ep
                else:
                    hidden_states = self._run_tp_ep_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                                                activation, global_num_experts,
                                                apply_router_weight_on_input)   

        return hidden_states


    def _gate_activation(self, gate, activation):
        if activation == "silu":
            return mint.nn.functional.silu(gate)
        elif activation == "gelu":
            return mint.nn.functional.gelu(gate)
        else:
            raise ValueError(f"Unsupported activation function: {activation}")




    def _group_matmul(self, hidden_states, weight, group_list):
        return self.group_matmul_ops([hidden_states], [weight],
                                None, None, None, None, None, None,
                                group_list, split_item=3, group_type=0, group_list_type=1)[0]

    def _run_ep_moe(self,
                    hidden_states,
                    w1,
                    w2,
                    topk_ids,
                    topk_weights,
                    activation,
                    global_num_experts,
                    apply_router_weight_on_input):
        hidden_states = self._group_matmul(hidden_states, w1, topk_ids)
        hidden_states = self._gate_activation(hidden_states, activation)
        hidden_states = self._group_matmul(hidden_states, w2, topk_ids)
        return hidden_states


    def _run_tp_moe(self,
                    hidden_states,
                    w1,
                    w2,
                    topk_ids,
                    topk_weights,
                    activation,
                    global_num_experts,
                    apply_router_weight_on_input):
        topk_weights = topk_weights.astype(hidden_states.dtype)
        topk_ids = topk_ids.astype(ms.int32)

        sorted_input_tensor, unsort_map, group_list, _ = \
            self.moe_init_routing_op(
                hidden_states,
                topk_ids,
                active_num=0,
                expert_capacity=0,
                expert_num=global_num_experts,
                drop_pad_mode=0,
                expert_tokens_count_or_cumsum_flag=2,
                expert_tokens_before_capacity_flag=True)

        group_list = group_list.astype(ms.int64)

        gate_hidden_out = self._group_matmul(sorted_input_tensor, mint.transpose(w1, -1, -2), group_list)
        gate, hidden = mint.split(gate_hidden_out,
                                (w1.shape[1] // 2, w1.shape[1] // 2), -1)
        gate = self._gate_activation(gate, activation)
        hidden = mint.mul(hidden, gate)
        expert_output = self._group_matmul(hidden, mint.transpose(w2, -1, -2), group_list)
        expert_output = mint.nan_to_num(expert_output, 0, 0, 0)
        moe_output = self.moe_token_unpermute(permuted_tokens=expert_output,
                                        sorted_indices=unsort_map,
                                        probs=topk_weights,
                                        padded_mode=False,
                                        restore_shape=None)
        return moe_output


    def _run_tp_ep_moe(
                    self,
                    hidden_states,
                    w1,
                    w2,
                    group_list,
                    group_logits,
                    activation,
                    global_num_experts,
                    apply_router_weight_on_input):
        raise NotImplementedError(
            "TP + EP MoE is not implemented yet. Please use pure TP or pure EP MoE instead.")
