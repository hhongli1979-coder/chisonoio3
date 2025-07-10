from typing import Optional

import numpy as np
from mindspore import Tensor, mint, ops, nn
from mindspore.ops.auto_generate import (GroupedMatmulV4,
                                         FusedAddTopKDiv,
                                         MoeInitRoutingV2,
                                         MoeTokenUnpermute,
                                         MoeDistributeDispatch,
                                         MoeDistributeCombine)
import mindspore as ms
from vllm.distributed.parallel_state import (get_ep_group, get_tp_group, get_tensor_model_parallel_rank,
                                             get_tensor_model_parallel_world_size)
from vllm_mindspore.distributed.communication_op import ReduceFromModelParallelRegion

def fused_topk(
    hidden_states: Tensor,
    gating_output: Tensor,
    topk: int,
    renormalize: bool,
    indices_type = None,
) -> tuple[Tensor, Tensor]:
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
    def __init__(self, moe_config):
        super().__init__()
        self.group_matmul_ops = GroupedMatmulV4()
        self.moe_init_routing_op = MoeInitRoutingV2()
        self.moe_token_unpermute = MoeTokenUnpermute()

        self.pure_tp = False
        self.pure_ep = False

        self.experts_num = moe_config.num_experts
        self.local_expert_num = moe_config.num_local_experts
        self.ep_size = moe_config.moe_parallel_config.ep_size
        self.ep_rank = moe_config.moe_parallel_config.ep_rank
        if self.ep_size > 1:
            experts_num_map = [(self.experts_num // self.ep_size)
                                for _ in range(self.ep_size - 1)]
            experts_num_map.append(self.experts_num - ((self.experts_num // self.ep_size) * (self.ep_size - 1)))
            self.experts_num_map = experts_num_map
            self.ep_group = get_ep_group().device_group._name
            # self.ep_rank = get_ep_group().rank_in_group

        # pure ep mode
        if moe_config.moe_parallel_config.ep_size > 1 and \
           moe_config.moe_parallel_config.tp_size == 1:
            self.pure_ep = True

            # some configuration for tensor model parallel region
            self.tp_rank = get_tensor_model_parallel_rank()
            self.tp_world_size = get_tensor_model_parallel_world_size()
            self.tp_group = get_tp_group().device_group._name
            self.all_reduce_across_tp = ReduceFromModelParallelRegion()
            self.broadcast_to_tensor_parallel_region = ops.Broadcast(0, group=self.tp_group)

            self.use_dispatch_kernels = moe_config.use_dispatch_kernels

            if self.use_dispatch_kernels:
                # some configuration for dispatch and combine
                self.dispatch = MoeDistributeDispatch() # only support in 910b and 910_A3
                self.combine = MoeDistributeCombine()   # only support in 910b and 910_A3
                self.dispatch_tp_world_size = 0
                self.dispatch_shared_expert_num = 0
                self.max_bs = 256 * self.ep_size

            else:
                # some configuration for experts
                self.hidden_size = moe_config.hidden_dim

                # some configuration for alltoall communication
                experts_num_map_np = np.array(self.experts_num_map, dtype=np.int64)
                experts_num_map_cu_np = np.cumsum(experts_num_map_np, dtype=np.int64)
                self.experts_num_map_cu_index = ms.Tensor(experts_num_map_cu_np - 1, dtype=ms.int64)

                if self.tp_rank == 0:
                    self.send_experts_num_map = ms.Tensor(experts_num_map, dtype=ms.int64)
                else:
                    self.send_experts_num_map = mint.zeros(self.ep_size, dtype=ms.int64)

                recv_num_map_list = []
                recv_list_index = []
                for i in range(self.ep_size):
                    if i % self.tp_world_size == 0:
                        recv_num_map_list.append(moe_config.num_local_experts)
                        recv_list_index.append(i)
                    else:
                        recv_num_map_list.append(0)
                self.recv_experts_num_map = ms.Tensor(recv_num_map_list, dtype=ms.int64)
                self.recv_list_index = ms.Tensor(recv_list_index, dtype=ms.int64)

                self.prepend_tensor = ms.Tensor([0], dtype=ms.int64)

                self.all_to_all_v_across_ep_with_block_size = ops.AlltoAllV(block_size=self.hidden_size,
                                                                            group=self.ep_group)
                self.all_to_all_v_across_ep = ops.AlltoAllV(group=self.ep_group)
                self.even_list = [1 for _ in range(self.ep_size)]

                self.dummy_token = mint.zeros((1, self.hidden_size), dtype=moe_config.in_dtype)

                self.depend = ops.Depend()

        # pure tp mode
        elif moe_config.moe_parallel_config.ep_size == 1 and \
           moe_config.moe_parallel_config.tp_size >= 1:
            self.pure_tp = True
        # tp + ep mode
        else:
            experts_num_map_np = np.array(self.experts_num_map, dtype=np.int32)
            experts_num_map_cu_np = np.cumsum(experts_num_map_np, dtype=np.int32)
            self.expert_start_index = 0 if self.ep_rank == 0 else int(experts_num_map_cu_np[self.ep_rank - 1])
            self.expert_end_index = int(experts_num_map_cu_np[self.ep_rank])
            # raise NotImplementedError("tp + ep mode not support yet.")

    def construct(self,
                  hidden_states: Tensor,
                  w1: Tensor,
                  w2: Tensor,
                  topk_weights: Tensor,
                  topk_ids: Tensor,
                  activation: str = "silu",
                  global_num_experts: int = -1,
                  apply_router_weight_on_input: bool = False,
                  expert_map: Optional[Tensor] = None) -> Tensor:

        if self.pure_tp:
            hidden_states = self.run_tp_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                                        activation, global_num_experts,
                                        apply_router_weight_on_input)
            # ep_size > 1 : pure ep or tp + ep
        elif self.pure_ep:
                # pure ep
            hidden_states = self.run_ep_moe(hidden_states, w1, w2, topk_ids, topk_weights,
                                        activation, global_num_experts,
                                        apply_router_weight_on_input)
            # tp_size > 1 : tp + ep
        else:
            hidden_states = self.run_tp_ep_moe(hidden_states, w1, w2, topk_ids, topk_weights,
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

    def _ffn(self, hidden_state, w1, w2, group_list, activation):
        gate_hidden_out = self._group_matmul(hidden_state, mint.transpose(w1, -1, -2), group_list)
        gate, hidden = mint.split(gate_hidden_out,
                                (w1.shape[1] // 2, w1.shape[1] // 2), -1)
        gate = self._gate_activation(gate, activation)
        hidden = mint.mul(hidden, gate)
        expert_output = self._group_matmul(hidden, mint.transpose(w2, -1, -2), group_list)
        expert_output = mint.nan_to_num(expert_output, 0, 0, 0)
        return expert_output

    def run_tp_moe(self,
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

        expert_output = self._ffn(sorted_input_tensor, w1, w2, group_list, activation)

        moe_output = self.moe_token_unpermute(permuted_tokens=expert_output,
                                        sorted_indices=unsort_map,
                                        probs=topk_weights,
                                        padded_mode=False,
                                        restore_shape=None)
        return moe_output


    def run_tp_ep_moe(self,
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

        topk_mask = topk_ids < self.expert_start_index
        local_topk_ids = topk_ids - self.expert_start_index
        local_topk_ids = local_topk_ids.astype(ms.int32)
        # trick: if tp + ep moe, means ep_size > 1, and expert will be
        # distributed across ep_size, so max(local_topk_ids) < self.experts_num - 1.
        # It will allow ffn not compute the expert output which are not assigned to this ep rank.
        local_topk_ids = ops.masked_fill(local_topk_ids, topk_mask, self.experts_num - 1)

        weight_mask = local_topk_ids >= self.local_expert_num
        topk_weights = ops.masked_fill(topk_weights, weight_mask, 0)

        sorted_input_tensor, unsort_map, group_list, _ = \
            self.moe_init_routing_op(
                hidden_states,
                local_topk_ids,
                active_num=0,
                expert_capacity=0,
                expert_num=global_num_experts,
                drop_pad_mode=0,
                expert_tokens_count_or_cumsum_flag=2,
                expert_tokens_before_capacity_flag=True)

        group_list = group_list[:self.local_expert_num]
        group_list = group_list.astype(ms.int64)
        expert_output = self._ffn(sorted_input_tensor, w1, w2, group_list, activation)
        expert_output = mint.nan_to_num(expert_output, 0, 0, 0)
        moe_output = self.moe_token_unpermute(permuted_tokens=expert_output,
                                              sorted_indices=unsort_map,
                                              probs=topk_weights,
                                              padded_mode=False,
                                              restore_shape=None)
        return moe_output


    def run_ep_moe(self,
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

        if self.use_dispatch_kernels:
            return self._ep_with_dispatch_combine(
                hidden_states,
                w1,
                w2,
                topk_ids,
                topk_weights,
                activation,
                global_num_experts,
                apply_router_weight_on_input
            )

        return self._ep_with_all_to_all_v(
            hidden_states,
            w1,
            w2,
            topk_ids,
            topk_weights,
            activation,
            global_num_experts,
            apply_router_weight_on_input)

    def _ep_with_all_to_all_v(self,
            hidden_states,
            w1,
            w2,
            topk_ids,
            topk_weights,
            activation,
            global_num_experts,
            apply_router_weight_on_input):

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

        # group_list = group_list.reshape(1, -1)
        group_list = group_list.astype(ms.int64)

        local_group_list = self.all_to_all_v_across_ep(group_list,
                                                       self.send_experts_num_map,
                                                       self.recv_experts_num_map)

        local_group_list = local_group_list.reshape(-1, self.local_expert_num)
        recv_list_value = local_group_list.sum(dim=-1)
        recv_list = mint.zeros(self.ep_size, dtype=ms.int64)
        recv_list[self.recv_list_index] = recv_list_value

        if self.tp_rank == 0:
            group_list_cumsum = mint.cumsum(group_list, 0, dtype=ms.int64)
            # expert index = [3, 7, 11, 15]   (self.ep_group_size,)
            # 看下每个rank， 发送多少tensor 数据给其他的rank
            send_list = group_list_cumsum[self.experts_num_map_cu_index]        # [20, 30, 40, 50]
            send_list = mint.diff(send_list, prepend=self.prepend_tensor)
        else:
            send_list = mint.zeros(self.ep_size, dtype=ms.int64) # [0, 0, 0, 0]

        # recv_list = self.all_to_all_v_across_ep(send_list, self.even_list, self.even_list)
        # recv_list  [20, 40, 60, 70]
        recv_list = self.depend(recv_list, local_group_list)
        local_input_tensor = self.all_to_all_v_across_ep_with_block_size(sorted_input_tensor.reshape(-1),
                                                                         send_list,
                                                                         recv_list)

        topk_ids_1d, _ = mint.sort(topk_ids.reshape(-1))
        topk_ids_1d = self.depend(topk_ids_1d, local_input_tensor)
        topk_ids_local = self.all_to_all_v_across_ep(topk_ids_1d, send_list, recv_list)

        local_group_list = local_group_list.sum(dim=0)
        recv_tokens = recv_list.sum()
        if recv_tokens > 0:
            _, resort_index = mint.sort(topk_ids_local)
            _, unresort_index = mint.sort(resort_index)

            local_input_tensor = local_input_tensor.reshape(-1, self.hidden_size)
            local_input_tensor = mint.index_select(local_input_tensor, 0, resort_index)

            expert_output = self._ffn(local_input_tensor, w1, w2, local_group_list, activation)

            expert_output = mint.index_select(expert_output, 0, unresort_index)
        else:
            expert_output = self.dummy_token
            expert_output = self.depend(expert_output, topk_ids_local)
        expert_output = self.all_to_all_v_across_ep_with_block_size(expert_output.reshape(-1),
                                                                    recv_list,
                                                                    send_list)
        if self.tp_rank == 0:
            expert_output = expert_output.reshape(-1, self.hidden_size)
            moe_output = self.moe_token_unpermute(permuted_tokens=expert_output,
                                            sorted_indices=unsort_map,
                                            probs=topk_weights,
                                            padded_mode=False,
                                            restore_shape=None)
        else:
            # hidden_states = self.depend(hidden_states, expert_output)
            # moe_output = hidden_states
            moe_output = mint.zeros_like(hidden_states)
            moe_output = self.depend(moe_output, expert_output)

        # if self.tp_world_size > 0:
        #     moe_output = self.broadcast_to_tensor_parallel_region((moe_output,))[0]
        moe_output = self.all_reduce_across_tp(moe_output)
        return moe_output

    def _ep_with_dispatch_combine(self, hidden_states, w1, w2, topk_ids, topk_weights,
                                  activation, global_num_experts,
                                  apply_router_weight_on_input):
        """fused ops, moe feed forward with dispatch and combine."""
        # Dispatch
        expand_x, _, expand_idx, expert_token_nums, ep_recv_counts, tp_recv_counts, _ = self.dispatch(
            x=hidden_states,
            expert_ids=topk_ids,
            ep_world_size=self.ep_size,
            ep_rank_id=self.ep_rank,
            moe_expert_num=global_num_experts,
            group_ep=self.ep_group,
            tp_world_size=self.dispatch_tp_world_size,
            shared_expert_num=self.dispatch_shared_expert_num,
            global_bs=self.max_bs,
            expert_token_nums_type=1)

        # GroupMamtul
        ffn_res = self._ffn(expand_x, w1, w2, expert_token_nums, activation)

        # Combine
        moe_output = self.combine(
            expand_x=ffn_res,
            expert_ids=topk_ids,
            expand_idx=expand_idx,
            ep_send_counts=ep_recv_counts,
            expert_scales=topk_weights.astype(ms.float32),
            ep_world_size=self.ep_size,
            ep_rank_id=self.ep_rank,
            moe_expert_num=global_num_experts,
            tp_send_counts=tp_recv_counts,
            group_ep=self.ep_group,
            tp_world_size=self.dispatch_tp_world_size,
            shared_expert_num=self.dispatch_shared_expert_num,
            global_bs=self.max_bs)

        return moe_output
