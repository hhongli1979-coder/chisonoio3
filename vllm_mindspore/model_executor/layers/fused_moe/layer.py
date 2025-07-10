# SPDX-License-Identifier: Apache-2.0

import importlib
from abc import abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import vllm.envs as envs
from vllm.config import ParallelConfig, get_current_vllm_config
from vllm.distributed import (get_dp_group, get_ep_group,
                              get_tensor_model_parallel_rank,
                              get_tensor_model_parallel_world_size,
                              tensor_model_parallel_all_reduce)
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import set_weight_attrs
from vllm.forward_context import get_forward_context
# from vllm.model_executor.layers.fused_moe.layer import FusedMoEParallelConfig

from vllm.model_executor.layers.fused_moe.layer import (determine_expert_map,
                                                        FusedMoeWeightScaleSupported,
                                                        FusedMoEMethodBase,
                                                         )
from vllm.config import get_current_vllm_config

# from vllm_mindspore.model_executor.layers.fused_moe.fused_moe import (fused_topk,
#                                                                       grouped_topk,
#                                                                       fused_experts)
from vllm_mindspore.model_executor.layers.fused_moe.fused_moe import (fused_topk,
                                                                       grouped_topk,
                                                                       FusedExperts)
from vllm_mindspore.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm_mindspore.distributed.communication_op import ReduceFromModelParallelRegion

from mindspore import nn, Tensor, Parameter, mint, ops
import mindspore as ms
from mindspore.ops import ReduceOp

logger = init_logger(__name__)


@dataclass
class FusedMoEParallelConfig:
    tp_size: int
    dp_size: int
    ep_size: int
    tp_rank: int
    dp_rank: int
    ep_rank: int

    use_ep: bool  # whether to use EP or not

    @property
    def use_all2all_kernels(self):
        return self.dp_size > 1 and self.use_ep

    @property
    def use_dispatch_kernels(self):
        return (self.use_all2all_kernels
                and envs.VLLM_ALL2ALL_BACKEND == 'dispatch')

    @staticmethod
    def make(tp_size_: int, dp_size_: int,
             vllm_parallel_config: ParallelConfig) -> "FusedMoEParallelConfig":
        """
        Determine MoE parallel configuration. Based on the input tp_size_,
        dp_size_, ep_size_ and vllm's parallel config, determine what
        level's of parallelism to use in the fused moe layer.

        Args:
            tp_size_ (int): tp_size passed into the FusedMoE constructor.
            dp_size_ (int): dp_size passed into the FusedMoE constructor.
            ep_size_ (int): ep_size passed into the FusedMoE constructor.
            vllm_parallel_config (ParallelConfig): vllm's parallel config
            object.

        Examples:
        When there is no parallelism requested, i.e. tp_size_ = dp_size_ = 1,
        we simply return the sizes unaltered and the ranks set to 0.

        Expert Parallelism is considered only when either dp_size_ or tp_size_
        is non trivial.

        When TP = 2, DP = 1 and EP = False, the configuration on different
        devices,
            - device 0 : TP = {2, 0} DP = {1, 0} EP = {1, 0} //
                         legend : {size, rank}
            - device 1 : TP = {2, 1} DP = {1, 0} EP = {1, 0}
            - Comment : Tensors are sharded across 2 devices.

        When TP = 1, DP = 2 and EP = False, the configuration on different
        devices,
            - device 0 : TP = {2, 0} DP = {2, 0} EP = {1, 0}
            - device 1 : TP = {2, 1} DP = {2, 1} EP = {1, 0}
            - Comment: There are 2 engine instances and the tensors are sharded
              across 2 decvices.

        When TP = 2, DP = 2 and EP = False, the configuration on different
        devices,
            - device 0: TP = {4, 0} DP = {2, 0} EP = {1, 0}
            - device 1: TP = {4, 1} DP = {2, 0} EP = {1, 0}
            - device 2: TP = {4, 2} DP = {2, 1} EP = {1, 0}
            - device 3: TP = {4, 3} DP = {2, 1} EP = {1, 0}
            - Comment: There are 2 engine instances and the tensors are sharded
              across 4 devices.

        When, TP = 2, DP = 1 and EP = True, the configuration on different
        devices,
            - device 0: TP = {1, 0} DP = {1, 0} EP = {2, 0}
            - device 1: TP = {1, 0} DP = {1, 0} EP = {2, 1}
            - Comment: The experts are split between the 2 devices.

        When, TP = 1, DP = 2 and EP = True, the configuration on different
        devices,
            - device 0: TP = {1, 0} DP = {2, 0} EP = {2, 0}
            - device 1: TP = {1, 0} DP = {2, 1} EP = {2, 1}
            - Comment: There are 2 engine instances and the experts are split
              between the 2 devices.

        When TP = 2, DP = 2 and EP = True, the configuration on different
        devices,
            - device 0: TP = {1, 0} DP = {2, 0} EP = {4, 0}
            - device 1: TP = {1, 0} DP = {2, 0} EP = {4, 1}
            - device 2: TP = {1, 0} DP = {2, 1} EP = {4, 2}
            - device 3: TP = {1, 0} DP = {2, 1} EP = {4, 3}
            - Comment: There are 2 engine instances and the experts are split
              between the 4 devices.
        """

        def flatten_tp_across_dp(dp_rank: int):
            tp_rank = 0 if tp_size_ == 1 else get_tensor_model_parallel_rank()
            # There are actually dp_size_ * tp_size_ devices. Update tp_size
            # and tp_rank so we shard across all devices.
            tp_size = dp_size_ * tp_size_
            tp_rank = dp_rank * tp_size_ + tp_rank
            return tp_size, tp_rank

        use_ep = (dp_size_ * tp_size_ > 1
                  and vllm_parallel_config.enable_expert_parallel)

        dp_size = dp_size_
        dp_rank = get_dp_group().rank_in_group if dp_size > 1 else 0
        tp_size, tp_rank = flatten_tp_across_dp(dp_rank)

        if not use_ep:
            return FusedMoEParallelConfig(tp_size=tp_size,
                                          tp_rank=tp_rank,
                                          dp_size=dp_size,
                                          dp_rank=dp_rank,
                                          ep_size=1,
                                          ep_rank=0,
                                          use_ep=False)
        # DP + EP / TP + EP / DP + TP + EP
        assert use_ep

        vllm_config = get_current_vllm_config()
        if vllm_config.additional_config is not None and vllm_config.additional_config.get("ep_size", None) is not None:
            custom_ep_size = int(vllm_config.additional_config.get("ep_size", None))
            ep_size = custom_ep_size
            ep_rank = get_ep_group().rank_in_group // custom_ep_size
            tp_size = tp_size // custom_ep_size
            tp_rank = tp_rank % custom_ep_size
            return FusedMoEParallelConfig(tp_size=tp_size,
                                          tp_rank=tp_rank,
                                          dp_size=dp_size,
                                          dp_rank=dp_rank,
                                          ep_size=ep_size,
                                          ep_rank=ep_rank,
                                          use_ep=True)
        else:
            # In EP, each device owns a set of experts fully. There is no tensor
            # parallel update tp_size, tp_rank, ep_size and ep_rank to reflect that.
            ep_size = tp_size
            ep_rank = tp_rank
            return FusedMoEParallelConfig(tp_size=1,
                                        tp_rank=0,
                                        dp_size=dp_size,
                                        dp_rank=dp_rank,
                                        ep_size=ep_size,
                                        ep_rank=ep_rank,
                                        use_ep=True)


@dataclass
class MoEConfig:
    num_experts: int
    experts_per_token: int
    hidden_dim: int

    num_local_experts: int
    moe_parallel_config: FusedMoEParallelConfig

    in_dtype: ms.dtype.Type  # The activation type.
    quant_dtype: ms.dtype.Type = None

    # TODO: add more quantization params, blocked, per-token, etc.
    block_size: int = 128

    max_num_tokens: int = envs.VLLM_MOE_DP_CHUNK_SIZE

    def __post_init__(self):
        if self.dp_size > 1:
            logger.debug("Using MOEConfig::max_num_tokens=%d",
                         self.max_num_tokens)

    @property
    def tp_size(self):
        return self.moe_parallel_config.tp_size

    @property
    def dp_size(self):
        return self.moe_parallel_config.dp_size

    @property
    def ep_size(self):
        return self.moe_parallel_config.ep_size

    @property
    def tp_rank(self):
        return self.moe_parallel_config.tp_rank

    @property
    def dp_rank(self):
        return self.moe_parallel_config.dp_rank

    @property
    def ep_rank(self):
        return self.moe_parallel_config.ep_rank

    @property
    def use_ep(self):
        return self.moe_parallel_config.use_ep

    @property
    def use_dispatch_kernels(self):
        return self.moe_parallel_config.use_dispatch_kernels

class FusedMoEMethodBase(QuantizeMethodBase):

    @abstractmethod
    def create_weights(self, layer: nn.Cell, num_experts: int,
                       hidden_size: int, intermediate_size_per_partition: int,
                       params_dtype, **extra_weight_attrs):
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        layer: nn.Cell,
        x: Tensor,
        router_logits: Tensor,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool = False,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        global_num_experts: int = -1,
        expert_map: Optional[Tensor] = None,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: Optional[Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
    ) -> Tensor:
        raise NotImplementedError

class UnquantizedFusedMoEMethod(FusedMoEMethodBase, nn.Cell):
    """MoE method without quantization."""

    def __init__(self, moe: MoEConfig):
        super().__init__()
        # self.fused_experts = fused_experts  # type: ignore
        self.fused_experts = FusedExperts(moe)
        self.moe = moe

    def create_weights(self, layer: nn.Cell, num_experts: int,
                       hidden_size: int, intermediate_size_per_partition: int,
                       params_dtype, **extra_weight_attrs):
        # Fused gate_up_proj (column parallel)
        w13_weight = Parameter(mint.empty(
            num_experts,
            2 * intermediate_size_per_partition,
            hidden_size,
            dtype=params_dtype),
                                        requires_grad=False)
        layer.insert_param_to_cell("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        # down_proj (row parallel)
        w2_weight = Parameter(mint.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            dtype=params_dtype),
                                       requires_grad=False)
        layer.insert_param_to_cell("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

    def apply(
        self,
        layer: nn.Cell,
        x: Tensor,
        router_logits: Tensor,
        top_k: int,
        renormalize: bool,
        use_grouped_topk: bool = False,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        global_num_experts: int = -1,
        expert_map: Optional[Tensor] = None,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: Optional[Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
    ) -> Tensor:
        return self.forward_npu(
            x=x,
            layer=layer,
            router_logits=router_logits,
            top_k=top_k,
            renormalize=renormalize,
            use_grouped_topk=use_grouped_topk,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            e_score_correction_bias=e_score_correction_bias,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input)

    def forward_npu(
        self,
        layer: nn.Cell,
        x: Tensor,
        use_grouped_topk: bool,
        top_k: int,
        router_logits: Tensor,
        renormalize: bool,
        topk_group: Optional[int] = None,
        num_expert_group: Optional[int] = None,
        global_num_experts: int = -1,
        expert_map: Optional[Tensor] = None,
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: Optional[Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
    ) -> Tensor:
        topk_weights, topk_ids = FusedMoE.select_experts(
            hidden_states=x,
            router_logits=router_logits,
            use_grouped_topk=use_grouped_topk,
            top_k=top_k,
            renormalize=renormalize,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            custom_routing_function=custom_routing_function,
            scoring_func=scoring_func,
            e_score_correction_bias=e_score_correction_bias,
            indices_type=None)

        return self.fused_experts(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            apply_router_weight_on_input=apply_router_weight_on_input,
            expert_map=expert_map,
        )



class FusedMoE(nn.Cell):
    """FusedMoE layer for MoE models.

    This layer contains both MergedColumnParallel weights (gate_up_proj /
    w13) and RowParallelLinear weights (down_proj/ w2).

    Note: Mixtral uses w1, w2, and w3 for gate, up, and down_proj. We
    copy that naming convention here and handle any remapping in the
    load_weights function in each model implementation.

    Args:
        num_experts: Number of experts in the model
        top_k: Number of experts selected for each token
        hidden_size: Input hidden state size of the transformer
        intermediate_size: Intermediate size of the experts
        params_dtype: Data type for the parameters.
        reduce_results: Whether to all all_reduce on the output of the layer
        renomalize: Whether to renormalize the logits in the fused_moe kernel
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        num_experts: int,  # Global number of experts
        top_k: int,
        hidden_size: int,
        intermediate_size: int,
        params_dtype = None,
        reduce_results: bool = False,
        renormalize: bool = True,
        use_grouped_topk: bool = False,
        num_expert_group: Optional[int] = None,
        topk_group: Optional[int] = None,
        quant_config: Optional[QuantizationConfig] = None,
        tp_size: Optional[int] = None,
        ep_size: Optional[int] = None,
        dp_size: Optional[int] = None,
        prefix: str = "",
        custom_routing_function: Optional[Callable] = None,
        scoring_func: str = "softmax",
        e_score_correction_bias: Optional[Tensor] = None,
        apply_router_weight_on_input: bool = False,
        activation: str = "silu",
    ):
        super().__init__()

        if params_dtype is None:
            params_dtype = get_current_vllm_config().model_config.dtype
        self.params_dtype = params_dtype

        vllm_config = get_current_vllm_config()
        self.moe_parallel_config: FusedMoEParallelConfig = (
            FusedMoEParallelConfig.make(
                tp_size_=(tp_size if tp_size is not None else
                          get_tensor_model_parallel_world_size()),
                dp_size_=(dp_size if dp_size is not None else
                          get_dp_group().world_size),
                vllm_parallel_config=vllm_config.parallel_config))

        self.global_num_experts = num_experts

        # For smuggling this layer into the fused moe custom op
        self.use_direct_call = self.dp_size == 1
        if not self.use_direct_call:
            compilation_config = vllm_config.compilation_config
            if prefix in compilation_config.static_forward_context:
                raise ValueError("Duplicate layer name: {}".format(prefix))
            compilation_config.static_forward_context[prefix] = self
            self.layer_name = prefix

        # Determine expert maps
        if self.use_ep:
            self.local_num_experts, self.expert_map = determine_expert_map(
                ep_size=self.ep_size,
                ep_rank=self.ep_rank,
                global_num_experts=self.global_num_experts)
        else:
            self.local_num_experts, self.expert_map = (self.global_num_experts,
                                                       None)

        self.top_k = top_k

        assert intermediate_size % self.tp_size == 0
        self.hidden_size = hidden_size
        self.intermediate_size_per_partition = intermediate_size // self.tp_size
        self.reduce_results = reduce_results
        self.renormalize = renormalize
        self.use_grouped_topk = use_grouped_topk
        if self.use_grouped_topk:
            assert num_expert_group is not None and topk_group is not None
        self.num_expert_group = num_expert_group
        self.topk_group = topk_group
        self.custom_routing_function = custom_routing_function
        self.scoring_func = scoring_func
        self.e_score_correction_bias = e_score_correction_bias
        self.apply_router_weight_on_input = apply_router_weight_on_input
        self.activation = activation

        if self.scoring_func != "softmax" and not self.use_grouped_topk:
            raise ValueError("Only softmax scoring function is supported for "
                             "non-grouped topk.")

        moe = MoEConfig(
            num_experts=self.global_num_experts,
            experts_per_token=top_k,
            hidden_dim=hidden_size,
            num_local_experts=self.local_num_experts,
            moe_parallel_config=self.moe_parallel_config,
            # TODO (bnell): this needs to be fixed for quantized types.
            in_dtype=params_dtype,
            max_num_tokens=envs.VLLM_MOE_DP_CHUNK_SIZE,
        )
        self.moe_config = moe
        self.quant_config = quant_config

        # Note: get_quant_method will look at the layer's local_num_experts
        # for heuristic purposes, so it must be initialized first.
        quant_method: Optional[QuantizeMethodBase] = None

        if quant_config is None:
            quant_method = UnquantizedFusedMoEMethod(moe)
        else:
            quant_method = quant_config.get_quant_method(self, prefix)

        assert quant_method is not None
        assert isinstance(quant_method, FusedMoEMethodBase)
        self.quant_method = quant_method

        moe_quant_params = {
            "num_experts": self.local_num_experts,
            "hidden_size": hidden_size,
            "intermediate_size_per_partition":
            self.intermediate_size_per_partition,
            "params_dtype": params_dtype,
            "weight_loader": self.weight_loader,
        }
        # need full intermediate size pre-sharding for WNA16 act order
        if (self.quant_method.__class__.__name__
                in ("GPTQMarlinMoEMethod",
                    "CompressedTensorsWNA16MarlinMoEMethod",
                    "CompressedTensorsWNA16MoEMethod")):
            moe_quant_params["intermediate_size_full"] = intermediate_size

        self.quant_method.create_weights(layer=self, **moe_quant_params)

        self.dp_group = get_dp_group().device_group._name
        self.ep_group = get_ep_group().device_group._name

        self.tp_world_size = get_tensor_model_parallel_world_size()

        self.all_reduce_from_tp_group = ReduceFromModelParallelRegion()

        # pure_tp means using tensor parallelism only, no expert parallelism.
        self.pure_tp = False
        self.tp_ep = False
        self.pure_ep = False

        # self.ep_size == 1, means use tensor parallelism to compute moe.
        if self.ep_size == 1:
            self.pure_tp = True
        # self.ep_size > 1, means use expert parallelism or expert parallelism mix tensor parallelism.
        else:
            if self.tp_size == 1:
                self.pure_ep = True
                self.all_reduce_max_across_dp = ops.AllReduce(op=ReduceOp.MAX, group=self.dp_group)
            else:
                self.tp_ep = True
                # self.moe_tp_group = get_moe_tp_group()
                # self.moe_dp_group = get_moe_dp_group()
                # self.all_reduce_from_moe_tp_group = ops.AllReduce(group=self.moe_tp_group)
                # self.reduce_scatter_from_dp_group = ops.ReduceScatter(group=self.moe_dp_group)

        if (self.pure_tp or self.tp_ep) and self.dp_size > 1:
            self.all_gather_from_dp_group = ops.AllGather(group=self.dp_group)
            self.all_reduce_from_dp_group = ops.AllReduce(group=self.dp_group)
            self.reduce_scatter_from_ep_group = ops.ReduceScatter(group=self.ep_group)
            self.reduce_scatter_from_dp_group = ops.ReduceScatter(group=self.dp_group)

    @property
    def tp_size(self):
        return self.moe_parallel_config.tp_size

    @property
    def dp_size(self):
        return self.moe_parallel_config.dp_size

    @property
    def ep_size(self):
        return self.moe_parallel_config.ep_size

    @property
    def tp_rank(self):
        return self.moe_parallel_config.tp_rank

    @property
    def dp_rank(self):
        return self.moe_parallel_config.dp_rank

    @property
    def ep_rank(self):
        return self.moe_parallel_config.ep_rank

    @property
    def use_ep(self):
        return self.moe_parallel_config.use_ep

    @property
    def use_dispatch_kernels(self):
        return self.moe_parallel_config.use_dispatch_kernels

    def _load_w13(self, param: Parameter, shard_dim: int,
                  shard_id: str, loaded_weight: Tensor, expert_id: int,
                  tp_rank: int, load_full: bool = False):

        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        shard_size = param.shape[shard_dim + 1] // 2
        loaded_weight = loaded_weight.narrow(shard_dim, shard_size * tp_rank,
                                             shard_size)
        # Narrow parameter and load.
        # w1, gate_proj: Load into first logical weight of w13.
        if not load_full:
            if shard_id == "w1":
                if shard_dim == 1:
                    param[expert_id, :, 0:shard_size] = loaded_weight
                else:
                    assert shard_dim == 0
                    param[expert_id, 0:shard_size, :] = loaded_weight
            # w3, up_proj: Load into second logical weight of w13.
            else:
                assert shard_id == "w3"
                if shard_dim == 1:
                    param[expert_id, :, shard_size:shard_size*2] = loaded_weight
                else:
                    assert shard_dim == 0
                    param[expert_id, shard_size:shard_size*2, :] = loaded_weight
        else:
            if shard_id == "w1":
                if shard_dim == 2:
                    param[:, :, 0:shard_size] = loaded_weight
                else:
                    assert shard_dim == 1
                    param[:, 0:shard_size, :] = loaded_weight
            # w3, up_proj: Load into second logical weight of w13.
            else:
                assert shard_id == "w3"
                if shard_dim == 2:
                    param[:, :, shard_size:shard_size*2] = loaded_weight
                else:
                    assert shard_dim == 1
                    param[:, shard_size:shard_size*2, :] = loaded_weight

    def _load_w2(self,
                 param: Parameter,
                 shard_dim: int,
                 loaded_weight: Tensor,
                 tp_rank: int,
                 expert_id: int,
                 load_full: bool = False):

        # Index the loaded weight for tp sharding.
        # down_proj: "RowParallel" so tp sharding on input_dim
        # Narrow parameter and load.
        if not load_full:
            shard_size = param.shape[shard_dim + 1]
            loaded_weight = loaded_weight.narrow(shard_dim,
                                                 shard_size * tp_rank,
                                                 shard_size)
            param[expert_id] = loaded_weight
        # w2, down_proj: Load into only logical weight of w2.
        else:
            param.set_data(loaded_weight)

    def _load_single_value(self, param: Parameter,
                           loaded_weight: Tensor, expert_id: int):
        param[expert_id] = loaded_weight

    def _load_g_idx(self, shard_id: str, param: Parameter,
                    shard_dim: int, loaded_weight: Tensor, tp_rank: int,
                    expert_id: int):

        if shard_id == "w2":
            self._load_w2(shard_dim=shard_dim,
                          loaded_weight=loaded_weight,
                          param=param,
                          expert_id=expert_id,
                          tp_rank=tp_rank)
        else:
            assert shard_id in ("w1", "w3")
            param[expert_id] = loaded_weight

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        if self.expert_map is None:
            return expert_id
        return self.expert_map[expert_id].item()

    def _load_model_weight_or_group_weight_scale(self,
                                                 shard_dim: int,
                                                 param: Parameter,
                                                 shard_id: str,
                                                 loaded_weight: Tensor,
                                                 tp_rank: int,
                                                 expert_id: int,
                                                 load_full_w2: bool = False,
                                                 load_full_w3: bool = False):
        """
        Load grouped weight scales for group quantization or model weights
            :param shard_dim: dimension to shard
            :param expert_data: parameter for a particular expert
            :param shard_id: either w1, w2, or w3
            :param loaded_weight: checkpoint weight to load into the param
            :param tp_rank: tensor parallel rank
            :param load_full_w2: whether or not the w2 loaded should be sharded.
        """
        if shard_id == "w2":
            # In the case where we have actorder/g_idx, we do not partition the
            # w2 scales, as indicated by `load_full` argument, for all tp cases
            self._load_w2(shard_dim=shard_dim,
                          loaded_weight=loaded_weight,
                          param=param,
                          tp_rank=tp_rank,
                          expert_id=expert_id,
                          load_full=load_full_w2)
        elif shard_id in ("w1", "w3"):
            self._load_w13(shard_id=shard_id,
                           shard_dim=shard_dim,
                           loaded_weight=loaded_weight,
                           param=param,
                           expert_id=expert_id,
                           tp_rank=tp_rank,
                           load_full=load_full_w3)

    def weight_loader(self, param: Parameter,
                      loaded_weight: Tensor, weight_name: str,
                      shard_id: str, expert_id: int) -> None:

        expert_id = self._map_global_expert_id_to_local_expert_id(expert_id)
        if expert_id == -1:
            return

        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"shard_id must be ['w1','w2','w3'] but "
                             f"got {shard_id}.")

        WEIGHT_SCALE_SUPPORTED = [
            e.value for e in FusedMoeWeightScaleSupported
        ]
        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size_per_partition is used.
        SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ, compressed-tensors
        # should be whatever dimension intermediate_size_per_partition is
        is_transposed = getattr(param, "is_transposed", False)
        shard_dim = SHARD_ID_TO_SHARDED_DIM[shard_id]
        if is_transposed:
            shard_dim = int(not shard_dim)

        full_load = len(loaded_weight.shape) == 3
        if full_load:
            shard_dim += 1

        # Case g_idx
        if "g_idx" in weight_name:
            self._load_g_idx(shard_dim=0,
                             shard_id=shard_id,
                             loaded_weight=loaded_weight,
                             param=param,
                             tp_rank=self.tp_rank,
                             expert_id=expert_id)
            return

        # Case weight_shape
        if "weight_shape" in weight_name:
            # only required by compressed-tensors
            self._load_single_value(param=param,
                                    loaded_weight=loaded_weight,
                                    expert_id=expert_id)
            return

        # Case model weights
        if "weight" in weight_name:
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                param=param,
                expert_id=expert_id,
                tp_rank=self.tp_rank)
            return

    @staticmethod
    def select_experts(hidden_states: Tensor,
                       router_logits: Tensor,
                       top_k: int,
                       use_grouped_topk: bool,
                       renormalize: bool,
                       topk_group: Optional[int] = None,
                       num_expert_group: Optional[int] = None,
                       custom_routing_function: Optional[Callable] = None,
                       scoring_func: str = "softmax",
                       e_score_correction_bias: Optional[Tensor] = None,
                       indices_type=None):

        # DeekSeekv2 uses grouped_top_k
        if use_grouped_topk:
            assert topk_group is not None
            assert num_expert_group is not None
            topk_weights, topk_ids = grouped_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize,
                num_expert_group=num_expert_group,
                topk_group=topk_group,
                scoring_func=scoring_func,
                e_score_correction_bias=e_score_correction_bias)
            if indices_type is not None:
                topk_ids = topk_ids.to(dtype=indices_type)
        elif custom_routing_function is None:
            topk_weights, topk_ids = fused_topk(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize,
                indices_type=indices_type,
            )
        else:
            topk_weights, topk_ids = custom_routing_function(
                hidden_states=hidden_states,
                gating_output=router_logits,
                topk=top_k,
                renormalize=renormalize)
            if indices_type is not None:
                topk_ids = topk_ids.to(dtype=indices_type)

        return topk_weights, topk_ids

    def must_reduce_shared_expert_outputs(self) -> bool:
        # If dp_size == 1, means routed expert use the same tensor parallel group as shared expert.
        # And meanwhile if ep_size == 1, it means using tensor parallel to compute routed expert.
        # So we can delay the shared expert outputs reduce after the routed expert and
        # the shared expert are added.
        return not self.pure_tp

    def maybe_all_reduce_tensor_model_parallel(
            self, final_hidden_states: Tensor):
        """
        To all_reduce after routed expert and shared expert are added.
        """
        # Do delay allreduce If "must_reduce_shared_expert_outputs" return True
        if self.pure_tp or self.tp_ep:
            return self.all_reduce_from_tp_group(final_hidden_states)
        return final_hidden_states

    def construct(self, hidden_states: Tensor,
                  router_logits: Tensor,
                  dp_pad_index,
                  dp_unpad_index,
                  dp_pad_index_with_offset,
                  dp_unpad_index_total_with_offset):
        if self.use_dispatch_kernels:
            return self.forward_impl_chunked(hidden_states, router_logits)

        return self.forward_impl(hidden_states, router_logits, dp_pad_index,
                                 dp_unpad_index, dp_pad_index_with_offset,
                                 dp_unpad_index_total_with_offset)

    def forward_impl(self, hidden_states: Tensor,
                     router_logits: Tensor, dp_pad_index, dp_unpad_index,
                     dp_pad_index_total_with_offset,
                     dp_unpad_index_total_with_offset):
        """
        If dp_world_size == 4, dp_rank == 1, tokens_num across dp is [1, 3, 4, 2], then
            dp_pad_index = [0, 1, 2, 0]
            dp_unpad_index = [0, 1, 2]
            dp_pad_index_total_with_offset = [0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 0, 0]
            dp_unpad_index_total_with_offset = [0, 4, 5, 6, 8, 9, 10, 11, 12, 13]
        """
        if (self.pure_tp or self.tp_ep) and self.dp_size > 1:
            # ops.AllGather is not supported for uneven size tensor, so need to pad to same size.
            hidden_buffer = mint.index_select(hidden_states, 0, dp_pad_index)
            hidden_buffer = self.all_gather_from_dp_group(hidden_buffer)

            logit_buffer = mint.index_select(router_logits, 0, dp_pad_index)
            logit_buffer = self.all_gather_from_dp_group(logit_buffer)

            hidden_states = mint.index_select(hidden_buffer, 0, dp_unpad_index_total_with_offset)
            router_logits = mint.index_select(logit_buffer, 0, dp_unpad_index_total_with_offset)

        # Matrix multiply.
        final_hidden_states = self.quant_method.apply(
            layer=self,
            x=hidden_states,
            router_logits=router_logits,
            top_k=self.top_k,
            renormalize=self.renormalize,
            use_grouped_topk=self.use_grouped_topk,
            global_num_experts=self.global_num_experts,
            expert_map=self.expert_map,
            topk_group=self.topk_group,
            num_expert_group=self.num_expert_group,
            custom_routing_function=self.custom_routing_function,
            scoring_func=self.scoring_func,
            e_score_correction_bias=self.e_score_correction_bias,
            activation=self.activation,
            apply_router_weight_on_input=self.apply_router_weight_on_input,
        )

        if (self.pure_tp or self.tp_ep) and self.dp_size > 1:
            final_hidden_states = mint.index_select(final_hidden_states, 0, dp_pad_index_total_with_offset)
            final_hidden_states = final_hidden_states.reshape(self.dp_size, -1, final_hidden_states.shape[-1])
            if self.reduce_results:
                final_hidden_states = mint.repeat_interleave(final_hidden_states, self.tp_world_size, dim=0)
                final_hidden_states = final_hidden_states.reshape(-1, final_hidden_states.shape[-1])
                final_hidden_states = self.reduce_scatter_from_ep_group(final_hidden_states)
                final_hidden_states = mint.index_select(final_hidden_states, 0, dp_unpad_index)
            else:
                final_hidden_states = final_hidden_states.reshape(-1, final_hidden_states.shape[-1])
                final_hidden_states = self.reduce_scatter_from_dp_group(final_hidden_states)
                final_hidden_states = mint.index_select(final_hidden_states, 0, dp_unpad_index)
            return final_hidden_states

        if self.reduce_results and (self.tp_size > 1 or self.ep_size > 1):
            # Default set to False. (May have to add shared expert outputs.)
            final_hidden_states = tensor_model_parallel_all_reduce(
                final_hidden_states)

        return final_hidden_states

    def forward_impl_chunked(self, full_hidden_states: Tensor,
                             full_router_logits: Tensor):

        full_final_hidden_states = mint.empty_like(full_hidden_states)

        def process_chunk(chunk_start, chunk_end, skip_result_store=False):
            chunk_size = chunk_end - chunk_start
            hidden_states = full_hidden_states[chunk_start:chunk_end, :]
            router_logits = full_router_logits[chunk_start:chunk_end, :]

            # Matrix multiply.
            final_hidden_states = self.quant_method.apply(
                layer=self,
                x=hidden_states,
                router_logits=router_logits,
                top_k=self.top_k,
                renormalize=self.renormalize,
                use_grouped_topk=self.use_grouped_topk,
                global_num_experts=self.global_num_experts,
                expert_map=self.expert_map,
                topk_group=self.topk_group,
                num_expert_group=self.num_expert_group,
                custom_routing_function=self.custom_routing_function,
                scoring_func=self.scoring_func,
                e_score_correction_bias=self.e_score_correction_bias,
                activation=self.activation,
                apply_router_weight_on_input=self.apply_router_weight_on_input,
            )

            if not skip_result_store:
                full_final_hidden_states[chunk_start:chunk_end, :] = final_hidden_states

        # ctx = get_forward_context()
        # max_tokens_across_dp = ctx.dp_metadata.max_tokens_across_dp_cpu
        # moe_dp_chunk_size_per_rank = self.moe_config.max_num_tokens
        num_tokens = ops.shape(full_hidden_states)[0]
        max_tokens_across_dp = self.all_reduce_max_across_dp(ops.scalar_to_tensor(num_tokens, dtype=ms.int32))
        max_tokens_across_dp = max_tokens_across_dp.item()
        moe_dp_chunk_size_per_rank = self.moe_config.max_num_tokens

        for chunk_start_ in range(0, max_tokens_across_dp,
                                  moe_dp_chunk_size_per_rank):
            chunk_start = chunk_start_
            chunk_end = min(chunk_start + moe_dp_chunk_size_per_rank,
                            max_tokens_across_dp)
            # clamp start and end
            chunk_start = min(chunk_start, num_tokens - 1)
            chunk_end = min(chunk_end, num_tokens)

            process_chunk(chunk_start,
                          chunk_end,
                          skip_result_store=chunk_start_ >= num_tokens)

        return full_final_hidden_states

    @classmethod
    def make_expert_params_mapping(
            cls, ckpt_gate_proj_name: str, ckpt_down_proj_name: str,
            ckpt_up_proj_name: str,
            num_experts: int) -> list[tuple[str, str, int, str]]:

        return [
            # (param_name, weight_name, expert_id, shard_id)
            ("experts.w13_" if weight_name
             in [ckpt_gate_proj_name, ckpt_up_proj_name] else "experts.w2_",
             f"experts.{expert_id}.{weight_name}.", expert_id, shard_id)
            for expert_id in range(num_experts) for shard_id, weight_name in [
                ("w1", ckpt_gate_proj_name),
                ("w2", ckpt_down_proj_name),
                ("w3", ckpt_up_proj_name),
            ]
        ]

    def extra_repr(self) -> str:

        s = (
            f"global_num_experts={self.global_num_experts}, "
            f"local_num_experts={self.local_num_experts}, "
            f"top_k={self.top_k}, "
            f"intermediate_size_per_partition={self.intermediate_size_per_partition}, "  # noqa: E501
            f"tp_size={self.tp_size},\n"
            f"ep_size={self.ep_size}, "
            f"reduce_results={self.reduce_results}, "
            f"renormalize={self.renormalize}, "
            f"use_grouped_topk={self.use_grouped_topk}")

        if self.use_grouped_topk:
            s += f", num_expert_group={self.num_expert_group}, topk_group={self.topk_group}"  # noqa: E501

        s += f", scoring_func='{self.scoring_func}', activation='{self.activation}'"  # noqa: E501

        return s
