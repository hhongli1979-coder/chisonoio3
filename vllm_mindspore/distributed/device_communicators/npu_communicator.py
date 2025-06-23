from mindspore import Tensor

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

class NPUCommunicator(CudaCommunicator):
    def dispatch(
            self, hidden_states: Tensor,
            router_logits: Tensor) -> tuple[Tensor, Tensor]:
        assert self.all2all_manager is not None
        hidden_states, router_logits = self.all2all_manager.dispatch(
            hidden_states, router_logits)
        return hidden_states, router_logits

    def combine(self, hidden_states: Tensor) -> Tensor:
        assert self.all2all_manager is not None
        hidden_states = self.all2all_manager.combine(hidden_states)
        return hidden_states
