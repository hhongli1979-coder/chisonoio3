import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._decomp import get_decompositions
from torch.func import functionalize
from typing import List, Optional, Mapping

from decompositions import DEFAULT_DECOMPOSITIONS


class GraphExecutor:
    def build(self, mlir_module):
        print("CDS DEBUG mlir:\n", mlir_module)

    def run(self, inputs):
        print("CDS DEBUG inputs:", inputs)
        return inputs[0] + inputs[1]


def apply_decompositions(
    gm: torch.fx.GraphModule,
    example_inputs,
    decompose_ops: Optional[List[torch._ops.OpOverload]] = None,
):
    if decompose_ops is None:
        return gm

    decompositions: Mapping = get_decompositions(decompose_ops)
    gm = make_fx(
        functionalize(gm),
        decomposition_table=decompositions,
    )(*example_inputs)

    return gm


def turbine_cpu_pass_pipeline(gm: torch.fx.GraphModule, example_inputs):
    decompose_ops = DEFAULT_DECOMPOSITIONS
    return apply_decompositions(gm, example_inputs, decompose_ops)  # type: ignore


def msinferrt_backend(gm, examples_inputs):
    import torch_mlir
    from torch_mlir import fx

    print('CDS DEBUG 1 gm:', gm)
    gm = turbine_cpu_pass_pipeline(gm, examples_inputs)
    print('CDS DEBUG 2 gm:', gm)

    mlir_module = fx.stateless_fx_import(gm, output_type="TOSA")

    print('CDS DEBUG 3 mlir:', mlir_module)

    executor = GraphExecutor()
    executor.build(mlir_module)

    def compiled(*args):
        np_inputs = [x.detach().cpu.numpy() for x in args]
        outputs = executor.run(np_inputs)
        if isinstance(outputs, (tuple, list)):
            return tuple(torch.from_numpy(o) for o in outputs)
        else:
            return torch.from_numpy(outputs)
    return compiled


class M(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # xx = x.to(torch.float32)
        # yy = y.to(torch.float32)
        return x.view(3, 2)


dtype = torch.float16
model = M()
print(model)
model_compiled = torch.compile(model, dynamic=False, backend=msinferrt_backend)
x = torch.randn(2, 3).to(dtype)
args = [x]
with torch.no_grad():
    output = model_compiled(*args)
print(output)
