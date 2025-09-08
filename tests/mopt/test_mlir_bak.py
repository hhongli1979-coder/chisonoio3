import torch


class GraphExecutor:
    def build(self, mlir_module):
        print("CDS DEBUG mlir:\n", mlir_module)

    def run(self, inputs):
        print("CDS DEBUG inputs:", inputs)
        return inputs[0] + inputs[1]


def msinferrt_backend(gm, examples_inputs):
    import torch_mlir
    from torch_mlir import fx

    print('CDS DEBUG 1 gm:', gm)

    # mlir_module = fx.stateless_fx_import(gm, output_type="linalg-on-tensors")
    mlir_module = torch_mlir.export_and_import(gm, *examples_inputs, output_type="linalg-on-tensors")

    print('CDS DEBUG 2 mlir:', mlir_module)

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
