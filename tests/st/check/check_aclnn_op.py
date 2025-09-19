import torch
from mrt.torch import backend

def foo(x, y):
    return torch.mul(x, y)

opt_foo = torch.compile(foo, backend=backend)

x = torch.randn(2, 2)
y = torch.randn(2, 2)
x_npu = x.npu()
y_npu = y.npu()
bar = foo(x_npu, y_npu)
opt_bar = opt_foo(x_npu, y_npu)

assert torch.equal(opt_bar, bar), f"\nopt_bar={opt_bar}\nbar={bar}"
print("The result is correct. 'mrt' backend has been installed successfully.")
