import torch
import pytest

from mrt import torch as mrt_torch


class ReshapeModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(2, 6)


@pytest.mark.parametrize("shape, target_shape", [((3, 4), (2, 6))])
def test_mrt_compile_reshape(shape, target_shape):
    torch.manual_seed(0)
    m = ReshapeModule().eval()
    x = torch.randn(*shape)

    compiled = mrt_torch.compile(m, example_inputs=[x])

    out_ref = m(x)
    out_cmp = compiled(x)

    assert tuple(out_cmp.shape) == target_shape
    torch.testing.assert_close(out_cmp, out_ref)

