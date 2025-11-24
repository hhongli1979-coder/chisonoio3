#include <torch/torch.h>

namespace custom_aten_ops {
at::Tensor aten_ldexp(const at::Tensor& x, const at::Tensor& y) {
  return at::mul(x, at::pow(2.0, y));
}

at::Tensor aten_ldexp_meta(const at::Tensor& x, const at::Tensor& y) {
  at::Tensor out = at::empty_like(x);
  return out;
}
}

TORCH_LIBRARY(mrt, ops) {
  ops.def("ldexp(Tensor x, Tensor y) -> Tensor");
  ops.impl("ldexp", &custom_aten_ops::aten_ldexp);
}

TORCH_LIBRARY_IMPL(mrt, Meta, ops) {
  ops.impl("ldexp", &custom_aten_ops::aten_ldexp_meta);
}

