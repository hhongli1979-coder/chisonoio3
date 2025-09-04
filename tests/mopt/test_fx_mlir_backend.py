import os
import torch
import torch.nn as nn

from dapy.fx_mlir_backend import backend


class AddModule(nn.Module):
    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # 模型本身写什么不重要（后端会忽略 gm），这里仍然写 a + b 以符合语义
        return a + b


def main():
    # 可选：如果你想用外部 TOSA MLIR 文件，设置环境变量指向 .mlir 文件路径
    # os.environ["TOSA_MLIR_PATH"] = "/path/to/your/add.tosa.mlir"

    # 构造输入
    a = torch.randn(3, 4, dtype=torch.float32)
    b = torch.randn(3, 4, dtype=torch.float32)

    # 构造与编译模型
    compiled_model = torch.compile(AddModule(), backend=backend)

    # 执行
    out = compiled_model(a, b)

    # 参考结果（PyTorch a+b）
    ref = a + b

    # 校验
    assert torch.allclose(out, ref), f"结果不一致: got {out}, expect {ref}"
    print("TOSA backend a+b 测试通过。")
    print("输出:\n", out)


if __name__ == "__main__":
    main()
