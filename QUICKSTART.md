# 🚀 StableHLO 独立集成 - 快速开始

## 前置步骤（仅首次）

如果还没有运行过，先下载依赖（包括 StableHLO 源码）：

```bash
cd /home/dayschan/code/ms_inferrt
./scripts/build_llvm.sh
```

这会下载并编译 LLVM、torch-mlir 和 **StableHLO**（版本 c28d55e）

## 一键编译 mopt

```bash
cd /home/dayschan/code/ms_inferrt/mopt
./build.sh
```

✅ 自动使用已下载的 StableHLO 源码 (`third_party/torch-mlir/externals/stablehlo`)  
✅ 与 torch-mlir 使用相同版本，兼容性有保证  
✅ 默认启用 StableHLO，可通过 `MOPT_ENABLE_STABLEHLO=OFF` 禁用

## 一键测试

```bash
cd /home/dayschan/code/ms_inferrt
export PYTHONPATH=/home/dayschan/code/ms_inferrt/mopt/build/python_packages:$PYTHONPATH
python test_mopt_stablehlo.py
```

## 核心代码示例

```python
# 1. 检查 StableHLO 支持
import mopt
print(f"StableHLO: {mopt.is_stablehlo_available()}")  # 应该输出 True

# 2. 注册方言
from mlir import ir
with ir.Context() as ctx:
    mopt.register_dialect(ctx)  # 注册 MRT + StableHLO + CHLO

# 3. 解析 StableHLO IR（完全独立于 torch_mlir）
from mrt.torch._mlir_utils import parse_mlir_module_from_text

ir_text = """
module {
  func.func @test(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = "stablehlo.reshape"(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
}
"""

module = parse_mlir_module_from_text(ir_text)  # ✅ 成功！
```

## 调试命令

```bash
# 查看库加载详情
MRT_DEBUG_MLIR_LOAD=1 python your_script.py

# 检查编译选项
cd mopt/build
cmake -LA | grep STABLEHLO  # 应该显示 ON
```

## 文档索引

- **使用指南**: `mopt/README_STABLEHLO.md`
- **技术细节**: `mopt/STABLEHLO_INTEGRATION.md`
- **完整总结**: `STABLEHLO_INTEGRATION_SUMMARY.md`

## 期望结果

✅ `mopt.is_stablehlo_available()` → `True`  
✅ `check_dialect_availability("stablehlo")` → `True`  
✅ 解析 StableHLO IR 文本成功  
✅ **完全独立于 torch_mlir** 🎉

---

**问题？** 查看 `STABLEHLO_INTEGRATION_SUMMARY.md` 中的故障排除章节

