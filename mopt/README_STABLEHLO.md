# mopt with StableHLO 集成指南

本指南帮助您在 mopt 中独立集成 StableHLO，实现完全脱离 torch_mlir 的依赖。

## 🎯 目标

- ✅ 在 mopt 中编译 StableHLO 方言
- ✅ 使用白名单加载的 MLIR 库（与 mopt 同一实例）
- ✅ 支持转文本再解析的工作流
- ✅ 完全独立于 torch_mlir

## 📋 已完成的修改

### 1. CMake 配置 (`CMakeLists.txt`)
- 添加了 `MOPT_ENABLE_STABLEHLO` 选项
- 使用 `FetchContent` 自动下载 StableHLO
- 编译时定义 `MOPT_ENABLE_STABLEHLO` 宏

### 2. C++ 方言注册 (`lib/CAPI/Registration.cc`)
- 注册 StableHLO 方言
- 注册 CHLO 方言（高级操作）

### 3. Python 绑定 (`python/MoptModule.cc`)
- 添加 `is_stablehlo_available()` 函数
- 在 `register_dialect()` 中注册 StableHLO

### 4. Python 集成 (`inferrt/python/mrt/torch/_mlir_utils.py`)
- 优先使用 mopt 的 StableHLO
- 回退到 torch_mlir（如果可用）

## 🚀 快速开始

### 前提条件: 确保 StableHLO 源码已下载

本项目通过 `scripts/build_llvm.sh` 统一管理依赖。首次使用请先运行：

```bash
cd /home/dayschan/code/ms_inferrt
./scripts/build_llvm.sh
```

这会下载并编译：
- LLVM/MLIR
- torch-mlir
- **StableHLO** (位于 `third_party/torch-mlir/externals/stablehlo`)

### 步骤 1: 编译 mopt with StableHLO

```bash
cd /home/dayschan/code/ms_inferrt/mopt
./build.sh
```

脚本会自动：
- ✅ 检测已有的 StableHLO 源码 (`third_party/torch-mlir/externals/stablehlo`)
- ✅ 使用与 torch-mlir 相同的 StableHLO 版本（版本兼容性有保证）
- ✅ 自动查找 LLVM（优先使用 `build_llvm.sh` 构建的）
- ⚠️ 如果源码不存在，会从 GitHub 自动下载（需要网络）

**可选配置**：

```bash
# 指定 LLVM 路径
LLVM_DIR=/path/to/llvm/lib/cmake/llvm ./build.sh

# 禁用 StableHLO
MOPT_ENABLE_STABLEHLO=OFF ./build.sh
```

### 步骤 2: 验证编译

```bash
cd /home/dayschan/code/ms_inferrt
export PYTHONPATH=/home/dayschan/code/ms_inferrt/mopt/build/python_packages:$PYTHONPATH

python test_mopt_stablehlo.py
```

期望输出：
```
✅ mopt 已编译 StableHLO 支持
✅ 成功注册方言到 MLIR Context
✅ 成功解析 StableHLO IR
🎉 所有测试通过！
```

### 步骤 3: 安装（可选）

```bash
cd /home/dayschan/code/ms_inferrt/mopt/build
pip install -e python_packages/mopt
```

## 🔧 高级配置

### 禁用 StableHLO 支持

如果不需要 StableHLO：

```bash
cmake .. -DMOPT_ENABLE_STABLEHLO=OFF
```

### 使用特定的 StableHLO 版本

编辑 `CMakeLists.txt`，修改 `GIT_TAG`:

```cmake
FetchContent_Declare(
  stablehlo
  GIT_REPOSITORY https://github.com/openxla/stablehlo.git
  GIT_TAG        v1.4.0  # 指定版本
  GIT_SHALLOW    TRUE
)
```

### 使用已安装的 StableHLO

如果系统已经安装了 StableHLO：

```bash
cmake .. \
    -DMOPT_ENABLE_STABLEHLO=ON \
    -DStableHLO_DIR=/path/to/stablehlo/lib/cmake/stablehlo
```

## 🧪 测试

### 基础测试

```python
import mopt

# 检查 StableHLO 是否可用
print(mopt.is_stablehlo_available())  # 应该输出 True

# 注册方言
from mlir import ir
with ir.Context() as ctx:
    mopt.register_dialect(ctx)
    print("方言注册成功")
```

### 完整测试

```python
from mrt.torch._mlir_utils import (
    parse_mlir_module_from_text,
    mlir_module_to_text,
    check_dialect_availability
)

# 检查方言
assert check_dialect_availability("stablehlo"), "StableHLO 不可用"

# 解析 IR
ir_text = """
module {
  func.func @test(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %0 = "stablehlo.reshape"(%arg0) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %0 : tensor<2x3xf32>
  }
}
"""

module = parse_mlir_module_from_text(ir_text)
print("解析成功！")

# 序列化
text = mlir_module_to_text(module)
print(f"序列化后长度: {len(text)} 字符")
```

## 📚 版本兼容性

| LLVM 版本 | StableHLO 版本 | 状态 |
|-----------|----------------|------|
| 18.x      | v1.3.0+        | ✅   |
| 19.x      | v1.4.0+        | ✅   |
| 20.x      | main           | ⚠️ 测试中 |

查看完整兼容性矩阵：https://github.com/openxla/stablehlo#readme

## 🐛 故障排除

### 问题 1: `stablehlo/dialect/StablehloOps.h: No such file`

**原因**: StableHLO 没有正确下载或编译

**解决**:
```bash
cd mopt/build
rm -rf _deps/stablehlo-*
cmake .. -DMOPT_ENABLE_STABLEHLO=ON
make -j$(nproc)
```

### 问题 2: `check_dialect_availability()` 返回 False

**原因**: mopt 的 StableHLO 与 MLIR 库版本不匹配

**解决**:
1. 确保使用相同的 LLVM 版本编译 mopt 和 StableHLO
2. 检查白名单加载的 MLIR 库是否与 mopt 链接的库一致
3. 设置 `MRT_DEBUG_MLIR_LOAD=1` 查看详细日志

### 问题 3: 编译时找不到 LLVM

**解决**:
```bash
# 方法 1: 设置环境变量
export LLVM_DIR=/usr/local/lib/cmake/llvm
export MLIR_DIR=/usr/local/lib/cmake/mlir

# 方法 2: 使用 llvm-config
export LLVM_DIR=$(llvm-config --prefix)/lib/cmake/llvm
```

## 🎉 优势

1. **完全独立**: 不再依赖 torch_mlir
2. **版本控制**: 可以选择特定的 StableHLO 版本
3. **单一实例**: 所有 MLIR 库在同一个实例中，方言注册表统一
4. **灵活部署**: 可以选择性启用/禁用 StableHLO
5. **简化依赖**: 减少了外部依赖的复杂度

## 📖 延伸阅读

- [StableHLO 官方文档](https://github.com/openxla/stablehlo)
- [MLIR 方言注册](https://mlir.llvm.org/docs/DialectConversion/)
- [mopt 详细文档](./README.md)

## 🆘 获取帮助

如果遇到问题：

1. 运行 `python test_mopt_stablehlo.py` 查看详细错误
2. 设置 `MRT_DEBUG_MLIR_LOAD=1` 查看库加载日志
3. 检查 StableHLO 和 LLVM 版本兼容性

---

**祝您使用愉快！** 🚀

