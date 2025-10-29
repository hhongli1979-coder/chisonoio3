# 构建脚本更新说明

## 📝 本次修改

根据您的要求，我已经**直接修改了 `mopt/build.sh`**，而不是创建新的 `build_with_stablehlo.sh`。

## ✅ 修改内容

### 1. 增强 `mopt/build.sh`

之前的 `build.sh` 只有简单的 Python wheel 构建功能：
```bash
#!/bin/bash
set -e
rm -rf build dist
python -m build --wheel --no-isolation
```

现在升级为完整的 CMake 构建脚本，包含：

✅ **StableHLO 集成** - 默认启用，使用已有源码  
✅ **LLVM 自动查找** - 优先使用 `build_llvm.sh` 构建的  
✅ **源码检测** - 自动检测并提示使用现有 StableHLO  
✅ **快速测试** - 编译后自动验证 StableHLO 可用性  
✅ **灵活配置** - 支持环境变量配置

### 2. 删除多余文件

- ❌ 删除了 `mopt/build_with_stablehlo.sh`（不再需要）
- ✅ 统一使用 `mopt/build.sh`

### 3. 更新所有文档引用

所有文档中对 `build_with_stablehlo.sh` 的引用都已更新为 `build.sh`：
- `QUICKSTART.md`
- `mopt/README_STABLEHLO.md`
- `STABLEHLO_INTEGRATION_SUMMARY.md`
- `USE_EXISTING_STABLEHLO.md`

## 🚀 使用方式

### 基本用法（推荐）

```bash
cd /home/dayschan/code/ms_inferrt/mopt
./build.sh
```

**自动行为**：
- ✅ 查找 LLVM（优先使用 `build/third_party/build/llvm/install`）
- ✅ 检测 StableHLO 源码（`third_party/torch-mlir/externals/stablehlo`）
- ✅ 启用 StableHLO 支持
- ✅ 编译后自动验证

### 可选配置

```bash
# 指定 LLVM 路径
LLVM_DIR=/path/to/llvm/lib/cmake/llvm ./build.sh

# 禁用 StableHLO
MOPT_ENABLE_STABLEHLO=OFF ./build.sh

# 同时配置多个选项
LLVM_DIR=/custom/llvm MOPT_ENABLE_STABLEHLO=OFF ./build.sh
```

## 📊 与原脚本的对比

| 特性 | 旧 build.sh | 新 build.sh |
|------|-------------|-------------|
| **功能** | Python wheel 构建 | 完整 CMake 构建 |
| **StableHLO** | 不支持 | ✅ 支持（默认启用） |
| **LLVM 查找** | 需手动设置 | ✅ 自动查找 |
| **源码检测** | 无 | ✅ 检测并提示 |
| **快速测试** | 无 | ✅ 自动验证 |
| **配置灵活性** | 无 | ✅ 环境变量配置 |

## 📋 输出示例

运行 `./build.sh` 时的典型输出：

```
==========================================
编译 mopt
==========================================
  StableHLO 支持: ON

⚠️  LLVM_DIR 未设置，尝试自动查找...
✅ 找到 LLVM (build_llvm.sh 构建的): .../build/third_party/build/llvm/install/lib/cmake/llvm
  StableHLO 源码: .../third_party/torch-mlir/externals/stablehlo
  （使用现有源码，不会下载）

------------------------------------------
配置 CMake...
------------------------------------------
-- Using LLVMConfig.cmake in: ...
-- Using MLIRConfig.cmake in: ...
-- StableHLO support enabled
-- Using existing StableHLO source: .../third_party/torch-mlir/externals/stablehlo
-- StableHLO configured from existing source

------------------------------------------
编译...
------------------------------------------
[编译进度...]

==========================================
✅ 编译完成！
==========================================

📦 Python 包位置:
   .../mopt/build/python_packages/mopt

🧪 测试命令:
   export PYTHONPATH=.../build/python_packages:$PYTHONPATH
   python3 -c 'import mopt; print(f"StableHLO: {mopt.is_stablehlo_available()}")'

------------------------------------------
运行快速测试...
------------------------------------------
✅ StableHLO 可用
✅ 验证通过

💡 如需构建 Python wheel，运行:
   cd .../mopt
   python -m build --wheel --no-isolation
```

## 🎯 优势

1. **统一入口** - 不需要记忆多个脚本名称
2. **自动化** - 减少手动配置，自动查找依赖
3. **智能检测** - 自动使用已有源码，避免重复下载
4. **即时反馈** - 内置测试，立即知道是否成功
5. **向后兼容** - 保留 Python wheel 构建提示

## 📚 相关文档

完整工作流程参考：
- **快速开始**: `QUICKSTART.md`
- **使用指南**: `mopt/README_STABLEHLO.md`
- **源码说明**: `USE_EXISTING_STABLEHLO.md`
- **完整总结**: `STABLEHLO_INTEGRATION_SUMMARY.md`

---

**现在您可以直接运行 `./mopt/build.sh` 来编译 mopt with StableHLO！** ✅

