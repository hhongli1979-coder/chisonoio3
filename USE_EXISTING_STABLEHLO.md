# 使用已有的 StableHLO 源码

## ✅ 已完成的优化

您提到项目中已经通过 `scripts/build_llvm.sh` 下载了 StableHLO 源码。我已经修改了配置，**mopt 现在会自动使用这份现成的源码，不会重复下载**。

## 📍 StableHLO 源码位置

```
/home/dayschan/code/ms_inferrt/third_party/torch-mlir/externals/stablehlo
```

这是通过 `scripts/build_llvm.sh` 第 51-63 行下载的，版本为 `c28d55e`。

## 🔧 自动检测逻辑

修改后的 `mopt/CMakeLists.txt` 会按以下顺序查找 StableHLO：

1. **首选**：检查系统是否已安装 StableHLO (`find_package`)
2. **其次**：使用项目中已有的源码 (`third_party/torch-mlir/externals/stablehlo`)
3. **回退**：如果以上都没有，才从 GitHub 下载 (`FetchContent`)

```cmake
# 伪代码逻辑
if (系统已安装 StableHLO):
    使用系统安装的
else if (存在 third_party/torch-mlir/externals/stablehlo):
    ✅ 使用现有源码（您的情况）
else:
    从 GitHub 下载
```

## 🎯 优势

### 1. **不重复下载**
- ❌ 之前：每次编译 mopt 都会从 GitHub 下载 StableHLO
- ✅ 现在：直接使用已有源码，节省时间和带宽

### 2. **版本一致性**
- ✅ mopt 和 torch-mlir 使用**完全相同**的 StableHLO 版本
- ✅ 避免版本不匹配导致的兼容性问题

### 3. **离线构建**
- ✅ 只要运行过一次 `scripts/build_llvm.sh`，后续编译 mopt 无需网络

## 📋 验证步骤

### 1. 检查源码是否存在

```bash
ls -la /home/dayschan/code/ms_inferrt/third_party/torch-mlir/externals/stablehlo/CMakeLists.txt
```

应该显示文件存在。

### 2. 编译 mopt

```bash
cd /home/dayschan/code/ms_inferrt/mopt
./build.sh
```

编译开始时应该看到：
```
编译 mopt
  StableHLO 支持: ON
⚠️  LLVM_DIR 未设置，尝试自动查找...
✅ 找到 LLVM (build_llvm.sh 构建的): ...
  StableHLO 源码: /home/dayschan/code/ms_inferrt/third_party/torch-mlir/externals/stablehlo
  （使用现有源码，不会下载）
```

而**不是**：
```
  StableHLO 源码: 将从 GitHub 自动下载  # ❌ 旧行为
```

### 3. 验证功能

```bash
cd /home/dayschan/code/ms_inferrt
export PYTHONPATH=/home/dayschan/code/ms_inferrt/mopt/build/python_packages:$PYTHONPATH
python -c "import mopt; print(f'StableHLO available: {mopt.is_stablehlo_available()}')"
```

应该输出：`StableHLO available: True`

## 🔄 完整工作流程

```bash
# 1. 首次设置（如果还没运行过）
cd /home/dayschan/code/ms_inferrt
./scripts/build_llvm.sh              # 下载 LLVM、torch-mlir、StableHLO

# 2. 编译 mopt（使用已有的 StableHLO 源码）
cd mopt
./build.sh                          # 自动使用 third_party 中的 StableHLO

# 3. 测试
cd ..
export PYTHONPATH=mopt/build/python_packages:$PYTHONPATH
python test_mopt_stablehlo.py       # 应该全部通过
```

## 📝 配置文件变更

### `mopt/CMakeLists.txt`（第 45-56 行）

```cmake
# 优先使用项目中已有的 StableHLO 源码（通过 build_llvm.sh 下载的）
set(STABLEHLO_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../third_party/torch-mlir/externals/stablehlo")

if(EXISTS "${STABLEHLO_SOURCE_DIR}/CMakeLists.txt")
  message(STATUS "Using existing StableHLO source: ${STABLEHLO_SOURCE_DIR}")
  
  # StableHLO 构建选项
  set(STABLEHLO_BUILD_EMBEDDED ON CACHE BOOL "" FORCE)
  set(STABLEHLO_ENABLE_BINDINGS_PYTHON OFF CACHE BOOL "" FORCE)
  
  # 直接添加 StableHLO 子目录
  add_subdirectory(${STABLEHLO_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/stablehlo EXCLUDE_FROM_ALL)
  
  message(STATUS "StableHLO configured from existing source")
endif()
```

### `mopt/build.sh`（第 46-56 行）

添加了检测逻辑，显示是使用现有源码还是会下载：

```bash
# 如果启用 StableHLO，检查源码
if [ "${MOPT_ENABLE_STABLEHLO}" = "ON" ]; then
    STABLEHLO_SRC="${PROJECT_ROOT}/third_party/torch-mlir/externals/stablehlo"
    if [ -d "${STABLEHLO_SRC}" ] && [ -f "${STABLEHLO_SRC}/CMakeLists.txt" ]; then
        echo "  StableHLO 源码: ${STABLEHLO_SRC}"
        echo "  （使用现有源码，不会下载）"
    else
        echo "  StableHLO 源码: 将从 GitHub 自动下载"
        echo "  ⚠️  建议先运行 scripts/build_llvm.sh 下载完整依赖"
    fi
fi
```

**新增功能**：
- ✅ 自动查找 LLVM（优先使用 `build_llvm.sh` 构建的）
- ✅ 默认启用 StableHLO（可通过环境变量禁用）
- ✅ 内置快速测试（编译后自动验证）

## 🆘 故障排除

### 问题：编译时仍显示"fetching from GitHub"

**原因**：StableHLO 源码不存在或不完整

**解决**：

```bash
# 重新下载依赖
cd /home/dayschan/code/ms_inferrt
rm -rf third_party/torch-mlir/externals/stablehlo
./scripts/build_llvm.sh

# 然后重新编译 mopt
cd mopt
rm -rf build
./build.sh
```

### 问题：版本不兼容

**原因**：StableHLO、LLVM、MLIR 版本不匹配

**解决**：确保都使用 `scripts/build_llvm.sh` 统一管理的版本：
- LLVM: `d16b21b`
- torch-mlir: `7e7af67`
- StableHLO: `c28d55e`

## 📚 相关文档

- **详细集成指南**: `mopt/STABLEHLO_INTEGRATION.md`
- **快速开始**: `QUICKSTART.md`
- **完整总结**: `STABLEHLO_INTEGRATION_SUMMARY.md`

---

**总结**：现在 mopt 会自动使用您已经下载的 StableHLO 源码，不会重复下载，节省时间并保证版本一致性！✅

