# 在 mopt 中集成 StableHLO 方言

本文档描述如何在 mopt 项目中独立集成 StableHLO 方言，以摆脱对 torch_mlir 的依赖。

## 方案概述

将 StableHLO 作为 mopt 的依赖项，在 mopt 的 Python 扩展中注册 StableHLO 方言。

## 实施步骤

### 1. 使用已有的 StableHLO 源码（推荐）

**项目已通过 `scripts/build_llvm.sh` 下载了 StableHLO 源码**

位置：`third_party/torch-mlir/externals/stablehlo`

`mopt/CMakeLists.txt` 已配置为自动检测并使用这份源码：

```cmake
# 优先使用项目中已有的 StableHLO 源码（通过 build_llvm.sh 下载的）
set(STABLEHLO_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../third_party/torch-mlir/externals/stablehlo")

if(EXISTS "${STABLEHLO_SOURCE_DIR}/CMakeLists.txt")
  message(STATUS "Using existing StableHLO source: ${STABLEHLO_SOURCE_DIR}")
  add_subdirectory(${STABLEHLO_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/stablehlo EXCLUDE_FROM_ALL)
endif()
```

✅ **优势**：
- 与 torch_mlir 使用相同的 StableHLO 版本
- 不需要重新下载
- 版本一致性有保证

**如果源码不存在，会自动回退到 FetchContent 下载**

---

**备选方案：使用 git submodule**

如果您想使用不同版本的 StableHLO：

```bash
cd /home/dayschan/code/ms_inferrt
git submodule add https://github.com/openxla/stablehlo.git mopt/third_party/stablehlo
git submodule update --init --recursive
```

然后修改 `mopt/CMakeLists.txt` 中的 `STABLEHLO_SOURCE_DIR` 指向新位置。

### 2. 修改 mopt/lib/CAPI/Registration.cc

添加 StableHLO 方言注册：

```cpp
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Support.h"

#include "mopt-c/Registration.h"
#include "mopt/Dialect/Mrt/MrtDialect.h"

// 添加 StableHLO 头文件
#include "stablehlo/dialect/StablehloOps.h"

#ifdef __cplusplus
extern "C" {
#endif

void moptRegisterAllDialects(MlirContext context) {
  mlir::DialectRegistry registry;
  registry.insert<mrt::MrtDialect>();
  
  // 注册 StableHLO 方言
  registry.insert<mlir::stablehlo::StablehloDialect>();
  
  unwrap(context)->appendDialectRegistry(registry);
  unwrap(context)->loadAllAvailableDialects();
}

void moptRegisterAllPasses(void) {
  // Register passes when they are implemented
}

#ifdef __cplusplus
}
#endif
```

### 3. 修改 mopt/python/MoptModule.cc

添加 StableHLO 方言注册到 Python 绑定：

```cpp
#include "mlir/CAPI/IR.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Bindings/Python/PybindAdaptors.h"

#include "mopt/Dialect/Mrt/MrtDialect.h"
#include "stablehlo/dialect/StablehloOps.h"  // 添加

PYBIND11_MODULE(_mopt, m) {
  m.doc() = "mopt bindings";

  m.def("register_dialect", [](py::object context) {
    mlir::MLIRContext *cppContext = unwrap(mlirPythonCapsuleToContext(context.ptr()));
    if (!cppContext) {
      throw std::runtime_error("Failed to unwrap MLIR context");
    }

    // 注册 MRT 方言
    cppContext->getOrLoadDialect<mrt::MrtDialect>();
    
    // 注册 StableHLO 方言
    cppContext->getOrLoadDialect<mlir::stablehlo::StablehloDialect>();
  });
  
  // 添加辅助函数检查方言是否可用
  m.def("is_stablehlo_available", []() -> bool {
    return true;  // 编译时已包含 StableHLO
  });
}
```

### 4. 更新 mopt/lib/CAPI/CMakeLists.txt

链接 StableHLO 库：

```cmake
add_mlir_library(MoptCAPIRegistration
  Registration.cc
  
  LINK_LIBS PUBLIC
  MLIRCAPIRegistration
  MrtDialect
  StablehloOps  # 添加 StableHLO
)
```

### 5. 更新 mopt/python/CMakeLists.txt

确保 Python 模块链接 StableHLO：

```cmake
add_library(_mopt MODULE
  MoptModule.cc
)

target_link_libraries(_mopt PRIVATE
  MLIRCAPIPython
  MrtDialect
  StablehloOps  # 添加
)
```

### 6. 更新白名单（自动包含 StableHLO 库）

由于 StableHLO 现在编译在 mopt 中，需要确保 StableHLO 库被 vendoring 到 Python 包中。

在 `mopt/setup.py` 中确保包含 StableHLO 库：
- `libStablehloOps.so`
- `libChloOps.so` (如果需要 CHLO)

### 7. 测试验证

编译后测试：

```python
import mopt

# 检查 StableHLO 是否可用
print(f"StableHLO available: {mopt.is_stablehlo_available()}")

# 测试注册
from mlir import ir
with ir.Context() as ctx:
    mopt.register_dialect(ctx)
    # 现在 StableHLO 方言应该可用
```

## 版本兼容性

**重要**: 确保 StableHLO 版本与您使用的 LLVM/MLIR 版本兼容。

- LLVM 18.x → StableHLO v1.3.0+
- LLVM 19.x → StableHLO v1.4.0+

查看 StableHLO 的兼容性矩阵：
https://github.com/openxla/stablehlo#readme

## 优势

1. ✅ 完全独立于 torch_mlir
2. ✅ 方言注册在同一个 MLIR 库实例中
3. ✅ 可以控制 StableHLO 版本
4. ✅ 减少依赖复杂度
5. ✅ 支持转文本再解析的工作流

## 后续工作

完成集成后，需要更新 `inferrt/python/mrt/torch/_mlir_utils.py`：

```python
def _register_dialects(context=None):
    """注册必要的 MLIR 方言（包括 stablehlo）。"""
    try:
        # 使用 mopt 注册 stablehlo（不再依赖 torch_mlir）
        import mopt
        
        if context is not None:
            mopt.register_dialect(context)
        else:
            # 如果没有提供 context，导入即可（全局注册）
            pass
    except Exception:
        pass
```

这样就实现了完全独立的 StableHLO 集成！

