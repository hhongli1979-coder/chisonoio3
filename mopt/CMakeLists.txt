cmake_minimum_required(VERSION 3.20.0)
project(mrt-dialect LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to conform to")
set(CMAKE_CXX_STANDARD_REQUIRED YES)

function(mopt_target_includes target)
  set(_dirs
    $<BUILD_INTERFACE:${MLIR_INCLUDE_DIRS}>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
  )
  target_include_directories(${target} PUBLIC ${_dirs})
  if(TARGET obj.${target})
    target_include_directories(obj.${target} PRIVATE ${_dirs})
  endif()
endfunction()

find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    message(STATUS "ccache found at: ${CCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
    set(CMAKE_CXX_COMPILER_LAUNCHER ${CCACHE_PROGRAM})
endif()

find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

# 提前设置 CMAKE_MODULE_PATH，因为 StableHLO 也需要这些模块
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

# ===========================================================================
# StableHLO 集成 - 从源码编译，与 torch_mlir 完全隔离
# ===========================================================================
message(STATUS "StableHLO support enabled - building from source")

# StableHLO 源码路径（复用 torch-mlir 下载的源码）
set(STABLEHLO_SOURCE_DIR "${PROJECT_SOURCE_DIR}/../third_party/torch-mlir/externals/stablehlo")

if(NOT EXISTS "${STABLEHLO_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR 
    "StableHLO source not found at: ${STABLEHLO_SOURCE_DIR}\n"
    "Please ensure torch-mlir submodule is initialized with StableHLO sources.")
endif()

message(STATUS "Using StableHLO source: ${STABLEHLO_SOURCE_DIR}")

# 设置 CMake 策略以避免告警
if(POLICY CMP0148)
  cmake_policy(SET CMP0148 NEW)  # 使用新的 FindPython 模块而非 FindPythonInterp
endif()
if(POLICY CMP0175)
  cmake_policy(SET CMP0175 OLD)  # 保持旧的 add_custom_command 行为，兼容 StableHLO
endif()

# StableHLO 构建选项
set(STABLEHLO_BUILD_EMBEDDED ON CACHE BOOL "" FORCE)
set(STABLEHLO_ENABLE_BINDINGS_PYTHON OFF CACHE BOOL "" FORCE)
set(STABLEHLO_ENABLE_STRICT_BUILD OFF CACHE BOOL "" FORCE)

# 添加 StableHLO 子目录（从源码编译）
add_subdirectory(${STABLEHLO_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/stablehlo EXCLUDE_FROM_ALL)

# 验证关键目标是否可用
if(NOT TARGET StablehloOps)
  message(FATAL_ERROR "StablehloOps target not found. StableHLO compilation failed.")
endif()
if(NOT TARGET ChloOps)
  message(FATAL_ERROR "ChloOps target not found. StableHLO compilation failed.")
endif()

# 添加 StableHLO 源码头文件路径
include_directories("${STABLEHLO_SOURCE_DIR}")
include_directories("${CMAKE_CURRENT_BINARY_DIR}/stablehlo")

message(STATUS "StableHLO configured successfully")

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

# CMAKE_MODULE_PATH 已在前面设置（StableHLO 需要）
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(AddMLIRPython)
include(HandleLLVMOptions)

include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${PROJECT_SOURCE_DIR}/include)
include_directories(${PROJECT_BINARY_DIR}/include)

add_subdirectory(include/mopt)
add_subdirectory(lib)
add_subdirectory(python)
