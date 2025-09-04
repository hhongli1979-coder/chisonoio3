check_debug_log_out()

find_package(MLIR REQUIRED CONFIG)
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")

# 你可能需要设置这些变量以找到包含目录与库
include_directories(${MLIR_INCLUDE_DIRS})
add_definitions(${MLIR_DEFINITIONS})

file(GLOB_RECURSE PASS_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
add_library(mlir_passes SHARED ${PASS_SRC_FILES})

# 链接需要的 MLIR 组件（按你本地安装的 target 名称为准）
target_link_libraries(mlir_passes
  PRIVATE
  MLIRFuncDialect
  MLIRTosaDialect
  MLIRIR
  MLIRPass
  MLIRSupport
)

# 导出符号，便于 mlir-opt/PassManager 加载
# mlir_check_all_link_libraries(mlir_passes)
