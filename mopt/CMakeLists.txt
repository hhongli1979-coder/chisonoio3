check_debug_log_out()

# Find packages (requires installed *Config.cmake files)
find_package(LLVM REQUIRED CONFIG)
find_package(MLIR REQUIRED CONFIG)

message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} at ${LLVM_DIR}")
message(STATUS "Found MLIR at ${MLIR_DIR}")

# Common LLVM compile definitions
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

# MLIR CMake helpers
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
include(TableGen)          # If you need ODS/TableGen
include(AddLLVM)           # LLVM helper macros
include(AddMLIR)           # MLIR helper macros

include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/torch-mlir/externals/stablehlo)
include_directories(${CMAKE_BINARY_DIR}/third_party/build/torch_mlir/stablehlo)
set(MRT_INCGEN_INCLUDE_DIR "${CMAKE_BINARY_DIR}/mopt/dialects/include")

# message("CDS DEBUG CMAKE_CURRENT_SOURCE_DIR= " ${CMAKE_CURRENT_SOURCE_DIR})
# message("CDS DEBUG CMAKE_BINARY_DIR= " ${CMAKE_BINARY_DIR})
# message("CDS DEBUG MRT_INCGEN_INCLUDE_DIR= " ${MRT_INCGEN_INCLUDE_DIR})

add_subdirectory(dialects)

file(GLOB_RECURSE PASS_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "src/*.cc")
add_library(mopt SHARED ${PASS_SRC_FILES})


# Choose MLIR/LLVM components to link
# Available components can be inspected in install/lib/cmake/mlir/*.cmake
target_link_libraries(mopt
  PRIVATE
    MLIRIR
    MLIRParser
    MLIROptLib
    MLIRSupport
    MLIRTransforms
    MLIRPass
    MLIRShapeDialect
    MLIRDialectUtils
    MLIRArithDialect
    MLIRFuncDialect
    MLIRSCFDialect
    MLIRMemRefDialect
    MLIRTosaDialect
    MLIRRewrite
    LLVMCore
    LLVMSupport
    MLIRMrtDialect
    StablehloOps
    StablehloTypeInference
    StablehloBase
)

target_link_directories(mopt
  PRIVATE
  ${CMAKE_BINARY_DIR}/third_party/build/torch_mlir/lib
)

# Include directories (MLIR installed headers)
target_include_directories(mopt
  PRIVATE
    ${MLIR_INCLUDE_DIRS}
    ${LLVM_INCLUDE_DIRS}
    ${MRT_INCGEN_INCLUDE_DIR}
)

target_link_options(mopt PRIVATE -Wl,-rpath,$ORIGIN/../_vendor/llvm/lib)

mlir_check_all_link_libraries(mopt)
