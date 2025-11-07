
# Include MLIR Python CMake utilities
include(AddMLIRPython)
find_package(pybind11 CONFIG REQUIRED)

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=mopt.")

# Define main Python package sources
declare_mlir_python_sources(MoptPythonSources)

# Add top-level __init__.py to Python sources
declare_mlir_python_sources(MoptPythonSources.TopLevel
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mopt"
  ADD_TO_PARENT MoptPythonSources
  SOURCES
    __init__.py
    # Include _mlir_libs package files (critical for auto-initialization)
    _mlir_libs/__init__.py
    _mlir_libs/_site_initialize_0.py
)

# Define dialect Python bindings
declare_mlir_dialect_python_bindings(
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mopt"
  ADD_TO_PARENT MoptPythonSources
  TD_FILE dialects/MrtBinding.td
  SOURCES dialects/mrt/__init__.py
  DIALECT_NAME mrt
)

# Define Python extension module
set(_mopt_private_libs 
  LLVMSupport
  MLIRParser
  MLIRFuncDialect
  MLIRArithDialect
  MLIRTensorDialect
  # StableHLO 核心库（从源码编译）
  StablehloOps
  ChloOps
)

# StableHLO 可选库
set(_stablehlo_optional_libs
  StablehloRegister
  VhloOps
  VhloTypes
  StablehloBase
  StablehloPasses
  StablehloAssemblyFormat
)
foreach(_lib ${_stablehlo_optional_libs})
  if(TARGET ${_lib})
    list(APPEND _mopt_private_libs ${_lib})
  endif()
endforeach()

declare_mlir_python_extension(MoptPythonExtension
  MODULE_NAME _mopt
  SOURCES MoptModule.cc
  PRIVATE_LINK_LIBS
    ${_mopt_private_libs}
    MoptCAPI
  EMBED_CAPI_LINK_LIBS
    MoptCAPI
)

set(_source_components
    MLIRPythonSources
    MLIRPythonExtension.Core
    MLIRPythonExtension.RegisterEverything
    MoptPythonSources
    MoptPythonExtension
)

# Aggregate CAPI library
add_mlir_python_common_capi_library(MoptAggregateCAPI
  INSTALL_COMPONENT MoptPythonPackage
  INSTALL_DESTINATION python_packages/mopt/_mlir_libs
  OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python_packages/mopt/_mlir_libs"
  RELATIVE_INSTALL_ROOT ".."
  DECLARED_SOURCES ${_source_components}
  EMBED_LIBS
    MoptCAPI
)

# Create Python package
add_mlir_python_modules(MoptPythonPackage
  ROOT_PREFIX "${CMAKE_BINARY_DIR}/python_packages/mopt"
  INSTALL_PREFIX "python_packages/mopt"
  DECLARED_SOURCES ${_source_components}
  COMMON_CAPI_LINK_LIBS
    MoptAggregateCAPI
)