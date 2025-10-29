# 准备链接库列表
set(_mrt_capi_link_libs
  MLIRIR
  MLIRSupport
  MLIRMrtDialect
  # MLIR 基础方言
  MLIRFuncDialect
  MLIRQuantDialect
  MLIRShapeDialect
  MLIRTensorDialect
  MLIRComplexDialect
  MLIRArithDialect
  # StableHLO 核心库（从源码编译）
  StablehloOps
  ChloOps
  # MLIR 接口库
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
)

# StableHLO 可选库（如果目标存在）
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
    list(APPEND _mrt_capi_link_libs ${_lib})
    message(STATUS "Will link ${_lib} to MLIRMrtCAPI")
  endif()
endforeach()

add_mlir_public_c_api_library(MLIRMrtCAPI
  Registration.cc

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/mopt

  ENABLE_AGGREGATION

  LINK_LIBS PUBLIC
  ${_mrt_capi_link_libs}
)

mopt_target_includes(MLIRMrtCAPI)