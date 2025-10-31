add_subdirectory(include/mrt)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(LLVM_LINK_COMPONENTS Support)

add_mlir_library(MLIRMrtDialect
    src/mrt/MrtDialect.cc
    
    ADDITIONAL_HEADER_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/mrt
    
    DEPENDS
    MLIRMrtOpsIncGen
)

include_directories(include/)
include_directories(${CMAKE_CURRENT_BINARY_DIR}/include/)

target_link_libraries(MLIRMrtDialect
  PRIVATE
    MLIRAnalysis
    MLIRFunctionInterfaces
    MLIRIR
    MLIRParser
    MLIRSideEffectInterfaces
    MLIRTransforms
)
