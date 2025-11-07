add_mlir_public_c_api_library(MoptCAPI
  Dialects.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/mopt-c/

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSupport
  MLIRMrtDialect
)

# Add include directories
target_include_directories(MoptCAPI PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/include>
)

