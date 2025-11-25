add_mlir_conversion_library(MoptConversionStablehloToLinalg
  StablehloToLinalgPass.cc
  AnnotateForHaccPass.cc

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/mopt/Conversion/StablehloToLinalg

  DEPENDS
  MoptConversionPassIncGen

  LINK_LIBS PUBLIC
  # MLIR standard dialects
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRTensorDialect
  MLIRIR
  MLIRAsmParser
  MLIRPass

  # StableHLO's official Linalg conversion library (already available)
  StablehloLinalgTransforms

  # StableHLO dialect
  StablehloOps
)
