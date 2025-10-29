add_mlir_library(MoptPasses
  ReshapeConversionPass.cc

  LINK_LIBS PUBLIC
  MLIRPass
  MLIRIR
  MLIRTransformUtils
  MLIRRewrite
  MLIRArithDialect
  MLIRMrtDialect
)
