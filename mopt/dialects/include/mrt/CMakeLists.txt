set(LLVM_TARGET_DEFINITIONS MrtOps.td)

mlir_tablegen(MrtOps.h.inc -gen-op-decls)
mlir_tablegen(MrtOps.cpp.inc -gen-op-defs)
mlir_tablegen(MrtDialect.h.inc -gen-dialect-decls)
mlir_tablegen(MrtDialect.cpp.inc -gen-dialect-defs)

add_public_tablegen_target(MLIRMrtOpsIncGen)
