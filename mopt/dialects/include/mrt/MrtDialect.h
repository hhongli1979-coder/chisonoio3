#ifndef MRT_DIALECT_MRT_DIALECT_H_
#define MRT_DIALECT_MRT_DIALECT_H_

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "mrt/MrtDialect.h.inc"

#define GET_OP_CLASSES
#include "mrt/MrtOps.h.inc"

#endif  // MRT_DIALECT_MRT_DIALECT_H_
