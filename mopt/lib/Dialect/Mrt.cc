#include "mopt/Dialect/Mrt/Mrt.h"
#include "mlir/IR/Types.h"

using namespace mlir;

namespace mrt {

LogicalResult ReshapeOp::verify() {
  auto shapeTy = getShape().getType().dyn_cast<RankedTensorType>();
  if (!shapeTy)
    return emitOpError("expects shape to be a ranked tensor of i64");
  if (shapeTy.getRank() != 1)
    return emitOpError("expects shape tensor to be rank-1");
  if (!shapeTy.getElementType().isInteger(64))
    return emitOpError("expects shape tensor element type to be i64");
  return success();
}

} // namespace mrt
