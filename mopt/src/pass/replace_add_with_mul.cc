#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/IR/Builders.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"

namespace mrt {
namespace pass {
// 继承自 OperationPass<func::FuncOp>，显式命名空间：mlir::func::FuncOp
struct ReplaceAddWithMulPass
    : public mlir::PassWrapper<ReplaceAddWithMulPass, mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReplaceAddWithMulPass)

  mlir::StringRef getArgument() const final { return "replace-tosa-add-with-mul"; }
  mlir::StringRef getDescription() const final { return "Replace all tosa.add with tosa.mul (demo only)."; }

  void runOnOperation() override {
    mlir::func::FuncOp func = getOperation();
    mlir::OpBuilder builder(func.getContext());
    llvm::SmallVector<mlir::Operation *, 8> toErase;

    func.walk([&](mlir::Operation *op) {
      if (auto add = llvm::dyn_cast<mlir::tosa::AddOp>(op)) {
        builder.setInsertionPoint(add);

        mlir::Value lhs = add.getInput1();
        mlir::Value rhs = add.getInput2();
        mlir::Type outTy = add.getType();

        // 构造 shift = 0 的 i32 标量常量（ElementsAttr），作为 tosa.mul 的第三个输入
        mlir::Location loc = add.getLoc();
        mlir::Type i32Ty = builder.getI32Type();
        mlir::RankedTensorType shiftTy = mlir::RankedTensorType::get({}, i32Ty);

        // DenseElementsAttr 是 ElementsAttr 的子类，满足 ConstOp 对值参数的要求
        mlir::IntegerAttr zeroAttr = builder.getI32IntegerAttr(0);
        mlir::DenseElementsAttr shiftDense = mlir::DenseElementsAttr::get(shiftTy, zeroAttr);
        mlir::ElementsAttr shiftElems = shiftDense;

        mlir::Value shiftVal = builder.create<mlir::tosa::ConstOp>(loc, shiftTy, shiftElems).getResult();

        auto mul = builder.create<mlir::tosa::MulOp>(loc, outTy, lhs, rhs, shiftVal);

        add.getResult().replaceAllUsesWith(mul.getResult());
        toErase.push_back(add);
      }
    });

    for (mlir::Operation *op : toErase) {
      op->erase();
    }
  }
};

// 工厂函数，供外部显式创建
std::unique_ptr<mlir::Pass> createReplaceAddWithMulPass() { return std::make_unique<ReplaceAddWithMulPass>(); }

}  // namespace pass
}  // namespace mrt

// 静态注册（用于通过注册名调用/加载）
static mlir::PassRegistration<mrt::pass::ReplaceAddWithMulPass> pass;
