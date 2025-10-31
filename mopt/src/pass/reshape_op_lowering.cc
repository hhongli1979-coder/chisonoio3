#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"

// 可能还需要包含这些头（取决于你的工程环境与注册路径）
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"

#include "stablehlo/dialect/StablehloOps.h"
#include "dialects/include/mrt/MrtDialect.h"

using namespace mlir;

namespace {
class ReshapeOpLowering : public OpConversionPattern<stablehlo::ReshapeOp> {
 public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(stablehlo::ReshapeOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    // 静态 Reshape：只有一个输入操作数
    Value input = adaptor.getOperand();

    // 结果类型：优先用类型转换器的结果，否则用原类型
    Type dstType = getTypeConverter()->convertType(op.getType());
    if (!dstType) dstType = op.getType();

    // 假设 mrt::ReshapeOp 支持 (Type, Value input) 的创建接口。
    auto newOp = rewriter.create<mrt::ReshapeOp>(op.getLoc(), dstType, input);

    rewriter.replaceOp(op, newOp.getResult());
    return success();
  }
};

struct ConvertStableHLOToMrtPass : public PassWrapper<ConvertStableHLOToMrtPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertStableHLOToMrtPass)

  mlir::StringRef getArgument() const final { return "convert-stablehlo-to-mrt"; }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<mrt::MrtDialect>();
    registry.insert<mlir::func::FuncDialect>();
    registry.insert<mlir::arith::ArithDialect>();
  }

  void runOnOperation() override {
    MLIRContext *ctx = &getContext();
    ModuleOp module = getOperation();

    // 目标合法性设定
    ConversionTarget target(*ctx);
    target.addIllegalDialect<stablehlo::StablehloDialect>();
    target.addLegalDialect<mrt::MrtDialect>();
    target.addLegalDialect<mlir::func::FuncDialect>();
    target.addLegalDialect<mlir::arith::ArithDialect>();

    // 允许未知 op 动态合法，避免一次性实现所有转换
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });

    // 类型转换器：如果不改变类型，可使用默认
    TypeConverter typeConverter;

    // 模式集
    RewritePatternSet patterns(ctx);
    patterns.add<ReshapeOpLowering>(typeConverter, ctx);

    if (failed(applyPartialConversion(module, target, std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
}  // namespace

std::unique_ptr<Pass> createConvertStableHLOToMrtPass() { return std::make_unique<ConvertStableHLOToMrtPass>(); }

// Static registration (for invocation/loading via registration name)
static mlir::PassRegistration<ConvertStableHLOToMrtPass> pass;
