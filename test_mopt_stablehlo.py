#!/usr/bin/env python3
"""测试 mopt 的 StableHLO 集成是否正常工作。

使用方法：
    python test_mopt_stablehlo.py
"""

import sys


def test_mopt_stablehlo_available():
    """测试 mopt 是否编译了 StableHLO 支持"""
    print("=" * 60)
    print("测试 1: 检查 mopt StableHLO 支持")
    print("=" * 60)
    
    try:
        import mopt
        
        if hasattr(mopt, 'is_stablehlo_available'):
            available = mopt.is_stablehlo_available()
            if available:
                print("✅ mopt 已编译 StableHLO 支持")
                return True
            else:
                print("⚠️  mopt 未启用 StableHLO (编译时 MOPT_ENABLE_STABLEHLO=OFF)")
                print("   请使用 ./mopt/build_with_stablehlo.sh 重新编译")
                return False
        else:
            print("⚠️  mopt 版本过旧，不支持 is_stablehlo_available() 接口")
            return False
    except ImportError:
        print("❌ 无法导入 mopt，请先编译安装")
        return False
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mopt_register_dialect():
    """测试 mopt 是否能正确注册 StableHLO 方言"""
    print("\n" + "=" * 60)
    print("测试 2: 注册 StableHLO 方言到 MLIR Context")
    print("=" * 60)
    
    try:
        import mopt
        from mlir import ir
        
        # 创建 MLIR Context
        with ir.Context() as ctx:
            # 注册方言
            mopt.register_dialect(ctx)
            print("✅ 成功注册方言到 MLIR Context")
            
            # 尝试解析包含 StableHLO 的 IR
            test_ir = """
            module {
              func.func @test(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>) -> tensor<2x4xf32> {
                %0 = "stablehlo.dot"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
                return %0 : tensor<2x4xf32>
              }
            }
            """
            
            module = ir.Module.parse(test_ir)
            print("✅ 成功解析 StableHLO IR")
            print(f"   模块类型: {type(module)}")
            return True
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_integration_with_mlir_utils():
    """测试与 mrt.torch._mlir_utils 的集成"""
    print("\n" + "=" * 60)
    print("测试 3: 与 _mlir_utils 集成")
    print("=" * 60)
    
    try:
        from mrt.torch._mlir_utils import _register_dialects, check_dialect_availability
        from mlir import ir
        
        # 测试方言注册
        with ir.Context() as ctx:
            _register_dialects(ctx)
            print("✅ _register_dialects() 成功")
        
        # 测试方言可用性检查
        available = check_dialect_availability("stablehlo")
        if available:
            print("✅ check_dialect_availability('stablehlo') 返回 True")
            return True
        else:
            print("⚠️  check_dialect_availability('stablehlo') 返回 False")
            print("   这可能表示 StableHLO 方言未正确注册")
            return False
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_parse_and_roundtrip():
    """测试完整的解析和序列化流程"""
    print("\n" + "=" * 60)
    print("测试 4: IR 解析和序列化往返")
    print("=" * 60)
    
    try:
        from mrt.torch._mlir_utils import (
            parse_mlir_module_from_text,
            mlir_module_to_text,
            _register_dialects
        )
        
        _register_dialects()
        
        original_ir = """
        module {
          func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
            %0 = "stablehlo.reshape"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
            %1 = "stablehlo.add"(%0, %arg0) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
            return %1 : tensor<2x2xf32>
          }
        }
        """
        
        # 解析
        module = parse_mlir_module_from_text(original_ir)
        print("✅ 解析成功")
        
        # 序列化
        text = mlir_module_to_text(module)
        print("✅ 序列化成功")
        print(f"   输出长度: {len(text)} 字符")
        
        # 再次解析验证
        module2 = parse_mlir_module_from_text(text)
        print("✅ 往返转换成功")
        
        return True
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("mopt StableHLO 集成测试")
    print("=" * 60)
    print()
    
    results = []
    
    # 测试 1: mopt StableHLO 支持
    result1 = test_mopt_stablehlo_available()
    results.append(("mopt StableHLO 支持", result1))
    
    if not result1:
        print("\n" + "=" * 60)
        print("⚠️  mopt 未启用 StableHLO，跳过后续测试")
        print("=" * 60)
        print("\n请使用以下命令重新编译 mopt:")
        print("  cd mopt")
        print("  ./build_with_stablehlo.sh")
        return 1
    
    # 测试 2: 方言注册
    result2 = test_mopt_register_dialect()
    results.append(("方言注册", result2))
    
    # 测试 3: 与 mlir_utils 集成
    result3 = test_integration_with_mlir_utils()
    results.append(("mlir_utils 集成", result3))
    
    # 测试 4: 往返转换
    result4 = test_parse_and_roundtrip()
    results.append(("往返转换", result4))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{status}: {name}")
    
    all_passed = all(result for _, result in results)
    
    print("\n" + "=" * 60)
    if all_passed:
        print("🎉 所有测试通过！")
        print("=" * 60)
        print("\n✅ mopt 的 StableHLO 集成工作正常")
        print("✅ 可以使用转文本再解析的工作流")
        print("✅ 完全独立于 torch_mlir")
        return 0
    else:
        print("⚠️  部分测试失败")
        print("=" * 60)
        print("\n排查建议：")
        print("1. 确保使用 MOPT_ENABLE_STABLEHLO=ON 编译")
        print("2. 检查 StableHLO 版本与 LLVM 版本兼容")
        print("3. 重新编译: cd mopt && ./build_with_stablehlo.sh")
        return 1


if __name__ == '__main__':
    sys.exit(main())

