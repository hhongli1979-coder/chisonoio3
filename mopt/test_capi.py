#!/usr/bin/env python3
"""
测试 mopt 的 StableHLO 和 MRT 方言注册

运行前请确保已经编译并安装了 mopt 包
"""

def test_basic_import():
    """测试基本导入"""
    print("1️⃣ 测试基本导入...")
    try:
        import mopt
        print(f"   ✅ mopt 导入成功")
        print(f"   📍 路径: {mopt.__file__}")
        
        # 显式调用 vendoring setup
        if hasattr(mopt, '_mopt_enable_vendored_packages'):
            mopt._mopt_enable_vendored_packages()
            print(f"   ✅ Vendoring setup 完成")
        
        from mlir import ir
        print(f"   ✅ mlir.ir 导入成功")
    except ImportError as e:
        print(f"   ❌ 导入失败: {e}")
        return False
    return True


def test_context_and_register_stablehlo():
    """测试 Context 创建并注册 StableHLO 方言"""
    print("\n2️⃣ 测试 Context 创建和 StableHLO 方言注册...")
    try:
        import mopt
        from mlir import ir
        
        ctx = ir.Context()
        print("   ✅ Context 创建成功")
        
        # 注册 StableHLO 方言
        mopt.register_dialect(ctx)
        print("   ✅ StableHLO 方言注册成功")
        
        # 验证方言是否加载
        try:
            _ = ctx.dialects.stablehlo
            print("   ✅ stablehlo 方言已加载")
        except AttributeError:
            print("   ❌ stablehlo 方言未加载")
            return False
            
        try:
            _ = ctx.dialects.mrt
            print("   ✅ mrt 方言已加载")
        except AttributeError:
            print("   ❌ mrt 方言未加载")
            return False
            
    except Exception as e:
        print(f"   ❌ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    return True


def test_parse_stablehlo_ir():
    """测试解析 StableHLO IR（使用 reshape 算子）"""
    print("\n3️⃣ 测试解析 StableHLO IR...")
    try:
        import mopt
        from mlir import ir
        
        ctx = ir.Context()
        mopt.register_dialect(ctx)
        
        # StableHLO reshape 测试
        stablehlo_ir = """
        module {
          func.func @reshape(%arg0: tensor<2x3xf32>) -> tensor<6xf32> {
            %0 = stablehlo.reshape %arg0 : (tensor<2x3xf32>) -> tensor<6xf32>
            return %0 : tensor<6xf32>
          }
        }
        """
        
        module = ir.Module.parse(stablehlo_ir, ctx)
        print("   ✅ StableHLO IR 解析成功")
        print(f"   ℹ️  Module:\n{module}")
    except Exception as e:
        print(f"   ❌ 解析失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    return True


def test_parse_mrt_ir():
    """测试解析 MRT 方言的 IR（使用 reshape 算子）"""
    print("\n4️⃣ 测试解析 MRT IR...")
    try:
        import mopt
        from mlir import ir
        
        ctx = ir.Context()
        mopt.register_dialect(ctx)
        
        # MRT reshape 测试
        # mrt.reshape 需要两个输入：input 和 shape（tensor<1xi64>）
        mrt_ir = """
        module {
          func.func @reshape(%arg0: tensor<2x3xf32>) -> tensor<6xf32> {
            %shape = arith.constant dense<[6]> : tensor<1xi64>
            %0 = mrt.reshape %arg0, %shape : (tensor<2x3xf32>, tensor<1xi64>) -> tensor<6xf32>
            return %0 : tensor<6xf32>
          }
        }
        """
        
        module = ir.Module.parse(mrt_ir, ctx)
        print("   ✅ MRT IR 解析成功")
        print(f"   ℹ️  Module:\n{module}")
    except Exception as e:
        print(f"   ❌ MRT IR 解析失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    return True


def main():
    """运行所有测试"""
    print("=" * 70)
    print("🧪 mopt StableHLO 和 MRT 方言测试")
    print("=" * 70)
    
    tests = [
        test_basic_import,
        test_context_and_register_stablehlo,
        test_parse_stablehlo_ir,
        test_parse_mrt_ir,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            if test():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"   💥 测试崩溃: {e}")
            failed += 1
    
    print("\n" + "=" * 70)
    print(f"📊 测试结果: {passed} 通过, {failed} 失败")
    print("=" * 70)
    
    if failed == 0:
        print("🎉 所有测试通过！StableHLO 和 MRT 方言工作正常！")
        return 0
    else:
        print("⚠️  部分测试失败，请检查以下内容:")
        print("   1. mopt 是否正确编译（python -m build --wheel --no-isolation）")
        print("   2. mopt 是否正确安装（pip install --force-reinstall dist/mopt-*.whl）")
        print("   3. StableHLO 源码是否存在（third_party/torch-mlir/externals/stablehlo）")
        return 1


if __name__ == "__main__":
    exit(main())

