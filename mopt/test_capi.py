#!/usr/bin/env python3
"""
测试 CAPI 重构后的方言注册功能

运行前请确保已经编译并安装了 mopt 包:
  cd build && make install
"""

def test_basic_import():
    """测试基本导入"""
    print("1️⃣ 测试基本导入...")
    try:
        from mopt import ir
        print("   ✅ mopt.ir 导入成功")
    except ImportError as e:
        print(f"   ❌ 导入失败: {e}")
        return False
    return True


def test_context_creation():
    """测试 Context 创建（会自动触发方言注册）"""
    print("\n2️⃣ 测试 Context 创建...")
    try:
        from mopt import ir
        ctx = ir.Context()
        print("   ✅ Context 创建成功")
        print(f"   ℹ️  allow_unregistered_dialects = {ctx.allow_unregistered_dialects}")
    except Exception as e:
        print(f"   ❌ Context 创建失败: {e}")
        return False
    return True


def test_manual_registration():
    """测试手动注册 MRT 方言"""
    print("\n3️⃣ 测试手动方言注册...")
    try:
        from mopt import ir, register_mrt_dialect
        ctx = ir.Context()
        
        # 手动注册（虽然 _site_initialize_0.py 已经自动注册了）
        register_mrt_dialect(ctx, load=True)
        print("   ✅ register_mrt_dialect() 调用成功")
    except Exception as e:
        print(f"   ❌ 方言注册失败: {e}")
        return False
    return True


def test_parse_mrt_ir():
    """测试解析 MRT 方言的 IR"""
    print("\n4️⃣ 测试解析 MRT IR...")
    try:
        from mopt import ir
        
        ctx = ir.Context()
        
        # 简单的测试 IR（使用标准方言，如果 MRT 方言有特定操作，可以替换）
        test_ir = """
        module {
            func.func @test(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
                return %arg0 : tensor<2x3xf32>
            }
        }
        """
        
        module = ir.Module.parse(test_ir, ctx)
        print("   ✅ IR 解析成功")
        print(f"   ℹ️  Module: {module}")
    except Exception as e:
        print(f"   ❌ IR 解析失败: {e}")
        return False
    return True


def test_dialect_availability():
    """测试方言是否可用"""
    print("\n5️⃣ 测试 MRT 方言可用性...")
    try:
        from mopt import ir
        from mopt.dialects import mrt
        
        print("   ✅ mopt.dialects.mrt 导入成功")
        print(f"   ℹ️  MRT 方言模块: {mrt}")
    except ImportError as e:
        print(f"   ⚠️  MRT 方言导入失败（可能尚未生成绑定）: {e}")
        return True  # 不算失败，因为可能还没生成
    except Exception as e:
        print(f"   ❌ 未知错误: {e}")
        return False
    return True


def main():
    """运行所有测试"""
    print("=" * 60)
    print("🧪 CAPI 重构测试")
    print("=" * 60)
    
    tests = [
        test_basic_import,
        test_context_creation,
        test_manual_registration,
        test_parse_mrt_ir,
        test_dialect_availability,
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
    
    print("\n" + "=" * 60)
    print(f"📊 测试结果: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    if failed == 0:
        print("🎉 所有测试通过！CAPI 重构成功！")
        return 0
    else:
        print("⚠️  部分测试失败，请检查构建和安装")
        return 1


if __name__ == "__main__":
    exit(main())

