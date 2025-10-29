#!/usr/bin/env python3
"""测试 MLIR 方言注册是否正常工作的诊断脚本。

使用方法：
    # 普通模式
    python test_mlir_dialect.py
    
    # 调试模式（显示详细的库加载信息）
    MRT_DEBUG_MLIR_LOAD=1 python test_mlir_dialect.py
"""

import sys
import os

# 启用调试模式（可选）
# os.environ['MRT_DEBUG_MLIR_LOAD'] = '1'

def test_dialect_availability():
    """测试 stablehlo 方言是否可用"""
    print("=" * 60)
    print("测试 1: 检查 stablehlo 方言可用性")
    print("=" * 60)
    
    try:
        from mrt.torch._mlir_utils import check_dialect_availability
        
        result = check_dialect_availability("stablehlo")
        if result:
            print("✅ stablehlo 方言可用")
            return True
        else:
            print("❌ stablehlo 方言不可用")
            return False
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_parse_stablehlo_ir():
    """测试解析包含 stablehlo 操作的 IR"""
    print("\n" + "=" * 60)
    print("测试 2: 解析 stablehlo IR 文本")
    print("=" * 60)
    
    stablehlo_ir = """
    module {
      func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>) -> tensor<2x4xf32> {
        %0 = "stablehlo.dot"(%arg0, %arg1) : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
        return %0 : tensor<2x4xf32>
      }
    }
    """
    
    try:
        from mrt.torch._mlir_utils import parse_mlir_module_from_text
        
        print("尝试解析以下 IR:")
        print(stablehlo_ir)
        
        module = parse_mlir_module_from_text(stablehlo_ir)
        print("✅ 成功解析 stablehlo IR")
        print(f"   模块类型: {type(module)}")
        return True
    except Exception as e:
        print(f"❌ 解析失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_library_loading():
    """测试库加载状态"""
    print("\n" + "=" * 60)
    print("测试 3: 检查库加载状态")
    print("=" * 60)
    
    # 检查 torch_mlir 是否已加载
    if 'torch_mlir' in sys.modules:
        print("✅ torch_mlir 已加载")
    else:
        print("⚠️  torch_mlir 未加载")
    
    # 检查是否标记为已加载 LLVM 库
    if hasattr(sys, '_mopt_llvm_libs_loaded'):
        print("✅ MLIR 库加载标记已设置")
    else:
        print("⚠️  MLIR 库加载标记未设置")
    
    return True


def test_roundtrip():
    """测试完整的转换流程"""
    print("\n" + "=" * 60)
    print("测试 4: IR 文本往返转换")
    print("=" * 60)
    
    try:
        # 先导入 torch_mlir 来确保方言可用
        import torch_mlir
        print(f"✅ torch_mlir 版本: {torch_mlir.__version__ if hasattr(torch_mlir, '__version__') else 'unknown'}")
        
        from mrt.torch._mlir_utils import parse_mlir_module_from_text, mlir_module_to_text
        
        original_ir = """
        module {
          func.func @test(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> {
            %0 = "stablehlo.reshape"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
            return %0 : tensor<2x2xf32>
          }
        }
        """
        
        # 解析
        module = parse_mlir_module_from_text(original_ir)
        print("✅ 解析成功")
        
        # 转回文本
        text = mlir_module_to_text(module)
        print("✅ 序列化成功")
        print(f"   输出长度: {len(text)} 字符")
        
        # 再次解析验证
        module2 = parse_mlir_module_from_text(text)
        print("✅ 往返转换成功")
        
        return True
    except Exception as e:
        print(f"❌ 往返转换失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("MLIR 方言注册诊断工具")
    print("=" * 60)
    
    results = []
    
    # 运行所有测试
    results.append(("库加载状态", test_library_loading()))
    results.append(("方言可用性", test_dialect_availability()))
    results.append(("解析 stablehlo IR", test_parse_stablehlo_ir()))
    results.append(("往返转换", test_roundtrip()))
    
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
        print("🎉 所有测试通过！stablehlo 方言工作正常")
        print("=" * 60)
        print("\n提示：您现在可以使用转文本再解析的流程了")
        return 0
    else:
        print("⚠️  部分测试失败，请检查配置")
        print("=" * 60)
        print("\n排查建议：")
        print("1. 确保 torch_mlir 已正确安装: pip list | grep torch-mlir")
        print("2. 使用调试模式查看详细信息: MRT_DEBUG_MLIR_LOAD=1 python test_mlir_dialect.py")
        print("3. 检查 LLVM 版本兼容性")
        return 1


if __name__ == '__main__':
    sys.exit(main())

