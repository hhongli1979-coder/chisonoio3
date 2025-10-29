"""
vLLM V0 架构 Beam Search 整合测试
支持自动化验证和 CI/CD 集成，包含KV cache对齐测试
"""
import sys
import vllm_mindspore
from beam_test import run_comprehensive_beam_tests


if __name__ == "__main__":
    print("🚀 Starting V0 Architecture Beam Search Tests")
    print("=" * 60)

    # 运行完整测试套件
    all_passed = run_comprehensive_beam_tests(
        model_path="/home/ma-user/work/Qwen2.5-7B-Instruct",
        use_v1=False,  # V0 架构
        max_num_seqs=4,
        max_model_len=1024,
        gpu_memory_utilization=0.7,
    )

    print(f"\n🏁 V0 Architecture Test Result: {'PASSED' if all_passed else 'FAILED'}")

    # CI/CD 支持：通过退出码表示测试结果
    sys.exit(0 if all_passed else 1)
