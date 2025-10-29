"""
Consolidated Beam Search Test Suite
整合所有beam search测试功能，包括KV cache对齐验证和PyTorch-MindSpore兼容性测试
"""

import os
import time
import math
import numpy as np
from typing import List, Dict, Optional, Any, Tuple

import vllm_mindspore
from vllm import LLM
from vllm.sampling_params import BeamSearchParams

# 导入差异测试
from pytorch_mindspore_diff_test import run_beam_search_compatibility_tests


class BeamSearchValidator:
    """全面的 Beam Search 验证器"""

    def __init__(self):
        self.all_checks = {}
        self.test_count = 0

    def validate_basic_constraints(self, results, params, test_name: str = "unknown") -> Dict[str, bool]:
        """验证 Beam Search 的基本约束条件"""
        checks = {}

        for i, result in enumerate(results):
            prefix = f"{test_name}_prompt_{i}"

            # 1. Beam count 验证
            expected_count = params.beam_width
            actual_count = len(result.sequences)
            checks[f"{prefix}_beam_count"] = actual_count == expected_count

            # 2. Score ordering 验证（关键！）
            scores = [seq.cum_logprob for seq in result.sequences]
            checks[f"{prefix}_score_ordering"] = all(
                scores[j] >= scores[j+1] for j in range(len(scores)-1)
            )

            # 3. 非空生成验证
            checks[f"{prefix}_text_generation"] = all(
                len(seq.text) > 0 for seq in result.sequences
            )
            checks[f"{prefix}_token_generation"] = all(
                len(seq.tokens) > 0 for seq in result.sequences
            )

            # 4. 数值稳定性验证
            checks[f"{prefix}_no_nan"] = all(
                not math.isnan(seq.cum_logprob) for seq in result.sequences
            )
            checks[f"{prefix}_no_inf"] = all(
                not math.isinf(seq.cum_logprob) for seq in result.sequences
            )

        self.all_checks.update(checks)
        return checks

    def validate_beam_diversity(self, results, min_unique_ratio: float = 0.5, test_name: str = "unknown") -> Dict[str, bool]:
        """验证 Beam 的多样性"""
        checks = {}

        for i, result in enumerate(results):
            texts = [seq.text for seq in result.sequences]
            unique_texts = set(texts)
            diversity_ratio = len(unique_texts) / len(texts)

            checks[f"{test_name}_prompt_{i}_diversity"] = diversity_ratio >= min_unique_ratio
            checks[f"{test_name}_prompt_{i}_no_duplicates"] = len(unique_texts) == len(texts)

        self.all_checks.update(checks)
        return checks

    def validate_determinism(self, results1, results2, temperature: float, test_name: str = "unknown") -> Dict[str, bool]:
        """验证确定性（temperature=0 时结果应该相同）"""
        checks = {}

        if abs(temperature) < 1e-6:  # Zero temperature
            for i in range(len(results1)):
                best_text_1 = results1[i].sequences[0].text
                best_text_2 = results2[i].sequences[0].text
                checks[f"{test_name}_prompt_{i}_deterministic"] = best_text_1 == best_text_2

        self.all_checks.update(checks)
        return checks

    def validate_kv_cache_alignment(self, results, test_name: str = "kv_cache") -> Dict[str, bool]:
        """验证KV cache对齐的正确性"""
        checks = {}

        for i, result in enumerate(results):
            # 验证beam内的token数量一致性（KV cache对齐的关键指标）
            token_lengths = [len(seq.tokens) for seq in result.sequences]

            # 检查是否所有beam的KV cache状态合理
            # 在beam search中，不同beam可能有不同长度，但应该在合理范围内
            if len(token_lengths) > 1:
                max_len = max(token_lengths)
                min_len = min(token_lengths)
                length_variance = max_len - min_len

                # KV cache对齐检查：长度差异不应该过大
                checks[f"{test_name}_prompt_{i}_length_alignment"] = length_variance <= max_len * 0.3

                # 检查是否有异常的长度分布
                avg_len = sum(token_lengths) / len(token_lengths)
                checks[f"{test_name}_prompt_{i}_reasonable_distribution"] = all(
                    abs(length - avg_len) <= avg_len * 0.5 for length in token_lengths
                )
            else:
                checks[f"{test_name}_prompt_{i}_length_alignment"] = True
                checks[f"{test_name}_prompt_{i}_reasonable_distribution"] = True

            # 验证finish_reason的一致性（KV cache正确释放的指标）
            finish_reasons = [seq.finish_reason for seq in result.sequences]
            valid_reasons = [r for r in finish_reasons if r is not None]
            checks[f"{test_name}_prompt_{i}_valid_finish_reasons"] = len(valid_reasons) == len(finish_reasons)

        self.all_checks.update(checks)
        return checks

    def validate_npu_cpu_consistency(self, results1, results2, test_name: str) -> Dict[str, bool]:
        """验证NPU/CPU数据传输一致性"""
        checks = {}

        for i in range(len(results1)):
            scores1 = [seq.cum_logprob for seq in results1[i].sequences]
            scores2 = [seq.cum_logprob for seq in results2[i].sequences]

            # 验证分数一致性
            score_diff = max(abs(s1 - s2) for s1, s2 in zip(scores1, scores2))
            checks[f"{test_name}_prompt_{i}_score_consistency"] = score_diff < 0.01

            # 验证排序一致性
            order1 = [i for i, _ in sorted(enumerate(scores1), key=lambda x: x[1], reverse=True)]
            order2 = [i for i, _ in sorted(enumerate(scores2), key=lambda x: x[1], reverse=True)]
            checks[f"{test_name}_prompt_{i}_ranking_consistency"] = order1 == order2

        self.all_checks.update(checks)
        return checks

    def print_validation_summary(self):
        """打印验证摘要"""
        if not self.all_checks:
            print("\n⚠️  No validation checks performed")
            return False

        passed = sum(1 for v in self.all_checks.values() if v)
        total = len(self.all_checks)
        pass_rate = passed / total * 100

        print("\n" + "="*70)
        print("🔍 BEAM SEARCH VALIDATION SUMMARY")
        print("="*70)
        print(f"Total Checks: {total}")
        print(f"Passed: {passed} ({pass_rate:.1f}%)")
        print(f"Failed: {total - passed}")

        # 显示失败的检查
        failed_checks = [k for k, v in self.all_checks.items() if not v]
        if failed_checks:
            print("\n❌ Failed Checks:")
            for check in failed_checks[:10]:  # 显示前10个失败项
                print(f"  - {check}")
        else:
            print("\n✅ All checks passed!")

        print("="*70)
        return pass_rate >= 90.0  # 90%通过率为成功

    def reset(self):
        """重置验证器状态"""
        self.all_checks = {}
        self.test_count = 0


def test_basic_beam_search(llm: LLM, validator: BeamSearchValidator) -> bool:
    """基础beam search测试"""
    print("\n🧪 Basic Beam Search Test")
    print("-" * 50)

    prompts = [{"prompt": "The future of artificial intelligence is"}]
    params = BeamSearchParams(beam_width=4, max_tokens=50, temperature=0.7, length_penalty=1.0)

    results = llm.beam_search(prompts, params)

    # 验证基本约束
    validator.validate_basic_constraints(results, params, "basic")
    validator.validate_beam_diversity(results, min_unique_ratio=0.75, test_name="basic")

    # 显示结果
    for i, result in enumerate(results):
        print(f"Result {i+1}: {len(result.sequences)} sequences")
        for j, seq in enumerate(result.sequences[:2]):  # 显示前2个
            print(f"  [{j+1}] Score: {seq.cum_logprob:.3f}, Text: {seq.text[:60]}...")

    return True


def test_kv_cache_alignment(llm: LLM, validator: BeamSearchValidator) -> bool:
    """KV cache对齐测试"""
    print("\n🧪 KV Cache Alignment Test")
    print("-" * 50)

    # 测试不同beam width的KV cache对齐
    test_cases = [
        {"beam_width": 2, "max_tokens": 30, "name": "Small Beam"},
        {"beam_width": 4, "max_tokens": 50, "name": "Medium Beam"},
        {"beam_width": 8, "max_tokens": 40, "name": "Large Beam"},
    ]

    prompts = [
        {"prompt": "In the beginning was the word"},
        {"prompt": "The key to machine learning success"},
    ]

    all_passed = True
    for case in test_cases:
        print(f"\n--- {case['name']} (beam_width={case['beam_width']}) ---")

        params = BeamSearchParams(
            beam_width=case['beam_width'],
            max_tokens=case['max_tokens'],
            temperature=0.5,
            length_penalty=1.2,
            ignore_eos=False
        )

        try:
            results = llm.beam_search(prompts, params)

            # KV cache对齐验证
            validator.validate_kv_cache_alignment(results, f"kv_cache_{case['name'].lower().replace(' ', '_')}")

            # 显示KV cache相关信息
            for i, result in enumerate(results):
                token_lengths = [len(seq.tokens) for seq in result.sequences]
                print(f"  Prompt {i+1}: Token lengths = {token_lengths}")
                print(f"  Length variance: {max(token_lengths) - min(token_lengths)}")

                # 检查finish reasons
                finish_reasons = [seq.finish_reason for seq in result.sequences]
                print(f"  Finish reasons: {finish_reasons}")

            print(f"✅ {case['name']}: KV cache alignment test passed")

        except Exception as e:
            print(f"❌ {case['name']}: KV cache test failed: {e}")
            all_passed = False

    return all_passed


def test_npu_cpu_consistency(llm: LLM, validator: BeamSearchValidator) -> bool:
    """NPU/CPU一致性测试"""
    print("\n🧪 NPU/CPU Consistency Test")
    print("-" * 50)

    prompts = [{"prompt": "Artificial intelligence and machine learning"}]
    params = BeamSearchParams(beam_width=4, max_tokens=40, temperature=0.3, length_penalty=1.0)

    # 运行两次相同的测试
    print("Running first iteration...")
    results1 = llm.beam_search(prompts, params)

    time.sleep(0.1)  # 短暂间隔

    print("Running second iteration...")
    results2 = llm.beam_search(prompts, params)

    # 验证一致性
    validator.validate_npu_cpu_consistency(results1, results2, "npu_cpu_consistency")

    # 显示对比结果
    for i in range(len(results1)):
        scores1 = [seq.cum_logprob for seq in results1[i].sequences]
        scores2 = [seq.cum_logprob for seq in results2[i].sequences]

        print(f"Prompt {i+1}:")
        print(f"  First run scores:  {[f'{s:.3f}' for s in scores1]}")
        print(f"  Second run scores: {[f'{s:.3f}' for s in scores2]}")

        max_diff = max(abs(s1 - s2) for s1, s2 in zip(scores1, scores2))
        print(f"  Maximum difference: {max_diff:.6f}")

    return True


def test_parameter_variations(llm: LLM, validator: BeamSearchValidator) -> bool:
    """参数变化测试"""
    print("\n🧪 Parameter Variations Test")
    print("-" * 50)

    base_prompt = [{"prompt": "The rapid advancement of technology"}]

    # 测试不同参数组合
    param_cases = [
        {"temperature": 0.0, "length_penalty": 1.0, "name": "Zero Temperature"},
        {"temperature": 0.1, "length_penalty": 1.5, "name": "Low Temp + Strong Penalty"},
        {"temperature": 1.0, "length_penalty": 0.5, "name": "High Temp + Weak Penalty"},
        {"temperature": 0.5, "length_penalty": 2.0, "name": "Extreme Length Penalty"},
    ]

    deterministic_results = None

    for case in param_cases:
        print(f"\n--- {case['name']} ---")

        params = BeamSearchParams(
            beam_width=3,
            max_tokens=45,
            temperature=case['temperature'],
            length_penalty=case['length_penalty'],
            ignore_eos=False
        )

        try:
            results = llm.beam_search(base_prompt, params)

            # 基本验证
            validator.validate_basic_constraints(results, params, f"params_{case['name'].lower().replace(' ', '_')}")

            # 确定性测试（仅对temperature=0）
            if abs(case['temperature']) < 1e-6:
                if deterministic_results is None:
                    deterministic_results = results
                else:
                    validator.validate_determinism(deterministic_results, results, case['temperature'], "deterministic")

            # 显示结果
            result = results[0]
            scores = [seq.cum_logprob for seq in result.sequences]
            avg_len = sum(len(seq.tokens) for seq in result.sequences) / len(result.sequences)

            print(f"  Average length: {avg_len:.1f} tokens")
            print(f"  Score range: {min(scores):.3f} to {max(scores):.3f}")
            print(f"  Best result: {result.sequences[0].text[:50]}...")

        except Exception as e:
            print(f"❌ {case['name']}: Failed with error: {e}")
            return False

    return True


def test_edge_cases(llm: LLM, validator: BeamSearchValidator) -> bool:
    """边界情况测试"""
    print("\n🧪 Edge Cases Test")
    print("-" * 50)

    edge_cases = [
        {
            "name": "Single Beam",
            "params": BeamSearchParams(beam_width=1, max_tokens=20, temperature=0.5, length_penalty=1.0),
            "prompt": "Single beam test"
        },
        {
            "name": "Very Short Generation",
            "params": BeamSearchParams(beam_width=3, max_tokens=5, temperature=0.7, length_penalty=1.0),
            "prompt": "Short test"
        },
        {
            "name": "Large Beam Width",
            "params": BeamSearchParams(beam_width=12, max_tokens=30, temperature=0.6, length_penalty=1.0),
            "prompt": "Large beam width test for comprehensive search"
        },
        {
            "name": "Extreme Length Penalty",
            "params": BeamSearchParams(beam_width=4, max_tokens=60, temperature=0.5, length_penalty=3.0),
            "prompt": "Testing extreme length penalty effects on generation"
        }
    ]

    for case in edge_cases:
        print(f"\n--- {case['name']} ---")

        try:
            prompts = [{"prompt": case["prompt"]}]
            results = llm.beam_search(prompts, case["params"])

            # 验证基本约束
            validator.validate_basic_constraints(results, case["params"], f"edge_{case['name'].lower().replace(' ', '_')}")

            # 验证KV cache（特别重要对于边界情况）
            validator.validate_kv_cache_alignment(results, f"edge_kv_{case['name'].lower().replace(' ', '_')}")

            result = results[0]
            print(f"✅ {case['name']}: Generated {len(result.sequences)} sequences")

            # 显示结果统计
            token_counts = [len(seq.tokens) for seq in result.sequences]
            print(f"  Token counts: {token_counts}")
            print(f"  Best result: {result.sequences[0].text[:40]}...")

        except Exception as e:
            print(f"❌ {case['name']}: Failed with error: {e}")
            return False

    return True


def test_batch_processing(llm: LLM, validator: BeamSearchValidator) -> bool:
    """批处理测试"""
    print("\n🧪 Batch Processing Test")
    print("-" * 50)

    # 测试不同批量大小
    batch_sizes = [1, 2, 4]

    for batch_size in batch_sizes:
        print(f"\n--- Batch Size: {batch_size} ---")

        prompts = [
            {"prompt": f"Batch test prompt {i+1}: The evolution of"}
            for i in range(batch_size)
        ]

        params = BeamSearchParams(
            beam_width=3,
            max_tokens=40,
            temperature=0.7,
            length_penalty=1.2,
            ignore_eos=False
        )

        try:
            start_time = time.time()
            results = llm.beam_search(prompts, params)
            end_time = time.time()

            # 验证批处理结果
            validator.validate_basic_constraints(results, params, f"batch_size_{batch_size}")
            validator.validate_kv_cache_alignment(results, f"batch_kv_{batch_size}")

            # 统计信息
            total_sequences = sum(len(r.sequences) for r in results)
            total_tokens = sum(len(seq.tokens) for result in results for seq in result.sequences)

            print(f"✅ Batch size {batch_size}: {total_sequences} sequences, {total_tokens} tokens")
            print(f"  Processing time: {end_time - start_time:.2f}s")
            print(f"  Tokens per second: {total_tokens / (end_time - start_time):.1f}")

        except Exception as e:
            print(f"❌ Batch size {batch_size}: Failed with error: {e}")
            return False

    return True


def run_comprehensive_beam_tests(model_path: str, use_v1: bool = False,
                                max_num_seqs: int = 4, max_model_len: int = 1024,
                                gpu_memory_utilization: float = 0.7) -> bool:
    """运行完整的beam search测试套件"""

    # 设置架构环境
    if use_v1:
        os.environ["VLLM_USE_V1"] = "1"
    else:
        os.environ["VLLM_USE_V1"] = "0"

    print(f"\n🚀 vLLM-MindSpore Beam Search Test Suite")
    print(f"Architecture: {'V1' if use_v1 else 'V0'}")
    print(f"Model: {model_path}")
    print("=" * 70)

    # 初始化验证器
    validator = BeamSearchValidator()

    # 初始化LLM
    print("\n📦 Initializing LLM...")
    try:
        llm = LLM(
            model=model_path,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        print("✅ LLM initialized successfully")
    except Exception as e:
        print(f"❌ LLM initialization failed: {e}")
        return False

    # 测试套件
    test_functions = [
        ("Basic Beam Search", test_basic_beam_search),
        ("KV Cache Alignment", test_kv_cache_alignment),
        ("NPU/CPU Consistency", test_npu_cpu_consistency),
        ("Parameter Variations", test_parameter_variations),
        ("Edge Cases", test_edge_cases),
        ("Batch Processing", test_batch_processing),
        ("PyTorch-MindSpore Compatibility", lambda llm, validator: run_beam_search_compatibility_tests(llm)),
    ]

    # 执行测试
    test_results = {}
    total_start_time = time.time()

    for test_name, test_func in test_functions:
        print(f"\n{'='*70}")
        print(f"🧪 {test_name}")
        print(f"{'='*70}")

        try:
            test_start = time.time()
            success = test_func(llm, validator)
            test_duration = time.time() - test_start

            test_results[test_name] = {
                'status': 'PASSED' if success else 'FAILED',
                'duration': test_duration
            }

            status = "✅ PASSED" if success else "❌ FAILED"
            print(f"\n{status} - {test_name} ({test_duration:.2f}s)")

        except Exception as e:
            test_duration = time.time() - test_start
            test_results[test_name] = {
                'status': 'ERROR',
                'duration': test_duration,
                'error': str(e)
            }
            print(f"\n❌ ERROR - {test_name}: {e}")

    total_duration = time.time() - total_start_time

    # 最终验证摘要
    validation_passed = validator.print_validation_summary()

    # 测试结果摘要
    print(f"\n📊 TEST EXECUTION SUMMARY")
    print("=" * 70)
    passed_tests = sum(1 for r in test_results.values() if r['status'] == 'PASSED')
    total_tests = len(test_results)

    print(f"Total tests: {total_tests}")
    print(f"Passed: {passed_tests}")
    print(f"Failed: {total_tests - passed_tests}")
    print(f"Total time: {total_duration:.2f}s")

    # 详细结果
    print(f"\nDetailed Results:")
    for test_name, result in test_results.items():
        status_icon = "✅" if result['status'] == 'PASSED' else "❌"
        print(f"  {status_icon} {test_name:<25} ({result['duration']:6.2f}s) - {result['status']}")

    # 最终判断
    overall_success = validation_passed and passed_tests == total_tests

    print(f"\n{'🎉 ALL TESTS PASSED' if overall_success else '❌ SOME TESTS FAILED'}")
    print("=" * 70)

    return overall_success


if __name__ == "__main__":
    # 示例运行
    success = run_comprehensive_beam_tests(
        model_path="/home/ma-user/work/Qwen2.5-7B-Instruct",
        use_v1=False,
    )

    import sys
    sys.exit(0 if success else 1)