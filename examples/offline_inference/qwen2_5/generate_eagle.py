# SPDX-License-Identifier: Apache-2.0

# Copyright 2025 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Example of using EAGLE speculative decoding with Qwen2.5 model.

This example demonstrates how to use EAGLE (or EAGLE3) speculative decoding
to accelerate inference with Qwen2.5 models on MindSpore backend.

Usage:
    # Basic EAGLE usage
    python examples/offline_inference/qwen2_5/generate_eagle.py \\
        --model Qwen/Qwen2.5-7B-Instruct \\
        --draft-model [path-to-eagle-draft-model]
    
    # EAGLE3 usage (if available)
    python examples/offline_inference/qwen2_5/generate_eagle.py \\
        --model Qwen/Qwen2.5-7B-Instruct \\
        --draft-model [path-to-eagle-draft-model] \\
        --speculative-method eagle3

Note: You need to prepare an EAGLE draft model for the target model.
Please refer to the EAGLE paper for how to train draft models.
"""

import argparse
import time
from typing import List

# ✅ CRITICAL: Import vllm_mindspore FIRST to enable MindSpore backend
import vllm_mindspore  # noqa: F401

from vllm import LLM, SamplingParams


def run_inference(
    model_path: str,
    draft_model_path: str,
    speculative_method: str = "eagle",
    prompts: List[str] = None,
    max_tokens: int = 256,
):
    """
    Run inference with EAGLE speculative decoding.
    
    Args:
        model_path: Path to the target model (Qwen2.5).
        draft_model_path: Path to the EAGLE draft model.
        speculative_method: Speculative decoding method ("eagle" or "eagle3").
        prompts: List of input prompts. If None, use default prompts.
        max_tokens: Maximum number of tokens to generate.
    """
    if prompts is None:
        prompts = [
            "你好，请介绍一下人工智能的发展历程。",
            "What is the capital of France?",
            "解释一下量子计算的基本原理。",
        ]

    print("模型路径:", model_path)
    print("草稿模型路径:", draft_model_path)
    print("推测方法:", speculative_method)
    print("-" * 80)

    # Configure speculative decoding
    speculative_config = {
        "method": speculative_method,
        "draft_model": draft_model_path,
    }

    # Initialize LLM with EAGLE
    llm = LLM(
        model=model_path,
        speculative_config=speculative_config,
        trust_remote_code=True,
        max_model_len=2048,
        # Note: Currently using V0 spec_decode architecture
        # V1 EAGLE support is under development
    )

    # Set sampling parameters
    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        max_tokens=max_tokens,
    )

    print(f"\n开始推理 (共 {len(prompts)} 个提示)...")
    print("=" * 80)

    # Measure inference time
    start_time = time.time()
    
    # Generate outputs
    outputs = llm.generate(prompts, sampling_params)
    
    end_time = time.time()
    elapsed_time = end_time - start_time

    # Print results
    print(f"\n推理完成! 总耗时: {elapsed_time:.2f}秒")
    print("=" * 80)
    
    for i, output in enumerate(outputs):
        prompt = output.prompt
        generated_text = output.outputs[0].text
        
        print(f"\n提示 {i + 1}:")
        print(f"输入: {prompt}")
        print(f"输出: {generated_text}")
        print("-" * 80)

    # Calculate statistics
    total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    throughput = total_tokens / elapsed_time
    
    print(f"\n性能统计:")
    print(f"  总生成tokens: {total_tokens}")
    print(f"  吞吐量: {throughput:.2f} tokens/s")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="使用EAGLE推测解码进行Qwen2.5模型推理"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="目标模型路径",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        required=True,
        help="EAGLE草稿模型路径",
    )
    parser.add_argument(
        "--speculative-method",
        type=str,
        default="eagle",
        choices=["eagle", "eagle3"],
        help="推测解码方法",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="最大生成tokens数",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        action="append",
        help="自定义提示(可多次使用)",
    )

    args = parser.parse_args()

    # Run inference
    run_inference(
        model_path=args.model,
        draft_model_path=args.draft_model,
        speculative_method=args.speculative_method,
        prompts=args.prompt,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
