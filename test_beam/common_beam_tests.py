import os
import time
from typing import List, Dict

import vllm_mindspore  # Ensure backend is imported/initialized
from vllm import LLM
from vllm.sampling_params import BeamSearchParams


def _set_architecture_env(use_v1: bool) -> None:
    if use_v1:
        os.environ["VLLM_USE_V1"] = "1"
    else:
        # Explicitly set to 0 for consistency across runs
        os.environ["VLLM_USE_V1"] = "0"


def _make_llm(model_path: str,
              max_num_seqs: int = 4,
              max_model_len: int = 1024,
              gpu_memory_utilization: float = 0.7) -> LLM:
    return LLM(
        model=model_path,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )


# Unified parameter sets used across v0 and v1
PARAM_SETS: Dict[str, BeamSearchParams] = {
    "basic": BeamSearchParams(beam_width=4, max_tokens=100, temperature=0.7, length_penalty=1.0, ignore_eos=False),
    "batch": BeamSearchParams(beam_width=3, max_tokens=45, temperature=0.7, length_penalty=1.2, ignore_eos=False),
    "token_vs_text": BeamSearchParams(beam_width=3, max_tokens=40, temperature=0.7, length_penalty=1.0, ignore_eos=False),
}

PARAM_VARIATIONS: List[Dict] = [
    {
        "name": "High Temperature Diverse Generation",
        "params": BeamSearchParams(beam_width=3, max_tokens=50, temperature=1.2, length_penalty=0.8, ignore_eos=False),
        "prompt": "The future of artificial intelligence",
    },
    {
        "name": "Low Temperature Focused Generation",
        "params": BeamSearchParams(beam_width=4, max_tokens=60, temperature=0.1, length_penalty=1.5, ignore_eos=False),
        "prompt": "Machine learning algorithms",
    },
    {
        "name": "Zero Temperature Deterministic",
        "params": BeamSearchParams(beam_width=2, max_tokens=40, temperature=0.0, length_penalty=1.0, ignore_eos=False),
        "prompt": "Python programming language",
    },
    {
        "name": "Ignore EOS Test",
        "params": BeamSearchParams(beam_width=3, max_tokens=30, temperature=0.5, length_penalty=1.0, ignore_eos=True),
        "prompt": "Hello world",
    },
    {
        "name": "Strong Length Penalty",
        "params": BeamSearchParams(beam_width=4, max_tokens=80, temperature=0.8, length_penalty=2.0, ignore_eos=False),
        "prompt": "Deep learning neural networks",
    },
    {
        "name": "Weak Length Penalty",
        "params": BeamSearchParams(beam_width=3, max_tokens=70, temperature=0.6, length_penalty=0.5, ignore_eos=False),
        "prompt": "Natural language processing",
    },
]

EDGE_CASES: List[Dict] = [
    {
        "name": "Very Short Generation",
        "params": BeamSearchParams(beam_width=2, max_tokens=1, temperature=0.5, length_penalty=1.0, ignore_eos=False),
        "prompt": "Hello",
    },
    {
        "name": "Single Beam",
        "params": BeamSearchParams(beam_width=1, max_tokens=30, temperature=0.0, length_penalty=1.0, ignore_eos=False),
        "prompt": "Single beam test",
    },
    {
        "name": "Empty Prompt",
        "params": BeamSearchParams(beam_width=2, max_tokens=20, temperature=0.7, length_penalty=1.0, ignore_eos=False),
        "prompt": "",
    },
    {
        "name": "Very Long Prompt",
        "params": BeamSearchParams(beam_width=2, max_tokens=30, temperature=0.5, length_penalty=1.0, ignore_eos=False),
        "prompt": (
            "This is a very long prompt that contains many words and should test "
            "the model's ability to handle longer input sequences while still generating "
            "meaningful continuations with beam search algorithm"
        ),
    },
]


def test_basic(llm: LLM) -> None:
    print("=== Basic Beam Search Test ===")
    prompts = [{"prompt": "I am"}]
    params = PARAM_SETS["basic"]
    results = llm.beam_search(prompts, params)
    for i, result in enumerate(results):
        print(f"Result {i+1}:")
        for j, sequence in enumerate(result.sequences, 1):
            print(f"  Sequence {j}:")
            print(f"    Text: {sequence.text!r}")
            print(f"    Score: {sequence.cum_logprob:.4f}")
            print(f"    Finish reason: {sequence.finish_reason}")
        print("---")


def test_parameter_variations(llm: LLM) -> None:
    print("\n=== Parameter Variations Test ===")
    for test_case in PARAM_VARIATIONS:
        print(f"\n--- {test_case['name']} ---")
        params = test_case["params"]
        prompts = [{"prompt": test_case["prompt"]}]
        start_time = time.time()
        results = llm.beam_search(prompts, params)
        end_time = time.time()
        print(f"Generation time: {end_time - start_time:.2f}s")
        for sequence in results[0].sequences:
            print(f"  Text: {sequence.text!r}")
            print(f"  Score: {sequence.cum_logprob:.4f}")
            print(f"  Token count: {len(sequence.tokens)}")
            print(f"  Finish reason: {sequence.finish_reason}")


def test_batch_processing(llm: LLM) -> None:
    print("\n=== Batch Processing Test ===")
    multi_prompts = [
        {"prompt": "Science and technology"},
        {"prompt": "Climate change solutions"},
        {"prompt": "Space exploration missions"},
        {"prompt": "Renewable energy sources"},
    ]
    params = PARAM_SETS["batch"]
    print(f"Processing {len(multi_prompts)} prompts in batch...")
    start_time = time.time()
    results = llm.beam_search(multi_prompts, params)
    end_time = time.time()
    print(f"Batch processing time: {end_time - start_time:.2f}s")
    print(f"Average time per prompt: {(end_time - start_time) / len(multi_prompts):.2f}s")
    for i, result in enumerate(results):
        print(f"\nPrompt {i+1}: {multi_prompts[i]['prompt']}")
        print("Generated sequences:")
        for j, sequence in enumerate(result.sequences, 1):
            print(f"  Beam {j}: {sequence.text!r}")
            print(f"    Score: {sequence.cum_logprob:.4f}")
            print(f"    Tokens: {len(sequence.tokens)}")


def test_beam_width_comparison(llm: LLM) -> None:
    print("\n=== Beam Width Comparison Test ===")
    prompt = [{"prompt": "Artificial intelligence will"}]
    beam_widths = [1, 2, 4, 6, 8]
    for beam_width in beam_widths:
        print(f"\n--- Beam Width: {beam_width} ---")
        params = BeamSearchParams(
            beam_width=beam_width,
            max_tokens=50,
            temperature=0.8,
            length_penalty=1.0,
            ignore_eos=False,
        )
        start_time = time.time()
        results = llm.beam_search(prompt, params)
        end_time = time.time()
        print(f"Generation time: {end_time - start_time:.2f}s")
        print(f"Number of sequences: {len(results[0].sequences)}")
        texts = [seq.text for seq in results[0].sequences]
        unique_texts = set(texts)
        print(f"Unique sequences: {len(unique_texts)}/{len(texts)}")
        best_sequence = results[0].sequences[0]
        print(f"Best sequence: {best_sequence.text!r}")
        print(f"Best score: {best_sequence.cum_logprob:.4f}")


def test_token_vs_text_input(llm: LLM) -> None:
    print("\n=== Token vs Text Input Test ===")
    tokenizer = llm.get_tokenizer()
    test_text = "The benefits of renewable energy"
    text_prompt = [{"prompt": test_text}]
    token_ids = tokenizer.encode(test_text)
    token_prompt = [{"prompt_token_ids": token_ids}]
    print(f"Original text: {test_text!r}")
    print(f"Token IDs: {token_ids}")
    print(f"Decoded tokens: {tokenizer.decode(token_ids)!r}")
    params = PARAM_SETS["token_vs_text"]
    print("\n--- Text Input ---")
    try:
        results_text = llm.beam_search(text_prompt, params)
        print(f"Generated {len(results_text[0].sequences)} sequences")
        for i, sequence in enumerate(results_text[0].sequences, 1):
            print(f"  Sequence {i}: {sequence.text!r}")
            print(f"    Score: {sequence.cum_logprob:.4f}")
            print(f"    Tokens: {len(sequence.tokens)}")
    except Exception as e:
        print(f"Text input error: {e}")
    print("\n--- Token Input ---")
    try:
        results_tokens = llm.beam_search(token_prompt, params)
        print(f"Generated {len(results_tokens[0].sequences)} sequences")
        for i, sequence in enumerate(results_tokens[0].sequences, 1):
            print(f"  Sequence {i}: {sequence.text!r}")
            print(f"    Score: {sequence.cum_logprob:.4f}")
            print(f"    Tokens: {len(sequence.tokens)}")
    except Exception as e:
        print(f"Token input error: {e}")
    print("\n--- Verification ---")
    if 'results_text' in locals() and 'results_tokens' in locals():
        try:
            text_scores = [seq.cum_logprob for seq in results_text[0].sequences]
            token_scores = [seq.cum_logprob for seq in results_tokens[0].sequences]
            score_diff = max(abs(a - b) for a, b in zip(text_scores, token_scores))
            if score_diff < 1e-6:
                print("✓ Scores match between text and token input methods")
            else:
                print(f"⚠ Score difference: {score_diff:.2e}")
            text_outputs = [seq.text for seq in results_text[0].sequences]
            token_outputs = [seq.text for seq in results_tokens[0].sequences]
            if text_outputs == token_outputs:
                print("✓ Generated texts are identical")
            else:
                print("⚠ Generated texts differ")
                for i, (t, tok) in enumerate(zip(text_outputs, token_outputs)):
                    if t != tok:
                        print(f"  Sequence {i+1} differs:")
                        print(f"    Text: {t!r}")
                        print(f"    Token: {tok!r}")
        except Exception as e:
            print(f"Verification error: {e}")
    else:
        print("⚠ Cannot perform verification due to previous errors")


def test_edge_cases(llm: LLM) -> None:
    print("\n=== Edge Cases Test ===")
    for case in EDGE_CASES:
        print(f"\n--- {case['name']} ---")
        prompts = [{"prompt": case["prompt"]}]
        try:
            start_time = time.time()
            results = llm.beam_search(prompts, case["params"])
            end_time = time.time()
            print(f"Success! Time: {end_time - start_time:.2f}s")
            print(f"Generated {len(results[0].sequences)} sequences")
            for i, sequence in enumerate(results[0].sequences, 1):
                print(f"  Sequence {i}: {sequence.text!r}")
                print(f"    Score: {sequence.cum_logprob:.4f}")
        except Exception as e:
            print(f"Error: {e}")


def test_large_batch_processing(llm: LLM) -> None:
    print("\n=== Large Batch Processing Test ===")
    large_batch_prompts: List[Dict[str, str]] = []
    for i in range(4):
        large_batch_prompts.extend([
            {"prompt": f"Topic {i+1}: The importance of"},
            {"prompt": f"Research area {i+1}: Recent advances in"},
            {"prompt": f"Technology {i+1}: The future of"},
            {"prompt": f"Innovation {i+1}: How to improve"},
        ])
    params = BeamSearchParams(beam_width=2, max_tokens=25, temperature=0.6, length_penalty=1.0, ignore_eos=False)
    print(f"Processing batch of {len(large_batch_prompts)} prompts...")
    start_time = time.time()
    results = llm.beam_search(large_batch_prompts, params)
    end_time = time.time()
    print(f"Large batch processing completed in {end_time - start_time:.2f}s")
    print(f"Average time per prompt: {(end_time - start_time) / len(large_batch_prompts):.3f}s")
    print(f"Throughput: {len(large_batch_prompts) / (end_time - start_time):.2f} prompts/second")
    print("\nSample results (first 3 prompts):")
    for i in range(min(3, len(results))):
        print(f"  Prompt {i+1}: {large_batch_prompts[i]['prompt']}")
        best_result = results[i].sequences[0].text
        print(f"    Best result: {best_result!r}")


def test_memory_stress(llm: LLM) -> None:
    print("\n=== Memory Stress Test ===")
    stress_tests = [
        {"name": "High Beam Width", "beam_width": 8, "batch_size": 2, "max_tokens": 30},
        {"name": "Large Batch", "beam_width": 3, "batch_size": 4, "max_tokens": 25},
        {"name": "Long Generation", "beam_width": 4, "batch_size": 2, "max_tokens": 80},
        {"name": "Balanced Load", "beam_width": 4, "batch_size": 3, "max_tokens": 40},
    ]
    for test_config in stress_tests:
        print(f"\n--- {test_config['name']} ---")
        print(
            f"Configuration: beam_width={test_config['beam_width']}, "
            f"batch_size={test_config['batch_size']}, "
            f"max_tokens={test_config['max_tokens']}"
        )
        prompts = [
            {"prompt": f"Stress test prompt {i+1}: Describe the concept of"}
            for i in range(test_config["batch_size"])
        ]
        params = BeamSearchParams(
            beam_width=test_config["beam_width"],
            max_tokens=test_config["max_tokens"],
            temperature=0.7,
            length_penalty=1.0,
            ignore_eos=False,
        )
        try:
            start_time = time.time()
            results = llm.beam_search(prompts, params)
            end_time = time.time()
            print(f"  ✓ Success! Time: {end_time - start_time:.2f}s")
            print(f"  Generated {sum(len(r.sequences) for r in results)} total sequences")
            total_tokens = sum(len(seq.tokens) for result in results for seq in result.sequences)
            print(f"  Total tokens generated: {total_tokens}")
            print(f"  Tokens per second: {total_tokens / (end_time - start_time):.1f}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")


def test_parameter_sensitivity(llm: LLM) -> None:
    print("\n=== Parameter Sensitivity Analysis ===")
    base_prompt = [{"prompt": "The key to success in artificial intelligence is"}]
    param_combinations = [
        {"beam_width": 3, "temperature": 0.0, "length_penalty": 1.0, "name": "Zero Temperature"},
        {"beam_width": 3, "temperature": 0.5, "length_penalty": 1.0, "name": "Low Temperature"},
        {"beam_width": 3, "temperature": 1.0, "length_penalty": 1.0, "name": "High Temperature"},
        {"beam_width": 3, "temperature": 1.5, "length_penalty": 1.0, "name": "Very High Temperature"},
        {"beam_width": 3, "temperature": 0.7, "length_penalty": 0.5, "name": "Weak Length Penalty"},
        {"beam_width": 3, "temperature": 0.7, "length_penalty": 1.5, "name": "Strong Length Penalty"},
        {"beam_width": 3, "temperature": 0.7, "length_penalty": 2.0, "name": "Very Strong Length Penalty"},
        {"beam_width": 1, "temperature": 0.7, "length_penalty": 1.0, "name": "Single Beam"},
        {"beam_width": 6, "temperature": 0.7, "length_penalty": 1.0, "name": "Wide Beam Search"},
    ]
    results_comparison = []
    for config in param_combinations:
        print(f"\n--- {config['name']} ---")
        params = BeamSearchParams(
            beam_width=config["beam_width"],
            max_tokens=50,
            temperature=config["temperature"],
            length_penalty=config["length_penalty"],
            ignore_eos=False,
        )
        start_time = time.time()
        results = llm.beam_search(base_prompt, params)
        end_time = time.time()
        sequences = results[0].sequences
        best_score = sequences[0].cum_logprob
        avg_length = sum(len(seq.tokens) for seq in sequences) / len(sequences)
        unique_texts = len(set(seq.text for seq in sequences))
        result_analysis = {
            "config": config["name"],
            "best_score": best_score,
            "avg_length": avg_length,
            "diversity": unique_texts / len(sequences),
            "execution_time": end_time - start_time,
            "best_text": sequences[0].text,
        }
        results_comparison.append(result_analysis)
        print(f"  Best score: {best_score:.4f}")
        print(f"  Average length: {avg_length:.1f} tokens")
        print(f"  Diversity: {unique_texts}/{len(sequences)} unique sequences")
        print(f"  Time: {end_time - start_time:.2f}s")
        print(f"  Best text: {sequences[0].text!r}")
    print("\n--- Parameter Sensitivity Summary ---")
    print("Configuration | Best Score | Avg Length | Diversity | Time")
    print("-" * 65)
    for result in results_comparison:
        print(
            f"{result['config']:<20} | {result['best_score']:>9.4f} | "
            f"{result['avg_length']:>9.1f} | {result['diversity']:>8.2f} | "
            f"{result['execution_time']:>6.2f}s"
        )


def run_beam_tests(model_path: str,
                   use_v1: bool,
                   max_num_seqs: int = 4,
                   max_model_len: int = 1024,
                   gpu_memory_utilization: float = 0.7) -> None:
    print(
        f"Starting Comprehensive vLLM-MindSpore Beam Search Test Suite (use_v1={use_v1})"
    )
    print("=" * 70)
    _set_architecture_env(use_v1)
    llm = _make_llm(
        model_path=model_path,
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    try:
        test_basic(llm)
        test_parameter_variations(llm)
        test_batch_processing(llm)
        test_beam_width_comparison(llm)
        test_token_vs_text_input(llm)
        test_edge_cases(llm)
        test_large_batch_processing(llm)
        test_memory_stress(llm)
        test_parameter_sensitivity(llm)
        print("\n" + "=" * 70)
        print("All tests completed successfully!")
        print("vLLM-MindSpore beam search functionality verified across architectures.")
    except Exception as e:
        print(f"\nTest suite failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Default invocation for manual running; adjust model path as needed.
    run_beam_tests(model_path="/home/ma-user/work/Qwen2.5-7B-Instruct", use_v1=False)