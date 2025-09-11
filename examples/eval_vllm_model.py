import numpy as np
from contextlib import contextmanager
import vllm_mindspore
from vllm.transformers_utils.tokenizer import get_tokenizer
from vllm import config
from vllm.config import (
    VllmConfig,
    ModelConfig,
    CacheConfig,
    ParallelConfig,
    LoadConfig,
    DeviceConfig,
)
from vllm.distributed.parallel_state import (
    initialize_model_parallel,
    init_distributed_environment,
    destroy_distributed_environment,
    destroy_model_parallel,
)
from vllm.model_executor.model_loader import get_model
import mindspore as ms
from mindspore import nn, mint, Tensor, mutable, ops
from mindspore.common import dtype as mstype
from mindspore.ops import operations as P
from mindspore.communication import init, get_rank


@contextmanager
def distributed_context(parallel_config):
    try:
        # set mindspore jit config
        ms.set_context(jit_config={"jit_level": "O0", "infer_boost": "on"})

        # init mindspore distributed info
        init()

        # init vllm distributed config
        init_distributed_environment(
            world_size=parallel_config.tensor_parallel_size,
            rank=get_rank(),
            distributed_init_method="env://127.0.0.1:60000",
        )
        initialize_model_parallel(
            tensor_model_parallel_size=parallel_config.tensor_parallel_size,
            pipeline_model_parallel_size=parallel_config.pipeline_parallel_size,
        )
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def prepare_kvcaches(model_config, parallel_config, max_new_tokens):
    """prepare kvcaches"""
    head_size = model_config.get_head_size()
    num_kv_heads = model_config.get_num_kv_heads(parallel_config)
    # block_num, block_size(max_seq_len), num_key_value_heads, head_dim
    kv_cache_shape = (1, max_new_tokens, num_kv_heads, head_size)
    key_caches = []
    value_caches = []
    for _ in range(model_config.hf_config.num_hidden_layers):
        key_caches.append(mint.zeros(kv_cache_shape, dtype=ms.bfloat16))
        value_caches.append(mint.zeros(kv_cache_shape, dtype=ms.bfloat16))
    key_caches = mutable(key_caches)
    value_caches = mutable(value_caches)
    return key_caches, value_caches


def get_vllm_config(args):
    """new vllm_config from args"""
    device_config = DeviceConfig(device="auto")
    load_config = LoadConfig(download_dir=args.model)
    model_config = ModelConfig(
        model=args.model,
        tokenizer=args.model,
        task="auto",
        tokenizer_mode="auto",
        trust_remote_code=True,
        dtype="auto",
        seed=42,
    )
    print(f"model_config.hf_config: {model_config.hf_config}")
    cache_config = CacheConfig(
        block_size=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        swap_space=4,
        cache_dtype="auto",
    )
    parallel_config = ParallelConfig(tensor_parallel_size=args.tensor_parallel_size)
    vllm_config = VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=parallel_config,
        additional_config={"enable_high_precision": False, "is_only_model": False},
        load_config=load_config,
        device_config=device_config,
    )
    config._current_vllm_config = vllm_config
    return vllm_config


def generate(input_ids, key_caches, value_caches, max_seq_len, model, model_config):
    """generate token id"""
    input_ids = Tensor(np.array([input_ids]), dtype=ms.int64).reshape(1, -1)  # batch=1

    positions = Tensor(np.arange(input_ids.shape[1]), dtype=ms.int64)

    is_finished = False
    is_prefill = True
    seq_len = input_ids.shape[1]
    batch_valid_length = Tensor([seq_len], ms.int32)
    model_inputs = {}
    model_inputs["input_ids"] = input_ids
    model_inputs["positions"] = positions
    model_inputs["key_caches"] = key_caches
    model_inputs["value_caches"] = value_caches
    model_inputs["batch_valid_length"] = batch_valid_length
    model_inputs["slot_mapping"] = Tensor(
        np.arange(model_inputs["batch_valid_length"].numpy()), dtype=ms.int32
    )
    model_inputs["is_prefill"] = is_prefill

    output_ids = []
    while not is_finished:
        model.set_model_inputs(model_inputs["is_prefill"])
        query_lens = np.array([input_ids.shape[-1]], dtype=np.int32)
        model_inputs["attn_mask"] = model.casual_mask.gen_attention_mask(model_inputs["is_prefill"],
                                                                         model_inputs["positions"],
                                                                         query_lens)

        hidden_states = model.model(**model_inputs)
        logits = model.compute_logits(hidden_states[:, -1, :], None)

        # postprocess
        token_id = mint.argmax(logits)
        output_ids.append(token_id.tolist())

        is_finished = (
            output_ids[-1] in [model_config.hf_config.eos_token_id]
            or model_inputs["batch_valid_length"] + 1 == max_seq_len
        )

        # update params
        model_inputs["input_ids"] = token_id.reshape(-1, 1)
        model_inputs["positions"] = ops.Cast()(batch_valid_length, mstype.int64)
        model_inputs["slot_mapping"] = ops.Cast()(
            model_inputs["positions"], mstype.int32
        )
        batch_valid_length += 1
        model_inputs["batch_valid_length"] = batch_valid_length
        model_inputs["is_prefill"] = False

    return output_ids


def eval_vllm_model(args):
    """encode prompt and use llm generate output text"""
    prompt = args.sys_prompt % args.prompt

    vllm_config = get_vllm_config(args)
    tokenizer = get_tokenizer(args.model, trust_remote_code=True)

    # encode prompt
    input_ids = tokenizer.encode(prompt, return_tensors=None)

    # inference
    with distributed_context(vllm_config.parallel_config):
        model = get_model(vllm_config=vllm_config)
        # prepare kv_caches
        key_caches, value_caches = prepare_kvcaches(
            vllm_config.model_config, vllm_config.parallel_config, args.max_new_tokens
        )
        output_ids = generate(
            input_ids,
            key_caches,
            value_caches,
            args.max_new_tokens,
            model,
            vllm_config.model_config,
        )

    # decode outputs token ids
    output_text = tokenizer.decode(output_ids)

    print(f"output text: {output_text}")


def main(args):
    """main func"""
    eval_vllm_model(args)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="vllm-mindspore model")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("-tp", "--tensor_parallel_size", type=int, default=8)
    parser.add_argument(
        "--sys_prompt",
        type=str,
        default="[unused9]系统：[unused10][unused9]用户：%s[unused10][unused9]助手：",
    )
    parser.add_argument("--prompt", type=str, default="你好！")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)

    args, _ = parser.parse_known_args()
    main(args)
