import vllm_mindspore
from common_beam_tests import run_beam_tests


if __name__ == "__main__":
    run_beam_tests(
        model_path="/home/ma-user/work/Qwen2.5-7B-Instruct",
        use_v1=False,
        max_num_seqs=4,
        max_model_len=1024,
        gpu_memory_utilization=0.7,
    )
