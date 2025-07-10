
import argparse
import os

import json
import time

import mindspore as ms
from mindspore import Model
from mindspore.common import initializer as init

from mindformers import MindFormerConfig
from mindformers.tools.logger import logger
from mindformers.models.llama import LlamaConfig, LlamaForCausalLM
# from research.qwen2_5.infer.qwen2_5 import ParallelQwenForCausalLM
from research.qwen2_5.qwen2_5_tokenizer import Qwen2Tokenizer
from mindformers.core.context import build_context
from mindformers.core.parallel_config import build_parallel_config
from mindformers.trainer.utils import transform_and_load_checkpoint

from mindspore import Profiler
from mindspore.profiler import ProfilerLevel

class JsonReader:
    def __init__(self, filename):
        self.filename = filename
        with open(filename, 'r') as f:
            self.data = json.load(f)
        self.current_line = 0

    def read_next_lines(self, num_lines):
        result = []
        for i in range(min(num_lines, len(self.data) - self.current_line)):
            result.append(self.data[self.current_line + i])
        self.current_line += num_lines
        return result
    
    def can_read_more(self):
        return self.current_line < len(self.data)

def do_wait(me, other, period):
    open(me, "w").close()
    logger.info(f"Colloc: {me} ready")
    while not os.path.exists(other):
        time.sleep(period)
    logger.info(f"Colloc: {other} ready, starting...")
    time.sleep(1)
    # TODO only rank 0 removes
    try: # because other devices can do it at the same time
        os.remove(me)
    except OSError:
        pass
    return

def main(config_path, use_parallel, load_checkpoint, is_first, is_colloc, rnd_name, input_json):
    print(input_json)
    reader = JsonReader(input_json)
    batch_size = int(os.getenv('BATCH_SIZE'))
    logger.info("----------------BS %s----------------", batch_size)
    
    # init config with yaml
    config = MindFormerConfig(config_path)
    config.use_parallel = use_parallel
    device_num = os.getenv('MS_WORKER_NUM')
    logger.info(f"Use device number: {device_num}, it will override config.model_parallel.")
    config.parallel_config.model_parallel = int(device_num) if device_num else 1
    config.parallel_config.data_parallel = 1
    config.parallel_config.pipeline_stage = 1
    config.load_checkpoint = load_checkpoint

    # init context
    build_context(config)
    build_parallel_config(config)

    config.model.model_config.parallel_config = config.parallel_config
    config.model.model_config.batch_size = batch_size
    model_config = LlamaConfig(**config.model.model_config)
    model_config.checkpoint_name_or_path = None
    model_name = config.trainer.model_name
    # build tokenizer
    tokenizer = Qwen2Tokenizer(**config.processor.tokenizer)

    # build model
    network = LlamaForCausalLM(model_config)
    model = Model(network)

    # load checkpoint
    if config.load_checkpoint:
        logger.info("----------------Transform and load checkpoint----------------")
        seq_length = config.model.model_config.seq_length
        # set auto transform ckpt
        if os.path.isdir(config.load_checkpoint) or config.use_parallel:
            config.auto_trans_ckpt = True
        else:
            config.auto_trans_ckpt = False
        input_ids = ms.Tensor(shape=(batch_size, seq_length), dtype=ms.int32, init=init.One())
        infer_data = network.prepare_inputs_for_predict_layout(input_ids)
        transform_and_load_checkpoint(config, model, network, infer_data, do_predict=True)

    # inputs = reader.read_next_lines(batch_size)
    logger.info("----------------Warming up----------------")
    # Warmup
    # inputs_ids = tokenizer(["warmup"], max_length=8, padding="longest")["input_ids"]
    # outputs = network.generate(inputs_ids,
    #                         max_length=8,
    #                         do_sample=model_config.do_sample,
    #                         top_k=model_config.top_k,
    #                         top_p=model_config.top_p)
    inputs = reader.read_next_lines(batch_size)
    inputs_ids = tokenizer(inputs, max_length=16, padding="max_length")["input_ids"]
    outputs = network.generate(inputs_ids,
                               max_length=32,
                               do_sample=model_config.do_sample,
                               top_k=model_config.top_k,
                               top_p=model_config.top_p)
    logger.info("----------------Warming up DONE----------------")

    colloc_config = None
    if(is_colloc):
        colloc_config = [is_first, rnd_name]
        period = 0.001
        if(is_first):
            do_wait(f"/tmp/first_starter_{rnd_name}.ready_global", f"/tmp/second_starter_{rnd_name}.ready_global", period)
        else:
            do_wait(f"/tmp/second_starter_{rnd_name}.ready_global", f"/tmp/first_starter_{rnd_name}.ready_global", period)

    logger.info(f"----------------BEGIN requests ----------------")
    nb_rqs = 0
    nb_rqs_max = 3

    while(nb_rqs < nb_rqs_max):
        logger.info(f"----------------BEGIN BATCH {nb_rqs}----------------")
        inputs = reader.read_next_lines(batch_size)

        tok_time = time.time()
        # padding = max_length OR longest
        inputs_ids = tokenizer(inputs, max_length=model_config.max_decode_length, padding="max_length")["input_ids"]
        tok_time = time.time() - tok_time
        logger.info("Tokenize time: %s s", tok_time)

        outputs = network.generate(inputs_ids,
                                    colloc_config=colloc_config,
                                    max_length=model_config.max_decode_length,
                                    do_sample=model_config.do_sample,
                                    top_k=model_config.top_k,
                                    top_p=model_config.top_p)
        nb_rqs+=1

    logger.info("----------------END requests----------------")
    # if(is_colloc):
    #     period = 0.001
    #     if(is_first):
    #         do_wait(f"/tmp/first_done_{rnd_name}.ready_global", f"/tmp/second_done_{rnd_name}.ready_global", period)
    #     else:
    #         do_wait(f"/tmp/second_done_{rnd_name}.ready_global", f"/tmp/first_done_{rnd_name}.ready_global", period)

    if (os.getenv("RANK_ID") == '0'):
        print("Inputs are:")
        for input in inputs_ids:
            print(tokenizer.decode(input))
        print("Result output are:")
        for output in outputs:
            print(tokenizer.decode(output))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', default='predict_llama2_7b.yaml', type=str,
                        help='model config file path.')
    parser.add_argument('--use_parallel', action='store_true',
                        help='if run model prediction in parallel mode.')
    parser.add_argument('--load_checkpoint', type=str,
                        help='load model checkpoint path or directory.')
    parser.add_argument('--is_colloc', action='store_true',
                        help='In case of collocation.')
    parser.add_argument('--is_first', action='store_true',
                        help='In case of collocation.')
    parser.add_argument('--rnd_name', type=str, default="MUMIN_MEETING",
                        help='In case of collocation.')
    parser.add_argument('--input_json', type=str,
                        help='json file for request')

    args = parser.parse_args()
    main(
        config_path=args.config_path,
        use_parallel=args.use_parallel,
        load_checkpoint=args.load_checkpoint,
        is_first=args.is_first,
        is_colloc=args.is_colloc,
        rnd_name=args.rnd_name,
        input_json=args.input_json
    )
