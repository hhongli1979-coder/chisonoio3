# DeepSeek-R1-671B Atlas 300I Duo vLLM+MindSpore 推理指南
-  [DeepSeek-R1-671B Atlas 300I Duo vLLM MindSpore 推理指南](#deepseek-r1-671b-atlas-300i-duo-vllm-mindspore-推理指南)
  - [模型介绍](#模型介绍)
  - [下载模型权重](#下载模型权重)
  - [开源镜像一键部署](#开源镜像一键部署)
    - [启动镜像](#启动镜像)
    - [一键部署](#一键部署)
  - [自行搭建环境并部署](#自行搭建环境并部署)
    - [运行环境准备](#运行环境准备)
      - [MindSpore](#mindspore)
      - [MindFormers](#mindformers)
      - [vLLM](#vllm)
      - [MSAdapter （安装前一定一定要卸载torch）](#msadapter-安装前一定一定要卸载torch)
      - [vllm-mindspore](#vllm-mindspore)
      - [golden-stick](#golden-stick)
    - [服务化部署](#服务化部署)
      - [1. 准备模型配置文件](#1-准备模型配置文件)
      - [2. 设置环境变量](#2-设置环境变量)
      - [3. 通过ray建立多机集群](#3-通过ray建立多机集群)
      - [4. 启动服务化](#4-启动服务化)
  - [执行推理请求测试](#执行推理请求测试)
  - [附录](#附录)
    - [predict\_deepseek\_r1\_671b\_w8a8\_300iduo.yaml](#predict_deepseek_r1_671b_w8a8_300iduo.yaml)


## 模型介绍

DeepSeek-R1是由深度求索(DeepSeek)公司研发的高性能AI推理模型，基于6710亿参数的大语言模型架构，专注于数学、代码和复杂逻辑推理任务。该模型采用专家混合(MoE)技术，通过强化学习优化推理能力，在AIME数学竞赛和Codeforces编程挑战中表现超越96%人类参与者。

## 下载模型权重

从 [https://modelers.cn/models/MindSpore-Lab/Deepseek-R1-W8A8](https://modelers.cn/models/MindSpore-Lab/Deepseek-R1-W8A8) 上下载模型权重

之后步骤以下载到`/home/ckpt/deepseek_r1_671b` 目录为例。

注意事项：

* `/home/ckpt/deepseek_r1_671b` 可修改为自定义路径，确保该路径有足够的磁盘空间（约 700GB）。
* 下载时间可能因网络环境而异，建议在稳定的网络环境下操作。

## 开源镜像一键部署
提供开源镜像供用户使用，镜像仓库地址为：hub.oepkgs.net/oedeploy/openeuler/aarch64/mindspore_300iduo:v0.7.3，可使用以下命令拉取镜像。
```shell
docker pull hub.oepkgs.net/oedeploy/openeuler/aarch64/mindspore_300iduo:v0.7.3
```
注：目前镜像基于vllm-0.7.3分支构建

### 启动镜像
 
假设您的NPU设备安装在/dev/davinci[0-7]上，并且您的NPU驱动程序安装在/usr/local/Ascend上：

```shell
docker run -it -u root --name=deepseek-r1-671b --net=host --ipc=host --privileged=true \
	--device=/dev/davinci0 \
	--device=/dev/davinci1 \
	--device=/dev/davinci2 \
	--device=/dev/davinci3 \
	--device=/dev/davinci4 \
	--device=/dev/davinci5 \
	--device=/dev/davinci6 \
	--device=/dev/davinci7 \
	--device=/dev/davinci_manager \
	--device=/dev/devmm_svm \
	--device=/dev/hisi_hdc \
	-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
	-v /usr/local/Ascend/add-ons/:/usr/local/Ascend/add-ons/ \
	-v /usr/local/sbin/:/usr/local/sbin/ \
	-v /var/log/npu/slog/:/var/log/npu/slog \
	-v /var/log/npu/profiling/:/var/log/npu/profiling \
	-v /var/log/npu/dump/:/var/log/npu/dump \
	-v /var/log/npu/:/usr/slog \
	-v /etc/hccn.conf:/etc/hccn.conf \
	-v /home:/home \
	hub.oepkgs.net/oedeploy/openeuler/aarch64/mindspore_300iduo:v0.7.3 \
        /bin/bash
```
### 一键部署
镜像内已预置了一键部署脚本:

    1. 在主节点上运行`source env_main.sh`, 从节点上`source env_sub.sh`设置环境变量。(修改ray启动的ip地址为实际的ip地址）

    2. 运行`bash run_vllm.sh`一键启动deepseek服务。(将脚本中启动参数的权重地址修改为实际地址）

## 自行搭建环境并部署
### 运行环境准备

DeepSeek-R1-671B Atlas 300I Duo推理在A8W8量化下需要三台8芯机器(基于0.7.3)，A8W4量化可缩减至两台8芯机器，流程正在基于vLLM 0.9.1打通中，相关配套及运行流程后续更新。下面将以 A8W8 TP4PP6 为例，介绍如何拉起 DeepSeek-R1-671B 服务。

当前代码仓配套如下表所示

|代码仓|代码仓地址|0.7.3配套分支|
|---|---|---|
|mindspore|[https://gitee.com/mindspore/mindspore.git](https://gitee.com/mindspore/mindspore.git)|br\_infer\_deepseek\_duo|
|mindformers|[https://gitee.com/superxf/mindformers.git](https://gitee.com/superxf/mindformers.git)|duo\-dev|
|vllm|[https://github.com/vllm\-project/vllm.git](https://github.com/vllm-project/vllm.git)|tag： v0.7.3|
|MSAdapter|[https://git.openi.org.cn/OpenI/MSAdapter.git](https://git.openi.org.cn/OpenI/MSAdapter.git)|commit\_id: 88ca763027b8b9b49817e8e01ac49b4d2aa1fd22|
|vllm mindspore|[https://gitee.com/mindspore/vllm-mindspore.git](https://gitee.com/mindspore/vllm-mindspore.git)|duo\-dev|
|golden-stick|[https://gitee.com/mindspore/golden-stick.git](https://gitee.com/mindspore/golden-stick.git)|feature\-duo|

请自行准备好python3.11环境。按照上表准备好各个仓库，具体安装方法（以0.7.3 为例）：

#### MindSpore

Mindspore 可以使用编译好的python包进行安装： [https://repo.mindspore.cn/public/mindspore/mindspore/gate/20250711/zhengzuohe_86797_44549_20250711103720_3af95f17730324c1b1097a905842887d0f0c02d3/ascend/aarch64/mindspore-2.7.0-cp311-cp311-linux_aarch64.whl)

```auto
pip install ./mindspore-2.7.0-cp311-cp311-linux_aarch64.whl
```

此外，还需安装te和hccl包。它们在CANN的安装路径下

例如 

* /path/to/Milan\_C22\_20250508/ascend\-toolkit/latest/fwkacllib/lib64/te\-0.4.0\-py3\-none\-any.whl
* /path/to/Milan\_C22\_20250508/ascend\-toolkit/latest/fwkacllib/lib64/hccl\-0.1.0\-py3\-none\-any.whl




#### MindFormers

```shell
git clone https://gitee.com/superxf/mindformers.git -b duo-dev
cd mindformers
bash build.sh
pip install output/*.whl
```

#### vLLM

```shell
git clone https://github.com/vllm-project/vllm.git
cd vllm
git checkout -b ds
git reset --hard v0.7.3
export VLLM_TARGET_DEVICE=empty
pip install .
```

#### MSAdapter （安装前一定一定要卸载torch）

```shell
git clone https://git.openi.org.cn/OpenI/MSAdapter.git
cd MSAdapter
git checkout -b ds
git reset --hard 88ca763027b8b9b49817e8e01ac49b4d2aa1fd22
python setup.py install
```

#### vllm\-mindspore

```shell
git clone https://gitee.com/superxf/vllm-mindspore.git -b duo-dev
cd vllm_mindspore
pip install .
```
#### golden-stick

```shell
git clone https://gitee.com/mindspore/golden-stick.git -b feature-duo
cd golden-stick
bash build.sh
pip install output/*.whl
```



### 服务化部署

#### 1. 准备模型配置文件

可使用附录中[predict_deepseek_r1_671b_w8a8_300iduo.yaml](#predict_deepseek_r1_671b_w8a8_300iduo.yaml)文件，原版yaml文件链接：https://gitee.com/mindspore/vllm-mindspore/blob/duo-dev/tests/st/python/config/predict_deepseek_r1_671b_w8a8.yaml， 具体针对300iduo的修改见附录。准备好后将将其保存到权重目录 `/home/ckpt/deepseek_r1_671b` 。

在 `predict_deepseek_r1_671b_w8a8_300iduo.yaml` 中需要对以下配置进行修改（若为默认路径则无需修改）：

```yaml
processor:
  tokenizer:
    vocab_file: "/home/ckpt/deepseek_r1_671b/vocab.json"       # 配置为词表文件的绝对路径
    merges_file: "/home/ckpt/deepseek_r1_671b/merges.txt"      # 配置为词表文件的绝对路径
```

#### 2. 设置环境变量
vllm相关环境变量如下：
```shell
export vLLM_MODEL_BACKEND=MindFormers
export MS_ENABLE_LCCL=off
export DEVICE_NUM_PER_NODE=8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

export HCCL_OP_EXPANSION_MODE="AI_CPU"

# 300I Duo 新增
export MS_ENABLE_INTERNAL_BOOST=off
export MS_ENABLE_TRACE_MEMORY=off
export MS_DEV_RUNTIME_CONF="only_local_comm:true"
export MS_ALLOC_CONF=enable_vmm:true
export ENABLE_SWFT=on
export VLLM_PP_LAYER_PARTITION="11,10,10,10,10,10"  #pp并行层数设置

# 设置为predict_ds_671b.yaml的绝对路径
export MINDFORMERS_MODEL_CONFIG=/home/ckpt/deepseek_r1_671b/predict_deepseek_r1_671b_w8a8_300iduo.yaml

```
#### 3. 通过ray建立多机集群
在主节点上运行以下命令，建立ray集群：
```shell
ray start --head --port=6333
```
其余机器通过ray与主节点连接：
```shell
ray start --address=xxx.xxx.xxx.xxx:6333  #主节点ip地址
```
启动成功后，ray status会有以下输出：
```shell
======== Autoscaler status: 2025-07-08 13:20:07.943911 ========
Node status
---------------------------------------------------------------
Active:
 1 node_e4437e947fbec559f1afb44a86797a8b6b34026b823eaf54bb6107c9
 1 node_1826b97f268ec0a28cee2b59b8f3ccd412587477f66b286d95d81c9e
 1 node_c49dec9d7d4e4d2b79dabb337c3df09ae2865998ef9bdc65a3e1ea84
Pending:
 (no pending nodes)
Recent failures:
 (no failures)

Resources
---------------------------------------------------------------
Total Usage:
 0.0/288.0 CPU
 0.0/24.0 NPU
 0B/1.03TiB memory
 0B/452.19GiB object_store_memory

Total Constraints:
 (no request_resources() constraints)
Total Demands:
 (no resource demands)
```

#### 4. 启动服务化

运行以下命令即可：
```shell
# --model 需要设置为权重的绝对路径
python3 -m vllm_mindspore.entrypoints vllm.entrypoints.openai.api_server --model "/home/ckpt/deepseek_r1_671b" --trust-remote-code --tensor-parallel-size=4 --pipeline-parallel-size=6 --max-num-seqs=256 --block-size=16 --gpu-memory-utilization=0.8  --max-model-len=4096 --max-num-batched-tokens=4096 --max-model-len=4096 --swap-space=0 2>&1 | tee log.txt
```



参数含义可参考 [vLLM参数](https://docs.vllm.ai/en/latest/cli/index.html)

## 执行推理请求测试

执行以下命令发起流式推理请求：  
（model项应该设置为和启动服务时的 model 项一致）

```shell
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/home/ckpt/deepseek_r1_671b",
    "prompt": "Mindspore is",
    "max_tokens": 120,
    "temperature": 0
  }'
```



## 附录

### predict_deepseek_r1_671b_w8a8_300iduo.yaml
在300iduo机型中需要修改各个算子的数据类型为float16以及将量化策略改为ptq量化，具体yaml文件如下：

```yaml
seed: 0
output_dir: './output' # path to save checkpoint/strategy
run_mode: 'predict'
use_parallel: True

load_checkpoint: ""
load_ckpt_format: "safetensors"
auto_trans_ckpt: False # If true, auto transform load_checkpoint to load in distributed model

# trainer config
trainer:
  type: CausalLanguageModelingTrainer
  model_name: 'DeepSeekR1-W8A8'

# default parallel of device num = 16 for Atlas 800T A2
parallel_config:
  model_parallel: 4
  pipeline_stage: 6
  expert_parallel: 1
  vocab_emb_dp: False

# mindspore context init config
context:
  mode: 0 # 0--Graph Mode; 1--Pynative Mode
  max_device_memory: "39GB"
  device_id: 0
  affinity_cpu_list: None

# parallel context config
parallel:
  parallel_mode: "STAND_ALONE" # use 'STAND_ALONE' mode for inference with parallelism in frontend
  full_batch: False
  strategy_ckpt_save_file: "./ckpt_strategy.ckpt"

# model config
model:
  model_config:
    type: DeepSeekV3Config
    auto_register: deepseek3_config.DeepSeekV3Config
    batch_size: 1 # add for incre predict
    seq_length: 4096
    hidden_size: 7168
    num_layers: 61
    num_heads: 128
    max_position_embeddings: 163840
    intermediate_size: 18432
    kv_lora_rank:  512
    q_lora_rank: 1536
    qk_rope_head_dim: 64
    v_head_dim: 128
    qk_nope_head_dim: 128
    vocab_size: 129280
    multiple_of: 256
    rms_norm_eps: 1.0e-6
    bos_token_id: 0
    eos_token_id: 1
    pad_token_id: 1
    ignore_token_id: -100
    compute_dtype: "float16"
    layernorm_compute_type: "float16"
    softmax_compute_type: "float16"
    rotary_dtype: "float16"
    router_dense_type: "float16"
    param_init_type: "float16"
    scaling_factor:
      beta_fast: 32.0
      beta_slow: 1.0
      factor: 40.0
      mscale: 1.0
      mscale_all_dim: 1.0
      original_max_position_embeddings: 4096
    use_past: True
    extend_method: "YARN"
    use_flash_attention: True
    block_size: 16
    num_blocks: 512
    offset: [1,0,0,0,0,0]
    checkpoint_name_or_path: ""
    repetition_penalty: 1
    max_decode_length: 50
    top_k: 1
    top_p: 1
    theta: 10000.0
    do_sample: False
    is_dynamic: True
    qkv_concat: True
    ffn_concat: True
    quantization_config:
            quant_method: 'ptq'
            activation_dtype: "int8"
            weight_dtype: "int8"
    auto_map:
      AutoConfig: deepseek3_config.DeepSeekV3Config
      AutoModel: deepseek3.DeepSeekV3ForCausalLM
  arch:
    type: DeepSeekV3ForCausalLM
    auto_register: deepseek3.DeepSeekV3ForCausalLM

moe_config:
  expert_num: 256
  num_experts_chosen: 8
  routing_policy: "TopkRouterV2"
  shared_expert_num: 1
  routed_scaling_factor: 2.5
  first_k_dense_replace: 3
  moe_intermediate_size: 2048
  topk_group: 4
  n_group: 8

processor:
  return_tensors: ms
  tokenizer:
    unk_token: '<unk>'
    bos_token: '<｜begin▁of▁sentence｜>'
    eos_token: '<｜end▁of▁sentence｜>'
    pad_token: '<｜end▁of▁sentence｜>'
    type: LlamaTokenizerFast
    vocab_file: '/workspace/dsr1-w8a8/tokenizer.json'
    tokenizer_file: '/workspace/dsr1-w8a8/tokenizer.json'
    chat_template: "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='', is_first_sp=true) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{%- if ns.is_first_sp %}{% set ns.system_prompt = ns.system_prompt + message['content'] %}{% set ns.is_first_sp = false %}{%- else %}{% set ns.system_prompt = ns.system_prompt + '\n\n' + message['content'] %}{%- endif %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{{'<｜Assistant｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜>'}}{% endif %}"
  type: LlamaProcessor
```
